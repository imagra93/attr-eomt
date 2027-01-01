"""ONNX export of EoMT models (optional extra: ``pip install "attr-eomt[onnx]"``), for what runs without PyTorch: a browser, a
phone, a CPU, a service in another language.

:func:`export` writes one graph per input shape, of one photo, with standard operators only. In: ``image`` ``(1, 3, H, W)``, the
photo prepared as :func:`eomt.preprocess.preprocess_numpy` does. Out, for the ``max_det`` queries of the highest score:

- ``scores`` ``(K, classes)``: each class's score (the detection's class is the highest, and that is what ``conf_thres`` cuts);
- ``masks`` ``(K, h, w)``: logits, above 0 inside the object, made for those queries alone; or, in the detect family, ``boxes``
  ``(K, 4)``: ``cxcywh`` in shares of the input;
- ``attr_<head>`` for each attribute head: its probabilities ``(K, categories)``, or the values ``(K,)`` of a regression head;
- ``query`` ``(K,)``: which of the model's queries each one is.

The graphs of a model share one file of weights. Each is run by ONNX Runtime on a seeded probe and refused if it strays from
PyTorch. What a program needs besides (classes, attributes, normalisation, thresholds) goes in the graph's metadata, as JSON.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import torch

from .._log import LOG
from ..config import INFERENCE_DEFAULTS, aux_specs_to_meta, check_score
from ..model import _Photos, map_boxes
from ..postprocess import is_iou_aware
from .fast import fused
from .tensorrt import plan

#: A graph whose outputs stray from PyTorch's on the probe by more than this is refused: a query's scores by their largest
#: difference as a share of the best of them, the probabilities of its attributes by the largest one, its mask or box and its
#: values by the mean one, as a share of their mean magnitude; and of all the queries the median one, as in noise a few see another
#: thing for nothing. Right graphs measured up to 0.0002 in fp32 and 0.007 in fp16.
MAX_GAP = 0.02


@torch.no_grad()
def fixed(model: torch.nn.Module, hw: tuple[int, int]) -> torch.nn.Module:
    """A copy of ``model`` (:func:`eomt.engine.fast.fused`) for inputs of ``hw`` pixels alone: the positions, which do not depend
    on the photo, computed here."""
    m, grid = fused(model), (hw[0] // model.patch_size, hw[1] // model.patch_size)
    e = m.eomt
    e.embeddings.register_buffer("at_grid", e.embeddings.positions(grid).clone())
    e.embeddings.positions = lambda grid: e.embeddings.at_grid
    if e.fpn_scales:
        bank, table = e.bank, e.bank.level_embed.weight
        levels = e.fpn(table.new_zeros(1, table.shape[1], *grid))
        bank.register_buffer("at_grid", bank(levels)[1].clone())
        bank.positions = lambda grids, dtype: bank.at_grid
    return m


class Graph(torch.nn.Module):
    """What is exported: ``model`` (:func:`fixed`) on one photo, its ``top`` best queries by ``score``, and their masks. fp32
    in and out, whatever the precision of the model."""

    def __init__(self, model: torch.nn.Module, top: int, score: str):
        super().__init__()
        self.model, self.top, self.score = model, top, score
        self.names = ["scores", "boxes" if model.family == "detect" else "masks", *(f"attr_{s.name}" for s in model.aux_specs),
                      "query"]

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        m, e = self.model, self.model.eomt
        nq, first = m.config.num_queries, e.num_hidden_layers - m.config.num_blocks
        photo, = _Photos.of(image.to(e.query.weight.dtype), None, m.config.patch_size)
        photo.hidden = e.embeddings(photo.x)
        photo.detail = e.detail_branch(photo.x, photo.grid) if e.detail_branch is not None else None
        for i, layer in enumerate(e.layers):
            if i < first:
                photo.hidden = layer(photo.hidden)
                continue
            if i == first:
                e._add_queries(photo)
            e._query_block(photo, i - first, layer, False)
        tokens = e.layernorm(photo.hidden)
        queries, geometry = tokens[:, :nq], None
        if m.family == "detect":
            geometry = e.predict(tokens, photo.grid, None, photo.detail)[0]
            geometry = map_boxes(geometry) if e.box_maps else geometry
        elif e.quality_head is None and self.score == "quality":  # the score reads every mask
            geometry = e.masks(queries, tokens, photo.grid, None, photo.detail)
        scores = self.scores(queries, geometry)
        best = torch.arange(nq, device=image.device)
        if self.top < nq:
            best = scores.amax(-1).topk(self.top).indices
            queries, scores = queries[:, best], scores[best]
            geometry = None if geometry is None else geometry[:, best]
        if geometry is None:
            geometry = e.masks(queries, tokens, photo.grid, None, photo.detail)
        out = [scores, geometry[0]]
        for spec in m.aux_specs:
            y = m.aux_heads[spec.name](queries)[0].float()
            out.append(spec.decode(y[:, 0]) if spec.regression else y.softmax(-1))
        return (*(o.float() for o in out), best.int())

    def scores(self, queries: torch.Tensor, masks: torch.Tensor | None) -> torch.Tensor:
        """The score of each query for each class ``(Q, classes)``: :func:`eomt.postprocess.query_scores`, before its max."""
        e = self.model.eomt
        prob = e.class_predictor(queries)[0].float().softmax(-1)[:, :-1]
        if e.quality_head is not None and self.score != "class":
            quality = e.quality_head(queries)[0].float().sigmoid()
            if self.score == "quality":
                return prob * quality
            return (2 * prob / (1 + quality)).clamp(max=1) if is_iou_aware(self.model) else prob
        if self.score == "quality" and self.model.family != "detect":  # no quality head: the mask's mean probability
            inside = masks[0].float().sigmoid()
            on = (inside > 0.5).float()
            return prob * ((inside * on).sum((1, 2)) / (on.sum((1, 2)) + 1e-6))[:, None]
        return prob


def _gelu(x, approximate: str = "none"):
    """GELU with its products in the order in which ONNX Runtime runs the five operations as one."""
    from onnxscript import opset18 as op

    root, one, half = (op.CastLike(v, x) for v in (math.sqrt(2), 1.0, 0.5))
    return op.Mul(op.Mul(x, op.Add(op.Erf(op.Div(x, root)), one)), half)


def gaps(ref: dict, out: dict) -> dict[str, float]:
    """How far the outputs ``out`` of a graph are from those of every query in PyTorch, ``ref`` (both by name): see
    :data:`MAX_GAP`. ``query``: by how much the best query left out scores above the worst one taken. NaN where one is not
    finite."""
    ref = {k: v.float().cpu() for k, v in ref.items()}
    query = torch.as_tensor(out["query"]).long()
    best = ref["scores"].amax(-1)
    left = torch.ones(len(best), dtype=torch.bool).index_fill_(0, query, False)
    found = {"query": max(0.0, float(best[left].max() - best[query].min())) if left.any() else 0.0}
    for name, a in ref.items():
        if name == "query":
            continue
        a, b = (t.reshape(len(query), -1) for t in (a[query], torch.as_tensor(out[name]).float()))
        far = (a - b).abs()
        if name == "scores":
            far = far.amax(1) / a.amax(1).clamp(min=1e-6)
        elif name.startswith("attr_") and a.shape[1] > 1:
            far = far.amax(1)
        else:
            far = far.mean(1) / a.abs().mean().clamp(min=1e-6)
        found[name] = float(far.median()) if torch.isfinite(b).all() else float("nan")
    return found


def metadata(model, hw, *, top: int, score: str, dtype: str) -> dict:
    """What a program needs to prepare the photo and to read the outputs, by name."""
    saved = {**INFERENCE_DEFAULTS, **(getattr(model, "inference", None) or {})}
    return {"height": hw[0], "width": hw[1], "imgsz": max(hw), "letterbox": bool(getattr(model, "preprocess_letterbox", True)),
            "mean": list(model.pixel_mean), "std": list(model.pixel_std), "dtype": dtype,
            "family": model.family, "names": {int(k): v for k, v in (model.names or {}).items()},
            "attributes": aux_specs_to_meta(model.aux_specs), "max_det": top, "score": score,
            "conf_thres": saved["conf_thres"], "mask_thresh": saved["mask_thresh"]}


def available() -> tuple[bool, str]:
    """Whether a model can be exported here, and if not why."""
    try:
        import onnx  # noqa: F401
        import onnx_ir  # noqa: F401
        import onnxruntime  # noqa: F401
        import onnxscript  # noqa: F401
    except ImportError as e:
        return False, f'{e.name} is not installed: pip install "attr-eomt[onnx]"'
    return True, ""


class _Weights:
    """The file of weights that the graphs of one model share: each tensor once, whatever graphs have it."""

    def __init__(self, path: Path, floor: int = 1024):
        self.path, self.floor, self.at = path, floor, {}
        path.write_bytes(b"")

    def take(self, graph) -> None:
        """Move the weights of ``graph`` (an ``onnx_ir`` graph) of ``floor`` bytes or more to the file."""
        import hashlib

        import onnx_ir as ir

        with self.path.open("ab") as f:
            for value in graph.initializers.values():
                t = value.const_value
                if t is None or t.nbytes < self.floor:
                    continue
                data = t.tobytes()
                key = (hashlib.sha256(data).digest(), len(data))
                if key not in self.at:
                    f.write(b"\0" * (-f.tell() % 64))
                    self.at[key] = f.tell()
                    f.write(data)
                value.const_value = ir.ExternalTensor(self.path.name, self.at[key], len(data), t.dtype, shape=t.shape,
                                                      name=value.name, base_dir=self.path.parent)


def session(path, device="cpu"):
    """An ONNX Runtime session of the graph at ``path``, on ``device``."""
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    providers = ["CPUExecutionProvider"]
    if torch.device(device).type == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, ("CUDAExecutionProvider", {"device_id": torch.device(device).index or 0}))
    return ort.InferenceSession(str(path), providers=providers)


def export(model: torch.nn.Module, folder, *, imgsz=None, shapes=None, max_det: int | None = None, score: str | None = None,
           dtype: str = "fp32", opset: int = 18, max_gap: float = MAX_GAP) -> dict:
    """Write ``model`` as ONNX graphs in ``folder``: ``<width>x<height>.onnx``, one per input shape, and ``weights.bin``, the
    weights they share.

    ``shapes``: the ``(height, width)`` of the inputs; by default those of a whole photo at ``imgsz`` (one size or several;
    the trained one): the square, or for a model of rectangular inputs also 4:3, 16:9, 3:4 and 9:16. ``max_det`` and ``score`` are
    the checkpoint's by default: a photo with more objects than ``max_det`` loses the worst. ``dtype`` of the weights: ``"fp16"``,
    half the file, for a GPU (a browser also adds up in float16, and strays more: 1 object in 100); a CPU wants ``"fp32"``.
    ``opset`` 18: the newest whose ``GridSample`` the browsers' WebGPU runs. An export writes again the graphs that it finds of the same
    shapes, and takes no folder with others, which read the ``weights.bin`` there.

    Returns ``{"graphs": [{"path", "shape", "gaps", "ops"}], "refused": [...], "weights": path, "mb"}``."""
    ok, why = available()
    if not ok:
        raise ImportError(why)
    if dtype not in ("fp32", "fp16"):
        raise ValueError(f"dtype {dtype!r}: 'fp32' or 'fp16'")
    import onnx_ir as ir

    saved = {**INFERENCE_DEFAULTS, **(getattr(model, "inference", None) or {})}
    score = check_score(score or saved["score"])
    top = min(int(max_det or saved["max_det"]), model.config.num_queries)
    sizes = imgsz if isinstance(imgsz, (list, tuple)) else [imgsz or model.image_size]
    shapes = [tuple(s) for s in shapes] if shapes else [s.hw for size in sizes for s in plan(model, size)]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    had = {p.name: p for p in folder.glob("*.onnx")} if (folder / "weights.bin").exists() else {}
    if others := sorted(set(had) - {f"{w}x{h}.onnx" for h, w in shapes}):
        raise ValueError(f"{folder} has the graphs of another export, which read its weights.bin ({', '.join(others)}): write "
                         "this one to a folder of its own")
    for path in had.values():
        path.unlink()
    device, weights = next(model.parameters()).device, _Weights(folder / "weights.bin")
    report = {"graphs": [], "refused": [], "weights": str(weights.path)}
    for hw in shapes:
        net = fixed(model, hw)
        graph = Graph(net, top, score).eval()
        probe = torch.randn(1, 3, *hw, generator=torch.Generator().manual_seed(0))
        with torch.no_grad():
            ref = dict(zip(graph.names, Graph(net, model.config.num_queries, score).eval()(probe.to(device))))
        graph = (graph.half() if dtype == "fp16" else graph).cpu()  # rounded last: what was computed once, in fp32
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            program = torch.onnx.export(graph, (probe,), dynamo=True, opset_version=opset, input_names=["image"],
                                        output_names=graph.names, verbose=False,
                                        custom_translation_table={torch.ops.aten.gelu.default: _gelu})
        program.model.metadata_props["eomt"] = json.dumps(metadata(model, hw, top=top, score=score, dtype=dtype))
        for node in program.model.graph:
            node.metadata_props.clear()  # where each came from: lines of code, with the paths of this machine
        weights.take(program.model.graph)
        path = folder / f"{hw[1]}x{hw[0]}.onnx"
        ir.save(program.model, path)
        out = dict(zip(graph.names, session(path, device).run(graph.names, {"image": probe.numpy()})))
        got = gaps(ref, out)
        entry = {"path": str(path), "shape": hw, "gaps": {k: round(v, 5) for k, v in got.items()},
                 "ops": len(list(program.model.graph))}
        if all(v <= max_gap for v in got.values()):  # NaN: no
            report["graphs"].append(entry)
        else:
            report["refused"].append(entry)
            path.unlink()
            LOG.warning(f"[onnx] {path.name} strays from PyTorch ({entry['gaps']}, limit {max_gap}): not kept")
        del net, graph, program
    report["mb"] = round(weights.path.stat().st_size / 1e6, 1)
    if not report["graphs"]:
        weights.path.unlink()
    LOG.info(f"[onnx] {folder}: {', '.join(Path(g['path']).name for g in report['graphs']) or 'no graph'}; "
             f"{report['mb']} MB of weights")
    return report
