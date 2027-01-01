"""ONNX export (eomt.engine.onnx): each graph answers what PyTorch does, on the CPU (needs the ``onnx`` extra)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("onnxscript")
ort = pytest.importorskip("onnxruntime")
import onnx  # noqa: E402

from eomt import build_model  # noqa: E402
from eomt.config import AuxHeadSpec  # noqa: E402
from eomt.engine.onnx import MAX_GAP, export, gaps, session  # noqa: E402
from eomt.postprocess import query_scores  # noqa: E402

IMGSZ = 112
HEADS = [AuxHeadSpec("grade", 3, {0: "a", 1: "b", 2: "c"}), AuxHeadSpec("size", 1, regression=True, log=True, mean=2.0, std=1.5)]


def _model(**kw):
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=IMGSZ, aux_heads=HEADS, fpn_scales=(2.0, 1.0, 0.5),
                    detail_branch={"width": 16, "fine": True, "upscale": True, "deform": True}, **kw).eval()
    for p in m.parameters():
        p.data += 0.02 * torch.randn_like(p)
    m.rect = True
    return m


def _ops(path) -> set[str]:
    return {n.op_type for n in onnx.load(path, load_external_data=False).graph.node}


def test_a_slimmed_model_in_two_shapes_that_share_their_weights(tmp_path):
    m = _model(arch={"layers": [1536, 768, 0] + [1536] * 8, "fpn_blocks": [0, 3]}, names={0: "cat", 1: "dog"})
    m.inference = {"max_det": 20, "score": "quality", "conf_thres": 0.4}
    rep = export(m, tmp_path, shapes=[(84, 112), (112, 84)])
    assert [Path(g["path"]).name for g in rep["graphs"]] == ["112x84.onnx", "84x112.onnx"] and not rep["refused"]
    assert sum(p.stat().st_size for p in tmp_path.glob("*.onnx")) < 0.2 * (tmp_path / "weights.bin").stat().st_size
    x = torch.randn(1, 3, 84, 112, generator=torch.Generator().manual_seed(3))
    names = ["scores", "masks", "attr_grade", "attr_size", "query"]
    got = dict(zip(names, map(torch.as_tensor, session(rep["graphs"][0]["path"]).run(names, {"image": x.numpy()}))))
    with torch.no_grad():
        out = m(x)
    score, label = query_scores(*(out[k][0] for k in ("class_queries_logits", "masks_queries_logits", "quality_logits")))
    at = got["query"].long()
    assert at.tolist() == score.topk(20).indices.tolist()  # the 20 best queries, best first
    torch.testing.assert_close(got["scores"].amax(1), score[at], atol=1e-4, rtol=0)
    assert got["scores"].argmax(1).tolist() == label[at].tolist()
    torch.testing.assert_close(got["masks"], out["masks_queries_logits"][0][at], atol=2e-3, rtol=2e-3)
    aux = out["aux_queries_logits"]
    torch.testing.assert_close(got["attr_grade"], aux["grade"][0][at].softmax(-1), atol=1e-4, rtol=0)
    torch.testing.assert_close(got["attr_size"], out["aux_queries_values"]["size"][0][at], atol=1e-3, rtol=1e-3)
    meta = {p.key: p.value for p in onnx.load(rep["graphs"][0]["path"], load_external_data=False).metadata_props}
    meta = json.loads(meta["eomt"])
    assert str(Path(__file__).parents[1]).encode() not in Path(rep["graphs"][0]["path"]).read_bytes()  # no path of this machine
    assert (meta["height"], meta["width"], meta["max_det"], meta["conf_thres"]) == (84, 112, 20, 0.4)
    assert meta["names"] == {"0": "cat", "1": "dog"} and [a["name"] for a in meta["attributes"]] == ["grade", "size"]


def test_boxes_and_a_graph_that_strays(tmp_path):
    m = _model(family="detect", box_maps=True)
    rep = export(m, tmp_path / "boxes", shapes=[(112, 112)], max_det=10)
    graph = rep["graphs"][0]["path"]
    assert len(rep["graphs"]) == 1 and set(rep["graphs"][0]["gaps"]) == {"query", "scores", "boxes", "attr_grade", "attr_size"}
    # a phone's GPU leaves the arithmetic of the first two's indices to the CPU, and takes four times as long for the third
    assert not _ops(graph) & {"ArgMax", "GatherElements", "Einsum"}
    run = ort.SessionOptions()
    run.optimized_model_filepath = str(tmp_path / "run.onnx")
    ort.InferenceSession(graph, run)
    assert "Erf" not in _ops(run.optimized_model_filepath)  # each GELU runs as one operation
    with pytest.raises(ValueError, match="112x112.onnx"):  # which reads the weights.bin that this export would write
        export(m, tmp_path / "boxes", shapes=[(84, 112)], max_det=10)
    session(graph)
    assert len(export(m, tmp_path / "boxes", shapes=[(112, 112)], max_det=5)["graphs"]) == 1  # the same shapes, again
    rep = export(m, tmp_path / "none", shapes=[(112, 112)], max_det=10, dtype="fp16", max_gap=1e-9)
    assert not rep["graphs"] and len(rep["refused"]) == 1 and not list((tmp_path / "none").iterdir())  # nothing is left


def test_the_gap_is_that_of_the_median_query():
    ref = {"scores": torch.tensor([[0.004, 0.001]] * 5), "boxes": torch.full((5, 4), 0.5), "attr_grade": torch.full((5, 3), 1 / 3),
           "attr_size": torch.full((5,), 40.0), "query": torch.arange(5)}
    out = {k: v.clone() for k, v in ref.items()}
    for k in ("scores", "boxes", "attr_grade", "attr_size"):
        out[k][0] = 1.0  # one that sees another thing
    assert not any(gaps(ref, out).values())
    out["scores"] = ref["scores"] * 0.95  # all of them, in proportion: small scores too
    out["attr_grade"][:, 1] += 0.03
    far = gaps(ref, out)
    assert far["scores"] > MAX_GAP and far["attr_grade"] > MAX_GAP and far["boxes"] == far["attr_size"] == 0
    out["boxes"][3, 1] = float("nan")
    assert gaps(ref, out)["boxes"] != gaps(ref, out)["boxes"]
