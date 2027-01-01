"""TensorRT engines for EoMT models (optional extra: ``pip install "attr-eomt[tensorrt]"``).

The same network, its passes run by NVIDIA TensorRT in float16: ~1.9x faster on the model, ~1.7x on predict's calls.
:func:`install` builds one engine per input shape a use needs (:func:`plan` lists them), checks each against PyTorch
on a seeded probe, and swaps the model's ``forward`` for a dispatcher: an input an engine takes runs there, anything
else runs in PyTorch as before. :func:`uninstall` restores the model.

Engines are float16 (TensorRT has no bfloat16 kernel for the FPN's transposed convolution), with the ViT blocks' linear
layers in INT8 where the checkpoint has their ranges (:mod:`eomt.engine.int8`), built with attention
decomposed (torch-tensorrt 2.11 otherwise splits the model at the FPN cross-attention and the pieces come out wrong
without an error), with a timing cache, and kept on disk per GPU model and TensorRT version (:func:`default_cache_dir`):
one file per engine (about the size of the model's float16 weights), keyed by the model's weights and attr-eomt's
version, so the next :func:`install` of the same model loads it in seconds instead of building it for a minute. Every
engine, built or loaded, is checked against PyTorch before it is used. (torch-tensorrt's own engine cache needs
refittable engines, and its refit cannot map the transposed convolution's bias.)

Checked with torch-tensorrt 2.11 (TensorRT 10.15), 2.12 (10.16), 2.14 (11.1) and 2.15 with TensorRT 11.5. TensorRT
11.4, the one torch-tensorrt 2.15 installs, can build wrong engines of a model with the pixel-detail branch (right
again with the engine's intermediate tensors made outputs: one of its layer fusions): it is not used
(:data:`BAD_TENSORRT`), and the message says how to put 11.5 in its place.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import copy
import gc
import hashlib
import importlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from .._log import LOG
from ..preprocess import rect_canvas

#: An engine whose class logits stray from PyTorch float16's on a seeded probe by more than this share of their
#: largest magnitude is refused. Right engines measured 0.004-0.035; engines the compiler built wrong 0.46-0.54 or NaN.
MAX_GAP = 0.1
#: An engine whose mask logits stray from PyTorch float16's on the probe by more than this share of their mean magnitude
#: (mean absolute difference over mean absolute value) is refused too: the class logits do not see the pixel-detail
#: branch, which only feeds the masks. Right engines measured 0.004-0.005; the branch's 368 px step left out, 0.03-0.04.
MAX_MASK_GAP = 0.02
#: The same limit for the boxes of the detect family: the median over the queries of how far the side or the centre of a box is
#: that strays most, as a share of the input's side (0.6 px at 644 px).
#: Right engines measured up to 3e-4; those with boxes half a cell of the map off, which cost 0.1 of box mAP, 3.5e-3 and more.
MAX_BOX_GAP = 1e-3
#: An engine whose other outputs (attribute heads, quality logits, query and photo embeddings) stray from PyTorch
#: float16's on the probe by more than this share of their mean magnitude, the largest over them, is refused too.
#: Right engines measured 0.007-0.013 (models with four attribute heads, single-photo and multiview).
MAX_OTHER_GAP = 0.05
#: How far INT8 itself may take the outputs on the probe, by the same measures: noise, on which it strays more than on photos.
#: Right ones measured up to 0.26, 0.19 and 0.45.
MAX_INT8_GAPS = {"gap": 0.5, "mask_gap": 0.5, "other_gap": 1.0}
#: INT8 is the default from this width of the ViT's tokens on, a B's: an S gains 3 % (RTX 3090).
INT8_FROM = 768
#: The outputs an engine must give finite values for.
_CHECKED = ("class_queries_logits", "masks_queries_logits", "pred_boxes")
#: Keyword arguments a set engine understands; any other keyword sends the call to PyTorch.
_SET_KWARGS = {"set_ids", "one_set"}
#: The environment variable that compiles every checkpoint :class:`eomt.EoMT` loads (read by :func:`setting`).
ENV = "EOMT_TENSORRT"

_ON, _OFF = {"1", "on", "true", "yes"}, {"", "0", "off", "false", "no", "none"}


def _flag(key: str, value) -> bool:
    if isinstance(value, bool):
        return value
    word = str(value).strip().lower()
    if word in _ON | _OFF:
        return word in _ON
    raise ValueError(f"tensorrt {key}={value!r}: on or off")


def _whole(key: str, value) -> int:
    if not isinstance(value, bool):
        try:
            return int(str(value).strip())
        except ValueError:
            pass
    raise ValueError(f"tensorrt {key}={value!r}: a whole number")


def _tta(key: str, value):
    """``augment`` / ``tiles``: on / off or a mapping (:class:`eomt.tta.TTAConfig`), and for tiles a tile size."""
    if isinstance(value, dict):
        return dict(value)
    if key == "tiles" and not isinstance(value, bool) and str(value).strip().isdigit() and int(value) > 1:
        return int(value)
    return _flag(key, value)


def _sets(key: str, value):
    """``sets``: on / off, or the set sizes: ``4``, ``"2+4"``, ``"2-4"``, ``[2, 3, 4]``."""
    if isinstance(value, (list, tuple)):
        return tuple(_whole(key, v) for v in value)
    if isinstance(value, bool) or str(value).strip().lower() in _ON | _OFF:
        return _flag(key, value)
    text = str(value).strip()
    if re.fullmatch(r"\d+-\d+", text):
        lo, hi = map(int, text.split("-"))
        return tuple(range(lo, hi + 1))
    if re.fullmatch(r"\d+(\+\d+)*", text):
        return tuple(int(v) for v in text.split("+"))
    raise ValueError(f"tensorrt {key}={value!r}: on, off, or set sizes such as 4, 2+4 or 2-4")


def _gap(key: str, value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"tensorrt {key}={value!r}: a number") from None


#: How each key of a setting is read: :meth:`eomt.EoMT.compile`'s keyword arguments.
_KEYS = {"imgsz": _whole, "batch": _whole, "augment": _tta, "tiles": _tta, "max_image_side": _whole, "sets": _sets,
         "int8": _flag, "cache_dir": lambda key, value: str(value), "max_gap": _gap, "max_mask_gap": _gap}


def setting(value) -> dict | None:
    """A TensorRT setting, in whatever form a service keeps it, as :meth:`eomt.EoMT.compile`'s keyword arguments; None
    means off. The keys are ``compile``'s (``imgsz``, ``batch``, ``augment``, ``tiles``, ``max_image_side``, ``sets``,
    ``int8``, ``cache_dir``, ``max_gap``, ``max_mask_gap``); the forms:

    - off: ``None``, ``False``, ``0``, ``""``, ``"0"``, ``"off"``, ``"false"``, ``"no"``, ``"none"``;
    - on with ``compile``'s defaults: ``True``, ``1``, ``"1"``, ``"on"``, ``"true"``, ``"yes"``;
    - a mapping (a service's YAML or JSON): ``{"batch": 1, "tiles": True, "max_image_side": 2048}``;
    - a string (an environment variable): ``"batch=1,tiles=on,max_image_side=2048,sets=2-4"`` (commas or spaces
      between the pairs), or the mapping as JSON.

    An unknown key or a value of the wrong kind raises ValueError, so a typo stops the service instead of leaving it in
    PyTorch without a word."""
    if value is None or isinstance(value, bool):
        return {} if value else None
    if isinstance(value, int) and value in (0, 1):  # a YAML or JSON 1 / 0
        return {} if value else None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in _ON | _OFF:
            return {} if text.lower() in _ON else None
        if text.startswith("{"):
            value = json.loads(text)
        else:
            pairs = [p for p in re.split(r"[,\s]+", text) if p]
            if not all("=" in p for p in pairs):
                raise ValueError(f"tensorrt setting {value!r}: on, off, key=value pairs or JSON")
            value = dict(p.split("=", 1) for p in pairs)
    if not isinstance(value, dict):  # ValueError like every other wrong setting, whatever is wrong with it
        raise ValueError(f"tensorrt setting {value!r}: on, off, a mapping, key=value pairs or JSON")  # noqa: TRY004
    value = {str(k).strip(): v for k, v in value.items()}
    unknown = sorted(set(value) - set(_KEYS))
    if unknown:
        raise ValueError(f"tensorrt setting: unknown key(s) {unknown}; the keys are {sorted(_KEYS)}")
    return {k: _KEYS[k](k, v) for k, v in value.items() if v is not None}  # None: compile's default


def report(model: torch.nn.Module) -> dict | None:
    """The :func:`install` report of the engines ``model`` runs through, None when it runs in PyTorch: for a service's
    log or operating point (the engines are float16, so the scores move as between bfloat16 and float32)."""
    return model.__dict__.get("_tensorrt_report")


@dataclass(frozen=True)
class EngineShape:
    """The inputs one engine takes: ``side`` x ``side`` images (or, a pair, ``(height, width)``: a model of rectangular
    inputs), ``min_batch`` to ``max_batch`` of them, its kernels picked for ``opt_batch`` (default ``max_batch``); or,
    with ``set_size``, exactly that many photos of one multiview set (cross-view sublayers on). ``trunk``: of the ViT
    blocks before the queries only, one photo at a time: what the photos of a set take when each has its own shape, the
    rest of their pass in PyTorch."""

    side: int | tuple[int, int]
    max_batch: int = 1
    min_batch: int = 1
    opt_batch: int | None = None
    set_size: int | None = None
    trunk: bool = False

    def __post_init__(self) -> None:
        if self.trunk and (self.min_batch, self.max_batch, self.opt_batch, self.set_size) != (1, 1, None, None):
            raise ValueError("a trunk engine takes one photo at a time: leave the batch fields and set_size out")
        if self.set_size is not None:
            if self.set_size < 2:
                raise ValueError(f"set_size {self.set_size}: a multiview set has 2 photos or more")
            if (self.min_batch, self.max_batch, self.opt_batch) != (1, 1, None):
                raise ValueError("a set engine takes exactly set_size photos: leave the batch fields out")
            return
        if not 1 <= self.min_batch <= self.opt <= self.max_batch:
            raise ValueError(f"needs 1 <= min_batch <= opt_batch <= max_batch, got {self}")
        if self.min_batch < self.max_batch and self.opt == 1:
            # torch.export always specializes a dimension of size 1: a dynamic batch needs an example above 1
            raise ValueError("a dynamic batch needs opt_batch >= 2; build a separate 1-photo engine")

    @property
    def hw(self) -> tuple[int, int]:
        """The height and width of the images."""
        return (self.side, self.side) if isinstance(self.side, int) else self.side

    @property
    def opt(self) -> int:
        """The batch the kernels are picked for (and the probe's)."""
        return self.set_size or self.opt_batch or self.max_batch

    @property
    def batches(self) -> tuple[int, int]:
        """The smallest and largest batch taken."""
        return (self.set_size, self.set_size) if self.set_size else (self.min_batch, self.max_batch)

    def takes(self, x: torch.Tensor, kw: dict) -> bool:
        """Whether this engine runs a call with input ``x`` and keyword arguments ``kw``."""
        n, _, h, w = x.shape
        if self.trunk or (h, w) != self.hw:
            return False
        if self.set_size is None:
            return not kw and self.min_batch <= n <= self.max_batch
        return n == self.set_size and _one_set(kw, n)

    def __str__(self) -> str:
        side = self.side if isinstance(self.side, int) else f"{self.side[1]}x{self.side[0]}"  # width x height
        if self.set_size:
            return f"{side}px set of {self.set_size}"
        if self.trunk:
            return f"{side}px in a set"
        span = f"{self.min_batch}-{self.max_batch}" if self.max_batch > self.min_batch else f"{self.min_batch}"
        return f"{side}px x{span}"


def _one_set(kw: dict, n: int) -> bool:
    """Whether a call's keyword arguments ask for one multiview set of all its ``n`` photos and nothing else:
    ``one_set=True``, or ``set_ids`` all equal (what ``predict_set`` sends)."""
    if set(kw) - _SET_KWARGS:
        return False
    if kw.get("one_set"):
        return True
    ids = kw.get("set_ids")
    if ids is None:
        return False
    ids = torch.as_tensor(ids).flatten()
    return ids.numel() == n and bool((ids == ids[0]).all())


def _no_group(kw: dict, n: int, xview: bool) -> bool:
    """Whether a call's set arguments form no cross-view group, so that it computes what the plain call does: a model
    without cross-view sublayers, or every photo alone in its set (one photo; ``set_ids`` all different)."""
    if not kw or set(kw) - _SET_KWARGS:
        return False
    if not xview:
        return True
    if kw.get("one_set"):
        return n == 1
    ids = kw.get("set_ids")
    if ids is None:
        return True
    ids = torch.as_tensor(ids).flatten()
    return ids.numel() == n and ids.unique().numel() == n


def _minor(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", version)[:2])


# TensorRT versions not used, and why: a package cannot pin around them (each torch-tensorrt pins its own TensorRT
# range, so a requirement outside it makes pip fail, or go back to an old torch).
BAD_TENSORRT = {
    (11, 4): ("TensorRT {v} (torch-tensorrt 2.15's) builds wrong engines of models with the pixel-detail branch: "
              'pip install "tensorrt-cu13==11.5.0.63" (pip warns that torch-tensorrt asks for 11.4; 11.5 builds them '
              "right and as fast), or use torch 2.14 with torch-tensorrt 2.14"),
}


def available(device) -> tuple[bool, str]:
    """Whether engines can be built for ``device``, and if not why: a CUDA device, torch-tensorrt installed, built for
    the installed torch's minor version, and a TensorRT not in :data:`BAD_TENSORRT`."""
    if torch.device(device).type != "cuda":
        return False, f"no CUDA device ({device})"
    try:  # in a thread of its own: a package that it imports keeps the calls it was imported from, and with them the first model
        with ThreadPoolExecutor(1) as pool:
            torch_tensorrt = pool.submit(importlib.import_module, "torch_tensorrt").result()
    except ImportError:
        return False, 'torch-tensorrt is not installed: pip install "attr-eomt[tensorrt]" (the one matching your torch)'
    if _minor(torch_tensorrt.__version__) != _minor(torch.__version__):
        want = ".".join(map(str, _minor(torch.__version__)))
        return False, (f"torch-tensorrt {torch_tensorrt.__version__} is for another torch than {torch.__version__}: "
                       f"install torch-tensorrt {want}.* from torch's CUDA index")
    try:
        import tensorrt
    except ImportError:  # torch-tensorrt imports it: only a stand-in torch-tensorrt comes without
        return True, ""
    bad = BAD_TENSORRT.get(_minor(tensorrt.__version__))
    return (False, bad.format(v=tensorrt.__version__)) if bad else (True, "")


def default_cache_dir(device, root=None) -> Path:
    """Where engines are kept: under ``root`` (a ``cache_dir`` given; default ``$EOMT_TENSORRT_CACHE``, else
    ``~/.cache/attr-eomt/tensorrt``), one folder per GPU model and TensorRT / torch-tensorrt versions (an engine fits
    only those), so machines and upgrades sharing a root never load each other's engines."""
    import torch_tensorrt

    try:
        import tensorrt

        trt_version = tensorrt.__version__
    except ImportError:  # only a stand-in torch-tensorrt comes without
        trt_version = "unknown"
    root = Path(root or os.environ.get("EOMT_TENSORRT_CACHE") or Path.home() / ".cache" / "attr-eomt" / "tensorrt")
    device = torch.device(device)
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        gpu = re.sub(r"[^A-Za-z0-9]+", "-", torch.cuda.get_device_name(device)).strip("-") + f"-sm{major}{minor}"
    else:
        gpu = device.type
    return root / f"{gpu}-trt{trt_version}-torch-tensorrt{torch_tensorrt.__version__}"


def _engine_dir(cache_dir, device) -> tuple[Path, bool]:
    """The folder engines are kept in (made if missing) and whether it can be written. When it cannot (a read-only
    image, no home folder), a temporary one, gone at exit, takes the build's timing cache: the engines then live in
    memory only and the next start builds them again."""
    try:
        path = default_cache_dir(device, cache_dir)
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path):
            pass
        return path, True
    except (OSError, RuntimeError) as e:  # RuntimeError: Path.home() without a home folder
        tmp = Path(tempfile.mkdtemp(prefix="eomt-tensorrt-"))
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)
        LOG.warning(f"[tensorrt] engines not kept on disk ({_why(e)}): each start builds them; set cache_dir or "
                    "$EOMT_TENSORRT_CACHE to a folder that can be written")
        return tmp, False


def _why(e: BaseException) -> str:
    """An exception in one line (a CUDA out-of-memory message runs to several)."""
    first = str(e).strip().splitlines()[0] if str(e).strip() else ""
    return f"{type(e).__name__}: {first[:200]}" if first else type(e).__name__


def fingerprint(model: torch.nn.Module) -> str:
    """What an engine on disk is built from: the model's weights and INT8 ranges (names, shapes, dtypes, bytes) and
    attr-eomt's version (the forward's code), hashed. An installed attr-eomt keeps it from start to start; from a source
    checkout the version names the commit and whether the tree has changes, so a commit builds the engines again."""
    from .. import __version__

    h = hashlib.sha256(str(__version__).encode())
    ranges = {f"{key}.{i}": t for key, found in _ranges(model).items() for i, t in enumerate(found)}
    for name, t in {**model.state_dict(), **ranges}.items():
        t = t.detach().contiguous().reshape(-1)
        h.update(f"{name}:{tuple(t.shape)}:{t.dtype}".encode())
        h.update(t.view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def _file(cache_dir: Path, key: str | None, label: str) -> Path | None:
    if key is None:
        return None
    # .pt2: torch.export's archive, the only name it will save and load without a warning (an error to come)
    return cache_dir / f"{label}-{hashlib.sha256(f'{key}:{label}'.encode()).hexdigest()[:16]}.pt2"


def _strayed(path: Path | None, max_gap: float, max_mask_gap: float) -> dict | None:
    """The gaps of the INT8 engine of ``path`` that strayed at an earlier start, which stay in its place (``.json``) so that it is
    not built again at each one; None without them, or when they are within the limits now."""
    mark = path and path.with_suffix(".json")
    gaps = json.loads(mark.read_text()) if mark and mark.is_file() else None
    return gaps if gaps and not _within(gaps, max_gap, max_mask_gap) else None


def engine_gap(ref: dict, out: dict) -> float:
    """How far an engine's class logits are from the reference's, as a share of the reference's largest magnitude;
    NaN when any of the engine's class or mask logits is not finite."""
    if not all(torch.isfinite(out[k]).all() for k in _CHECKED if k in out):
        return float("nan")
    a, b = ref["class_queries_logits"].float(), out["class_queries_logits"].float()
    return float((a - b).abs().max() / a.abs().max().clamp(min=1e-6))


def mask_gap(ref: dict, out: dict) -> float:
    """How far an engine's mask logits are from the reference's: the mean absolute difference as a share of the reference's
    mean magnitude; NaN when any of them is not finite. Of the detect family's boxes, the largest difference in each and the
    median of those (on noise, a few queries see another thing for nothing), on the masks' scale: :data:`MAX_BOX_GAP` is
    :data:`MAX_MASK_GAP`."""
    key = "pred_boxes" if "pred_boxes" in ref else "masks_queries_logits"
    a, b = ref[key].float(), out[key].float()
    if not torch.isfinite(b).all():
        return float("nan")
    if key == "pred_boxes":
        return float((a - b).abs().amax(-1).median()) * MAX_MASK_GAP / MAX_BOX_GAP
    return float((a - b).abs().mean() / a.abs().mean().clamp(min=1e-6))


def _floats(out: dict) -> dict:
    """The floating-point tensors of a model output by name, the attribute heads' dicts flattened (``"aux_queries_logits
    .<head>"``)."""
    flat = {}
    for k, v in out.items():
        for name, t in (v.items() if isinstance(v, dict) else [(None, v)]):
            if torch.is_tensor(t) and t.is_floating_point():
                flat[k if name is None else f"{k}.{name}"] = t
    return flat


def other_gap(ref: dict, out: dict) -> float:
    """How far an engine's other outputs (attribute heads, quality logits, query and photo embeddings: what scores,
    attributes and links read) are from the reference's: the largest, over them, of the mean absolute difference as a
    share of the reference's mean magnitude; NaN when any of them is not finite or missing (0 with none)."""
    a, b = _floats(ref), _floats(out)
    worst = 0.0
    for k, t in a.items():
        if k in _CHECKED:
            continue
        if k not in b or not torch.isfinite(b[k]).all():
            return float("nan")
        r, o = t.float(), b[k].float()
        worst = max(worst, float((r - o).abs().mean() / r.abs().mean().clamp(min=1e-6)))
    return worst


def _gaps(ref: dict, out: dict, exact: dict | None = None) -> dict:
    """``exact``: with the outputs ``ref`` of an INT8 copy, those of the model itself: ``"int8"``, how far INT8 takes them."""
    gaps = {"gap": engine_gap(ref, out), "mask_gap": mask_gap(ref, out), "other_gap": other_gap(ref, out)}
    return gaps if exact is None else {**gaps, "int8": _gaps(exact, ref)}


def _rounded(gaps: dict) -> dict:
    return {k: _rounded(v) if isinstance(v, dict) else round(v, 4) for k, v in gaps.items()}


def _within(gaps: dict, max_gap: float, max_mask_gap: float) -> bool:
    """Whether an engine is as close to its PyTorch copy as it should: within the limits, or in INT8 within twice the distance
    from that copy to the model. The smallest difference can round to another step, so a right engine may be about as far. That
    distance has its own limits, :data:`MAX_INT8_GAPS`."""
    limits, own = {"gap": max_gap, "mask_gap": max_mask_gap, "other_gap": MAX_OTHER_GAP}, gaps.get("int8", {})
    return all(gaps[k] <= max(limit, 2 * own.get(k, 0.0)) and own.get(k, 0.0) <= MAX_INT8_GAPS[k]
               for k, limit in limits.items())  # NaN: no


def _refusal(name, gaps: dict, max_gap: float, max_mask_gap: float) -> str:
    return (f"[tensorrt] engine {name} off PyTorch by {gaps['gap']:.3f} in the class logits (limit {max_gap}), "
            f"{gaps['mask_gap']:.3f} in the masks (limit {max_mask_gap}) and {gaps['other_gap']:.3f} in the other "
            f"outputs (limit {MAX_OTHER_GAP}): not used")


def _ranges(model: torch.nn.Module) -> dict:
    """The INT8 ranges that ``model``'s checkpoint has (:func:`eomt.engine.int8.measure`)."""
    return (getattr(model, "meta", None) or {}).get("int8") or {}


def _low(model: torch.nn.Module, int8: bool) -> torch.nn.Module:
    """The copy of ``model`` that its engines are built from: in float16 and, with ``int8``, the linear layers of its ViT blocks
    in INT8 (:mod:`eomt.engine.int8`)."""
    if not int8:
        return copy.deepcopy(model).half().eval()
    from .int8 import rounded, teach_tensorrt

    teach_tensorrt()
    return rounded(model)


def _exact(model: torch.nn.Module, x: torch.Tensor, *, one_set: bool) -> dict:
    """What ``model`` itself gives for ``x``, in PyTorch and its own precision."""
    dtype = next(model.parameters()).dtype
    with torch.autocast(x.device.type, enabled=False):
        return type(model).forward(model, x.to(dtype), one_set=one_set)


class _OneSet(torch.nn.Module):
    """The model on one multiview set of all its input photos: what a set engine is built from."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> dict:
        return self.model(x, one_set=True)


def build(model: torch.nn.Module, shape: EngineShape, *, cache_dir, workspace_gb: int = 4,
          key: str | None = None, max_gap: float = MAX_GAP,
          max_mask_gap: float = MAX_MASK_GAP, int8: bool = False) -> tuple[object, dict, bool]:
    """A float16 engine of ``model`` (``int8``: :func:`_low`) for the inputs ``shape`` describes, its gaps to PyTorch (the same
    copy) on a seeded probe of the optimal shape (``{"gap"``: :func:`engine_gap`, ``"mask_gap"``: :func:`mask_gap`}),
    and whether it was loaded from ``cache_dir`` (``key``: the model's :func:`fingerprint`; None = neither load nor
    keep it; kept only within ``max_gap`` and ``max_mask_gap``). A trunk's gaps are of the whole pass, the rest of it in
    PyTorch. ``model`` itself is left as it was.

    How far INT8 itself takes the outputs would hide a wrong engine, so a new one is built in float16 first, where the
    limits are strict: if that one strays, it is what comes back. One in INT8 that strayed at an earlier start does not come back
    (None): its gaps do (:func:`_strayed`)."""
    (lo, hi), opt = shape.batches, shape.opt
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    specs, path = [_spec(lo, opt, hi, 3, *shape.hw)], _file(
        cache_dir, key, f"{shape}".replace(" ", "_") + f"_opt{opt}" + "_int8" * int8)
    if int8 and (gaps := _strayed(path, max_gap, max_mask_gap)):
        return None, gaps, True
    if int8 and not (path and path.is_file()):
        right = build(model, shape, cache_dir=cache_dir, workspace_gb=workspace_gb, max_gap=max_gap, max_mask_gap=max_mask_gap)
        if not _within(right[1], max_gap, max_mask_gap):
            return right
        del right
    low = _low(model, int8)
    net = _Trunk(copy.deepcopy(low)) if shape.trunk else _OneSet(low) if shape.set_size else low
    device = next(low.parameters()).device
    seed = torch.Generator(device=device).manual_seed(0)
    probe = torch.randn(opt, 3, *shape.hw, generator=seed, device=device).half()
    with torch.no_grad():
        # before the build: offload_module_to_cpu moves the module off the GPU
        ref = low(probe) if shape.trunk else net(probe)
        exact = _exact(model, probe, one_set=shape.set_size is not None) if int8 else None
        engine, loaded = _compile(net, specs, cache_dir, workspace_gb, path)
        gaps = _gaps(ref, low(probe, trunk=engine(probe)) if shape.trunk else engine(probe), exact)
    if _within(gaps, max_gap, max_mask_gap):
        if not loaded:
            _keep(engine, specs, path)
    elif int8 and path:
        path.with_suffix(".json").write_text(json.dumps(gaps))
    return engine, gaps, loaded


@dataclass(frozen=True)
class SplitShape:
    """Split engines at ``side`` for batches and sets: one trunk engine for 2..``max_batch`` photos (kernels picked
    for ``opt_batch``), a head engine for 2..``head_batch`` independent photos (0: none) and one head engine per size
    in ``set_sizes`` (one set of exactly that many photos). Single photos keep their whole-model engine."""

    side: int
    max_batch: int
    opt_batch: int
    head_batch: int = 0
    set_sizes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not 2 <= self.opt_batch <= self.max_batch:
            raise ValueError(f"needs 2 <= opt_batch <= max_batch (the trunk's batch is dynamic), got {self}")
        if self.head_batch == 1 or self.head_batch > self.max_batch or any(not 2 <= k <= self.max_batch
                                                                           for k in self.set_sizes):
            raise ValueError(f"head batches and set sizes must lie in 2..max_batch, got {self}")


class _Trunk(torch.nn.Module):
    """``encode_trunk``: the ViT blocks before the query blocks, each photo on its own (any batch)."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.eomt.encode_trunk(x)


class _Head(torch.nn.Module):
    """The rest of the forward from the trunk's hidden states: query blocks, FPN bank, cross-view sublayers (one set
    of all the photos when ``one_set``), mask and attribute heads."""

    def __init__(self, model: torch.nn.Module, one_set: bool):
        super().__init__()
        self.model, self.one_set = model, one_set

    def forward(self, x: torch.Tensor, hidden: torch.Tensor) -> dict:
        return self.model(x, trunk=hidden, one_set=self.one_set)


def _compile(net, specs: list, cache_dir: Path, workspace_gb: int, path: Path | None = None) -> tuple[object, bool]:
    """``net`` compiled for ``specs``, and whether it came from ``path`` (an engine :func:`_keep` stored after an
    earlier build passed its check). A file that does not load is built again."""
    import torch_tensorrt

    if path is not None and path.is_file():
        try:
            return _shared_memory(torch_tensorrt.load(str(path)).module()), True
        except Exception as e:  # noqa: BLE001 - a partial or foreign file: build it again
            LOG.warning(f"[tensorrt] {path.name} does not load ({type(e).__name__}): built again")
    engine = torch_tensorrt.compile(
        net, ir="dynamo", inputs=specs, min_block_size=1, workspace_size=workspace_gb << 30,
        decompose_attention=True,  # one engine; 2.11 would split at the FPN cross-attention and come out wrong
        offload_module_to_cpu=True,  # the build fits next to other GPU jobs
        timing_cache_path=str(cache_dir / "timing_cache.bin"))  # never the shared default
    return _shared_memory(engine), False


def _shared_memory(engine):
    """``engine`` taking its working memory from PyTorch's allocator at each call instead of holding its own for good,
    so a model's engines share it (and with PyTorch): measured on an RTX 5090, EoMT-L's two engines 5.7 -> 2.9 GB on
    the GPU, a multiview model's six 9.5 -> 3.8 GB, at the same speed and with bit-identical outputs. A torch-tensorrt
    without the switch leaves the engine as it is."""
    for mod in engine.modules() if isinstance(engine, torch.nn.Module) else ():
        if callable(getattr(type(mod), "use_dynamically_allocated_resources", None)):  # a TorchTensorRTModule
            mod.use_dynamically_allocated_resources(True)
            continue
        for value in list(vars(mod).values()):  # a loaded engine: its C++ engine objects
            if isinstance(value, torch.ScriptObject):
                try:
                    value.use_dynamically_allocated_resources(True)
                except (AttributeError, RuntimeError):
                    pass
    return engine


def _keep(engine, specs: list, path: Path | None) -> None:
    """Store a built engine that passed its check at ``path`` (written whole to a file of its own, then renamed;
    replaces a file that did not load)."""
    if path is None:
        return
    import torch_tensorrt

    tmp = path.with_name(f"{path.stem}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp.pt2")  # processes starting together
    try:
        torch_tensorrt.save(engine, str(tmp), output_format="exported_program", arg_inputs=specs, retrace=True)
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001 - the engine still runs; only the next install builds it again
        tmp.unlink(missing_ok=True)
        LOG.warning(f"[tensorrt] engine not kept on disk ({type(e).__name__}: {e}); the next install builds it")
    finally:
        with contextlib.suppress(ImportError, AttributeError):  # private to torch: as its version has it
            _drop_copies()


def _drop_copies() -> None:
    """Let go of the copies of engines that torch.export makes on the GPU when it saves one: torch 2.11 holds on to them, and an
    engine just built took twice the memory of the same one loaded from disk."""
    from torch._library import fake_class_registry

    for o in gc.get_objects():
        if type(o) is fake_class_registry.FakeScriptObject:
            object.__setattr__(o, "real_obj", None)


def _spec(lo: int, opt: int, hi: int, *rest: int):
    import torch_tensorrt

    return torch_tensorrt.Input(min_shape=(lo, *rest), opt_shape=(opt, *rest), max_shape=(hi, *rest),
                                dtype=torch.float16)


def build_split(model: torch.nn.Module, shape: SplitShape, *, cache_dir, workspace_gb: int = 4,
                max_gap: float = MAX_GAP, max_mask_gap: float = MAX_MASK_GAP, key: str | None = None,
                int8: bool = False) -> dict:
    """The engines ``shape`` describes; each head is checked through the trunk engine against PyTorch float16 on a
    seeded probe, and kept only within ``max_gap`` and ``max_mask_gap``. Returns ``{"side", "max_batch", "trunk",
    "heads": [(set_size or None, max_batch, engine, gaps)], "passed": [(name, gaps)], "failed": [(name, gaps)],
    "loaded": bool}`` (``gaps`` as :func:`build`'s); ``trunk`` is None when no head passed (a wrong trunk fails them
    all). ``key`` and ``int8`` as in :func:`build`: if any of the float16 engines strays, they are what comes back."""
    s, hi, opt, kind = shape.side, shape.max_batch, shape.opt_batch, "_int8" * int8
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = ([(None, shape.head_batch)] if shape.head_batch else []) + [(k, k) for k in shape.set_sizes]
    trunk_path = _file(cache_dir, key, f"{s}px_trunk_x2-{hi}_opt{opt}{kind}")
    paths = {k: _file(cache_dir, key, (f"{s}px_head_set{k}" if k else f"{s}px_head_x2-{n}") + kind) for k, n in jobs}
    names = {k: f"{s}px set of {k}" if k else f"{s}px x2-{n} (split)" for k, n in jobs}
    if int8 and (off := [(names[k], gaps) for k, path in paths.items() if (gaps := _strayed(path, max_gap, max_mask_gap))]):
        return {"side": s, "max_batch": hi, "trunk": None, "heads": [], "passed": [], "failed": off, "loaded": True}
    if int8 and not all(path and path.is_file() for path in (trunk_path, *paths.values())):
        right = build_split(model, shape, cache_dir=cache_dir, workspace_gb=workspace_gb, max_gap=max_gap,
                            max_mask_gap=max_mask_gap)
        if right["failed"]:
            return right
        del right
    low = _low(model, int8)
    device = next(low.parameters()).device
    seed = torch.Generator(device=device).manual_seed(0)
    probe = torch.randn(hi, 3, s, s, generator=seed, device=device).half()
    with torch.no_grad():
        tokens, hidden = low.eomt.encode_trunk(probe[:1]).shape[1:]
        refs = {k: low(probe[:n], one_set=k is not None) for k, n in jobs}  # before any build moves a copy off the GPU
        trunk_specs = [_spec(2, opt, hi, 3, s, s)]
        trunk, trunk_loaded = _compile(_Trunk(copy.deepcopy(low)), trunk_specs, cache_dir, workspace_gb, trunk_path)
        loaded = trunk_loaded
        heads, passed, failed = [], [], []
        for k, n in jobs:
            lo = n if k else 2
            specs = [_spec(lo, n, n, 3, s, s), _spec(lo, n, n, tokens, hidden)]
            head, got = _compile(_Head(copy.deepcopy(low), one_set=k is not None), specs, cache_dir, workspace_gb,
                                 paths[k])
            loaded = loaded and got
            x = probe[:n]
            gaps = _gaps(refs[k], head(x, trunk(x)), _exact(model, x, one_set=k is not None) if int8 else None)
            name = names[k]
            if _within(gaps, max_gap, max_mask_gap):
                heads.append((k, n, head, gaps))
                passed.append((name, gaps))
                if not got:
                    _keep(head, specs, paths[k])
            else:  # NaN too
                failed.append((name, gaps))
                LOG.warning(_refusal(name, gaps, max_gap, max_mask_gap))
                if int8 and paths[k]:
                    paths[k].with_suffix(".json").write_text(json.dumps(gaps))
    if heads and not trunk_loaded:  # a trunk that served a head that passed
        _keep(trunk, trunk_specs, trunk_path)
    return {"side": s, "max_batch": hi, "trunk": trunk if heads else None, "heads": heads, "passed": passed,
            "failed": failed, "loaded": loaded}


def _split_head(split: dict, n: int, kw: dict):
    """The head engine of ``split`` that takes ``n`` photos with keyword arguments ``kw``, or None."""
    for k, m, engine, _ in split["heads"]:
        if k is not None and n == k and _one_set(kw, n):
            return engine
        if k is None and not kw and 2 <= n <= m:
            return engine
    return None


def _on(device: torch.device):
    """``device`` made the current CUDA device (what TensorRT builds and runs on), nothing for another device."""
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def install(model: torch.nn.Module, shapes, *, cache_dir=None, max_gap: float = MAX_GAP,
            max_mask_gap: float = MAX_MASK_GAP, workspace_gb: int = 4, int8: bool | None = None) -> dict:
    """Run ``model``'s passes through TensorRT engines, one per entry of ``shapes`` (see :func:`plan`), in place.

    Each engine is checked against PyTorch first (:func:`build`) and refused above ``max_gap`` in the class logits or
    ``max_mask_gap`` in the masks, or NaN. A call whose
    input an engine takes (:meth:`EngineShape.takes`) runs there, in float16 outside autocast; any other runs the model
    as before. Without a CUDA device or a matching torch-tensorrt nothing changes (a warning says why).

    Engines are kept in ``cache_dir`` (default :func:`default_cache_dir`), keyed by the model's :func:`fingerprint`:
    the next install of the same model loads them (``"loaded": True``, seconds) and checks them again.

    ``int8``: the linear layers of the ViT blocks in INT8, by the ranges in the model's checkpoint; ``None``: if it has them and
    is wide enough to gain (:data:`INT8_FROM`). An INT8 engine that strays or cannot be built is built again in float16.

    TensorRT never stops the model: an engine whose build fails (e.g. out of GPU memory) is left out (``"failed"``,
    with a warning) and its calls run in PyTorch; a ``cache_dir`` that cannot be written keeps the engines in memory
    only (a warning says so).

    Returns ``{"engines": [{"shape", "int8", "gap", "mask_gap", "other_gap", "build_s", "loaded"}], "refused": [...],
    "failed": [{"shape", "error", "build_s"}], "skipped": reason or None}`` (``"int8"``: ``False``, or how far INT8 itself
    takes the outputs on the probe), and once an engine is in use ``"passes": {"tensorrt": n, "pytorch": n}``, the
    inference passes run since, counted as they run (:func:`report` gives it back later).
    """
    device = next(model.parameters()).device
    report = {"engines": [], "refused": [], "failed": [], "skipped": None}
    ranges = _ranges(model)
    if int8 is None:  # the first are those of a channel each
        int8 = bool(ranges) and len(next(iter(ranges.values()))[0]) >= INT8_FROM
    elif int8 and not ranges:
        raise ValueError("int8: this checkpoint has no ranges to run in INT8 by; EoMT.slim measures them (with faster=0, "
                         "that alone)")
    ok, why = available(device)
    if not ok:
        LOG.warning(f"[tensorrt] {why}: the model runs in PyTorch")
        report["skipped"] = why
        return report
    uninstall(model)
    cache_dir, keep = _engine_dir(cache_dir, device)
    if device.type == "cuda":
        free_gb = torch.cuda.mem_get_info(device)[0] / 2**30
        if free_gb < workspace_gb + 2:
            LOG.warning(f"[tensorrt] {free_gb:.1f} GB free on {device}: the build may run short, and so may other jobs")
    started, engines, splits, trunks = time.perf_counter(), [], [], {}
    key = fingerprint(model) if keep else None
    todo = [(shape, int8) for shape in dict.fromkeys(shapes)]
    while todo:
        (shape, low), t = todo.pop(0), time.perf_counter()
        again = low  # in float16: what INT8 cannot do
        try:
            if isinstance(shape, SplitShape):  # a trunk engine and head engines: multiview sets (the extension below)
                with _on(device):  # built on the model's device, whichever is current
                    split = build_split(model, shape, cache_dir=cache_dir, workspace_gb=workspace_gb,
                                        max_gap=max_gap, max_mask_gap=max_mask_gap, key=key, int8=low)
                took, got = round(time.perf_counter() - t, 1), split["loaded"]
                again = any("int8" in gaps for _, gaps in split["failed"])  # then all of it in float16: one trunk, not two
                for kind, checked in (("engines", split["passed"] * (not again)), ("refused", split["failed"])):
                    report[kind] += [{"shape": name, "int8": False, **_rounded(gaps), "build_s": took, "loaded": got}
                                     for name, gaps in checked]
                if split["heads"] and not again:
                    splits.append(split)
            else:
                with _on(device):
                    engine, gaps, got = build(model, shape, cache_dir=cache_dir, workspace_gb=workspace_gb, key=key,
                                              max_gap=max_gap, max_mask_gap=max_mask_gap, int8=low)
                entry = {"shape": str(shape), "int8": False, **_rounded(gaps),
                         "build_s": round(time.perf_counter() - t, 1), "loaded": got}
                again = "int8" in gaps and not _within(gaps, max_gap, max_mask_gap)
                if _within(gaps, max_gap, max_mask_gap):
                    if shape.trunk:
                        trunks[shape.hw] = engine
                    else:
                        engines.append((shape, engine))
                    report["engines"].append(entry)
                else:  # NaN too
                    report["refused"].append(entry)
                    LOG.warning(_refusal(shape, gaps, max_gap, max_mask_gap))
                    del engine
        except Exception as e:  # noqa: BLE001 - an engine that cannot be built leaves its calls to PyTorch
            report["failed"].append({"shape": str(shape), "int8": low, "error": _why(e),
                                     "build_s": round(time.perf_counter() - t, 1)})
            LOG.warning(f"[tensorrt] engine {shape} not built ({_why(e)})" + ("" if low else ": its calls run in PyTorch"))
        if again:
            LOG.warning(f"[tensorrt] engine {shape}: in float16 instead of INT8")
            todo.insert(0, (shape, False))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if engines or splits or trunks:
        # the class's forward and a weak reference: no cycle through the model, which frees its engines when dropped
        plain, net_ref, told = type(model).forward, weakref.ref(model), set()
        passes = report["passes"] = {"tensorrt": 0, "pytorch": 0}  # the inference passes since, by where they ran
        xview = bool(getattr(model, "xview_cfg", None))

        def forward(*args, **kw):
            net = net_ref()
            x = args[0] if args else kw.get("pixel_values")  # model(x, ...) or model(pixel_values=x, ...)
            if len(args) <= 1 and torch.is_tensor(x) and x.dim() == 4 and not net.training:  # training: PyTorch
                rest = kw if args else {k: v for k, v in kw.items() if k != "pixel_values"}
                n, _, h, w = x.shape
                # set arguments that form no cross-view group (one photo, a model without the sublayers): a plain call
                take = {} if _no_group(rest, n, xview) else rest
                for shape, engine in engines:
                    if shape.takes(x, take):
                        passes["tensorrt"] += 1
                        with torch.autocast(x.device.type, enabled=False), _on(x.device):
                            return engine(x.half())
                for split in splits:  # sets, and batches of independent photos, through the trunk and a head
                    if h == w == split["side"] and 2 <= n <= split["max_batch"]:
                        head = _split_head(split, n, take)
                        if head is not None:
                            passes["tensorrt"] += 1
                            with torch.autocast(x.device.type, enabled=False), _on(x.device):
                                xh = x.half()
                                return head(xh, split["trunk"](xh))
                own = [] if rest.get("trunk") is not None else rest.get("canvas") or []
                if any(tuple(hw) in trunks for hw in own):  # a set's photos, each in its shape: the ViT below the queries

                    def trunk(photos):
                        engine = trunks.get(tuple(photos.shape[-2:]))
                        if engine is None:
                            return net.eomt.encode_trunk(photos)
                        with torch.autocast(x.device.type, enabled=False), _on(x.device):
                            return torch.cat([engine(photo) for photo in photos.half().split(1)]).to(photos.dtype)

                    passes["tensorrt"] += 1
                    return plain(net, x, **{**rest, "trunk": net.eomt.encode_trunk(x, own, trunk)})
                passes["pytorch"] += 1
                call = (n, h, w, _one_set(rest, n), tuple(sorted(rest)))
                if call not in told:  # once per kind of call: a use the engines were not built for
                    told.add(call)
                    what = f"a set of {n} photos" if call[3] else f"{n} photo{'s' * (n > 1)}"
                    LOG.warning(f"[tensorrt] {what} at {h}x{w} px{' with ' + ', '.join(call[4]) if call[4] else ''}: "
                                "no engine takes it, it runs in PyTorch (compile for it: batch, augment / tiles, "
                                "max_image_side, sets)")
            return plain(net, *args, **kw)

        model.forward = forward
        model._tensorrt_report = report
        #: the inputs a model of rectangular ones has an engine for: its photos go to these (eomt.preprocess.rect_inputs)
        model._engine_canvases = tuple(dict.fromkeys(shape.hw for shape, _ in engines if not shape.set_size))
    used = ", ".join(e["shape"] + " INT8" * bool(e["int8"]) + " (from disk)" * e["loaded"] for e in report["engines"]) or "none"
    failed = f"; failed: {len(report['failed'])}" if report["failed"] else ""
    LOG.info(f"[tensorrt] engines in use: {used}; refused: {len(report['refused'])}{failed}; "
             f"{time.perf_counter() - started:.0f} s")
    return report


def uninstall(model: torch.nn.Module) -> None:
    """Back to PyTorch for every pass: the dispatcher and its engines go, or the float16 copy."""
    compiled = "forward" in model.__dict__
    for key in ("forward", "_tensorrt_report", "_engine_canvases"):
        model.__dict__.pop(key, None)
    if compiled:
        gc.collect()  # what torch.compile takes refers to itself: until then, the copy would stay on the GPU


def plan(model: torch.nn.Module, imgsz: int, *, batch: int = 1, tta=None, max_image_side: int | None = None,
         set_sizes=()) -> list:
    """The engines a use needs: one photo at ``imgsz`` (snapped to the patch); with ``batch`` > 1, 2 to ``batch``
    photos; with ``tta`` (an :class:`eomt.tta.TTAConfig`), for each view size of an image up to ``max_image_side``
    (default ``imgsz``) one photo and 2 to its views in one pass (at most ``tta.batch``); with ``set_sizes``, split
    engines at ``imgsz`` (a :class:`SplitShape`: one trunk engine, a head engine per set size, and a head for the
    batches it takes over from the whole-model batch engine). An engine whose batches another one takes is left out.

    A model of rectangular inputs (``model.rect``) takes an engine of each instead at every size of the whole photo: 4:3,
    16:9, 3:4, 9:16 and the square, where any other photo goes, or in the smallest that holds it. The photos of its sets mix
    shapes: with ``set_sizes``, a trunk engine of each shape, for the sets of any size (``EngineShape(trunk=True)``)."""
    ps = int(getattr(model, "patch_size", 14))
    side = max(ps, (int(imgsz) // ps) * ps)

    def whole(size: int) -> list:
        """The inputs a whole photo is predicted on at ``size``."""
        if not getattr(model, "rect", False):
            return [size]
        rects = dict.fromkeys(rect_canvas(h, w, size, ps) for h, w in ((3, 4), (9, 16), (4, 3), (16, 9)))
        return [*(hw for hw in rects if hw != (size, size)), size]

    shapes = [EngineShape(s) for s in whole(side)]
    if batch > 1:
        shapes += [EngineShape(s, max_batch=batch, min_batch=2, opt_batch=batch) for s in whole(side)]
    if tta is not None:
        from ..tta import make_views

        big = max(side, int(max_image_side or side))
        for size, n in collections.Counter(v.size for v in make_views(big, big, side, tta, ps)).items():
            n = min(n, tta.batch)
            if size != side:
                shapes += [EngineShape(s) for s in whole(size)]
            if n > 1:
                shapes.append(EngineShape(size, max_batch=n, min_batch=2, opt_batch=n))
    if set_sizes and getattr(model, "rect", False):
        shapes += [EngineShape(s, trunk=True) for s in whole(side)]
    elif set_sizes:
        sizes = tuple(sorted(set(set_sizes)))
        batched = [x for x in shapes if x.side == side and x.max_batch > 1]
        shapes = [x for x in shapes if x not in batched]
        head_batch = max((x.max_batch for x in batched), default=0)
        top = max(head_batch, *sizes)
        shapes.append(SplitShape(side, max_batch=top, opt_batch=top, head_batch=head_batch, set_sizes=sizes))
    shapes = list(dict.fromkeys(shapes))
    # an engine whose batches another engine of the same size takes too would never run (the first that takes a call
    # runs it): not built
    return [x for x in shapes if not any(_covers(y, x) for y in shapes if y != x)]


def _covers(y, x) -> bool:
    """Whether engine ``y`` takes every batch engine ``x`` takes (both of whole-model batches, of one size)."""
    return (isinstance(x, EngineShape) and isinstance(y, EngineShape) and x.set_size is None and y.set_size is None
            and x.trunk == y.trunk and x.side == y.side and y.min_batch <= x.min_batch and x.max_batch <= y.max_batch)
