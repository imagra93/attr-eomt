"""TensorRT engines (eomt.engine.tensorrt): the dispatcher, the parity check, the plan; then real engines on a GPU."""
import contextlib
import copy
import gc
import importlib.util
import re
import sys
import types
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from eomt.engine import tensorrt as trt
from eomt.engine.tensorrt import EngineShape, engine_gap, install, plan, uninstall
from eomt.tta import TTAConfig


class Tiny(torch.nn.Module):
    """Stands in for an EoMT model: its output dict, and what each call got."""

    patch_size = 14
    xview_cfg = {"max_views": 4}  # cross-view sublayers: a set of two photos or more is no plain call

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
        self.eval()  # as a model is predicted with

    def forward(self, pixel_values, **kw):  # EoMTModel's name for the input
        x, n = pixel_values, pixel_values.shape[0]
        return {"class_queries_logits": torch.full((n, 4, 3), 10.0, dtype=x.dtype),
                "masks_queries_logits": torch.ones(n, 4, 8, 8, dtype=x.dtype),
                "query_embed": torch.ones(n, 4, 6, dtype=x.dtype),
                "aux_queries_logits": {"grade": torch.full((n, 4, 2), 2.0, dtype=x.dtype)},
                "by": "pytorch", "kw": kw}


class FakeEngine(torch.nn.Module):
    """What the fake torch_tensorrt builds: class and mask logits off as ``state`` says; whether its working memory
    was switched to PyTorch's allocator."""

    def __init__(self, state: dict):
        super().__init__()
        self.state, self.shared = state, False

    def use_dynamically_allocated_resources(self, on: bool) -> None:
        self.shared = on

    def forward(self, x):
        n = x.shape[0]
        return {"class_queries_logits": torch.full((n, 4, 3), 10.0 + self.state["shift"], dtype=x.dtype),
                "masks_queries_logits": torch.full((n, 4, 8, 8), 1.0 + self.state["mask_shift"], dtype=x.dtype),
                "query_embed": torch.ones(n, 4, 6, dtype=x.dtype),
                "aux_queries_logits": {"grade": torch.full((n, 4, 2), 2.0 + self.state["aux_shift"], dtype=x.dtype)},
                "by": "engine", "dtype": x.dtype, "autocast": torch.is_autocast_enabled("cpu")}


@pytest.fixture
def fake(monkeypatch):
    """A fake torch_tensorrt whose engines answer with class logits off by ``state["shift"]`` and mask logits by
    ``state["mask_shift"]``; the builds' arguments in ``calls``."""
    calls, state = [], {"shift": 0.05, "mask_shift": 0.0, "aux_shift": 0.0}

    def compile(module, **kw):  # noqa: A001 - torch_tensorrt.compile's name
        calls.append({**kw, "dtype": next(module.parameters()).dtype})
        engine = FakeEngine(state)
        state.setdefault("built", []).append(engine)
        return engine

    disk = {}  # engines "saved": what load gives back for a file name

    def save(engine, path, **kw):
        assert kw["output_format"] == "exported_program" and kw["retrace"]
        Path(path).write_bytes(b"engine")
        disk[re.sub(r"\.\d+-[0-9a-f]{8}\.tmp\.pt2$", ".pt2", Path(path).name)] = engine  # its own temporary name

    def load(path):
        if Path(path).read_bytes() != b"engine":
            raise ValueError("not an engine")
        return types.SimpleNamespace(module=lambda: disk[Path(path).name])

    monkeypatch.setitem(sys.modules, "torch_tensorrt",
                        types.SimpleNamespace(compile=compile, save=save, load=load, Input=lambda **kw: kw,
                                              __version__=torch.__version__))
    monkeypatch.setattr(trt, "available", lambda device: (True, ""))
    return calls, state


def test_engines_take_their_inputs_and_the_rest_stays_in_pytorch(fake, tmp_path):
    calls, _ = fake
    net = Tiny()
    report = install(net, [EngineShape(64), EngineShape(64, max_batch=4, min_batch=2, opt_batch=4)], cache_dir=tmp_path)
    assert [e["shape"] for e in report["engines"]] == ["64px x1", "64px x2-4"] and not report["refused"]
    assert all(c["decompose_attention"] and c["dtype"] == torch.float16 for c in calls)
    assert all(c["timing_cache_path"].startswith(str(tmp_path)) for c in calls)
    assert net.w.dtype == torch.float32  # the model is left as it was: a copy is compiled
    _, state = fake
    assert len(state["built"]) == 2 and all(e.shared for e in state["built"])  # working memory from PyTorch's
    with torch.autocast("cpu", dtype=torch.bfloat16):  # as predict calls the model
        out = net(torch.zeros(1, 3, 64, 64))
    assert (out["by"], out["dtype"], out["autocast"]) == ("engine", torch.float16, False)
    assert net(torch.zeros(3, 3, 64, 64))["by"] == "engine"
    assert net(torch.zeros(5, 3, 64, 64))["by"] == "pytorch"  # a batch no engine takes
    assert net(torch.zeros(1, 3, 96, 96))["by"] == "pytorch"  # another size
    assert net(torch.zeros(1, 3, 64, 96))["by"] == "pytorch"  # not square
    assert net(torch.zeros(2, 3, 64, 64), set_ids=torch.zeros(2))["by"] == "pytorch"  # a set, no set engine
    assert trt.report(net) is report and report["passes"] == {"tensorrt": 2, "pytorch": 4}
    uninstall(net)
    assert net(torch.zeros(1, 3, 64, 64))["by"] == "pytorch" and trt.report(net) is None


def test_a_setting_is_read_from_every_form_a_service_keeps_it_in():
    s = trt.setting
    for off in (None, False, "", "0", "off", "OFF", "no", "none", " false "):
        assert s(off) is None
    for on in (True, "1", "on", "true", "Yes"):
        assert s(on) == {}
    assert s("batch=1,tiles=on max_image_side=2048") == {"batch": 1, "tiles": True, "max_image_side": 2048}
    assert s('{"batch": 4, "tiles": {"size": 644}, "imgsz": null}') == {"batch": 4, "tiles": {"size": 644}}
    assert s({"sets": "2-4", "augment": "off", "max_gap": "0.05", "max_mask_gap": 0.01, "cache_dir": Path("/x")}) == {
        "sets": (2, 3, 4), "augment": False, "max_gap": 0.05, "max_mask_gap": 0.01, "cache_dir": "/x"}
    assert s("sets=2+4") == {"sets": (2, 4)} and s("sets=on") == {"sets": True} and s({"sets": [3]}) == {"sets": (3,)}
    assert s("tiles=644") == {"tiles": 644} and s("tiles=1") == {"tiles": True}
    assert s(1) == {} and s(0) is None  # a YAML's tensorrt: 1
    for bad in ("batch=two", "tilse=on", "batch", {"batch": True}, "sets=x", "augment=maybe", 3):
        with pytest.raises(ValueError):
            s(bad)


def test_a_checkpoint_compiles_as_it_loads_from_the_argument_or_the_environment(monkeypatch, tmp_path):
    from eomt import EoMT

    ckpt = tmp_path / "m.pt"
    EoMT("s", device="cpu", pretrained=False, nc=3, imgsz=140).save(ckpt)
    calls = []
    monkeypatch.setattr(EoMT, "compile", lambda self, **kw: calls.append(kw))
    monkeypatch.delenv(trt.ENV, raising=False)
    EoMT(ckpt, device="cpu")  # off unless asked
    monkeypatch.setenv(trt.ENV, "batch=1,tiles=on")
    EoMT(ckpt, device="cpu")
    EoMT(ckpt, device="cpu", tensorrt={"batch": 4})  # the argument wins over the environment
    EoMT(ckpt, device="cpu", tensorrt=False)
    EoMT("s", device="cpu", pretrained=False, nc=3, imgsz=140)  # a new model: nothing to serve yet
    assert calls == [{"batch": 1, "tiles": True}, {"batch": 4}]
    monkeypatch.setenv(trt.ENV, "bacth=1")
    with pytest.raises(ValueError, match="unknown key"):  # a typo stops the service
        EoMT(ckpt, device="cpu")


def test_engines_are_kept_on_disk_and_the_next_install_loads_them(fake, tmp_path):
    calls, state = fake
    net = Tiny()
    first = install(net, [EngineShape(64)], cache_dir=tmp_path)
    assert len(calls) == 1 and first["engines"][0]["loaded"] is False
    kept = list(tmp_path.rglob("*.pt2"))
    assert len(kept) == 1 and not list(tmp_path.rglob("*.tmp*"))
    again = install(net, [EngineShape(64)], cache_dir=tmp_path)  # the same weights: loaded, not built
    assert len(calls) == 1 and again["engines"][0]["loaded"] is True
    assert net(torch.zeros(1, 3, 64, 64))["by"] == "engine"
    state["shift"] = 5.0  # an engine on disk is checked like a new one: off PyTorch, refused
    assert not install(net, [EngineShape(64)], cache_dir=tmp_path)["engines"] and len(calls) == 1
    state["shift"] = 0.05
    with torch.no_grad():
        net.w.add_(1)  # other weights: another engine, another file
    install(net, [EngineShape(64)], cache_dir=tmp_path)
    assert len(calls) == 2 and len(list(tmp_path.rglob("*.pt2"))) == 2
    with torch.no_grad():
        net.w.sub_(1)
    kept[0].write_bytes(b"half a file")  # a file that does not load is built again
    rebuilt = install(net, [EngineShape(64)], cache_dir=tmp_path)
    assert len(calls) == 3 and rebuilt["engines"][0]["loaded"] is False and kept[0].read_bytes() == b"engine"


def test_a_call_no_engine_takes_is_told_once_and_training_stays_in_pytorch(fake, tmp_path, capsys):
    net = Tiny()
    install(net, [EngineShape(64)], cache_dir=tmp_path)
    capsys.readouterr()
    for _ in range(2):
        assert net(torch.zeros(3, 3, 64, 64))["by"] == "pytorch"
    assert capsys.readouterr().out.count("3 photos at 64x64 px: no engine takes it") == 1
    assert net(torch.zeros(2, 3, 64, 64), set_ids=torch.zeros(2))["by"] == "pytorch"
    assert "a set of 2 photos at 64x64 px with set_ids" in capsys.readouterr().out
    net.train()
    assert net(torch.zeros(1, 3, 64, 64))["by"] == "pytorch"  # a training pass never goes to an engine
    assert not capsys.readouterr().out
    net.eval()
    assert net(torch.zeros(1, 3, 64, 64))["by"] == "engine"


def test_the_copies_torch_keeps_of_an_engine_are_let_go():
    from torch._library.fake_class_registry import FakeScriptObject

    copy_ = FakeScriptObject.__new__(FakeScriptObject)  # as torch.export leaves one: held from C++, its engine still on the GPU
    weights = torch.zeros(3)
    object.__setattr__(copy_, "real_obj", weights)
    gone = weakref.ref(weights)
    del weights
    trt._drop_copies()
    assert gone() is None


def test_an_engine_off_pytorch_is_refused(fake, tmp_path):
    _, state = fake
    for shift in (5.0, float("nan")):  # 50% off, as an engine built wrong; or NaN
        state["shift"] = shift
        net = Tiny()
        report = install(net, [EngineShape(64)], cache_dir=tmp_path)
        assert not report["engines"] and len(report["refused"]) == 1 and "forward" not in vars(net)
        assert net(torch.zeros(1, 3, 64, 64))["by"] == "pytorch"
        assert not list(tmp_path.rglob("*.pt2"))  # not kept on disk either


def test_an_engine_whose_masks_stray_is_refused_though_its_classes_agree(fake, tmp_path):
    _, state = fake
    state["mask_shift"] = 0.05  # classes 0.005 off (fine), masks 5 % (as a pixel-detail branch converted wrong)
    net = Tiny()
    report = install(net, [EngineShape(64)], cache_dir=tmp_path)
    assert not report["engines"] and report["refused"][0]["gap"] < trt.MAX_GAP
    assert report["refused"][0]["mask_gap"] == pytest.approx(0.05, abs=1e-3) and trt.MAX_MASK_GAP < 0.05
    assert net(torch.zeros(1, 3, 64, 64))["by"] == "pytorch"
    state["mask_shift"] = 0.005  # float16's noise
    report = install(net, [EngineShape(64)], cache_dir=tmp_path)
    assert [e["shape"] for e in report["engines"]] == ["64px x1"] and net(torch.zeros(1, 3, 64, 64))["by"] == "engine"
    report = install(net, [EngineShape(64)], cache_dir=tmp_path, max_mask_gap=0.001)  # a stricter limit
    assert not report["engines"]


def test_set_arguments_that_form_no_set_are_plain_calls(fake, tmp_path):
    shapes = [EngineShape(64), EngineShape(64, max_batch=4, min_batch=2, opt_batch=4)]
    net = Tiny()
    install(net, shapes, cache_dir=tmp_path)
    assert net(torch.zeros(1, 3, 64, 64), set_ids=torch.zeros(1, dtype=torch.long))["by"] == "engine"  # one photo
    assert net(torch.zeros(1, 3, 64, 64), one_set=True)["by"] == "engine"
    assert net(torch.zeros(3, 3, 64, 64), set_ids=torch.arange(3))["by"] == "engine"  # each photo alone
    assert net(torch.zeros(3, 3, 64, 64), set_ids=torch.tensor([0, 0, 1]))["by"] == "pytorch"  # a set of two
    assert net(torch.zeros(1, 3, 64, 64), set_ids=torch.zeros(1), keep_xview_attn=True)["by"] == "pytorch"
    single = Tiny()
    single.xview_cfg = None  # no cross-view sublayers: set arguments change nothing
    install(single, shapes, cache_dir=tmp_path)
    assert single(torch.zeros(3, 3, 64, 64), set_ids=torch.zeros(3))["by"] == "engine"
    assert single(torch.zeros(2, 3, 64, 64), one_set=True)["by"] == "engine"


def test_an_engine_that_cannot_be_built_leaves_its_calls_to_pytorch(fake, tmp_path, monkeypatch):
    real = trt.build

    def build(model, shape, **kw):  # the 2-4 engine runs out of GPU memory while it builds
        if shape.max_batch > 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB\nmore lines")
        return real(model, shape, **kw)

    monkeypatch.setattr(trt, "build", build)
    net = Tiny()
    report = install(net, [EngineShape(64), EngineShape(64, max_batch=4, min_batch=2, opt_batch=4)],
                     cache_dir=tmp_path)
    assert [e["shape"] for e in report["engines"]] == ["64px x1"] and not report["refused"]
    assert [(f["shape"], f["error"]) for f in report["failed"]] == [
        ("64px x2-4", "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB")]
    assert net(torch.zeros(1, 3, 64, 64))["by"] == "engine" and net(torch.zeros(3, 3, 64, 64))["by"] == "pytorch"


def test_a_cache_folder_that_cannot_be_written_keeps_the_engines_in_memory(fake, tmp_path):
    calls, _ = fake
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    for _ in range(2):  # nothing on disk: each install builds
        report = install(Tiny(), [EngineShape(64)], cache_dir=blocked / "engines")
        assert [e["loaded"] for e in report["engines"]] == [False]
    assert len(calls) == 2 and not list(tmp_path.glob("**/*.pt2"))


def test_an_engine_whose_other_outputs_stray_is_refused(fake, tmp_path):
    _, state = fake
    for shift in (0.5, float("nan")):  # an attribute head 25 % off, or not finite; classes and masks agree
        state["aux_shift"] = shift
        report = install(Tiny(), [EngineShape(64)], cache_dir=tmp_path)
        assert not report["engines"] and report["refused"][0]["mask_gap"] < trt.MAX_MASK_GAP
    state["aux_shift"] = 0.01  # float16's noise
    report = install(Tiny(), [EngineShape(64)], cache_dir=tmp_path)
    assert report["engines"][0]["other_gap"] == pytest.approx(0.005, abs=1e-3)


def test_an_int8_engine_is_built_once_the_float16_one_is_right(fake, tmp_path, monkeypatch):
    calls, state = fake
    net, rounded = Tiny(), Tiny()
    net.meta = {"int8": {"0.qkv": (torch.ones(trt.INT8_FROM),)}}
    rounded.forward = lambda x, **kw: {**Tiny.forward(rounded, x),
                                       "class_queries_logits": torch.full((len(x), 4, 3), 14.0, dtype=x.dtype)}
    monkeypatch.setattr(trt, "_low", lambda model, int8: rounded if int8 else copy.deepcopy(model).half())
    state["shift"] = 2.0  # wrong, but nearer to the INT8 copy than INT8 is to the model
    report = install(net, [EngineShape(64)], cache_dir=tmp_path)
    assert not report["engines"] and [e["int8"] for e in report["refused"]] == [False] and len(calls) == 1
    assert not list(tmp_path.rglob("*.pt2"))
    state["shift"] = 0.05
    report = install(net, [EngineShape(64)], cache_dir=tmp_path)
    assert report["engines"][0]["int8"]["gap"] == pytest.approx(0.4) and not report["refused"] and len(calls) == 3
    assert ["_int8" in f.name for f in tmp_path.rglob("*.pt2")] == [True]  # the other was only to check
    assert install(net, [EngineShape(64)], cache_dir=tmp_path)["engines"][0]["loaded"] and len(calls) == 3
    assert not install(net, [EngineShape(64)], cache_dir=tmp_path, int8=False)["engines"][0]["int8"] and len(calls) == 4
    monkeypatch.setitem(trt.MAX_INT8_GAPS, "gap", 0.3)  # INT8 itself strays too much: in float16, and the next start knows
    for loaded in (False, True):
        report = install(net, [EngineShape(64)], cache_dir=tmp_path / "far")
        assert [bool(e["int8"]) for e in report["refused"] + report["engines"]] == [True, False] and len(calls) == 7
        assert report["engines"][0]["loaded"] is loaded and net(torch.zeros(1, 3, 64, 64))["by"] == "engine"
    monkeypatch.setitem(trt.MAX_INT8_GAPS, "gap", 0.5)  # with another limit, it is built
    assert install(net, [EngineShape(64)], cache_dir=tmp_path / "far")["engines"][0]["int8"] and len(calls) == 9


def test_the_dispatcher_takes_the_input_by_keyword_and_lets_the_model_go(fake, tmp_path):
    net = Tiny()
    install(net, [EngineShape(64)], cache_dir=tmp_path)
    assert net(pixel_values=torch.zeros(1, 3, 64, 64))["by"] == "engine"
    out = net(pixel_values=torch.zeros(2, 3, 64, 64), set_ids=torch.zeros(2))
    assert out["by"] == "pytorch" and set(out["kw"]) == {"set_ids"}  # the call as it was made
    gone = weakref.ref(net)
    gc.disable()  # dropped, the model and its engines go at once, not at the next garbage collection
    try:
        del net
        assert gone() is None
    finally:
        gc.enable()


def test_a_torch_tensorrt_that_keeps_the_calls_it_was_imported_from_keeps_no_model(monkeypatch, tmp_path):
    (tmp_path / "torch_tensorrt.py").write_text(f"import sys\n__version__ = {str(torch.__version__)!r}\nkept = sys._getframe()\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    monkeypatch.setitem(sys.modules, "torch_tensorrt", None)
    del sys.modules["torch_tensorrt"]

    def use(net):
        return trt.available("cuda"), weakref.ref(net)

    ready, gone = use(Tiny())
    gc.collect()
    assert ready == (True, "") and gone() is None


def test_engines_are_kept_per_gpu_and_tensorrt_under_any_cache_folder(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch_tensorrt", types.SimpleNamespace(__version__="2.14.0"))
    monkeypatch.setitem(sys.modules, "tensorrt", types.SimpleNamespace(__version__="11.1.0.106"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA GeForce RTX 5090")
    sub = "NVIDIA-GeForce-RTX-5090-sm120-trt11.1.0.106-torch-tensorrt2.14.0"
    assert trt.default_cache_dir("cuda", tmp_path) == tmp_path / sub  # a cache_dir given gets the folder too
    monkeypatch.setenv("EOMT_TENSORRT_CACHE", str(tmp_path / "env"))
    assert trt.default_cache_dir("cuda") == tmp_path / "env" / sub


def test_compile_builds_no_set_engines_for_a_single_photo_model(monkeypatch):
    from eomt import EoMT

    monkeypatch.setattr(trt, "install", lambda model, shapes, **kw: shapes)
    m = EoMT("s", device="cpu", pretrained=False, nc=3, imgsz=140)
    assert not any(isinstance(sh, trt.SplitShape) for sh in m.compile(sets=(2, 3)))


def test_a_set_engine_takes_one_set_of_its_size(fake, tmp_path):
    net = Tiny()
    install(net, [EngineShape(64, set_size=3)], cache_dir=tmp_path)
    x = torch.zeros(3, 3, 64, 64)
    assert net(x, set_ids=torch.zeros(3, dtype=torch.long))["by"] == "engine"
    assert net(x, one_set=True)["by"] == "engine"
    assert net(x, set_ids=torch.tensor([0, 0, 1]))["by"] == "pytorch"  # two sets
    assert net(x)["by"] == "pytorch"  # not a set
    assert net(x, set_ids=torch.zeros(3), keep_xview_attn=True)["by"] == "pytorch"
    assert net(torch.zeros(2, 3, 64, 64), set_ids=torch.zeros(2))["by"] == "pytorch"  # another size


class TinySplit(Tiny):
    """Tiny with the trunk path: ``eomt.encode_trunk`` and ``forward(trunk=...)``."""

    def __init__(self):
        super().__init__()
        self.eomt = types.SimpleNamespace(encode_trunk=lambda x: torch.zeros(x.shape[0], 5, 8, dtype=x.dtype))


def test_split_engines_serve_sets_of_any_size_through_one_trunk(monkeypatch, tmp_path):
    trunks = []

    def compile(module, **kw):  # noqa: A001
        if isinstance(module, trt._Trunk):
            trunks.append(kw["inputs"][0])
            return lambda x: torch.zeros(x.shape[0], 5, 8, dtype=x.dtype)
        return lambda x, h=None: {**Tiny().forward(x), "by": "split" if h is not None else "engine"}  # its outputs

    monkeypatch.setitem(sys.modules, "torch_tensorrt", types.SimpleNamespace(
        compile=compile, Input=lambda **kw: kw, __version__=torch.__version__))
    monkeypatch.setattr(trt, "available", lambda device: (True, ""))
    net = TinySplit()
    report = install(net, [EngineShape(64), trt.SplitShape(64, max_batch=4, opt_batch=4, head_batch=4,
                                                           set_sizes=(2, 3, 4))], cache_dir=tmp_path)
    assert len(trunks) == 1 and trunks[0]["min_shape"][0] == 2 and trunks[0]["max_shape"][0] == 4
    assert len(report["engines"]) == 5  # the 1-photo engine and 4 heads
    assert net(torch.zeros(1, 3, 64, 64))["by"] == "engine"
    for n in (2, 3, 4):
        assert net(torch.zeros(n, 3, 64, 64), set_ids=torch.zeros(n))["by"] == "split"
    assert net(torch.zeros(3, 3, 64, 64))["by"] == "split"  # three independent photos (a TTA pass)
    assert net(torch.zeros(5, 3, 64, 64), set_ids=torch.zeros(5))["by"] == "pytorch"


def test_sets_run_in_float16_whole_where_one_of_their_int8_engines_strays(monkeypatch, tmp_path):
    net, rounded, built = TinySplit(), TinySplit(), []
    net.meta, rounded.low = {"int8": {"0.qkv": (torch.ones(trt.INT8_FROM),)}}, True

    def compile(module, **kw):  # noqa: A001
        kind = "INT8" if getattr(module.model, "low", False) else "float16"
        built.append(kind)
        if isinstance(module, trt._Trunk):
            return lambda x: torch.zeros(x.shape[0], 5, 8, dtype=x.dtype)
        off = 1.3 if kind == "INT8" and kw["inputs"][0]["max_shape"][0] == 4 else 1.0  # the sets of 4

        def head(x, hidden):
            out = Tiny().forward(x)
            return {**out, "class_queries_logits": off * out["class_queries_logits"], "by": kind}
        return head

    monkeypatch.setitem(sys.modules, "torch_tensorrt", types.SimpleNamespace(
        compile=compile, Input=lambda **kw: kw, __version__=torch.__version__))
    monkeypatch.setattr(trt, "available", lambda device: (True, ""))
    monkeypatch.setattr(trt, "_low", lambda model, int8: rounded if int8 else copy.deepcopy(model).half())
    for int8 in (3, 0):  # a trunk and two heads; the next start knows
        built.clear()
        report = install(net, [trt.SplitShape(64, max_batch=4, opt_batch=4, set_sizes=(2, 4))], cache_dir=tmp_path)
        assert [(e["shape"], bool(e["int8"])) for e in report["refused"]] == [("64px set of 4", True)]
        assert [(e["shape"], bool(e["int8"])) for e in report["engines"]] == [("64px set of 2", False), ("64px set of 4", False)]
        assert built.count("INT8") == int8
        for n in (2, 4):
            assert net(torch.zeros(n, 3, 64, 64), set_ids=torch.zeros(n))["by"] == "float16"


def test_shapes_that_cannot_export_are_refused_early():
    with pytest.raises(ValueError):
        EngineShape(644, max_batch=5, min_batch=1, opt_batch=1)  # dynamic, example batch 1
    with pytest.raises(ValueError):
        EngineShape(644, set_size=1)
    with pytest.raises(ValueError):
        EngineShape(644, max_batch=2, set_size=2)
    with pytest.raises(ValueError):
        trt.SplitShape(644, max_batch=4, opt_batch=1)  # the trunk's dynamic batch needs an example above 1


def test_the_plan_of_tta_tiles_and_scales():
    cfg = TTAConfig.resolve({"flip": False, "scales": [1.0, 1.5]}, True)
    assert plan(Tiny(), 644, tta=cfg, max_image_side=1024) == [
        EngineShape(644), EngineShape(644, max_batch=5, min_batch=2, opt_batch=5), EngineShape(966)]
    assert plan(Tiny(), 644, tta=cfg) == [EngineShape(644), EngineShape(966)]  # an image no larger than 644
    assert plan(Tiny(), 644, batch=8, tta=cfg, max_image_side=1024) == [  # the tiles' 2-5 go to the 2-8 engine
        EngineShape(644), EngineShape(644, max_batch=8, min_batch=2, opt_batch=8), EngineShape(966)]
    assert plan(Tiny(), 650, batch=8, set_sizes=(3, 2)) == [
        EngineShape(644), trt.SplitShape(644, max_batch=8, opt_batch=8, head_batch=8, set_sizes=(2, 3))]
    assert plan(Tiny(), 644, set_sizes=(2, 3, 4)) == [
        EngineShape(644), trt.SplitShape(644, max_batch=4, opt_batch=4, head_batch=0, set_sizes=(2, 3, 4))]


def test_a_model_of_rectangular_inputs_has_an_engine_per_shape(fake, tmp_path):
    from eomt.preprocess import make_preprocess_meta, rect_inputs

    net = Tiny()
    net.rect = True
    shapes = [EngineShape(hw) for hw in ((504, 644), (364, 644), (644, 504), (644, 364), 644)]
    assert plan(net, 644) == shapes and [str(s) for s in shapes] == ["644x504px x1", "644x364px x1", "504x644px x1", "364x644px x1",
                                                                     "644px x1"]
    assert len(plan(net, 644, batch=8)) == 10
    tta = plan(net, 644, tta=TTAConfig.resolve(True, False))  # the 1.5x pass too
    assert tta[:5] == shapes and EngineShape((728, 966)) in tta and EngineShape(966) in tta
    install(net, [s for s in shapes if s.hw != (644, 364)], cache_dir=tmp_path)  # one that could not be built
    photos = [(483, 644), (300, 644), (644, 362), (644, 644), (500, 644)]  # their content at 644 px
    metas = [make_preprocess_meta(True, hw, 644) for hw in photos]
    groups = {tuple(x.shape[-2:]): (idx, net(x)["by"]) for idx, x, _ in rect_inputs(torch.zeros(5, 3, 644, 644), metas, net)
              for x in x.split(1)}
    assert groups == {(504, 644): ([0, 4], "engine"), (364, 644): ([1], "engine"), (644, 504): ([2], "engine"),
                      (644, 644): ([3], "engine")}  # the 9:16 photo in the 3:4 engine
    uninstall(net)
    assert [tuple(x.shape[-2:]) for _, x, _ in rect_inputs(torch.zeros(1, 3, 644, 644), metas[2:3], net)] == [(644, 364)]


def test_the_photos_of_a_set_each_take_the_engine_of_their_shape(monkeypatch, tmp_path):
    """A model of rectangular inputs with cross-view attention: the ViT below the queries in an engine per shape, one photo
    at a time, whatever the set's size; a shape without an engine, and the rest of the pass, in PyTorch."""
    from eomt import build_model
    from eomt.engine.predict import predict_set

    torch.manual_seed(0)
    net = build_model("s", nc=2, imgsz=112, xview={"max_views": 4}, matcher={}).eval()
    net.init_xview()
    net.rect, ran = True, []
    canvases = [(84, 112), (112, 84), 112]
    shapes = plan(net, 112, set_sizes=(2, 3, 4))
    assert shapes == [*(EngineShape(c) for c in canvases), *(EngineShape(c, trunk=True) for c in canvases)]
    assert [str(s) for s in shapes[3:]] == ["112x84px in a set", "84x112px in a set", "112px in a set"]
    with pytest.raises(ValueError):
        EngineShape(112, max_batch=2, trunk=True)

    def compile(module, **kw):  # noqa: A001 - the "engine": the float16 module itself
        name = type(module).__name__

        def engine(x):
            ran.append((name, x.dtype, tuple(x.shape)))
            return module(x)
        return engine

    monkeypatch.setitem(sys.modules, "torch_tensorrt", types.SimpleNamespace(
        compile=compile, Input=lambda **kw: kw, __version__=torch.__version__))
    monkeypatch.setattr(trt, "available", lambda device: (True, ""))
    x, own = torch.randn(4, 3, 112, 112), [(84, 112), (112, 84), (84, 112), (112, 56)]
    ids = torch.zeros(4, dtype=torch.long)
    with torch.no_grad():
        want = net(x, set_ids=ids, canvas=own)
        report = install(net, shapes, cache_dir=tmp_path)
        assert len(report["engines"]) == 6 and not report["refused"] and not report["failed"], report
        ran.clear()
        got = net(x, set_ids=ids, canvas=own)
        assert ran == [("_Trunk", torch.float16, (1, 3, *hw)) for hw in ((84, 112), (84, 112), (112, 84))]  # none of 112 x 56
        assert report["passes"] == {"tensorrt": 1, "pytorch": 0}
        assert engine_gap(want, got) < trt.MAX_GAP and trt.mask_gap(want, got) < trt.MAX_MASK_GAP
        assert got["masks_queries_logits"].dtype == want["masks_queries_logits"].dtype
        net(x[:1], set_ids=ids[:1], canvas=own[3:])  # no engine of its shape: PyTorch
        assert report["passes"] == {"tensorrt": 1, "pytorch": 1}
        ran.clear()
        photo = torch.zeros(90, 120, 3, dtype=torch.uint8).numpy()
        predict_set(net, [photo], device="cpu", imgsz=112)  # a photo alone: the whole model's engine
        predict_set(net, [photo, photo.transpose(1, 0, 2)], device="cpu", imgsz=112)
        assert [(name, shape[-2:]) for name, _, shape in ran] == [
            ("EoMTModel", (84, 112)), ("_Trunk", (84, 112)), ("_Trunk", (112, 84))]
    uninstall(net)
    assert "forward" not in vars(net)


def test_the_gap_is_the_class_logits_share_and_nan_when_not_finite():
    ref = {"class_queries_logits": torch.full((1, 4, 3), 10.0), "masks_queries_logits": torch.zeros(1, 4, 8, 8)}
    out = {"class_queries_logits": torch.full((1, 4, 3), 10.5), "masks_queries_logits": torch.zeros(1, 4, 8, 8)}
    assert abs(engine_gap(ref, out) - 0.05) < 1e-6
    out["masks_queries_logits"][0, 0, 0, 0] = float("inf")
    assert engine_gap(ref, out) != engine_gap(ref, out)  # NaN
    ref["masks_queries_logits"] = torch.full((1, 4, 8, 8), -4.0)
    out["masks_queries_logits"] = torch.full((1, 4, 8, 8), -4.0)
    out["masks_queries_logits"][0, 0] += 2.0  # one query's mask 2 off of a mean magnitude of 4, over 4 queries
    assert trt.mask_gap(ref, out) == pytest.approx(0.125)
    out["masks_queries_logits"][0, 1, 0, 0] = float("nan")
    assert trt.mask_gap(ref, out) != trt.mask_gap(ref, out)
    ref["pred_boxes"], out["pred_boxes"] = torch.full((1, 4, 4), 0.5), torch.full((1, 4, 4), 0.5)
    out["pred_boxes"][0, 0] = 0.1  # a query that looks elsewhere
    assert trt.mask_gap(ref, out) == 0
    out["pred_boxes"] = ref["pred_boxes"] + torch.tensor([0.5 / 184, 0.5 / 184, 0.0, 0.0])  # half a cell of the map: the centres
    assert trt.mask_gap(ref, out) > trt.MAX_MASK_GAP


def test_without_a_gpu_nothing_changes():
    net = Tiny()
    report = install(net, [EngineShape(64)])
    assert report["skipped"] and "forward" not in vars(net)


def test_a_tensorrt_that_builds_wrong_engines_is_not_used(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_tensorrt", types.SimpleNamespace(__version__=torch.__version__))
    monkeypatch.setitem(sys.modules, "tensorrt", types.SimpleNamespace(__version__="11.4.0.106"))
    ok, why = trt.available("cuda")
    assert not ok and "11.4.0.106" in why and "tensorrt-cu13==11.5" in why
    for right in ("11.1.0.106", "11.5.0.63", "10.16.1.11"):
        monkeypatch.setitem(sys.modules, "tensorrt", types.SimpleNamespace(__version__=right))
        assert trt.available("cuda") == (True, "")
    monkeypatch.setitem(sys.modules, "torch_tensorrt", types.SimpleNamespace(__version__="2.1.0"))
    assert not trt.available("cuda")[0]  # another torch's



# ----------------------------------------------------------------------------------- the model, with every module live

FPN = (2.0, 1.0, 0.5)
#: 3.1's architecture, and 3.2.0's pixel-detail branch with its fine level, 368 px guided mask and deformable attention
ARCHS = [None, {"width": 16, "fine": True, "upscale": True, "deform": True}]
#: and the detect family, its boxes read from maps
FAMILIES = [*((db, "instance") for db in ARCHS), ({"width": 16, "fine": True, "upscale": False, "deform": True}, "detect")]
GEOMETRY = {"instance": "masks_queries_logits", "detect": "pred_boxes"}


def _live(detail_branch, family="instance"):
    """A small multiview model whose zero-started parts are live (open cross-view gates, a branch off its zero start),
    so a converter that got them wrong would show."""
    from eomt.model import build_model

    torch.manual_seed(0)
    m = build_model("s", nc=5, imgsz=224, fpn_scales=FPN, detail_branch=detail_branch, num_upscale_blocks=2,
                    xview={"max_views": 3}, matcher={}, family=family, box_maps=family == "detect").eval()
    m.init_xview()
    with torch.no_grad():
        for blk in m.eomt.xview:
            torch.nn.init.normal_(blk.gate.bias)
            torch.nn.init.normal_(blk.patch_gate.bias)
        if detail_branch:
            for p in m.eomt.detail_branch.parameters():
                p.add_(0.05 * torch.randn_like(p))
    return m


@pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("torch_tensorrt") is None,
                    reason="needs a GPU and torch-tensorrt")
@pytest.mark.parametrize("db", ARCHS)
def test_real_engines_agree_with_pytorch(tmp_path, db):
    ok, why = trt.available("cuda")
    if not ok:
        pytest.skip(why)  # e.g. a TensorRT known to build wrong engines
    model = _live(db).cuda()
    x = torch.randn(3, 3, 224, 224, device="cuda")
    low = copy.deepcopy(model).half()
    with torch.no_grad():  # the reference: PyTorch float16 on the same weights (the engines' precision)
        ref_one, ref_set, ref_pair = low(x[:1].half()), low(x.half(), one_set=True), low(x[:2].half(), one_set=True)
    del low
    report = install(model, plan(model, 224, set_sizes=(2, 3)), cache_dir=tmp_path)
    assert not report["refused"] and len(report["engines"]) == 3, report  # 1 photo, and the heads for sets of 2 and 3
    with torch.no_grad():
        one = model(x[:1])
        pair = model(x[:2], set_ids=torch.zeros(2, dtype=torch.long))
        in_set = model(x, set_ids=torch.zeros(3, dtype=torch.long))
    for ref, out in ((ref_one, one), (ref_pair, pair), (ref_set, in_set)):
        assert engine_gap(ref, out) < trt.MAX_GAP and trt.mask_gap(ref, out) < trt.MAX_MASK_GAP
        assert trt.other_gap(ref, out) < trt.MAX_OTHER_GAP
    before = dict(trt.report(model)["passes"])
    with torch.no_grad():  # a photo alone in its set: the one-photo engine, the same outputs
        alone = model(x[:1], set_ids=torch.zeros(1, dtype=torch.long))
    assert trt.report(model)["passes"]["tensorrt"] == before["tensorrt"] + 1
    assert torch.equal(alone["class_queries_logits"], one["class_queries_logits"])
    assert one["class_queries_logits"].dtype == torch.float16
    assert one["masks_queries_logits"].shape[-1] == 224 // 14 * (8 if db else 4)  # the 368 guided mask: 8x the grid


@pytest.mark.parametrize("db,family", FAMILIES)
def test_trunk_then_head_is_the_whole_forward(db, family):
    model = _live(db, family)
    x = torch.randn(3, 3, 224, 224)
    with torch.no_grad():
        whole = model(x, one_set=True)
        split = model(x, one_set=True, trunk=model.eomt.encode_trunk(x))
    for k in ("class_queries_logits", GEOMETRY[family]):
        assert torch.equal(whole[k], split[k])


@pytest.mark.parametrize("db,family", FAMILIES)
def test_a_photo_alone_in_its_set_is_the_plain_call(db, family):
    model = _live(db, family)  # what lets the plain engines take such calls
    x = torch.randn(3, 3, 224, 224)
    with torch.no_grad():
        alone, plain = model(x, set_ids=torch.arange(3)), model(x)
        one = (model(x[:1]), model(x[:1], one_set=True), model(x[:1], set_ids=torch.zeros(1, dtype=torch.long)))
    for k in ("class_queries_logits", GEOMETRY[family]):
        assert torch.equal(alone[k], plain[k])
        assert torch.equal(one[0][k], one[1][k]) and torch.equal(one[0][k], one[2][k])


@pytest.mark.parametrize("db,family", FAMILIES)
def test_one_set_is_set_ids_all_equal(db, family):
    model = _live(db, family)
    for n in (1, 2, 3):
        x = torch.randn(n, 3, 224, 224)
        with torch.no_grad():
            a, b = model(x, one_set=True), model(x, set_ids=torch.zeros(n, dtype=torch.long))
        for k in ("class_queries_logits", GEOMETRY[family]):
            assert torch.equal(a[k], b[k])
    with torch.no_grad():  # the gates are open: a set differs from its photos alone
        assert not torch.equal(model(x, one_set=True)["class_queries_logits"], model(x)["class_queries_logits"])


@pytest.mark.parametrize("one_set", [False, True])
def test_the_box_model_exports(one_set):
    """What an engine is built from (``torch.export``), which takes no branch on a value: the same boxes come out of it."""
    model = _live(*FAMILIES[-1])
    net = trt._OneSet(model) if one_set else model
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref, out = net(x), torch.export.export(net, (x,)).module()(x)
    for k in ("class_queries_logits", "pred_boxes", "quality_logits"):
        assert torch.allclose(ref[k], out[k], atol=1e-4), k


def test_the_check_script_matches_masks_and_boxes():
    from scripts.tensorrt_check import match

    def result(boxes, classes):
        boxes = np.array(boxes, np.float32).reshape(-1, 4)
        return {"boxes": boxes, "classes": np.array(classes, int), "scores": np.linspace(0.9, 0.8, len(boxes))}

    def drawn(r):
        grid = np.arange(20)
        return {**r, "masks": np.array([(grid[:, None] >= y0) & (grid[:, None] < y1) & (grid >= x0) & (grid < x1)
                                        for x0, y0, x1, y1 in r["boxes"]]).reshape(-1, 20, 20)}

    ref = result([[0, 0, 10, 10], [10, 10, 20, 20]], [0, 1])
    out = result([[10, 10, 20, 20], [0, 0, 10, 8], [0, 0, 10, 10]], [1, 0, 2])  # the last: another class
    for a, b in ((ref, out), (drawn(ref), drawn(out))):
        left, moves, ious = match(a, b)
        assert left == 1 and sorted(ious) == pytest.approx([0.8, 1.0]) and max(moves) == pytest.approx(0.1)
        assert match(a, {k: v[:0] for k, v in b.items()}) == (2, [], [])


@pytest.mark.parametrize("db,family", FAMILIES)
def test_no_fraction_is_added_to_whole_numbers(db, family):
    """torch-tensorrt makes the 0.5 of ``whole_numbers + 0.5`` whole too: a box half a cell off, without an error."""
    graph = torch.export.export(_live(db, family), (torch.randn(1, 3, 224, 224),)).run_decompositions().graph
    whole = [n for n in graph.nodes if n.op == "call_function" and any(isinstance(a, float) and a % 1 for a in n.args)
             and any(isinstance(a, torch.fx.Node) and not a.meta["val"].is_floating_point() for a in n.args)]
    assert not [n for n in whole if "where" not in str(n.target)], whole


def test_cross_view_pool_ceil_mode_only_when_it_matters():
    for side in (16, 17):  # a grid the pool divides, and one it does not
        x = torch.randn(2, 8, side, side)
        ceil = any(s % 2 for s in (side, side))
        assert torch.equal(F.avg_pool2d(x, 2, ceil_mode=True), F.avg_pool2d(x, 2, ceil_mode=ceil))
    model = _live(None)  # and a set at a size whose grid the pool does not divide (17 x 17) still runs
    with torch.no_grad():
        out = model(torch.randn(2, 3, 238, 238), one_set=True)
    assert torch.isfinite(out["class_queries_logits"]).all()


@pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("torch_tensorrt") is None,
                    reason="needs a GPU and torch-tensorrt")
def test_real_trunk_engines_of_a_set_in_its_own_shapes(tmp_path):
    ok, why = trt.available("cuda")
    if not ok:
        pytest.skip(why)
    model = _live(ARCHS[1]).cuda()
    x, ids, canvas = torch.randn(3, 3, 224, 224, device="cuda"), torch.zeros(3, dtype=torch.long), [(168, 224), (224, 168), (224, 224)]
    low = copy.deepcopy(model).half()
    with torch.no_grad():
        ref = low(x.half(), set_ids=ids, canvas=canvas)
        report = install(model, [EngineShape(c, trunk=True) for c in canvas], cache_dir=tmp_path)
        assert len(report["engines"]) == 3 and not report["refused"], report
        with torch.autocast("cuda", torch.bfloat16):
            out = model(x, set_ids=ids, canvas=canvas)
    assert report["passes"] == {"tensorrt": 1, "pytorch": 0}
    assert engine_gap(ref, out) < trt.MAX_GAP and trt.mask_gap(ref, out) < trt.MAX_MASK_GAP
    assert trt.other_gap(ref, out) < trt.MAX_OTHER_GAP


@pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("torch_tensorrt") is None,
                    reason="needs a GPU and torch-tensorrt")
@pytest.mark.parametrize("db,family", FAMILIES[1:])
def test_real_engines_in_int8(tmp_path, db, family):
    from eomt.engine.int8 import measure, rounded

    ok, why = trt.available("cuda")
    if not ok:
        pytest.skip(why)
    model, x = _live(db, family).cuda(), torch.randn(2, 3, 224, 224, device="cuda")
    model.meta = {"int8": measure(model, [x], contextlib.nullcontext)}
    with torch.no_grad():
        low = rounded(model)
        ref_one, ref_set = low(x[:1].half()), low(x.half(), one_set=True)
        report = install(model, plan(model, 224, set_sizes=(2,)), int8=True, cache_dir=tmp_path)  # an S: not by default
        assert len(report["engines"]) == 2 and all(e["int8"] for e in report["engines"]), report
        for ref, out in ((ref_one, model(x[:1])), (ref_set, model(x, one_set=True))):
            assert engine_gap(ref, out) < trt.MAX_GAP and trt.mask_gap(ref, out) < trt.MAX_MASK_GAP
            assert trt.other_gap(ref, out) < trt.MAX_OTHER_GAP
