"""TensorRT engines (eomt.engine.tensorrt): the dispatcher, the parity check, the plan; then real engines on a GPU."""
import copy
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from eomt.engine import tensorrt as trt
from eomt.engine.tensorrt import EngineShape, engine_gap, install, plan, uninstall
from eomt.tta import TTAConfig


class Tiny(torch.nn.Module):
    """Stands in for an EoMT model: its output dict, and what each call got."""

    patch_size = 14

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(1))
        self.eval()  # as a model is predicted with

    def forward(self, x, **kw):
        n = x.shape[0]
        return {"class_queries_logits": torch.full((n, 4, 3), 10.0, dtype=x.dtype),
                "masks_queries_logits": torch.ones(n, 4, 8, 8, dtype=x.dtype), "by": "pytorch", "kw": kw}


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
                "by": "engine", "dtype": x.dtype, "autocast": torch.is_autocast_enabled("cpu")}


@pytest.fixture
def fake(monkeypatch):
    """A fake torch_tensorrt whose engines answer with class logits off by ``state["shift"]`` and mask logits by
    ``state["mask_shift"]``; the builds' arguments in ``calls``."""
    calls, state = [], {"shift": 0.05, "mask_shift": 0.0}

    def compile(module, **kw):  # noqa: A001 - torch_tensorrt.compile's name
        calls.append({**kw, "dtype": next(module.parameters()).dtype})
        engine = FakeEngine(state)
        state.setdefault("built", []).append(engine)
        return engine

    disk = {}  # engines "saved": what load gives back for a file name

    def save(engine, path, **kw):
        assert kw["output_format"] == "exported_program" and kw["retrace"]
        Path(path).write_bytes(b"engine")
        disk[Path(path).name.replace(".tmp.pt2", ".pt2")] = engine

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
    kept = list(tmp_path.glob("*.pt2"))
    assert len(kept) == 1 and not list(tmp_path.glob("*.tmp*"))
    again = install(net, [EngineShape(64)], cache_dir=tmp_path)  # the same weights: loaded, not built
    assert len(calls) == 1 and again["engines"][0]["loaded"] is True
    assert net(torch.zeros(1, 3, 64, 64))["by"] == "engine"
    state["shift"] = 5.0  # an engine on disk is checked like a new one: off PyTorch, refused
    assert not install(net, [EngineShape(64)], cache_dir=tmp_path)["engines"] and len(calls) == 1
    state["shift"] = 0.05
    with torch.no_grad():
        net.w.add_(1)  # other weights: another engine, another file
    install(net, [EngineShape(64)], cache_dir=tmp_path)
    assert len(calls) == 2 and len(list(tmp_path.glob("*.pt2"))) == 2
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


def test_an_engine_off_pytorch_is_refused(fake, tmp_path):
    _, state = fake
    for shift in (5.0, float("nan")):  # 50% off, as an engine built wrong; or NaN
        state["shift"] = shift
        net = Tiny()
        report = install(net, [EngineShape(64)], cache_dir=tmp_path)
        assert not report["engines"] and len(report["refused"]) == 1 and "forward" not in vars(net)
        assert net(torch.zeros(1, 3, 64, 64))["by"] == "pytorch"
        assert not list(tmp_path.glob("*.pt2"))  # not kept on disk either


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
        return lambda x, h=None: {"class_queries_logits": torch.full((x.shape[0], 4, 3), 10.0, dtype=x.dtype),
                                  "masks_queries_logits": torch.ones(x.shape[0], 4, 8, 8, dtype=x.dtype),
                                  "by": "split" if h is not None else "engine"}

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


def _live(detail_branch):
    """A small multiview model whose zero-started parts are live (open cross-view gates, a branch off its zero start),
    so a converter that got them wrong would show."""
    from eomt.model import build_model

    torch.manual_seed(0)
    m = build_model("s", nc=5, imgsz=224, fpn_scales=FPN, detail_branch=detail_branch, num_upscale_blocks=2,
                    xview={"max_views": 3}, matcher={}).eval()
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
    assert one["class_queries_logits"].dtype == torch.float16
    assert one["masks_queries_logits"].shape[-1] == 224 // 14 * (8 if db else 4)  # the 368 guided mask: 8x the grid


@pytest.mark.parametrize("db", ARCHS)
def test_trunk_then_head_is_the_whole_forward(db):
    model = _live(db)
    x = torch.randn(3, 3, 224, 224)
    with torch.no_grad():
        whole = model(x, one_set=True)
        split = model(x, one_set=True, trunk=model.eomt.encode_trunk(x))
    for k in ("class_queries_logits", "masks_queries_logits"):
        assert torch.equal(whole[k], split[k])


@pytest.mark.parametrize("db", ARCHS)
def test_one_set_is_set_ids_all_equal(db):
    model = _live(db)
    for n in (1, 2, 3):
        x = torch.randn(n, 3, 224, 224)
        with torch.no_grad():
            a, b = model(x, one_set=True), model(x, set_ids=torch.zeros(n, dtype=torch.long))
        for k in ("class_queries_logits", "masks_queries_logits"):
            assert torch.equal(a[k], b[k])
    with torch.no_grad():  # the gates are open: a set differs from its photos alone
        assert not torch.equal(model(x, one_set=True)["class_queries_logits"], model(x)["class_queries_logits"])


def test_cross_view_pool_ceil_mode_only_when_it_matters():
    for side in (16, 17):  # a grid the pool divides, and one it does not
        x = torch.randn(2, 8, side, side)
        ceil = any(s % 2 for s in (side, side))
        assert torch.equal(F.avg_pool2d(x, 2, ceil_mode=True), F.avg_pool2d(x, 2, ceil_mode=ceil))
    model = _live(None)  # and a set at a size whose grid the pool does not divide (17 x 17) still runs
    with torch.no_grad():
        out = model(torch.randn(2, 3, 238, 238), one_set=True)
    assert torch.isfinite(out["class_queries_logits"]).all()
