"""INT8 for the ViT blocks' linear layers (eomt.engine.int8): how near the rounded copy stays, who keeps the ranges, and when an
engine in INT8 is used (CPU; the real engine, in test_tensorrt.py)."""

from __future__ import annotations

import contextlib
import copy

import pytest
import torch

from eomt import EoMT, average_checkpoints, build_model, load_model, save_checkpoint
from eomt.engine import int8, tensorrt
from eomt.engine.fast import fused
from eomt.engine.slim import cut
from eomt.serialization import checkpoint_of, format_summary


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model("s", nc=2, imgsz=112).eval()


@pytest.fixture(scope="module")
def photos():
    return [torch.randn(2, 3, 112, 112, generator=torch.Generator().manual_seed(i)) for i in range(2)]


def with_ranges(model, photos):
    model = copy.deepcopy(model)
    model.meta = {"int8": int8.measure(model, photos, contextlib.nullcontext)}
    return model


def strays(model, photos) -> float:
    """How far INT8 takes the class logits, by their largest magnitude."""
    with torch.no_grad():
        return max(tensorrt.engine_gap(fused(model)(x), int8.rounded(model)(x.half())) for x in photos)


def test_the_rounded_copy_answers_as_the_model_whatever_the_size_of_its_channels(model, photos):
    plain, spread = with_ranges(model, photos), copy.deepcopy(model)
    with torch.no_grad():
        for block in spread.eomt.layers:  # neurons that never fire, one far larger, a few channels hundreds of times the others
            block.mlp.fc1.weight[:3], block.mlp.fc1.bias[:3] = 0, -20
            block.mlp.fc1.weight[3] *= 60
            block.mlp.fc2.weight[:, 3] /= 6
            joint = [getattr(block.attention, f"{k}_proj") for k in "qkv"]
            for norm, readers in ((block.norm1, joint), (block.norm2, [block.mlp.fc1])):
                for p in (norm.weight, norm.bias):
                    p[:3] *= 300
                for reader in readers:
                    reader.weight[:, :3] /= 300
    spread = with_ranges(spread, photos)
    low, high, _ = spread.meta["int8"]["0.qkv"]
    assert len(plain.meta["int8"]) == 4 * len(model.eomt.layers) and (high - low)[0] > 100 * (high - low)[5]
    near = strays(plain, photos)
    assert 0 < near < 0.02 and strays(spread, photos) < 2 * near


def test_what_a_layer_in_int8_does_about_the_rounding():
    torch.manual_seed(0)
    linear, x = torch.nn.Linear(256, 32), torch.nn.functional.gelu(2 * torch.randn(4000, 256))
    x[:, 7] = x[:, 7].abs() * 40  # one far larger
    low, high = x.amin(0).clamp(max=0), x.amax(0)

    def error(low=low, **kw):
        layer = int8.Linear8(linear, low, high, **kw)
        return layer(x[:, layer.of]) - linear(x)

    with torch.no_grad():
        several = error(more=8)  # less than without the copies, and than with the 0 in the middle of the integers
        assert several.square().mean() < min(0.3 * error().square().mean(), 0.5 * error(-high, more=8).square().mean())
        of = int8.Linear8(linear, low, high, more=8).of
        assert of.bincount().argmax() == 7 and len(of) == 264 and of.unique().equal(torch.arange(256))
        left = error(more=8, error=several.mean(0))
        assert left.mean(0).square().mean() < 0.3 * several.mean(0).square().mean()  # that of float16


def test_who_keeps_the_ranges(model, photos, tmp_path):
    whole = with_ranges(model, photos)
    save_checkpoint(checkpoint_of(whole), tmp_path / "a.pt")
    again = load_model(tmp_path / "a.pt", device="cpu")
    assert again.meta["int8"].keys() == whole.meta["int8"].keys()
    assert all(torch.equal(v, w) for k, found in whole.meta["int8"].items() for v, w in zip(found, again.meta["int8"][k]))
    assert "int8" not in cut(again, fpn_scales=None, mlp=1.0).meta  # another network: other tokens
    assert "int8" not in average_checkpoints([tmp_path / "a.pt"] * 2)


def test_faster_by_nothing_only_measures_the_ranges(model, tmp_path):
    from PIL import Image

    for i in range(6):
        Image.new("RGB", (40, 30), (40 * i, 90, 160)).save(tmp_path / f"{i}.png")
    save_checkpoint(checkpoint_of(model), tmp_path / "whole.pt")
    fast = EoMT(tmp_path / "whole.pt", device="cpu").slim(tmp_path, faster=0, save=tmp_path / "fast.pt", workers=0)
    assert len(fast.model.meta["int8"]) == 4 * len(model.eomt.layers) and not fast.model.arch
    assert all(torch.equal(v, fast.model.state_dict()[k]) for k, v in model.state_dict().items())
    assert "INT8 ranges" in format_summary(fast.info())


def test_an_engine_in_int8_that_fails_is_built_in_float16(model, photos, monkeypatch, tmp_path):
    built, own = [], {"gap": 0.2, "mask_gap": 0.0, "other_gap": 0.0}

    def build(model, shape, *, int8, **kw):
        built.append(int8)
        if int8 and shape.side == 112:
            raise RuntimeError("no kernel")
        gaps = {"gap": 0.5 if int8 else 0.01, "mask_gap": 0.0, "other_gap": 0.0}
        return None, {**gaps, "int8": own} if int8 and shape.side == 140 else gaps, False  # at 168, wrong in float16 already

    monkeypatch.setattr(tensorrt, "available", lambda device: (True, ""))
    monkeypatch.setattr(tensorrt, "_engine_dir", lambda *a: (tmp_path, False))
    monkeypatch.setattr(tensorrt, "build", build)
    ranged, shapes = with_ranges(model, photos), [tensorrt.EngineShape(side) for side in (112, 140, 168)]
    report = tensorrt.install(ranged, shapes, int8=True)
    assert built == [True, False, True, False, True] and [e["shape"] for e in report["engines"]] == ["112px x1", "140px x1"]
    assert [bool(e["int8"]) for e in report["refused"]] == [True, False] and len(report["failed"]) == 1
    built.clear()
    tensorrt.install(ranged, shapes), tensorrt.install(model, shapes)  # an S does not gain, or without ranges: not by default
    assert built == [False] * 6
    monkeypatch.setattr(tensorrt, "INT8_FROM", 384)
    tensorrt.install(ranged, shapes[2:])
    assert built[6:] == [True]
    with pytest.raises(ValueError, match="no ranges"):
        tensorrt.install(model, shapes, int8=True)


def test_an_engine_in_int8_may_stray_twice_as_much_as_int8_itself():
    gaps = {"gap": 0.15, "mask_gap": 0.01, "other_gap": 0.01}
    own = {"gap": 0.08, "mask_gap": 0.0, "other_gap": 0.0}
    assert not tensorrt._within(gaps, 0.1, 0.02) and tensorrt._within({**gaps, "int8": own}, 0.1, 0.02)
    assert not tensorrt._within({**gaps, "gap": 0.17, "int8": own}, 0.1, 0.02)
    assert not tensorrt._within({**gaps, "mask_gap": 0.03, "int8": own}, 0.1, 0.02)
    assert not tensorrt._within({**gaps, "gap": float("nan"), "int8": own}, 0.1, 0.02)
    assert not tensorrt._within({**gaps, "int8": {**own, "gap": 0.6}}, 0.1, 0.02)  # and INT8 itself, not without a limit
