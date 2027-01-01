"""Slimming (eomt.engine.slim): what a cut leaves and how it is fitted, the healing, and what a checkpoint keeps of it (CPU, no
network)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch
from PIL import Image

from eomt import EoMT, average_checkpoints, build_model, load_model, save_checkpoint
from eomt.config import AuxHeadSpec
from eomt.engine import slim as slimming
from eomt.engine.slim import WEIGHTS, Photos, _alike, _answers, _far, _Fit, agreement, choose, cut, heal, healing_loss, rescale, scan
from eomt.model import Bridge
from eomt.serialization import checkpoint_of, format_summary, summarize_checkpoint

IMGSZ = 112
HEADS = [AuxHeadSpec("grade", 3, {0: "a", 1: "b", 2: "c"}, applies_to=frozenset({1})),
         AuxHeadSpec("size", 1, regression=True, mean=2.0, std=1.5)]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=IMGSZ, aux_heads=HEADS, fpn_scales=(2.0, 1.0, 0.5),
                    detail_branch={"width": 16, "fine": True, "upscale": True, "deform": True}).eval()
    for p in m.parameters():  # no module left at the zeros it starts from: each one counts
        p.data += 0.02 * torch.randn_like(p)
    m.rect = True
    return m


@pytest.fixture(scope="module")
def photo():
    return torch.randn(1, 3, IMGSZ, IMGSZ, generator=torch.Generator().manual_seed(0))


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """Twelve photos of two shapes."""
    rng, root = np.random.default_rng(0), tmp_path_factory.mktemp("photos")
    for i in range(12):
        small = rng.integers(0, 255, (6, 8, 3) if i % 2 else (8, 8, 3), dtype=np.uint8)
        Image.fromarray(small).resize((160, 120) if i % 2 else (160, 160), Image.BICUBIC).save(root / f"{i:02d}.png")
    return root


@pytest.fixture
def clock(monkeypatch):
    """The time of a model, without running it: by its weights, squared, so that the parts save less together than one by one."""
    monkeypatch.setattr(slimming, "_ms", lambda m, photos: (sum(p.numel() for p in m.parameters()) / 1e6) ** 2)


def answers(m, x):
    with torch.no_grad():
        out = m(x, keep_maps=True)
    return [out[k] for k in ("class_queries_logits", "masks_queries_logits", "quality_logits") if k in out] + [
        *out["aux_queries_logits"].values()]


def same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def far(teacher, m, x):
    """The healing's loss of ``m`` on ``x``."""
    with torch.no_grad():
        return _far(teacher, m, _answers(teacher, x), _answers(m, x))


def test_what_goes_without_a_fit_is_as_if_switched_off(model, photo):
    whole = answers(model, photo)
    assert same(answers(cut(model), photo), whole)  # nothing out: the same model
    assert "arch" not in checkpoint_of(model)  # and a whole one's checkpoint says nothing new
    slim = cut(model, fpn_blocks=[0, 3], detail_branch={"fine": False})
    assert slim.arch == {"fpn_blocks": [0, 3]} and slim.detail_cfg == {**model.detail_cfg, "fine": False}
    e, crosses, fine = model.eomt, list(model.eomt.cross_blocks), model.eomt.detail_branch.to_fine
    try:  # the model itself with those parts switched off
        e.fpn_blocks, e.detail_branch.to_fine = frozenset([0, 3]), None
        off = answers(model, photo)
    finally:
        e.fpn_blocks, e.detail_branch.to_fine = frozenset(range(4)), fine
    assert same(answers(slim, photo), off) and not same(off, whole) and list(e.cross_blocks) == crosses


@pytest.mark.parametrize("deform", [False, True])
def test_without_the_finest_level_of_the_bank(model, photo, deform):
    slim = cut(model, fpn_scales=(1.0, 0.5), detail_branch={"deform": deform})
    assert slim.fpn_scales == (1.0, 0.5) and slim.detail_cfg == {**model.detail_cfg, "fine": False, "deform": deform}
    bank, branch = model.eomt.bank, model.eomt.detail_branch
    fine, deforms = branch.to_fine, branch.deform
    biases = [d.weights.bias.data.clone() for d in deforms]

    def coarse(levels):
        n = levels[0].shape[-2] * levels[0].shape[-1]
        return tuple(x[:, n:] for x in type(bank).forward(bank, levels))

    try:  # the model itself without reading that level
        bank.forward, branch.to_fine, branch.deform = coarse, None, deforms if deform else None
        for d in deforms:  # a softmax that gives its points nothing
            d.weights.bias.data.view(d.heads, 2, d.points)[:, 1] = -1e4
        off = answers(model, photo)
    finally:
        del bank.forward
        branch.to_fine, branch.deform = fine, deforms
        for d, bias in zip(deforms, biases):
            d.weights.bias.data.copy_(bias)
    for a, b in zip(answers(slim, photo), off, strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="fpn_scales"):
        cut(model, fpn_scales=(4.0,))


def test_least_squares_with_the_inputs_that_matter():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4000, 12, generator=g) * torch.logspace(-1, 4, 12) + 3
    z[:, 4] = 0  # a dead one
    true = torch.randn(5, 12, generator=g) / torch.logspace(-1, 4, 12)
    true[:, [1, 7]] = 0  # and two that say nothing
    y = z @ true.T + 2
    fit = _Fit()
    for a in range(0, 4000, 1000):
        fit.add(z[a:a + 1000], y[a:a + 1000])
    kept, weight, bias = fit.solve(9)
    assert kept.tolist() == [0, 2, 3, 5, 6, 8, 9, 10, 11]
    torch.testing.assert_close(z[:, kept] @ weight.T + bias, y, atol=2e-2, rtol=0)  # a ridge of a thousandth


def test_the_weights_of_a_fit_are_those_that_float16_holds(model, folder):
    m = copy.deepcopy(model)
    for block in m.eomt.layers[:8]:
        block.mlp.fc1.bias.data[:600] -= 12  # neurons that hardly ever move
        block.layer_scale2.lambda1.data[:30] = 1e-8  # and outputs that hardly count

    def largest(net):
        return max(float(b.mlp.fc2.weight.abs().max()) for b in net.eomt.layers)

    slim = cut(m, folder, mlp=0.5, workers=0)
    assert largest(slim) < 20 * largest(m) and all(p.half().isfinite().all() for p in slim.parameters())


def test_blocks_and_neurons_out_and_the_rest_fitted(model, folder):
    slim = cut(model, folder, blocks=[2, 3, 6], mlp=0.5, workers=0)
    assert slim.arch == {"layers": [768, 768, 0, 768, 768, 0, 768] + [1536] * 4} and slim.config.num_hidden_layers == 11
    assert [isinstance(b, Bridge) for b in slim.eomt.layers] == [w == 0 for w in slim.arch["layers"]]
    assert model.arch is None and len(model.eomt.layers) == 12  # the model itself is as it was
    x = next(Photos(folder, model).batches(4, 1, seed=1, workers=0))
    bare = cut(model, folder, blocks=[2, 3, 6], workers=0)
    for b in bare.eomt.layers:
        if isinstance(b, Bridge):  # the blocks simply gone
            b.proj.weight.data.zero_()
            b.proj.bias.data.zero_()
    assert far(model, model, x) < 1e-6
    assert far(model, slim, x) < 0.5 * far(model, bare, x)
    again = cut(slim, folder, blocks=[0], workers=0)  # a slimmed one, slimmed again
    assert again.arch["layers"] == [0, *slim.arch["layers"][1:]]


def test_a_model_with_few_blocks_left_is_scanned(model, folder, clock):
    few = cut(model, folder, blocks=[0, 1, 2, 3, 4], sample=8, workers=0)  # a bridge and three blocks below the queries
    cuts = [p["cut"] for p in scan(few, folder, sample=4, workers=0)["parts"]]
    assert [c for c in cuts if "blocks" in c] == [{"blocks": 1}, {"blocks": 2}]


def test_photos_in_which_the_teacher_sees_nothing(model, photo):
    less = cut(model, detail_branch=False)  # its masks are half the size
    with torch.no_grad():
        t, s = _answers(model, photo), _answers(less, photo)
    assert t["masks_queries_logits"].shape[-1] == 2 * s["masks_queries_logits"].shape[-1]
    t["class_queries_logits"][..., -1] += 100
    parts = healing_loss(model, less, t, s)
    assert parts["mask"] == parts["dice"] == parts["attributes"] == 0 and parts["class"] > 0


def test_a_photo_cut_short_does_not_end_it_nor_does_what_comes_after(model, folder, tmp_path, monkeypatch):
    for file in folder.iterdir():
        Image.open(file).convert("RGB").save(tmp_path / f"{file.stem}.jpg")
    broken = tmp_path / "03.jpg"
    broken.write_bytes(broken.read_bytes()[:2000])
    photos = Photos(tmp_path, model)
    assert photos[0, 3, 0].unique().numel() == 3 and photos[0, 4, 0].unique().numel() > 3  # black, each channel normalised
    assert agreement(model, model, photos)["extra"] == 0
    monkeypatch.setattr(slimming, "agreement", lambda *a: 1 / 0)
    save_checkpoint(checkpoint_of(model), tmp_path / "whole.pt")
    whole = EoMT(tmp_path / "whole.pt", device="cpu")
    with pytest.raises(ZeroDivisionError):
        whole.slim(tmp_path, save=tmp_path / "fast.pt", fpn_blocks=[3], steps=2, batch=2, workers=0)
    assert load_model(tmp_path / "fast.pt", device="cpu").arch == {"fpn_blocks": [3]}  # the healing is not lost
    with pytest.raises(ValueError, match="a folder"):
        whole.slim(tmp_path, save=tmp_path, fpn_blocks=[3])
    broken.unlink()
    with pytest.raises(FileNotFoundError):  # a disk that is gone does end it
        photos[0, 3, 0]


def test_healing_brings_it_nearer_and_leaves_the_teacher(model, folder):
    slim = cut(model, folder, blocks=[2, 3, 6], workers=0)
    for i, p in enumerate(slim.eomt.layers[2:].parameters()):  # an untrained model hardly uses its blocks: a cut that does hurt
        p.data += 0.02 * torch.randn(p.shape, generator=torch.Generator().manual_seed(i))
    x = next(Photos(folder, model).batches(4, 1, seed=1, workers=0))
    before, state = far(model, slim, x), {k: v.clone() for k, v in model.state_dict().items()}
    assert _alike(model, slim) == 2 and _alike(model, cut(model, fpn_blocks=[3])) == 8
    last = heal(slim, model, folder, steps=12, batch=3, lr=1e-4, workers=0)
    assert set(last) == {*WEIGHTS, "loss"} - {"box"} and far(model, slim, x) < 0.8 * before
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    assert _alike(model, slim) == 2  # what comes before the first cut is left alone
    assert not slim.training and all(p.requires_grad for p in slim.parameters())


def test_a_multiview_model_heals_with_sets_of_photos_too(folder):
    torch.manual_seed(0)
    whole = build_model("s", nc=2, imgsz=IMGSZ, fpn_scales=(1.0, 0.5), xview={}).eval()
    whole.rect = True
    slim = cut(whole, fpn_blocks=[3])
    for steps, learn in ((1, False), (2, True)):  # every other batch
        heal(slim, whole, folder, steps=steps, batch=2, lr=1e-3, workers=0)
        assert learn != all(torch.equal(p, q) for p, q in zip(whole.eomt.xview.parameters(), slim.eomt.xview.parameters()))


def test_a_checkpoint_keeps_what_was_cut(model, photo, folder, tmp_path):
    slim = cut(model, folder, blocks=[4], fpn_blocks=[3], detail_branch=False, workers=0)
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    save_checkpoint(checkpoint_of(slim), a)
    again = load_model(a, device="cpu")
    assert again.arch == slim.arch and same(answers(again, photo), answers(slim, photo))
    assert ("slimmed: 11 ViT blocks and 1 bridge, MLPs of 1536, bank in query blocks 3, no detail branch"
            in format_summary(summarize_checkpoint(a)))
    assert average_checkpoints([a, a])["arch"] == slim.arch
    save_checkpoint(checkpoint_of(model), b)
    with pytest.raises(ValueError, match="differ in arch"):
        average_checkpoints([a, b])


def test_how_many_blocks_finds_the_run_that_does_least(model, folder):
    idle = build_model("s", nc=2, imgsz=IMGSZ, aux_heads=HEADS, fpn_scales=(2.0, 1.0, 0.5)).eval()
    idle.rect = True
    for i, layer in enumerate(idle.eomt.layers):  # blocks 4 and 5 hardly do a thing
        for scale in (layer.layer_scale1, layer.layer_scale2):
            scale.lambda1.data.fill_(1e-4 if i in (4, 5) else 0.5)
    assert cut(idle, folder, blocks=2, sample=8, workers=0).arch == {"layers": [1536] * 4 + [0] + [1536] * 6}


def test_the_choice_takes_what_costs_least_for_each_ms_until_it_is_enough():
    found = {"ms": 40.0, "parts": [
        {"cut": {"detail_branch": {"fine": False}}, "ms": -0.1, "distance": 0.0},  # it saves nothing: it stays
        {"cut": {"detail_branch": {"deform": False}}, "ms": 3.0, "distance": 0.1},
        {"cut": {"detail_branch": False}, "ms": 5.0, "distance": 0.4},
        {"cut": {"fpn_blocks": [0, 1, 3]}, "ms": 1.0, "distance": 0.1},
        {"cut": {"fpn_blocks": [0, 2, 3]}, "ms": 1.0, "distance": 0.08},
        {"cut": {"fpn_blocks": [0, 1, 2]}, "ms": 1.0, "distance": 4.0},
        {"cut": {"mlp": 0.75}, "ms": 2.0, "distance": 0.4}, {"cut": {"mlp": 0.5}, "ms": 4.0, "distance": 1.2},
        {"cut": {"blocks": 1}, "ms": 0.1, "distance": 0.3}, {"cut": {"blocks": 2}, "ms": 2.0, "distance": 0.4}]}
    deform = {"detail_branch": {"deform": False}}
    assert choose(found, 0.05) == deform
    assert choose(found, 0.12) == {**deform, "fpn_blocks": [0, 3]}
    assert choose(found, 0.175) == {**deform, "fpn_blocks": [0, 3], "mlp": 0.75}
    assert choose(found, 0.2) == {**deform, "fpn_blocks": [0, 3], "mlp": 0.625}  # no more neurons than it takes
    assert choose(found, 0.27) == {**deform, "fpn_blocks": [0, 3], "mlp": 0.5, "blocks": 2}  # never the 1, which saves nothing
    assert choose(found, 0.9) == {"detail_branch": False, "fpn_blocks": [0, 3], "blocks": 2, "mlp": 0.5}  # all of it
    assert choose(found) == {**deform, "fpn_blocks": [0, 3]}  # what is nearly free


def test_the_scores_spread_as_the_teachers(model, photo):
    teacher, less = copy.deepcopy(model), copy.deepcopy(model)
    teacher.eomt.class_predictor.weight.data *= 4  # sure of something
    less.eomt.class_predictor.load_state_dict(teacher.eomt.class_predictor.state_dict())
    for part in less.eomt.class_predictor.parameters():
        part.data *= 0.8
    assert rescale(less, teacher, [photo]) == 1  # too few objects to tell
    assert rescale(less, teacher, [photo] * 8) == pytest.approx(1.25, rel=0.05)
    assert torch.allclose(less.eomt.class_predictor.weight, teacher.eomt.class_predictor.weight, rtol=0.05)


def test_how_alike_two_models_see(model, folder, monkeypatch):
    photos, twin = Photos(folder, model), copy.deepcopy(model)
    monkeypatch.setattr(model, "inference", {"conf_thres": 0.0, "max_det": 8}, raising=False)
    assert agreement(model, twin, photos) == {"found": 1, "extra": 0, "grade": 1, "size": 0}
    boxes = torch.tensor([[0.0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]])
    one = {"boxes": boxes, "classes": torch.tensor([0, 1, 1]), "aux": {"grade": {"ids": torch.tensor([-1, 2, 0])}},
           "aux_values": {"size": torch.tensor([float("nan"), 2.0, 5.0])}}
    other = {"boxes": boxes[[1, 0, 2]] + 1, "classes": torch.tensor([1, 0, 0]),  # the third, of another class
             "aux": {"grade": {"ids": torch.tensor([1, -1, -1])}}, "aux_values": {"size": torch.tensor([2.5, 1.0, 5.0])}}
    monkeypatch.setattr(slimming, "predict_batch", lambda m, images, **kw: [one if m is model else other])
    assert agreement(model, twin, photos) == pytest.approx({"found": 2 / 3, "extra": 1 / 3, "grade": 0, "size": 0.5})


def test_from_a_checkpoint_to_a_faster_one(model, folder, tmp_path):
    save_checkpoint(checkpoint_of(model), tmp_path / "whole.pt")
    whole = EoMT(tmp_path / "whole.pt", device="cpu")
    fast = whole.slim(folder, save=tmp_path / "fast.pt", mlp=0.5, fpn_blocks=[3], detail_branch={"deform": False}, steps=2, batch=2,
                      workers=0)
    assert fast.model.arch == {"layers": [768] * 8 + [1536] * 4, "fpn_blocks": [3]}
    assert "slimmed" in format_summary(fast.info()) and "deform False" in format_summary(fast.info())
    with pytest.raises(ValueError, match="not both"):
        whole.slim(folder, save=tmp_path / "no.pt", faster=0.3, mlp=0.5)
    with pytest.raises(ValueError, match="from 0 to 1"):
        whole.slim(folder, save=tmp_path / "no.pt", faster=30)
    with pytest.raises(ValueError, match="no photos"):  # its training's, which it does not know
        whole.slim(save=tmp_path / "no.pt", mlp=0.5)
    record = {"images": [{"file_name": f"{i:02d}.png"} for i in range(6)]}
    (tmp_path / "train.json").write_text(json.dumps(record))
    whole.model.meta = {"run_config": {"train_images": str(folder), "train_json": str(tmp_path / "train.json")}}
    assert whole._photos(None) == [folder / f"{i:02d}.png" for i in range(6)] and len(Photos(folder, whole.model, most=5)) == 5


def test_what_goes_is_measured(model, folder, clock, tmp_path, monkeypatch):
    found = scan(model, folder, sample=4, workers=0)
    assert [next(iter(p["cut"])) for p in found["parts"]] == (["detail_branch"] * 3 + ["fpn_blocks"] * 4 + ["fpn_scales"] + ["mlp"] * 2
                                                              + ["blocks"] * 3)
    assert found["ms"] > 0 and all(p["distance"] >= 0 for p in found["parts"])
    save_checkpoint(checkpoint_of(model), tmp_path / "whole.pt")
    whole = EoMT(tmp_path / "whole.pt", device="cpu")
    fast = whole.slim(folder, save=tmp_path / "fast.pt", faster=0.5, steps=0, workers=0)
    assert fast.model.arch and slimming._ms(fast.model, None) < 0.51 * found["ms"]  # one by one, less was enough for that
    dear = {"cut": {"mlp": 0.5}, "ms": 0.5, "distance": 9.0}
    monkeypatch.setattr(slimming, "scan", lambda *a, **kw: {"ms": 1.0, "parts": [dear]})
    monkeypatch.setattr(slimming, "_ms", lambda m, photos: 1.0 if m is whole.model else 1.1)
    assert not whole.slim(folder, save=tmp_path / "same.pt", steps=0, workers=0).model.arch  # nothing is free, whatever the clock


@pytest.mark.parametrize("maps", [True, False])
def test_a_detect_model_is_slimmed_as_one_of_masks(folder, photo, clock, tmp_path, maps):
    torch.manual_seed(0)
    whole = build_model("s", nc=2, imgsz=IMGSZ, aux_heads=HEADS, family="detect", box_maps=maps, fpn_scales=(2.0, 1.0, 0.5),
                        detail_branch={"width": 16, "fine": True, "upscale": True, "deform": True} if maps else None).eval()
    for p in whole.parameters():
        p.data += 0.02 * torch.randn_like(p)
    whole.rect = True
    if maps:  # what goes is as if switched off
        branch, deform, before = whole.eomt.detail_branch, whole.eomt.detail_branch.deform, answers(whole, photo)
        branch.deform = None
        off, branch.deform = answers(whole, photo), deform
        assert same(answers(cut(whole, detail_branch={"deform": False}), photo), off) and not same(off, before)
    found = scan(whole, folder, sample=4, workers=0)
    assert all(p["distance"] >= 0 for p in found["parts"]) and {"blocks": 1} in [p["cut"] for p in found["parts"]]
    slim = cut(whole, folder, blocks=[2, 3], workers=0)
    for i, p in enumerate(slim.eomt.layers.parameters()):
        p.data += 0.02 * torch.randn(p.shape, generator=torch.Generator().manual_seed(i))
    x = next(Photos(folder, whole).batches(4, 1, seed=1, workers=0))
    before = far(whole, slim, x)
    last = heal(slim, whole, folder, steps=12, batch=3, lr=1e-4, workers=0)
    assert set(last) == {*WEIGHTS, "loss"} - ({"mask", "dice"} if not maps else set()) and far(whole, slim, x) < 0.8 * before
    save_checkpoint(checkpoint_of(slim), tmp_path / "slim.pt")
    assert same(answers(load_model(tmp_path / "slim.pt", device="cpu"), photo), answers(slim, photo))


def test_what_cannot_be_is_refused(model):
    for kw, why in (({"blocks": [8]}, "0 to 7"), ({"blocks": [-1]}, "0 to 7"), ({"blocks": [1]}, "needs photos"),
                    ({"mlp": 0}, "mlp=0"), ({"fpn_blocks": []}, "fpn_blocks"), ({"fpn_blocks": [1, 4]}, "the query blocks"),
                    ({"detail_branch": {"defrom": False}}, "to turn off")):
        with pytest.raises(ValueError, match=why):
            cut(model, **kw)
    with pytest.raises(ValueError, match="no multi-scale bank"):
        cut(build_model("s", nc=2, imgsz=IMGSZ), fpn_blocks=[0])
    for arch in ({"heads": [3]}, {"layers": [1536] * 4}, {"layers": [1536] * 11 + [0]}, {"layers": [2000] * 12}):
        with pytest.raises(ValueError, match="arch"):
            build_model("s", nc=2, imgsz=IMGSZ, arch=arch)
