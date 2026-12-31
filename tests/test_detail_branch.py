"""The pixel-detail branch (mask path, fine level, the 368 guided mask, the deformable query attention), the warm start
that adds it or another upscale step or input size to a checkpoint, the close-ups of small instances, and a multi-view
post-training on a checkpoint with the branch."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

from eomt import EoMT, build_model
from eomt.data import CocoInstanceSeg
from eomt.data.transforms import AugConfig, TrainAugment
from eomt.engine.slim import cut
from eomt.serialization import checkpoint_of, load_model, save_checkpoint, wrap_checkpoint

IMGSZ, NC = 112, 3
FPN = (2.0, 1.0, 0.5)
MODES = [{"width": 16, "fine": False}, {"width": 16}, {"width": 16, "upscale": True},
         {"width": 16, "deform": True}, {"width": 16, "upscale": True, "deform": True}]


def _base():
    torch.manual_seed(0)
    return build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=FPN).eval()


@pytest.mark.parametrize("db", MODES)
def test_the_detail_branch_starts_as_its_checkpoint(db):
    base = _base()
    m = build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=FPN, detail_branch=db).eval()
    missing, unexpected = m.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("eomt.detail_branch.") for k in missing)
    x = torch.randn(2, 3, IMGSZ, IMGSZ)
    with torch.no_grad():
        ref, out = base(x), m(x)
    a, b = ref["masks_queries_logits"], out["masks_queries_logits"]
    if db.get("upscale"):  # one more step: the checkpoint's masks upsampled x2
        assert b.shape[-1] == 2 * a.shape[-1] and m.mask_steps == m.num_upscale_blocks + 1
        a = F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
    assert torch.equal(a, b)
    assert torch.equal(ref["class_queries_logits"], out["class_queries_logits"])


def test_the_detail_branch_trains_every_part():
    m = build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=FPN,
                    detail_branch={"width": 16, "upscale": True, "deform": True}).train()
    with torch.no_grad():  # past the zero init, so every part gets a gradient
        for p in m.eomt.detail_branch.parameters():
            p.add_(0.01 * torch.randn_like(p))
    x = torch.randn(2, 3, IMGSZ, IMGSZ)
    masks = [torch.zeros(2, IMGSZ, IMGSZ) for _ in range(2)]
    for t in masks:
        t[0, 10:13, 10:90] = 1
        t[1, 50:80, 50:80] = 1
    out = m(x, mask_labels=masks, class_labels=[torch.tensor([0, 1])] * 2)
    out["loss"].backward()
    no_grad = [n for n, p in m.eomt.detail_branch.named_parameters() if p.grad is None or not p.grad.abs().sum()]
    assert not no_grad, no_grad


def test_a_fine_detail_needs_the_fpn_fine_level():
    with pytest.raises(ValueError, match="2.0"):
        build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=(1.0, 0.5), detail_branch={"width": 16})
    build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=(1.0, 0.5), detail_branch={"width": 16, "fine": False,
                                                                                "deform": True})


@pytest.mark.parametrize("blocks", [1, 3])
def test_the_branch_upscale_needs_the_head_at_4x(blocks):
    # its step goes to a fixed 8x grid: after a 2x or 8x head it would not be the one x2 step mask_steps counts
    with pytest.raises(ValueError, match="num_upscale_blocks 2"):
        build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=FPN, num_upscale_blocks=blocks,
                    detail_branch={"width": 16, "upscale": True})
    build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=FPN, num_upscale_blocks=blocks, detail_branch={"width": 16})


def test_the_detail_branch_round_trips_through_a_checkpoint(tmp_path):
    db = {"width": 16, "upscale": True, "deform": True}
    torch.manual_seed(0)
    m = build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=FPN, detail_branch=db).eval()
    with torch.no_grad():
        for p in m.eomt.detail_branch.parameters():
            p.add_(0.01 * torch.randn_like(p))
    save_checkpoint(wrap_checkpoint(m.state_dict(), size="s", nc=NC, imgsz=IMGSZ, fpn_scales=m.fpn_scales,
                                    loss_weights=m.loss_weights, detail_branch=m.detail_cfg), tmp_path / "d.pt")
    back = load_model(tmp_path / "d.pt", device="cpu")
    assert back.detail_cfg == {"width": 16, "fine": True, "upscale": True, "deform": True}
    x = torch.randn(1, 3, IMGSZ, IMGSZ)
    with torch.no_grad():
        assert torch.equal(m(x)["masks_queries_logits"], back(x)["masks_queries_logits"])
    plain = _base()  # a checkpoint without the key loads with no branch
    save_checkpoint(wrap_checkpoint(plain.state_dict(), size="s", nc=NC, imgsz=IMGSZ, fpn_scales=plain.fpn_scales,
                                    loss_weights=plain.loss_weights), tmp_path / "p.pt")
    assert load_model(tmp_path / "p.pt", device="cpu").eomt.detail_branch is None


def test_the_detail_branch_exports_with_plain_ops():
    m = build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=FPN,
                    detail_branch={"width": 16, "upscale": True, "deform": True}).eval()
    ep = torch.export.export(m.eomt.detail_branch, (torch.randn(1, 3, IMGSZ, IMGSZ), (8, 8)))
    ops = {str(n.target).split(".")[1] for n in ep.graph.nodes if n.op == "call_function" and "aten" in str(n.target)}
    assert ops <= {"conv2d", "gelu", "layer_norm", "permute", "upsample_bilinear2d"}, ops
    torch.export.export(m, (torch.randn(1, 3, IMGSZ, IMGSZ),))  # the whole model, deformable attention included


# ------------------------------------------------------------------------------------------- warm start, end to end


def _coco(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    images, anns = [], []
    for i in range(4):
        images.append({"id": i + 1, "file_name": f"im{i}.png", "width": 160, "height": 120})
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(img_dir / f"im{i}.png")
        for cat, (x0, y0, x1, y1) in ((1, (10, 10, 70, 60)), (2, (60, 80, 150, 84))):
            anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": cat, "iscrowd": 0,
                         "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0),
                         "segmentation": [[x0, y0, x1, y0, x1, y1, x0, y1]]})
    jf = tmp_path / "coco.json"
    jf.write_text(json.dumps({"images": images, "annotations": anns,
                              "categories": [{"id": 1, "name": "blob"}, {"id": 2, "name": "line"}]}))
    return img_dir, jf


def _warm(tmp_path, img_dir, jf, init, name, imgsz=None, **model):
    from eomt.engine.train import train

    return train(train_images=str(img_dir), train_json=str(jf), val_images=str(img_dir), val_json=str(jf), size="s",
                 imgsz=imgsz, epochs=1, batch=2, nominal_batch=2, workers=0, device="cpu", amp=False, seed=0,
                 project=str(tmp_path / "runs"), name=name, init_weights=str(init), optim={"ema": False},
                 model=model)


def test_every_architecture_sees_the_same_photos_and_augmentations(tmp_path, monkeypatch):
    """With a seed, the train loader draws from its own RNG: a model whose init consumes more random numbers (the detail
    branch) still gets the same first batch, so variants compare on the same data."""
    import importlib

    tr = importlib.import_module("eomt.engine.train")  # the module (eomt.engine.train is also the function)
    img_dir, jf = _coco(tmp_path)
    first = []

    class Spy(tr.DataLoader):  # records the first batch the training loop takes from the train loader
        def __iter__(self):
            for i, batch in enumerate(super().__iter__()):
                if i == 0 and self.collate_fn is tr.collate_train:  # one epoch: once a run
                    first.append(batch[0])
                yield batch

    monkeypatch.setattr(tr, "DataLoader", Spy)
    for name, model in (("plain", {"detail_width": 0}), ("branch", {"detail_width": 16, "detail_deform": True})):
        tr.train(train_images=str(img_dir), train_json=str(jf), size="s", imgsz=IMGSZ, epochs=1, batch=2,
                 nominal_batch=2, workers=1, device="cpu", amp=False, pretrained=False, seed=0,
                 project=str(tmp_path / "runs"), name=name, optim={"ema": False}, model=model)
    assert len(first) == 2 and torch.equal(first[0], first[1])


def test_a_warm_start_adds_the_branch_an_upscale_step_or_another_input_size(tmp_path):
    img_dir, jf = _coco(tmp_path)
    torch.manual_seed(0)
    start = build_model("s", nc=2, imgsz=IMGSZ, fpn_scales=FPN)
    init = tmp_path / "init.pt"
    save_checkpoint(wrap_checkpoint(start.state_dict(), size="s", nc=2, imgsz=IMGSZ, fpn_scales=start.fpn_scales,
                                    loss_weights=start.loss_weights, num_upscale_blocks=2), init)
    _warm(tmp_path, img_dir, jf, init, "d", detail_width=16, detail_upscale=True, detail_deform=True)
    m = load_model(tmp_path / "runs" / "d" / "weights" / "last.pt", device="cpu")
    assert m.detail_cfg == {"width": 16, "fine": True, "upscale": True, "deform": True}
    _warm(tmp_path, img_dir, jf, init, "u3", num_upscale_blocks=3, detail_width=0)
    assert load_model(tmp_path / "runs" / "u3" / "weights" / "last.pt", device="cpu").num_upscale_blocks == 3
    _warm(tmp_path, img_dir, jf, init, "plain", detail_width=0)  # the branch off: the checkpoint's architecture and size
    plain = load_model(tmp_path / "runs" / "plain" / "weights" / "last.pt", device="cpu")
    assert plain.num_upscale_blocks == 2 and plain.detail_cfg is None and plain.image_size == IMGSZ
    _warm(tmp_path, img_dir, jf, init, "big", imgsz=IMGSZ + 28, detail_width=0)  # position embeddings resized
    big = load_model(tmp_path / "runs" / "big" / "weights" / "last.pt", device="cpu")
    assert big.image_size == IMGSZ + 28
    assert big.eomt.embeddings.position_embeddings.weight.shape[0] == ((IMGSZ + 28) // 14) ** 2


def test_the_branch_is_on_by_default_where_it_fits_and_a_warm_start_keeps_a_checkpoints_own(tmp_path):
    """3.2.0: new trainings get the whole branch (fine level, 368 mask, deformable attention) where the architecture has
    room for it; a warm start from a checkpoint without it adds it, one from a checkpoint with it keeps that one, and
    checkpoints from before the branch still load without it."""
    from eomt.engine.train import ModelConfig

    full = {"width": 128, "fine": True, "upscale": True, "deform": True}
    assert ModelConfig().detail_branch(FPN, None) == full
    assert ModelConfig().detail_branch(None, 3) == {**full, "fine": False, "upscale": False}  # no 2x level, 3 steps
    assert ModelConfig(detail_width=0).detail_branch(FPN, None) is None
    with pytest.raises(ValueError, match="fpn_scales must include 2.0"):  # asked for where it cannot be
        build_model("s", nc=2, imgsz=IMGSZ, fpn_scales=None,
                    detail_branch=ModelConfig(detail_fine=True).detail_branch(None, None))

    img_dir, jf = _coco(tmp_path)
    torch.manual_seed(0)
    start = build_model("s", nc=2, imgsz=IMGSZ, fpn_scales=FPN)
    init = tmp_path / "init.pt"  # a checkpoint from before the branch: no detail_branch key
    save_checkpoint(wrap_checkpoint(start.state_dict(), size="s", nc=2, imgsz=IMGSZ, fpn_scales=start.fpn_scales,
                                    loss_weights=start.loss_weights, num_upscale_blocks=2), init)
    assert load_model(init, device="cpu").detail_cfg is None
    _warm(tmp_path, img_dir, jf, init, "added", detail_width=16)  # added: the defaults where it fits
    added = tmp_path / "runs" / "added" / "weights" / "last.pt"
    assert load_model(added, device="cpu").detail_cfg == {**full, "width": 16}
    _warm(tmp_path, img_dir, jf, added, "kept", detail_width=32, detail_deform=False)  # the checkpoint's branch stays
    kept = load_model(tmp_path / "runs" / "kept" / "weights" / "last.pt", device="cpu")
    assert kept.detail_cfg == {**full, "width": 16}
    _warm(tmp_path, img_dir, jf, added, "dropped", detail_width=0)
    assert load_model(tmp_path / "runs" / "dropped" / "weights" / "last.pt", device="cpu").detail_cfg is None
    slim = tmp_path / "slim.pt"  # one that slimming took the branch out of stays without it
    save_checkpoint(checkpoint_of(cut(load_model(added, device="cpu"), detail_branch=False)), slim)
    _warm(tmp_path, img_dir, jf, slim, "slim")
    slim = load_model(tmp_path / "runs" / "slim" / "weights" / "last.pt", device="cpu")
    assert slim.detail_cfg is None and slim.arch == {"detail_branch": False}


# ----------------------------------------------------------------------------------------- close-ups of small ones


@pytest.mark.parametrize("on", [1, 255])  # 1: what the datasets decode their masks to
def test_close_ups_focus_on_small_instances_only(on):
    big = torch.zeros(1, 400, 400, dtype=torch.uint8)
    big[0, 50:350, 50:350] = on
    small = torch.zeros(1, 400, 400, dtype=torch.uint8)
    small[0, 200:210, 200:240] = on  # 10 x 40 px of a 400 px photo: ~4 x 16 px at 160
    aug = TrainAugment(160, AugConfig(zoom_prob=1.0, zoom_scale=(3.0, 3.0), zoom_small_px=32.0))
    assert aug._zoom_ok(big, None, False) is None  # only a large instance: no close-up
    ok = aug._zoom_ok(torch.cat([big, small]), None, False)
    assert ok.tolist() == [False, True]
    assert aug._zoom_ok(torch.cat([big, small]).float() / on, None, False).tolist() == [False, True]  # soft masks
    with pytest.raises(ValueError, match="zoom_small_px"):
        AugConfig(zoom_small_px=-1.0)


@pytest.mark.parametrize("on", [1, 255])
def test_a_thin_instance_is_small_wherever_it_lies(on):
    aug = TrainAugment(160, AugConfig(zoom_prob=1.0, zoom_scale=(3.0, 3.0), zoom_small_px=32.0))
    for offset in range(4):  # a 1 px line at any column
        thin = torch.zeros(1, 400, 400, dtype=torch.uint8)
        thin[0, 50:350, 100 + offset] = on
        assert aug._zoom_ok(thin, None, False).tolist() == [True]


# ----------------------------------------------------------------------------- multi-view post-training with the branch
# (upscale blocks, detail branch): every option of the branch (2 blocks + its upscale step = 8x), 3 plain blocks (8x)
MV_ARCHS = [(2, {"width": 16, "fine": True, "upscale": True, "deform": True}), (3, None)]


def _jitter(module):
    with torch.no_grad():  # a trained branch, not its zero start
        for p in module.parameters():
            p.add_(0.01 * torch.randn_like(p))


@pytest.mark.parametrize("ups,db", MV_ARCHS)
def test_cross_view_with_the_detail_branch_starts_as_the_identity(ups, db):
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=IMGSZ, fpn_scales=FPN, detail_branch=db, num_upscale_blocks=ups,
                    xview={"max_views": 3}, matcher={}).eval()
    m.init_xview()
    if db:
        _jitter(m.eomt.detail_branch)
    x = torch.randn(3, 3, IMGSZ, IMGSZ)
    with torch.no_grad():
        alone = m(x)
        together = m(x, set_ids=torch.zeros(3, dtype=torch.long))
    assert torch.equal(alone["masks_queries_logits"], together["masks_queries_logits"])
    for blk in m.eomt.xview:
        torch.nn.init.normal_(blk.gate.bias)
        torch.nn.init.normal_(blk.patch_gate.bias)
    with torch.no_grad():
        live = m(x, set_ids=torch.zeros(3, dtype=torch.long))
        again = m(x, set_ids=torch.zeros(3, dtype=torch.long), trunk=m.eomt.encode_trunk(x))
    assert not torch.allclose(live["masks_queries_logits"], alone["masks_queries_logits"])
    assert torch.equal(live["masks_queries_logits"], again["masks_queries_logits"])
    assert live["masks_queries_logits"].shape[-1] == IMGSZ // 14 * 2 ** m.mask_steps == 64  # 8x the grid


@pytest.mark.parametrize("ups,db", MV_ARCHS)
def test_post_training_keeps_the_branch_and_its_preset_trains_it(tmp_path, ups, db):
    from test_multiview import _post_train, _subject_coco  # noqa: E402  (tests/ is on sys.path)

    from eomt.engine.predict import predict_subject

    img_dir, jf = _subject_coco(tmp_path, n_s2=5)
    specs = CocoInstanceSeg(img_dir, jf, imgsz=IMGSZ).aux_specs
    torch.manual_seed(0)
    start = build_model("s", nc=2, imgsz=IMGSZ, aux_heads=specs, fpn_scales=FPN, detail_branch=db,
                        num_upscale_blocks=ups)
    if db:
        _jitter(start.eomt.detail_branch)
    init = tmp_path / "init.pt"
    save_checkpoint(wrap_checkpoint(start.state_dict(), size="s", nc=2, imgsz=IMGSZ, aux_heads=specs,
                                    aux_head_arch=start.aux_head_arch, fpn_scales=start.fpn_scales,
                                    loss_weights=start.loss_weights, num_upscale_blocks=ups,
                                    detail_branch=start.detail_cfg, inference={"conf_thres": 0.0}), init)
    before = start.state_dict()
    res = _post_train(tmp_path, img_dir, jf, init, "xv")  # preset "new": only the cross-view modules train
    post = load_model(res["best"], device="cpu")
    assert post.detail_cfg == db and post.num_upscale_blocks == ups and post.eomt.xview is not None
    after = post.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # the branch kept as the checkpoint had it
    assert "sets/segm/mAP_set" in EoMT(res["best"], device="cpu").val(multiview=True, workers=0)
    photos = [Image.open(img_dir / f"im{i}.png").convert("RGB") for i in range(4, 9)]
    out = predict_subject(post, photos, device="cpu", imgsz=IMGSZ, conf_thres=0.0, max_det=5, identities=True)
    assert len(out["images"]) == 5


def test_the_query_blocks_preset_trains_the_deformable_attention_and_the_readouts():
    from eomt.engine.train import TRAINABLE_PRESETS, build_multiview_optimizer

    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=IMGSZ, fpn_scales=FPN, detail_branch=MV_ARCHS[0][1], xview={"max_views": 3},
                    matcher={})
    preset = TRAINABLE_PRESETS["query_blocks"]
    opt = build_multiview_optimizer(m, 1e-4, 0.05, preset)
    group = {id(p): g for g in opt.param_groups for p in g["params"]}
    on = {}
    for name, p in m.named_parameters():
        if name.startswith("eomt.detail_branch.") and p.requires_grad:
            g = group[id(p)]
            on.setdefault(name.split(".")[2], set()).add((g["lr"], g["is_backbone"]))
    # the deformable attention with the query blocks (and their warmup), the readouts with the heads; the CNN frozen
    qb, heads = (1e-4 * preset["query_blocks"], True), (1e-4 * preset["heads"], False)
    assert on == {"deform": {qb}, "v4": {qb}, "v_fine": {qb}, "q4": {heads}, "q2": {heads}}, on
