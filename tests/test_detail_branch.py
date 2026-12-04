"""The pixel-detail branch (mask path, fine level, the 368 guided mask, the deformable query attention), the warm start
that adds it or another upscale step or input size to a checkpoint, and the close-ups of small instances."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

from eomt import build_model
from eomt.data.transforms import AugConfig, TrainAugment
from eomt.serialization import load_model, save_checkpoint, wrap_checkpoint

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
    _warm(tmp_path, img_dir, jf, init, "u3", num_upscale_blocks=3)
    assert load_model(tmp_path / "runs" / "u3" / "weights" / "last.pt", device="cpu").num_upscale_blocks == 3
    _warm(tmp_path, img_dir, jf, init, "plain")  # nothing set: the checkpoint's architecture and size
    plain = load_model(tmp_path / "runs" / "plain" / "weights" / "last.pt", device="cpu")
    assert plain.num_upscale_blocks == 2 and plain.detail_cfg is None and plain.image_size == IMGSZ
    _warm(tmp_path, img_dir, jf, init, "big", imgsz=IMGSZ + 28)  # another input size: position embeddings resized
    big = load_model(tmp_path / "runs" / "big" / "weights" / "last.pt", device="cpu")
    assert big.image_size == IMGSZ + 28
    assert big.eomt.embeddings.position_embeddings.weight.shape[0] == ((IMGSZ + 28) // 14) ** 2


# ----------------------------------------------------------------------------------------- close-ups of small ones


def test_close_ups_focus_on_small_instances_only():
    big = torch.zeros(1, 400, 400, dtype=torch.uint8)
    big[0, 50:350, 50:350] = 255
    small = torch.zeros(1, 400, 400, dtype=torch.uint8)
    small[0, 200:210, 200:240] = 255  # 10 x 40 px of a 400 px photo: ~4 x 16 px at 160
    aug = TrainAugment(160, AugConfig(zoom_prob=1.0, zoom_scale=(3.0, 3.0), zoom_small_px=32.0))
    assert aug._zoom_ok(big, None, False) is None  # only a large instance: no close-up
    ok = aug._zoom_ok(torch.cat([big, small]), None, False)
    assert ok.tolist() == [False, True]
    with pytest.raises(ValueError, match="zoom_small_px"):
        AugConfig(zoom_small_px=-1.0)
