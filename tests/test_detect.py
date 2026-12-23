"""The detect family: refined boxes, the box-quality head, rectangular inputs, negatives, close-ups. CPU, no network."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from eomt import EoMT
from eomt.box_loss import box_cxcywh_to_xyxy, box_iou, paired_box_iou
from eomt.data import AugConfig
from eomt.data.coco import CocoDetection, collate_train
from eomt.data.transforms import TrainAugment
from eomt.engine.predict import predict_batch
from eomt.engine.train import ModelConfig, train
from eomt.model import DeformableQueryAttention, build_model, map_boxes
from eomt.postprocess import postprocess_detection
from eomt.serialization import load_model, migrate_checkpoint, wrap_checkpoint
from eomt.tta import TTAConfig, View, _match_box_iou, _merge_boxes, predict_views

PLAIN = {"flip_prob": 0, "min_scale": 1.0, "max_scale": 1.0, "rotate_prob": 0, "shear_prob": 0, "perspective_prob": 0}


def _model(size=112, **kw):
    mc = ModelConfig()
    kw = {"fpn_scales": mc.fpn_scales, "detail_branch": mc.detail_branch(mc.fpn_scales), "box_refine": True, **kw}
    return build_model("s", nc=2, imgsz=size, family="detect", **kw)


@pytest.fixture
def data(tmp_path):
    """Three photos of 160 x 90: two with a big box and a small one, one without."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    images, anns = [], []
    rng = np.random.default_rng(0)
    for i in range(3):
        Image.fromarray(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8)).save(img_dir / f"{i}.png")
        images.append({"id": i, "file_name": f"{i}.png", "width": 160, "height": 90})
        for box, c in (([40, 20, 80, 50], 1), ([10, 60, 8, 8], 2)) if i < 2 else ():
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c, "bbox": box, "area": box[2] * box[3],
                         "iscrowd": 0})
    jf = tmp_path / "a.json"
    jf.write_text(json.dumps({"images": images, "annotations": anns,
                              "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}))
    return img_dir, jf


def test_the_refined_boxes_train_every_weight():
    torch.manual_seed(0)
    m = _model().train()
    boxes = [torch.tensor([[0.5, 0.5, 0.4, 0.4], [0.2, 0.2, 0.1, 0.1]]), torch.zeros(0, 4)]  # and a photo with none
    labels = [torch.tensor([0, 1]), torch.zeros(0, dtype=torch.long)]
    out = m(torch.randn(2, 3, 84, 112), box_labels=boxes, class_labels=labels)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and out["quality_logits"].shape == out["pred_boxes"].shape[:2]
    assert not [n for n, p in m.named_parameters() if p.grad is None]
    assert m.detail_cfg["deform"] and not m.detail_cfg["upscale"]
    m.eval()
    with torch.no_grad():
        b = m(torch.randn(1, 3, 84, 112))["pred_boxes"]
    assert (b > 0).all() and (b < 1).all()


def _marked(hw, x0, y0, x1, y1, on=4.0, off=-4.0):
    m = torch.full(hw, off)
    m[y0:y1, x0:x1] = on
    return m


def test_the_box_around_what_a_map_marks():
    maps = torch.stack([_marked((20, 40), 10, 5, 30, 15), _marked((20, 40), 0, 0, 40, 20), torch.full((20, 40), -9.0)])
    maps[2, 4, 8] = -5.0  # nothing above 0: around its highest cell
    got = box_cxcywh_to_xyxy(map_boxes(maps))
    assert torch.allclose(got[:2], torch.tensor([[0.25, 0.25, 0.75, 0.75], [0.0, 0, 1, 1]]), atol=1e-5)
    assert ((got[2, :2] < torch.tensor([8.5 / 40, 4.5 / 20])) & (got[2, 2:] > torch.tensor([8.5 / 40, 4.5 / 20]))).all()


def test_a_map_is_learned_from_its_box():
    crit = _model().eomt.criterion
    boxes, idx = [torch.tensor([[0.5, 0.5, 0.5, 0.5]])], [(torch.tensor([1]), torch.tensor([0]))]
    loss = {}
    for name, box in (("box", (10, 5, 30, 15)), ("part", (10, 5, 20, 15)), ("spill", (10, 5, 36, 15))):
        maps = torch.stack([torch.randn(20, 40), _marked((20, 40), *box, on=9.0, off=-9.0)])[None]
        loss[name] = crit.loss_maps(maps, boxes, idx, 1)["loss_map"].item()
    assert loss["box"] < 0.01 < min(loss["part"], loss["spill"])
    cross = _marked((20, 40), 19, 5, 21, 15, on=9.0, off=-9.0).maximum(_marked((20, 40), 10, 9, 30, 11, on=9.0, off=-9.0))
    # an object that touches its four sides and fills little of its box is as right as one that fills it
    assert crit.loss_maps(torch.stack([cross, cross])[None], boxes, idx, 1)["loss_map"].item() < 0.01


def test_the_step_moves_the_maps_box():
    r = _model().eomt.box_refiner
    maps, q = torch.stack([_marked((20, 40), 10, 5, 30, 15)] * 3)[None], torch.randn(1, 3, 384)
    assert torch.allclose(r(0, q, maps), torch.full((1, 3, 4), 0.5), atol=1e-4)  # the steps start at zero
    r.steps[0][-1].bias.data[0] = 0.5
    assert torch.allclose(torch.logit(r(0, q, maps))[0, 0], torch.tensor([0.5, 0, 0, 0]), atol=1e-3)


def test_the_points_are_sampled_inside_the_box():
    att = DeformableQueryAttention(32, levels=1, dim=32, heads=8, points=4)
    torch.nn.init.eye_(att.out.weight)
    ramp = (torch.arange(64).float() + 0.5).expand(64, 64) / 64  # each cell holds its x
    got = att(torch.zeros(1, 1, 32), torch.tensor([[[0.5, 0.5]]]), [ramp.expand(8, 4, 64, 64)], torch.tensor([[[0.4, 0.2]]]))
    # the first head's four points lie at 1/4 ... 4/4 of the way from the centre to the right edge
    assert got[0, 0, 0].item() == pytest.approx(0.5 + 0.2 * (1 + 2 + 3 + 4) / 16, abs=1e-3)


def test_the_quality_ranks_the_boxes():
    logits = torch.tensor([[[4.0, 0.0, 0.0], [5.0, 0.0, 0.0]]])
    out = {"pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.2, 0.2]]]), "class_queries_logits": logits,
           "quality_logits": torch.tensor([[2.0, -2.0]])}
    by = {s: postprocess_detection(out, 0.0, (100, 100), score=s) for s in ("quality", "class", "presence")}
    assert by["quality"]["query_idx"].tolist() == [0, 1] and by["class"]["query_idx"].tolist() == [1, 0]
    assert torch.equal(by["class"]["scores"], by["presence"]["scores"])
    plain = postprocess_detection({k: v for k, v in out.items() if k != "quality_logits"}, 0.0, (100, 100))
    assert torch.equal(plain["scores"], by["class"]["scores"])


def test_paired_iou_is_the_diagonal():
    a, b = box_cxcywh_to_xyxy(torch.rand(9, 4)), box_cxcywh_to_xyxy(torch.rand(9, 4))
    assert torch.allclose(paired_box_iou(a, b), box_iou(a, b)[0].diagonal(), atol=1e-5)


def test_a_box_comes_back_from_its_rectangle(data):
    """Dataset -> normalised boxes of the rectangular input -> the photo's pixels."""
    ds = CocoDetection(*data, imgsz=112, aug=PLAIN, rect=True)
    x, boxes, labels, _ = ds[0]
    assert x.shape == (3, 84, 112) and labels.tolist() == [0, 1]
    out = {"pred_boxes": boxes[None], "class_queries_logits": torch.tensor([[[9.0, 0, 0], [0, 8.0, 0]]])}
    meta = {"letterbox": True, "content_hw": (63, 112), "input_size": 112, "canvas_hw": (84, 112)}
    got = postprocess_detection(out, 0.0, (160, 90), preprocess_meta=meta)["boxes"]
    want = torch.tensor([[40.0, 20, 120, 70], [10, 60, 18, 68]])
    shift = got[0, :2] - want[0, :2]  # the window's origin is drawn along the padded side
    assert torch.allclose(got - shift.repeat(2), want, atol=1.0) and abs(shift[0]) < 1


def test_negatives_and_close_ups(data):
    assert len(CocoDetection(*data, imgsz=112)) == 2
    ds = CocoDetection(*data, imgsz=112, keep_empty=True, rect=True)
    x, boxes, labels, _ = ds[2]
    assert boxes.shape == (0, 4) and labels.numel() == 0
    assert collate_train([ds[0], ds[2]])[0].shape == (2, 3, 84, 112)
    tall = (torch.zeros(3, 112, 84), torch.tensor([[0.5, 0.5, 1.0, 1.0]]), torch.tensor([0]), {})
    x, boxes, *_ = collate_train([tall, ds[2]])  # shapes mixed in a batch: padded, and the boxes with them
    assert x.shape == (2, 3, 112, 112) and boxes[1].shape == (0, 4)
    assert torch.allclose(boxes[0], torch.tensor([[0.375, 0.5, 0.75, 1.0]]))
    large = ds.at_imgsz(224)  # imgsz_mix's view of the same data
    assert large[0][0].shape == (3, 140, 224) and large.coco is ds.coco and ds[0][0].shape == (3, 84, 112)
    tf = TrainAugment(112, AugConfig(**PLAIN, zoom_prob=1.0, zoom_scale=(2.0, 2.0), zoom_small_px=16))
    ds = CocoDetection(*data, imgsz=112, transform=tf)
    for _ in range(5):
        _, boxes, labels, _ = ds[0]
        assert tf.last_info["mode"] == "zoom" and 1 in labels.tolist()  # the small one stays in view


def test_a_turned_box_is_of_the_object_not_of_its_corners():
    tf = TrainAugment(112, AugConfig(**PLAIN))
    img, box = torch.zeros(3, 112, 112, dtype=torch.uint8), torch.tensor([[36.0, 46, 76, 66]])
    c = torch.tensor(56.0)
    for deg in (0, 90, 10):
        t = torch.deg2rad(torch.tensor(float(deg)))
        cos, sin = t.cos(), t.sin()
        m = torch.stack([torch.stack([cos, -sin, c - cos * c + sin * c]), torch.stack([sin, cos, c - sin * c - cos * c]),
                         torch.tensor([0.0, 0, 1])]).double().numpy()
        got = tf._crop(img, box, True, (112, 112), (112, 112), (0, 0), m)[1][0]
        if deg == 0:
            assert torch.allclose(got, box[0], atol=1e-3)
        elif deg == 90:
            assert torch.allclose(got, torch.tensor([46.0, 36, 66, 76]), atol=1e-3)
        else:
            hull = 40 * cos + 20 * sin
            assert 0.9 * hull < got[2] - got[0] < hull


def test_train_predict_and_resave(data, tmp_path):
    img_dir, jf = data
    res = train(train_images=str(img_dir), train_json=str(jf), val_images=str(img_dir), val_json=str(jf), size="s",
                family="detect", imgsz=112, epochs=1, batch=2, nominal_batch=2, workers=0, device="cpu", amp=False,
                pretrained=False, seed=0, keep_empty=True, project=str(tmp_path / "runs"), name="t")
    m = EoMT(tmp_path / "runs" / "t" / "weights" / "final.pt", device="cpu")
    assert res["last"].endswith("last.pt")
    assert m.model.box_refine and m.model.rect and m.model.eomt.quality_head is not None
    photo = str(img_dir / "0.png")
    a = m.predict(photo, conf_thres=0.0)
    m.save(tmp_path / "copy.pt")
    b = EoMT(tmp_path / "copy.pt", device="cpu").predict(photo, conf_thres=0.0)
    a, b = (r[0] if isinstance(r, list) else r for r in (a, b))
    assert a["num_detections"] and torch.equal(a["boxes"], b["boxes"]) and torch.equal(a["scores"], b["scores"])
    assert a["boxes"][:, [1, 3]].max() <= 90 and "masks" not in a
    assert m.val(batch=2, workers=0, score="class")["bbox/mAP"] >= 0  # on the run's own validation data


def test_a_checkpoint_from_before_predicts_as_it_did(tmp_path):
    """No refinement, no box quality, square inputs: what a detect checkpoint of 3.3.0 or earlier says of itself."""
    m = build_model("s", nc=2, imgsz=112, family="detect", loss_weights={"quality_weight": 0.0})
    ck = wrap_checkpoint(m.state_dict(), size="s", nc=2, imgsz=112, task="detect", letterbox=True,
                         loss_weights={k: v for k, v in m.loss_weights.items() if k != "quality_weight"})
    assert migrate_checkpoint(ck)["loss_weights"]["quality_weight"] == 0.0
    torch.save(ck, tmp_path / "old.pt")
    old = load_model(tmp_path / "old.pt", device="cpu")
    x = torch.randn(1, 3, 112, 112)
    with torch.no_grad():
        a, b = m.eval()(x), old(x)
    assert old.eomt.box_head is not None and not old.box_refine and not old.rect and "quality_logits" not in b
    assert torch.equal(a["pred_boxes"], b["pred_boxes"]) and torch.equal(a["class_queries_logits"], b["class_queries_logits"])


def test_views_merge_boxes():
    """Two tiles of a 200 x 100 image that overlap by 40 px, and the whole image."""
    cells = np.array([[0, 0, 100, 120], [0, 80, 100, 200], [0, 0, 100, 200]])
    both = np.array([[40.0, 20, 120, 60], [80, 22, 160, 60], [42, 20, 162, 60]])  # one object, cut by the tiles
    found = [{"gbox": both[i : i + 1], "classes": torch.tensor([0]), "scores": torch.tensor([0.9]), "cells": tuple(cells[i])}
             for i in range(3)]
    assert (_match_box_iou(found)[np.triu_indices(3, 1)] > 0.9).all()
    found[1]["classes"] = torch.tensor([1])
    assert _match_box_iou(found)[0, 1] == 0
    got = _merge_boxes(both, np.array([1.0, 1, 1]), cells, 100, 200)
    assert got == pytest.approx([41, 62 / 3, 161, 60])
    assert _merge_boxes(both[:2], np.array([1.0, 3]), cells[:2], 100, 200) == pytest.approx([40, 21.5, 160, 60])


def test_tta_and_the_evaluation(data):
    from eomt.data.coco import CocoValImages
    from eomt.engine.validate import evaluate

    torch.manual_seed(0)
    m = _model().eval()
    m.rect = True
    image = np.asarray(Image.open(data[0] / "0.png"))
    one = predict_views(m, image, TTAConfig(), imgsz=112, max_det=20)
    plain = predict_batch(m, [image], device="cpu", imgsz=112, conf_thres=0.0, max_det=20, amp=False)[0]
    assert torch.allclose(one["boxes"], plain["boxes"], atol=1e-3) and torch.allclose(one["scores"], plain["scores"])
    many = predict_views(m, image, TTAConfig(flip=True, scales=(1.0, 1.5), tiles=True, tile_size=100), imgsz=112)
    b = many["boxes"]
    assert "masks" not in many and b.shape == (many["num_detections"], 4)
    assert (b >= 0).all() and b[:, 2].max() <= 160 and b[:, 3].max() <= 90
    ds = CocoValImages(*data, imgsz=112)
    for kw in ({}, {"augment": True}):
        got = evaluate(m, ds, device="cpu", num_workers=0, verbose=False, **kw)
        assert {"bbox/mAP", "photo/f1", "photo/conf"} <= set(got) and "segm/mAP" not in got


def test_a_mirrored_view_gives_the_same_boxes(monkeypatch, data):
    m = _model().eval()
    image = np.asarray(Image.open(data[0] / "0.png"))
    plain = predict_views(m, np.ascontiguousarray(image[:, ::-1]), TTAConfig(), imgsz=112, max_det=20)
    monkeypatch.setattr("eomt.tta.make_views", lambda h, w, imgsz, cfg, patch=14: [View((0, 0, w, h), imgsz, True)])
    flipped = predict_views(m, image, TTAConfig(), imgsz=112, max_det=20)
    b = flipped["boxes"]
    assert torch.allclose(torch.stack([160 - b[:, 2], b[:, 1], 160 - b[:, 0], b[:, 3]], 1), plain["boxes"], atol=1e-3)


def test_a_detect_model_from_an_instance_one(data, tmp_path):
    mc = ModelConfig()
    m = build_model("s", nc=2, imgsz=112, fpn_scales=mc.fpn_scales, detail_branch=mc.detail_branch(mc.fpn_scales))
    torch.save(wrap_checkpoint(m.state_dict(), size="s", nc=2, imgsz=112, task="instance", letterbox=True, rect=True,
                               loss_weights=m.loss_weights, fpn_scales=m.fpn_scales, detail_branch=m.detail_cfg,
                               num_upscale_blocks=m.num_upscale_blocks), tmp_path / "masks.pt")
    img_dir, jf = (str(p) for p in data)
    kw = dict(train_images=img_dir, train_json=jf, epochs=1, batch=2, nominal_batch=2, workers=0, device="cpu", amp=False,
              init_weights=str(tmp_path / "masks.pt"), project=str(tmp_path / "runs"), seed=0, optim={"lr0": 1e-12})
    train(**kw, family="detect", name="boxes")
    d = load_model(tmp_path / "runs" / "boxes" / "weights" / "final.pt", device="cpu")
    assert d.family == "detect" and d.box_refine and d.rect and d.detail_cfg["deform"]
    for name in ("mask_head.fc3.weight", "upscale_block.block.0.conv1.weight", "quality_head.0.weight", "query.weight"):
        a, b = m.eomt.get_parameter(name), d.eomt.get_parameter(name)
        assert torch.allclose(a, b, atol=1e-5), name
