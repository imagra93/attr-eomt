"""CPU tests for the inference-knob sweep tool and min_mask_area filter."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from PIL import Image

from eomt import build_model
from eomt.postprocess import postprocess_instance

IMGSZ = 140
NC = 3


def _make_synthetic_coco(tmp_path, n_images=3):
    """Write a tiny COCO val set (images + JSON) and return (img_dir, json_path)."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    images, annotations, ann_id = [], [], 1
    rng = np.random.default_rng(0)
    for i in range(1, n_images + 1):
        h, w = 32, 40
        arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{i}.png")
        images.append({"id": i, "file_name": f"{i}.png", "width": w, "height": h})
        # one square-ish polygon annotation per image
        x0, y0, bw, bh = 5, 5, 12, 10
        poly = [x0, y0, x0 + bw, y0, x0 + bw, y0 + bh, x0, y0 + bh]
        annotations.append({
            "id": ann_id, "image_id": i, "category_id": (i % NC) + 1,
            "segmentation": [poly], "area": float(bw * bh),
            "bbox": [x0, y0, bw, bh], "iscrowd": 0,
        })
        ann_id += 1
    categories = [{"id": c + 1, "name": f"class_{c}"} for c in range(NC)]
    data = {"images": images, "annotations": annotations, "categories": categories}
    json_path = tmp_path / "ann.json"
    json_path.write_text(json.dumps(data))
    return img_dir, json_path


def test_min_mask_area_filters_specks():
    """min_mask_area drops binarized masks below the threshold; 0 keeps everything."""
    torch.manual_seed(0)
    q = 8
    # Build logits where exactly one query has a tiny positive mask and the rest big.
    masks = torch.full((1, q, 10, 10), -10.0)
    masks[0, 0, :1, :1] = 10.0          # query 0: 1 low-res px -> tiny after upsample
    masks[0, 1, :, :] = 10.0            # query 1: full mask
    cls = torch.full((1, q, NC + 1), -10.0)
    cls[0, 0, 0] = 10.0
    cls[0, 1, 1] = 10.0
    out = {"masks_queries_logits": masks, "class_queries_logits": cls}

    base = postprocess_instance(out, conf_thres=0.0, original_size=(20, 20), max_det=q)
    filt = postprocess_instance(out, conf_thres=0.0, original_size=(20, 20), max_det=q,
                                min_mask_area=20.0)
    assert filt["num_detections"] < base["num_detections"]
    assert (filt["masks"].flatten(1).sum(1) >= 20).all()


def test_sweep_reproduces_evaluate_at_default_knobs(tmp_path):
    """The (0.0, 0.5, 100, 0) grid point must equal `evaluate` on the same checkpoint."""
    from eomt.data import CocoValImages
    from eomt.engine import evaluate, sweep

    torch.manual_seed(0)
    img_dir, json_path = _make_synthetic_coco(tmp_path)
    model = build_model("s", nc=NC, imgsz=IMGSZ).eval()
    val_ds = CocoValImages(img_dir, json_path, imgsz=IMGSZ, letterbox=True)

    ref = evaluate(model, val_ds, device="cpu", batch_size=2, num_workers=0,
                   conf_thres=0.0, max_det=100, mask_thresh=0.5, verbose=False)
    grid = [{"conf_thres": 0.0, "mask_thresh": 0.5, "max_det": 100, "min_mask_area": 0.0}]
    rows = sweep(model, val_ds, device="cpu", grid=grid, batch_size=2, num_workers=0,
                 verbose=False)

    assert len(rows) == 1
    for k in ("segm/mAP", "segm/mAP50", "segm/mAP_small", "segm/AR100"):
        assert rows[0][k] == pytest.approx(ref[k], abs=1e-6), k


def test_sweep_returns_one_row_per_grid_point(tmp_path):
    from eomt.data import CocoValImages
    from eomt.engine import sweep

    torch.manual_seed(0)
    img_dir, json_path = _make_synthetic_coco(tmp_path)
    model = build_model("s", nc=NC, imgsz=IMGSZ).eval()
    val_ds = CocoValImages(img_dir, json_path, imgsz=IMGSZ, letterbox=True)
    grid = [
        {"conf_thres": c, "mask_thresh": 0.5, "max_det": 100, "min_mask_area": 0.0}
        for c in (0.0, 0.3, 0.6)
    ]
    rows = sweep(model, val_ds, device="cpu", grid=grid, batch_size=2, num_workers=0,
                 verbose=False)
    assert len(rows) == 3
    assert all("segm/mAP" in r and r["conf_thres"] == g["conf_thres"]
               for r, g in zip(rows, grid))


@pytest.mark.parametrize("kind", ["bbox", "segm"])
def test_coco_evaluation_shared_over_processes_gives_the_same_numbers(tmp_path, monkeypatch, kind):
    """Many detections share their categories over processes: the numbers of one process, also with a category without
    detections, one without annotations and photos without either."""
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO

    import eomt.engine.validate as v

    rng = np.random.default_rng(0)

    def box(jitter=0.0):
        x, y, w, h = rng.uniform((0, 0, 4, 4), (60, 60, 40, 40))
        return [float(max(k + jitter * rng.normal(), 1.0)) for k in (x, y, w, h)]

    images = [{"id": i, "width": 100, "height": 100, "file_name": f"{i}.png"} for i in range(1, 13)]
    anns = [{"image_id": int(rng.integers(1, 11)), "category_id": int(rng.choice([2, 5, 7])), "bbox": box(), "iscrowd": 0}
            for _ in range(80)]

    def polygon(b):
        return [b[0], b[1], b[0] + b[2], b[1], b[0] + b[2], b[1] + b[3], b[0], b[1] + b[3]]

    for k, a in enumerate(anns):
        a.update(id=k + 1, area=a["bbox"][2] * a["bbox"][3], segmentation=[polygon(a["bbox"])])
    path = tmp_path / "gt.json"
    path.write_text(json.dumps({"images": images, "annotations": anns, "categories": [
        {"id": c, "name": str(c)} for c in (2, 5, 7, 9)]}))
    gt = COCO(str(path))
    dets = [{"image_id": a["image_id"], "category_id": c, "score": float(rng.random()),
             "bbox": [float(max(k + rng.normal(), 1.0)) for k in a["bbox"]]}
            for a in anns for c in (a["category_id"], 9) if c != 7]  # nothing found of 7, nothing annotated of 9
    if kind == "segm":
        for d in dets:
            d["segmentation"] = mask_utils.frPyObjects([polygon(d.pop("bbox"))], 100, 100)[0]

    dets = [{**d, "attrs": (0, int(rng.integers(2)))} for d in dets]  # an attribute, right half of the times
    attrs = dict(labels={a["id"]: (0, 1) for a in anns}, variants={"attrs": (1,)})
    alone = v._cocoeval(gt, [dict(d) for d in dets], gt.getImgIds(), kind, False, **attrs)
    monkeypatch.setattr(v, "_PARALLEL_FROM", 1)
    shared = v._cocoeval(gt, [dict(d) for d in dets], gt.getImgIds(), kind, False, **attrs)
    assert 0 < alone[f"attrs/{kind}/mAP"] < alone[f"{kind}/mAP"] < 1 and str(shared) == str(alone)  # str: NaN where nothing was annotated

    # a process evaluates several categories: the one without detections borrows a result the process has already used
    of = {c: [dict(d) for d in dets if d["category_id"] == c] for c in (dets[0]["category_id"], 9)}
    monkeypatch.setattr(v, "_shared_eval", (gt, of, gt.getImgIds(), kind, None, {}))
    first, *_ = v._category_curves(dets[0]["category_id"])
    none, *_ = v._category_curves(7)
    assert first.max() > 0 and none.max() == 0
