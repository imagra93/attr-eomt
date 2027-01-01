"""Several photos of one subject: the sets (eomt.data.subjects), the cross-view sublayers, the set matcher and its
loss, LoRA, the post-training, its validation, and prediction / linking of a subject's photos (CPU, tiny models)."""

from __future__ import annotations

import csv
import importlib
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image

from eomt import EoMT, build_model
from eomt.aux_cls import _patches_of_boxes, xview_attention_loss
from eomt.box_loss import masks_to_norm_boxes, share_inside
from eomt.lora import add_lora, merged_state_dict
from eomt.matcher import SetMatcher, dual_log_softmax, mask_boxes, matcher_loss
from eomt.data import CocoInstanceSeg, CocoSubjectSets, collate_sets, subjects_from_file_names
from eomt.data.subjects import UNKNOWN_IDS
from eomt.loss import EoMTLoss
from eomt.preprocess import preprocess_numpy, rect_canvas
from eomt.serialization import load_model, migrate_checkpoint, save_checkpoint, wrap_checkpoint

BLOB, LINE = (10, 10, 70, 60), (60, 80, 150, 92)
AUG = {"min_mask_mass": 0.0, "rotate_prob": 0.0, "shear_prob": 0.0, "perspective_prob": 0.0, "erasing_prob": 0.0}


def _poly(box):
    x0, y0, x1, y1 = box
    return [[x0, y0, x1, y0, x1, y1, x0, y1]]


def _subject_coco(tmp_path, n_s2: int = 2, heights=(120,)):
    """Two subjects: s1 of 3 photos, s2 of ``n_s2``, and a photo with no subject. In each subject the blob is one
    instance in every photo (in "s1" instance_id 7, a number in photo 1 and a string in the others; in "s2" the text id
    "blob-b"); photo 2 is annotated with positives only, photo 3 is input only; photos 3 and 4 have an ignore region (a
    crowd annotation) away from the blob and the line; the line has no instance id. The photos are 160 px wide and, in
    turn, ``heights`` high."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    images = [{"id": 1, "subject_id": "s1"}, {"id": 2, "subject_id": "s1", "supervision": "positives"},
              {"id": 3, "subject_id": "s1", "supervision": "none"}]
    images += [{"id": 4 + i, "subject_id": "s2"} for i in range(n_s2)] + [{"id": 4 + n_s2}]
    anns = []
    for im in images:
        im.update(file_name=f"im{im['id']}.png", width=160, height=heights[im["id"] % len(heights)])
        Image.fromarray(rng.integers(0, 255, (im["height"], 160, 3), dtype=np.uint8)).save(img_dir / im["file_name"])
        for cat, side, box in ((1, 0, BLOB), (2, 1, LINE)):
            x0, y0, x1, y1 = box
            anns.append({"id": len(anns) + 1, "image_id": im["id"], "category_id": cat, "iscrowd": 0,
                         "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0), "segmentation": _poly(box),
                         "attributes": {"side": side, "area": float((x1 - x0) * (y1 - y0))},
                         **({"instance_id": {1: 7, 2: "7", 3: "7"}.get(im["id"], "blob-b")}
                            if cat == 1 and "subject_id" in im else {})})
    for image_id in (3, 4):
        anns.append({"id": len(anns) + 1, "image_id": image_id, "category_id": 1, "iscrowd": 1,
                     "bbox": [100, 10, 50, 40], "area": 2000, "segmentation": _poly((100, 10, 150, 50))})
    coco = {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "blob"}, {"id": 2, "name": "line"}],
            "attributes": [{"name": "side", "flip_aware": {"left": "right"},
                            "categories": [{"id": 0, "name": "left"}, {"id": 1, "name": "center"},
                                           {"id": 2, "name": "right"}]},
                           {"name": "area", "type": "regression", "log": True, "crop": "scale"}]}
    jf = tmp_path / "subjects.json"
    jf.write_text(json.dumps(coco))
    return img_dir, jf


def _without_masks(jf):
    """The same file with boxes only."""
    coco = json.loads(jf.read_text())
    coco["annotations"] = [{k: v for k, v in a.items() if k != "segmentation"} for a in coco["annotations"]]
    jf.write_text(json.dumps(coco))


# ------------------------------------------------------------------------------------------------------------ sets


def test_sets_draw_photos_of_one_subject_with_their_links_and_partial_labels(tmp_path):
    img_dir, jf = _subject_coco(tmp_path)
    ds = CocoSubjectSets(img_dir, jf, imgsz=112, aug={**AUG, "min_scale": 1.0, "max_scale": 1.0}, seed=0,
                         sets={"max_views": 3, "p_shared": 1.0})
    assert len(ds) == 4 and ds.num_subjects == 2  # anchors: every photo of a subject that trains
    item = ds[0]  # anchor im1, subject s1: im2 shares the blob, im3 is input only (and shows the blob too)
    files = [ds.coco.loadImgs(i)[0]["file_name"] for i in item["photos"]]
    assert files[0] == "im1.png" and set(files) == {"im1.png", "im2.png", "im3.png"}
    s2 = ds[3]
    blobs_b = [v[4][v[2] == 0].tolist() for v in s2["views"]]  # a text id links the blob of both photos too
    assert len(blobs_b) == 2 and blobs_b[0] == blobs_b[1] and len(blobs_b[0]) == 1 and blobs_b[0][0] >= 0
    by_file = dict(zip(files, zip(item["views"], item["extras"])))
    (v1, e1), (v2, e2), (v3, e3) = by_file["im1.png"], by_file["im2.png"], by_file["im3.png"]
    assert (e1["neg"], e2["neg"], e3["neg"]) == (1.0, 0.0, 0.0)
    blob1 = v1[4][v1[2] == 0]
    assert len(blob1) == 1 and blob1[0] >= 0 and v2[4][v2[2] == 0].tolist() == blob1.tolist()  # 7 and "7": one
    assert (v1[4][v1[2] == 1] <= UNKNOWN_IDS).all()  # the line: no instance id, left out of the links
    assert len(v3[2]) == 0 and e3["ignore"].sum() > 0 and e1["ignore"].sum() == 0
    batch = collate_sets([item, ds[2]])
    assert len(batch) == 7 and batch[6]["neg_weight"].tolist()[:3] == [e["neg"] for e in item["extras"]]
    assert [m is not None for m in batch[6]["ignore"][:3]] == [f == "im3.png" for f in files]  # empty maps: None


def test_sets_flip_every_photo_of_a_set_together(tmp_path):
    img_dir, jf = _subject_coco(tmp_path)
    ds = CocoSubjectSets(img_dir, jf, imgsz=112, aug={**AUG, "flip_prob": 0.5, "min_scale": 1.0, "max_scale": 1.0},
                         sets={"max_views": 2, "p_shared": 1.0})
    torch.manual_seed(0)
    for _ in range(12):
        sides = {int(v[3]["side"][v[2] == 0][0]) for v in ds[3]["views"]}  # s2: the blob on the left in both
        assert len(sides) == 1  # left in both, or right in both: never mixed within a set


def test_unaugmented_sets_give_the_inputs_of_inference_and_the_same_after_a_round_trip(tmp_path):
    """Validation sets fit every photo to the input exactly where the inference letterbox puts it (top left), so the
    same sets give the same tensors however they are drawn: from the seed, or read back from a file."""
    img_dir, jf = _subject_coco(tmp_path)
    ds = CocoSubjectSets(img_dir, jf, imgsz=112, aug={"min_mask_mass": 0.0}, seed=0, augment=False)
    path = tmp_path / "sets.json"
    ds.write_sets(path)
    back = CocoSubjectSets(img_dir, jf, imgsz=112, aug={"min_mask_mass": 0.0}, augment=False,
                           fixed=CocoSubjectSets.read_sets(path))
    for i in range(len(ds)):
        a, b = ds[i], back[i]
        assert a["photos"] == b["photos"]
        for va, vb in zip(a["views"], b["views"]):
            assert torch.equal(va[0], vb[0]) and torch.equal(va[1], vb[1])
    view = ds[0]["views"][0]
    want, _ = preprocess_numpy(np.asarray(Image.open(img_dir / "im1.png").convert("RGB")), 112, letterbox=True)
    assert view[0][:, 84:].abs().max() < 1e-6                       # the padding below the photo, as inference has it
    assert (view[0] - torch.from_numpy(want)).abs().mean() < 0.05   # the same pixels (resampling aside)
    blob = view[1][view[2] == 0][0]
    assert abs(float(blob.sum()) - 60 * 50 * (112 / 160) ** 2) < 60 and int(view[3]["side"][view[2] == 0][0]) == 0


def test_the_photos_of_a_set_keep_their_own_shape(tmp_path):
    """``rect=True``: each photo on its own canvas, padded to the square. Unaugmented, the same tensors as without; in
    training nothing of the photo, nor of a band laid over it, is past its canvas."""
    img_dir, jf = _subject_coco(tmp_path, heights=(120, 160, 90))
    kw = dict(imgsz=112, aug={**AUG, "min_scale": 1.0, "max_scale": 1.0}, augment=False, seed=0)
    square, rect = CocoSubjectSets(img_dir, jf, **kw), CocoSubjectSets(img_dir, jf, **kw, rect=True)
    hw = {1: (112, 112), 2: (84, 112), 3: (84, 112), 4: (112, 112), 5: (84, 112)}  # 90 of 160: over 9/16, in patches of 28
    for a, b in zip((square[i] for i in range(len(square))), (rect[i] for i in range(len(rect)))):
        assert b["canvas"] == [hw[p] for p in b["photos"]] and "canvas" not in a and a["photos"] == b["photos"]
        for va, vb in zip(a["views"], b["views"]):
            assert torch.equal(va[0], vb[0]) and torch.equal(va[1], vb[1])
    train = CocoSubjectSets(img_dir, jf, imgsz=112, aug=AUG, rect=True, sets={"max_views": 3, "p_hard": 1.0})
    for seed in range(12):
        torch.manual_seed(seed)
        batch = collate_sets([train[0], train[3]])
        pixels, masks, canvas, ignore = batch[0], batch[1], batch[6]["canvas"], batch[6]["ignore"]
        assert len(canvas) == len(pixels) and pixels.shape[1:] == (3, 112, 112)
        for x, m, region, (h, w) in zip(pixels, masks, ignore, canvas):
            for t in (x, m, *([] if region is None else [region])):
                assert t.shape[-2:] == (112, 112) and float(t[..., h:, :].abs().sum() + t[..., w:].abs().sum()) == 0
    assert collate_sets([square[0]])[6]["canvas"] is None
    big = train.at_imgsz(168)[0]
    assert big["canvas"] == [rect_canvas((120, 160, 90)[p % 3], 160, 168) for p in big["photos"]]


def test_an_epoch_of_sets_begins_by_the_largest(tmp_path):
    from eomt.engine.batches import Batches

    img_dir, jf = _subject_coco(tmp_path, n_s2=5, heights=(120, 160))
    ds = CocoSubjectSets(img_dir, jf, imgsz=112, aug=AUG, rect=True, sets={"max_views": 3, "groups": "subject_id",
                                                                         "p_random": 0.5})
    pixels = ds.pixels()  # s1's 3 photos, s2's 3 and 2 (one of the groups is split), and as many drawn at random
    assert len(pixels) == len(ds) == 6 and pixels[3:] == [0, 0, 0] and max(pixels) > min(pixels[:3]) > 0
    for epoch in range(5):
        batches = Batches(len(ds), 1, seed=0, drop_last=True, pixels=pixels)
        batches.epoch = epoch
        order = [i for step in batches for _, i, _ in step]
        assert pixels[order[0]] == max(pixels) and sorted(order) == list(range(6))


def test_fixed_sets_keep_what_a_new_version_of_the_data_shares(tmp_path):
    img_dir, jf = _subject_coco(tmp_path)
    ds = CocoSubjectSets(img_dir, jf, imgsz=112, aug=AUG, seed=0, augment=False, sets={"max_views": 3})
    path = tmp_path / "sets.json"
    assert ds.write_sets(path) == len(ds)
    data = json.loads(jf.read_text())  # a new version of the data: photo 2 gone
    data["images"] = [im for im in data["images"] if im["id"] != 2]
    data["annotations"] = [a for a in data["annotations"] if a["image_id"] != 2]
    jf2 = tmp_path / "v2.json"
    jf2.write_text(json.dumps(data))
    v2 = CocoSubjectSets(img_dir, jf2, imgsz=112, aug=AUG, augment=False, fixed=CocoSubjectSets.read_sets(path))
    assert v2.fixed_report["dropped"] == 1 and v2.fixed_report["photos_left_out"] >= 1
    assert all(2 not in v2[i]["photos"] for i in range(len(v2)))


def test_hard_anchors_change_the_anchor_only(tmp_path):
    img_dir, jf = _subject_coco(tmp_path)
    ds = CocoSubjectSets(img_dir, jf, imgsz=112, aug=AUG, sets={"max_views": 2, "p_hard": 1.0, "hard": {"small": 1.0}})
    ratios = []
    for seed in range(20):  # one draw is noise (the companion's crop may cut its instance): the typical draw
        torch.manual_seed(seed)
        item = ds[3]
        assert item["case"] == "real_small"
        sizes = [float(v[1][v[2] == 0][0].sum()) for v in item["views"]]
        ratios.append(sizes[0] / sizes[1])
    assert np.median(ratios) < 0.5  # the anchor shrunk (0.35-0.6x the photo), its companion as usual


@pytest.mark.parametrize("rect", [False, True])
def test_sets_of_boxes_are_those_of_the_masks(tmp_path, rect):
    """The same photos, labels, links and regions to ignore, with the boxes around the masks; from a file without masks."""
    img_dir, jf = _subject_coco(tmp_path, n_s2=3, heights=(120, 160))
    kw = dict(imgsz=112, aug={**AUG, "flip_prob": 0.5, "min_scale": 0.6, "max_scale": 1.0}, seed=0, sets={"max_views": 3}, rect=rect)
    masks = CocoSubjectSets(img_dir, jf, **kw)
    _without_masks(jf)
    boxes = CocoSubjectSets(img_dir, jf, boxes=True, **kw)
    assert len(masks) == len(boxes) > 0
    regions = 0
    for a, b in zip(masks, boxes):
        assert a["photos"] == b["photos"] and a.get("canvas") == b.get("canvas")
        for (im_a, m, cls_a, at_a, id_a), (im_b, x, cls_b, at_b, id_b), ea, eb in zip(a["views"], b["views"], a["extras"], b["extras"]):
            assert (im_a - im_b).abs().mean() < 0.02 and ea["neg"] == eb["neg"]
            assert torch.equal(cls_a, cls_b) and torch.equal(id_a, id_b) and torch.equal(at_a["side"], at_b["side"])
            assert torch.allclose(masks_to_norm_boxes(m, 0.5), x, atol=1.5 / 112)
            assert (ea["ignore"] - eb["ignore"]).abs().sum() <= 0.1 * ea["ignore"].sum() + 1
            regions += bool(eb["ignore"].any())
    assert regions


def test_a_band_leaves_what_it_does_not_cover_of_a_box(tmp_path, monkeypatch):
    img_dir, jf = _subject_coco(tmp_path)
    ds = CocoSubjectSets(img_dir, jf, imgsz=112, aug=AUG, boxes=True, sets={"max_views": 2, "p_hard": 1.0, "hard": {"occluded": 1.0}})
    boxes, tf = torch.tensor([[10.5, 20.0, 50.5, 60.0], [70.0, 70.0, 90.0, 90.0]]), ds._tf[0]
    seen = set()
    for i in range(40):
        torch.manual_seed(i)
        tf.last_info = {"visible": torch.ones(2)}
        img, left = ds._occlude_boxes(torch.zeros(3, 112, 112), boxes, tf, n_inst=1)
        assert torch.equal(left[1], boxes[1]) or tf.last_info["visible"][1] < 1
        assert (left[:, :2] >= boxes[:, :2] - 0.51).all() and (left[:, 2:] <= boxes[:, 2:] + 0.51).all()
        assert 0 <= tf.last_info["visible"][0] < 1 and img.abs().sum() > 0
        seen.add(torch.equal(left[0].round(), boxes[0].round()))
    assert seen == {True, False}  # a band across the middle leaves the box, one along a side takes from it
    assert any((v[1][:, 2:] > 0).all() and len(v[1]) for v in ds[0]["views"])


def test_subjects_from_file_names(tmp_path):
    src = tmp_path / "a.json"
    src.write_text(json.dumps({"images": [{"id": 1, "file_name": "x/c1_a.jpg"}, {"id": 2, "file_name": "c1_b.jpg"},
                                          {"id": 3, "file_name": "c2_a.jpg"}, {"id": 4, "file_name": "solo.jpg"}],
                               "annotations": [], "categories": []}))
    assert subjects_from_file_names(src, tmp_path / "b.json") == {"subjects": 1, "images": 2}
    out = json.loads((tmp_path / "b.json").read_text())
    assert [im.get("subject_id") for im in out["images"]] == ["c1", "c1", None, None]


class _Cfg:
    num_labels, no_object_weight, class_weight, dice_weight, mask_weight = 2, 0.1, 2.0, 5.0, 5.0


def test_partial_labels_only_remove_no_object_terms():
    torch.manual_seed(0)
    crit = EoMTLoss(_Cfg())
    masks, logits = torch.randn(2, 5, 16, 16), torch.randn(2, 5, 3)
    gt = [torch.zeros(1, 32, 32), torch.zeros(1, 32, 32)]
    gt[0][0, :16, :16] = 1
    gt[1][0, 16:, 16:] = 1
    cls = [torch.tensor([0]), torch.tensor([1])]
    loss = lambda **kw: (torch.manual_seed(1), crit(masks, logits, gt, cls, **kw)[0])[1]  # noqa: E731 (BCE samples)
    base = loss()
    assert torch.allclose(base["loss_cross_entropy"], loss(neg_weight=torch.ones(2), ignore_masks=[None, None])["loss_cross_entropy"])
    part = loss(neg_weight=torch.tensor([1.0, 0.0]))  # photo 1 with positives only: its unmatched queries drop out
    assert part["loss_cross_entropy"] < base["loss_cross_entropy"]
    assert torch.allclose(part["loss_mask"], base["loss_mask"]) and torch.allclose(part["loss_dice"], base["loss_dice"])
    full = torch.ones(32, 32)  # an ignore map over the whole of photo 0 spares every unmatched query of it
    assert torch.allclose(loss(ignore_masks=[full, None])["loss_cross_entropy"],
                          loss(neg_weight=torch.tensor([0.0, 1.0]))["loss_cross_entropy"])


# ------------------------------------------------------------------------------------------- model and losses


def test_partial_labels_of_boxes_only_remove_no_object_terms():
    region = torch.zeros(100, 100)
    region[:, 50:] = 1.0
    share = share_inside(torch.tensor([[40.0, 0, 60, 10], [60, 60, 90, 90], [0, 0, 20, 20], [90, 90, 140, 140], [5, 5, 5, 5]]), region)
    assert share.tolist() == [0.5, 1.0, 0.0, 1.0, 0.0]
    model = build_model("s", nc=2, imgsz=112, family="detect", box_maps=True)
    loss = model.eomt.criterion
    boxes = torch.tensor([[0.2, 0.2, 0.2, 0.2], [0.75, 0.75, 0.2, 0.2], [0.3, 0.8, 0.2, 0.2]])[None].repeat(2, 1, 1)
    logits, targets = torch.randn(2, 3, 3), [boxes[0, :1], boxes[0, :0]]
    classes = [torch.tensor([1]), torch.zeros(0, dtype=torch.long)]
    full, pairs = loss(boxes, logits, targets, classes)
    same, _ = loss(boxes, logits, targets, classes, ignore_masks=[None, None], neg_weight=torch.ones(2))
    assert same["loss_cross_entropy"] == pytest.approx(float(full["loss_cross_entropy"]), abs=1e-6)
    w = loss.negative_weights(boxes, [region, None], torch.tensor([1.0, 0.0]))
    assert w.tolist() == [[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
    part, _ = loss(boxes, logits, targets, classes, ignore_masks=[region, None], neg_weight=torch.tensor([1.0, 0.0]))
    nll, eos = -logits.log_softmax(-1), loss.eos_coef
    q = int(pairs[0][0])  # the matched query of the first photo
    total = nll[0, q, 1] + eos * sum(nll[0, i, 2] for i in range(3) if i != q and i != 1)
    assert float(part["loss_cross_entropy"]) == pytest.approx(float(total / (1 + 5 * eos)), abs=1e-5)
    assert all(torch.equal(part[k], full[k]) for k in full if k != "loss_cross_entropy")


def test_boxes_of_photos_of_several_shapes_are_each_photos_own():
    """On its own input inside a larger square, a photo gives the boxes it gives alone, in shares of the square, and so
    does its loss reach every weight; photos together start as they are alone."""
    torch.manual_seed(0)
    model = build_model("s", nc=2, imgsz=112, family="detect", box_maps=True, xview={"max_views": 2}, fpn_scales=(2.0, 1.0),
                        detail_branch={}).eval()
    x = torch.randn(2, 3, 112, 112)
    x[1, :, 84:] = 0
    canvas = [(112, 112), (84, 112)]
    with torch.no_grad():
        alone = [model(x[:1])["pred_boxes"][0], model(x[1:, :, :84])["pred_boxes"][0] * torch.tensor([1, 0.75, 1, 0.75])]
        for kw in ({}, {"set_ids": torch.zeros(2)}):
            both = model(x, canvas=canvas, **kw)["pred_boxes"]
            assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(alone, both))
    model.train()
    target = torch.tensor([[0.5, 0.3, 0.3, 0.3]])
    out = model(x, box_labels=[target, target], class_labels=[torch.tensor([0])] * 2, canvas=canvas, set_ids=torch.zeros(2),
                keep_xview_attn=True)
    attn = xview_attention_loss(model, out, out["indices"], [torch.tensor([5]), torch.tensor([5])], [target, target], (112, 112))
    (out["loss"] + attn).backward()
    assert attn > 0 and all(p.grad is not None and p.grad.isfinite().all() for n, p in model.named_parameters() if "xview" in n)
    assert _patches_of_boxes(torch.tensor([[0.5, 0.3, 0.3, 0.3]]), (6, 8), (8, 8)).view(6, 8).nonzero().tolist() == [
        [r, c] for r in range(1, 4) for c in range(2, 6)]


def test_cross_view_starts_as_the_identity_and_leaves_a_photo_alone_unchanged():
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=112, xview={"max_views": 3}, matcher={}).eval()
    m.init_xview()
    x = torch.randn(3, 3, 112, 112)
    with torch.no_grad():
        alone = m(x)
        apart = m(x, set_ids=torch.tensor([0, 1, 2]))                 # every photo alone in its set
        together = m(x, set_ids=torch.zeros(3, dtype=torch.long))
    assert torch.equal(alone["class_queries_logits"], apart["class_queries_logits"])
    assert torch.equal(alone["masks_queries_logits"], together["masks_queries_logits"])  # closed gates: the identity
    for blk in m.eomt.xview:                                          # open gates: the set changes each photo
        torch.nn.init.normal_(blk.gate.bias)
        torch.nn.init.normal_(blk.patch_gate.bias)
    with torch.no_grad():
        live = m(x, set_ids=torch.zeros(3, dtype=torch.long))
        trunk = m.eomt.encode_trunk(x)
        again = m(x, set_ids=torch.zeros(3, dtype=torch.long), trunk=trunk)
    assert not torch.allclose(live["masks_queries_logits"], alone["masks_queries_logits"])
    assert torch.equal(live["masks_queries_logits"], again["masks_queries_logits"])  # the trunk once, the queries twice
    with torch.no_grad():
        assert torch.equal(m(x)["class_queries_logits"], alone["class_queries_logits"])  # a photo alone: unchanged


@pytest.mark.parametrize("trunk", [[], [7]])
@pytest.mark.parametrize("family", ["instance", "detect"])
def test_a_photo_seen_before_goes_with_others_as_in_their_set(family, trunk):
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=112, family=family, box_maps=family == "detect", xview={"max_views": 3, "trunk": trunk}).eval()
    m.init_xview()
    first, *rest = [*(m.eomt.xview_trunk or {}).values(), *m.eomt.xview]
    for gate in (first.gate, first.patch_gate):  # only the first sublayer: after it, a photo that read is not the one kept
        if gate is not None:
            torch.nn.init.normal_(gate.bias)
    x, one_set, geom = torch.randn(3, 3, 112, 112), torch.zeros(3, dtype=torch.long), "pred_boxes" if family == "detect" else "masks_queries_logits"
    with torch.no_grad():
        alone, pair, three = m(x[:1]), m(x[:2], set_ids=one_set[:2]), m(x, set_ids=one_set)
        b, c = (m(x[i:i + 1], keep=True) for i in (1, 2))
        assert "kept" not in alone and len(b["kept"]) == 1 + len(rest)
        assert torch.equal(b[geom], m(x[1:2])[geom])  # to be kept changes nothing
        with_b, with_both = m(x[:1], beside=[b["kept"]]), m(x[:1], beside=[b["kept"], c["kept"]], trunk=m.eomt.encode_trunk(x[:1]), keep=True)
        batch = m(x[:1].repeat(2, 1, 1, 1), beside=[b["kept"]])
    assert not torch.allclose(alone["class_queries_logits"], pair["class_queries_logits"][:1], atol=1e-3)
    for key in (geom, "class_queries_logits"):
        assert torch.allclose(with_b[key], pair[key][:1], atol=1e-4) and torch.allclose(batch[key][1:], pair[key][:1], atol=1e-4)
        assert torch.allclose(with_both[key], three[key][:1], atol=1e-4)
    assert len(with_both["kept"]) == len(b["kept"])  # one that read others is kept too
    for sub in rest:  # and with all of them open it is close to the set, and not the photo alone
        torch.nn.init.normal_(sub.patch_gate.bias, std=0.1)
    with torch.no_grad():
        near, key = [m(x[1:2], keep=True)["kept"]], "class_queries_logits"
        pair, got, alone = (o[key][:1] for o in (m(x[:2], set_ids=one_set[:2]), m(x[:1], beside=near), m(x[:1])))
        assert (got - pair).abs().mean() < 0.5 * (alone - pair).abs().mean()
        for wrong in (dict(keep=True), dict(beside=[b["kept"]], set_ids=one_set)):
            with pytest.raises(ValueError, match="keep"):
                m(x, **wrong)
        with pytest.raises(ValueError, match="cross-view"):
            build_model("s", nc=2, imgsz=112, family=family)(x[:1], keep=True)


def test_trunk_cross_view_starts_as_the_identity_and_the_trunk_splits_below_it(tmp_path):
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=112, xview={"max_views": 3, "trunk": [7, 5]}, matcher={}).eval()
    m.init_xview()
    enc = m.eomt
    assert sorted(enc.xview_trunk) == ["5", "7"] and enc.trunk_split == 6
    assert enc.xview_trunk["5"].gate is None                           # patches only: no queries below the blocks
    assert torch.equal(enc.xview_trunk["7"].attention.q_proj.weight, enc.layers[7].attention.q_proj.weight)
    plain = build_model("s", nc=2, imgsz=112, xview={"max_views": 3}, matcher={}).eval()
    assert plain.eomt.xview_trunk is None and plain.eomt.trunk_split == 8
    plain.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("eomt.xview_trunk.")})
    slim = build_model("s", nc=2, imgsz=112, xview={"trunk": 2}, arch={"layers": [1536] * 6 + [0] + [1536] * 4})
    slim.init_xview()  # a bridge right below the queries, which has no attention: that of the block before it
    assert torch.equal(slim.eomt.xview_trunk["6"].attention.q_proj.weight, slim.eomt.layers[5].attention.q_proj.weight)
    x = torch.randn(3, 3, 112, 112)
    one_set = torch.zeros(3, dtype=torch.long)
    with torch.no_grad():
        alone = m(x)
        closed = m(x, set_ids=one_set)
        ref = plain(x, set_ids=one_set)
    assert torch.equal(closed["masks_queries_logits"], ref["masks_queries_logits"])  # closed gates: no change at all
    for sub in enc.xview_trunk.values():                               # open only the trunk's gates
        torch.nn.init.normal_(sub.patch_gate.bias)
    with torch.no_grad():
        live = m(x, set_ids=one_set)
        again = m(x, set_ids=one_set, trunk=enc.encode_trunk(x))      # the shared part once, the rest per mode
        apart = m(x, set_ids=torch.tensor([0, 1, 2]))
        assert torch.equal(m(x)["class_queries_logits"], alone["class_queries_logits"])  # a photo alone: unchanged
    assert not torch.allclose(live["masks_queries_logits"], alone["masks_queries_logits"])
    assert torch.allclose(live["masks_queries_logits"], again["masks_queries_logits"], atol=1e-5)
    assert torch.equal(apart["class_queries_logits"], alone["class_queries_logits"])
    # the sublayers learn from the first step (tanh'(0) = 1) and a checkpoint keeps them
    m.train()
    out = m(x, set_ids=one_set)
    out["masks_queries_logits"].float().mean().backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0
               for n, p in m.named_parameters() if n.startswith("eomt.xview_trunk.") and "patch_gate" in n)
    save_checkpoint(wrap_checkpoint(m.state_dict(), size="s", nc=2, imgsz=112, loss_weights=m.loss_weights,
                                    xview=m.xview_cfg, matcher=m.matcher_cfg), tmp_path / "t.pt")
    back = load_model(tmp_path / "t.pt", device="cpu").eval()
    assert sorted(back.eomt.xview_trunk) == ["5", "7"]
    with torch.no_grad():
        assert torch.allclose(back(x, set_ids=one_set)["masks_queries_logits"], live["masks_queries_logits"], atol=1e-5)


def test_the_set_matcher_gives_dual_softmax_probabilities_and_its_loss_rewards_the_links():
    torch.manual_seed(0)
    scores = torch.randn(5, 5)
    photo = torch.tensor([0, 0, 1, 1, 1])
    valid = photo[:, None] != photo[None]
    log_p, log_bin = dual_log_softmax(scores, photo, valid, torch.tensor(0.5))
    p = log_p.exp()
    assert torch.equal(p[~valid], torch.zeros_like(p[~valid])) and float(p.max()) <= 1.0
    # each direction is a softmax over the other photo's instances and the bin
    assert torch.allclose(log_bin[0, 1].exp() + torch.softmax(torch.cat((scores[0, 2:], torch.tensor([0.5]))), 0)[:3].sum(),
                          torch.tensor(1.0), atol=1e-5)
    # the loss: low when the scores agree with the ids, high when swapped
    ids = torch.tensor([1, 2, 1, 2, 3])
    known = torch.ones(5, dtype=torch.bool)
    group = torch.zeros(5, dtype=torch.long)
    good = torch.full((5, 5), -5.0)
    good[0, 2] = good[2, 0] = good[1, 3] = good[3, 1] = 5.0
    swapped = torch.full((5, 5), -5.0)
    swapped[0, 3] = swapped[3, 0] = swapped[1, 2] = swapped[2, 1] = 5.0
    stats: dict = {}
    lg = matcher_loss(*dual_log_softmax(good, photo, valid, torch.tensor(0.0)), ids, photo, group, known, stats)
    ls = matcher_loss(*dual_log_softmax(swapped, photo, valid, torch.tensor(0.0)), ids, photo, group, known)
    assert lg < ls and float(stats["pos_p"]) > 0.9 and float(stats["paired"]) == pytest.approx(4 / 5)
    # the network: probabilities for every two instances of two photos of one group, 0 elsewhere
    matcher = SetMatcher(64, dim=32, layers=2, heads=4)
    feats, boxes = torch.randn(6, 64), torch.rand(6, 4)
    lp, _ = matcher(feats, boxes, torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([0, 0, 0, 0, 1, 1]))
    assert torch.isinf(lp[0, 4]) and torch.isinf(lp[0, 1]) and torch.isfinite(lp[0, 2])
    masks = torch.full((2, 10, 20), -1.0)
    masks[0, 2:5, 4:10] = 1.0
    assert torch.allclose(mask_boxes(masks), torch.tensor([[0.2, 0.2, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]]))


def test_lora_adapts_the_blocks_below_the_queries_and_merges_exactly():
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=112).eval()
    cfg = add_lora(m, rank=4, blocks=2)
    adapted = {n.split(".")[2] for n, _ in m.named_parameters() if ".lora_" in n}
    first = m.config.num_hidden_layers - m.config.num_blocks
    assert cfg == {"rank": 4, "alpha": 4.0, "blocks": 2} and adapted == {str(first - 2), str(first - 1)}
    x = torch.randn(1, 3, 112, 112)
    with torch.no_grad():
        start = m(x)["class_queries_logits"]
    for n, p in m.named_parameters():
        if "lora_b" in n:
            torch.nn.init.normal_(p, std=0.02)
    with torch.no_grad():
        adapted_out = m(x)["class_queries_logits"]
    plain = build_model("s", nc=2, imgsz=112).eval()
    plain.load_state_dict(merged_state_dict(m))                       # strict: plain keys only
    with torch.no_grad():
        merged = plain(x)["class_queries_logits"]
    assert not torch.allclose(start, adapted_out) and torch.allclose(adapted_out, merged, atol=1e-5)


def test_multi_view_checkpoints_before_3_1_are_refused():
    m = build_model("s", nc=2, imgsz=112, xview={})
    sd = m.state_dict()
    base = wrap_checkpoint(sd, size="s", nc=2, imgsz=112, loss_weights=m.loss_weights, xview=m.xview_cfg)
    old = {**base, "model": {**sd, "eomt.xview.0.null_logit": torch.zeros(6)}}
    with pytest.raises(ValueError, match="before attr-eomt 3.1"):
        migrate_checkpoint(old)
    with pytest.raises(ValueError, match="before attr-eomt 3.1"):
        migrate_checkpoint({**base, "match_dim": 384, "model": {**sd, "match_head.0.weight": torch.zeros(1)}})
    with pytest.raises(ValueError, match="compressed"):
        migrate_checkpoint({**base, "compression": {"recipe": "int8"}})
    assert migrate_checkpoint(base)["xview"] == m.xview_cfg


# ------------------------------------------------------------------------------------- post-training end to end


def _init_checkpoint(tmp_path, img_dir, jf, family="instance", **meta):
    """A single-photo checkpoint to post-train: ``(model, path)``."""
    specs = CocoInstanceSeg(img_dir, jf, imgsz=112).aux_specs
    torch.manual_seed(0)
    start = build_model("s", nc=2, imgsz=112, aux_heads=specs, family=family, box_maps=family == "detect")
    init = tmp_path / "init.pt"
    save_checkpoint(wrap_checkpoint(start.state_dict(), size="s", nc=2, imgsz=112, aux_heads=specs, task=family,
                                    box_maps=start.box_maps or None,
                                    aux_head_arch=start.aux_head_arch, fpn_scales=start.fpn_scales,
                                    loss_weights=start.loss_weights, inference={"conf_thres": 0.0}, **meta), init)
    return start, init


def _post_train(tmp_path, img_dir, jf, init, name, inference=None, imgsz=112, epochs=1, **multiview):
    from eomt.engine.train import train

    return train(train_images=str(img_dir), train_json=str(jf), val_images=str(img_dir), val_json=str(jf), size="s",
                 imgsz=imgsz, epochs=epochs, batch=2, nominal_batch=2, workers=0, device="cpu", amp=False, seed=0,
                 project=str(tmp_path / "runs"), name=name, init_weights=str(init), optim={"ema": False}, inference=inference,
                 multiview={"sets": {"max_views": 3, "sizes": {2: 1.0, 3: 1.0}}, **multiview})


def test_the_links_are_made_of_the_detections_inference_keeps(tmp_path, monkeypatch):
    trainer = importlib.import_module("eomt.engine.train")
    img_dir, jf = _subject_coco(tmp_path)
    _, init = _init_checkpoint(tmp_path, img_dir, jf)
    trained, scored = [], []
    negatives, sets = trainer._extra_negatives, trainer.evaluate_sets
    monkeypatch.setattr(trainer, "_extra_negatives", lambda *a: trained.append(a[4:]) or negatives(*a))
    monkeypatch.setattr(trainer, "evaluate_sets", lambda *a, **kw: scored.append((kw["link_conf"], kw["link_score"])) or sets(*a, **kw))
    res = _post_train(tmp_path, img_dir, jf, init, "kept", inference={"conf_thres": 0.01, "score": "presence"})
    EoMT(res["best"], device="cpu").val(multiview=True, workers=0)
    assert trained and set(trained) == {(0.01, "presence")} and scored == [(0.01, "presence")] * 2
    # a threshold fitted at each validation: the links of the next epoch are made at it
    trained.clear(), scored.clear()
    res = _post_train(tmp_path, img_dir, jf, init, "auto", {"conf_thres": "auto", "score": "presence"}, epochs=2)
    first, last = (round(float(r["val/photo/conf"]), 4) for r in csv.DictReader(open(tmp_path / "runs/auto/metrics.csv")))
    assert {c for c, _ in trained} == {0.3, first} and [c for c, _ in scored] == [0.3, first]
    assert load_model(res["final"], device="cpu").inference == {"conf_thres": last, "score": "presence"}


@pytest.mark.parametrize("family, rect", [("instance", False), ("instance", True), ("detect", False), ("detect", True)])
def test_post_training_freezes_the_checkpoint_and_its_validation_runs_standalone(tmp_path, monkeypatch, family, rect):
    """``rect``: from a checkpoint of rectangular inputs, each photo of a set in its own shape. ``detect``: from the boxes
    alone, with no mask in the data."""
    trainer = importlib.import_module("eomt.engine.train")  # eomt.engine.train is also the function's name
    img_dir, jf = _subject_coco(tmp_path, n_s2=5, heights=(120, 160))
    start, init = _init_checkpoint(tmp_path, img_dir, jf, family, rect=rect)
    kind = "segm" if family == "instance" else "bbox"
    if family == "detect":
        _without_masks(jf)
    seen, forward = [], trainer._Forward.forward
    monkeypatch.setattr(trainer._Forward, "forward", lambda self, *a: seen.append(a[6]["canvas"]) or forward(self, *a))
    res = _post_train(tmp_path, img_dir, jf, init, "xv", gate=["class"])
    post = load_model(res["best"], device="cpu")
    assert post.rect is rect and ({hw for c in seen for hw in c} == {(84, 112), (112, 112)} if rect else not any(seen))
    before, after = start.state_dict(), post.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)        # "new": only the added modules trained
    assert post.eomt.xview is not None and post.matcher is not None
    assert post.link_group_by == ("class",) and res["best_key"] == f"sets/{kind}/mAP_set"
    row = next(csv.DictReader(open(tmp_path / "runs" / "xv" / "metrics.csv")))
    thres = float(row["val/sets/match_gated/thres"])  # the links are calibrated as they are made: within the gate
    assert post.match_thres == pytest.approx(thres) if math.isfinite(thres) else post.match_thres is None
    for key in (f"val/{kind}/mAP", "val/photo/f1", "val/sets/photo/f1_alone", "val/sets/subject/f1_set",
                f"val/sets/{kind}/mAP_set", "val/sets/match/f1", "val/sets/match_gated/f1",
                "val/sets/reid/f1", "val/sets/match/cluster_f1", "val/sets/match_oracle/f1", "val/sets/reid_oracle/f1",
                "train/match_loss", "train/match/pos_p"):
        assert key in row
    # the standalone validation rebuilds the run's and gives its numbers; read back, the fixed sets give them too
    model = EoMT(res["best"], device="cpu")
    for kw in ({}, {"sets_file": str(tmp_path / "runs" / "xv" / "val_sets.json")}):
        got = model.val(multiview=True, workers=0, **kw)
        for key in (f"{kind}/mAP", "photo/f1", "photo/conf", "sets/photo/f1_alone", "sets/subject/f1_set",
                    f"sets/{kind}/mAP_alone", f"sets/{kind}/mAP_set", "sets/match/f1", "sets/reid/f1", "sets/match_oracle/f1"):
            assert got[key] == pytest.approx(float(row[f"val/{key}"]), abs=1e-6), (kw, key)
        assert {f"val/{k}" for k in got} == {k for k in row if k.startswith("val/")}  # every column has its value, and no other
        for key in (f"attrs/{kind}/mAP", f"sets/attrs/{kind}/mAP_linked_set", "sets/whole/f1_voted", "sets/gain/photo_f1_low",
                    "sets/instances/right_linked_set"):
            assert got[key] == pytest.approx(float(row[f"val/{key}"]), abs=1e-6, nan_ok=True), (kw, key)
    assert all((tmp_path / "runs" / "xv" / f).is_file() for f in ("report.html", "validation.json", "metrics.png"))

    # a subject of more photos than a set holds: predicted max_views at a time, linked across the groups
    from eomt.engine.predict import predict_subject

    photos = [Image.open(img_dir / f"im{i}.png").convert("RGB") for i in range(4, 9)]
    out = predict_subject(post, photos, device="cpu", imgsz=112, conf_thres=0.0, max_det=5, identities=True)
    assert out["config"]["groups"] == [[0, 1, 2], [3, 4]] and len(out["images"]) == 5
    assert all(len(r["identity_ids"]) == r["num_detections"] for r in out["images"])
    folder = tmp_path / "subject"
    folder.mkdir()
    for i, p in enumerate(photos):
        p.save(folder / f"{i}.png")
    linked = model.match(folder, plot=True, save=str(tmp_path / "match"), max_det=5)     # 5 photos: more than max_views is fine
    from eomt.engine.predict import link_defaults

    assert linked["num_images"] == 5 and linked["config"]["sim_thres"] == pytest.approx(link_defaults(post)[0])


def test_a_post_training_averaged_with_its_start_keeps_its_modules_and_gets_a_threshold_of_its_own(tmp_path, capsys):
    from scripts.average import main as average

    img_dir, jf = _subject_coco(tmp_path, n_s2=5)
    start, init = _init_checkpoint(tmp_path, img_dir, jf, names=["blob", "line"])
    res = _post_train(tmp_path, img_dir, jf, init, "xv", trainable="query_blocks")
    out = tmp_path / "mixed.pt"
    average([str(out), f"{init}:0.5", f"{res['final']}:0.5", "--calibrate", "--device", "cpu", "--workers", "0"])
    post, mixed = load_model(res["final"], device="cpu"), load_model(out, device="cpu")
    a, b = start.state_dict(), post.state_dict()
    for name, v in mixed.state_dict().items():
        assert torch.allclose(v, (a[name] + b[name]) / 2 if name in a else b[name], atol=1e-5), name
    assert any(name not in a for name in b) and any(not torch.equal(a[name], b[name]) for name in a)
    said = dict(line.split(": ") for line in capsys.readouterr().out.splitlines() if line.startswith("sets/"))
    thres = float(said["sets/match/thres"])                         # what the average's own validation gives
    assert mixed.match_thres == (pytest.approx(thres, abs=1e-4) if math.isfinite(thres) else post.match_thres)
    with pytest.raises(SystemExit, match="no multi-view post-training"):
        average([str(out), str(init), str(init), "--calibrate"])


def test_post_training_with_lora_and_attention_supervision(tmp_path):
    img_dir, jf = _subject_coco(tmp_path, n_s2=5)
    start, init = _init_checkpoint(tmp_path, img_dir, jf)
    res = _post_train(tmp_path, img_dir, jf, init, "lora", lora={"rank": 4, "blocks": 2}, attn_w=0.5)
    row = next(csv.DictReader(open(tmp_path / "runs" / "lora" / "metrics.csv")))
    assert math.isfinite(float(row["train/attn_loss"]))
    best = load_model(res["best"], device="cpu")                     # exported: the factors merged, plain keys
    last = load_model(res["last"], device="cpu")                     # the trainer state: merged on loading
    raw = torch.load(res["best"], map_location="cpu", weights_only=True)["model"]
    assert not any(".parametrizations." in k for k in raw)
    assert any(".parametrizations." in k for k in torch.load(res["last"], map_location="cpu", weights_only=True)["model"])
    first = start.config.num_hidden_layers - start.config.num_blocks
    moved = [k for k, v in start.state_dict().items() if not torch.equal(v, best.state_dict()[k])]
    assert moved and all(k.startswith((f"eomt.layers.{first - 2}.attention.", f"eomt.layers.{first - 1}.attention."))
                         for k in moved)                             # only the adapted projections changed
    assert set(last.state_dict()) == set(best.state_dict())


def test_post_training_with_trunk_cross_view_from_the_start_checkpoint(tmp_path):
    img_dir, jf = _subject_coco(tmp_path, n_s2=5)
    start, _ = _init_checkpoint(tmp_path, img_dir, jf)
    init = tmp_path / "init_trunk.pt"                                # the trainer reads xview from the start checkpoint
    save_checkpoint(wrap_checkpoint(start.state_dict(), size="s", nc=2, imgsz=112, aux_heads=start.aux_specs,
                                    aux_head_arch=start.aux_head_arch, fpn_scales=start.fpn_scales,
                                    loss_weights=start.loss_weights, inference={"conf_thres": 0.0},
                                    xview={"trunk": [6, 7]}), init)
    res = _post_train(tmp_path, img_dir, jf, init, "trunk", lora={"rank": 4, "blocks": 2})
    post = load_model(res["best"], device="cpu")
    assert sorted(post.eomt.xview_trunk) == ["6", "7"] and post.xview_cfg["trunk"] == [6, 7]
    fresh = build_model("s", nc=2, imgsz=112, aux_heads=start.aux_specs, xview={"trunk": [6, 7]})
    fresh.load_state_dict(start.state_dict(), strict=False)
    fresh.init_xview()                                               # where the trunk's sublayers started
    sd = post.state_dict()
    assert any(not torch.equal(v, sd[k]) for k, v in fresh.state_dict().items() if k.startswith("eomt.xview_trunk."))
    row = next(csv.DictReader(open(tmp_path / "runs" / "trunk" / "metrics.csv")))
    got = EoMT(res["best"], device="cpu").val(multiview=True, workers=0)
    for key in ("sets/segm/mAP_alone", "sets/segm/mAP_set", "sets/match/f1"):
        assert got[key] == pytest.approx(float(row[f"val/{key}"]), abs=1e-6), key


def test_post_training_with_loss_weights_of_its_own(tmp_path):
    import yaml

    img_dir, jf = _subject_coco(tmp_path)
    specs = CocoInstanceSeg(img_dir, jf, imgsz=112).aux_specs
    torch.manual_seed(0)
    start = build_model("s", nc=2, imgsz=112, aux_heads=specs, loss_weights={"iou_aware_cls": False})
    init = tmp_path / "init.pt"                                       # a class target that is not the default one
    save_checkpoint(wrap_checkpoint(start.state_dict(), size="s", nc=2, imgsz=112, aux_heads=specs,
                                    aux_head_arch=start.aux_head_arch, fpn_scales=start.fpn_scales,
                                    loss_weights=start.loss_weights, inference={"conf_thres": 0.0}), init)
    kept = load_model(_post_train(tmp_path, img_dir, jf, init, "kept", xview=False)["best"], device="cpu")
    assert kept.loss_weights == start.loss_weights and not kept.eomt.criterion.iou_aware_cls  # the checkpoint's stay
    res = _post_train(tmp_path, img_dir, jf, init, "own", xview=False, loss_weights={"iou_aware_cls": True})
    own = load_model(res["best"], device="cpu")
    assert own.loss_weights == {**start.loss_weights, "iou_aware_cls": True} and own.eomt.criterion.iou_aware_cls
    args = yaml.safe_load((tmp_path / "runs" / "own" / "args.yaml").read_text())
    assert args["model"]["loss_weights"]["iou_aware_cls"] is True
    assert args["multiview"]["loss_weights"] == {"iou_aware_cls": True}
    with pytest.raises(ValueError, match="quality head"):
        _post_train(tmp_path, img_dir, jf, init, "noq", xview=False, loss_weights={"quality_weight": 0.0})


def test_matching_without_cross_view(tmp_path, capsys):
    img_dir, jf = _subject_coco(tmp_path)
    _, init = _init_checkpoint(tmp_path, img_dir, jf)
    res = _post_train(tmp_path, img_dir, jf, init, "m", imgsz=224, xview=False)
    assert "imgsz=224 is not read: a post-training keeps its checkpoint's, 112" in capsys.readouterr().out
    post = load_model(res["best"], device="cpu")
    assert post.eomt.xview is None and post.matcher is not None and res["best_key"] == "sets/match/f1"
    with pytest.raises(ValueError, match="nothing to train"):
        _post_train(tmp_path, img_dir, jf, init, "none", xview=False, matching=False)


def test_trainable_presets_and_prefixes():
    from eomt.engine.train import MultiviewConfig, build_multiview_optimizer

    m = build_model("s", nc=2, imgsz=112, xview={}, matcher={})
    opt = build_multiview_optimizer(m, 1e-4, 0.05, MultiviewConfig(trainable="query_blocks").groups())
    lrs = {round(g["lr"] / 1e-4, 3) for g in opt.param_groups}
    assert lrs == {1.0, 0.4, 0.2}
    trained = {n for n, p in m.named_parameters() if p.requires_grad}
    assert any(n.startswith("eomt.layers.11.") for n in trained) and not any(n.startswith("eomt.layers.0.") for n in trained)
    build_multiview_optimizer(m, 1e-4, 0.05, {"xview": 1.0, "eomt.class_predictor": 0.0})
    assert not any(p.requires_grad for p in m.eomt.class_predictor.parameters())
    with pytest.raises(ValueError, match="neither a group"):
        build_multiview_optimizer(m, 1e-4, 0.05, {"xviews": 1.0})
    assert MultiviewConfig(xview=False).groups() == {"matcher": 1.0}             # no LoRA unless asked
    assert "lora" in MultiviewConfig(lora={"rank": 4}).groups()


def test_sets_from_groups_with_a_share_of_random_ones(tmp_path):
    """sets.groups: the photos of a subject with the same group value are one set (as inference groups them); p_random
    of the sets are random combinations on top; a photo with no group is a set alone."""
    img_dir, jf = _subject_coco(tmp_path, n_s2=4)
    data = json.loads(jf.read_text())
    group = {1: "a", 2: "a", 3: "b", 4: "x", 5: "x", 6: "x", 7: "x"}  # im8: no group; im3 is input only: no set
    for im in data["images"]:
        if im["id"] in group:
            im["group"] = group[im["id"]]
    jf.write_text(json.dumps(data))
    ds = CocoSubjectSets(img_dir, jf, imgsz=112, aug=AUG, seed=0, augment=False, sets={"max_views": 3, "groups": "group"})
    files = [[ds.coco.loadImgs(i)[0]["file_name"] for i in ds[k]["photos"]] for k in range(len(ds))]
    assert sorted(map(sorted, files)) == [["im1.png", "im2.png"], ["im4.png", "im5.png", "im6.png"], ["im7.png"]]
    assert ds.first_photos() == [ds[k]["photos"][0] for k in range(len(ds))]
    mixed = CocoSubjectSets(img_dir, jf, imgsz=112, aug=AUG, seed=0, sets={"max_views": 3, "groups": "group",
                                                                         "p_random": 0.25})
    assert len(mixed) == 3 + 1                                   # 25 % of the sets random: one more on three groups
    assert len(mixed[3]["photos"]) >= 1 and all(p in {1, 2, 3, 4, 5, 6, 7} for p in mixed[3]["photos"])
    with pytest.raises(ValueError, match="p_random"):
        CocoSubjectSets(img_dir, jf, imgsz=112, aug=AUG, sets={"p_random": 0.3})


# ------------------------------------------------------------------------------------- groups and prepared inputs

def test_groups_fill_the_last_one_and_may_repeat_a_photo_as_context():
    from types import SimpleNamespace

    from eomt.engine.predict import group_owners, subject_groups

    m = SimpleNamespace(xview_cfg={"max_views": 4})
    assert subject_groups(m, 5) == [[0, 1, 2, 3], [4]]                       # the default is unchanged
    assert subject_groups(m, 5, fill=True) == [[0, 1, 2, 3], [4, 3, 2, 1]]   # 4 and 4, not 4 + 1
    assert subject_groups(m, 6, fill=True) == [[0, 1, 2, 3], [4, 5, 3, 2]]
    assert subject_groups(m, 8, fill=True) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert subject_groups(m, 3, fill=True) == [[0, 1, 2]]                    # fewer photos than a set holds
    given = [[0, 1, 2, 3], [4, 0, 1, 2]]                                      # photos 0-2 are context in the second
    assert subject_groups(m, 6, given) == given + [[5]]
    assert group_owners(given) == {0: 0, 1: 0, 2: 0, 3: 0, 4: 1}
    for bad in ([[0, 0]], [[0, 1, 2, 3, 4]], [[6]], [[]]):
        with pytest.raises(ValueError):
            subject_groups(m, 6, bad)


def test_similar_groups_put_together_the_photos_that_show_the_same_things():
    from eomt.engine.predict import similar_groups

    # photos 0 and 2 show mostly class A, 1 and 3 mostly class B, 4 both; 5 nothing
    f = np.array([[1, 0], [0, 1], [0.9, 0.1], [0.1, 0.9], [0.5, 0.5], [0, 0]])
    assert similar_groups(f[:4], 2) == [[0, 2], [1, 3]]
    assert similar_groups(f[:4], 2, order=[1]) == [[1, 3], [0, 2]]           # the order chooses who picks first
    assert similar_groups(f[:5], 2, fill=False) == [[0, 2], [1, 3], [4]]
    assert similar_groups(f[:5], 2) == [[0, 2], [1, 3], [4, 3]]               # filled: 3 is context for 4
    assert similar_groups(f, 3) == [[0, 2, 4], [1, 3, 5]]                    # a row of zeros joins by order
    assert similar_groups(np.zeros((0, 2)), 4) == []
    with pytest.raises(ValueError):
        similar_groups(f, 2, order=[7])


def test_photos_alike_in_one_way_are_not_split_by_an_error_in_another():
    """Three close-ups of one shoe, the last read as the other foot's by the model: by classes alone it goes with the real
    other shoe; with the photos' appearance as well it stays with its look-alikes."""
    from eomt.engine.predict import photo_similarity, similar_groups

    # columns: left shoe, right shoe, hat. Photos 0, 2, 5: the left shoe (5 read as the right one); 1, 3: the hat;
    # 4: the right shoe.
    classes = np.array([[1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0]])
    looks = np.array([[1, 0], [0, 1], [1, 0.05], [0.05, 1], [0.7, 0.7], [1, 0.1]])
    assert similar_groups(classes, 3, fill=False) == [[0, 2, 1], [3, 4, 5]]
    assert similar_groups([classes, looks], 3, fill=False) == [[0, 2, 5], [1, 3, 4]]
    assert similar_groups([classes, looks], 3, weights=[1, 0], fill=False) == similar_groups(classes, 3, fill=False)
    shared = looks + 10.0                                   # a component every photo shares: centering takes it out
    assert similar_groups([classes, shared], 3, center=[False, True], fill=False) == [[0, 2, 5], [1, 3, 4]]
    sim = photo_similarity([classes, looks], weights=[3, 1])
    assert sim.shape == (6, 6) and np.allclose(np.diag(sim), 1.0)
    assert sim[0, 2] == pytest.approx((3 * 1 + looks[0] @ looks[2] / np.linalg.norm(looks[2])) / 4)
    for bad in ({"weights": [1]}, {"weights": [-1, 1]}, {"center": [True]}):
        with pytest.raises(ValueError):
            photo_similarity([classes, looks], **bad)
    with pytest.raises(ValueError):
        photo_similarity([classes, looks[:5]])


def test_a_subject_predicted_from_prepared_inputs_in_filled_groups():
    """A photo repeated as context keeps the result of its first group; prepared inputs (tensors) and an output size
    give the detections of the photos themselves, at that size."""
    from eomt.engine.predict import predict_batch, predict_set, predict_subject

    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=112, xview={"max_views": 3}, matcher={}).eval()
    m.init_xview()
    for blk in m.eomt.xview:                                          # open gates: a photo's result depends on its set
        torch.nn.init.normal_(blk.gate.bias)
        torch.nn.init.normal_(blk.patch_gate.bias)
    rng = np.random.default_rng(0)
    photos = [rng.integers(0, 255, (120, 160, 3), dtype=np.uint8) for _ in range(4)]   # RGB arrays, not PIL
    kw = dict(device="cpu", imgsz=112, conf_thres=0.0, max_det=5, amp=False)
    out = predict_subject(m, photos, fill=True, identities=True, **kw)
    assert out["config"]["groups"] == [[0, 1, 2], [3, 2, 1]]
    first = predict_set(m, photos[:3], **kw)
    for got, want in zip(out["images"][:3], first):
        assert torch.equal(got["scores"], want["scores"])
    assert torch.equal(out["images"][3]["scores"], predict_set(m, [photos[3], photos[2], photos[1]], **kw)[0]["scores"])
    assert all(len(r["identity_ids"]) == r["num_detections"] for r in out["images"])

    prepared = [preprocess_numpy(p, 112, letterbox=True) for p in photos[:3]]
    tensors = [(torch.from_numpy(chw), meta) for chw, meta in prepared]
    again = predict_set(m, photos[:3], prepared=tensors, sizes=[(80, 60)] * 3, **kw)
    for got, want in zip(again, first):
        assert torch.allclose(got["scores"], want["scores"]) and got["masks"].shape[-2:] == (60, 80)
        assert torch.allclose(got["embed"], want["embed"])
    alone = predict_batch(m, photos[:2], prepared=tensors[:2], sizes=[(80, 60)] * 2, photo_embed=True, **kw)
    assert [r["masks"].shape[-2:] for r in alone] == [(60, 80)] * 2
    with torch.no_grad():                                   # the photo's mean final patch token, alone
        want = m(torch.stack([t for t, _ in tensors[:2]]))["photo_embed"]
    assert torch.allclose(torch.stack([r["photo_embed"] for r in alone]), want, atol=1e-6)
    assert again[0]["photo_embed"].shape == want[0].shape   # predict_set gives it too (in its set)
    with pytest.raises(ValueError, match="sizes"):
        predict_set(m, photos[:3], sizes=[(80, 60)], **kw)


def test_photo_embed_leaves_the_letterbox_padding_out():
    """The photo's mean patch token is taken over the photo: the patches of a letterbox's padding (all exactly 0) are
    left out, a patch the photo partly covers is kept, and a photo without padding is the plain mean."""
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=112).eval()                     # an 8 x 8 grid of 14 px patches
    rng = np.random.default_rng(0)
    wide = preprocess_numpy(rng.integers(0, 255, (60, 112, 3), dtype=np.uint8), 112, letterbox=True)
    full = preprocess_numpy(rng.integers(0, 255, (112, 112, 3), dtype=np.uint8), 112, letterbox=True)
    assert tuple(wide[1]["content_hw"]) == (60, 112)                 # rows 60.. are padding: patch row 4 is partly photo
    x = torch.from_numpy(np.stack([wide[0], full[0]]))
    with torch.no_grad():
        got = m(x)["photo_embed"]
        tokens = m.eomt(pixel_values=x).last_hidden_state[:, m.config.num_queries + m.eomt.embeddings.num_prefix_tokens:]
    assert torch.allclose(got[0], tokens[0, : 5 * 8].mean(0), atol=1e-5)   # patch rows 0-4 of 8
    assert not torch.allclose(got[0], tokens[0].mean(0), atol=1e-3)
    assert torch.allclose(got[1], tokens[1].mean(0), atol=1e-5)
    with torch.no_grad():
        blank = m(torch.zeros(1, 3, 112, 112))["photo_embed"]        # nothing but padding: every patch, not NaN
    assert torch.isfinite(blank).all()
