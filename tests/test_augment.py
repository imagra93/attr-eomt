"""Training augmentation: AugConfig, the TrainAugment pipeline, dataset / train() wiring (CPU, no network)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
import yaml
from PIL import Image
from torchvision import tv_tensors

from eomt.data import (AugConfig, CocoDetection, CocoInstanceSeg, CocoValImages, TrainAugment, build_train_transform,
                       init_worker, collate_train)
from eomt.data.transforms import _MEAN, _STD, build_val_transform

# every photometric / sensor op off: geometry tests then compare pure colours
PHOTO_OFF = dict(color_jitter_prob=0, gamma_prob=0, grayscale_prob=0, blur_prob=0, noise_prob=0, jpeg_prob=0, glare_prob=0, erasing_prob=0)
GEOM_OFF = dict(flip_prob=0, vflip_prob=0, rot90_prob=0, rotate_prob=0, shear_prob=0, perspective_prob=0)


#: the multi-image ops a test of one photo leaves out (off by default too; explicit, should that change)
MULTI_OFF = {"mosaic_prob": 0.0, "copy_paste_prob": 0.0}


def _cfg(**kw) -> AugConfig:
    return AugConfig(**{**PHOTO_OFF, **GEOM_OFF, **MULTI_OFF, **kw})


def _unnormalise(x: torch.Tensor) -> torch.Tensor:
    return x * torch.tensor(_STD).view(3, 1, 1) + torch.tensor(_MEAN).view(3, 1, 1)


def _rects(h=240, w=320):
    """Green wide + red tall rectangle on a grey background, with their masks and boxes."""
    img = torch.full((3, h, w), 60, dtype=torch.uint8)
    img[:, 50:130, 90:230] = torch.tensor([0, 255, 0], dtype=torch.uint8).view(3, 1, 1)
    img[:, 150:220, 40:70] = torch.tensor([255, 0, 0], dtype=torch.uint8).view(3, 1, 1)
    masks = torch.zeros(2, h, w, dtype=torch.uint8)
    masks[0, 50:130, 90:230] = 1
    masks[1, 150:220, 40:70] = 1
    boxes = torch.tensor([[90, 50, 230, 130], [40, 150, 70, 220]], dtype=torch.float32)
    return img, masks, boxes


def _colour_masks(out_img: torch.Tensor) -> torch.Tensor:
    x = _unnormalise(out_img)
    green = (x[1] > 0.7) & (x[0] < 0.35) & (x[2] < 0.35)
    red = (x[0] > 0.7) & (x[1] < 0.35) & (x[2] < 0.35)
    return torch.stack([green, red])


def _iou(a: torch.Tensor, b: torch.Tensor) -> float:
    u = (a | b).sum().item()
    return 1.0 if u == 0 else (a & b).sum().item() / u


# ---------------------------------------------------------------------------------------------------------------------
# AugConfig
# ---------------------------------------------------------------------------------------------------------------------


def test_augconfig_defaults():
    c = AugConfig()
    assert (c.flip_prob, c.min_scale, c.max_scale) == (0.5, 0.1, 2.0)  # the original recipe is kept
    # structured / orientation-changing ops are opt-in
    assert c.vflip_prob == c.rot90_prob == 0.0
    # the multi-image ops are off (with them, only the first half of the training: multi_until); none in legacy either
    assert (c.mosaic_prob, c.copy_paste_prob, c.mixup_prob, c.multi_until) == (0.0, 0.0, 0.0, 0.5)
    legacy = AugConfig.preset("legacy")
    assert legacy.mosaic_prob == legacy.copy_paste_prob == legacy.mixup_prob == 0.0
    assert c.instance_crop_prob == 0.0 and c.instance_crop_empty_prob == 0.0  # instance-aware crop: off
    assert c.mask_resize == "area"


def test_default_pipeline_is_stronger_than_legacy():
    new, old = set(AugConfig().active()), set(AugConfig.preset("legacy").active())
    assert old == {"flip", "color_jitter"}  # exactly the original recipe
    assert old < new
    assert {"rotate", "shear", "perspective", "gamma", "grayscale", "blur", "noise", "jpeg", "glare", "erasing"} <= new
    assert AugConfig.preset("legacy").mask_resize == "nearest"


def test_augconfig_validation_and_unknown_keys():
    with pytest.raises(ValueError, match="unknown augmentation keys"):
        AugConfig.from_dict({"rotat_prob": 0.5})
    with pytest.raises(ValueError, match="probability"):
        AugConfig(flip_prob=1.5)
    with pytest.raises(ValueError, match="low"):
        AugConfig(blur_sigma=(2.0, 1.0))
    with pytest.raises(ValueError, match="min_scale"):
        AugConfig(min_scale=2.0, max_scale=1.0)
    with pytest.raises(ValueError, match="mask_resize"):
        AugConfig(mask_resize="bicubic")
    with pytest.raises(ValueError, match="preset"):
        AugConfig.from_dict({"preset": "nope"})


def test_augconfig_resolve_precedence_and_yaml_roundtrip():
    # explicit keyword > aug mapping > defaults; None means "not given"
    c = AugConfig.resolve({"flip_prob": 0.2, "rotate_prob": 0.9}, flip_prob=0.0, min_scale=None)
    assert c.flip_prob == 0.0 and c.rotate_prob == 0.9 and c.min_scale == 0.1
    # preset then overrides
    c = AugConfig.from_dict({"preset": "legacy", "blur_prob": 0.4})
    assert c.blur_prob == 0.4 and c.rotate_prob == 0.0 and c.mask_resize == "nearest"
    # ranges survive a YAML round trip (lists <-> tuples)
    d = AugConfig(blur_sigma=(0.2, 0.9), instance_crop_rarity_attr="kind").to_dict()
    again = AugConfig.from_dict(yaml.safe_load(yaml.safe_dump(d)))
    assert again == AugConfig(blur_sigma=(0.2, 0.9), instance_crop_rarity_attr="kind")


# ---------------------------------------------------------------------------------------------------------------------
# Geometry: image, masks and boxes must stay aligned
# ---------------------------------------------------------------------------------------------------------------------

GEOMETRY = {
    "identity": dict(min_scale=1.0, max_scale=1.0),
    "hflip": dict(flip_prob=1, min_scale=1.0, max_scale=1.0),
    "vflip": dict(vflip_prob=1, min_scale=1.0, max_scale=1.0),
    "rot90": dict(rot90_prob=1, min_scale=1.0, max_scale=1.0),
    "scale": dict(min_scale=0.3, max_scale=1.5),
    "rotate": dict(min_scale=0.8, max_scale=1.2, rotate_prob=1, rotate_deg=25),
    "shear": dict(min_scale=0.8, max_scale=1.2, shear_prob=1, shear_deg=10),
    "perspective": dict(min_scale=0.8, max_scale=1.2, perspective_prob=1, perspective_scale=0.2),
    "everything": dict(flip_prob=0.5, vflip_prob=0.5, rot90_prob=0.5, min_scale=0.3, max_scale=1.5, rotate_prob=1,
                       rotate_deg=20, shear_prob=1, shear_deg=8, perspective_prob=1, perspective_scale=0.15),
}


@pytest.mark.parametrize("name", list(GEOMETRY))
def test_masks_stay_aligned_with_the_image(name):
    torch.manual_seed(0)
    tf = TrainAugment(256, _cfg(**GEOMETRY[name]))
    img, masks, _ = _rects()
    ious = []
    for _ in range(25):
        out_img, out_m = tf(tv_tensors.Image(img), tv_tensors.Mask(masks))
        col = _colour_masks(out_img)
        for k in range(2):
            if out_m[k].sum() > 200:  # skip draws where the object is mostly cropped away
                ious.append(_iou(out_m[k] > 0.5, col[k]))
    assert ious and min(ious) > 0.85 and float(np.mean(ious)) > 0.95, (name, min(ious), float(np.mean(ious)))


@pytest.mark.parametrize("name", list(GEOMETRY))
def test_boxes_follow_the_same_geometry(name):
    """Replaying the same random draws, the box must match the extent of the transformed (soft) mask.

    Also guards that the mask path and the box path consume randomness identically, and that boxes of objects
    the crop window cuts are clipped as polygons (not as the clipped box of the whole rotated shape).
    """
    torch.manual_seed(1)
    img, _, boxes = _rects()
    yy, xx = torch.meshgrid(torch.arange(240) + 0.5, torch.arange(320) + 0.5, indexing="ij")
    # objects that touch the four sides of their boxes with rounded corners, as the augmentation takes them to be
    masks = torch.stack([(((xx - (x0 + x1) / 2) / ((x1 - x0) / 2)).abs() ** 3 + ((yy - (y0 + y1) / 2) / ((y1 - y0) / 2)).abs() ** 3
                          <= 1).to(torch.uint8) for x0, y0, x1, y1 in boxes])
    errs = []
    for _ in range(40):
        tf = TrainAugment(256, _cfg(**GEOMETRY[name]))
        state = torch.get_rng_state()
        _, out_m = tf(tv_tensors.Image(img), tv_tensors.Mask(masks))
        torch.set_rng_state(state)
        _, out_b = tf(tv_tensors.Image(img), tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=img.shape[-2:]))
        for k in range(2):
            if out_m[k].sum() < 150:  # skip draws where the object is (almost) cropped away
                continue
            ys, xs = torch.nonzero(out_m[k] > 0.02, as_tuple=True)
            support = torch.tensor([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=torch.float32)
            errs.append(float((support - out_b[k]).abs().max()))
    assert errs and max(errs) < 3.0, (name, max(errs))


def test_box_of_a_rotated_object_cut_by_the_window_is_clipped_as_a_polygon():
    """Clipping the shape first gives a tighter box than clamping the box of the whole shape."""
    from eomt.data.transforms import _clipped_aabb

    # a diamond centred just outside the left edge: only its right tip (x in [0, 15]) is inside the window
    diamond = np.array([[-25, 50], [-5, 30], [15, 50], [-5, 70]], dtype=np.float64)
    assert _clipped_aabb(diamond, 100, 100) == (0.0, 35.0, 15.0, 65.0)
    clamped = (max(diamond[:, 0].min(), 0), max(diamond[:, 1].min(), 0), min(diamond[:, 0].max(), 100), min(diamond[:, 1].max(), 100))
    assert clamped == (0.0, 30.0, 15.0, 70.0)  # what clamping the whole-shape box would have given: 10 px too tall
    # fully inside: unchanged; fully outside: empty
    inside = np.array([[10, 10], [30, 10], [30, 30], [10, 30]], dtype=np.float64)
    assert _clipped_aabb(inside, 100, 100) == (10.0, 10.0, 30.0, 30.0)
    assert _clipped_aabb(diamond + 500, 100, 100) == (0.0, 0.0, 0.0, 0.0)


def test_boxes_must_be_xyxy():
    tf = TrainAugment(64, _cfg())
    img = tv_tensors.Image(torch.zeros(3, 40, 40, dtype=torch.uint8))
    with pytest.raises(ValueError, match="XYXY"):
        tf(img, tv_tensors.BoundingBoxes(torch.tensor([[5.0, 5.0, 10.0, 10.0]]), format="XYWH", canvas_size=(40, 40)))


def test_legacy_two_arg_contract():
    """(image, masks) -> (image, masks): the call form the original pipeline had."""
    torch.manual_seed(0)
    tf = build_train_transform(112, min_scale=0.1, max_scale=2.0)
    img = tv_tensors.Image(torch.randint(0, 255, (3, 80, 120), dtype=torch.uint8))
    masks = tv_tensors.Mask(torch.ones((2, 80, 120), dtype=torch.uint8))
    out_img, out_masks = tf(img, masks)
    assert out_img.shape == (3, 112, 112) and out_img.dtype == torch.float32
    assert out_masks.shape == (2, 112, 112) and out_masks.dtype == torch.float32
    assert 0.0 <= float(out_masks.min()) and float(out_masks.max()) <= 1.0
    assert (out_masks.flatten(1).sum(1) > 0).all()


def test_build_train_transform_keywords_override_aug_and_color_jitter_flag():
    tf = build_train_transform(112, flip_prob=0.0, aug={"flip_prob": 1.0, "rotate_prob": 0.7}, color_jitter=False)
    assert tf.cfg.flip_prob == 0.0 and tf.cfg.rotate_prob == 0.7 and tf.cfg.color_jitter_prob == 0.0


# ---------------------------------------------------------------------------------------------------------------------
# Soft masks
# ---------------------------------------------------------------------------------------------------------------------


def test_area_masks_preserve_mass_and_nearest_masks_are_binary():
    torch.manual_seed(0)
    img = torch.full((3, 240, 320), 90, dtype=torch.uint8)
    masks = torch.zeros(1, 240, 320, dtype=torch.uint8)
    masks[0, 60:150, 80:250] = 1
    r = 160 / 320 * 0.5  # imgsz=160, s=0.5 -> the whole resized image fits inside the canvas (no crop)
    for mode in ("area", "nearest"):
        tf = TrainAugment(160, _cfg(min_scale=0.5, max_scale=0.5, mask_resize=mode))
        _, m = tf(tv_tensors.Image(img), tv_tensors.Mask(masks))
        expected = masks.sum().item() * r * r
        assert abs(m.sum().item() - expected) / expected < 0.06, (mode, m.sum().item(), expected)
        if mode == "nearest":
            assert set(m.unique().tolist()) <= {0.0, 1.0}
        else:
            assert ((m > 0) & (m < 1)).any()  # soft edges


def test_thin_line_stays_one_piece_with_area_masks_but_dotted_with_nearest():
    """The motivation for soft masks: nearest-neighbour shreds thin lines when downscaling (at most orientations)."""
    import math

    import cv2

    img = torch.full((3, 240, 320), 90, dtype=torch.uint8)
    area_pieces, nearest_pieces = [], []
    for ang in range(0, 90, 10):
        canvas = np.zeros((240, 320), np.uint8)
        t = math.radians(ang)
        p0 = (int(160 - 140 * math.cos(t)), int(120 - 100 * math.sin(t)))
        p1 = (int(160 + 140 * math.cos(t)), int(120 + 100 * math.sin(t)))
        cv2.line(canvas, p0, p1, 1, thickness=2)
        masks = torch.from_numpy(canvas)[None]
        for mode, store in (("area", area_pieces), ("nearest", nearest_pieces)):
            torch.manual_seed(0)
            tf = TrainAugment(96, _cfg(min_scale=1.0, max_scale=1.0, mask_resize=mode))  # r = 0.3
            _, m = tf(tv_tensors.Image(img), tv_tensors.Mask(masks))
            n, _ = cv2.connectedComponents((m[0].numpy() > 0.1).astype(np.uint8), connectivity=8)
            store.append(n - 1)
    assert area_pieces == [1] * 9, area_pieces
    assert sum(n > 1 for n in nearest_pieces) >= 4, nearest_pieces  # measured: broken into 4-13 pieces at 10-30, 70, 80 degrees


@pytest.mark.parametrize("mode", ["area", "nearest"])
def test_uint8_masks_are_resized_bit_for_bit_as_float_masks(mode, tmp_path):
    """The uint8 path (masks decoded column-major into one array, flips left for after the shrink, the area shrink summed
    over each instance's box only) gives exactly the float path's masks: same draws, same values."""
    img_dir, jf = _mini_coco(tmp_path)
    ds = CocoInstanceSeg(img_dir, jf, 64)
    anns = ds.coco.loadAnns(ds.coco.getAnnIds(imgIds=ds.ids[0], iscrowd=False))
    assert torch.equal(ds._load_raw(0)[1], torch.stack([torch.from_numpy(ds.coco.annToMask(a)) for a in anns]))

    g = torch.Generator().manual_seed(0)
    img = torch.randint(0, 256, (3, 301, 457), dtype=torch.uint8, generator=g)
    masks = torch.zeros(4, 301, 457, dtype=torch.uint8)
    masks[0] = (torch.rand(301, 457, generator=g) < 0.3).to(torch.uint8) * 255  # values above 1 are clamped alike
    masks[1, 17:40, 3:450] = 1
    masks[2, 290:, 450:] = 1  # the corner; masks[3] stays empty
    column_major = masks.transpose(1, 2).contiguous().transpose(1, 2)
    cfg = AugConfig(flip_prob=0.5, vflip_prob=0.5, rot90_prob=0.2, min_scale=0.3, max_scale=6.0, mask_resize=mode)
    for seed in range(30):  # r = 96 / 457 x U(0.3, 6): shrinks and some enlargements
        tf = TrainAugment(96, cfg)
        outs = []
        for m in (masks.float(), masks, column_major):
            torch.manual_seed(seed)
            outs.append(tf(tv_tensors.Image(img), tv_tensors.Mask(m)))
        for out in outs[1:]:
            assert torch.equal(out[0], outs[0][0]) and torch.equal(out[1], outs[0][1]), seed


def test_an_enlargement_samples_the_photo_as_resizing_then_cropping_would():
    """A close-up reads the photo's own pixels in the window only; the whole photo is not resized first. Same result."""
    g = torch.Generator().manual_seed(0)
    img = torch.randint(0, 256, (3, 90, 120), dtype=torch.uint8, generator=g)
    masks = torch.zeros(3, 90, 120, dtype=torch.uint8)
    masks[0, 10:60, 20:90], masks[1, 70:72, 5:110], masks[2, 40:44, 60:64] = 1, 1, 1
    for seed in range(8):
        torch.manual_seed(seed)
        tf = TrainAugment(96, _cfg(min_scale=2.0, max_scale=4.0))  # r = 96 / 120 x U(2, 4): always larger
        out, m = tf(tv_tensors.Image(img), tv_tensors.Mask(masks))
        (y0, x0), r = tf.last_info["origin"], tf.last_info["eff_scale"]
        size = (round(90 * r), round(120 * r))
        want_m = F.interpolate(masks[None].float(), size=size, mode="bilinear", align_corners=False)[0]
        want_i = F.interpolate(img[None].float() / 255, size=size, mode="bilinear", align_corners=False)[0]
        want_i = (want_i - torch.tensor(_MEAN).view(3, 1, 1)) / torch.tensor(_STD).view(3, 1, 1)
        # (a window over the photo's border differs in the outer half pixel of the photo: it fades to the padding there)
        assert y0 >= 0 and x0 >= 0
        ya, xa, yb, xb = max(y0, 3), max(x0, 3), min(y0 + 96, size[0] - 3), min(x0 + 96, size[1] - 3)
        inner = (slice(None), slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
        assert torch.allclose(m[inner], want_m[:, ya:yb, xa:xb], atol=1e-3), seed
        assert torch.allclose(out[inner], want_i[:, ya:yb, xa:xb], atol=1e-2), seed


def test_masks_warped_in_their_own_boxes_are_those_of_the_whole_grid():
    from eomt.data.transforms import _apply_h, _homography, _map_pixels, _warp_masks

    masks = torch.zeros(4, 60, 80, dtype=torch.uint8)
    masks[0, 5:30, 10:50], masks[1, 58:60, 78:80], masks[2, 0:60, 33:34] = 1, 1, 1  # masks[3]: empty
    rng = np.random.default_rng(0)
    corners = np.array([[0, 0], [80, 0], [80, 60], [0, 60]], dtype=np.float64)
    ys, xs = np.mgrid[0:60, 0:80] + 0.5
    for k in range(20):
        fwd = _homography(corners, corners * 0.9 + rng.uniform(-25, 25, (4, 2)))  # from mild to strong perspective
        gx, gy = _map_pixels(np.linalg.inv(fwd), range(70), range(50))
        grid = torch.from_numpy(np.stack([2 * gx / 80 - 1, 2 * gy / 60 - 1], -1)).float()
        out, share = _warp_masks(masks, grid, fwd)
        full = F.grid_sample(masks[None].float(), grid[None], padding_mode="zeros", align_corners=False)[0].clamp(0, 1)
        assert torch.equal(out, full), k
        p = _apply_h(fwd, np.stack([xs.ravel(), ys.ravel()], 1))
        inside = torch.from_numpy((p[:, 0] >= 0) & (p[:, 0] < 70) & (p[:, 1] >= 0) & (p[:, 1] < 50)).view(60, 80)
        want = [float((m * inside).sum() / m.sum()) if m.any() else 0.0 for m in masks.float()]
        assert np.allclose(share.numpy(), want, atol=1e-6), k


# ---------------------------------------------------------------------------------------------------------------------
# Instance-aware crop
# ---------------------------------------------------------------------------------------------------------------------


def _scattered(h=480, w=640):
    img = torch.full((3, h, w), 80, dtype=torch.uint8)
    masks = torch.zeros(3, h, w, dtype=torch.uint8)
    for k, (y, x) in enumerate([(30, 40), (400, 560), (230, 300)]):  # three 40x40 instances, far apart
        masks[k, y:y + 40, x:x + 40] = 1
    return img, masks


def test_instance_crop_is_off_by_default():
    torch.manual_seed(0)
    img, masks = _scattered()
    tf = TrainAugment(160, _cfg(min_scale=2.0, max_scale=2.0))
    for _ in range(10):
        tf(tv_tensors.Image(img), tv_tensors.Mask(masks), weights=np.array([1.0, 0.0, 0.0]))
        assert tf.last_info["mode"] == "random" and tf.last_info["focus"] is None


def test_instance_crop_keeps_the_focus_instance_fully_visible_even_with_warps():
    torch.manual_seed(0)
    img, masks = _scattered()
    cfg = _cfg(min_scale=2.0, max_scale=2.0, instance_crop_prob=1.0, rotate_prob=1, rotate_deg=10, shear_prob=1, shear_deg=4)
    tf = TrainAugment(160, cfg)  # r = 160/640*2 = 0.5: resized 240x320 > the 160 window, so cropping really happens
    full = 40 * 40 * 0.25
    for target in range(3):
        w = np.zeros(3)
        w[target] = 1.0
        for _ in range(20):
            _, m = tf(tv_tensors.Image(img), tv_tensors.Mask(masks), weights=w)
            assert tf.last_info["mode"] == "focus" and tf.last_info["focus"] == target
            assert m[target].sum().item() > 0.93 * full, (target, m[target].sum().item(), full)


def test_instance_crop_visibility_floor_raises_the_scale():
    import cv2

    canvas = np.zeros((480, 640), np.uint8)
    cv2.line(canvas, (50, 60), (600, 400), 1, thickness=4)
    masks = torch.from_numpy(canvas)[None]
    img = torch.full((3, 480, 640), 80, dtype=torch.uint8)
    torch.manual_seed(0)
    base = dict(min_scale=0.5, max_scale=1.0, instance_crop_prob=1.0)
    off = TrainAugment(160, _cfg(**base))
    on = TrainAugment(160, _cfg(**base, instance_crop_visibility_px=1.2))
    r_off, r_on = [], []
    for _ in range(20):
        off(tv_tensors.Image(img), tv_tensors.Mask(masks))
        on(tv_tensors.Image(img), tv_tensors.Mask(masks))
        r_off.append(off.last_info["eff_scale"]), r_on.append(on.last_info["eff_scale"])
    assert max(r_off) <= 0.25 + 1e-6  # 160/640 * (<= 1.0)
    assert min(r_on) >= 0.27  # raised so the ~4 px band is >= ~1.2 px wide at the model input


def test_empty_window_mode_finds_instance_free_crops_when_the_crop_is_small():
    torch.manual_seed(0)
    img, masks = _scattered()
    masks = masks[:1]  # one instance in a corner; a 128 px window at r = 0.5 has plenty of empty space
    tf = TrainAugment(128, _cfg(min_scale=4.0, max_scale=4.0, instance_crop_empty_prob=1.0))
    hits = 0
    for _ in range(15):
        _, m = tf(tv_tensors.Image(img), tv_tensors.Mask(masks))
        hits += int(tf.last_info["mode"] == "empty" and m.sum().item() == 0)
    assert hits >= 12


# ---------------------------------------------------------------------------------------------------------------------
# Optics
# ---------------------------------------------------------------------------------------------------------------------


def test_safe_erasing_never_touches_an_instance():
    torch.manual_seed(0)
    img = torch.full((3, 160, 160), 128, dtype=torch.uint8)  # flat grey
    masks = torch.zeros(1, 160, 160, dtype=torch.uint8)
    masks[0, 60:100, 20:140] = 1
    tf = TrainAugment(160, _cfg(min_scale=1.0, max_scale=1.0, erasing_prob=1.0, erasing_scale=(0.05, 0.25)))
    erased = 0
    for _ in range(40):
        out, m = tf(tv_tensors.Image(img), tv_tensors.Mask(masks))
        x = _unnormalise(out)
        inside = (m[0] > 0.05).expand(3, -1, -1)
        assert torch.allclose(x[inside], torch.full_like(x[inside], 128 / 255), atol=1e-2)  # instance pixels untouched
        erased += int((x - 128 / 255).abs().amax() > 0.05)
    assert erased > 20  # and erasing really happens elsewhere


@pytest.mark.parametrize("single", [dict(), dict(vflip_prob=1, rot90_prob=1)])
def test_every_single_image_op_forced_on_never_breaks(single):
    """Stress: all probabilities 1 (incl. grayscale followed by in-place erasing, a real regression)."""
    torch.manual_seed(0)
    cfg = AugConfig(flip_prob=1, rotate_prob=1, shear_prob=1, perspective_prob=1, color_jitter_prob=1, gamma_prob=1,
                    grayscale_prob=1, blur_prob=1, noise_prob=1, jpeg_prob=1, glare_prob=1, erasing_prob=1,
                    instance_crop_prob=0.5, instance_crop_empty_prob=0.5, **single)
    tf = TrainAugment(112, cfg)
    img, masks, boxes = _rects(120, 160)
    for _ in range(60):
        out, m = tf(tv_tensors.Image(img), tv_tensors.Mask(masks), weights=np.array([1.0, 2.0]))
        assert out.shape == (3, 112, 112) and torch.isfinite(out).all()
        assert m.shape[1:] == (112, 112) and 0.0 <= float(m.min()) and float(m.max()) <= 1.0 + 1e-5
        out_b = tf(tv_tensors.Image(img), tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(120, 160)))[1]
        assert out_b.shape == (2, 4) and (out_b >= 0).all() and (out_b <= 112).all()


# ---------------------------------------------------------------------------------------------------------------------
# Multi-image augmentations: labels must stay aligned with masks
# ---------------------------------------------------------------------------------------------------------------------


def _fake_sample(n, h=100, w=140, base=0):
    masks = torch.zeros(n, h, w, dtype=torch.uint8)
    for k in range(n):
        masks[k, 10 + 25 * k:30 + 25 * k, 20:120] = 1
    return {
        "image": torch.randint(0, 255, (3, h, w), dtype=torch.uint8),
        "target": masks,
        "labels": torch.arange(n) + base,
        "attrs": {"typ": torch.arange(n) + 10 * base},
        "weights": None,
    }


@pytest.mark.parametrize("op", ["mosaic", "mixup", "copy_paste"])
def test_multi_image_ops_keep_labels_aligned(op):
    torch.manual_seed(0)
    tf = TrainAugment(96, _cfg(min_scale=0.5, max_scale=1.2, **{f"{op}_prob": 1.0}))
    own = _fake_sample(2)
    for _ in range(30):
        calls = []

        def sampler():
            calls.append(1)
            return _fake_sample(2, base=5)

        out, m, lab, att = tf(own["image"], own["target"], own["labels"], own["attrs"], sampler=sampler)
        assert out.shape == (3, 96, 96) and m.shape[1:] == (96, 96)
        assert m.shape[0] == lab.shape[0] == att["typ"].shape[0]
        assert 0.0 <= float(m.min()) and float(m.max()) <= 1.0 + 1e-5
        assert tf.last_info["multi"] == op
        if op == "mosaic":
            assert len(calls) == 3 and m.shape[0] == 8  # own + 3 others, 2 instances each
        elif op == "mixup":
            assert len(calls) == 1 and m.shape[0] == 4
        else:
            assert len(calls) == 1 and 3 <= m.shape[0] <= 2 + 3  # pasted 1..copy_paste_max of the 2 available
            assert (lab[2:] >= 5).all()  # the pasted instances carry the donor's labels


def test_multi_image_ops_are_skipped_without_labels_or_sampler():
    torch.manual_seed(0)
    tf = TrainAugment(96, _cfg(mosaic_prob=1.0, mixup_prob=1.0, copy_paste_prob=1.0))
    s = _fake_sample(2)
    out, m = tf(s["image"], s["target"])  # legacy form: would change the instance list, so skipped
    assert m.shape[0] == 2
    out, m, lab, att = tf(s["image"], s["target"], s["labels"], s["attrs"])  # no sampler: also skipped
    assert m.shape[0] == lab.shape[0] == 2 and tf.last_info["multi"] is None


def test_copy_paste_occludes_existing_masks():
    torch.manual_seed(0)
    tf = TrainAugment(96, _cfg(min_scale=1.0, max_scale=1.0, copy_paste_prob=1.0, copy_paste_max=1, copy_paste_context_px=0))
    own = _fake_sample(1)
    donor = _fake_sample(1, base=7)
    own["target"][:] = 1   # the own instance covers the whole image, so any paste lands on top of it
    donor["target"][:] = 0
    donor["target"][0, 30:70, 30:100] = 1
    out, m, lab, att = tf(own["image"], own["target"], own["labels"], own["attrs"], sampler=lambda: donor)
    assert m.shape[0] == 2
    solid = m[1] > 0.9  # inside the pasted instance (its soft edge legitimately overlaps by up to (1-u)*u <= 0.25)
    assert solid.sum() > 500
    assert float(m[0][solid].max()) < 0.05  # the pasted instance carves a hole in the old one
    assert m[0].sum() < own["target"].sum() - 0.8 * solid.sum()  # and the old mass really went down


# ---------------------------------------------------------------------------------------------------------------------
# Datasets and train() wiring
# ---------------------------------------------------------------------------------------------------------------------


def _mini_coco(tmp_path, n_images=4, bbox_only=False, n_negatives=0):
    """n tiny images, each with a wide and a thin instance of different 'kind' (plus ``n_negatives`` images with
    no annotations at all); returns (img_dir, json)."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    anns, imgs, aid = [], [], 1
    rng = np.random.default_rng(0)
    for i in range(1, n_images + 1):
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(img_dir / f"im{i}.png")
        imgs.append({"id": i, "file_name": f"im{i}.png", "width": 160, "height": 120})
        for typ, (x0, y0, x1, y1) in ((0, (10, 10, 90, 60)), (1, (20, 80, 140, 86))):
            anns.append({"id": aid, "image_id": i, "category_id": 1, "iscrowd": 0, "bbox": [x0, y0, x1 - x0, y1 - y0],
                         "area": (x1 - x0) * (y1 - y0), "segmentation": [[x0, y0, x1, y0, x1, y1, x0, y1]],
                         "attributes": {"kind": typ}})
            aid += 1
    for i in range(n_images + 1, n_images + n_negatives + 1):
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(img_dir / f"im{i}.png")
        imgs.append({"id": i, "file_name": f"im{i}.png", "width": 160, "height": 120})
    coco = {"images": imgs, "categories": [{"id": 1, "name": "object"}], "annotations": anns,
            "attributes": [{"name": "kind", "categories": [{"id": 0, "name": "blob"}, {"id": 1, "name": "line"}]}]}
    jf = tmp_path / "instances_train.json"
    jf.write_text(json.dumps(coco))
    return img_dir, jf


def test_flip_aware_attribute_swaps_sides_where_the_augmentation_flips(tmp_path):
    img_dir, jf = _mini_coco(tmp_path)
    coco = json.loads(jf.read_text())
    coco["attributes"].append({"name": "side", "flip_aware": {"left": "right"},
                               "categories": [{"id": 0, "name": "left"}, {"id": 1, "name": "center"}, {"id": 2, "name": "right"}]})
    for a in coco["annotations"]:
        a["attributes"]["side"] = 0 if a["attributes"]["kind"] == 0 else 1  # the blobs are left, the lines center
    jf.write_text(json.dumps(coco))
    # min_mask_mass 0 drops nothing, so the instances line up with last_info; mosaic flips each cell on its own
    ds = CocoInstanceSeg(img_dir, jf, imgsz=112, aug={"flip_prob": 0.5, "mosaic_prob": 0.5, "min_mask_mass": 0.0})
    assert ds.aux_specs[1].flip_aware == {0: 2, 2: 0}
    torch.manual_seed(0)
    mixed_mosaic = False
    for _ in range(20):
        a = ds[0][3]
        flipped = ds.transform.last_info["flipped"]
        assert torch.equal(a["side"], torch.where(a["kind"] == 0, torch.where(flipped, 2, 0), 1))
        mixed_mosaic |= ds.transform.last_info["multi"] == "mosaic" and len(set(flipped.tolist())) == 2
    assert mixed_mosaic  # flipped and unflipped cells in one sample
    for flip_aware, msg in (({"left": "up"}, "does not have"), ({"left": "right", "right": "center"}, "two others")):
        coco["attributes"][1]["flip_aware"] = flip_aware
        jf.write_text(json.dumps(coco))
        with pytest.raises(ValueError, match=msg):
            CocoInstanceSeg(img_dir, jf, imgsz=112)


def test_dataset_defaults_are_the_same_as_the_trainers(tmp_path):
    """Regression: CocoInstanceSeg used to default to scale 0.5-1.0 while train() used 0.1-2.0."""
    import inspect

    from eomt.engine.train import train

    img_dir, jf = _mini_coco(tmp_path)
    inst, det = CocoInstanceSeg(img_dir, jf, imgsz=112), CocoDetection(img_dir, jf, imgsz=112)
    assert inst.aug == det.aug == AugConfig()
    assert isinstance(inst.transform, TrainAugment) and inst.transform.cfg == AugConfig()
    sig = inspect.signature(train).parameters
    assert sig["aug"].default is None and AugConfig.resolve(None) == AugConfig()   # one source of the defaults
    assert "train_transform" in sig and not {"flip_prob", "min_scale", "max_scale"} & set(sig)


def test_keep_empty_keeps_negatives_as_zero_target_samples(tmp_path):
    img_dir, jf = _mini_coco(tmp_path, n_images=4, n_negatives=3)
    assert len(CocoInstanceSeg(img_dir, jf, imgsz=112)) == 4  # default: images without annotations are dropped
    aug = {"rotate_prob": 1.0, "shear_prob": 1.0, "perspective_prob": 1.0, "erasing_prob": 1.0,
           "instance_crop_prob": 1.0, "instance_crop_empty_prob": 0.5, "instance_crop_rarity_attr": "kind", **MULTI_OFF}
    custom = lambda image, masks: build_val_transform(112)(image, masks)  # noqa: E731
    for ds in (CocoInstanceSeg(img_dir, jf, imgsz=112, aug=aug, keep_empty=True),
               CocoInstanceSeg(img_dir, jf, imgsz=112, transform=custom, keep_empty=True)):
        assert len(ds) == 7
        torch.manual_seed(0)
        for _ in range(5):
            for i in range(len(ds)):
                x, m, c, a = ds[i]
                assert x.shape == (3, 112, 112) and m.dtype == torch.float32
                if i < 4:  # positives are untouched by the option
                    assert m.shape[0] == c.shape[0] == a["kind"].shape[0] >= 1
                else:      # negatives: genuinely zero targets, not a fabricated placeholder instance
                    assert m.shape == (0, 112, 112) and c.shape == (0,) and a["kind"].shape == (0,)
                    assert c.dtype == torch.long and a["kind"].dtype == torch.long


def test_collate_and_train_handle_negatives(tmp_path):
    img_dir, jf = _mini_coco(tmp_path, n_images=2, n_negatives=6)
    ds = CocoInstanceSeg(img_dir, jf, imgsz=112, keep_empty=True, aug=MULTI_OFF)
    px, masks, classes, aux = collate_train([ds[2], ds[3]])  # an all-negative batch
    assert px.shape == (2, 3, 112, 112) and [m.shape[0] for m in masks] == [0, 0] and aux["kind"][0].numel() == 0
    # the real trainer: batch 2 over 2 positives + 6 negatives (so all-negative micro-batches occur), with the aux head
    from eomt.engine.train import train

    res = train(train_images=str(img_dir), train_json=str(jf), size="s", imgsz=112, epochs=1, batch=2, nominal_batch=2,
                workers=0, device="cpu", amp=False, pretrained=False, optim={"ema": False}, seed=0, keep_empty=True,
                aug=MULTI_OFF, project=str(tmp_path / "runs"), name="neg")
    args = yaml.safe_load((tmp_path / "runs" / "neg" / "args.yaml").read_text())
    assert args["keep_empty"] is True and res["last"].endswith("last.pt")


def test_dataset_items_are_valid_with_the_default_pipeline(tmp_path):
    torch.manual_seed(0)
    img_dir, jf = _mini_coco(tmp_path)
    ds = CocoInstanceSeg(img_dir, jf, imgsz=112)
    for i in range(len(ds)):
        for _ in range(5):
            x, m, cls, attrs = ds[i]
            assert x.shape == (3, 112, 112) and m.shape[1:] == (112, 112) and m.dtype == torch.float32
            assert m.shape[0] == cls.shape[0] == attrs["kind"].shape[0] >= 1
            assert (m.flatten(1).sum(1) >= ds.aug.min_mask_mass).all()


def test_explicit_keywords_beat_the_aug_mapping_in_the_dataset(tmp_path):
    img_dir, jf = _mini_coco(tmp_path)
    ds = CocoInstanceSeg(img_dir, jf, imgsz=112, flip_prob=0.0, aug={"flip_prob": 1.0, "min_scale": 0.7})
    assert ds.aug.flip_prob == 0.0 and ds.aug.min_scale == 0.7


def test_close_ups_of_small_instances_happen_in_the_dataset(tmp_path):
    """``zoom_small_px`` on the masks the dataset itself decodes: the close-up fires, and on the small instance."""
    img_dir, jf = _mini_coco(tmp_path)  # per photo an instance of 38 px (the root of its area) at 96 px and one of 16
    off = CocoInstanceSeg(img_dir, jf, 96, aug=_cfg(zoom_prob=1.0, zoom_scale=(2.0, 3.0), zoom_small_px=2.0))
    on = CocoInstanceSeg(img_dir, jf, 96, aug=_cfg(zoom_prob=1.0, zoom_scale=(2.0, 3.0), zoom_small_px=32.0))
    for i in range(len(on)):
        off[i], on[i]
        assert off.transform.last_info["mode"] == "random"  # nothing under 2 px in it
        assert (on.transform.last_info["mode"], on.transform.last_info["focus"]) == ("zoom", 1)


class _Worker(torch.utils.data.Dataset):
    """What each item of ``ds`` leaves the process that made it with: its threads and its private memory (MB)."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        self.ds[i]
        with open("/proc/self/smaps_rollup") as f:
            private = next(int(line.split()[1]) for line in f if line.startswith("Private_Dirty"))
        return len(os.listdir("/proc/self/task")), private / 1024

    def run(self):
        loader = torch.utils.data.DataLoader(self, batch_size=None, num_workers=1, multiprocessing_context="fork",
                                             worker_init_fn=init_worker)
        return [(int(n), float(mb)) for n, mb in loader]


linux_only = pytest.mark.skipif(not os.path.exists("/proc/self/smaps_rollup"), reason="reads /proc")


@linux_only
def test_a_data_worker_wakes_no_blas_threads(tmp_path):
    """numpy's BLAS splits a large product over every CPU, in every worker, and its threads keep spinning after it."""
    img_dir, jf = _mini_coco(tmp_path)
    ds = CocoInstanceSeg(img_dir, jf, 644, aug={"rotate_prob": 1.0, "perspective_prob": 1.0})
    assert max(threads for threads, _ in _Worker(ds).run()) <= 4  # the worker's own, its queue's


@linux_only
def test_a_data_worker_does_not_copy_the_annotations(tmp_path):
    """Reading the photos of an epoch leaves the worker's own memory where it was: the annotations stay shared, also
    through its garbage collections (unpickling the photos' annotations sets off a full one here)."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for i in range(200):
        Image.new("RGB", (16, 16), (i, 80, 80)).save(img_dir / f"{i}.png")
    square = [[2, 2, 12, 2, 12, 12, 2, 12]]
    note = {"text": "x" * 40, "tags": list(range(300, 330))}  # an annotation's own fields, read by nobody
    anns = [{"id": k + 1, "image_id": k % 200, "category_id": 1, "iscrowd": int(k % 200 != k), "bbox": [2, 2, 10, 10],
             "area": 100, "segmentation": square, "note": note} for k in range(40_000)]
    jf = tmp_path / "many.json"
    jf.write_text(json.dumps({"images": [{"id": i, "file_name": f"{i}.png", "width": 16, "height": 16} for i in range(200)],
                              "categories": [{"id": 1, "name": "object"}], "annotations": anns}))
    ds = CocoInstanceSeg(img_dir, jf, 28, aug=_cfg())
    private = [mb for _, mb in _Worker(ds).run()]
    # 20 MB of its own from the first photo to the last; 100 with a full collection of the index's 40,000 annotations
    assert private[-1] - private[0] < 45, private[::20]


def test_a_dataset_goes_to_a_spawned_worker_without_its_index(tmp_path):
    import copy
    import pickle
    from multiprocessing import context

    img_dir, jf = _mini_coco(tmp_path)
    for ds in (CocoInstanceSeg(img_dir, jf, 64, aug=_cfg()), CocoDetection(img_dir, jf, 64, aug=_cfg()),
               CocoValImages(img_dir, jf, 64)):
        assert copy.copy(ds).coco is ds.coco and pickle.loads(pickle.dumps(ds)).coco is not None
        context.set_spawning_popen(object())  # what multiprocessing does while it starts a process
        try:
            there = pickle.loads(pickle.dumps(ds))
        finally:
            context.set_spawning_popen(None)
        assert there.coco is None and ds.coco is not None
        for i in (0, -1):
            torch.manual_seed(0)
            here = ds[i]
            torch.manual_seed(0)
            assert all(torch.equal(a, b) for a, b in zip(here, there[i]) if torch.is_tensor(a))
        with pytest.raises(IndexError):
            there[len(there)]


def test_custom_transform_is_still_honoured(tmp_path):
    img_dir, jf = _mini_coco(tmp_path)
    ds = CocoInstanceSeg(img_dir, jf, imgsz=112, transform=build_val_transform(112))
    x, m, cls, attrs = ds[0]
    assert x.shape == (3, 112, 112) and m.shape[0] == 2 and not hasattr(ds.transform, "cfg")


@pytest.mark.parametrize("op", ["mosaic", "mixup", "copy_paste"])
def test_dataset_runs_each_multi_image_op_end_to_end(tmp_path, op):
    torch.manual_seed(0)
    img_dir, jf = _mini_coco(tmp_path)
    ds = CocoInstanceSeg(img_dir, jf, imgsz=112, aug={f"{op}_prob": 1.0})
    seen = set()
    for _ in range(6):
        x, m, cls, attrs = ds[0]
        assert m.shape[0] == cls.shape[0] == attrs["kind"].shape[0]
        seen.add(m.shape[0])
    assert max(seen) > 2  # instances really were added from other images


def test_instance_crop_weights_follow_the_rarest_attribute_value(tmp_path):
    img_dir, jf = _mini_coco(tmp_path)
    ds = CocoInstanceSeg(img_dir, jf, imgsz=112, aug={"instance_crop_prob": 1.0, "instance_crop_rarity_attr": "kind"})
    assert ds._rarity is not None
    w = ds._instance_weights([0, 1, 1])
    assert w.shape == (3,) and (w > 0).all()
    # off by default: no weights are even built
    assert CocoInstanceSeg(img_dir, jf, imgsz=112)._rarity is None
    # a wrong attribute name warns and falls back to the primary class
    with pytest.warns(UserWarning, match="not an attribute"):
        CocoInstanceSeg(img_dir, jf, imgsz=112, aug={"instance_crop_prob": 1.0, "instance_crop_rarity_attr": "nope"})


def test_detection_dataset_uses_the_same_pipeline(tmp_path):
    torch.manual_seed(0)
    img_dir, jf = _mini_coco(tmp_path)
    ds = CocoDetection(img_dir, jf, imgsz=112, aug={"rotate_prob": 1.0, "instance_crop_prob": 1.0})
    for _ in range(8):
        x, boxes, cls, attrs = ds[0]
        assert x.shape == (3, 112, 112) and boxes.shape[1] == 4 and boxes.shape[0] == cls.shape[0] >= 1
        assert (boxes >= 0).all() and (boxes <= 1).all()


def _tiny_train(tmp_path, **kw):
    from eomt.engine.train import train

    img_dir, jf = _mini_coco(tmp_path)
    return train(train_images=str(img_dir), train_json=str(jf), size="s", imgsz=112, epochs=1, batch=1, nominal_batch=1,
                 workers=0, device="cpu", amp=False, pretrained=False, optim={"ema": False}, seed=0,
                 project=str(tmp_path / "runs"), name="t", **kw)


def test_train_records_the_resolved_augmentation_and_runs(tmp_path):
    res = _tiny_train(tmp_path, aug={"rotate_prob": 0.9, "instance_crop_prob": 0.5, "min_scale": 0.5})
    args = yaml.safe_load((tmp_path / "runs" / "t" / "args.yaml").read_text())
    assert args["aug"]["rotate_prob"] == 0.9 and args["aug"]["instance_crop_prob"] == 0.5
    assert args["aug"]["min_scale"] == 0.5 and args["aug"]["mask_resize"] == "area"
    assert res["last"].endswith("last.pt")


def test_train_accepts_a_custom_train_transform(tmp_path):
    calls = []
    base = build_val_transform(112)

    def custom(image, masks):
        calls.append(1)
        return base(image, masks)

    _tiny_train(tmp_path, train_transform=custom)
    args = yaml.safe_load((tmp_path / "runs" / "t" / "args.yaml").read_text())
    assert calls and args["aug"] == "custom train_transform"


def test_eomt_train_merges_the_yaml_sections_under_the_keywords(monkeypatch, tmp_path):
    from eomt import EoMT

    img_dir, jf = _mini_coco(tmp_path)
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump({
        "path": str(tmp_path), "train_images": "images", "train_json": jf.name,
        "aug": {"rotate_prob": 0.9, "min_scale": 0.6}, "optim": {"lr0": 1e-5}, "train": {"epochs": 3, "batch": 2},
    }))
    seen = {}
    import sys

    # the module, not the function the package re-exports under the same name
    monkeypatch.setattr(sys.modules["eomt.engine.train"], "train", lambda **kw: seen.update(kw) or {"best": None, "last": None})
    EoMT("s", device="cpu", pretrained=False).train(data=str(data), aug={"blur_prob": 0.5, "min_scale": 0.8}, epochs=1)
    # a section given in code is merged over the YAML's key by key; a top-level keyword replaces the YAML's train value
    assert seen["aug"] == {"rotate_prob": 0.9, "min_scale": 0.8, "blur_prob": 0.5} and seen["optim"] == {"lr0": 1e-5}
    assert seen["epochs"] == 1 and seen["batch"] == 2
    # a malformed section is rejected early
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"path": str(tmp_path), "train_images": "images", "train_json": jf.name, "aug": [1, 2]}))
    with pytest.raises(ValueError, match="aug"):
        EoMT("s", device="cpu", pretrained=False).train(data=str(bad))


def test_cli_set_parsing():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("train_cli", Path(__file__).resolve().parents[1] / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.parse_sets(["aug.rotate_prob=0.5", "aug.blur_sigma=[0.3,1.0]", "optim.mask_anneal=false", "epochs=3"])
    assert out == {"aug": {"rotate_prob": 0.5, "blur_sigma": [0.3, 1.0]}, "optim": {"mask_anneal": False}, "epochs": 3}
    # YAML 1.1 takes a number without a dot before its exponent for text
    out = mod.parse_sets(["optim.lr0=5e-5", "balance=2E-1", "aug.blur_sigma=[3e-1,1]", "name=v1e5", "imgsz_mix={966: 3e-1}"])
    assert out == {"optim": {"lr0": 5e-5}, "balance": 0.2, "aug": {"blur_sigma": [0.3, 1]}, "name": "v1e5", "imgsz_mix": {966: 0.3}}
    with pytest.raises(SystemExit):
        mod.parse_sets(["oops"])
    with pytest.raises(SystemExit):
        mod.parse_sets(["optimizer.lr0=1"])


def test_a_number_that_yaml_takes_for_text_is_read_and_any_other_text_stops_the_run(tmp_path):
    from eomt.data import load_data_config
    from eomt.engine.train import check_train

    img_dir, jf = _mini_coco(tmp_path)
    (tmp_path / "run.yaml").write_text(f"path: {tmp_path}\ntrain_images: images\ntrain_json: {jf.name}\ntrain: {{balance: 2e-1}}\n"
                                       "optim: {lr0: 5e-5}\naug: {noise_std: [5e-3, 3e-2]}\n")
    cfg = load_data_config(tmp_path / "run.yaml")
    assert cfg["optim"] == {"lr0": 5e-5} and cfg["train"] == {"balance": 0.2} and cfg["aug"] == {"noise_std": [5e-3, 3e-2]}
    kw = dict(train_images=str(img_dir), train_json=str(jf))
    got = check_train(**kw, optim={"lr0": "5e-5"}, aug={"noise_std": ["5e-3", 0.03]}, aux={"per_head": {"kind": "1e-1"}})
    assert got["optim"]["lr0"] == 5e-5 and got["aug"]["noise_std"] == [5e-3, 0.03] and got["aux"]["per_head"] == {"kind": 0.1}
    for bad, msg in (({"optim": {"lr0": "fast"}}, "optim.lr0='fast': text"), ({"aug": {"zoom_prob": "30 %"}}, "aug.zoom_prob"),
                     ({"model": {"iou_aware_cls": "no thanks"}}, "model.iou_aware_cls")):
        with pytest.raises(ValueError, match=msg):
            check_train(**kw, **bad)


# ------------------------------------------------------------------------------------------- regions to leave out


def _with_crowds(tmp_path, **kw):
    """The mini COCO with the thin instance of images 1 and 2 as a crowd, and image 4 with nothing else."""
    img_dir, jf = _mini_coco(tmp_path, **kw)
    coco = json.loads(jf.read_text())
    for a in coco["annotations"]:
        a["iscrowd"] = int(a["image_id"] == 4 or a["image_id"] < 3 and a["attributes"]["kind"] == 1)
    jf.write_text(json.dumps(coco))
    return img_dir, jf


def test_a_crowd_is_a_region_to_leave_out_not_an_instance(tmp_path):
    img_dir, jf = _with_crowds(tmp_path)
    kw = dict(imgsz=112, transform=build_val_transform(112))
    ds = CocoInstanceSeg(img_dir, jf, **kw)
    assert len(ds) == 3  # the photo with only a crowd is a negative
    x, masks, classes, attrs, region = ds[0]
    assert masks.shape == (1, 112, 112) and classes.tolist() == [0] and attrs["kind"].tolist() == [0]
    # the line x 20-140, y 80-86 of the 160 x 120 photo, at 112 px
    assert region.shape == (112, 112) and region[56:60, 14:98].mean() > 0.9 and region.sum() == region[55:61, 13:99].sum()
    assert ds[2][4] is None and len(ds[2][1]) == 2  # a photo without a crowd
    (tmp_path / "b").mkdir()
    plain = CocoInstanceSeg(*_mini_coco(tmp_path / "b"), **kw)
    assert len(plain[0]) == 4 and len(collate_train([plain[0], plain[1]])) == 4
    negatives = CocoInstanceSeg(img_dir, jf, keep_empty=True, **kw)
    assert len(negatives) == 4 and len(negatives[3][1]) == len(negatives[3][3]["kind"]) == 0 and negatives[3][4].sum() > 0
    # rectangular inputs: cut and padded with the photo
    rect = CocoInstanceSeg(img_dir, jf, rect=True, **kw)
    assert rect[0][4].shape == (84, 112) and torch.equal(rect[0][4], region[:84])
    batch = collate_train([rect[0], tuple(torch.zeros(3, 112, 112) if i == 0 else v for i, v in enumerate(ds[2]))])
    assert torch.equal(batch[4]["ignore"][0], region) and batch[4]["ignore"][1] is None and batch[4]["neg_weight"] is None
    assert len(collate_train([ds[2]])) == 4  # no region in the batch


def test_no_crop_close_up_or_paste_picks_a_crowd(tmp_path):
    img_dir, jf = _with_crowds(tmp_path)
    torch.manual_seed(0)
    aug = {"instance_crop_prob": 1.0, "zoom_prob": 0.5, "zoom_small_px": 200.0, "min_scale": 2.0, "max_scale": 3.0, "flip_prob": 0.0}
    ds = CocoInstanceSeg(img_dir, jf, imgsz=112, aug=aug)
    for i in (0, 1) * 15:
        x, masks, classes, _, region = ds[i]
        assert classes.tolist() == [0] and masks[0].sum() > 500, ds.transform.last_info  # the window is on the instance
        assert region is None or region.shape == (112, 112)
    crowds = CocoInstanceSeg(img_dir, jf, imgsz=112, keep_empty=True, aug={"copy_paste_prob": 1.0, "multi_until": 1.0})
    crowds.ids, crowds._records = [crowds.ids[3]] * 2, [crowds._records[3]] * 2  # only a crowd to paste
    assert all(len(crowds[i][1]) == 0 for i in (0, 1) * 5)
    mosaic = CocoInstanceSeg(img_dir, jf, imgsz=112, aug={"mosaic_prob": 1.0, "multi_until": 1.0})
    got = [mosaic[i] for i in range(3)]
    assert all((g[2] >= 0).all() and len(g[1]) == len(g[2]) for g in got) and any(g[4] is not None for g in got)


@pytest.mark.parametrize("family", ["instance", "detect"])
def test_a_training_leaves_the_crowds_out_of_the_no_object_loss(tmp_path, monkeypatch, family):
    from eomt.box_loss import DetectionLoss
    from eomt.engine.train import train
    from eomt.loss import EoMTLoss

    img_dir, jf = _with_crowds(tmp_path)
    loss = {"instance": EoMTLoss, "detect": DetectionLoss}[family]
    seen, plain = [], loss.negative_weights
    monkeypatch.setattr(loss, "negative_weights",
                        lambda self, found, ignore, neg: seen.append(ignore) or plain(self, found, ignore, neg))
    train(train_images=str(img_dir), train_json=str(jf), size="s", imgsz=112, epochs=1, batch=1, nominal_batch=1, workers=0,
          device="cpu", amp=False, pretrained=False, seed=0, optim={"ema": False, "warmup_steps": (1, 1)},
          aug={"min_scale": 0.9, "max_scale": 1.0}, project=str(tmp_path / "runs"), name="c", family=family)
    given = [ig is not None for ig in seen]
    assert 0 < sum(given) < len(given)  # the photos with one in view, at each supervised prediction
    assert all(m.shape == (84, 112) and set(m.unique().tolist()) == {0.0, 1.0} for ig in seen if ig for m in ig)


def test_an_instance_too_small_to_learn_from_is_left_out(tmp_path):
    """``aug.ignore_px``: neither an instance nor background where it comes out under that size, an instance where a
    larger view shows it, and what a photo has when nothing in it is larger."""
    from eomt.engine.train import check_train

    img_dir, jf = _mini_coco(tmp_path)
    still = {"preset": "legacy", "flip_prob": 0.0, "color_jitter_prob": 0.0, "mask_resize": "area", "min_scale": 1.0, "max_scale": 1.0}

    def first(**aug):
        torch.manual_seed(0)  # the same place in the square
        return CocoInstanceSeg(img_dir, jf, imgsz=112, aug={**still, **aug})[0]

    plain = first()
    assert len(plain) == 4 and plain[3]["kind"].tolist() == [0, 1]
    image, masks, classes, attrs, region = first(ignore_px=20)
    # at 112 px the blob is 56 x 35 and the line 84 x 4: the side of a square of its area is 19 px
    assert attrs["kind"].tolist() == [0] and torch.equal(masks[0], plain[1][0]) and len(classes) == 1
    assert (region[plain[1][1] > 0] == 1).all() and set(region.unique().tolist()) == {0.0, 1.0}
    assert region.sum() <= (84 + 6) * (6 + 4) and (region * plain[1][0]).sum() == 0  # and 2 px around it
    enlarged = {**still, "min_scale": 2.0, "max_scale": 2.0, "instance_crop_prob": 1.0, "ignore_px": 20}
    ds = CocoInstanceSeg(img_dir, jf, imgsz=112, aug=enlarged)
    assert any(1 in ds[0][3]["kind"].tolist() for _ in range(20))
    coco = json.loads(jf.read_text())
    coco["annotations"] = [a for a in coco["annotations"] if a["attributes"]["kind"] == 1]
    jf.write_text(json.dumps(coco))
    alone = first(ignore_px=20)
    assert alone[3]["kind"].tolist() == [1] and alone[4] is None
    kw = dict(train_images=str(img_dir), train_json=str(jf), size="s", imgsz=112, epochs=1, pretrained=False)
    assert check_train(**kw, aug={"ignore_px": 6})["aug"]["ignore_px"] == 6
    assert check_train(**kw, aug={"ignore_px": 6}, family="detect")["aug"]["ignore_px"] == 6
    with pytest.raises(ValueError, match="ignore_px"):
        AugConfig(ignore_px=-1)
