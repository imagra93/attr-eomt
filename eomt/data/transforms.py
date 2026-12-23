"""Augmentations for EoMT training (instance masks or boxes) and the deterministic eval transform.

One pipeline, one config
------------------------
Everything is driven by :class:`AugConfig` (a flat set of probabilities / ranges) and executed by
:class:`TrainAugment`. The defaults are a *strong* general-purpose recipe: the original EoMT/Mask2Former
recipe (horizontal flip + Large-Scale Jitter + random crop + colour jitter) plus small affine/perspective
warps, gamma, grayscale, blur, sensor noise, JPEG recompression, glare and "safe" random erasing. The multi-image
augmentations (mosaic / mixup / copy-paste; with ``multi_until``, only in the first part of the training, as DEIM) and the
instance-aware crop are **off by default**.

Pipeline order (per training sample)::

    flip / rot90                       (source resolution)
    blur, JPEG                         (source resolution: they emulate the camera, then get resized with the photo;
                                        a blur that no JPEG follows is applied after an LSJ shrink, as the same blur
                                        of the shrunk photo: sigma x the scale, at a fraction of the cost)
    scale jitter (LSJ)                 (antialiased image; masks AREA-averaged -> soft, mass preserving; an enlargement
                                        is not made: the crop below samples the photo's own pixels at that scale)
    choose crop window                 (random, or instance-aware)
    rotate / shear / perspective + crop  (ONE bilinear resampling of image and soft masks / box corners)
    [mosaic | mixup | copy-paste]      (optional)
    colour jitter, gamma, grayscale, noise, glare, safe erasing   (image only)
    ImageNet normalise

Why masks stay *soft*: nearest-neighbour resizing keeps the area of a thin mask but breaks it into dots (a 5 px
wide line shrunk 3x becomes a dashed 1-px line). The EoMT loss already reads targets through bilinear ``grid_sample``,
so area-averaged float targets in [0, 1] are the faithful ground truth. ``mask_resize="nearest"`` restores the old
hard masks.

Padding uses the ImageNet mean colour for the image (so it is ~0 after normalisation) and 0 for masks.
"""

from __future__ import annotations

import io
import math
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
from typing import Any, Callable, Mapping

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF  # noqa: N812

from ..config import read_settings
from ..postprocess import boxes_from_masks
from ..preprocess import IMAGENET_MEAN, IMAGENET_STD

_MEAN = IMAGENET_MEAN.tolist()
_STD = IMAGENET_STD.tolist()
# Pad value for the image in *uint8* space ≈ the ImageNet mean, so the padded
# border is ~0 after normalization. Masks always pad with 0 (background).
_PAD_RGB = [int(round(m * 255)) for m in _MEAN]

_RANGE_FIELDS = ("gamma_range", "blur_sigma", "noise_std", "jpeg_quality", "glare_strength", "erasing_scale", "zoom_scale")
_PROB_FIELDS = (
    "flip_prob", "vflip_prob", "rot90_prob", "rotate_prob", "shear_prob", "perspective_prob", "color_jitter_prob",
    "gamma_prob", "grayscale_prob", "blur_prob", "noise_prob", "jpeg_prob", "glare_prob", "erasing_prob",
    "mosaic_prob", "mixup_prob", "copy_paste_prob", "instance_crop_prob", "instance_crop_empty_prob", "zoom_prob",
)


# ---------------------------------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class AugConfig:
    """All training-augmentation knobs, with the defaults used by ``train()``.

    Every ``*_prob`` is the per-sample probability of applying that op (``0`` disables it). Ranges are
    ``(low, high)`` and sampled uniformly. Build one from a dict / YAML mapping with :meth:`from_dict`
    (unknown keys raise), start from the old recipe with ``AugConfig.from_dict({"preset": "legacy"})``.

    **Geometry**

    * ``flip_prob`` / ``vflip_prob`` / ``rot90_prob`` — horizontal flip, vertical flip, random 90° turns.
      Vertical flips and 90° turns are *off*: sky/ground orientation usually carries information, and any
      flip/rotation silently corrupts attributes that encode orientation (except the horizontal flip of an attribute
      marked ``flip_aware``, whose left / right categories are swapped).
    * ``min_scale`` / ``max_scale`` — Large-Scale Jitter: the image is resized aspect-preservingly so its long side
      is ``imgsz × s`` with ``s ~ U(min_scale, max_scale)``. The effective scale relative to the original photo is
      ``r = (imgsz / long_side) × s``. For datasets of thin or tiny objects keep ``r`` within ~[0.4, 1.0]
      (e.g. ``min_scale = 0.4·long_side/imgsz``, ``max_scale = 1.0·long_side/imgsz``): below that a hairline has no
      image evidence left, and above 1.0 there is no new information.
    * ``rotate_*`` (± degrees), ``shear_*`` (± degrees, x and y), ``perspective_*`` (corner displacement as a
      fraction of half the crop size) — warps applied together with the crop in one bilinear resampling.

    **Optics / sensor (image only)**

    * ``color_jitter_prob`` + ``brightness``/``contrast``/``saturation``/``hue`` — torchvision ``ColorJitter``.
    * ``gamma_*`` — random gamma. ``grayscale_prob`` — drop colour.
    * ``blur_*`` — Gaussian blur with ``sigma`` in **source pixels**, so it shrinks with the photo exactly like real
      defocus/motion would. When the photo is shrunk it is applied after the resize, as the blur of ``sigma`` x the
      scale that a blur before the resize leaves in the resized photo (:func:`_resized_blur_taps`): the same image, at
      a fraction of the cost (at the source resolution when a JPEG recompression follows it).
    * ``noise_*`` — additive Gaussian noise, ``std`` in [0, 1] intensity units.
    * ``jpeg_*`` — JPEG recompression at the source resolution, ``quality`` in [1, 100].
    * ``glare_*`` — soft additive highlights / streaks (reflections, flash).
    * ``erasing_*`` — random rectangles filled with a flat colour; with ``erasing_avoid_instances`` they never touch
      an instance (so thin objects are never erased while keeping their label).

    **Multi-image (off by default)**

    * ``mosaic_prob`` — 2×2 mosaic of four samples (each cell is an independently augmented half-size crop).
    * ``mixup_prob`` / ``mixup_alpha`` — blend two samples, ``λ ~ Beta(α, α)``; instances of both are kept.
    * ``copy_paste_prob`` / ``copy_paste_max`` / ``copy_paste_context_px`` — paste up to ``copy_paste_max`` instances
      (pixels inside their mask, feathered by ``copy_paste_context_px``) from another sample; the pasted instances
      occlude the existing masks. Without masks (the detect family) an instance is what its box holds, background and
      all, and the boxes it covers shrink to what is left in view.
    * ``multi_until`` — the share of the training (by epochs) after which none of the three fires: more instances per
      photo while the model learns, then the photos as they are, which the EMA and the last epochs settle on (DEIM);
      ``1.0``: all along. The trainer moves it on at each epoch (:attr:`TrainAugment.progress`).

    **Crop**

    * ``instance_crop_prob`` — probability that the crop window is *placed* around a focus instance (kept fully inside
      when it fits) instead of at random. ``instance_crop_empty_prob`` — probability of searching an instance-free
      window instead (a hard-negative crop; only possible when the crop is much smaller than the image).
      ``instance_crop_rarity_power`` weights the focus choice by ``1/freq**power`` of the instance's class or of the
      attribute named by ``instance_crop_rarity_attr`` (e.g. ``"material"``); ``instance_crop_visibility_px`` raises
      the scale so the focus instance's band is at least this wide at the model input (``0`` = off).
    * ``zoom_prob`` / ``zoom_scale`` / ``zoom_attr`` — a close-up now and then: with probability ``zoom_prob`` a sample
      is scaled by ``s ~ U(zoom_scale)`` instead of the LSJ range (``(4, 5)``: 4-5x the whole-image view, past the
      photo's own resolution) and the window is placed on a focus instance, kept whole when it fits, else a window
      inside it. ``zoom_attr`` restricts the focus to instances with a value of that attribute (e.g.
      ``"surface_cm2"``) and the zoom to samples that have one. A crop-aware value follows the kept share as in any
      crop. ``zoom_small_px`` (``0`` = off) restricts the focus to small instances: those whose area, at the
      whole-image view (the photo letterboxed to the input size), is under ``zoom_small_px``² (32: COCO's "small");
      a sample without one is not zoomed.

    **Masks**

    * ``mask_resize`` — ``"area"`` (soft, mass-preserving, default) or ``"nearest"`` (legacy hard masks);
      ``min_mask_mass`` — an instance whose remaining (soft) mask has fewer pixels than this is dropped.
    * ``ignore_px`` (``0`` = off) — an instance that comes out smaller than this (the side of a square of its area, in
      input pixels) is left out of the loss, neither an instance nor background: at that scale there is nothing to learn
      it from, and the samples that show it larger still teach it (SNIP). A photo with nothing larger, in any of 3 crops,
      keeps what it has. Photo by photo, not in sets.

    The detect family has no masks: sizes (``zoom_small_px``, ``ignore_px``) are those of the box, which is larger than
    the object in it, so the same objects need a larger value there.
    """

    # geometry
    flip_prob: float = 0.5
    vflip_prob: float = 0.0
    rot90_prob: float = 0.0
    min_scale: float = 0.1
    max_scale: float = 2.0
    rotate_prob: float = 0.3
    rotate_deg: float = 10.0
    shear_prob: float = 0.2
    shear_deg: float = 5.0
    perspective_prob: float = 0.15
    perspective_scale: float = 0.08
    # optics / sensor
    color_jitter_prob: float = 1.0
    brightness: float = 0.4
    contrast: float = 0.4
    saturation: float = 0.4
    hue: float = 0.05
    gamma_prob: float = 0.3
    gamma_range: tuple[float, float] = (0.7, 1.5)
    grayscale_prob: float = 0.05
    blur_prob: float = 0.2
    blur_sigma: tuple[float, float] = (0.3, 1.5)
    noise_prob: float = 0.2
    noise_std: tuple[float, float] = (0.005, 0.03)
    jpeg_prob: float = 0.3
    jpeg_quality: tuple[float, float] = (35, 95)
    glare_prob: float = 0.15
    glare_strength: tuple[float, float] = (0.2, 0.5)
    erasing_prob: float = 0.2
    erasing_scale: tuple[float, float] = (0.02, 0.12)
    erasing_avoid_instances: bool = True
    # multi-image
    mosaic_prob: float = 0.0
    mixup_prob: float = 0.0
    mixup_alpha: float = 8.0
    copy_paste_prob: float = 0.0
    copy_paste_max: int = 3
    copy_paste_context_px: float = 2.0
    multi_until: float = 0.5
    # crop
    instance_crop_prob: float = 0.0
    instance_crop_empty_prob: float = 0.0
    instance_crop_rarity_power: float = 0.5
    instance_crop_rarity_attr: str | None = None
    instance_crop_visibility_px: float = 0.0
    zoom_prob: float = 0.0
    zoom_scale: tuple[float, float] = (4.0, 5.0)
    zoom_attr: str | None = None
    zoom_small_px: float = 0.0
    # masks
    mask_resize: str = "area"
    min_mask_mass: float = 1.0
    ignore_px: float = 0.0

    def __post_init__(self) -> None:
        for name in _RANGE_FIELDS:
            v = getattr(self, name)
            if not isinstance(v, (tuple, list)) or len(v) != 2:
                raise ValueError(f"AugConfig.{name} must be a (low, high) pair, got {v!r}")
            lo, hi = float(v[0]), float(v[1])
            if lo > hi:
                raise ValueError(f"AugConfig.{name}: low {lo} > high {hi}")
            object.__setattr__(self, name, (lo, hi))
        for name in _PROB_FIELDS:
            p = float(getattr(self, name))
            if not 0.0 <= p <= 1.0:
                raise ValueError(f"AugConfig.{name} must be a probability in [0, 1], got {p}")
        if not 0 < self.min_scale <= self.max_scale:
            raise ValueError(f"need 0 < min_scale <= max_scale, got {self.min_scale}, {self.max_scale}")
        if self.zoom_scale[0] <= 0:
            raise ValueError(f"AugConfig.zoom_scale must be positive, got {self.zoom_scale}")
        for name in ("zoom_small_px", "ignore_px"):
            if getattr(self, name) < 0:
                raise ValueError(f"AugConfig.{name} must be >= 0, got {getattr(self, name)}")
        if self.mask_resize not in ("area", "nearest"):
            raise ValueError(f"AugConfig.mask_resize must be 'area' or 'nearest', got {self.mask_resize!r}")
        if self.gamma_range[0] <= 0:
            raise ValueError("AugConfig.gamma_range must be positive")
        if not (1 <= self.jpeg_quality[0] and self.jpeg_quality[1] <= 100):
            raise ValueError("AugConfig.jpeg_quality must lie in [1, 100]")
        if self.rotate_deg < 0 or self.shear_deg < 0 or not 0 <= self.perspective_scale < 1:
            raise ValueError("rotate_deg / shear_deg must be >= 0 and perspective_scale in [0, 1)")
        if self.copy_paste_max < 1 or self.mixup_alpha <= 0 or self.copy_paste_context_px < 0:
            raise ValueError("copy_paste_max >= 1, mixup_alpha > 0, copy_paste_context_px >= 0 required")
        if not 0.0 < self.multi_until <= 1.0:
            raise ValueError(f"AugConfig.multi_until must be in (0, 1], got {self.multi_until}")

    # -- construction ---------------------------------------------------------------------------------------------

    @classmethod
    def preset(cls, name: str) -> AugConfig:
        """``"default"`` (the strong recipe) or ``"legacy"`` (the original flip + LSJ + crop + colour jitter, hard masks)."""
        if name == "default":
            return cls()
        if name == "legacy":
            return cls(
                rotate_prob=0.0, shear_prob=0.0, perspective_prob=0.0, gamma_prob=0.0, grayscale_prob=0.0,
                blur_prob=0.0, noise_prob=0.0, jpeg_prob=0.0, glare_prob=0.0, erasing_prob=0.0, mask_resize="nearest",
                mosaic_prob=0.0, copy_paste_prob=0.0,
            )
        raise ValueError(f"unknown augmentation preset {name!r}; choose 'default' or 'legacy'")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AugConfig:
        """Build from a mapping (YAML). A ``preset`` key selects the starting point; unknown keys raise."""
        d = dict(d)
        base = cls.preset(d.pop("preset")) if "preset" in d else cls()
        valid = {f.name for f in fields(cls)}
        unknown = set(d) - valid
        if unknown:
            raise ValueError(f"unknown augmentation keys {sorted(unknown)}; valid keys: {sorted(valid)} (+ 'preset')")
        d = read_settings(cls, d, "aug")
        for k in _RANGE_FIELDS:
            if k in d:
                d[k] = tuple(d[k])
        return replace(base, **d)

    @classmethod
    def from_any(cls, obj: AugConfig | Mapping[str, Any] | None) -> AugConfig:
        if obj is None:
            return cls()
        if isinstance(obj, AugConfig):
            return replace(obj)
        return cls.from_dict(obj)

    @classmethod
    def resolve(cls, aug: AugConfig | Mapping[str, Any] | None = None, **explicit: Any) -> AugConfig:
        """``aug`` (config / mapping / None) overridden by every *non-None* keyword (e.g. ``flip_prob=0``)."""
        cfg = cls.from_any(aug)
        over = {k: v for k, v in explicit.items() if v is not None}
        return replace(cfg, **over) if over else cfg

    def to_dict(self) -> dict[str, Any]:
        """Plain dict (ranges as lists) for ``args.yaml``."""
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}

    def active(self) -> list[str]:
        """Names of the ops that can fire (probability > 0), for logging."""
        names = []
        for name in _PROB_FIELDS:
            if getattr(self, name) > 0:
                names.append(name.removesuffix("_prob"))
        return names


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------


def _rand() -> float:
    return float(torch.rand(1))


def _coin(p: float) -> bool:
    return p > 0.0 and _rand() < p


def _uniform(rng: tuple[float, float]) -> float:
    lo, hi = rng
    return lo + (hi - lo) * _rand()


def _randint(lo: int, hi: int) -> int:
    """Uniform integer in [lo, hi] (inclusive)."""
    return int(lo + int(torch.randint(0, hi - lo + 1, (1,))))


def _as_tensor(x: Any) -> torch.Tensor:
    return x.as_subclass(torch.Tensor) if isinstance(x, torch.Tensor) and type(x) is not torch.Tensor else x


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 homography mapping the 4 ``src`` points onto the 4 ``dst`` points (both (4, 2))."""
    a = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        a[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        a[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i], b[2 * i + 1] = u, v
    h = np.linalg.solve(a, b)
    return np.append(h, 1.0).reshape(3, 3)


def _apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to (N, 2) points."""
    p = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ h.T
    return p[:, :2] / p[:, 2:3]


def _affine(theta_deg: float, shear_x_deg: float, shear_y_deg: float) -> np.ndarray:
    t = math.radians(theta_deg)
    rot = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]], dtype=np.float64)
    shear = np.array([[1, math.tan(math.radians(shear_x_deg)), 0], [math.tan(math.radians(shear_y_deg)), 1, 0], [0, 0, 1]],
                     dtype=np.float64)
    return rot @ shear


def _clipped_aabb(quad: np.ndarray, w: float, h: float) -> tuple[float, float, float, float]:
    """Axis-aligned box of the convex polygon ``quad`` (N, 2) clipped to ``[0, w] x [0, h]`` (Sutherland-Hodgman).

    Clipping *before* taking the box matters for rotated objects that the window cuts: the box of the clipped shape is
    tighter than the clipped box of the whole shape. Returns zeros when nothing of the polygon is inside.
    """
    poly = [(float(x), float(y)) for x, y in quad]
    for axis, bound, keep_ge in ((0, 0.0, True), (0, w, False), (1, 0.0, True), (1, h, False)):
        if not poly:
            break
        out = []
        for i in range(len(poly)):
            a, b = poly[i - 1], poly[i]
            ia = a[axis] >= bound if keep_ge else a[axis] <= bound
            ib = b[axis] >= bound if keep_ge else b[axis] <= bound
            if ia != ib:
                t = (bound - a[axis]) / (b[axis] - a[axis])
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if ib:
                out.append(b)
        poly = out
    if not poly:
        return 0.0, 0.0, 0.0, 0.0
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    # clamp: the intersection arithmetic can leave a ~1e-16 sliver outside the window
    return max(min(xs), 0.0), max(min(ys), 0.0), min(max(xs), w), min(max(ys), h)


def _fraction(kept: torch.Tensor, whole: torch.Tensor) -> torch.Tensor:
    """Per instance ``kept / whole`` in [0, 1]; 0 for an instance with nothing to keep."""
    return torch.where(whole > 0, kept / whole.clamp(min=1e-12), torch.zeros_like(whole)).clamp_(0.0, 1.0)


def _mass(masks: torch.Tensor) -> torch.Tensor:
    return masks.flatten(1).sum(1)


#: The outline of an object within its box, as (x, y) in [-1, 1]: the superellipse |x|^3 + |y|^3 = 1. Of thousands of annotated
#: outlines turned by up to 10 degrees, its box has an IoU of 0.89-0.91 with the object's own; the turned box's hull, 0.86.
_ROUNDED = np.stack([np.sign(f) * np.abs(f) ** (2 / 3) for f in (np.cos(np.arange(32) * np.pi / 16).round(12),
                                                                 np.sin(np.arange(32) * np.pi / 16).round(12))], 1)


def _pixels(masks: torch.Tensor) -> torch.Tensor:
    """The pixels of each mask of ``(N, H, W)``: a uint8 mask's nonzero ones (the datasets decode masks to 0 / 1), a
    soft one's above half."""
    on = masks if masks.dtype == torch.uint8 else masks > 0.5
    return torch.tensor([np.count_nonzero(m) for m in on.numpy()], dtype=torch.float32)


def _as_mask(t: torch.Tensor) -> torch.Tensor:
    """Instance masks as uint8 (kept at one byte a pixel until they are resized) or float32 (soft masks)."""
    if t.dtype == torch.bool:
        return t.to(torch.uint8)
    return t if t.dtype in (torch.uint8, torch.float32) else t.to(torch.float32)


def _area_bins(n_in: int, n_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The source range ``[start, end)`` of every output index of ATen's adaptive average pooling (``mode="area"``)."""
    i = torch.arange(n_out)
    return (i * n_in) // n_out, ((i + 1) * n_in + n_out - 1) // n_out


def _nonzero_box(plane: torch.Tensor) -> tuple[int, int, int, int] | None:
    """``(row0, row1, col0, col1)`` (ends exclusive) of a 2-D mask's nonzero pixels, or None. The whole plane is reduced
    along its contiguous axis only (masks decoded column-major are read column by column)."""
    t = plane.t() if plane.stride(0) == 1 and plane.stride(1) != 1 else plane
    a = torch.nonzero(t.amax(1)).flatten()
    if a.numel() == 0:
        return None
    a0, a1 = int(a[0]), int(a[-1]) + 1
    b = torch.nonzero(t[a0:a1].amax(0)).flatten()
    b0, b1 = int(b[0]), int(b[-1]) + 1
    return (b0, b1, a0, a1) if t is not plane else (a0, a1, b0, b1)


def _area_shrink_u8(masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """``F.interpolate(masks.float()[None], size, mode="area")[0]`` of ``(N, H, W)`` uint8 masks shrunk to ``size``, bit
    for bit, without a float copy of the masks at source resolution: each instance is summed over the output bins its
    bounding box touches only (integer sums, exact below 2**24, e.g. any 0/1 mask) and divided as ATen's adaptive
    average pooling divides (``sum / kh / kw`` in float32). ``tests/test_augment.py`` checks it against ``F.interpolate``.
    """
    n, H, W = masks.shape
    h0, h1 = _area_bins(H, size[0])
    w0, w1 = _area_bins(W, size[1])
    kh, kw = (h1 - h0).to(torch.float32), (w1 - w0).to(torch.float32)
    out = torch.zeros(n, *size)
    for k in range(n):
        box = _nonzero_box(masks[k])
        if box is None:
            continue
        r0, r1, c0, c1 = box
        oi = torch.nonzero((h1 > r0) & (h0 < r1)).flatten()  # the output rows / columns whose bins touch the box
        oj = torch.nonzero((w1 > c0) & (w0 < c1)).flatten()
        i0, i1, j0, j1 = int(oi[0]), int(oi[-1]) + 1, int(oj[0]), int(oj[-1]) + 1
        y0, x0 = int(h0[i0]), int(w0[j0])
        crop = masks[k, y0:int(h1[i1 - 1]), x0:int(w1[j1 - 1])]
        down = F.pad(crop.cumsum(0, dtype=torch.int32), (0, 0, 1, 0))  # a column's sum: at most 255 * H, fits
        band = (down[h1[i0:i1] - y0] - down[h0[i0:i1] - y0]).to(torch.int64)
        across = F.pad(band.cumsum(1), (1, 0))
        sums = across[:, w1[j0:j1] - x0] - across[:, w0[j0:j1] - x0]
        out[k, i0:i1, j0:j1] = sums.to(torch.float32) / kh[i0:i1, None] / kw[None, j0:j1]
    return out


def _box_area(b: torch.Tensor) -> torch.Tensor:
    return (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)


def box_masks(boxes: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """``boxes`` ``(N, 4)`` (``xyxy``, pixels) as masks ``(N, *hw)`` float: 1 at the pixels whose centre is in the box."""
    x0, y0, x1, y1 = boxes[:, :, None].unbind(1)
    row, col = (torch.arange(n)[None] + 0.5 for n in hw)
    return (((row >= y0) & (row < y1))[:, :, None] & ((col >= x0) & (col < x1))[:, None]).float()


def boxes_left(boxes: torch.Tensor, whole: torch.Tensor, left: torch.Tensor) -> torch.Tensor:
    """``boxes``, those of which something hides a part around what is ``left`` of them (``whole``: :func:`box_masks`)."""
    return torch.where((_mass(left) < _mass(whole))[:, None], boxes_from_masks(left > 0).to(boxes), boxes)


#: What the augmentation measures per output instance (``TrainAugment.last_info``), carried through the multi-image ops.
_SIGNALS = ("visible", "flipped")


def _cat_signals(parts: list[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {k: torch.cat([p[k] for p in parts], 0) for k in _SIGNALS}


def _translate(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def _map_pixels(h: np.ndarray, cols: range, rows: range) -> tuple[np.ndarray, np.ndarray]:
    """Where the homography ``h`` takes the centres of the pixels ``rows`` x ``cols``: their x and y, ``(rows, cols)``
    each. Elementwise on purpose: a matrix product this large wakes every thread of numpy's BLAS in each data worker,
    which then spin and take the CPU from the other workers."""
    x = np.arange(cols.start, cols.stop, dtype=np.float64) + 0.5
    y = np.arange(rows.start, rows.stop, dtype=np.float64)[:, None] + 0.5
    u, v = h[0, 0] * x + (h[0, 1] * y + h[0, 2]), h[1, 0] * x + (h[1, 1] * y + h[1, 2])
    if h[2, 0] == 0.0 and h[2, 1] == 0.0:  # no perspective
        return u / h[2, 2], v / h[2, 2]
    w = h[2, 0] * x + (h[2, 1] * y + h[2, 2])
    return u / w, v / w


def _warp_masks(masks: torch.Tensor, grid: torch.Tensor, fwd: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """``(N, H, W)`` masks sampled (bilinear, 0 outside) at the ``grid_sample`` grid ``(Ho, Wo, 2)``, and the share of
    each one's mass whose pixel centres ``fwd`` (mask px -> output px, the grid's inverse) takes inside the output:
    exact, so an instance the window does not cut keeps exactly 1 (the resampled mass is off by a few per cent). Each
    mask is sampled only where its own box lands: a photo's instances cover a small part of it."""
    n, (Ho, Wo) = masks.shape[0], grid.shape[:2]
    out, share = torch.zeros(n, Ho, Wo), torch.zeros(n)
    for k in range(n):
        box = _nonzero_box(masks[k])
        if box is None:
            continue
        r0, r1, c0, c1 = box
        # a bilinear sample reads the pixels up to 1 px away: the box grown by one, where it lands, and a pixel more
        corners = np.array([[c0 - 1, r0 - 1], [c1 + 1, r0 - 1], [c1 + 1, r1 + 1], [c0 - 1, r1 + 1]], dtype=np.float64)
        w = corners @ fwd[2, :2] + fwd[2, 2]
        if (w <= 1e-6).any():  # beyond the horizon of a strong perspective: the corners bound nothing
            x0, y0, x1, y1 = 0, 0, Wo, Ho
        else:
            quad = _apply_h(fwd, corners)
            (x0, y0), (x1, y1) = np.floor(quad.min(0)).astype(int) - 1, np.ceil(quad.max(0)).astype(int) + 1
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, Wo), min(y1, Ho)
        if x1 <= x0 or y1 <= y0:
            continue
        m = masks[k].to(torch.float32)
        out[k, y0:y1, x0:x1] = F.grid_sample(m[None, None], grid[None, y0:y1, x0:x1], mode="bilinear",
                                             padding_mode="zeros", align_corners=False)[0, 0].clamp_(0.0, 1.0)
        px, py = _map_pixels(fwd, range(c0, c1), range(r0, r1))
        inside = (px >= 0) & (px < Wo) & (py >= 0) & (py < Ho)
        if inside.all():
            share[k] = 1.0
        elif inside.any():
            part = m[r0:r1, c0:c1]
            share[k] = _fraction((part * torch.from_numpy(inside)).sum(), part.sum())
    return out, share


def _origin_axis(lo: int, hi: int, length: int, out: int) -> int:
    """Window origin along one axis: keep ``[lo, hi)`` inside the window if it fits, else a window inside ``[lo, hi)``."""
    if length <= out:  # the image is smaller than the window: place it at random inside the canvas
        return _randint(length - out, 0) if length < out else 0
    if hi - lo <= out:
        a, b = hi - out, lo
    else:
        a, b = lo, hi - out
    a, b = max(a, 0), min(b, length - out)
    if b < a:
        a = b = min(max(a, 0), length - out)
    return _randint(a, b)


def _random_origin(length: int, out: int) -> int:
    if length >= out:
        return _randint(0, length - out)
    return _randint(length - out, 0)  # image smaller than the window: random placement inside the canvas


# ---------------------------------------------------------------------------------------------------------------------
# Image-only ops (float32 CHW in [0, 1] unless stated)
# ---------------------------------------------------------------------------------------------------------------------


#: Below this blur (px of the shrunk photo) a Gaussian blur of the source changes it by under a grey level on average.
_MIN_BLUR_PX = 0.1


def _gauss_taps(sigma: float) -> list[float]:
    """1-D taps of the sampled Gaussian of ``sigma`` px, as torchvision's ``gaussian_blur`` takes them."""
    k = 2 * math.ceil(3 * sigma) + 1
    x = torch.linspace(-(k - 1) / 2, (k - 1) / 2, k)
    p = torch.exp(-0.5 * (x / sigma) ** 2)
    return (p / p.sum()).tolist()


def _resized_blur_taps(sigma: float) -> list[float]:
    """1-D taps of the band-limited Gaussian of ``sigma`` px: the discrete filter whose frequency response is
    ``exp(-sigma**2 w**2 / 2)`` over ``[-pi, pi]``, i.e. what a Gaussian blur before a shrink leaves in the shrunk
    image (the sampled Gaussian loses most of it below ~0.7 px)."""
    k = math.ceil(3 * sigma) + 2
    w = torch.linspace(0.0, math.pi, 1025, dtype=torch.float64)
    n = torch.arange(-k, k + 1, dtype=torch.float64)
    h = torch.trapezoid(torch.exp(-0.5 * (sigma * w) ** 2) * torch.cos(w * n[:, None]), w, dim=1)
    return (h / h.sum()).tolist()


def _blur_u8(img: torch.Tensor, taps: list[float]) -> torch.Tensor:
    """A uint8 ``(C, H, W)`` image blurred by the separable kernel ``taps`` x ``taps``, reflect-padded and rounded as
    torchvision's ``gaussian_blur`` (whose 2-D convolution of the same kernel takes 3-4x longer)."""
    k = len(taps) // 2
    x = img.to(torch.float32)
    for dim in (-1, -2):
        n = x.shape[dim]
        pad = (k, k, 0, 0) if dim == -1 else (0, 0, k, k)
        x = F.pad(x[None], pad, mode="reflect" if n > k else "replicate")[0]
        y = x.narrow(dim, 0, n) * taps[0]
        for t in range(1, len(taps)):
            y.add_(x.narrow(dim, t, n), alpha=taps[t])
        x = y
    return x.round_().clamp_(0, 255).to(torch.uint8)


def _jpeg_u8(img: torch.Tensor, quality: int) -> torch.Tensor:
    buf = io.BytesIO()
    Image.fromarray(img.permute(1, 2, 0).contiguous().numpy()).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return torch.from_numpy(np.asarray(Image.open(buf).convert("RGB")).copy()).permute(2, 0, 1).contiguous()


def _glare(img: torch.Tensor, strength: tuple[float, float]) -> torch.Tensor:
    """1-2 soft highlights (some elongated into streaks) blended with the 'screen' operator, so they only brighten."""
    h, w = img.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    out = img
    for _ in range(_randint(1, 2)):
        cx, cy = _rand() * w, _rand() * h
        sx = (0.08 + 0.27 * _rand()) * max(h, w)
        sy = sx * (1.0 if _rand() < 0.7 else 0.12 + 0.2 * _rand())  # 30% streaks
        t = _rand() * math.pi
        dx, dy = xx - cx, yy - cy
        u = dx * math.cos(t) + dy * math.sin(t)
        v = -dx * math.sin(t) + dy * math.cos(t)
        g = torch.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
        tint = torch.tensor([1.0, 0.98 + 0.02 * _rand(), 0.94 + 0.06 * _rand()]).view(3, 1, 1)
        out = out + _uniform(strength) * g[None] * tint * (1.0 - out)
    return out.clamp_(0.0, 1.0)


def _erase(img: torch.Tensor, occupied: torch.Tensor | None, scale: tuple[float, float]) -> torch.Tensor:
    """Fill one random rectangle with a flat colour; if ``occupied`` (bool HxW) is given, never overlap it."""
    img = img.contiguous()  # rgb_to_grayscale returns an expanded (aliased) view; in-place writes need real memory
    h, w = img.shape[-2:]
    for _ in range(12):
        area = _uniform(scale) * h * w
        ar = math.exp(_uniform((math.log(0.3), math.log(3.3))))
        eh, ew = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
        if not (1 <= eh < h and 1 <= ew < w):
            continue
        y0, x0 = _randint(0, h - eh), _randint(0, w - ew)
        if occupied is not None and bool(occupied[y0:y0 + eh, x0:x0 + ew].any()):
            continue
        img[..., y0:y0 + eh, x0:x0 + ew] = torch.rand(3, 1, 1)
        break
    return img


# ---------------------------------------------------------------------------------------------------------------------
# The training pipeline
# ---------------------------------------------------------------------------------------------------------------------


class TrainAugment:
    """Training transform for the instance (masks) and detect (boxes) families, driven by an :class:`AugConfig`.

    Two call forms:

    * **legacy** ``tf(image, target) -> (image, target)`` — ``image`` uint8 ``(3, H, W)`` (``tv_tensors.Image`` ok),
      ``target`` either instance masks ``(N, H, W)`` (``tv_tensors.Mask`` ok) or ``tv_tensors.BoundingBoxes`` (XYXY).
      Returns the normalised float image ``(3, S, S)`` and float masks ``(N, S, S)`` (soft, in [0, 1]) or XYXY boxes
      ``(N, 4)`` in output pixels. Instances are never dropped here, so labels stay aligned by position.
      Multi-image augmentations are skipped (they would change the instance list).
    * **full** ``tf(image, masks, labels, attrs, weights=…, sampler=…) -> (image, masks, labels, attrs)`` — also
      carries per-instance ``labels`` (LongTensor) and ``attrs`` (``{name: LongTensor}``) through mosaic / mixup /
      copy-paste, which add instances. ``sampler()`` must return another raw sample as a dict with keys
      ``image``, ``target``, ``labels``, ``attrs`` (and optionally ``weights``).

    A mask labelled below 0 is no instance but a region to leave out (a COCO crowd): it follows the augmentation, and no
    crop, close-up or copy-paste picks it.

    ``weights`` (per instance, any positive scale) drive the instance-aware crop's choice of focus instance. ``out_hw``:
    the output's ``(height, width)``, a rectangle of the photo's shape (:func:`eomt.preprocess.rect_canvas`) instead of
    the square; the scale stays that of the square (a photo's long side at ``imgsz``).

    After each call, ``last_info["visible"]`` holds, per output instance, the fraction of it still in view: its mask
    mass (box area) inside the crop window, measured before the warp, times the share copy-paste did not occlude. The
    datasets scale or drop the crop-aware attribute values with it (``AuxHeadSpec.crop``). ``last_info["flipped"]``
    (bool, per output instance) tells which instances were flipped horizontally; the datasets swap the categories of
    the flip-aware attributes there (``AuxHeadSpec.flip_aware``).
    """

    #: the dataset checks this to decide whether to use the full call form
    is_train_augment = True

    def __init__(self, imgsz: int, cfg: AugConfig | Mapping[str, Any] | None = None, *, place: str = "random"):
        self.imgsz = int(imgsz)
        self.cfg = AugConfig.from_any(cfg)
        #: Where a photo smaller than the window lands when no instance places the window: "random", or "corner" (top
        #: left, as the inference letterbox puts it: an unaugmented view of the photo, e.g. for validation).
        if place not in ("random", "corner"):
            raise ValueError(f"place {place!r}: 'random' or 'corner'")
        self.place = place
        c = self.cfg
        self._cj = (
            v2.ColorJitter(brightness=c.brightness, contrast=c.contrast, saturation=c.saturation, hue=c.hue)
            if c.color_jitter_prob > 0 and (c.brightness or c.contrast or c.saturation or c.hue)
            else None
        )
        self._mean = torch.tensor(_MEAN, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(_STD, dtype=torch.float32).view(3, 1, 1)
        self.last_info: dict[str, Any] = {}
        #: How far the training is, in [0, 1] (the trainer sets it at each epoch): the multi-image augmentations stop at
        #: ``cfg.multi_until``. In shared memory, so the data workers (each with its own copy of the dataset) see it.
        self.progress = torch.zeros(1).share_memory_()

    def __repr__(self) -> str:
        return f"TrainAugment(imgsz={self.imgsz}, active={self.cfg.active()}, mask_resize={self.cfg.mask_resize!r})"

    # ------------------------------------------------------------------------------------------------ entry point

    def __call__(self, image, target, labels=None, attrs=None, *, weights=None, sampler=None,
                 out_hw: tuple[int, int] | None = None):
        c = self.cfg
        is_boxes = isinstance(target, tv_tensors.BoundingBoxes)
        if is_boxes and target.format != tv_tensors.BoundingBoxFormat.XYXY:
            raise ValueError(f"TrainAugment expects XYXY boxes, got {target.format}; convert first.")
        img = _as_tensor(image)
        tgt = _as_tensor(target)
        if not is_boxes:
            tgt = _as_mask(tgt)
        full = labels is not None
        labels_o, attrs_o = labels, attrs
        w = self._instance_weights(weights, labels)

        multi = None
        if full and sampler is not None and float(self.progress) < c.multi_until:
            for name, p in (("mosaic", c.mosaic_prob), ("copy_paste", c.copy_paste_prob), ("mixup", c.mixup_prob)):
                if _coin(p):
                    multi = name
                    break
        self.last_info = {"multi": multi}

        out_hw = out_hw or (self.imgsz, self.imgsz)
        if multi == "mosaic":
            img_f, tgt, labels_o, attrs_o, signals = self._mosaic(img, tgt, labels, attrs, w, sampler, out_hw)
        else:
            img_f, tgt, info = self._geometry(img, tgt, out_hw, w, is_boxes, with_focus=labels is None or self._any(labels),
                                              zoom_ok=self._zoom_ok(tgt, attrs, is_boxes, labels, img.shape[-2:]))
            self.last_info.update(info)
            signals = {k: info[k] for k in _SIGNALS}
            if multi == "copy_paste":
                img_f, tgt, labels_o, attrs_o, signals = self._copy_paste(img_f, tgt, labels, attrs, signals, sampler)
            elif multi == "mixup":
                img_f, tgt, labels_o, attrs_o, signals = self._mixup(img_f, tgt, labels, attrs, signals, sampler)
        self.last_info.update(signals)

        occupied = partial(self._occupied, tgt, is_boxes, img_f.shape[-2:]) if c.erasing_avoid_instances else None
        img_out = self._finalize(img_f, occupied)
        if not full:
            return img_out, tgt
        return img_out, tgt, labels_o, attrs_o

    # ------------------------------------------------------------------------------------------------ geometry core

    def _orient(self, img, tgt, is_boxes):
        """Flips and 90° turns at source resolution. Boxes follow the same maps. Also returns whether the result is
        mirrored (one flip, horizontal or vertical: two make a half turn, which keeps left and right), and the flips
        left for :meth:`_resize_target` to apply to uint8 masks (dims): an area shrink commutes with them bit for bit, so
        they are cheaper after it (a 90° turn flips them here)."""
        c = self.cfg
        H, W = img.shape[-2:]
        later = not is_boxes and tgt.dtype == torch.uint8
        flips = []
        hflip = _coin(c.flip_prob)
        if hflip:
            img = img.flip(-1)
            if is_boxes:
                tgt = torch.stack([W - tgt[:, 2], tgt[:, 1], W - tgt[:, 0], tgt[:, 3]], 1)
            elif later:
                flips.append(-1)
            else:
                tgt = tgt.flip(-1)
        vflip = _coin(c.vflip_prob)
        if vflip:
            img = img.flip(-2)
            if is_boxes:
                tgt = torch.stack([tgt[:, 0], H - tgt[:, 3], tgt[:, 2], H - tgt[:, 1]], 1)
            elif later:
                flips.append(-2)
            else:
                tgt = tgt.flip(-2)
        if _coin(c.rot90_prob):
            k = _randint(1, 3)
            img = torch.rot90(img, k, dims=(-2, -1))
            if is_boxes:
                for _ in range(k):  # one counter-clockwise quarter turn: (x, y) -> (y, W - x), W <- H, H <- W
                    x0, y0, x1, y1 = tgt.unbind(1)
                    tgt = torch.stack([y0, W - x1, y1, W - x0], 1)
                    H, W = W, H
            else:
                if flips:
                    tgt, flips = tgt.flip(flips), []
                tgt = torch.rot90(tgt, k, dims=(-2, -1))
        return img, tgt, hflip != vflip, tuple(flips)

    def _resize_target(self, tgt, is_boxes, hw_src, hw_new, flips=()):
        """The target resized from ``hw_src`` to ``hw_new``: float32 masks (soft with ``mask_resize="area"``) or boxes.
        uint8 masks are shrunk without a float copy at source resolution (:func:`_area_shrink_u8`, the same values);
        ``flips`` (dims, from :meth:`_orient`) are applied after that shrink, else before the resize."""
        (H, W), (Hs, Ws) = hw_src, hw_new
        if is_boxes:
            return tgt * torch.tensor([Ws / W, Hs / H, Ws / W, Hs / H], dtype=tgt.dtype)
        mode = self.cfg.mask_resize
        if tgt.dtype == torch.uint8 and mode == "area" and tgt.shape[0] and Hs * Ws < H * W:
            out = _area_shrink_u8(tgt, (Hs, Ws)).clamp_(0, 1)
            return out.flip(flips) if flips else out
        if flips:
            tgt = tgt.flip(flips)
        tgt = tgt.contiguous()  # masks decoded column-major (eomt.data.coco) are resampled as they always were
        if tgt.shape[0] == 0 or (Hs, Ws) == (H, W):
            return tgt.to(torch.float32)
        if mode == "nearest":  # a copy of source pixels: uint8 in, the same values out
            return F.interpolate(tgt[None], size=(Hs, Ws), mode="nearest")[0].to(torch.float32)
        tgt = tgt.to(torch.float32)
        if Hs * Ws < H * W:  # shrinking: area averaging (mass preserving)
            return F.interpolate(tgt[None], size=(Hs, Ws), mode="area")[0].clamp_(0, 1)
        return F.interpolate(tgt[None], size=(Hs, Ws), mode="bilinear", align_corners=False)[0].clamp_(0, 1)

    @staticmethod
    def _extents(tgt, is_boxes, i) -> tuple[int, int, int, int] | None:
        """(x0, y0, x1, y1) of instance ``i`` in the current (resized) frame, or None if it has vanished."""
        if is_boxes:
            x0, y0, x1, y1 = (float(v) for v in tgt[i])
            return int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)), int(math.ceil(y1))
        ys, xs = torch.nonzero(tgt[i] > 0.05, as_tuple=True)
        if ys.numel() == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    @staticmethod
    def _band_width(mask: torch.Tensor) -> float:
        """~2*area/perimeter of a binary-ish mask (px): the width of a thin band; used by the visibility floor."""
        m = (mask > 0.5).float()[None, None]
        area = float(m.sum())
        if area < 4:
            return 0.0
        edge = float(F.max_pool2d(m, 3, 1, 1).sum() - (-F.max_pool2d(-m, 3, 1, 1)).sum())  # ~ 2 x perimeter
        return 4.0 * area / max(edge, 1.0)

    @staticmethod
    def _any(labels) -> bool:
        """Whether there is an instance to focus on, and not only a region to leave out."""
        return bool((labels >= 0).any())

    @staticmethod
    def _instance_weights(weights, labels) -> np.ndarray | None:
        """The weights of the choice of a focus instance, 0 for a region to leave out; None: all alike."""
        w = None if weights is None else np.asarray(weights, dtype=np.float64)
        if labels is None or not bool((labels < 0).any()):
            return w
        return np.where(labels.numpy() < 0, 0.0, np.ones(len(labels)) if w is None else w)

    def _zoom_ok(self, tgt, attrs, is_boxes, labels=None, hw=None):
        """Per instance of a photo of ``hw`` px (None: the masks'), may the close-up focus on it (``zoom_ok``); None when the
        zoom is off or has no candidate."""
        c = self.cfg
        if c.zoom_prob <= 0 or tgt.shape[0] == 0:
            return None
        ok = torch.ones(tgt.shape[0], dtype=torch.bool) if labels is None else labels >= 0
        if c.zoom_attr is not None:
            v = (attrs or {}).get(c.zoom_attr)
            if v is None:
                return None
            ok = ok & (~torch.isnan(v) if v.is_floating_point() else v >= 0)
        if c.zoom_small_px > 0:  # small instances only: area at the whole-image view under zoom_small_px^2
            H, W = hw or tgt.shape[-2:]
            fit = min(self.imgsz / H, self.imgsz / W)
            area = (_box_area(tgt) if is_boxes else _pixels(tgt)) * fit * fit
            ok = ok & (area > 0) & (area < c.zoom_small_px ** 2)
        return ok if bool(ok.any()) else None

    def _geometry(self, img, tgt, out_hw, weights, is_boxes, *, with_focus=True, zoom_ok=None):
        """Flip/turn, source optics, LSJ (or a close-up), window choice, rotate/shear/perspective + crop. Returns
        (img [0,1], tgt, info)."""
        img, tgt, hw, fwd, info = self._place(img, tgt, out_hw, weights, is_boxes, with_focus=with_focus, zoom_ok=zoom_ok)
        out_img, out_tgt, visible = self._crop(img, tgt, is_boxes, hw, out_hw, info["origin"], fwd)
        return out_img, out_tgt, {**info, "visible": visible}

    def _place(self, img, tgt, out_hw, weights, is_boxes, *, with_focus=True, zoom_ok=None):
        """Every draw of :meth:`_geometry`, before the crop: ``(img, tgt, hw, fwd, info)``, the photo and its target as
        :meth:`_crop` takes them, the resized frame ``hw``, the warp (None: none) and what was drawn."""
        c = self.cfg
        S = self.imgsz
        Ho, Wo = out_hw
        img, tgt, mirrored, mask_flips = self._orient(img, tgt, is_boxes)
        H, W = img.shape[-2:]
        n = tgt.shape[0]

        # camera effects, in source pixels: the JPEG recompression at the source resolution; the blur after a shrink
        # (the same image, far cheaper), else at the source: before the JPEG (a camera compresses what its optics blur)
        # or the resize
        blur = _uniform(c.blur_sigma) if _coin(c.blur_prob) else 0.0
        blur = blur if blur >= 0.25 else 0.0  # a sampled Gaussian of less is the identity: no blur, as ever
        if _coin(c.jpeg_prob):
            if blur:
                img, blur = _blur_u8(img, _gauss_taps(blur)), 0.0
            img = _jpeg_u8(img, int(round(_uniform(c.jpeg_quality))))

        # focus instance (instance-aware crop, or a close-up of one) and the scale it implies
        focus, zoom = None, False
        if with_focus and zoom_ok is not None and _coin(c.zoom_prob):
            ok = zoom_ok.numpy().astype(np.float64)
            focus = self._pick_focus(n, ok * weights if weights is not None and len(weights) == n else ok)
            zoom = bool(ok[focus])  # False only when the weights of every candidate are 0 (then it is a plain focus)
        elif with_focus and n > 0 and (c.instance_crop_prob > 0 or c.instance_crop_empty_prob > 0):
            u = _rand()
            if u < c.instance_crop_prob:
                focus = self._pick_focus(n, weights)
        s = _uniform(c.zoom_scale) if zoom else _uniform((c.min_scale, c.max_scale))
        fit = min(S / H, S / W)
        if focus is not None and not zoom and c.instance_crop_visibility_px > 0:  # of a box: its short side
            w0 = float((tgt[focus, 2:] - tgt[focus, :2]).amin()) if is_boxes else self._band_width(tgt[focus])
            if w0 > 0:
                s = min(max(s, c.instance_crop_visibility_px / (w0 * fit)), c.max_scale * 1.5)
        r = fit * s
        Hs, Ws = max(1, round(H * r)), max(1, round(W * r))  # as inference letterboxes (int() gave 643 for 644)
        if blur and Hs * Ws >= H * W:  # no shrink: the source is the smaller image, blurred as ever
            img, blur = _blur_u8(img, _gauss_taps(blur)), 0.0
        # an enlargement (a close-up) resizes nothing: the crop samples the photo's own pixels, in the window only
        # ("nearest" masks keep their resize)
        enlarged = not is_boxes and Hs * Ws > H * W and c.mask_resize == "area"
        if (Hs, Ws) != (H, W) and not enlarged:
            img = TF.resize(img, [Hs, Ws], antialias=True)
        if blur * r >= _MIN_BLUR_PX:  # a shrink: the source's blur of `blur` px as it is in the shrunk photo
            img = _blur_u8(img, _resized_blur_taps(blur * r))
        if enlarged:
            tgt = tgt.flip(mask_flips) if mask_flips else tgt
        else:
            tgt = self._resize_target(tgt, is_boxes, (H, W), (Hs, Ws), mask_flips)

        # window origin
        mode = "random"
        if focus is not None:
            ext = seen = self._extents(tgt, is_boxes, focus)
            if ext is None:
                ext = (Ws // 2, Hs // 2, Ws // 2 + 1, Hs // 2 + 1)
            elif enlarged:  # from the photo's pixels to the resized frame
                fx, fy = Ws / W, Hs / H
                ext = seen = (math.floor(ext[0] * fx), math.floor(ext[1] * fy), math.ceil(ext[2] * fx), math.ceil(ext[3] * fy))
            x0 = _origin_axis(ext[0], ext[2], Ws, Wo)
            y0 = _origin_axis(ext[1], ext[3], Hs, Ho)
            mode = "zoom" if zoom else "focus"
        elif n > 0 and c.instance_crop_empty_prob > 0 and _coin(c.instance_crop_empty_prob):
            found = self._empty_window(tgt, is_boxes, (Hs, Ws), (Ho, Wo))
            if found is not None:
                y0, x0 = found
                mode = "empty"
            else:
                y0, x0 = _random_origin(Hs, Ho), _random_origin(Ws, Wo)
        elif self.place == "corner":
            y0, x0 = 0, 0
        else:
            y0, x0 = _random_origin(Hs, Ho), _random_origin(Ws, Wo)

        # warp (rotate / shear / perspective); the focus instance must stay in view when it fits
        fwd = None
        for _ in range(6 if focus is not None else 1):
            cand = self._sample_warp((Ho, Wo), (x0 + Wo / 2.0, y0 + Ho / 2.0))
            if cand is None:
                break
            if focus is None or self._focus_visible(cand, seen, (Ho, Wo)):
                fwd = cand
                break
        info = {"scale": s, "eff_scale": r, "mode": mode, "focus": focus, "warp": fwd is not None, "origin": (y0, x0),
                "flipped": torch.full((n,), mirrored, dtype=torch.bool)}
        return img, tgt, (Hs, Ws), fwd, info

    def _pick_focus(self, n, weights) -> int:
        if weights is None or len(weights) != n or float(np.sum(weights)) <= 0:
            return _randint(0, n - 1)
        p = np.asarray(weights, dtype=np.float64)
        cdf = np.cumsum(p / p.sum())
        return int(min(np.searchsorted(cdf, _rand()), n - 1))

    def _empty_window(self, tgt, is_boxes, hw, out_hw):
        Hs, Ws = hw
        Ho, Wo = out_hw
        occ = self._occupied(tgt, is_boxes, (Hs, Ws))
        for _ in range(30):
            y0, x0 = _random_origin(Hs, Ho), _random_origin(Ws, Wo)
            ya, xa = max(y0, 0), max(x0, 0)
            if not bool(occ[ya:max(y0 + Ho, 0), xa:max(x0 + Wo, 0)].any()):
                return y0, x0
        return None

    @staticmethod
    def _occupied(tgt, is_boxes, hw) -> torch.Tensor:
        """Bool (H, W) union of the instances (mask > 0.05, or filled boxes)."""
        H, W = int(hw[0]), int(hw[1])
        if tgt.shape[0] == 0:
            return torch.zeros(H, W, dtype=torch.bool)
        if not is_boxes:
            return tgt.amax(0) > 0.05
        occ = torch.zeros(H, W, dtype=torch.bool)
        for x0, y0, x1, y1 in tgt.tolist():
            occ[max(int(y0), 0):max(int(math.ceil(y1)), 0), max(int(x0), 0):max(int(math.ceil(x1)), 0)] = True
        return occ

    def _sample_warp(self, out_hw, center_src):
        """Forward homography (resized-image px -> output px) for this draw, or None when no warp fires."""
        c = self.cfg
        Ho, Wo = out_hw
        rot = _uniform((-c.rotate_deg, c.rotate_deg)) if _coin(c.rotate_prob) else 0.0
        shx = _uniform((-c.shear_deg, c.shear_deg)) if _coin(c.shear_prob) else 0.0
        shy = _uniform((-c.shear_deg, c.shear_deg)) if shx != 0.0 else 0.0
        persp = _coin(c.perspective_prob) and c.perspective_scale > 0
        if rot == 0.0 and shx == 0.0 and shy == 0.0 and not persp:
            return None
        cx, cy = center_src
        m = _translate(Wo / 2.0, Ho / 2.0) @ _affine(rot, shx, shy) @ _translate(-cx, -cy)
        if persp:
            d = c.perspective_scale
            dx, dy = d * Wo / 2.0, d * Ho / 2.0
            start = np.array([[0, 0], [Wo, 0], [Wo, Ho], [0, Ho]], dtype=np.float64)
            end = start + np.array(
                [[_rand() * dx, _rand() * dy], [-_rand() * dx, _rand() * dy], [-_rand() * dx, -_rand() * dy], [_rand() * dx, -_rand() * dy]]
            )
            m = _homography(start, end) @ m
        return m

    @staticmethod
    def _focus_visible(fwd, ext, out_hw) -> bool:
        """Does the focus instance (its extents ``ext`` in the resized frame; None: it vanished) stay inside the window
        after the warp ``fwd``?"""
        if ext is None:
            return True
        Ho, Wo = out_hw
        if ext[2] - ext[0] > Wo or ext[3] - ext[1] > Ho:  # cannot fit anyway: do not insist
            return True
        pts = _apply_h(fwd, np.array([[ext[0], ext[1]], [ext[2], ext[1]], [ext[2], ext[3]], [ext[0], ext[3]]], dtype=np.float64))
        return bool((pts[:, 0] >= 0).all() and (pts[:, 1] >= 0).all() and (pts[:, 0] <= Wo).all() and (pts[:, 1] <= Ho).all())

    def _crop(self, img, tgt, is_boxes, hw, out_hw, origin, fwd):
        """Crop (and warp) image + target to ``out_hw``. ``hw`` is the resized frame ``origin`` and ``fwd`` are in; the
        image and the masks may still be the photo's own size (an enlargement), and are then sampled once, straight
        into the window. Returns float image in [0, 1], the target and the fraction of each instance still in view
        (mask mass, or box area)."""
        Hs, Ws = hw
        Ho, Wo = out_hw
        y0, x0 = origin
        H, W = img.shape[-2:]
        mean = self._mean
        imgf = img.to(torch.float32) / 255.0
        if fwd is None and (H, W) == (Hs, Ws):  # pure crop / pad: exact, no resampling
            out = mean.expand(3, Ho, Wo).clone()
            ya, xa = max(y0, 0), max(x0, 0)
            yb, xb = min(y0 + Ho, Hs), min(x0 + Wo, Ws)
            if yb > ya and xb > xa:
                out[:, ya - y0:yb - y0, xa - x0:xb - x0] = imgf[:, ya:yb, xa:xb]
            if is_boxes:
                b = tgt - torch.tensor([x0, y0, x0, y0], dtype=tgt.dtype)
                whole = _box_area(b)
                b[:, [0, 2]] = b[:, [0, 2]].clamp(0, Wo)
                b[:, [1, 3]] = b[:, [1, 3]].clamp(0, Ho)
                return out, b, _fraction(_box_area(b), whole)
            m = torch.zeros(tgt.shape[0], Ho, Wo, dtype=torch.float32)
            if yb > ya and xb > xa and tgt.shape[0]:
                m[:, ya - y0:yb - y0, xa - x0:xb - x0] = tgt[:, ya:yb, xa:xb]
            return out, m, _fraction(_mass(m), _mass(tgt))

        frame_fwd = fwd if fwd is not None else _translate(-x0, -y0)  # resized frame -> output px
        px_fwd = frame_fwd @ np.diag([Ws / W, Hs / H, 1.0])  # image px -> output px
        gx, gy = _map_pixels(np.linalg.inv(px_fwd), range(Wo), range(Ho))
        grid = torch.from_numpy(np.stack([2.0 * gx / W - 1.0, 2.0 * gy / H - 1.0], -1)).to(torch.float32)
        out = F.grid_sample((imgf - mean)[None], grid[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0] + mean
        out = out.clamp_(0.0, 1.0)
        if is_boxes:
            # what turns is the object, not its box, whose corners it seldom fills: a rounded shape that touches the
            # four sides (_ROUNDED) gives a closer box than the hull of the turned one
            b = tgt.numpy().astype(np.float64).reshape(-1, 4)
            corners = (b[:, None, :2] + b[:, None, 2:]) / 2 + _ROUNDED[None] * (b[:, None, 2:] - b[:, None, :2]) / 2
            res = np.zeros((len(corners), 4), dtype=np.float32)
            whole = np.zeros((len(corners), 4), dtype=np.float32)
            for k, outline in enumerate(corners):
                q = _apply_h(frame_fwd, outline)
                res[k] = _clipped_aabb(q, Wo, Ho)
                whole[k] = (*q.min(0), *q.max(0))
            res = torch.from_numpy(res)
            # the ratio of the axis-aligned boxes' areas: exact for a crop, approximate under rotation / shear
            return out, res, _fraction(_box_area(res), _box_area(torch.from_numpy(whole)))
        return (out, *_warp_masks(tgt, grid, px_fwd))

    # ------------------------------------------------------------------------------------------------ image-only finish

    def _finalize(self, img: torch.Tensor, occupied: Callable[[], torch.Tensor] | None) -> torch.Tensor:
        """Colour / sensor ops on the float crop, then ImageNet normalisation. ``occupied()``: where the instances are,
        which the erasing leaves alone (made only when it fires)."""
        c = self.cfg
        if self._cj is not None and _coin(c.color_jitter_prob):
            img = self._cj(img).clamp_(0.0, 1.0)
        if _coin(c.gamma_prob):
            img = img.clamp(0.0, 1.0) ** _uniform(c.gamma_range)
        if _coin(c.grayscale_prob):
            img = TF.rgb_to_grayscale(img, num_output_channels=3).contiguous()
        if _coin(c.noise_prob):
            img = (img + torch.randn_like(img) * _uniform(c.noise_std)).clamp_(0.0, 1.0)
        if _coin(c.glare_prob):
            img = _glare(img, c.glare_strength)
        if _coin(c.erasing_prob):
            img = _erase(img, occupied() if occupied is not None else None, c.erasing_scale)
        return (img - self._mean) / self._std

    # ------------------------------------------------------------------------------------------------ multi-image ops

    def _raw(self, sampler):
        s = sampler()
        target = _as_tensor(s["target"])
        return (_as_tensor(s["image"]), target if target.dim() == 2 else _as_mask(target), s["labels"], s["attrs"],
                self._instance_weights(s.get("weights"), s["labels"]))

    def _mosaic(self, img, tgt, labels, attrs, weights, sampler, out_hw):
        """2x2 mosaic: the current sample + 3 others, each an independently augmented half-size crop."""
        H, W = out_hw
        hs, ws = (H // 2, H - H // 2), (W // 2, W - W // 2)
        samples = [(img, tgt, labels, attrs, weights)] + [self._raw(sampler) for _ in range(3)]
        order = torch.randperm(4).tolist()
        canvas = self._mean.expand(3, H, W).clone()
        masks, labs, atts, sigs = [], [], [], []
        for k, cell in enumerate(order):
            ri, ci = divmod(cell, 2)
            im_k, t_k, l_k, a_k, w_k = samples[k]
            Ho, Wo = hs[ri], ws[ci]
            boxes = t_k.dim() == 2
            out_i, out_m, info = self._geometry(im_k, t_k, (Ho, Wo), w_k, boxes, with_focus=self._any(l_k))
            y_off, x_off = ri * hs[0], ci * ws[0]
            canvas[:, y_off:y_off + Ho, x_off:x_off + Wo] = out_i
            if boxes:
                masks.append(out_m + out_m.new_tensor([x_off, y_off, x_off, y_off]))
            else:
                full = torch.zeros(out_m.shape[0], H, W)
                full[:, y_off:y_off + Ho, x_off:x_off + Wo] = out_m
                masks.append(full)
            labs.append(l_k)
            atts.append(a_k)
            sigs.append(info)
        attrs_o = {k: torch.cat([a[k] for a in atts], 0) for k in atts[0]}
        return canvas, torch.cat(masks, 0), torch.cat(labs, 0), attrs_o, _cat_signals(sigs)

    def _mixup(self, img_f, tgt, labels, attrs, signals, sampler):
        """Blend with a second augmented sample (lambda ~ Beta(a, a)); the instances of both are kept."""
        im2, t2, l2, a2, w2 = self._raw(sampler)
        o2, m2, info = self._geometry(im2, t2, img_f.shape[-2:], w2, t2.dim() == 2, with_focus=self._any(l2))
        lam = float(torch.distributions.Beta(self.cfg.mixup_alpha, self.cfg.mixup_alpha).sample())
        attrs_o = {k: torch.cat([attrs[k], a2[k]], 0) for k in attrs}
        return lam * img_f + (1.0 - lam) * o2, torch.cat([tgt, m2], 0), torch.cat([labels, l2], 0), attrs_o, _cat_signals([signals, info])

    def _copy_paste(self, img_f, tgt, labels, attrs, signals, sampler):
        """Paste up to ``copy_paste_max`` instances (their pixels, feathered) from another sample; they occlude existing masks.
        Of boxes, all that is in them."""
        c = self.cfg
        im2, t2, l2, a2, w2 = self._raw(sampler)
        o2, m2, info = self._geometry(im2, t2, img_f.shape[-2:], w2, t2.dim() == 2, with_focus=self._any(l2))
        boxes, boxes2 = (tgt, m2) if t2.dim() == 2 else (None, None)
        if boxes is not None:
            tgt, m2 = box_masks(boxes, img_f.shape[-2:]), box_masks(boxes2, img_f.shape[-2:])
        mass = m2.flatten(1).sum(1)
        cand = [i for i in range(m2.shape[0]) if float(mass[i]) >= max(c.min_mask_mass, 1.0) and l2[i] >= 0]
        if not cand:
            return img_f, tgt if boxes is None else boxes, labels, attrs, signals
        perm = torch.randperm(len(cand)).tolist()
        pick = [cand[i] for i in perm[: _randint(1, min(c.copy_paste_max, len(cand)))]]
        sel = m2[pick]
        union = sel.amax(0, keepdim=True)  # (1, H, W)
        alpha = union
        if c.copy_paste_context_px > 0:  # feather: grow by the context, then blur so the seam is soft
            k = 2 * int(math.ceil(c.copy_paste_context_px)) + 1
            alpha = F.max_pool2d(union[None], k, 1, k // 2)[0]
            alpha = TF.gaussian_blur(alpha, kernel_size=[k, k], sigma=[max(c.copy_paste_context_px / 2.0, 0.3)] * 2).clamp_(0, 1)
            alpha = torch.maximum(alpha, union)
        img_f = img_f * (1.0 - alpha) + o2 * alpha
        occluded = tgt * (1.0 - union)  # occlusion: pasted pixels replace the old instances there
        signals = {**signals, "visible": signals["visible"] * _fraction(_mass(occluded), _mass(tgt))}
        if boxes is not None:
            occluded, sel = boxes_left(boxes, tgt, occluded), boxes2[pick]
        return (
            img_f,
            torch.cat([occluded, sel], 0),
            torch.cat([labels, l2[pick]], 0),
            {k: torch.cat([attrs[k], a2[k][pick]], 0) for k in attrs},
            _cat_signals([signals, {k: info[k][pick] for k in _SIGNALS}]),
        )


def build_train_transform(
    imgsz: int,
    *,
    flip_prob: float | None = None,
    min_scale: float | None = None,
    max_scale: float | None = None,
    color_jitter: bool | None = None,
    aug: AugConfig | Mapping[str, Any] | None = None,
) -> TrainAugment:
    """Training transform. ``aug`` is an :class:`AugConfig` (or mapping / ``None`` for the defaults); the explicit
    keywords override it when not ``None`` (``color_jitter=False`` disables colour jitter).

    The returned :class:`TrainAugment` is callable as ``tf(image, target) -> (image, target)``: ``image`` uint8
    ``(3, H, W)``, ``target`` instance masks ``(N, H, W)`` or ``tv_tensors.BoundingBoxes``; the output image is a
    normalised ``float32`` ``(3, imgsz, imgsz)`` tensor and the masks are ``float32`` ``(N, imgsz, imgsz)`` in
    [0, 1] (soft; see the module docstring). Instances that were cropped away have an all-zero mask: the dataset drops
    them.
    """
    cfg = AugConfig.resolve(aug, flip_prob=flip_prob, min_scale=min_scale, max_scale=max_scale)
    if color_jitter is False:
        cfg = replace(cfg, color_jitter_prob=0.0)
    return TrainAugment(imgsz, cfg)


def letterbox_size(h: int, w: int, imgsz: int) -> tuple[int, int]:
    """Content ``(height, width)`` after an aspect-preserving resize of the long side to ``imgsz``."""
    scale = imgsz / max(h, w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def _eval_normalize():
    return v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=_MEAN, std=_STD)])


def letterbox_target(target, hw: tuple[int, int], imgsz: int):
    """The masks ``(N, H, W)`` or boxes (tv_tensors) of an ``hw`` photo, in its letterboxed ``imgsz`` square."""
    nh, nw = letterbox_size(*hw, imgsz)
    return TF.pad(TF.resize(target, [nh, nw]), [0, 0, imgsz - nw, imgsz - nh], fill=0)  # nearest for masks


def _eval_letterbox(img, masks, *, imgsz: int, norm):
    # img: uint8 Image (C, H, W); masks: uint8 Mask (N, H, W) — pad bottom/right.
    h, w = img.shape[-2], img.shape[-1]
    nh, nw = letterbox_size(h, w, imgsz)
    img = TF.resize(img, [nh, nw], antialias=True)
    img = TF.pad(img, [0, 0, imgsz - nw, imgsz - nh], fill=_PAD_RGB)  # left, top, right, bottom
    return norm(img, letterbox_target(masks, (h, w), imgsz))


def _eval_stretch(img, masks, *, resize, norm):
    return norm(*resize(img, masks))


def build_val_transform(imgsz: int, *, letterbox: bool = True):
    """Deterministic eval transform (no augmentation), as a ``(image, masks) -> (image, masks)`` callable.

    With ``letterbox=True`` the image is resized aspect-preserving (long side to
    ``imgsz``) and padded bottom/right to a square — masks resized/padded to match.
    With ``letterbox=False`` it falls back to the legacy square stretch-resize.

    Picklable: every dataset keeps one, and where data workers are spawned, not forked (macOS, Windows, Python 3.14 on
    Linux), the dataset is pickled to them.
    """
    if not letterbox:
        return partial(_eval_stretch, resize=v2.Resize(size=(imgsz, imgsz), antialias=True), norm=_eval_normalize())
    return partial(_eval_letterbox, imgsz=imgsz, norm=_eval_normalize())
