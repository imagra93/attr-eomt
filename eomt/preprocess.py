"""Preprocessing helpers for EoMT.

EoMT / DINOv2 expect a square, ImageNet-normalized RGB tensor. Two modes:

* **letterbox** (default): resize the long side to ``input_size`` preserving
  aspect ratio, then pad bottom/right to a square — object shapes are undistorted.
* **stretch**: resize straight to a square (DETR-style, legacy) — faster but
  distorts aspect ratio.

Both return ``(chw_float32, meta)`` where ``meta`` records what postprocessing
needs to map masks back to the original image (see :func:`make_preprocess_meta`).
"""

from __future__ import annotations

import functools
import math

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
#: Fixed-point precision of PIL's 8-bit resampling (Pillow's Resample.c).
_PIL_PRECISION_BITS = 32 - 8 - 2


def open_image(path, record_size: tuple[int, int] | None = None):
    """An image file as an RGB PIL image.

    Without ``record_size`` (inference) the photo is turned upright as a viewer shows it (its EXIF orientation applied):
    a phone photo stored sideways is predicted, and its masks returned, the way the user sees it. With ``record_size``
    (a dataset image record's ``(width, height)``), the stored pixels are kept, as the annotations of most datasets
    were made on them, unless the record proves the annotations were made on the upright photo (the orientation swaps
    the axes and the record is portrait where the stored pixels are landscape, or the reverse).
    """
    from PIL import Image, ImageOps

    img = Image.open(path)
    orientation = img.getexif().get(0x0112, 1)  # read from the header, nothing decoded yet
    if record_size is None:
        turn = orientation != 1
    else:
        (w, h), (rw, rh) = img.size, (int(record_size[0]), int(record_size[1]))
        turn = rw != rh and w != h and (rw > rh) != (w > h) and orientation in (5, 6, 7, 8)  # annotated upright
    if turn:
        img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        return img.convert("RGB")
    img.load()  # decoded once, no copy (exif_transpose and convert copy the photo even when they change nothing)
    return img


#: The chroma subsamplings whose torchvision decoding is checked to give PIL's pixels (each layer's ``(h, v)``
#: sampling): 4:4:4, 4:2:2, 4:2:0. Rarer layouts (4:4:0, 4:1:1) are left to PIL: the two may link different
#: libjpeg-turbo versions (here 2.1.5 and torchvision's own 2.0.0), whose chroma upsampling may differ there.
_SAME_SAMPLINGS = {((1, 1), (1, 1), (1, 1)), ((2, 1), (1, 1), (1, 1)), ((2, 2), (1, 1), (1, 1))}
#: PNG chunks that may carry an EXIF orientation (eXIf; text holding raw EXIF or XMP).
_PNG_META = {b"eXIf", b"tEXt", b"zTXt", b"iTXt"}


def _png_meta_after_pixels(data) -> bool:
    """Whether a PNG file's bytes hold a chunk that may carry EXIF after its first pixel chunk (PIL reads those only
    once it has decoded the photo)."""
    import struct

    pos, pixels = 8, False
    while pos + 8 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, pos)
        if kind == b"IEND":
            return False
        pixels |= kind == b"IDAT"
        if pixels and kind in _PNG_META:
            return True
        pos += 12 + length
    return False


def decode_image(path):
    """``(stored (3, H, W) uint8 tensor, EXIF orientation)`` of an image file, decoded by torchvision on the CPU, where
    its pixels are PIL's (8-bit RGB / grey JPEG of a 4:4:4, 4:2:2 or 4:2:0 layout, MPO; 8-bit RGB / grey PNG without
    transparency), else ``None``. :func:`orient` turns the pixels upright: together, :func:`open_image`'s photo
    without a PIL image (whose copy to an array costs as much again as the decoding)."""
    import torch
    from PIL import Image
    from torchvision.io import ImageReadMode, decode_jpeg, decode_png, read_file

    with Image.open(path) as img:  # the header only
        fmt, mode, info = img.format, img.mode, img.info
        if fmt in ("JPEG", "MPO"):
            sampling = tuple(tuple(layer[1:3]) for layer in getattr(img, "layer", ()))
            if not (mode == "L" or mode == "RGB" and sampling in _SAME_SAMPLINGS):
                return None
            data, decode = read_file(str(path)), decode_jpeg
        elif fmt == "PNG" and mode in ("RGB", "L") and "transparency" not in info and \
                not getattr(img, "is_animated", False):
            data, decode = read_file(str(path)), decode_png
            if int(data[24]) != 8:  # the bit depth: PIL keeps the high byte of 16-bit samples
                return None
        else:
            return None
        if fmt == "PNG" and "exif" not in info:  # PIL's getexif would decode the photo to look past the pixels
            if "Raw profile type exif" in info or "XML:com.adobe.xmp" in info or _png_meta_after_pixels(data.numpy()):
                return None
            orientation = 1
        else:
            orientation = img.getexif().get(0x0112, 1)  # as open_image reads it: from the header
    try:
        x = decode(data, mode=ImageReadMode.RGB)
    except RuntimeError:  # a file torchvision cannot decode
        return None
    return (x, orientation) if x.dtype == torch.uint8 and x.shape[0] == 3 else None


def orient(x, orientation: int):
    """A ``(C, H, W)`` image tensor turned as PIL's ``ImageOps.exif_transpose`` turns a photo of that EXIF
    ``orientation`` (any other value: unchanged), on its device; a view where only the axes swap (5), else a copy."""
    swap, flips = _ORIENTATIONS.get(orientation, (False, ()))
    x = x.transpose(1, 2) if swap else x
    return x.flip(flips) if flips else x


#: EXIF orientation -> (whether the axes swap, the axes then flipped): exif_transpose's FLIP_LEFT_RIGHT, ROTATE_180,
#: FLIP_TOP_BOTTOM, TRANSPOSE, ROTATE_270, TRANSVERSE, ROTATE_90.
_ORIENTATIONS = {2: (False, (2,)), 3: (False, (1, 2)), 4: (False, (1,)), 5: (True, ()), 6: (True, (2,)),
                 7: (True, (1, 2)), 8: (True, (1,))}


def read_image(path, device="cpu"):
    """An image file as an upright RGB ``(3, H, W)`` uint8 tensor on ``device``: the pixels of :func:`open_image`,
    decoded by torchvision where they are PIL's (:func:`decode_image`, turned upright on ``device``), else by PIL."""
    import torch

    decoded = decode_image(path)
    if decoded is None:
        return torch.from_numpy(np.array(open_image(path))).permute(2, 0, 1).to(device)  # np.asarray's is read-only
    x, orientation = decoded
    return orient(x.to(device), orientation)


def make_preprocess_meta(letterbox: bool, content_hw: tuple[int, int], input_size: int) -> dict:
    """Pack the info postprocessing needs to invert preprocessing.

    ``content_hw`` is the ``(height, width)`` the real image occupies inside the
    square canvas (equal to ``(input_size, input_size)`` for stretch).
    """
    return {"letterbox": bool(letterbox), "content_hw": tuple(content_hw), "input_size": int(input_size)}


#: The short sides of a rectangular input, as shares of its long one, before the square: 16:9 and 4:3 photos.
RECT_SHARES = (9 / 16, 3 / 4)


def rect_canvas(h: int, w: int, imgsz: int, patch: int = 14) -> tuple[int, int]:
    """The ``(height, width)`` of the rectangular input of an ``h`` x ``w`` photo: ``imgsz`` along its long side and,
    along the other, the first of 9/16, 3/4 and 1 of it (in steps of two patches, which every level of the pyramid
    divides) that the letterboxed photo fits in. Few shapes on purpose: a training batch takes photos of one shape, and
    each shape is compiled once."""
    need, step = max(1, round(min(h, w) * imgsz / max(h, w))), 2 * patch
    sides = (min(imgsz, math.ceil(imgsz * share / step - 1e-6) * step) for share in RECT_SHARES)
    short = next((side for side in sides if side >= need), imgsz)
    return (short, imgsz) if h < w else (imgsz, short)


def photo_canvases(metas: list[dict | None], model) -> list[tuple[int, int]] | None:
    """Each photo's own input (:func:`rect_canvas`) within its letterboxed square, for a model trained on rectangular
    inputs (``model.rect``); ``None`` for any other model, a wrapper that does not say, or without a letterbox."""
    if not getattr(model, "rect", False) or not all(m and m.get("letterbox") for m in metas):
        return None
    return [rect_canvas(*m["content_hw"], m["input_size"], model.patch_size) for m in metas]


def rect_inputs(x, metas: list[dict | None], model) -> list[tuple[list[int], torch.Tensor, list[dict | None]]]:
    """The batch ``x`` ``(B, 3, S, S)`` of letterboxed photos as ``(indices, inputs, metas)`` groups of one input shape:
    for a model trained on rectangular inputs (``model.rect``), each photo on its own canvas (:func:`rect_canvas`),
    without the padding it leaves in the square: a photo's result does not depend on the photos beside it. The canvas
    goes in the photo's meta (``canvas_hw``) for postprocessing. A patch keeps its place and its position embedding
    (:meth:`eomt.model.Embeddings.positions`). With TensorRT engines, a photo goes in the smallest input of theirs that
    holds it. For any other model, a wrapper that does not say, or without a letterbox: the batch as it is."""
    own = photo_canvases(metas, model)
    if own is None:
        return [(list(range(len(metas))), x, metas)]
    groups: dict[tuple[int, int], list[int]] = {}
    engines = getattr(model, "_engine_canvases", ())
    for i, (m, canvas) in enumerate(zip(metas, own)):
        (h, w), side = m["content_hw"], m["input_size"]
        hold = [c for c in engines if c[0] >= h and c[1] >= w and max(c) == side]
        groups.setdefault(min(hold, key=math.prod) if hold else canvas, []).append(i)
    return [(idx, (x if len(groups) == 1 else x[idx])[..., :h, :w], [{**metas[i], "canvas_hw": (h, w)} for i in idx])
            for (h, w), idx in groups.items()]


def preprocess_numpy(
    img_rgb_hwc: np.ndarray,
    input_size: int,
    *,
    letterbox: bool = True,
    mean=None,
    std=None,
):
    """Resize an RGB HWC uint8 image (or a PIL image, resized as it is: no copy to an array and back) to
    ``(C, input_size, input_size)``, normalized.

    ``mean`` / ``std`` default to :data:`IMAGENET_MEAN` / :data:`IMAGENET_STD`; pass
    a model's stored ``pixel_mean`` / ``pixel_std`` to reproduce its exact training
    normalization. Returns ``(chw_float32, meta)``; ``meta`` is from
    :func:`make_preprocess_meta`. The padded border (letterbox) is filled with 0 in
    normalized space, i.e. the mean colour.
    """
    from PIL import Image

    mean = IMAGENET_MEAN if mean is None else np.asarray(mean, dtype=np.float32)
    std = IMAGENET_STD if std is None else np.asarray(std, dtype=np.float32)

    if isinstance(img_rgb_hwc, Image.Image):
        pil = img_rgb_hwc if img_rgb_hwc.mode == "RGB" else img_rgb_hwc.convert("RGB")
    else:
        pil = Image.fromarray(img_rgb_hwc)
    w, h = pil.size
    if not letterbox:
        img = pil.resize((input_size, input_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - mean) / std
        chw = np.ascontiguousarray(arr.transpose(2, 0, 1))
        return chw, make_preprocess_meta(False, (input_size, input_size), input_size)

    scale = input_size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    img = pil.resize((nw, nh), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std  # (nh, nw, 3)
    canvas = np.zeros((input_size, input_size, 3), dtype=np.float32)  # 0 == mean post-normalize
    canvas[:nh, :nw] = arr
    chw = np.ascontiguousarray(canvas.transpose(2, 0, 1))
    return chw, make_preprocess_meta(True, (nh, nw), input_size)


@functools.lru_cache(maxsize=64)
def _pil_bilinear_taps(in_size: int, out_size: int) -> tuple[np.ndarray, np.ndarray]:
    """PIL's fixed-point bilinear coefficients for resizing ``in_size`` px to ``out_size``.

    Mirrors ``precompute_coeffs`` and ``normalize_coeffs_8bpc`` of Pillow's Resample.c. Returns the input index and
    the integer weight of every tap, both ``(out_size, taps)``; padding taps have weight 0.
    """
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = filterscale  # the bilinear filter's support is 1
    center = (np.arange(out_size) + 0.5) * scale
    xmin = np.maximum((center - support + 0.5).astype(np.int64), 0)  # C's (int) truncation
    xmax = np.minimum((center + support + 0.5).astype(np.int64), in_size)
    x = xmin[:, None] + np.arange(int(np.ceil(support)) * 2 + 1)
    w = np.maximum(1.0 - np.abs((x - center[:, None] + 0.5) * (1.0 / filterscale)), 0.0) * (x < xmax[:, None])
    total = np.cumsum(w, axis=1)[:, -1:]  # summed in order, as PIL does
    w = np.divide(w, total, out=np.zeros_like(w), where=total != 0)
    return np.minimum(x, in_size - 1), np.floor(0.5 + w * (1 << _PIL_PRECISION_BITS)).astype(np.int32)


def _pil_major() -> int:
    import PIL

    try:
        return int(PIL.__version__.split(".")[0])
    except (AttributeError, ValueError):
        return 0


#: The installed Pillow's major version: its resize's pass order depends on it (:func:`_pil_vertical_first`).
_PIL_MAJOR = _pil_major()


def _pil_vertical_first(h: int, w: int, nh: int, nw: int, pil_major: int | None = None) -> bool:
    """Whether PIL resizes ``(h, w)`` to ``(nh, nw)`` with its vertical pass first. From Pillow 13 it does when the
    height shrinks by more than twice as many pixels as the width (``ImagingResampleInner``); before, never. The order
    changes the rounding between the passes, so :func:`_pil_resize` follows the installed Pillow's."""
    major = _PIL_MAJOR if pil_major is None else pil_major
    return major >= 13 and h - nh > 0 and h - nh > 2 * (w - nw)


def _pil_pass(x, n: int, axis: int):
    """One pass of PIL's fixed-point bilinear resize along ``axis`` (1: rows, 2: columns) of a ``(C, H, W)`` image, to
    ``n`` px, rounded to uint8 values (in int32: the taps' products promote)."""
    import torch

    idx, k = (torch.from_numpy(a).to(x.device) for a in _pil_bilinear_taps(x.shape[axis], n))
    shape = list(x.shape)
    shape[axis] = n
    acc = torch.full(shape, 1 << (_PIL_PRECISION_BITS - 1), dtype=torch.int32, device=x.device)
    for t in range(k.shape[1]):
        acc += x[:, :, idx[:, t]] * k[:, t] if axis == 2 else x[:, idx[:, t], :] * k[:, t, None]
    return (acc >> _PIL_PRECISION_BITS).clamp_(0, 255)


def _pil_resize(x, nh: int, nw: int):
    """Resize a ``(C, H, W)`` uint8 (or int32) image as the installed PIL's ``Image.resize(..., BILINEAR)`` does an
    8-bit one, bit for bit: a horizontal and a vertical pass, in PIL's order (:func:`_pil_vertical_first`), each
    rounded to uint8."""
    passes = [(nw, 2), (nh, 1)]
    if _pil_vertical_first(x.shape[1], x.shape[2], nh, nw):
        passes.reverse()
    for n, axis in passes:
        if n != x.shape[axis]:
            x = _pil_pass(x, n, axis)
    return x


def preprocess_torch(
    img_rgb_hwc,
    input_size: int,
    *,
    letterbox: bool = True,
    mean=None,
    std=None,
    device="cpu",
):
    """:func:`preprocess_numpy` run with torch on ``device`` (e.g. the model's GPU), with the same result.

    ``img_rgb_hwc``: an RGB ``(H, W, 3)`` uint8 array, or an RGB ``(3, H, W)`` uint8 tensor on any device (e.g.
    :func:`read_image`'s). The resize reproduces PIL's fixed-point bilinear one, so the output equals
    :func:`preprocess_numpy`'s (of the same pixels as an array). Returns ``(chw_float32_tensor, meta)``.
    """
    import torch

    if isinstance(img_rgb_hwc, torch.Tensor):
        h, w = img_rgb_hwc.shape[1:]
        x = img_rgb_hwc.to(device)
    elif torch.device(device).type == "cuda" and img_rgb_hwc.dtype == np.uint8:
        h, w = img_rgb_hwc.shape[:2]
        # uploaded from pinned memory (the caching host allocator's): one copy, as a pageable upload makes anyway, and
        # a read-only array (np.asarray of a PIL image) is fine
        x = torch.empty(img_rgb_hwc.shape, dtype=torch.uint8, pin_memory=True)
        x.numpy()[...] = img_rgb_hwc
        x = x.to(device, non_blocking=True).permute(2, 0, 1)
    else:
        h, w = img_rgb_hwc.shape[:2]
        x = torch.from_numpy(np.ascontiguousarray(img_rgb_hwc)).to(device).permute(2, 0, 1)
    if letterbox:
        scale = input_size / max(h, w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    else:
        nh, nw = input_size, input_size
    # uint8 is gathered as it is (a quarter of int32's traffic, and no full-resolution int32 copy)
    x = x.contiguous() if x.dtype == torch.uint8 else x.to(torch.int32, memory_format=torch.contiguous_format)
    x = _pil_resize(x, nh, nw).float()
    mean = torch.as_tensor(IMAGENET_MEAN if mean is None else mean, dtype=torch.float32, device=device).view(3, 1, 1)
    std = torch.as_tensor(IMAGENET_STD if std is None else std, dtype=torch.float32, device=device).view(3, 1, 1)
    levels = torch.full((3, 1, 1), 255.0, device=device)  # not a scalar, which torch would divide by as x * (1 / 255)
    chw = x.new_zeros((3, input_size, input_size))  # 0 == mean post-normalize
    chw[:, :nh, :nw] = (x / levels - mean) / std
    return chw, make_preprocess_meta(letterbox, (nh, nw), input_size)
