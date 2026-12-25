"""The masks of a video carried along with the picture: :class:`Steady`, what ``Tracker(steady=True)`` uses.

Each frame draws a mask of its own, so that a contour dances on something that did not change; a frame that misses an object
leaves it off for a moment; and between two frames that the model looks at, what it said stays behind. The dense optical flow
from a frame to the next (OpenCV's DIS, about 1.5 ms) says where each pixel was, and with it a mask goes on without the model.

All of it is on the CPU, each mask only where it is: a frame takes a few ms, also while the GPU is busy with the model."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

from ..preprocess import open_image

#: The flow is measured on frames of this many pixels on their longest side, and the masks are carried on frames of so many.
_SIDE, _GRID = 320, 960
#: What the mask (or the box) carried from the frame before weighs against that of the new one: so a part of a mask that only
#: one look sees does not show, and one that only one look misses stays. Two boxes have no such parts: with less than this IoU
#: the new one waits for a second look that says it too.
_WEIGHT, _SAME = 0.7, 0.5
#: The share of a mask whose motion must be sure for it to be carried.
_SURE = 0.9


def _cv2():
    try:
        import cv2
    except ImportError as e:
        raise ImportError('the motion of a video needs OpenCV: pip install "attr-eomt[track]"') from e
    return cv2


class _Patch:
    """A soft mask, only where it is: ``soft`` ``(h, w)`` float32, from the row ``y`` and the column ``x`` of its frame on."""

    __slots__ = ("soft", "y", "x")

    def __init__(self, soft: np.ndarray, y: int, x: int):
        self.soft, self.y, self.x = soft, y, x

    def on(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """The mask in a window of its frame that holds it all."""
        out = np.zeros((y1 - y0, x1 - x0), np.float32)
        out[self.y - y0:self.y - y0 + self.soft.shape[0], self.x - x0:self.x - x0 + self.soft.shape[1]] = self.soft
        return out

    def trim(self) -> _Patch | None:
        """Without the empty rows and columns around it; None if nothing is left."""
        x, y, w, h = _cv2().boundingRect((self.soft > 0.02).astype(np.uint8))
        return _Patch(self.soft[y:y + h, x:x + w], self.y + y, self.x + x) if w else None


class _Motion:
    """How the picture went from a frame to a later one (two gray pictures of ``_SIDE``), of ``hw``."""

    _dis = None

    def __init__(self, before: np.ndarray, after: np.ndarray, hw: tuple[int, int]):
        cv2, self.hw = _cv2(), hw
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.back, self.forth = dis.calc(after, before, None), dis.calc(before, after, None)
        # there and back ends where it began: the motion is sure (out of the picture, one that agrees with none)
        x, y = _mesh(*after.shape)
        there = self.back + cv2.remap(self.forth, x + self.back[..., 0], y + self.back[..., 1], cv2.INTER_LINEAR, borderValue=(1e3, 1e3))
        self.sure = cv2.magnitude(*cv2.split(there)) < 2 + 0.05 * cv2.magnitude(*cv2.split(self.back))
        self._big: dict[tuple[int, int], tuple] = {}  # the same on the grid of the masks
        self._came: torch.Tensor | None = None

    def came(self, device) -> torch.Tensor:
        """``(3, h, w)``: where in the picture before each pixel was, x and y from -1 to 1, and whether that is sure (0 or 1)."""
        if self._came is None or self._came.device != torch.device(device):
            (h, w), (xs, ys) = self.sure.shape, _mesh(*self.sure.shape)
            came = (xs + self.back[..., 0] + 0.5) / w * 2 - 1, (ys + self.back[..., 1] + 0.5) / h * 2 - 1, self.sure.astype(np.float32)
            self._came = torch.from_numpy(np.stack(came)).to(device)
        return self._came

    def all_masks(self, soft: torch.Tensor) -> tuple[torch.Tensor, list[bool]]:
        """Soft masks ``(N, h, w)`` of the picture before, on any grid of it, where they are now, and which are there and sure."""
        came = F.interpolate(self.came(soft.device)[None], soft.shape[-2:], mode="bilinear", align_corners=False)[0]
        soft = F.grid_sample(soft[None], came[None, :2].permute(0, 2, 3, 1), mode="bilinear", align_corners=False)[0]
        here = soft >= 0.5
        n, sure = here.flatten(1).sum(1), (here & (came[2] >= 0.5)).flatten(1).sum(1)
        return soft, ((n > 0) & (sure >= _SURE * n)).tolist()

    def __call__(self, shape, hw: tuple[int, int]):
        """The shape (a :class:`_Patch` on a grid of ``hw``, or a box in pixels of a frame of ``hw``), where it is now; None if
        it left, or if the motion of a part of it is not sure: the next look says where it is."""
        return self._mask(shape, hw) if isinstance(shape, _Patch) else self._box(shape, hw)

    def _mask(self, p: _Patch, hw: tuple[int, int]) -> _Patch | None:
        cv2, (h, w), (sh, sw) = _cv2(), hw, self.sure.shape
        if hw not in self._big:
            self._big[hw] = (cv2.resize(self.back, (w, h), interpolation=cv2.INTER_LINEAR),
                             cv2.resize(self.sure.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0)
        (back, sure), (xs, ys) = self._big[hw], _mesh(h, w)
        # as far as any of its pixels goes
        ky, kx = sh / h, sw / w
        go = self.forth[_within((p.x * kx, p.y * ky, (p.x + p.soft.shape[1]) * kx, (p.y + p.soft.shape[0]) * ky))]
        if not go.size:
            return None
        go = go[::1 + go.shape[0] // 24, ::1 + go.shape[1] // 24]
        (dx0, dy0), (dx1, dy1) = go.min((0, 1)), go.max((0, 1))
        y0, y1 = (int(np.clip(v, 0, h)) for v in (p.y + dy0 / ky - 3, p.y + p.soft.shape[0] + dy1 / ky + 4))
        x0, x1 = (int(np.clip(v, 0, w)) for v in (p.x + dx0 / kx - 3, p.x + p.soft.shape[1] + dx1 / kx + 4))
        if y1 <= y0 or x1 <= x0:
            return None
        at = slice(y0, y1), slice(x0, x1)
        go = back[at]
        soft = cv2.remap(p.soft, xs[at] - p.x + go[..., 0] * (w / sw), ys[at] - p.y + go[..., 1] * (h / sh), cv2.INTER_LINEAR,
                         borderValue=0)
        here = soft >= 0.5
        n = np.count_nonzero(here)
        return _Patch(soft, y0, x0).trim() if n and np.count_nonzero(here & sure[at]) >= _SURE * n else None

    def _box(self, box: np.ndarray, hw: tuple[int, int]) -> np.ndarray | None:
        """Moved and stretched as the pixels in it."""
        scale = np.array([self.sure.shape[1] / hw[1], self.sure.shape[0] / hw[0]] * 2)
        b = box * scale
        rows, cols = _within(b)
        flow, out = self.forth[rows, cols], b.copy()
        if not flow.size:
            return None
        at = np.mgrid[rows.start:rows.start + flow.shape[0], cols.start:cols.start + flow.shape[1]] + 0.5
        for k in (0, 1):  # x, y
            middle = at[1 - k].mean()
            off = at[1 - k] - middle
            grow = float((off * flow[..., k]).sum() / max((off * off).sum(), 1e-6))
            sides = b[[k, k + 2]]
            out[[k, k + 2]] = sides + float(np.median(flow[..., k] - grow * off)) + grow * (sides - middle)
        out = np.clip(out / scale, 0, [hw[1], hw[0]] * 2)
        sure = self.sure[_within(out * scale)]
        return out if (out[2:] > out[:2]).all() and sure.size and sure.mean() >= _SURE else None


class Steady:
    """What a tracker shows, and where it is now: :meth:`see` each frame, in order; then :meth:`mix` what the model said of it,
    or of one before, or take :meth:`now`, without the model."""

    def __init__(self):
        self.picture: tuple[np.ndarray, tuple[int, int]] | None = None  # the last frame, small and gray, and its size
        self._said: dict | None = None  # what the last look said, a row for each object of _who, without their shapes
        self._who: list[int] = []
        self._own = 0  # the first of them are its finds
        self._on: dict = {}  # object -> its shape, where it is now
        self._doubt: dict = {}  # and the box, far from it, that the last look gave it
        self.motion: tuple | None = None  # the last one that was measured: the two pictures, and it

    def see(self, frame) -> None:
        """The next frame: what is on goes to where it is there."""
        before, self.picture = self.picture, gray_of(frame)
        shapes = self._go({(i, k): x for k, of in enumerate((self._on, self._doubt)) for i, x in of.items()}, before)
        self._on, self._doubt = ({i: x for (i, k), x in shapes.items() if k == n} for n in (0, 1))

    def _go(self, shapes: dict, before: tuple | None) -> dict:
        """The shapes on a frame (a :attr:`picture`), where they are on the last one; none if it is of another size."""
        (gray, hw), shapes = self.picture, {i: x for i, x in shapes.items() if x is not None}
        if not shapes or before is None or before[1] != hw:
            return {}
        motion = _Motion(before[0], gray, hw)
        self.motion = before, self.picture, motion
        new = {i: motion(x, _grid(hw) if isinstance(x, _Patch) else hw) for i, x in shapes.items()}
        return {i: x for i, x in new.items() if x is not None}

    def mix(self, said: dict, who: list[int], shapes: list, then: tuple | None = None) -> dict:
        """What the last frame shows by a look at it: ``said``, a row for each object of ``who``, without their masks and boxes;
        ``shapes`` (:func:`shapes_of`) of the first of them, the ones it found, each mixed with what was carried to it. The
        others stay where they are now. ``then``: the look was at this earlier :attr:`picture`, and its shapes come from there."""
        new = dict(zip(who, shapes))
        if then is not None:
            new = self._go(new, then)
        on, doubt = {}, {}
        for i in who:
            a, b = self._on.get(i), new.get(i)
            if a is None or b is None:
                on[i] = a if b is None else b
            elif isinstance(b, _Patch):
                on[i] = _mixed(a, b)
            elif _alike(a, b):
                on[i] = _WEIGHT * a + (1 - _WEIGHT) * b
            elif i in self._doubt and _alike(self._doubt[i], b):
                on[i] = b
            else:
                on[i], doubt[i] = a, b
        self._doubt = doubt
        self._said, self._who, self._own = said, who, len(shapes) if then is None else 0
        self._on = {i: x for i, x in on.items() if x is not None}
        return self._shown(self._own)

    def now(self) -> dict:
        """What is on, where it is now."""
        if self._said is None:
            raise ValueError("look=False: the first frame of a video has to be looked at")
        return self._shown(0)

    def _shown(self, own: int) -> dict:
        there = [k for k, i in enumerate(self._who) if i in self._on]
        result = _pick(self._said, there)
        shapes = [self._on[self._who[k]] for k in there]
        if "masks" in result:
            result["masks"], boxes = _drawn(shapes, self.picture[1])
        else:
            boxes = np.stack(shapes) if shapes else np.zeros((0, 4))
        result["boxes"] = torch.as_tensor(boxes, dtype=result["boxes"].dtype)
        result["carried"] = torch.tensor([k >= own for k in there], dtype=torch.bool)
        return result


def gray_of(frame) -> tuple[np.ndarray, tuple[int, int]]:
    """A frame small and gray, for its motion, and the size ``(h, w)`` it has."""
    cv2 = _cv2()
    if not isinstance(frame, np.ndarray):
        frame = np.asarray((frame if isinstance(frame, Image.Image) else open_image(frame)).convert("RGB"))
    hw, k = frame.shape[:2], _SIDE / max(frame.shape[:2])
    small = cv2.resize(frame, [max(16, round(n * k)) for n in hw[::-1]], interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), hw


def shapes_of(result: dict) -> list:
    """The shapes of a result, on any device, as :class:`Steady` carries them: soft masks on its grid, or boxes."""
    if "masks" not in result:
        return list(result["boxes"].double().cpu().numpy())
    masks = result["masks"]
    grid = _grid(tuple(masks.shape[-2:]))
    if not len(masks):
        return []
    top = 1.0
    if grid != tuple(masks.shape[-2:]):
        masks = F.interpolate(masks[:, None].to(torch.float16 if masks.is_cuda else torch.float32), grid, mode="area")[:, 0]
        masks, top = (masks * 255).round(), 255.0
    out = []
    for m in masks.to(torch.uint8).cpu().numpy():
        x, y, w, h = _cv2().boundingRect(m)
        soft = m[y:y + h, x:x + w].astype(np.float32)
        out.append(_Patch(soft / top, y, x) if w else None)
    return out


def _grid(hw: tuple[int, int]) -> tuple[int, int]:
    """The size of the masks that are carried on a frame of ``hw``."""
    k = min(1.0, _GRID / max(hw))
    return max(1, round(hw[0] * k)), max(1, round(hw[1] * k))


def _mixed(a: _Patch, b: _Patch) -> _Patch:
    """The mask ``b`` with the one carried to it, ``a``; ``b`` alone if nothing of either is left in that."""
    y0, x0 = min(a.y, b.y), min(a.x, b.x)
    y1, x1 = (max(getattr(p, n) + p.soft.shape[k] for p in (a, b)) for k, n in enumerate(("y", "x")))
    soft = _WEIGHT * a.on(y0, y1, x0, x1) + (1 - _WEIGHT) * b.on(y0, y1, x0, x1)
    return _Patch(soft, y0, x0).trim() if soft.max(initial=0) >= 0.5 else b


def _alike(a: np.ndarray, b: np.ndarray) -> bool:
    """Two boxes that may be the same one."""
    inter = np.prod(np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None))
    return bool(inter >= _SAME * max(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter, 1e-6))


def _drawn(patches: list[_Patch], hw: tuple[int, int]) -> tuple[torch.Tensor, np.ndarray]:
    """The masks ``(N, H, W)`` on a frame of ``hw``, and their boxes."""
    cv2, (gh, gw) = _cv2(), _grid(hw)
    masks, boxes = np.zeros((len(patches), *hw), bool), np.zeros((len(patches), 4), np.float32)
    for k, p in enumerate(patches):
        y0, x0, here = p.y, p.x, p.soft
        if (gh, gw) != hw:
            ky, kx = gh / hw[0], gw / hw[1]
            y0, x0 = max(int(p.y / ky) - 1, 0), max(int(p.x / kx) - 1, 0)
            y1, x1 = min(int((p.y + here.shape[0]) / ky) + 2, hw[0]), min(int((p.x + here.shape[1]) / kx) + 2, hw[1])
            back = np.array([[kx, 0, (x0 + 0.5) * kx - 0.5 - p.x], [0, ky, (y0 + 0.5) * ky - 0.5 - p.y]])
            here = cv2.warpAffine(here, back, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        here = here >= 0.5
        masks[k, y0:y0 + here.shape[0], x0:x0 + here.shape[1]] = here
        x, y, w, h = cv2.boundingRect(here.astype(np.uint8))
        boxes[k] = (x0 + x, y0 + y, x0 + x + w, y0 + y + h) if w else 0
    return torch.from_numpy(masks), boxes


def _within(box) -> tuple[slice, slice]:
    """The rows and the columns that an ``xyxy`` box touches, one at least."""
    x0, y0, x1, y1 = (max(int(v), 0) for v in (np.floor(box[0]), np.floor(box[1]), np.ceil(box[2]), np.ceil(box[3])))
    return slice(y0, max(y0 + 1, y1)), slice(x0, max(x0 + 1, x1))


@lru_cache(8)
def _mesh(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """The column and the row of each pixel."""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    return x, y


def _pick(said, keep: list[int]):
    """The rows ``keep`` of every tensor and list of what a look said."""
    if isinstance(said, dict):
        return {n: _pick(v, keep) for n, v in said.items()}
    if isinstance(said, list):
        return [said[k] for k in keep]
    return said[keep] if torch.is_tensor(said) else said
