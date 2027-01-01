"""How the picture of a video moves, and what goes with it: :class:`Motion`, from one of its frames to a later one, and the place
of a thing in it, a :class:`Mask` or a :class:`Box`.

What the model said of a frame is taken to the next ones by the dense optical flow (OpenCV's DIS, 1.3 ms each way), without the
model. It is all on the CPU, each mask worked on only where it is, so that it takes a few ms while the GPU does something else."""

from __future__ import annotations

import zlib
from functools import cached_property, lru_cache

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from .predict import _to_cpu

try:
    import cv2
except ImportError as e:
    raise ImportError('following a video needs OpenCV: pip install "attr-eomt[track]"') from e

#: The motion is measured on pictures of so many pixels on their longest side, and the places are on a grid of so many, if the frame has them.
SIDE, GRID = 320, 320
#: A place goes on if the motion of this share of it is sure.
SURE = 0.9
#: With less than this share of the picture sure, it went farther than the flow finds by itself: it is given a first guess.
_LOST = 0.3
#: What the place that was carried weighs when a look gives another: what only one look sees does not show, and what only one
#: misses stays. Two boxes have no such parts: with less than ``SAME`` of IoU, the new one waits for a second look that says it.
KEEP, SAME = 0.7, 0.5
#: The picture goes on as one if so many of its points, one each ``_STEP`` pixels, and this share of them all, went by one shift, turn and
#: zoom, this last of less than ``_ZOOM``. If not, it is another picture: of two that have nothing in common, one pair in a thousand passes.
_POINTS, _SHARE, _STEP, _ZOOM = 40, 0.1, 8, 2.0
#: The side of the tiles of the small picture by which it is known where a mask can have gone.
_TILE = 8
#: A mask of fewer pixels than these for each of its length is thin: interpolated as the thick ones, it would be gone in a dozen frames.
_THIN = 12


def grid_of(hw: tuple[int, int]) -> tuple[int, int]:
    """The rows and the columns of the grid of the places of a frame of ``hw``."""
    k = min(1.0, GRID / max(hw))
    return max(16, round(hw[0] * k)), max(16, round(hw[1] * k))


def small(image: np.ndarray, hw: tuple[int, int] | None = None) -> np.ndarray:
    """An RGB frame, gray and of ``hw`` (None: ``SIDE`` pixels on its longest side), for its motion."""
    k = SIDE / max(image.shape[:2])
    h, w = hw or [max(16, round(n * k)) for n in image.shape[:2]]
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


@lru_cache(8)
def _mesh(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """The column and the row of each pixel."""
    y, x = np.mgrid[:h, :w].astype(np.float32)
    return x, y


class Motion:
    """How the picture went from a frame to a later one, by their :func:`small` pictures: ``back``, where each pixel of the later
    one was, less where it is; ``forth``, the same the other way; and ``sure``, where there and back ends where it began (not
    what came into the picture, nor what the flow lost)."""

    def __init__(self, before: np.ndarray, after: np.ndarray):
        self.back, self.forth, self.sure = self._flow(before, after)
        if self.sure.mean() < _LOST:  # a fast camera: from the one shift that fits the picture best
            edge = cv2.createHanningWindow(after.shape[::-1], cv2.CV_32F)
            shift = np.float32(cv2.phaseCorrelate(before.astype(np.float32), after.astype(np.float32), edge)[0])
            guessed = self._flow(before, after, np.full((*after.shape, 2), shift))
            if guessed[2].mean() > self.sure.mean():
                self.back, self.forth, self.sure = guessed
        self._on: dict = {}
        self._reach: list[np.ndarray] | None = None

    @staticmethod
    def _flow(before: np.ndarray, after: np.ndarray, guess: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        back, forth = (dis.calc(a, b, None if guess is None else k * guess) for a, b, k in ((after, before, -1), (before, after, 1)))
        x, y = _mesh(*after.shape)
        trip = back + cv2.remap(forth, x + back[..., 0], y + back[..., 1], cv2.INTER_LINEAR, borderValue=(1e3, 1e3))
        return back, forth, cv2.magnitude(*cv2.split(trip)) < 2 + 0.05 * cv2.magnitude(*cv2.split(back))

    @cached_property
    def whole(self) -> np.ndarray | None:
        """The shift, turn and zoom ``(3, 3)`` of the picture as one: what takes a pixel of the later frame to where it was; None if its
        motion is not that: another picture."""
        h, w = self.sure.shape
        y, x = (n.ravel() for n in np.mgrid[_STEP // 2:h:_STEP, _STEP // 2:w:_STEP])
        sure, least = self.sure[y, x], max(_POINTS, _SHARE * len(y))
        if sure.sum() < least:
            return None
        here = np.stack([x, y], 1)[sure].astype(np.float32)
        step, went = cv2.estimateAffinePartial2D(here, here + self.back[y, x][sure], method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=300)
        if step is None or went.sum() < least or not 1 / _ZOOM < np.hypot(step[0, 0], step[1, 0]) < _ZOOM:
            return None
        return np.vstack([step, [0, 0, 1]])

    def on(self, grid: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Of each pixel of a grid of the picture: the column and the row where it was, and whether that is sure."""
        if grid not in self._on:
            (h, w), (x, y), go, sure = self.sure.shape, _mesh(*grid), self.back, self.sure
            if grid != (h, w):
                go = cv2.resize(go, grid[::-1], interpolation=cv2.INTER_LINEAR) * np.float32([grid[1] / w, grid[0] / h])
                sure = cv2.resize(sure.astype(np.float32), grid[::-1], interpolation=cv2.INTER_LINEAR) >= 0.5
            self._on[grid] = x + go[..., 0], y + go[..., 1], sure
        return self._on[grid]

    def window(self, span, grid: tuple[int, int]) -> tuple[slice, slice] | None:
        """The rows and the columns of a grid that hold all that came from the box ``span`` of it, by tiles of the small picture,
        each with the least and the most that its pixels went; None if nothing did."""
        shape = self.sure.shape
        if self._reach is None:
            at = np.ix_(*(np.minimum(np.arange(0, n, _TILE) + _TILE // 2, n - 1) for n in shape))
            self._reach = [f(self.back, np.ones((_TILE + 2, _TILE + 2), np.uint8))[at] for f in (cv2.erode, cv2.dilate)]
        (least, most), came, edges = self._reach, True, []
        for axis in (0, 1):  # rows, columns
            k = shape[axis] / grid[axis]
            tile = np.arange(0, shape[axis], _TILE).reshape((-1, 1) if axis == 0 else (1, -1))
            came = came & (tile + _TILE + most[..., 1 - axis] > (span[1 - axis] - 2) * k) \
                & (tile + least[..., 1 - axis] < (span[3 - axis] + 2) * k)
        for axis in (0, 1):
            there = np.flatnonzero(came.any(1 - axis))
            if not len(there):
                return None
            k = grid[axis] / shape[axis]
            edges.append(slice(int(there[0] * _TILE * k), min(int(np.ceil((there[-1] + 1) * _TILE * k)), grid[axis])))
        return tuple(edges)


class Mask:
    """Where a thing is, as a soft mask (0 to 1) on a ``grid`` of the picture, kept only where it is not 0: ``soft``, from the row
    ``y`` and the column ``x`` on; ``on``, where it is half or more, and ``area``, how many of those there are."""

    __slots__ = ("grid", "y", "x", "soft", "on", "area")

    def __init__(self, soft: np.ndarray, grid: tuple[int, int], y: int = 0, x: int = 0):
        col, row, w, h = cv2.boundingRect((soft > 0.02).astype(np.uint8))
        self.grid, self.y, self.x, self.soft = grid, y + row, x + col, soft[row:row + h, col:col + w]
        self.on = self.soft >= 0.5
        self.area = int(np.count_nonzero(self.on))

    @property
    def span(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.soft.shape[1], self.y + self.soft.shape[0]

    def shared(self, other: Mask) -> int:
        """The pixels that are on in both."""
        (ax, ay, aX, aY), (bx, by, bX, bY) = self.span, other.span
        x0, y0, x1, y1 = max(ax, bx), max(ay, by), min(aX, bX), min(aY, bY)
        if x0 >= x1 or y0 >= y1:
            return 0
        return int(np.count_nonzero(self.on[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & other.on[y0 - by:y1 - by, x0 - bx:x1 - bx]))

    def carried(self, motion: Motion) -> Mask | None:
        """Where it is after a ``motion``; None if it left the picture, or if it is not sure."""
        at = motion.window(self.span, self.grid)
        if at is None:
            return None
        x, y, sure = (v[at] for v in motion.on(self.grid))
        thin = self.area < _THIN * max(self.soft.shape)  # cubic takes three times as long, and does not blur it
        soft = cv2.remap(self.soft, x - self.x, y - self.y, cv2.INTER_CUBIC if thin else cv2.INTER_LINEAR, borderValue=0)
        new = Mask(np.clip(soft, 0, 1, out=soft) if thin else soft, self.grid, at[0].start, at[1].start)
        y, x = new.y - at[0].start, new.x - at[1].start
        sure = sure[y:y + new.on.shape[0], x:x + new.on.shape[1]]
        return new if new.area and np.count_nonzero(new.on & sure) >= SURE * new.area else None

    def mixed(self, new: Mask) -> Mask:
        """This one, carried to where a look gave the ``new`` one, with it; that one alone if nothing is left of the two."""
        (ax, ay, aX, aY), (bx, by, bX, bY) = self.span, new.span
        x0, y0 = min(ax, bx), min(ay, by)
        both = np.zeros((max(aY, bY) - y0, max(aX, bX) - x0), np.float32)
        both[ay - y0:aY - y0, ax - x0:aX - x0] = KEEP * self.soft
        both[by - y0:bY - y0, bx - x0:bX - x0] += (1 - KEEP) * new.soft
        both = Mask(both, self.grid, y0, x0)
        return both if both.area else new

    def cells(self, side: int) -> tuple[slice, slice, np.ndarray]:
        """The share that is on of each cell of ``side`` x ``side`` pixels that it touches: their rows, their columns and it."""
        y, x = self.y // side, self.x // side
        on = np.pad(self.on, ((self.y % side, 0), (self.x % side, 0)))
        rows, cols = (np.arange(0, n, side) for n in on.shape)
        share = np.add.reduceat(np.add.reduceat(on, rows, 0, dtype=np.float32), cols, 1) / side ** 2
        return slice(y, y + len(rows)), slice(x, x + len(cols)), share

    def drawn(self, hw: tuple[int, int]) -> tuple[slice, slice, np.ndarray]:
        """On a frame of ``hw``: the rows and the columns of it that hold the mask, and it there."""
        (H, W), (h, w) = self.grid, self.soft.shape
        ky, kx = H / hw[0], W / hw[1]
        y0, x0 = max(int(self.y / ky) - 1, 0), max(int(self.x / kx) - 1, 0)
        y1, x1 = min(int((self.y + h) / ky) + 2, hw[0]), min(int((self.x + w) / kx) + 2, hw[1])
        back = np.array([[kx, 0, (x0 + 0.5) * kx - 0.5 - self.x], [0, ky, (y0 + 0.5) * ky - 0.5 - self.y]])
        there = cv2.warpAffine(self.soft, back, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return slice(y0, y1), slice(x0, x1), there >= 0.5

    def outlines(self, hw: tuple[int, int]) -> list[np.ndarray]:
        """Its outer contours on a frame of ``hw``, ``(P, 2)`` float32 each: x and y, in pixels."""
        lines = cv2.findContours(self.on.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        scale = np.array([hw[1] / self.grid[1], hw[0] / self.grid[0]], np.float32)
        return [(cv2.approxPolyDP(line, 0.7, True)[:, 0].astype(np.float32) + np.float32([self.x + 0.5, self.y + 0.5])) * scale
                for line in lines if len(line) >= 3]

    def box(self, hw: tuple[int, int]) -> np.ndarray:
        """The box around it on a frame of ``hw``."""
        x, y, w, h = cv2.boundingRect(self.on.astype(np.uint8))
        scale = np.array([hw[1] / self.grid[1], hw[0] / self.grid[0]] * 2)
        return np.array([self.x + x, self.y + y, self.x + x + w, self.y + y + h]) * scale


class Box:
    """Where a thing is, as a box: ``span``, its ``x0, y0, x1, y1`` on a ``grid`` of the picture; and ``doubt``, the one that the last
    look gave it, far from this one."""

    __slots__ = ("grid", "span", "area", "doubt")

    def __init__(self, span, grid: tuple[int, int], doubt: np.ndarray | None = None):
        self.grid, self.span, self.doubt = grid, np.asarray(span, float), doubt
        self.area = float((self.span[2:] - self.span[:2]).clip(0).prod())

    def carried(self, motion: Motion) -> Box | None:
        """:meth:`Mask.carried`: moved and stretched as the pixels in it."""
        span = self._go(self.span, motion)
        return None if span is None else Box(span, self.grid, None if self.doubt is None else self._go(self.doubt, motion))

    def _go(self, span: np.ndarray, motion: Motion) -> np.ndarray | None:
        (h, w), (H, W) = motion.sure.shape, self.grid
        scale = np.array([w / W, h / H] * 2)
        b = span * scale
        rows, cols = _within(b)
        flow = motion.forth[rows, cols]
        if not flow.size:
            return None
        at, out = np.mgrid[rows.start:rows.start + flow.shape[0], cols.start:cols.start + flow.shape[1]] + 0.5, b.copy()
        for k in (0, 1):  # x, y
            middle = at[1 - k].mean()
            off = at[1 - k] - middle
            grow = float((off * flow[..., k]).sum() / max((off * off).sum(), 1e-6))
            out[[k, k + 2]] += float(np.median(flow[..., k] - grow * off)) + grow * (b[[k, k + 2]] - middle)
        out = np.clip(out, 0, [w, h] * 2)
        sure = motion.sure[_within(out)]
        return out / scale if (out[2:] > out[:2]).all() and sure.size and sure.mean() >= SURE else None

    def mixed(self, new: Box) -> Box:
        """:meth:`Mask.mixed`, and if the two are far from each other, the one that a second look says too."""
        if _iou(self.span, new.span) >= SAME:
            return Box(KEEP * self.span + (1 - KEEP) * new.span, self.grid)
        return new if self.doubt is not None and _iou(self.doubt, new.span) >= SAME else Box(self.span, self.grid, new.span)

    def cells(self, side: int) -> tuple[slice, slice, np.ndarray]:
        """:meth:`Mask.cells`."""
        x0, y0, x1, y1 = self.span / side
        rows, cols = _within((x0, y0, x1, y1))
        y, x = np.arange(rows.start, rows.stop), np.arange(cols.start, cols.stop)
        tall, wide = np.minimum(y1, y + 1) - np.maximum(y0, y), np.minimum(x1, x + 1) - np.maximum(x0, x)
        return rows, cols, (tall.clip(0)[:, None] * wide.clip(0)).astype(np.float32)

    def box(self, hw: tuple[int, int]) -> np.ndarray:
        """It on a frame of ``hw``."""
        return self.span * np.array([hw[1] / self.grid[1], hw[0] / self.grid[0]] * 2)


def _within(box) -> tuple[slice, slice]:
    """The rows and the columns that an ``xyxy`` box touches, one at least."""
    x0, y0, x1, y1 = (max(int(v), 0) for v in (np.floor(box[0]), np.floor(box[1]), np.ceil(box[2]), np.ceil(box[3])))
    return slice(y0, max(y0 + 1, y1)), slice(x0, max(x0 + 1, x1))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None).prod()
    return float(inter / max((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter, 1e-6))


def overlaps(a: list, b: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Of two lists of places, all masks or all boxes (``b`` None: of one with itself), ``(len(a), len(b))`` each: their IoU, and
    the share of the smaller of the two that is in the other. 0 where either is None."""
    there, those = ([k for k, p in enumerate(ps) if p is not None] for ps in (a, a if b is None else b))
    iou, inside = np.zeros((2, len(a), len(a if b is None else b)))
    if not there or not those:
        return iou, inside
    A, B = [a[k] for k in there], [(a if b is None else b)[k] for k in those]
    p, q = (np.array([x.span for x in xs], float) for xs in (A, B))
    both = np.clip(np.minimum(p[:, None, 2:], q[None, :, 2:]) - np.maximum(p[:, None, :2], q[None, :, :2]), 0, None).prod(-1)
    if isinstance(A[0], Mask):  # where their windows touch, pixel by pixel
        for i, j in zip(*np.nonzero(both if b is not None else np.triu(both))):
            both[i, j] = A[i].shared(B[j])
            if b is None:
                both[j, i] = both[i, j]
    p, q = (np.array([x.area for x in xs], float) for xs in (A, B))
    at = np.ix_(there, those)
    iou[at] = both / np.maximum(p[:, None] + q - both, 1e-6)
    inside[at] = both / np.maximum(np.minimum(p[:, None], q), 1e-6)
    return iou, inside


def masks_of(masks: torch.Tensor, grid: tuple[int, int]) -> list[Mask | None]:
    """The masks ``(N, H, W)`` of a frame (booleans of any size, or 0 to 255 already on the ``grid``; on any device) as
    :class:`Mask` of a ``grid``; None for one of which nothing is left there."""
    if masks.dtype == torch.bool or tuple(masks.shape[-2:]) != grid:
        top = 255.0 if masks.dtype == torch.bool else 1.0
        masks = masks.to(torch.float16 if masks.is_cuda else torch.float32)
        masks = (F.interpolate(masks[:, None], grid, mode="area")[:, 0] * top).round().to(torch.uint8) if len(masks) else masks
    out = []
    for m in _to_cpu(masks).numpy():
        x, y, w, h = cv2.boundingRect(m)
        new = Mask(m[y:y + h, x:x + w].astype(np.float32) / 255, grid, y, x) if w else None
        out.append(new if new is not None and new.area else None)
    return out


def pack(place: Mask | Box):
    """A place in few bytes, for a video whose places wait for its end; :func:`unpacked` gives it back."""
    if isinstance(place, Box):
        return place
    return zlib.compress((place.soft * 255).round().astype(np.uint8).tobytes(), 1), place.soft.shape, place.grid, place.y, place.x


def unpacked(kept) -> Mask | Box:
    if isinstance(kept, Box):
        return kept
    soft, shape, *where = kept
    return Mask(np.frombuffer(zlib.decompress(soft), np.uint8).reshape(shape).astype(np.float32) / 255, *where)
