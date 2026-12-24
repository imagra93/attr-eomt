"""The masks of a video carried along with the picture: :class:`Steady`, what ``Tracker(steady=True)`` uses.

Each frame draws a mask of its own, so that a contour dances on something that did not change; a frame that misses an object
leaves it off for a moment; and between two frames that the model looks at, what it said stays behind. The dense optical flow
from a frame to the next (OpenCV's DIS, about 1.5 ms on a CPU) says where each pixel was, and with it a mask goes on without
the model."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

from ..postprocess import boxes_from_masks
from ..preprocess import open_image

#: The flow is measured on frames of this many pixels on their longest side.
_SIDE = 320
#: What the mask (or the box) carried from the frame before weighs against that of the new one, and the IoU they must have:
#: with less, the object changed or the motion is wrong, and the new one stands alone.
_WEIGHT, _SAME = 0.7, 0.5
#: The share of a mask whose motion must be sure for it to be carried.
_SURE = 0.9


def _cv2():
    try:
        import cv2
    except ImportError as e:
        raise ImportError('steady=True needs OpenCV: pip install "attr-eomt[track]"') from e
    return cv2


class Steady:
    """What a tracker shows, and where it is now: :meth:`see` each frame, in order; then :meth:`mix` what the model found in
    it, or take :meth:`now`, without the model."""

    def __init__(self):
        self._gray = self._back = self._forth = self._sure = None
        self._on: dict[int, tuple[dict, torch.Tensor]] = {}  # object -> its row of a result, its soft mask or its box
        self._none: dict | None = None  # a result of no object
        self._dis = _cv2().DISOpticalFlow_create(_cv2().DISOPTICAL_FLOW_PRESET_FAST)

    # ------------------------------------------------------------------------------------------------ the motion

    def see(self, frame) -> None:
        """The next frame: what is on goes to where it is there."""
        cv2 = _cv2()
        if not isinstance(frame, np.ndarray):
            frame = (frame if isinstance(frame, Image.Image) else open_image(frame)).convert("RGB")
        x = np.asarray(frame)
        hw = x.shape[:2]
        k = _SIDE / max(hw)
        gray = cv2.cvtColor(cv2.resize(x, [max(16, round(n * k)) for n in hw[::-1]], interpolation=cv2.INTER_AREA),
                            cv2.COLOR_RGB2GRAY)
        before, self._gray = self._gray, gray
        if before is None or before.shape != gray.shape:
            self._on = {}
        if not self._on:
            return
        self._back, self._forth = self._dis.calc(gray, before, None), self._dis.calc(before, gray, None)
        there = _at(self._forth, self._back)  # there and back ends where it began: the motion is sure
        self._sure = np.linalg.norm(self._back + there, axis=-1) < 2 + 0.05 * np.linalg.norm(self._back, axis=-1)
        shapes = torch.stack([shape for _, shape in self._on.values()])
        new, sure = self._masks(shapes, hw) if shapes.dim() == 3 else self._boxes(shapes, hw)
        # what moved in a way that is not sure goes off: the next look says where it is
        self._on = {i: (row, x) for (i, (row, _)), x, s in zip(self._on.items(), new, sure) if s >= _SURE}

    def _masks(self, soft: torch.Tensor, hw: tuple[int, int]) -> tuple[list[torch.Tensor], list[float]]:
        """The masks ``(N, H, W)`` where they are now, and the share of each whose motion is sure (0: it left)."""
        if tuple(soft.shape[1:]) != hw:
            return list(soft), [0.0] * len(soft)
        device, (h, w) = soft.device, self._gray.shape
        flow = torch.from_numpy(self._back).to(device).permute(2, 0, 1)[None]
        flow = F.interpolate(flow, hw, mode="bilinear", align_corners=False)[0]
        y, x = torch.meshgrid(*(torch.arange(n, device=device, dtype=torch.float32) for n in hw), indexing="ij")
        grid = torch.stack([(x + flow[0] * hw[1] / w + 0.5) * 2 / hw[1] - 1, (y + flow[1] * hw[0] / h + 0.5) * 2 / hw[0] - 1], -1)
        new = F.grid_sample(soft[None].float(), grid[None], mode="bilinear", align_corners=False)[0]
        sure = F.interpolate(torch.from_numpy(self._sure)[None, None].float().to(device), hw, mode="nearest")[0, 0]
        here = (new >= 0.5).float()
        share = (here * sure).flatten(1).sum(1) / here.flatten(1).sum(1).clamp(min=1)
        return list(new.to(soft.dtype)), share.tolist()

    def _boxes(self, boxes: torch.Tensor, hw: tuple[int, int]) -> tuple[list[torch.Tensor], list[float]]:
        """The boxes ``(N, 4)`` where they are now, each moved and stretched as the pixels in it, and the share of each whose
        motion is sure (0: it left)."""
        scale = np.array([self._gray.shape[1] / hw[1], self._gray.shape[0] / hw[0]] * 2)
        new, share = [], []
        for b in boxes.double().cpu().numpy() * scale:
            rows, cols = _within(b)
            flow, out = self._forth[rows, cols], b.copy()
            at = np.mgrid[rows.start:rows.start + flow.shape[0], cols.start:cols.start + flow.shape[1]] + 0.5
            for k in (0, 1) if flow.size else ():  # x, y
                middle = at[1 - k].mean()
                off = at[1 - k] - middle
                grow = float((off * flow[..., k]).sum() / max((off * off).sum(), 1e-6))
                sides = b[[k, k + 2]]
                out[[k, k + 2]] = sides + float(np.median(flow[..., k] - grow * off)) + grow * (sides - middle)
            out = np.clip(out / scale, 0, [hw[1], hw[0]] * 2)
            sure = self._sure[_within(out * scale)]
            new.append(out)
            share.append(float(sure.mean()) if flow.size and sure.size and (out[2:] > out[:2]).all() else 0.0)
        return list(torch.as_tensor(np.stack(new), dtype=boxes.dtype, device=boxes.device)), share

    # ------------------------------------------------------------------------------------------------ the results

    def mix(self, result: dict, who: list[int], found: set[int], stays) -> tuple[dict, list[int]]:
        """What a frame that the model looked at shows: ``result``, with a row for each object of ``who``, each shape mixed
        with what was carried to it; and after them, what was on, this frame did not find (it is not in ``found``: all that
        the model found, also what it does not show) and still ``stays(object)``, where it is now. ``carried`` ``(N,)`` says
        which those are."""
        masks = "masks" in result
        shapes = result["masks" if masks else "boxes"]
        shapes = shapes.to(torch.float16) if shapes.is_cuda and masks else shapes.float().clone()
        self._none = _rows(result, slice(0, 0))
        again = [k for k, i in enumerate(who) if i in self._on]
        if again:
            was, at = torch.stack([self._on[who[k]][1] for k in again]).to(shapes.dtype), torch.tensor(again, device=shapes.device)
            new = shapes[at]
            same = (_iou(was, new) >= _SAME).view(-1, *[1] * (new.dim() - 1))
            shapes[at] = torch.where(same, _WEIGHT * was + (1 - _WEIGHT) * new, new)
        on = {i: (_rows(result, slice(k, k + 1)), shapes[k]) for k, i in enumerate(who)}
        for i, (row, shape) in self._on.items():
            if i not in found and stays(i):
                on[i] = row, shape
        self._on = on
        return self._shown(len(who))

    def now(self) -> tuple[dict, list[int]]:
        """What is on, where it is now, and which object each row is."""
        if self._none is None:
            raise ValueError("look=False: the first frame of a video has to be looked at")
        return self._shown(0)

    def _shown(self, own: int) -> tuple[dict, list[int]]:
        """What is on, as a result; the first ``own`` rows are the frame's own."""
        rows = [row for row, _ in self._on.values()]
        result = _together(rows) if rows else dict(self._none)
        if rows:
            shapes = torch.stack([shape for _, shape in self._on.values()])
            if "masks" in result:
                result["masks"] = shapes >= 0.5
                shapes = boxes_from_masks(result["masks"])
            result["boxes"] = shapes.to(result["boxes"].dtype)
        result["carried"] = torch.arange(len(rows)) >= own
        return result, list(self._on)


def _iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The IoU ``(N,)`` of each of ``N`` soft masks ``(N, H, W)``, or ``xyxy`` boxes ``(N, 4)``, with its pair."""
    if a.dim() == 2:
        inter = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp(min=0).prod(1)
        return inter / ((a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inter).clamp(min=1e-6)
    a, b = a.flatten(1) >= 0.5, b.flatten(1) >= 0.5
    return (a & b).sum(1) / (a | b).sum(1).clamp(min=1)


def _within(box: np.ndarray) -> tuple[slice, slice]:
    """The rows and the columns that an ``xyxy`` box touches, one at least."""
    x0, y0 = np.floor(box[:2]).clip(0).astype(int).tolist()
    x1, y1 = np.ceil(box[2:]).clip(0).astype(int).tolist()
    return slice(y0, max(y0 + 1, y1)), slice(x0, max(x0 + 1, x1))


def _at(field: np.ndarray, move: np.ndarray) -> np.ndarray:
    """``field`` ``(h, w, 2)`` read at each pixel plus ``move``; out of it, a motion that agrees with none."""
    cv2, (h, w) = _cv2(), move.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    return cv2.remap(field, x + move[..., 0], y + move[..., 1], cv2.INTER_LINEAR, borderValue=(1e3, 1e3))


def _rows(result, keep: slice):
    """The rows ``keep`` of every tensor of a result."""
    if isinstance(result, dict):
        return {n: _rows(v, keep) for n, v in result.items()}
    return result[keep] if torch.is_tensor(result) else result


def _together(results: list):
    """The rows of several results, one after another."""
    first = results[0]
    if isinstance(first, dict):
        return {n: _together([r[n] for r in results]) for n in first}
    return torch.cat(results) if torch.is_tensor(first) else first
