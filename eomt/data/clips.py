"""Video out of photos: the clips a video training sees (``train(mode="video")``), each made of one annotated photo.

**Why photos.** Annotated photos are at hand, annotated video seldom is, and what a model has to learn to follow objects
(that the same query goes on with the same object while it moves, is hidden or leaves) can be shown on a photo that moves:
the masks, the boxes and the identities of every frame are exact, because the motion is ours. What a photo cannot show is
an object that turns, bends or changes: that takes real video.

**A clip** is one photo with the augmentation of any other training (``aug``: its scale, crop, warp and colours are drawn
once, and are the same in all its frames) seen by a camera that moves (:class:`VideoConfig`):

* the camera pans, zooms and turns at a pace of its own, so objects enter, leave and are cut by the border;
* instances of another photo are laid over it, each moving its own way (``paste_prob``): several objects that move, look
  alike and cross. They are instances to find too;
* something that is no object goes past one of them (``occlude_prob``): there, hidden, and there again;
* or the camera inspects (``closeup_prob``): from the whole photo in to one instance, on to another beside it, and back.
  What a part is of, and on which side, shows at first and no longer in the close-up;
* the light changes a little between frames (``light``) and the frames of a fast camera smear (``motion_blur_prob``).

Where they come from: clips out of photos, CenterTrack (2004.01177) and TrackFormer (2101.02702); a turning camera, crops
and objects laid over the clip, CTVIS (2307.12616) and MASA (2406.04221); colours drawn once for the clip, TC-aug
(2503.17672); queries that forget, MOTR (2105.03247).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torchvision import tv_tensors

from .coco import CocoInstanceSeg, _follow_aug, _norm_cxcywh, collate_train
from .transforms import (_PROB_FIELDS, AugConfig, TrainAugment, _affine, _apply_h, _as_mask, _as_tensor, _box_area, _coin,
                         _fraction, _mass, _rand, _randint, _translate, _uniform, box_masks, boxes_left)

#: The most a clip of boxes turns, in degrees: the box of what turned is only an estimate (as in ``aug.rotate_deg``).
_BOX_TURN = 10.0
#: What trains in a training on video (``VideoConfig.trainable``): parameter group -> multiplier of ``optim.lr0``, and the rest
#: of the checkpoint stays frozen; None: all of it trains, as on photos.
VIDEO_TRAINABLE: dict[str, dict[str, float] | None] = {"all": None, "memory": {"memory": 1.0}}
#: How far the camera may look past the photo's border, as a share of the frame.
_MARGIN = 0.25
#: The largest object laid over a clip, as a share of the frame.
_LARGEST_PASTE = 0.25
#: The longest smear of a frame, in pixels.
_LONGEST_SMEAR = 24


@dataclass
class VideoConfig:
    """A video training: how its clips are made out of photos (:mod:`eomt.data.clips`) and what it asks of the queries.

    ``frames``: the frames of a clip, predicted one after the other, each with what the queries remember of the one before.

    What changes from a frame to the next, at most (each clip draws its own pace, from still to this): ``pan``, a share of
    the frame's long side; ``zoom``, a factor; ``rotate``, degrees (of boxes, a clip turns 10 in all: a turned box is
    an estimate); ``light``, a share of the brightness. ``motion_blur_prob``: clips whose frames smear along the camera's
    way. ``paste_prob``: clips with 1 to ``paste_max`` instances of another photo on top, each moving its own way.
    ``occlude_prob``: clips where something goes past an instance and hides it for a moment.

    ``closeup_prob``: clips where the camera inspects the photo instead: from all of it in to one of its instances, up to
    ``closeup_zoom`` times as near, on to another or back out. For videos that go up to things.

    ``memory``: which queries start a frame from what they were in the one before, ``found`` (those that held an object) or
    ``all`` (as VidEoMT; a new object then waits for a query with nothing else in mind). The weights are the same ones.

    ``trainable``: what trains. ``all``: the whole model. ``memory``: only what a query takes of the frame before, so that a
    photo alone gives the checkpoint's result, to the bit. Or ``{group or parameter-name prefix: LR multiplier}``, as in a
    multi-view post-training (groups ``memory``, ``query_blocks``, ``heads``).

    ``query_drop``: the share of the queries that forget, at each frame. An object whose query forgot has to be found
    again, by any query: without it a model stops looking for new objects.

    ``chunk``: a clip is trained that many frames at a time (0: all of them at once): the memory, and which query holds each
    object, go on from one part to the next, and the gradient does not. A long clip takes the GPU memory of a short one. Its
    paces are per frame: a clip four times as long needs them slower.

    ``val_clips``: the validation photos made into fixed clips, that the model is scored on as a tracker (``clips/...``)."""

    frames: int = 5
    pan: float = 0.15
    zoom: float = 1.15
    rotate: float = 5.0
    light: float = 0.08
    motion_blur_prob: float = 0.2
    paste_prob: float = 0.3
    paste_max: int = 2
    occlude_prob: float = 0.3
    closeup_prob: float = 0.0
    closeup_zoom: float = 8.0
    memory: str = "found"
    trainable: str | dict = "all"
    query_drop: float = 0.1
    chunk: int = 0
    val_clips: int = 200

    def __post_init__(self) -> None:
        for name, least in (("frames", 2), ("paste_max", 1), ("val_clips", 0)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < least:
                raise ValueError(f"video.{name}={v!r}: a whole number, {least} or more")
        for name in ("motion_blur_prob", "paste_prob", "occlude_prob", "closeup_prob", "query_drop"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"video.{name}={getattr(self, name)}: from 0 to 1")
        if isinstance(self.chunk, bool) or not isinstance(self.chunk, int) or self.chunk and (
                self.chunk < 2 or self.frames % self.chunk):
            raise ValueError(f"video.chunk={self.chunk!r}: 0 (the whole clip), or 2 or more frames that divide "
                             f"video.frames={self.frames}")
        if self.memory not in ("found", "all"):
            raise ValueError(f"video.memory={self.memory!r}: found or all")
        if isinstance(self.trainable, str) and self.trainable not in VIDEO_TRAINABLE:
            raise ValueError(f"video.trainable={self.trainable!r}: one of {', '.join(VIDEO_TRAINABLE)}, or a dict")
        if not 0 <= self.pan < 1 or not 0 <= self.light < 1:
            raise ValueError(f"video.pan={self.pan}, video.light={self.light}: shares, from 0 up to 1")
        if not self.zoom >= 1:
            raise ValueError(f"video.zoom={self.zoom}: a factor, 1 (none) or more")
        if not self.closeup_zoom >= 2:
            raise ValueError(f"video.closeup_zoom={self.closeup_zoom}: a factor, 2 or more")
        if not 0 <= self.rotate <= 45:
            raise ValueError(f"video.rotate={self.rotate}: degrees between two frames, 0 to 45")

    def groups(self) -> dict[str, float] | None:
        """The LR multiplier of each parameter group or prefix that trains; None: the whole model does."""
        return VIDEO_TRAINABLE[self.trainable] if isinstance(self.trainable, str) else dict(self.trainable)


def _sway(x: float, lo: float, hi: float) -> float:
    """``x`` going back and forth between ``lo`` and ``hi``: a camera that turns round at the photo's border."""
    if hi <= lo:
        return lo
    y = (x - lo) % (2 * (hi - lo))
    return lo + min(y, 2 * (hi - lo) - y)


def _smear(img: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    """``(3, H, W)`` averaged along ``(dx, dy)`` px, around where it is: the motion blur of an exposure."""
    n = min(math.ceil(max(abs(dx), abs(dy))), 12) + 1
    if n < 3:
        return img
    p = math.ceil(max(abs(dx), abs(dy)) / 2) + 1
    x, (h, w), out = F.pad(img[None], (p, p, p, p), mode="replicate")[0], img.shape[-2:], torch.zeros_like(img)
    for j in range(n):
        s = j / (n - 1) - 0.5
        oy, ox = p + round(s * dy), p + round(s * dx)
        out += x[:, oy:oy + h, ox:ox + w]
    return out / n


def _land(patch: torch.Tensor, fwd: np.ndarray, hw: tuple[int, int]):
    """``patch`` ``(C, h, w)`` where the affine ``fwd`` (patch px -> frame px) takes it in a frame of ``hw`` px, 0 around it:
    ``(rows, columns, (C, ...))``, only the part of the frame it lands on, or None outside it."""
    h, w = patch.shape[-2:]
    q = _apply_h(fwd, np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64))
    x0, y0 = (max(int(math.floor(v)), 0) for v in q.min(0))
    x1, y1 = min(int(math.ceil(q[:, 0].max())), hw[1]), min(int(math.ceil(q[:, 1].max())), hw[0])
    if x1 <= x0 or y1 <= y0:
        return None
    inv = np.linalg.inv(fwd)
    gx, gy = np.arange(x0, x1) + 0.5, np.arange(y0, y1)[:, None] + 0.5
    grid = np.stack([2 * (inv[0, 0] * gx + inv[0, 1] * gy + inv[0, 2]) / w - 1,
                     2 * (inv[1, 0] * gx + inv[1, 1] * gy + inv[1, 2]) / h - 1], -1)
    out = F.grid_sample(patch[None], torch.from_numpy(grid).float()[None], mode="bilinear", padding_mode="zeros",
                        align_corners=False)[0]
    return slice(y0, y1), slice(x0, x1), out


class ClipAugment(TrainAugment):
    """:class:`~eomt.data.transforms.TrainAugment` whose photo moves: :meth:`clip` gives the frames of a clip.

    Its multi-image augmentations (mosaic, mixup, copy-paste) are of still photos: a clip has its own, ``paste_prob``."""

    def __init__(self, imgsz: int, cfg=None, video: VideoConfig | None = None, **kw):
        super().__init__(imgsz, cfg, **kw)
        self.video = video or VideoConfig()

    # ------------------------------------------------------------------------------------------------ the camera

    def _camera(self, hw, out_hw, base: np.ndarray, is_boxes: bool) -> list[np.ndarray | None]:
        """How each frame sees the photo as ``base`` (resized-frame px -> frame px) places it: a map between frame pixels.
        One frame, any of them, is the photo as placed (None): objects have come in before it, and leave after it."""
        v, (Ho, Wo) = self.video, out_hw
        at, side = _randint(0, v.frames - 1), max(out_hw)
        way, pace = _rand() * 2 * math.pi, _rand() * v.pan * side
        step = np.array([math.cos(way), math.sin(way)]) * pace
        turn, zoom = _uniform((-v.rotate, v.rotate)), math.log(v.zoom) * _uniform((-1.0, 1.0))
        if is_boxes:
            turn = min(max(turn, -_BOX_TURN / (v.frames - 1)), _BOX_TURN / (v.frames - 1))
        centre = np.array([Wo / 2.0, Ho / 2.0])
        start = _apply_h(np.linalg.inv(base), centre[None])[0]  # what the middle of the frame shows
        lo = [min(o / 2, s - o / 2, c) - _MARGIN * o for s, o, c in ((hw[1], Wo, start[0]), (hw[0], Ho, start[1]))]
        hi = [max(o / 2, s - o / 2, c) + _MARGIN * o for s, o, c in ((hw[1], Wo, start[0]), (hw[0], Ho, start[1]))]
        out: list[np.ndarray | None] = []
        for t in range(v.frames):
            if t == at:
                out.append(None)
                continue
            shake = 0.1 * pace * np.array([_uniform((-1.0, 1.0)), _uniform((-1.0, 1.0))])
            c = start + step * (t - at) + shake
            seen = _apply_h(base, np.array([[_sway(c[i], lo[i], hi[i]) for i in (0, 1)]]))[0]
            linear = _affine(turn * (t - at), 0.0, 0.0) * math.exp(zoom * (t - at))
            linear[2, 2] = 1.0
            out.append(_translate(*centre) @ linear @ _translate(*-seen))
        return out

    # ------------------------------------------------------------------------------------------------ things on top

    def _path(self, hw, out_hw, centre, at: int, step, turn: float = 0.0, zoom: float = 0.0) -> list[np.ndarray]:
        """A patch of ``hw`` px whose middle is at ``centre`` in the frame ``at`` and moves by ``step`` px a frame, turning
        and growing: its maps to every frame."""
        out = []
        for t in range(self.video.frames):
            linear = _affine(turn * (t - at), 0.0, 0.0) * math.exp(zoom * (t - at))
            linear[2, 2] = 1.0
            out.append(_translate(*(np.asarray(centre) + np.asarray(step) * (t - at))) @ linear
                       @ _translate(-hw[1] / 2.0, -hw[0] / 2.0))
        return out

    @staticmethod
    def _cover(clip: dict, t: int, rows, cols, cover: torch.Tensor) -> None:
        """What a thing on top leaves of the shapes of frame ``t``: ``cover`` ``(h, w)``, how much of each pixel it hides."""
        shapes = clip["shapes"][t]
        if not len(shapes):
            return
        if clip["boxes"]:
            whole = box_masks(shapes, clip["frames"].shape[-2:])
            left = whole.clone()
            left[:, rows, cols] *= (cover <= 0.5).float()
            clip["visible"][t] *= _fraction(_mass(left), _mass(whole))
            clip["shapes"][t] = boxes_left(shapes, whole, left)
            return
        before = _mass(shapes)
        shapes[:, rows, cols] *= 1.0 - cover
        clip["visible"][t] *= _fraction(_mass(shapes), before)

    def _paste(self, clip: dict, sampler) -> None:
        """Lay instances of another photo over the clip, each with a way of its own; they are instances of it too."""
        v, c, boxes = self.video, self.cfg, clip["boxes"]
        out_hw = tuple(clip["frames"].shape[-2:])
        img, tgt, labels, attrs, weights = self._raw(sampler)
        photo, shapes, info = self._geometry(img, tgt, out_hw, weights, boxes, with_focus=self._any(labels))
        area = _box_area(shapes) if boxes else _mass(shapes)
        ok = (labels >= 0) & (area >= max(c.min_mask_mass, 16.0)) & (area <= _LARGEST_PASTE * out_hw[0] * out_hw[1])
        found = ok.nonzero().flatten().tolist()
        if not found:
            return
        order = torch.randperm(len(found)).tolist()
        for i in (found[k] for k in order[:_randint(1, min(v.paste_max, len(found)))]):
            ext, pad = self._extents(shapes, boxes, i), 0 if boxes else 3  # around a mask, room for its soft edge
            x0, y0 = max(ext[0] - pad, 0), max(ext[1] - pad, 0)
            x1, y1 = min(ext[2] + pad, out_hw[1]), min(ext[3] + pad, out_hw[0])
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            mask = torch.ones(1, y1 - y0, x1 - x0) if boxes else shapes[i:i + 1, y0:y1, x0:x1]
            soft = mask if boxes else F.avg_pool2d(mask[None], 3, 1, 1)[0].maximum(mask)
            patch, hw = torch.cat([photo[:, y0:y1, x0:x1] * soft, soft, mask]), (y1 - y0, x1 - x0)
            way, pace = _rand() * 2 * math.pi, _rand() * v.pan * max(out_hw)
            path = self._path(hw, out_hw, ((x0 + x1) / 2, (y0 + y1) / 2), _randint(0, v.frames - 1),
                              (math.cos(way) * pace, math.sin(way) * pace),
                              0.0 if boxes else _uniform((-v.rotate, v.rotate)), math.log(v.zoom) * _uniform((-0.5, 0.5)))
            for t, fwd in enumerate(path):
                own, share = torch.zeros((1, 4) if boxes else (1, *out_hw)), 0.0
                landed = _land(patch, fwd, out_hw)
                if landed is not None:
                    rows, cols, x = landed
                    self._lay(clip, t, rows, cols, x[:3], x[3:4], x[4])
                    corners = _apply_h(fwd, np.array([[0, 0], [hw[1], hw[0]]], dtype=np.float64))
                    if boxes:  # it does not turn: its box is exact
                        whole = torch.tensor(corners.reshape(1, 4), dtype=torch.float32)
                        own = whole.clamp(min=0).minimum(whole.new_tensor([out_hw[1], out_hw[0]] * 2))
                        share = float(_fraction(_box_area(own), _box_area(whole)))
                    else:
                        own[0, rows, cols] = x[4]
                        share = float(x[4].sum() / (mask.sum() * abs(np.linalg.det(fwd[:2, :2]))).clamp(min=1e-6))
                clip["shapes"][t] = torch.cat([clip["shapes"][t], own])
                seen = info["visible"][i:i + 1] * min(share, 1.0)
                clip["visible"][t] = torch.cat([clip["visible"][t], seen])
            clip["labels"] = torch.cat([clip["labels"], labels[i:i + 1]])
            clip["flipped"] = torch.cat([clip["flipped"], info["flipped"][i:i + 1]])
            clip["attrs"] = {k: torch.cat([a, attrs[k][i:i + 1]]) for k, a in clip["attrs"].items()}

    def _lay(self, clip: dict, t: int, rows, cols, rgb: torch.Tensor, alpha: torch.Tensor, cover: torch.Tensor) -> None:
        """Lay a patch on frame ``t``: its colours times its opacity (what bilinear sampling keeps right at an edge), its
        opacity and what it hides."""
        img = clip["frames"][t][:, rows, cols]
        img.copy_(img * (1.0 - alpha) + rgb)
        self._cover(clip, t, rows, cols, cover)

    def _pass_by(self, clip: dict) -> None:
        """Something with the texture of the photo, and no object, goes past an instance: it hides it in one of the frames
        after the first, wholly or in part, and moves on."""
        frames, (H, W) = clip["frames"], clip["frames"].shape[-2:]
        at = _randint(1, len(frames) - 1)
        area = _box_area(clip["shapes"][at]) if clip["boxes"] else _mass(clip["shapes"][at])
        there = ((area >= 16) & (clip["labels"] >= 0)).nonzero().flatten().tolist()
        if not there:
            return
        x0, y0, x1, y1 = self._extents(clip["shapes"][at], clip["boxes"], there[_randint(0, len(there) - 1)])
        w, h = (int(min(max(side * _uniform((0.7, 1.4)), 12), 0.5 * of)) for side, of in ((x1 - x0, W), (y1 - y0, H)))
        taken = self._occupied(clip["shapes"][at], clip["boxes"], (H, W))
        best = None
        for _ in range(6):  # its texture: a smaller piece of the frame, the one that shows the least of the objects
            k = _uniform((0.3, 0.9))
            ph, pw = max(2, int(h * k)), max(2, int(w * k))
            py, px = _randint(0, H - ph), _randint(0, W - pw)
            share = float(taken[py:py + ph, px:px + pw].float().mean())
            if best is None or share < best[0]:
                best = share, frames[at][:, py:py + ph, px:px + pw]
        rgb = F.interpolate(best[1][None], size=(h, w), mode="bilinear", align_corners=False)[0]
        rgb = (rgb * _uniform((0.5, 1.2)) + _uniform((-0.1, 0.1))).clamp(0.0, 1.0)
        mask = torch.ones(1, h, w)
        if _coin(0.5):
            y, x = (torch.linspace(-1, 1, n) for n in (h, w))
            mask[0] = ((y[:, None] ** 2 + x[None] ** 2) <= 1).float()
        way, pace = _rand() * 2 * math.pi, _uniform((0.4, 1.2)) * max(h, w)
        patch = torch.cat([rgb * mask, mask])
        path = self._path((h, w), (H, W), ((x0 + x1) / 2, (y0 + y1) / 2), at,
                          (math.cos(way) * pace, math.sin(way) * pace), _uniform((-10.0, 10.0)))
        for t, fwd in enumerate(path):
            landed = _land(patch, fwd, (H, W))
            if landed is not None:
                rows, cols, x = landed
                self._lay(clip, t, rows, cols, x[:3], x[3:4], x[3])

    def _inspect(self, img: torch.Tensor, tgt: torch.Tensor, labels: torch.Tensor, out_hw: tuple[int, int], boxes: bool) -> dict:
        """The frames of a camera that inspects the photo: from all of it in to one of its instances, on to another beside it
        or back out, at a pace that changes; or from the close-up out. Each frame is cut from the photo at its own
        resolution, so a close-up has the detail that the photo has."""
        v, (H, W), (Ho, Wo) = self.video, img.shape[-2:], out_hw
        img, flip = img.float() / 255.0, _coin(self.cfg.flip_prob)
        if flip:
            img = img.flip(-1)
            tgt = torch.stack([W - tgt[:, 2], tgt[:, 1], W - tgt[:, 0], tgt[:, 3]], 1) if boxes else tgt.flip(-1)
        whole = _box_area(tgt) if boxes else _mass(tgt)
        share = whole / (H * W)
        there = ((labels >= 0) & (share > 5e-4) & (share < 0.15)).nonzero().flatten()  # what one goes up to: no speck, nor
        there = there if len(there) else (labels >= 0).nonzero().flatten()  # what fills the photo already, if there is another
        if boxes:
            middle = torch.stack([tgt[there][:, [0, 2]].mean(1), tgt[there][:, [1, 3]].mean(1)], 1)
        else:
            m = tgt[there].float()
            middle = torch.stack([(m.sum(1) * torch.arange(W)).sum(1), (m.sum(2) * torch.arange(H)).sum(1)], 1)
            middle /= m.flatten(1).sum(1).clamp(min=1e-6)[:, None]

        def far() -> np.ndarray:  # a stop of the camera: (x, y, log of the zoom)
            return np.array([W * _uniform((0.45, 0.55)), H * _uniform((0.45, 0.55)), math.log(_uniform((1.0, 1.4)))])

        def near(j: int) -> np.ndarray:
            z = _uniform((math.log(2.0), math.log(v.closeup_zoom)))
            return np.array([float(middle[j, i]) + _uniform((-0.25, 0.25)) * side * math.exp(-z) for i, side in enumerate((W, H))] + [z])

        j = _randint(0, len(there) - 1)
        beside = (middle - middle[j]).norm(dim=1).argsort()[1:4].tolist()
        kind = _rand()
        if kind < 0.45 or not beside:
            stops = [far(), near(j)]
        elif kind < 0.70:
            stops = [far(), near(j), near(beside[_randint(0, len(beside) - 1)])]
        elif kind < 0.85:
            stops = [far(), near(j), far()]
        else:
            stops = [near(j), far()]
        when = [0.0, 1.0] if len(stops) == 2 else [0.0, _uniform((0.35, 0.65)), 1.0]
        pace = [math.exp(_uniform((-0.6, 0.6))) for _ in stops]
        frames, shapes, visible = [], [], []
        for t in range(v.frames):
            at = t / (v.frames - 1)
            leg = 0 if len(stops) == 2 or at < when[1] else 1
            along = min(max((at - when[leg]) / (when[leg + 1] - when[leg]), 0.0), 1.0) ** pace[leg]
            x, y, z = (1 - along) * stops[leg] + along * stops[leg + 1]
            w, h = W / math.exp(z), H / math.exp(z)
            x0 = int(min(max(x + _uniform((-0.02, 0.02)) * w - w / 2, 0.0), W - w))
            y0 = int(min(max(y + _uniform((-0.02, 0.02)) * h - h / 2, 0.0), H - h))
            x1, y1 = min(max(int(x0 + w), x0 + 2), W), min(max(int(y0 + h), y0 + 2), H)
            k = min(Ho / (y1 - y0), Wo / (x1 - x0))
            h, w = min(Ho, max(1, round((y1 - y0) * k))), min(Wo, max(1, round((x1 - x0) * k)))
            frame = self._mean.expand(3, Ho, Wo).clone()
            frame[:, :h, :w] = F.interpolate(img[None, :, y0:y1, x0:x1], (h, w), mode="bilinear", antialias=True, align_corners=False)[0]
            if boxes:
                cut = tgt - tgt.new_tensor([x0, y0, x0, y0])
                cut[:, [0, 2]], cut[:, [1, 3]] = cut[:, [0, 2]].clamp(0, x1 - x0), cut[:, [1, 3]].clamp(0, y1 - y0)
                visible.append(_fraction(_box_area(cut), whole))
                own = cut * k
            else:
                cut, own = tgt[:, y0:y1, x0:x1], torch.zeros(len(tgt), Ho, Wo)
                visible.append(_fraction(_mass(cut), whole))
                how = {"mode": "area"} if k < 1 else {"mode": "bilinear", "align_corners": False}
                own[:, :h, :w] = F.interpolate(cut[None].float(), (h, w), **how)[0]
            frames.append(frame.clamp_(0.0, 1.0))
            shapes.append(own)
        return {"frames": torch.stack(frames), "shapes": shapes, "visible": visible,
                "flipped": torch.full((len(labels),), flip)}

    # ------------------------------------------------------------------------------------------------ the clip

    def clip(self, image, target, labels, attrs, *, weights=None, sampler=None, out_hw: tuple[int, int] | None = None) -> dict:
        """The frames of a clip of a photo (its image, target, labels and attributes as :meth:`__call__` takes them):
        ``frames`` ``(T, 3, h, w)``, normalised; per frame, ``shapes`` (the masks or boxes of every instance of the clip, of
        no mass or area where it is not seen) and ``visible``, the share of each one in view; and of every instance,
        ``labels``, ``attrs`` and ``flipped``. ``sampler``: another photo, for ``paste_prob``."""
        v, boxes = self.video, isinstance(target, tv_tensors.BoundingBoxes)
        out_hw = out_hw or (self.imgsz, self.imgsz)
        img, tgt = _as_tensor(image), _as_tensor(target)
        tgt = tgt if boxes else _as_mask(tgt)
        if _coin(v.closeup_prob) and self._any(labels):
            clip = {**self._inspect(img, tgt, labels, out_hw, boxes), "labels": labels, "attrs": dict(attrs), "boxes": boxes}
            return self._lit(clip, out_hw)
        img, tgt, hw, fwd, info = self._place(
            img, tgt, out_hw, self._instance_weights(weights, labels), boxes, with_focus=self._any(labels),
            zoom_ok=self._zoom_ok(tgt, attrs, boxes, labels, img.shape[-2:]))
        y0, x0 = info["origin"]
        base = fwd if fwd is not None else _translate(-x0, -y0)
        moves = self._camera(hw, out_hw, base, boxes)
        seen = [self._crop(img, tgt, boxes, hw, out_hw, (y0, x0), fwd if m is None else m @ base) for m in moves]
        clip = {"frames": torch.stack([f for f, _, _ in seen]), "shapes": [s for _, s, _ in seen],
                "visible": [x for _, _, x in seen], "labels": labels, "attrs": dict(attrs), "flipped": info["flipped"],
                "boxes": boxes}
        if sampler is not None and _coin(v.paste_prob):
            self._paste(clip, sampler)
        if _coin(v.occlude_prob):
            self._pass_by(clip)
        frames = clip["frames"]
        if _coin(v.motion_blur_prob):
            open_for, centre = _uniform((0.2, 0.7)), np.array([[out_hw[1] / 2.0, out_hw[0] / 2.0]])
            at = [m if m is not None else np.eye(3) for m in moves]
            for t in range(len(frames)):  # how the middle of the frame moves until the next one (the last: since the one before)
                a, b = (t, t + 1) if t + 1 < len(frames) else (t - 1, t)
                move = (_apply_h(at[b] @ np.linalg.inv(at[a]), centre) - centre)[0] * open_for
                move *= min(1.0, _LONGEST_SMEAR / max(float(np.abs(move).max()), 1e-6))
                frames[t] = _smear(frames[t], *move)
        return self._lit(clip, out_hw)

    def _lit(self, clip: dict, out_hw: tuple[int, int]) -> dict:
        """``clip`` with the light of each frame and the photo's augmentation of colour, the same in all of them."""
        v, frames = self.video, clip["frames"]
        if v.light > 0:  # the brightness and, less, the white balance
            gain = 1.0 + v.light * (torch.rand(len(frames), 1, 1, 1) * 2 - 1) + 0.25 * v.light * (torch.rand(len(frames), 3, 1, 1) * 2 - 1)
            frames = (frames * gain).clamp_(0.0, 1.0)

        def occupied() -> torch.Tensor:
            return torch.stack([self._occupied(s, clip["boxes"], out_hw) for s in clip["shapes"]]).any(0)

        clip["frames"] = self._finalize(frames, occupied if self.cfg.erasing_avoid_instances else None)
        return clip


class CocoClips(CocoInstanceSeg):
    """Clips made of the photos of a COCO file (:mod:`eomt.data.clips`), one of each photo: masks, or with ``boxes=True``
    the annotations' boxes alone.

    Item: ``[(image, masks or boxes, classes, attributes, region map or None, ids), ...]``, one per frame, as
    :class:`~eomt.data.coco.CocoInstanceSeg` gives a photo plus ``ids``, which instance of the clip each one is (the same
    number in every frame that shows it). ``video``: a :class:`VideoConfig` or a mapping of its fields.

    ``seed`` fixes every clip and ``augment=False`` leaves out the photo's own augmentation, but for a scale from the
    whole photo to 1.5x it, for something to come in and leave (validation); ``limit``: that many of the photos, evenly
    spread over the file."""

    def __init__(self, img_dir, json_file, imgsz: int = 644, *, video: VideoConfig | dict | None = None, boxes: bool = False,
                 aug: AugConfig | dict | None = None, seed: int | None = None, augment: bool = True,
                 limit: int | None = None, **kw):
        self.boxes, self.seed = boxes, seed
        self.video = video if isinstance(video, VideoConfig) else VideoConfig(**(video or {}))
        if not augment:
            aug = AugConfig.resolve(aug, min_scale=1.0, max_scale=1.5, ignore_px=0.0, **dict.fromkeys(_PROB_FIELDS, 0.0))
        super().__init__(img_dir, json_file, imgsz, aug=aug, **kw)
        self.transform = ClipAugment(imgsz, self.aug, self.video)
        self._chosen = None
        if limit is not None and limit < len(self.ids):
            self._chosen = np.linspace(0, len(self.ids) - 1, limit).round().astype(int).tolist()

    def at_imgsz(self, imgsz: int, aug: AugConfig | None = None) -> CocoClips:
        view = super().at_imgsz(imgsz, aug)
        progress = view.transform.progress
        view.transform = ClipAugment(imgsz, view.aug, self.video)
        view.transform.progress = progress
        return view

    def __len__(self) -> int:
        return len(self.ids) if self._chosen is None else len(self._chosen)

    def __getitem__(self, i: int) -> list[tuple]:
        if i >= len(self):
            raise IndexError(i)
        idx = i if self._chosen is None else self._chosen[i]
        if self.seed is None:
            return self._clip(idx)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed * 100_003 + i)
            return self._clip(idx)

    def _clip(self, idx: int) -> list[tuple]:
        out_hw = tuple(self.canvas[idx].tolist()) if self.canvas is not None else (self.imgsz, self.imgsz)
        image, target, labels, attrs, keys = self._load_raw(idx)
        empty = not bool((labels >= 0).any())
        for _ in range(1 if empty else 3):  # a crop may leave out every instance
            clip = self.transform.clip(image, target, labels, attrs, weights=None if empty else self._instance_weights(keys),
                                       sampler=self._sample_other if self.video.paste_prob > 0 else None, out_hw=out_hw)
            frames = self._frames(clip)
            if any(len(f[2]) for f in frames):
                return frames
        if empty:
            return frames
        # the photo as it is, that does not move
        img, shapes = self._fallback_transform(image, target)
        shapes, img = torch.as_tensor(shapes).float(), img[..., :out_hw[0], :out_hw[1]]
        n, t = len(labels), self.video.frames
        shapes = shapes if self.boxes else shapes[..., :out_hw[0], :out_hw[1]]
        return self._frames({"frames": img[None].expand(t, -1, -1, -1).clone(), "shapes": [shapes] * t, "labels": labels,
                             "visible": [torch.ones(n)] * t, "attrs": attrs, "flipped": torch.zeros(n, dtype=torch.bool)})

    def _frames(self, clip: dict) -> list[tuple]:
        """The frames of a clip, each with the instances it shows."""
        labels, ids, out, c = clip["labels"], torch.arange(len(clip["labels"])), [], self.aug
        for img, shapes, visible in zip(clip["frames"], clip["shapes"], clip["visible"]):
            attrs = _follow_aug(self.aux_specs, clip["attrs"], {"visible": visible, "flipped": clip["flipped"]})
            keep, region = self._targets(shapes, labels, img.shape[-2:], c.min_mask_mass, c.ignore_px)
            shapes = _norm_cxcywh(shapes, img.shape[-2:]) if self.boxes else shapes
            out.append((img, shapes[keep].float(), labels[keep], {k: a[keep] for k, a in attrs.items()}, region, ids[keep]))
        return out


def collate_clips(batch: list[list[tuple]]):
    """A batch of clips as one of photos, the frames of each clip in a row: ``(pixel_values, mask or box labels,
    class_labels, aux_labels, frames, inst_ids, extras)``, with ``frames`` the frames of a clip, ``inst_ids[b]`` which
    instance of its clip each target of photo ``b`` is and ``extras`` as :func:`~eomt.data.coco.collate_train`'s or None."""
    photos = [f for clip in batch for f in clip]
    pixels, shapes, classes, attrs, *extras = collate_train(photos)
    return pixels, shapes, classes, attrs, len(batch[0]), [f[5] for f in photos], extras[0] if extras else None


__all__ = ["VideoConfig", "ClipAugment", "CocoClips", "collate_clips"]
