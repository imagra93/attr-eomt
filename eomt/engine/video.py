"""A model trained on video (``train(mode="video")``) at work: :class:`Tracker` follows the objects of a video frame by
frame, :func:`track` runs it over a file, and :func:`evaluate_clips` scores it on clips whose objects are known.

There is no tracker apart from the model: each query starts a frame from what it was at the end of the one before
(:attr:`eomt.model.EoMTEncoder.propagate`), so an object stays with its query, and its query is its identity."""

from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

from .._log import LOG
from ..box_loss import box_cxcywh_to_xyxy
from ..data.clips import collate_clips
from ..data.coco import init_worker
from ..loss import upsample_logits
from ..postprocess import is_iou_aware, query_scores
from ..preprocess import open_image, rect_inputs
from ..progress import progress
from ..visualize import draw_instances
from .distributed import shard, sum_over_processes
from .predict import _amp_dtype, _postprocess, _preprocess, _size, _sources, _stack, _to_cpu
from .validate import LOADER_TIMEOUT, _autocast, _greedy_pairs, _in_ignore, _shape_iou, binarize_gt


def _check(model) -> None:
    if not getattr(model, "propagate", False):
        raise ValueError("this model does not follow objects from frame to frame: train it on video first, "
                         "EoMT(checkpoint).train(data, mode='video')")


class Tracker:
    """The objects of a video, frame by frame: ``tracker(frame)`` gives what :func:`~eomt.engine.predict.predict_image` gives
    of a photo (a PIL image or an RGB ``(H, W, 3)`` uint8 array), on the CPU, and ``track_ids`` ``(N,)``, who each object
    is: the same number in every frame that shows it. The memory of the frames before is the tracker's: one for each video
    (or :meth:`reset` between them), and the frames in their order.

    ``max_gap``: an object that comes back within that many frames is the same one; after them, whatever its query finds
    is a new one. The rest as in :meth:`eomt.EoMT.predict`. The blocks run in PyTorch (or ``compile("torch")``): the
    TensorRT engines are of photos."""

    def __init__(self, model, *, conf_thres: float = 0.3, max_det: int = 100, mask_thresh: float = 0.5,
                 score: str = "quality", imgsz: int | None = None, amp: bool | str = "auto", max_gap: int = 30):
        _check(model)
        if max_gap < 1:
            raise ValueError(f"max_gap={max_gap}: a number of frames, 1 or more")
        self.model, self.max_gap = model.eval(), int(max_gap)
        self.imgsz = int(imgsz if imgsz is not None else model.image_size)
        self._keep = dict(conf_thres=conf_thres, max_det=max_det, mask_thresh=mask_thresh, score=score)
        self._amp = amp
        self.reset()

    def reset(self) -> None:
        """Forget everything: the next frame is the first of another video."""
        self.frame, self._memory, self._ids, self._next = 0, None, {}, 0

    @torch.no_grad()
    def __call__(self, frame) -> dict:
        model, device = self.model, next(self.model.parameters()).device
        prepared = _preprocess(model, frame, self.imgsz, bool(getattr(model, "preprocess_letterbox", True)), device)
        (_, x, metas), = rect_inputs(_stack([prepared], device), [prepared[1]], model)
        dtype = _amp_dtype(device, self._amp)
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            out = type(model).forward(model, x, memory=self._memory)
        self._memory = out["memory"]
        k = self._keep
        result = _postprocess(model, out, 0, _size(frame), metas[0], k["conf_thres"], k["max_det"], k["mask_thresh"], k["score"])
        result = _to_cpu(result)
        result["track_ids"] = torch.tensor([self._id(q) for q in result["query_idx"].tolist()], dtype=torch.long)
        result["frame"] = self.frame
        self.frame += 1
        return result

    def _id(self, query: int) -> int:
        """The identity of what ``query`` finds in this frame: what it was, if it was seen lately, or a new one."""
        known = self._ids.get(query)
        if known is None or self.frame - known[1] > self.max_gap:
            known = (self._next, self.frame)
            self._next += 1
        self._ids[query] = (known[0], self.frame)
        return known[0]


_VIDEOS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}


def _cv2():
    try:
        import cv2
    except ImportError as e:
        raise ImportError('video files need OpenCV: pip install "attr-eomt[track]" (or give the frames themselves)') from e
    return cv2


def _frames(source):
    """``(frames, frames a second or None)`` of a video file, a folder or a list of images (in order), or any iterable of
    frames (PIL images or RGB arrays)."""
    if isinstance(source, (str, Path)) and Path(source).suffix.lower() in _VIDEOS:
        cv2 = _cv2()
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise FileNotFoundError(f"{source}: no video that can be read")

        def read():
            try:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        return
                    yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            finally:
                cap.release()

        return read(), cap.get(cv2.CAP_PROP_FPS) or None
    if isinstance(source, Iterable) and not isinstance(source, (str, list, tuple, np.ndarray)):
        return iter(source), None  # as they come: a camera
    return (open_image(x) if isinstance(x, Path) else x for x in _sources(source)), None


def track(model, source, *, plot: bool = False, save: str = "runs/track", fps: float | None = None, verbose: bool = True,
          alpha: float = 0.35, show_scores: bool = False, **kw):
    """Follow the objects of a video: a generator of one :class:`Tracker` result a frame. ``source``: a video file (needs
    OpenCV, the ``track`` extra), a folder of images or a list of them, or any iterable of frames, such as a camera's.
    ``plot``: also write ``<save>/<name>.mp4`` with each object in a colour of its own (``fps``: the video's, else 10), as
    the results are read. ``kw``: the :class:`Tracker`'s."""
    tracker = Tracker(model, **kw)
    frames, own = _frames(source)
    names, aux = model.names, {s.name: s.names for s in model.aux_specs}
    writer = dst = None
    t0 = time.perf_counter()
    try:
        for frame in frames:
            result = tracker(frame)
            if plot:
                image = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame))
                ids = result["track_ids"].tolist()
                drawn = np.asarray(draw_instances(image.convert("RGB"), result, names=names, aux_names=aux or None, alpha=alpha,
                                                  show_scores=show_scores, color_ids=ids, label_prefix=[f"#{i}" for i in ids]))
                cv2 = _cv2()
                if writer is None:
                    stem = Path(source).stem if isinstance(source, (str, Path)) else "video"
                    dst = Path(save) / f"{stem}.mp4"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shape = drawn.shape[1::-1]
                    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps or own or 10.0, shape)
                drawn = drawn if drawn.shape[1::-1] == shape else cv2.resize(drawn, shape)
                writer.write(cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR))
                result["plot_path"] = str(dst)
            yield result
    finally:
        if writer is not None:
            writer.release()
        if verbose and tracker.frame:
            s = time.perf_counter() - t0
            LOG.info(f"[track] {tracker.frame} frames, {tracker._next} objects, {tracker.frame / s:.1f} frames/s"
                     + (f" -> {dst}" if dst else ""))


# ---------------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------------

#: What :func:`evaluate_clips` measures, each for the frames in a row and (``_alone``) one by one.
_CLIP_KEYS = ("idf1", "f1", "kept", "new", "flicker")


def clip_metric_keys() -> list[str]:
    """The keys of :func:`evaluate_clips`."""
    return [f"clips/{k}{m}" for m in ("", "_alone") for k in _CLIP_KEYS]


class ClipScores:
    """The counts behind the metrics of :func:`evaluate_clips`, one clip after another: :meth:`add` each frame's
    detections, :meth:`close` the clip."""

    #: matched detections; detections; instances; matched with the identity right; (same query as before, times seen
    #: again); (found in their first frame, instances that come in after the clip's first); (found in one of two frames in
    #: a row and not in the other, times seen in two)
    names = ("tp", "det", "gt", "idtp", "same", "again", "found", "came", "flips", "twice")

    def __init__(self) -> None:
        self.n = dict.fromkeys(self.names, 0)
        self._open()

    def _open(self) -> None:
        self._t, self._overlap, self._last, self._seen, self._before = 0, {}, {}, set(), {}

    def add(self, queries: list[int], ids: list[int], iou: np.ndarray, gate: float = 0.5) -> None:
        """A frame: the queries of its detections, the identities of its instances and the IoU of each pair, 0 where their
        classes differ."""
        n = self.n
        n["det"] += len(queries)
        n["gt"] += len(ids)
        for d, g in zip(*np.nonzero(iou >= gate)):
            pair = ids[g], queries[d]
            self._overlap[pair] = self._overlap.get(pair, 0) + 1
        at = {ids[g]: queries[d] for d, g in _greedy_pairs(iou, gate)}
        n["tp"] += len(at)
        for i in ids:
            if i not in self._seen and self._t:
                n["came"] += 1
                n["found"] += i in at
            self._seen.add(i)
        both = [i for i in ids if i in self._before]
        n["twice"] += len(both)
        n["flips"] += sum(self._before[i] != (i in at) for i in both)
        self._before = {i: i in at for i in ids}
        for i, q in at.items():
            if i in self._last:
                n["again"] += 1
                n["same"] += self._last[i] == q
            self._last[i] = q
        self._t += 1

    def close(self) -> None:
        """The clip is over: each query goes to the instance that keeps the most of it (IDF1)."""
        if self._overlap:
            rows, cols = ({v: k for k, v in enumerate(sorted({p[i] for p in self._overlap}))} for i in (0, 1))
            m = np.zeros((len(rows), len(cols)))
            for (i, q), count in self._overlap.items():
                m[rows[i], cols[q]] = count
            self.n["idtp"] += int(m[linear_sum_assignment(-m)].sum())
        self._open()

    @staticmethod
    def metrics(n: dict) -> dict[str, float]:
        def share(a, b):
            return a / b if b else float("nan")

        return {"idf1": share(2 * n["idtp"], n["det"] + n["gt"]), "f1": share(2 * n["tp"], n["det"] + n["gt"]),
                "kept": share(n["same"], n["again"]), "new": share(n["found"], n["came"]),
                "flicker": share(n["flips"], n["twice"])}


@torch.no_grad()
def evaluate_clips(model, clips, *, device, num_workers: int = 4, amp: bool = False, conf_thres: float = 0.3,
                   score: str = "quality", max_det: int = 100, iou_gate: float = 0.5, verbose: bool = True) -> dict[str, float]:
    """Score a model as a tracker on ``clips`` (:class:`~eomt.data.clips.CocoClips` with a seed), whose objects and
    identities are known. A detection (what inference keeps: ``conf_thres`` by ``score``) is right when its class is and its
    mask, or box, has an IoU of ``iou_gate`` with the instance's; who it is, is its query:

    * ``clips/idf1``: detection and identity at once (IDF1): the F1 of the detections, each right only if its query is the
      one that goes with that instance over the clip;
    * ``clips/f1``: the detections alone, whoever they are: what identity could reach;
    * ``clips/kept``: of the times an instance is found again, those at the query it had the last time;
    * ``clips/new``: of the instances that come in after the first frame, those found at once;
    * ``clips/flicker``: of the times an instance is in two frames in a row, those it is found in one and not in the other
      (the lower the better).

    ``..._alone``: the same with each frame as a photo, without memory: what the queries of a model of photos keep by
    themselves."""
    device = torch.device(device) if not isinstance(device, torch.device) else device
    model.eval()
    boxed, aware = getattr(model, "family", "instance") == "detect", is_iou_aware(model)
    if boxed != clips.boxes:
        raise ValueError(f"the clips have {'boxes' if clips.boxes else 'masks'} and the model gives "
                         f"{'boxes' if boxed else 'masks'}: CocoClips(boxes={boxed})")
    modes = ("alone", "clip") if getattr(model, "propagate", False) else ("alone",)
    scores = {m: ClipScores() for m in modes}
    loader = DataLoader(shard(clips), batch_size=1, shuffle=False, num_workers=num_workers, collate_fn=collate_clips,
                        timeout=LOADER_TIMEOUT if num_workers > 0 else 0, worker_init_fn=init_worker)
    for pixels, shapes, classes, _, frames, ids, extras in progress(loader, desc="val-clips", unit="clip", leave=False,
                                                                    disable=not verbose):
        pixels, hw = pixels.to(device), tuple(pixels.shape[-2:])
        side = torch.tensor([hw[1], hw[0]] * 2, device=device)
        gt = [box_cxcywh_to_xyxy(s.to(device)) * side if boxed else binarize_gt(s.to(device)) for s in shapes]
        with _autocast(device, amp):
            trunk = model.eomt.encode_trunk(pixels)
        for mode in modes:
            with _autocast(device, amp):
                out = model(pixels, trunk=trunk, **({"clip": frames} if mode == "clip" else {}))
            for t in range(len(pixels)):
                masks, quality = out.get("masks_queries_logits"), out.get("quality_logits")
                p, cls = query_scores(out["class_queries_logits"][t], None if boxed else masks[t],
                                      None if quality is None else quality[t], score=score, iou_aware=aware)
                sel = (p >= conf_thres).nonzero().flatten()
                sel = sel[p[sel].sort(descending=True, stable=True).indices[:max_det]]
                found = (box_cxcywh_to_xyxy(out["pred_boxes"][t, sel].float()) * side if boxed
                         else upsample_logits(masks[t, sel].float(), hw) > 0)
                if extras is not None:  # what lies in a region left out does not count
                    sure = ~_in_ignore(found, extras["ignore"][t]).to(device)
                    sel, found = sel[sure], found[sure]
                iou = _shape_iou(found, gt[t])
                iou[cls[sel].cpu().numpy()[:, None] != classes[t].numpy()[None]] = 0.0
                scores[mode].add(sel.tolist(), ids[t].tolist(), iou, iou_gate)
            scores[mode].close()
            del out
    counts = sum_over_processes({m: s.n for m, s in scores.items()})
    if counts is None:
        return {}
    out = {m: ClipScores.metrics(n) for m, n in counts.items()}
    return {f"clips/{k}{'_alone' if m == 'alone' else ''}": out[m if m in out else "alone"][k]
            for m in ("clip", "alone") for k in _CLIP_KEYS}


__all__ = ["Tracker", "track", "evaluate_clips", "ClipScores", "clip_metric_keys"]
