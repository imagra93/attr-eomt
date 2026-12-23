"""A model at work on a video: :class:`Tracker` follows the objects frame by frame, :func:`track` runs it over a file, and
:func:`evaluate_clips` scores it on clips whose objects are known.

Who is who comes from the model itself: what an object's query ends a frame as (the embedding that the class and attribute
heads read) is the object's mark, and what comes back is known by it (:class:`_Objects`). A model trained on video
(``train(mode="video")``) also starts each query from what it was at the end of the frame before
(:attr:`eomt.model.EoMTEncoder.propagate`), and flickers less."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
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
from ..postprocess import aux_result, is_iou_aware, query_scores
from ..preprocess import open_image, rect_inputs
from ..progress import progress
from ..visualize import draw_instances
from .distributed import shard, sum_over_processes
from .predict import _amp_dtype, _aux_scopes, _postprocess, _preprocess, _size, _sources, _stack, _to_cpu
from .validate import LOADER_TIMEOUT, _autocast, _greedy_pairs, _in_ignore, _shape_iou, binarize_gt


#: How the finds of a frame are given to the objects of a video (:class:`_Objects`). How alike the embeddings are counts most;
#: ``_AGREE`` is the power of how well the attributes agree, ``_THERE`` what being where it was a moment ago (``_RECENT``
#: frames) adds, times the IoU; under ``_ALIKE`` in all it is another object. Of two objects as alike, the one seen for longer
#: goes first, by up to ``_KNOWN``: a find that was double for a moment stays who it was. The choice is flat around these: 0.4
#: to 0.6 of ``_ALIKE``, 0 to 1 of ``_THERE`` and 0.1 to 0.4 of ``_KNOWN`` give the same.
_ALIKE, _AGREE, _THERE, _RECENT, _KNOWN = 0.5, 0.5, 0.3, 30, 0.2
#: What each frame leaves of an object's embedding of before.
_FADE = 0.9
#: The overlaps are measured on masks of about this many pixels a side.
_GRID = 320


@dataclass
class _Object:
    """An object of a video: its class, the running sum of its embeddings, per attribute the sum of the logarithms of its
    probabilities and their number, the frames it was seen in, the last of them and where it was there."""

    cls: int
    embed: np.ndarray | float = 0.0
    attrs: dict = field(default_factory=dict)
    seen: int = 0
    last: int = -1
    shape: torch.Tensor | None = None

    def add(self, frame: int, shape: torch.Tensor, embed: np.ndarray, attrs: dict[str, np.ndarray]) -> None:
        self.embed = _FADE * self.embed + embed
        for name, p in attrs.items():
            if p.any():  # zeros: not an attribute of its class
                self.attrs[name] = self.attrs.get(name, 0.0) + np.append(np.log(p + 1e-4), 1.0)
        self.seen, self.last, self.shape = self.seen + 1, frame, shape

    def attribute(self, name: str, values: int) -> np.ndarray:
        """Its probabilities, by all the frames it was seen in: their geometric mean, so that a frame that is sure counts and
        one that is not hardly does. An attribute is of the object, not of the frame: which side of its subject a part is on
        shows from afar, and not in a close-up. Zeros if it has none."""
        logs = self.attrs.get(name)
        if logs is None:
            return np.zeros(values)
        p = np.exp((logs[:-1] - logs[:-1].max()) / logs[-1])
        return p / p.sum()


class _Objects:
    """Who is who in a video: the memory that goes from one frame to the next, and the objects seen so far, each with the
    average of its embedding (what its query ended each frame as) and of its attributes, and where it was last.

    :meth:`take` gives each find to an object of its class: the one that is most like it (the cosine of the embeddings,
    times how well the attributes agree) and, if it was just seen, that lies where it was; all the finds of a frame at once,
    so that two never go to the same one. The query is no clue: one that remembers an object can end on another beside it,
    and what comes back after something hid it may come at any query.

    Two queries can come to remember the same object, and then neither lets go of it. Of the finds of a class that overlap by
    ``same_iou`` or more, only that of the query that has held something for longest stays (then the best score), and the
    other queries forget: they look at the next frame as at a photo."""

    def __init__(self, max_gap: int | None = None, same_iou: float = 0.7):
        self.max_gap, self.same_iou = max_gap, same_iou
        self.frame, self.memory = 0, None
        self.objects: list[_Object] = []
        self._since: dict[int, tuple[int, int]] = {}  # query -> the first and the last frame of what it holds

    def take(self, queries: list[int], classes: list[int], shapes: torch.Tensor, embed: torch.Tensor,
             memory: torch.Tensor | None = None, attrs: dict[str, torch.Tensor] | None = None) -> tuple[list[int], list[int]]:
        """A frame's finds, the best first: ``shapes`` their masks or ``xyxy`` boxes, ``embed`` ``(N, hidden)``, ``attrs`` the
        probabilities ``(N, K)`` of each attribute (a row of zeros: it has none), and the frame's ``memory`` ``(1, Q, hidden)``.
        Returns the places of those that stay, and who each of them is (a place in ``objects``)."""
        if shapes.dim() == 3:
            step = max(1, round(max(shapes.shape[-2:]) / _GRID))
            shapes = shapes[:, ::step, ::step]
        keep = self._once(queries, classes, shapes)
        now = {q: (self._since[q][0] if self._lately(q) else self.frame, self.frame) for q in (queries[k] for k in keep)}
        copies = [q for q in queries if q not in now]
        self._since = {**{q: v for q, v in self._since.items() if self._lately(q) and q not in copies}, **now}
        if memory is not None and copies:
            memory = memory.clone()
            memory[0, copies] = 0
        self.memory = memory

        def of(x: torch.Tensor) -> np.ndarray:
            return x[torch.tensor(keep, dtype=torch.long, device=x.device)].float().cpu().numpy()

        embed, attrs = _unit(of(embed)), {name: of(p) for name, p in (attrs or {}).items()}
        shapes = shapes[torch.tensor(keep, dtype=torch.long, device=shapes.device)]
        who = self._who([classes[k] for k in keep], shapes, embed, attrs)
        for k, i in enumerate(who):
            if i < 0:  # one never seen
                who[k] = i = len(self.objects)
                self.objects.append(_Object(classes[keep[k]]))
            self.objects[i].add(self.frame, shapes[k], embed[k], {name: p[k] for name, p in attrs.items()})
        self.frame += 1
        return keep, who

    def attributes(self, who: list[int], name: str, values: int) -> np.ndarray:
        """The probabilities ``(N, values)`` of an attribute of each object of ``who`` (:meth:`_Object.attribute`)."""
        return np.stack([self.objects[i].attribute(name, values) for i in who])

    def _lately(self, query: int) -> bool:
        return query in self._since and self.frame - self._since[query][1] <= _RECENT

    def _once(self, queries: list[int], classes: list[int], shapes: torch.Tensor) -> list[int]:
        """The places of the finds without those that repeat another one."""
        if self.same_iou >= 1 or len(set(classes)) == len(classes):
            return list(range(len(queries)))
        iou, since = _shape_iou(shapes, shapes), [self._since[q][0] if self._lately(q) else self.frame for q in queries]
        keep: list[int] = []
        for k in sorted(range(len(queries)), key=since.__getitem__):
            if not any(classes[k] == classes[j] and iou[k, j] >= self.same_iou for j in keep):
                keep.append(k)
        return sorted(keep)

    def _who(self, classes: list[int], shapes: torch.Tensor, embed: np.ndarray, attrs: dict[str, np.ndarray]) -> list[int]:
        """The object each find is (a place in ``objects``), or -1: one never seen."""
        who = [-1] * len(classes)
        old = [i for i, o in enumerate(self.objects) if self.max_gap is None or self.frame - o.last <= self.max_gap]
        if not classes or not old:
            return who
        objects = [self.objects[i] for i in old]
        like = embed @ _unit(np.stack([o.embed for o in objects])).T
        for name, p in attrs.items():
            like = like * _agreement(p, np.stack([o.attribute(name, p.shape[1]) for o in objects])) ** _AGREE
        near = [j for j, o in enumerate(objects) if self.frame - o.last <= _RECENT and o.shape.shape == shapes.shape[1:]]
        if near:
            like[:, near] += _THERE * _shape_iou(shapes, torch.stack([objects[j].shape for j in near]))
        like[np.array(classes)[:, None] != np.array([o.cls for o in objects])[None]] = -1.0
        seen = np.array([o.seen for o in objects], float)
        for k, j in zip(*linear_sum_assignment(-(like + _KNOWN * seen / (seen + 5)))):
            if like[k, j] >= _ALIKE:
                who[k] = old[j]
        return who


def _unit(x: np.ndarray) -> np.ndarray:
    """The rows of ``x`` with length 1."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _agreement(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """How well each row of probabilities of ``p`` ``(N, K)`` agrees with each of ``q`` ``(M, K)``, whatever they add up to:
    1 if both are sure of the same value, near 0 if of another one, and 1 where one says nothing (zeros)."""
    best = p.max(1)[:, None] * q.max(1)[None]
    return np.where(best > 0, np.clip((p @ q.T) / np.maximum(best, 1e-12), 1e-6, 1.0), 1.0)


class Tracker:
    """The objects of a video, frame by frame: ``tracker(frame)`` gives what :func:`~eomt.engine.predict.predict_image` gives
    of a photo (a PIL image or an RGB ``(H, W, 3)`` uint8 array), on the CPU, and ``track_ids`` ``(N,)``, who each object
    is: the same number in every frame that shows it, also when it comes back after something hid it or it left the frame.
    What was seen before is the tracker's: one for each video (or :meth:`reset` between them), and the frames in their order.

    A model trained on video also remembers from one frame to the next, and flickers less; one of photos looks at each frame
    as at a photo, and its objects are told apart all the same.

    ``max_gap``: the frames an object can be away and still be the same one (None: the whole video). ``same_iou``: two finds of
    a class with that IoU are one object, and only one stays (1: both do). ``average``: the categorical attributes (``aux``)
    are the object's, by all the frames it was seen in so far (False: this frame's alone); the regressed ones are always the
    frame's. The rest as in :meth:`eomt.EoMT.predict`. The blocks run in PyTorch (or ``compile("torch")``): the TensorRT
    engines are of photos."""

    def __init__(self, model, *, conf_thres: float = 0.3, max_det: int = 100, mask_thresh: float = 0.5,
                 score: str = "quality", imgsz: int | None = None, amp: bool | str = "auto", max_gap: int | None = None,
                 same_iou: float = 0.7, average: bool = True):
        if max_gap is not None and max_gap < 1:
            raise ValueError(f"max_gap={max_gap}: a number of frames, 1 or more, or None")
        if not 0 < same_iou <= 1:
            raise ValueError(f"same_iou={same_iou}: an IoU, over 0 and up to 1 (off)")
        self.model, self.max_gap, self.same_iou = model.eval(), max_gap, float(same_iou)
        self.average = bool(average)
        self.remembers = bool(getattr(model, "propagate", False))
        self.imgsz = int(imgsz if imgsz is not None else model.image_size)
        self._keep = dict(conf_thres=conf_thres, max_det=max_det, mask_thresh=mask_thresh, score=score)
        self._amp = amp
        self.reset()

    def reset(self) -> None:
        """Forget everything: the next frame is the first of another video."""
        self._objects = _Objects(self.max_gap, self.same_iou)

    @property
    def frame(self) -> int:
        """The frames seen."""
        return self._objects.frame

    @property
    def objects(self) -> int:
        """The objects seen, each once."""
        return len(self._objects.objects)

    @torch.no_grad()
    def __call__(self, frame) -> dict:
        model, device = self.model, next(self.model.parameters()).device
        prepared = _preprocess(model, frame, self.imgsz, bool(getattr(model, "preprocess_letterbox", True)), device)
        (_, x, metas), = rect_inputs(_stack([prepared], device), [prepared[1]], model)
        dtype = _amp_dtype(device, self._amp)
        with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            out = type(model).forward(model, x, **({"memory": self._objects.memory} if self.remembers else {}))
        k, at = self._keep, self.frame
        result = _postprocess(model, out, 0, _size(frame), metas[0], k["conf_thres"], k["max_det"], k["mask_thresh"],
                              k["score"])
        queries = result["query_idx"]
        keep, who = self._objects.take(
            queries.tolist(), result["classes"].tolist(), result["masks" if "masks" in result else "boxes"],
            out["query_embed"][0, queries], out.get("memory"), {n: v["probs"] for n, v in (result.get("aux") or {}).items()})
        result = _to_cpu(result if len(keep) == len(queries) else _pick(result, keep))
        result["track_ids"], result["frame"] = torch.tensor(who, dtype=torch.long), at
        for name, said in (result.get("aux") or {}).items() if self.average and who else ():
            probs = torch.from_numpy(self._objects.attributes(who, name, said["probs"].shape[1])).to(said["probs"].dtype)
            said["probs"], said["ids"] = probs, torch.where(said["ids"] < 0, said["ids"], probs.argmax(-1))
        return result


def _pick(result, keep: list[int]):
    """The ``keep`` places of every tensor of a result (each has a row for each detection)."""
    if isinstance(result, dict):
        return {k: _pick(v, keep) for k, v in result.items()}
    return result[torch.tensor(keep, dtype=torch.long, device=result.device)] if torch.is_tensor(result) else result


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
            LOG.info(f"[track] {tracker.frame} frames, {tracker.objects} objects, {tracker.frame / s:.1f} frames/s"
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
    mask, or box, has an IoU of ``iou_gate`` with the instance's; who it is, is what a :class:`Tracker` says:

    * ``clips/idf1``: detection and identity at once (IDF1): the F1 of the detections, each right only if its identity is
      the one that goes with that instance over the clip;
    * ``clips/f1``: the detections alone, whoever they are: what identity could reach;
    * ``clips/kept``: of the times an instance is found again, those with the identity it had the last time;
    * ``clips/new``: of the instances that come in after the first frame, those found at once;
    * ``clips/flicker``: of the times an instance is in two frames in a row, those it is found in one and not in the other
      (the lower the better).

    ``..._alone``: the same with each frame as a photo, without memory, and the query as the identity: what the queries of a
    model of photos keep by themselves."""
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
            objects = _Objects() if mode == "clip" else None  # as a Tracker: each frame with what was kept of the one before
            if objects is None:
                with _autocast(device, amp):
                    every = model(pixels, trunk=trunk)
            for t in range(len(pixels)):
                if objects is not None:
                    with _autocast(device, amp):
                        every = model(pixels[t:t + 1], trunk=trunk[t:t + 1], memory=objects.memory)
                out, at = every, 0 if objects is not None else t
                masks, quality = out.get("masks_queries_logits"), out.get("quality_logits")
                p, cls = query_scores(out["class_queries_logits"][at], None if boxed else masks[at],
                                      None if quality is None else quality[at], score=score, iou_aware=aware)
                sel = (p >= conf_thres).nonzero().flatten()
                sel = sel[p[sel].sort(descending=True, stable=True).indices[:max_det]]
                found = (box_cxcywh_to_xyxy(out["pred_boxes"][at, sel].float()) * side if boxed
                         else upsample_logits(masks[at, sel].float(), hw) > 0)
                if extras is not None:  # what lies in a region left out does not count
                    sure = ~_in_ignore(found, extras["ignore"][t]).to(device)
                    sel, found = sel[sure], found[sure]
                who = sel.tolist()
                if objects is not None:
                    heads = out.get("aux_queries_logits") or {}
                    said = aux_result({n: v[at, sel].float().softmax(-1) for n, v in heads.items()}, cls[sel], _aux_scopes(model))
                    keep, who = objects.take(who, cls[sel].tolist(), found, out["query_embed"][at, sel], out["memory"],
                                             {n: v["probs"] for n, v in said.items()})
                    sel, found = sel[keep], found[keep]
                iou = _shape_iou(found, gt[t])
                iou[cls[sel].cpu().numpy()[:, None] != classes[t].numpy()[None]] = 0.0
                scores[mode].add(who, ids[t].tolist(), iou, iou_gate)
            scores[mode].close()
            del out, every
    counts = sum_over_processes({m: s.n for m, s in scores.items()})
    if counts is None:
        return {}
    out = {m: ClipScores.metrics(n) for m, n in counts.items()}
    return {f"clips/{k}{'_alone' if m == 'alone' else ''}": out[m if m in out else "alone"][k]
            for m in ("clip", "alone") for k in _CLIP_KEYS}


__all__ = ["Tracker", "track", "evaluate_clips", "ClipScores", "clip_metric_keys"]
