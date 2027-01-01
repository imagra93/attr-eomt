"""Who is who in a video: :class:`Tracker`, a frame at a time, and :func:`track`, over a file, a folder or a camera.

It takes any checkpoint, of masks or of boxes, and nothing is trained for it. Who is who comes from the model: what a query ends a
frame as, the embedding that its class and attribute heads read, tells a thing from the others, also when it comes back. What is
shown comes from several looks together, not from one; and it goes with the picture, by its optical flow (:mod:`eomt.engine.motion`)."""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from collections.abc import Callable, Collection, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from itertools import repeat
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .._log import LOG
from ..api import _inference_kw, _resolve_imgsz
from ..preprocess import open_image, rect_inputs
from ..progress import progress
from ..visualize import draw_instances
from .motion import Box, Motion, grid_of, masks_of, overlaps, pack, small, unpacked
from .predict import _IMAGE_EXTS, _aux_scopes, _forward, _postprocess, _preprocess, _rgb, _sources, _stack, _to_cpu
from .views import View, Views

#: Who is who: a find is the thing that it is most like, if by ``_ALIKE`` or more: the cosine of their embeddings, times how well their
#: attributes agree to the power ``_AGREE``, and ``_THERE`` times the IoU with where the thing is now. Of two alike, the one seen
#: for longer goes first, by up to ``_KNOWN``: a find that was double for a moment stays who it was.
_ALIKE, _AGREE, _THERE, _KNOWN = 0.5, 0.5, 0.3, 0.2
#: Of each thing it is known where it should be: where the picture took it or, if it left, where the motion of the whole picture would have.
#: A find of one that left counts up to ``_NEAR`` more the nearer it is to there. One far from there counts up to ``_FAR`` less where the model
#: does not tell such things apart: if it is no more like the thing, by ``_MARGIN``, than others that were in the picture with it. Near is
#: within ``_OFF`` of the picture's long side and ``_OWN`` of the thing's: around things with relief, as they are, a camera that comes
#: back finds them that far from where its motion said.
_NEAR, _FAR, _MARGIN, _OFF, _OWN = 0.3, 0.2, 0.05, 0.15, 0.25
#: A find is of a thing of its class, one that has this share (``_CLAIM``) of its votes for it; or, with ``one_place``, of the one that
#: lies where it does, by an IoU of ``_PLACE``, which counts ``_ON`` more.
_CLAIM, _PLACE, _ON = 0.2, 0.5, 0.3
#: ``one_place``: a find is a part of another that says the same if it lies in it by ``_INSIDE``. And two things are one if, after
#: ``_LOOKS`` looks with both or more, they lie on each other by ``same_iou`` on the mean; or if they say the same (``_SAYS``), by
#: ``_LIES``, or one of them by ``_WITHIN`` in the other.
_INSIDE, _LOOKS, _LIES, _WITHIN, _SAYS = 0.6, 4, 0.3, 0.8, 0.5
#: What a look leaves of a thing's embedding of before.
_FADE = 0.9
#: The finds over this share of ``conf_thres`` count for the score of a thing, though they show nothing.
_LOW = 0.2
#: How much of a score of 0 a new thing starts with: one look has to be over 1.5 times ``conf_thres`` to show it at once.
_NEW = 0.5
#: A thing also goes on when the mean of its last ``_SOON`` scores is ``_CLEARLY`` times ``conf_thres``, and goes off when that of its
#: ``window`` is under ``_STAYS`` of it: it shows sooner, and blinks less.
_SOON, _CLEARLY, _STAYS = 3, 1.2, 0.8
#: The mean from which what is seen look after look, and not shown, is a doubt: this share of ``conf_thres``.
_DOUBT = 0.4
#: What was never shown is forgotten when it has not been seen for so many looks.
_GONE = 30
#: ``by_place``: the cells of the map, on its long side; a find of fewer cells than ``_LEAST`` counts as one of as many.
_CELLS, _LEAST = 160, 9
#: Of a video that is over (``whole``), the share of ``conf_thres`` over which a look shows what the video has.
_CLEAR = 0.7

#: Where what was on goes to its place in a frame, while the model looks at it.
_POOL = ThreadPoolExecutor(4, "eomt-track")


@dataclass(eq=False)
class _Thing:
    """A thing of the video, as it is told: the ``marks`` that are followed of it, one or, if several turned out to be one thing,
    those; its scores in its last looks (0 where one missed it), the last look that found it and the sum and the number of them all;
    the ``number`` it was told with and those that it had (``joined``); the frames that found it first and last, and that of its best
    score; and how many looks showed it, or doubted it."""

    marks: list = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    last: int = -1
    total: float = 0.0
    looks: int = 0
    number: int | None = None
    joined: list[int] = field(default_factory=list)
    first: int = -1
    at: int = -1
    best: tuple[float, int] = (-1.0, -1)
    shown: int = 0
    doubted: int = 0

    def seen(self, look: int, frame: int, score: float, window: int) -> None:
        """Found again. A look that missed it counts as a 0: it blinks, or it is not there at all. From half a window of them on, it
        had left, and they say nothing of it."""
        missed = look - self.last - 1 if self.looks else 0
        missed = missed if missed < window // 2 else 0
        self.scores = [*self.scores, *[0.0] * missed, score][-window:]
        self.total, self.looks, self.last, self.at = self.total + score, self.looks + missed + 1, look, frame
        self.first = frame if self.first < 0 else self.first
        self.best = max(self.best, (score, frame))

    def mean(self, window: int, missed: int = 0) -> float:
        """The mean of its last ``window`` scores, with a 0 for each of the looks that ``missed`` it since. While they are fewer,
        ``_NEW`` of a 0 counts with them: what one look was not sure of has to be seen again."""
        scores = [*self.scores, *[0.0] * missed][-window:]
        return sum(scores) / (len(scores) if len(scores) >= window else len(scores) + _NEW)

    @property
    def score(self) -> float:
        """How likely it is there, by all its looks and not only the last ones."""
        return self.total / (self.looks + 1)

    @property
    def sums(self) -> np.ndarray:
        return self.marks[0].sums if len(self.marks) == 1 else np.sum([m.sums for m in self.marks], 0)

    @property
    def place(self):
        """Where it is now: where the one of its marks that was found last is."""
        there = [m for m in self.marks if m.place is not None]
        return max(there, key=lambda m: (m.last, m.score)).place if there else None

    def join(self, other: _Thing, look: int, window: int) -> None:
        """What ``other`` was is this one's too."""
        last = max(self.last, other.last)
        a, b = ([0.0] * window + o.scores + [0.0] * min(last - o.last, window) for o in (self, other))
        n = min(window, max(len(o.scores) + last - o.last for o in (self, other)))
        self.scores, self.last = [max(pair) for pair in zip(a[-n:], b[-n:])], last
        self.total, self.looks, self.at = self.total + other.total, self.looks + other.looks, max(self.at, other.at)
        self.best, self.first = max(self.best, other.best), min(self.first, other.first)
        self.shown, self.doubted = min(self.shown + other.shown, look), min(self.doubted + other.doubted, look)
        numbers = sorted({*self.joined, *other.joined, *(o.number for o in (self, other) if o.number is not None)})
        self.number, self.joined = (numbers[0], numbers[1:]) if numbers else (None, [])
        for m in other.marks:
            m.of = self
        self.marks += other.marks


@dataclass(eq=False)
class _Mark:
    """What is followed from look to look: finds that are like each other. The thing it is a mark ``of``; the running sum of their
    embeddings, and of what they say (``sums``, as :class:`_Words` lays it out); how many looks found it, the last of them and its score
    there; where it is now, a soft mask or a box (None: it left the picture, or the flow lost it); its box when it was last found, as corners
    ``(3, 4)`` in the first picture of the shot (None: of another shot); how alike the others are that were in the picture with it (-1: none
    was); its row in the sums of pairs; and, of a video to be told when it is over (``whole``), the same of each of its frames: its last look,
    its score there, its place and ``sums``."""

    of: _Thing
    embed: np.ndarray
    sums: np.ndarray
    seen: int = 0
    last: int = -1
    score: float = 0.0
    place: object = None
    corners: np.ndarray | None = None
    alike: float = -1.0
    row: int | None = None
    was: dict[int, tuple] = field(default_factory=dict)


@dataclass
class _Finds:
    """The finds of a look, the best first: their scores, classes, unit embeddings ``(N, D)``, probabilities ``(N, K)`` of the values of
    every attribute, one after another, places, what each says (``sums``) and which one of the model's it is."""

    scores: np.ndarray
    classes: np.ndarray
    embed: np.ndarray
    probs: np.ndarray
    places: list
    sums: np.ndarray
    rows: np.ndarray


class _Words:
    """What can be said of a thing, and how it is added up: in a row of ``size`` numbers, the scores of the finds by the class they said
    (``votes``); of each value of each categorical attribute the sum of the logarithms of its probabilities (``logs``), and of each
    attribute their number (``times``); the same by what was said of its place (``votes_there``, ``logs_there``, ``times_there``); and
    the sums of the regressed attributes and their numbers (``values``, ``valued``)."""

    def __init__(self, model, by_place: Collection[str], states: Collection[str], window: int):
        specs = list(getattr(model, "aux_specs", []))
        self.heads = [s for s in specs if not s.regression]
        self.numbers = [s for s in specs if s.regression]
        self.names, self.scopes, self.classes = model.names, _aux_scopes(model), int(model.nc)
        ends = np.cumsum([0, *(s.num_classes for s in self.heads)])
        self.at = {s.name: slice(a, b) for s, a, b in zip(self.heads, ends, ends[1:])}  # of each attribute, its values
        self.by_place, self.states = tuple(by_place), tuple(states)
        #: the attributes that tell a thing from another: what can change does not
        self.tell = [name for name in self.at if name not in self.states]
        k, parts, self.size = int(ends[-1]), {}, 0
        for name, n in (("votes", self.classes), ("logs", k), ("times", len(self.heads)), ("votes_there", self.classes),
                        ("logs_there", k), ("times_there", len(self.heads)), ("values", len(self.numbers)), ("valued", len(self.numbers))):
            parts[name] = slice(self.size, self.size + n)
            self.size += n
        self.parts = parts
        self.keep = None  # what a look leaves of the sums of before: all, but of what can change
        if states:
            fade = 1 - 1 / window
            self.keep = np.ones(self.size)
            for i, s in enumerate(self.heads):
                if s.name in states:
                    for logs, times in (("logs", "times"), ("logs_there", "times_there")):
                        self.keep[parts[logs]][self.at[s.name]] = self.keep[parts[times].start + i] = fade
            for i, s in enumerate(self.numbers):
                if s.name in states:
                    self.keep[parts["values"].start + i] = self.keep[parts["valued"].start + i] = fade

    def hear(self, sums: np.ndarray, probs: np.ndarray, there: bool = False) -> None:
        """Write on the rows ``sums`` the probabilities ``(N, K)`` of the attributes. Zeros: not an attribute of its class."""
        logs, times = ("logs_there", "times_there") if there else ("logs", "times")
        for i, at in enumerate(self.at.values()):
            has = probs[:, at].any(1)
            sums[:, self.parts[logs]][:, at] = np.where(has[:, None], np.log(probs[:, at] + 1e-4), 0)
            sums[:, self.parts[times].start + i] = has

    def probs(self, sums: np.ndarray, told: bool = False) -> np.ndarray:
        """The probabilities ``(N, K)`` of the attributes by the rows ``sums``: the geometric mean of all that was said, so that a look
        that is sure counts and one that is not hardly does. Zeros: nothing was said. ``told``: by what was said of its place where
        there is any; else by its own finds."""
        out = np.zeros((len(sums), len(self.at) and max(at.stop for at in self.at.values())))
        for i, at in enumerate(self.at.values()):
            logs, times = sums[:, self.parts["logs"]][:, at], sums[:, self.parts["times"].start + i]
            if told:
                there = sums[:, self.parts["times_there"].start + i]
                logs = np.where(there[:, None] > 0, sums[:, self.parts["logs_there"]][:, at], logs)
                times = np.where(there > 0, there, times)
            p = np.exp((logs - logs.max(1, keepdims=True)) / np.maximum(times, 1e-9)[:, None])
            out[:, at] = np.where(times[:, None] > 0, p / p.sum(1, keepdims=True), 0)
        return out

    def means(self, sums: np.ndarray) -> np.ndarray:
        """The means ``(N, V)`` of the regressed attributes; NaN: nothing was said."""
        times = sums[:, self.parts["valued"]]
        return np.where(times > 0, sums[:, self.parts["values"]] / np.maximum(times, 1e-9), np.nan)

    def votes(self, sums: np.ndarray, told: bool = False) -> np.ndarray:
        """The votes ``(N, C)`` for each class: of its own finds or, ``told``, of what was said of its place if there is any."""
        votes = sums[:, self.parts["votes"]]
        there = sums[:, self.parts["votes_there"]]
        return np.where(there.any(1, keepdims=True), there, votes) if told else votes

    def agree(self, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """How well each row of probabilities of ``p`` ``(N, K)`` agrees with each of ``q`` ``(M, K)`` on what tells things apart: 1 if
        both are sure of the same, near 0 if of something else; an attribute of which one says nothing does not count."""
        out = np.ones((len(p), len(q)))
        for at in (self.at[name] for name in self.tell):
            best = p[:, at].max(1)[:, None] * q[:, at].max(1)[None]
            out *= np.where(best > 0, np.clip(p[:, at] @ q[:, at].T / np.maximum(best, 1e-12), 1e-6, 1), 1)
        return out

    def kinds(self, classes: np.ndarray, probs: np.ndarray) -> dict[str, np.ndarray]:
        """What each row is: its class and the likeliest value of each attribute (-1: it has none)."""
        return {"class": classes, **{name: np.where(probs[:, at].any(1), probs[:, at].argmax(1), -1) for name, at in self.at.items()}}


class _Map:
    """What has been said of each place of the picture (``by_place``), a map that goes with it. What a look said of a place from afar is
    there when the next ones are close to it, whatever thing it was said of."""

    def __init__(self, words: _Words):
        self.words, self.cells = words, None  # (h, w, V): how much each cell was said to be of each of the values ``on``
        self.on: list[int] = []
        self.named = np.zeros(words.classes + sum(s.num_classes for s in words.heads), bool)  # of every class and value, those told by place
        self.named[:words.classes] = "class" in words.by_place
        for name, at in words.at.items():
            self.named[words.classes + at.start:words.classes + at.stop] = name in words.by_place

    def move(self, motion: Motion | None) -> None:
        if self.cells is None:
            return
        if motion is None or motion.whole is None:  # another picture: what was said of the places of that one is forgotten
            self.cells, self.on = None, []
            return
        x, y, sure = motion.on(self.cells.shape[:2])
        parts = [cv2.remap(self.cells[..., k:k + 100], x, y, cv2.INTER_LINEAR, borderValue=0) for k in range(0, self.cells.shape[2], 100)]
        self.cells = np.concatenate([p.reshape(*sure.shape, -1) for p in parts], 2)  # cv2 takes up to 128 channels, and drops one alone
        self.cells[~sure] *= 0.5  # where it comes from is not known: it counts half

    def say(self, f: _Finds, grid: tuple[int, int]) -> None:
        """Write what the finds say on the places they are in, and read into their ``sums`` what has been said there. A find says it by its
        score, and the more the smaller it is in the picture: from afar there is more around it that tells what it is."""
        if not len(f.scores):
            return
        side = max(1, round(max(grid) / _CELLS))
        shape = tuple(-(-n // side) for n in grid)
        says = np.zeros((len(f.scores), len(self.named)), np.float32)
        says[np.arange(len(says)), f.classes] = 1
        says[:, self.words.classes:] = f.probs
        says[:, ~self.named] = 0
        new = [int(v) for v in np.flatnonzero(says.any(0)) if v not in self.on]
        self.cells = np.zeros((*shape, 0), np.float32) if self.cells is None else self.cells
        if new:
            self.cells, self.on = np.concatenate([self.cells, np.zeros((*shape, len(new)), np.float32)], 2), self.on + new
        shares = [None if p is None else p.cells(side) for p in f.places]
        for k, (rows, cols, share) in ((k, s) for k, s in enumerate(shares) if s is not None):
            loud = f.scores[k] / max(share.sum(), _LEAST)
            self.cells[rows, cols] += share[..., None] * (says[k, self.on] * np.float32(loud * shape[0] * shape[1]))
        heard = np.zeros(says.shape)
        for k, (rows, cols, share) in ((k, s) for k, s in enumerate(shares) if s is not None):
            heard[k, self.on] = np.tensordot(share, self.cells[rows, cols], 2)
        votes, probs = heard[:, :self.words.classes], heard[:, self.words.classes:]
        f.sums[:, self.words.parts["votes_there"]] = f.scores[:, None] * votes / np.maximum(votes.sum(1, keepdims=True), 1e-12)
        for at in self.words.at.values():
            probs[:, at] /= np.maximum(probs[:, at].sum(1, keepdims=True), 1e-12)
        self.words.hear(f.sums, probs, there=True)


class Tracker:
    """The things of a video, a frame at a time (``pip install "attr-eomt[track]"``: the motion of the picture is OpenCV's)::

        tracker = model.tracker()               # one for each video; or Tracker(model)
        for frame in camera:                    # RGB uint8 arrays (H, W, 3) or PIL images, in order
            result = tracker(frame)
        tracker.inventory()                     # what the video had: a row for each thing

    A result is that of :meth:`eomt.EoMT.predict`, on the CPU, of the things that are on, with what is theirs and not of a look alone:

    * ``track_ids`` ``(N,)``, the number of each: the same in every frame, also when it comes back after something hid it or it left;
      ``joined``, for each, the other numbers that it had, of what turned out to be it;
    * ``scores``, how likely it is there by its last looks; ``classes``, and ``class_probs`` ``(N, C)``, the share of its votes that each
      class has; ``aux`` and ``aux_values``, by all the looks so far (:attr:`states`: by the last ones);
    * ``carried`` ``(N,)``: the last look did not find it, and it is where the picture took it; ``best`` ``(N,)``: this look at it is the
      best so far, the photo to keep of it; ``frame``, the number of this frame, and ``looked``, that of the last one the model saw.

    **What is shown.** A thing is on when the mean of its scores in its last ``window`` looks reaches ``conf_thres`` (where a look missed
    it: 0), or sooner, if that of its last 3 is clearly over it; and it stays on until the mean is under 0.8 of it. So a dip does not hide
    it, and what one look takes for a thing and the next ones do not, such as a reflection, is not shown. 1: by each look alone.

    **Where it is.** What is on goes with the picture, by its optical flow. ``steady``: its mask is mixed with the one it had, so that its
    contour does not dance, and it stays on where a look misses it. ``tracker(frame, look=False)``: a frame that the model does not look
    at, in a few ms. ``live=8``: no frame waits for the model, which looks so many times a second in a thread of its own, and each call
    gives in a few ms what it has said, where it is now: for a camera. ``steady=False``: each frame gives only what its look found, with
    the mask the model gave it.

    **Who is who.** A find is the thing that it is most like: by the model's embedding of it, by what its attributes say, and by where it is.
    Of a thing that left the picture it is known where it should be, by how the picture moved since: a find near there is that one more
    easily, and one far from there less, if the model does not tell such things apart.

    **One thing in a place** (``one_place``). A model that doubts between two classes, or between one thing and two, gives several finds of
    one thing. True (the default with masks): the finds that overlap by ``same_iou`` are one whatever they say, one inside another that
    says the same is a part of it, a find goes on with the thing that lay there, and two things that lie on each other look after look (4 or
    more) are one from then on, with the first of their numbers. ``"class"``, the name of a categorical attribute, or a list of them: the
    same, but two things that differ in it can be in one place, such as a stain and a tear of one cloth with ``one_place="kind"``: without
    it, only one of them would show. False (the default with boxes, because those of two things side by side share a lot): only two finds
    of one class that overlap in one look are one.

    ``by_place``: the names of the attributes, and ``"class"`` for the class, that are of the place where a thing is more than of the thing,
    such as the part of an object that a mark is on, and its side. What a look says of a place stays there and goes with the picture, and
    a thing is what all the looks have said of where it is: in a close-up, what was seen from afar counts most.
    ``states``: the names of the attributes that can change in the video, such as open or closed: they are told by the last ``window``
    looks, and do not tell a thing from another.

    ``max_gap``: how many frames a thing can be away and still be the same (None: the whole video). Set it for a stream that does not end.
    ``doubts``: each result says in ``doubts``, as another result, what is seen look after look and is not sure enough to be on: what to
    get closer to. One that is believed in the end keeps its number.
    ``polygons``: the outlines of the masks, ``(P, 2)`` arrays of x and y in the frame, for each thing, in place of ``masks``: a large
    frame takes less.

    ``wide``: for a model that takes several photos of one thing (``xview``): each look goes with a frame from before that was taken from
    farther and shows this place and what is around it, if there is one (:class:`~eomt.engine.views.Views`), for hardly more than alone.

    The rest as in :meth:`eomt.EoMT.predict`, and by default as the checkpoint says. ``conf_thres`` can be changed between two frames.

    What the model says of a frame is what :meth:`see` gives: a subclass can take a lock there, or score the finds by other means. And
    ``tracker(frame, finds=...)`` takes what was already found in a frame: a result of ``predict`` with ``embed=True``, down to
    :attr:`least`; for several cameras in one batch, or for a model that runs elsewhere."""

    def __init__(self, model, *, conf_thres: float | None = None, max_det: int | None = None, mask_thresh: float | None = None,
                 score: str | None = None, imgsz: int | None = None, amp: bool | str = "auto", window: int = 8,
                 max_gap: int | None = None, one_place: bool | str | Collection[str] | None = None, same_iou: float | None = None,
                 by_place: Collection[str] = (), states: Collection[str] = (), steady: bool = True, live: float | None = None,
                 wide: bool = False, doubts: bool = False, polygons: bool = False):
        model = getattr(model, "model", model)  # an EoMT, or its network
        specs = list(getattr(model, "aux_specs", []))
        can = ["class", *(s.name for s in specs if not s.regression)]
        one_place = getattr(model, "family", "instance") != "detect" if one_place is None else one_place
        apart = None if one_place is False else () if one_place is True else (one_place,) if isinstance(one_place, str) else tuple(one_place)
        for name, given, among in (("one_place", apart or (), can), ("by_place", by_place, can), ("states", states, [s.name for s in specs])):
            if isinstance(given, str) or any(v not in among for v in given):
                raise ValueError(f"{name}={given!r}: some of {among}")
        if window < 1:
            raise ValueError(f"window={window}: a number of looks, 1 (each by itself) or more")
        if max_gap is not None and max_gap < 1:
            raise ValueError(f"max_gap={max_gap}: a number of frames, 1 or more, or None")
        same_iou = (0.7 if apart is None else 0.5) if same_iou is None else float(same_iou)
        if not 0 < same_iou <= 1:
            raise ValueError(f"same_iou={same_iou}: an IoU, over 0 and up to 1 (off)")
        if live is not None and (isinstance(live, bool) or not live > 0):
            raise ValueError(f"live={live}: how many times a second the model looks, or None (at each frame, which waits for it)")
        if live and not steady:
            raise ValueError("steady=False gives what the look at a frame found in it, and live does not wait for it")
        if wide and not getattr(model, "xview_cfg", None):
            raise ValueError("wide=True: this model takes one photo at a time: train it with cross-view layers first (xview)")
        given = _inference_kw(model, conf_thres=conf_thres, max_det=max_det, mask_thresh=mask_thresh, score=score)
        self.model, self.conf_thres, self.max_det = model.eval(), float(given["conf_thres"]), int(given["max_det"])
        self.mask_thresh, self.score, self.imgsz, self.amp = given["mask_thresh"], given["score"], _resolve_imgsz(imgsz, model), amp
        self.window, self.max_gap, self.same_iou, self.apart = int(window), max_gap, same_iou, apart
        self.steady, self.live, self.wide, self.doubts, self.polygons = bool(steady), live, bool(wide), bool(doubts), bool(polygons)
        self._words = _Words(model, by_place, states, self.window)
        self._worker = ThreadPoolExecutor(1, "eomt-look") if live else None
        self._job: tuple[Future, int, np.ndarray] | None = None  # live: the look on its way, the number of its frame and its small picture
        self.reset()

    def reset(self) -> None:
        """Forget everything: the next frame is the first of another video."""
        if self._job is not None:
            wait([self._job[0]])
        self._job, self._due = None, -math.inf  # and from when on there can be another
        self.frame = self.looks = 0  # the frames given, and those that the model looked at
        self.looked = -1
        self._hw = self._grid = self._gray = None  # of the last frame: its size, the grid of its places, its small picture
        self._marks: list[_Mark] = []  # what is followed
        self._told: list[_Thing] = []  # what has a number
        self._on: list[_Thing] = []
        self._unsure: list[_Thing] = []
        self._new: list[_Thing] = []  # what the last look found
        self._own: tuple[dict, dict] | None = None  # steady=False: the finds of this frame, and which one each thing is
        self._numbers = 0
        self._sums, self._rows = np.zeros((3, 32, 32)), list(range(32))  # of each two marks: the looks with both, their IoU, how much is in
        self._map = _Map(self._words) if self._words.by_place else None
        self._views = Views() if self.wide else None
        self._pair: tuple[View | None, View | None] = (None, None)
        self._to_first = np.eye(3)  # what takes a pixel of this (small) picture to where it would be in the first one of the shot

    @property
    def least(self) -> float:
        """The score from which a find counts, though it shows nothing."""
        return _LOW * self.conf_thres

    # ---------------------------------------------------------------- a frame
    def __call__(self, frame, look: bool = True, finds: dict | None = None) -> dict:
        """The next frame. ``look=False``: the model does not look at it. ``finds``: what was found in it, which it is not asked for."""
        fresh = self._next(frame, look, finds)
        own = {} if self._own is None else self._own[1]
        on = self._there(self._on if self.steady else [o for o in self._on if o in own])
        result = self._now(on)
        result["carried"] = torch.tensor([o.last != self.looks - 1 for o in on], dtype=torch.bool)
        result["best"] = torch.tensor([fresh and o.best[1] == self.looked for o in on], dtype=torch.bool)
        result["frame"], result["looked"] = self.frame - 1, self.looked
        if self.doubts:
            result["doubts"] = self._now(self._there(self._unsure))
        return result

    @torch.no_grad()
    def _next(self, frame, look: bool = True, finds: dict | None = None) -> bool:
        """Take in the next frame; whether a look was put in with it."""
        image = _rgb(frame)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"a frame is a PIL image or an RGB uint8 array (H, W, 3), not {image.dtype} {image.shape}")
        at, self.frame = self.frame, self.frame + 1
        hw, before = image.shape[:2], self._gray
        if self._hw is None or abs(hw[0] * self._hw[1] / (hw[1] * self._hw[0]) - 1) > 0.02:  # not a pixel more or less: another shape
            self._grid, before = grid_of(hw), None
        self._hw, picture = hw, None
        moving = _POOL.submit(self._move, image, before)
        try:
            if self.live and at and finds is None:
                moving.result()
                finds, of, picture = self._beside(image, at, look)
            else:
                of = at
                if finds is None and look:
                    if self._views is not None:
                        moving.result()
                        self._pair = self._views.next(self._gray.shape)
                    finds = self.see(image)
        finally:
            moving.result()
        self._own = None
        if finds is not None:
            self._take(finds, of, picture)
        return finds is not None

    def _move(self, image: np.ndarray, before: np.ndarray | None) -> None:
        """Everything to where it is in this frame. It needs nothing of what the model says of it: it goes on beside it."""
        self._gray = small(image, None if before is None else before.shape)
        motion = None if before is None else Motion(before, self._gray)
        for m in self._marks:
            if m.place is not None:
                m.place = None if motion is None else m.place.carried(motion)
        for goes in (self._map, self._views):
            if goes is not None:
                goes.move(motion)
        if motion is None or motion.whole is None:  # another shot
            self._to_first = np.eye(3)
            for m in self._marks:
                m.corners = None
        else:
            self._to_first = self._to_first @ motion.whole

    def _beside(self, image: np.ndarray, at: int, look: bool) -> tuple[dict | None, int, np.ndarray | None]:
        """``live``: what the look that ended found, if one did, the number of its frame and its small picture; and if none is on its
        way and it is time, this frame is looked at in the other thread."""
        finds, of, picture = None, at, None
        if self._job is not None and self._job[0].done():
            (job, of, picture), self._job = self._job, None
            finds = job.result()
            finds = finds if picture.shape == self._gray.shape else None  # a frame of another shape since
        now = time.monotonic()
        if look and self._job is None and now >= self._due:
            if self._views is not None:
                self._pair = self._views.next(self._gray.shape)
            self._job = self._worker.submit(self.see, image.copy()), at, self._gray  # its own: a camera may write over it
            self._due = (self._due if now - self._due < 1 / self.live else now) + 1 / self.live
        return finds, of, picture

    @torch.no_grad()
    def see(self, frame: np.ndarray, *, conf_thres: float | None = None, score: str | None = None) -> dict | None:
        """What the model says of a frame (an RGB array): a result of ``predict`` on the CPU, with the ``embed`` of each find, of all that
        reaches ``conf_thres`` (:attr:`least`), which is not what is shown. Its masks are on the tracker's grid (``steady``).

        It is there to be overridden, and can take its time: what was on has gone on with the picture meanwhile. To share a GPU among
        several trackers, and to score the finds by other means before they are put together::

            class Mine(Tracker):
                def see(self, frame):
                    with gpu:
                        finds = super().see(frame, conf_thres=0.25, score="class")
                    finds["scores"] = scores_of(finds["embed"])
                    return finds

        None: this frame is not looked at after all. It runs in another thread with ``live``."""
        model = self.model
        device = next(model.parameters()).device
        prepared = _preprocess(model, frame, self.imgsz, bool(getattr(model, "preprocess_letterbox", True)), device)
        (_, x, metas), = rect_inputs(_stack([prepared], device), [prepared[1]], model)
        beside, view = self._pair
        kw = {**({} if beside is None else {"beside": [beside.said]}), **({} if view is None else {"keep": True})}
        out = _forward(model, x, device, self.amp, **kw)
        if view is not None:
            view.said = out["kept"]
        (h, w), (rows, cols) = frame.shape[:2], grid_of(frame.shape[:2])
        drawn = (2 * cols, 2 * rows) if self.steady else (w, h)
        finds = _postprocess(model, out, 0, drawn, metas[0], self.least if conf_thres is None else conf_thres, self.max_det,
                             self.mask_thresh, score or self.score)
        finds["embed"] = out["query_embed"][0, finds["query_idx"]].float()
        if not self.steady:
            return finds  # the masks of the whole frame stay there until it is known which are shown
        finds["boxes"] = finds["boxes"] * finds["boxes"].new_tensor([w / drawn[0], h / drawn[1]] * 2)
        if "masks" in finds:
            soft = finds["masks"].to(torch.float16 if x.is_cuda else torch.float32)
            finds["masks"] = (F.avg_pool2d(soft[:, None], 2)[:, 0] * 255).round().to(torch.uint8)
        return _to_cpu(finds)

    # ---------------------------------------------------------------- a look
    def _take(self, result: dict, at: int, picture: np.ndarray | None) -> None:
        """What a look found, in the frame number ``at``, put with what was known. ``picture``: that of its frame, if it is an earlier one."""
        f = self._read(result)
        if picture is not None:
            motion = Motion(picture, self._gray)
            f.places = [None if p is None else p.carried(motion) for p in f.places]
        if self._map is not None:
            self._map.say(f, self._grid)
        f = self._merge(f)
        marks, best = self._who(f), {}
        for k, m in enumerate(marks):
            if m is None:  # one never seen
                m = marks[k] = _Mark(_Thing(), np.zeros(f.embed.shape[1]), np.zeros(self._words.size))
                m.of.marks.append(m)
                self._marks.append(m)
            left = self.looks - 1 - m.last >= max(1, self.window // 2)  # it is where it is found, and not where the picture took it
            m.place = f.places[k] if m.place is None or left else m.place.mixed(f.places[k])
            m.embed = _FADE * m.embed + f.embed[k]
            m.sums = (m.sums if self._words.keep is None else m.sums * self._words.keep) + f.sums[k]
            m.seen, m.last, m.score = m.seen + 1, self.looks, f.scores[k]
            best.setdefault(m.of, k)  # of two finds of one thing, the best
            if f.places[k] is not None:
                x0, y0, x1, y1 = f.places[k].box(self._gray.shape)
                m.corners = self._to_first @ np.array([[x0, x1, x1, x0], [y0, y0, y1, y1], [1, 1, 1, 1]])
        for thing, k in best.items():
            thing.seen(self.looks, at, float(f.scores[k]), self.window)
        if self.apart is not None and self.same_iou < 1:
            self._join()
        self._new = list(dict.fromkeys(m.of for m in marks))
        if not self.steady:
            self._own = result, {m.of: int(f.rows[k]) for k, m in reversed(list(enumerate(marks)))}
        self._light()
        self.looks, self.looked = self.looks + 1, at
        self._forget()

    def _read(self, result: dict) -> _Finds:
        """The finds of a result that count, the best first."""
        if "embed" not in result:
            raise ValueError("finds: a result of predict with the embedding of each (embed=True)")
        words, scores = self._words, _array(result["scores"]).astype(float)
        rows = np.flatnonzero(scores >= self.least)
        rows = rows[np.argsort(-scores[rows], kind="stable")]
        if "masks" in result:
            masks = torch.as_tensor(result["masks"])
            places = masks_of(masks[torch.as_tensor(rows, device=masks.device)], self._grid)
        else:
            scale = np.array([self._grid[1] / self._hw[1], self._grid[0] / self._hw[0]] * 2)
            places = [Box(b, self._grid) if (b[2:] > b[:2]).all() else None for b in _array(result["boxes"])[rows] * scale]
        there = [k for k, p in enumerate(places) if p is not None]
        rows, places = rows[there], [places[k] for k in there]
        embed = _array(result["embed"])[rows].astype(float)
        aux, classes = result.get("aux") or {}, _array(result["classes"])[rows].astype(int)
        probs = np.concatenate([np.zeros((len(rows), 0)), *(_array(aux[name]["probs"])[rows] for name in words.at)], 1)
        sums = np.zeros((len(rows), words.size))
        sums[np.arange(len(rows)), words.parts["votes"].start + classes] = scores[rows]
        words.hear(sums, probs)
        for i, s in enumerate(words.numbers):
            v = _array(result["aux_values"][s.name])[rows].astype(float)
            sums[:, words.parts["values"].start + i] = np.nan_to_num(v)
            sums[:, words.parts["valued"].start + i] = np.isfinite(v)
        return _Finds(scores[rows], classes, embed / np.maximum(np.linalg.norm(embed, axis=1, keepdims=True), 1e-8), probs, places, sums, rows)

    def _merge(self, f: _Finds) -> _Finds:
        """The finds of a look without those that are another one again, whose votes go to it."""
        n = len(f.scores)
        if n < 2 or self.same_iou >= 1:
            return f
        iou, inside = overlaps(f.places)
        kinds = self._words.kinds(f.classes, f.probs)
        same = {name: v[:, None] == v[None] for name, v in kinds.items()}
        if self.apart is None:
            twins = (iou >= self.same_iou) & same["class"]
        else:
            twins = (iou >= self.same_iou) & np.logical_and.reduce([np.ones((n, n), bool), *(same[name] for name in self.apart)])
            twins |= (inside >= _INSIDE) & np.logical_and.reduce([same[name] for name in ("class", *self._words.tell)])
        stay: list[int] = []
        votes = self._words.parts["votes"]
        for k in range(n):
            j = next((j for j in stay if twins[k, j]), None)
            if j is None:
                stay.append(k)
            else:
                f.sums[j, votes] += f.sums[k, votes]
        return _Finds(f.scores[stay], f.classes[stay], f.embed[stay], f.probs[stay], [f.places[k] for k in stay], f.sums[stay], f.rows[stay])

    def _who(self, f: _Finds) -> list[_Mark | None]:
        """The mark that each find goes on with, or None: one never seen. All the finds of a look at once, so that two do not go to the
        same one, those over ``conf_thres`` before the others."""
        who: list[_Mark | None] = [None] * len(f.scores)
        if not self._marks or not who:
            return who
        embed, sums = (np.stack([getattr(m, name) for m in self._marks]) for name in ("embed", "sums"))
        cos = f.embed @ (embed / np.maximum(np.linalg.norm(embed, axis=1, keepdims=True), 1e-8)).T
        like = cos * self._words.agree(f.probs, self._words.probs(sums)) ** _AGREE
        lies, votes = overlaps(f.places, [m.place for m in self._marks])[0], self._words.votes(sums)
        kinds = votes.argmax(1)
        if self.apart is None:
            here, may = 0, f.classes[:, None] == kinds
        else:
            here = lies >= _PLACE
            may = here | (votes[:, f.classes].T >= _CLAIM * votes.sum(1))
        near, left = self._near(f.places), np.array([m.place is None for m in self._marks])
        unsure = cos < np.array([m.alike for m in self._marks]) + _MARGIN
        like += _THERE * lies + _ON * here + np.nan_to_num(_NEAR * left * near - _FAR * unsure * (1 - near))
        like = np.where(may, like, -1.0)
        seen, free, strong = np.array([m.seen for m in self._marks]), np.ones(len(self._marks), bool), f.scores >= self.conf_thres
        mine = np.full(len(who), -1)
        for these in (np.flatnonzero(strong), np.flatnonzero(~strong)):
            those = np.flatnonzero(free)
            part = like[np.ix_(these, those)]
            for a, b in zip(*linear_sum_assignment(-(part + _KNOWN * (seen / (seen + 5))[those]))):
                if part[a, b] >= _ALIKE:
                    mine[these[a]], free[those[b]] = those[b], False
        for k in np.flatnonzero(mine >= 0):
            m = who[k] = self._marks[mine[k]]
            others = [j for j in mine if j >= 0 and j != mine[k] and kinds[j] == kinds[mine[k]] and lies[k, j] < 0.1]
            if others:
                most = float(cos[k, others].max())
                m.alike = most if m.alike < 0 else m.alike + 0.3 * (most - m.alike)
        return who

    def _near(self, places: list) -> np.ndarray:
        """How near ``(N, M)`` each place is to where each mark should be in this picture, or out of it: 1 there, 0 far; NaN: not known."""
        known = [k for k, m in enumerate(self._marks) if m.corners is not None]
        near = np.full((len(places), len(self._marks)), np.nan)
        if not known:
            return near
        (h, w), marks = self._gray.shape, [self._marks[k] for k in known]
        at = (np.linalg.inv(self._to_first) @ np.stack([m.corners for m in marks]))[:, :2]
        full = np.concatenate([at.min(2), at.max(2)], 1)
        seen = np.clip(full, 0, [w, h, w, h])  # what the picture shows of it, if anything
        full = np.where((seen[:, 2:] > seen[:, :2]).all(1, keepdims=True), seen, full)
        for k, m in enumerate(marks):
            if m.place is not None:
                full[k] = m.place.box((h, w))
        boxes = np.array([np.full(4, np.nan) if p is None else p.box((h, w)) for p in places])
        off = np.linalg.norm(boxes[:, None, :2] + boxes[:, None, 2:] - full[:, :2] - full[:, 2:], axis=2) / 2
        reach = _OFF * max(h, w) + _OWN * np.sqrt((full[:, 2:] - full[:, :2]).prod(1))
        near[:, known] = np.exp(-(off / reach) ** 2 / 2)
        return near

    def _join(self) -> None:
        """Count how the marks lie on each other in this frame, found or not, and make one thing of two that keep to one place."""
        there = [m for m in self._marks if m.place is not None]
        for m in there:
            if m.row is None:
                if not self._rows:
                    n = self._sums.shape[1]
                    self._sums, self._rows = np.pad(self._sums, ((0, 0), (0, n), (0, n))), list(range(n, 2 * n))
                m.row = self._rows.pop()
        if len(there) < 2:
            return
        rows, (iou, inside) = np.array([m.row for m in there]), overlaps([m.place for m in there])
        self._sums[:, rows[:, None], rows] += np.stack([np.ones_like(iou), iou, inside])
        looks, lie, within = self._sums[:, rows[:, None], rows]
        near = np.triu((looks >= _LOOKS) & ((lie >= min(_LIES, self.same_iou) * looks) | (within >= _WITHIN * looks)), 1)
        for a, b in zip(*np.nonzero(near)):
            one, two = sorted((there[a].of, there[b].of), key=lambda o: (o.number is None, o.number or 0, o.first))
            if one is two:
                continue
            sums = np.stack([one.sums, two.sums])
            probs, classes = self._words.probs(sums), self._words.votes(sums).argmax(1)
            differ = [v[0] != v[1] for name, v in self._words.kinds(classes, probs).items() if name in self.apart]
            if lie[a, b] >= self.same_iou * looks[a, b] and not any(differ) \
                    or classes[0] == classes[1] and self._words.agree(probs[:1], probs[1:])[0, 0] >= _SAYS:
                one.join(two, self.looks, self.window)
                for things in (self._on, self._told, self._unsure):
                    if two in things:
                        things.remove(two)
                        if one not in things:
                            things.append(one)

    def _light(self) -> None:
        """Which things are on after a look, and which are a doubt."""
        conf, before, self._on = self.conf_thres, self._on, []
        for o in self._new:
            mean = o.mean(self.window)
            if mean >= conf or o.mean(min(_SOON, self.window)) >= _CLEARLY * conf or mean >= _STAYS * conf and o in before:
                self._on.append(o)
        for o in before:  # what this look missed stays on for as long as its mean says so
            if o not in self._new and o.mean(self.window, self.looks - o.last) >= _STAYS * conf and o.place is not None:
                self._on.append(o)
        for o in self._on:
            self._number(o)
            o.shown += 1
        self._unsure = []
        if not self.doubts:
            return
        unsure = [o for o in self._new if o not in self._on and not o.shown and len(o.scores) >= min(_LOOKS, self.window)
                  and o.mean(self.window) >= _DOUBT * conf and o.place is not None]
        iou, _ = overlaps([o.place for o in unsure], [o.place for o in self._on])
        for o, ious in zip(unsure, iou):  # in one that is shown it adds nothing
            inside = [v / (1 + v) * (o.place.area + s.place.area) for v, s in zip(ious, self._on) if v]
            if all(v < 0.5 * o.place.area for v in inside):
                self._number(o)
                o.doubted += 1
                self._unsure.append(o)

    def _number(self, o: _Thing) -> None:
        if o.number is None:
            o.number, self._numbers = self._numbers, self._numbers + 1
            self._told.append(o)

    def _forget(self) -> None:
        """Leave out what can be nobody any more: what was never told and has not been seen for a while, and what has been away for longer
        than ``max_gap``."""
        kept = []
        for m in self._marks:
            away = self.looks - m.last
            stays = (away <= max(_GONE, self.window) if m.of.number is None else self.max_gap is None or self.frame - m.of.at <= self.max_gap)
            if stays:
                kept.append(m)
            else:
                m.embed = m.place = None  # of what was told, the inventory needs no more than its sums
            if m.row is not None and (not stays or m.place is None and away > _GONE):
                self._sums[:, m.row] = self._sums[:, :, m.row] = 0
                self._rows.append(m.row)
                m.row = None
        self._marks = kept

    # ---------------------------------------------------------------- what is told
    @staticmethod
    def _there(things: Iterable[_Thing]) -> list[_Thing]:
        """Those that are in the picture, in the order of their numbers."""
        return sorted((o for o in things if o.place is not None), key=lambda o: o.number)

    def where(self) -> dict:
        """Where everything that was told so far is now, if it is in the picture, on or not: a result as that of a frame."""
        return self._now(self._there(self._told))

    def draw(self, frame, result: dict, **options) -> Image.Image:
        """A frame with what its ``result`` shows, each thing with its number and in a colour of its own. ``options``: those of
        :func:`~eomt.visualize.draw_instances`."""
        image, ids, words = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame)), result["track_ids"].tolist(), self._words
        return draw_instances(image, result, words.names, **{"aux_names": {s.name: s.names for s in words.heads} or None, "color_ids": ids,
                                                             "label_prefix": [f"#{i}" for i in ids], **options})

    def inventory(self, by: Collection[str] | Callable[[dict], object] | None = None, *, least: int = 1, doubts: bool = False) -> list[dict]:
        """What the video had so far: a row for each thing that was on in ``least`` looks or more, in the order of their numbers.

        * ``track_id``, its number, and ``track_ids``, it and the others that it had;
        * ``class``, ``class_name``, ``attributes`` ``{name: value}`` and ``values`` ``{name: number}``, by all its looks, and ``probs``, the
          probabilities of every class (``"class"``) and of every value of each attribute, in the order of the model's;
        * ``score``, how likely it is there by all its looks and not only by its best ones: what to leave out a row by;
        * ``shown``, in how many looks it was on, ``doubted``, in how many it was a doubt, and ``first``, ``last`` and ``best``, the frames that
          found it first, last and with its highest score.

        ``by``: one row for all that say the same, the surest first: names of attributes, and ``"class"``, or a function of a row that gives
        what those of one line share. Each is the row of the surest of them, with the ``track_ids`` of them all, and their looks added up.

        ``doubts``: instead, what was a doubt (:class:`Tracker`'s ``doubts``) in ``least`` looks or more, and was on in fewer, if at all."""
        things = [o for o in self._told if (o.shown < least <= o.doubted if doubts else o.shown >= least)]
        things.sort(key=lambda o: o.number)
        said, rows = self._said(np.stack([o.sums for o in things]) if things else np.zeros((0, self._words.size))), []
        aux, values = said.get("aux", {}), said.get("aux_values", {})
        named = {s.name: s.names or {} for s in self._words.heads}
        for k, o in enumerate(things):
            kind, ids = int(said["classes"][k]), {name: int(a["ids"][k]) for name, a in aux.items()}
            rows.append({"track_id": o.number, "track_ids": [o.number, *o.joined], "class": kind,
                         "class_name": str((self._words.names or {}).get(kind, kind)),
                         "attributes": {name: str(named[name].get(i, i)) for name, i in ids.items() if i >= 0},
                         "values": {name: float(v[k]) for name, v in values.items() if v[k] == v[k]},  # NaN: none of its class
                         "probs": {"class": said["class_probs"][k].tolist(), **{name: aux[name]["probs"][k].tolist() for name, i in ids.items() if i >= 0}},
                         "score": o.score, "shown": o.shown, "doubted": o.doubted, "first": o.first, "last": o.at, "best": o.best[1]})
        if by is None:
            return rows
        names = [by] if isinstance(by, str) else by
        what = by if callable(by) else lambda row: tuple(row["class"] if name == "class" else row["attributes"].get(name) for name in names)
        lines: dict = {}
        for row in sorted(rows, key=lambda row: -row["score"]):
            line = lines.setdefault(what(row), row)
            if line is not row:
                line["track_ids"] += row["track_ids"]
                line.update({k: line[k] + row[k] for k in ("shown", "doubted")}, first=min(line["first"], row["first"]), last=max(line["last"], row["last"]))
        return list(lines.values())

    def _now(self, things: list[_Thing]) -> dict:
        """Some things, as they are in this frame."""
        missed = [self.looks - 1 - o.last for o in things]
        scores = [max(o.mean(min(_SOON, self.window), k), o.mean(self.window, k)) for o, k in zip(things, missed)]
        return self._result(things, [o.sums for o in things], scores, [o.place for o in things], self._hw or (0, 0))

    def _result(self, things: list[_Thing], sums: list[np.ndarray], scores: list[float], places: list, hw: tuple[int, int]) -> dict:
        return {"num_detections": len(things), "track_ids": torch.tensor([o.number for o in things], dtype=torch.long),
                "joined": [list(o.joined) for o in things], "scores": torch.tensor(scores, dtype=torch.float32),
                **self._said(np.stack(sums) if things else np.zeros((0, self._words.size))), **self._places(things, places, hw)}

    def _said(self, sums: np.ndarray) -> dict:
        """What the rows ``sums`` say: the classes and the attributes, as in a result."""
        words, votes, probs = self._words, self._words.votes(sums, told=True), self._words.probs(sums, told=True)
        classes = votes.argmax(1)
        out = {"classes": torch.from_numpy(classes), "class_probs": torch.from_numpy(votes / np.maximum(votes.sum(1, keepdims=True), 1e-12)).float()}
        if words.heads:
            out["aux"] = {}
            for name, at in words.at.items():
                p = torch.from_numpy(probs[:, at]).float()
                if name in words.scopes:
                    p[[c not in words.scopes[name] for c in classes.tolist()]] = 0
                out["aux"][name] = {"ids": torch.where(p.any(1), p.argmax(1), -1), "probs": p}
        if words.numbers:
            values = torch.from_numpy(words.means(sums)).float()
            out["aux_values"] = {s.name: values[:, i] for i, s in enumerate(words.numbers)}
        return out

    def _places(self, things: list[_Thing], places: list, hw: tuple[int, int]) -> dict:
        """The boxes of some things on a frame of ``hw``, and their masks or the outlines of these."""
        detect = getattr(self.model, "family", "instance") == "detect"
        if self._own is not None and things and all(o in self._own[1] for o in things):  # as the look at this frame gave them
            result, rows = self._own
            rows = torch.tensor([rows[o] for o in things], device=torch.as_tensor(result["boxes"]).device)
            own = {k: torch.as_tensor(result[k])[rows] for k in ("boxes", "masks") if k in result}
            if not (self.polygons and "masks" in own):
                return _to_cpu(own)
            return {"boxes": own["boxes"].cpu(), "polygons": [m.outlines(hw) if m else [] for m in masks_of(own["masks"], self._grid)]}
        if detect or self.polygons:
            out = {"boxes": torch.tensor(np.array([p.box(hw) for p in places]).reshape(-1, 4), dtype=torch.float32)}
            return out if detect else {**out, "polygons": [p.outlines(hw) for p in places]}
        masks, boxes = np.zeros((len(places), *hw), bool), np.zeros((len(places), 4), np.float32)
        for k, p in enumerate(places):
            rows, cols, there = p.drawn(hw)
            masks[k, rows, cols] = there
            x, y, w, h = cv2.boundingRect(there.astype(np.uint8))
            boxes[k] = (cols.start + x, rows.start + y, cols.start + x + w, rows.start + y + h) if w else 0
        return {"boxes": torch.from_numpy(boxes), "masks": torch.from_numpy(masks)}

    # ---------------------------------------------------------------- a video that is over
    def whole(self, frames: Iterable, every: int = 1) -> Iterator[dict]:
        """The results of all the ``frames`` of a video that is over, seen to its end before the first of them: each shows what the video
        has: what all its looks give a score of ``conf_thres`` or more, and nothing else. A thing is there from the first frame that is sure of it,
        with the same number, score, class and attributes in them all (``states``: those of then), and also where it was hardly found between
        two looks that are sure, a ``window`` or less apart. :meth:`inventory` lists the same things after it, numbered in the order in which
        they come. ``every``: the model looks at one frame out of so many. Where things were waits for the end: some MB for each hundred
        frames."""
        if self.live or not self.steady:
            raise ValueError("whole=True: of a video that is over, each thing is shown in all its frames: not with live, nor steady=False")
        seen: list[tuple] = []  # of each frame: its size, the last look and the number of the frame that it saw
        for t, frame in enumerate(frames):
            self._next(frame, look=t % every == 0)
            seen.append((self._hw, self.looks - 1, self.looked))
            for m in self._marks:
                if m.place is not None and self.looks - 1 - m.last <= self.window:
                    m.was[t] = m.last, m.score, pack(m.place), None if self._words.keep is None else m.sums
        conf, there = self.conf_thres, [{} for _ in seen]
        for o in self._told:
            clear = sorted({look for m in o.marks for look, score, *_ in m.was.values() if score >= _CLEAR * conf}) if o.score >= conf else []
            for m in o.marks:
                for t, was in m.was.items():
                    k = bisect_left(clear, seen[t][1])
                    sure = clear[k:k + 1] == [seen[t][1]] or 0 < k < len(clear) and clear[k] - clear[k - 1] <= self.window + 1
                    if sure and (o not in there[t] or was[:2] > there[t][o][:2]):
                        there[t][o] = was
                m.was = {}
            o.shown, o.number, o.joined = len({look for (_, look, _), on in zip(seen, there) if o in on}), None, []
        self._numbers, self._told = 0, []
        for o in (o for on in there for o in sorted(on, key=lambda o: o.first)):  # in the order in which they come
            self._number(o)
        keep = self._words.keep
        for t, ((hw, look, looked), on) in enumerate(zip(seen, there)):
            things = sorted(on, key=lambda o: o.number)
            was, there[t] = [on[o] for o in things], None
            sums = [o.sums if keep is None else np.where(keep < 1, then[3], o.sums) for o, then in zip(things, was)]
            result = self._result(things, sums, [o.score for o in things], [unpacked(then[2]) for then in was], hw)
            result["carried"] = torch.tensor([then[0] != look for then in was], dtype=torch.bool)
            result["best"] = torch.tensor([o.best[1] == t for o in things], dtype=torch.bool)
            result["frame"], result["looked"] = t, looked
            yield result


class Track:
    """A video being followed (:func:`track`): an iterator of the results of its frames, each worked out when it is asked for."""

    def __init__(self, tracker: Tracker, results: Iterator[dict]):
        self.tracker, self._results = tracker, results

    def __iter__(self) -> Track:
        return self

    def __next__(self) -> dict:
        return next(self._results)

    def run(self) -> Track:
        """To the end of the video, for who wants no more than what it had (:meth:`inventory`) or what is drawn of it."""
        for _ in self:
            pass
        return self

    def inventory(self, by=None, *, least: int = 1, doubts: bool = False) -> list[dict]:
        """What the frames asked for so far had: :meth:`Tracker.inventory`."""
        return self.tracker.inventory(by, least=least, doubts=doubts)

    def close(self) -> None:
        """Stop here: what was drawn so far is a whole file."""
        self._results.close()


def track(model, source, *, plot: bool = False, save: str | Path = "runs/track", fps: float | None = None, whole: bool = False, every: int = 1,
          verbose: bool = True, alpha: float = 0.35, show_scores: bool = False, **options) -> Track:
    """Follow the things of a video: an iterator of the results of its frames, as :class:`Tracker` gives them, and when it ends, or at any point,
    what it had (:meth:`Track.inventory`).

    ``source``: a video file, a camera (its number, or its address: ``rtsp://...``), a folder of images or a list of them, in order, or any
    iterable of frames. ``whole``: see the video to its end first, and show in each frame what it has (:meth:`Tracker.whole`): for a file, not
    for a camera. ``every``: the model looks at one frame out of so many, and what is shown goes with the picture in the others. ``plot``: also
    write ``<save>/<name>.mp4``, each thing in a colour of its own, as the results are read (``fps``: the video's, else 10; ``alpha`` and
    ``show_scores`` as in :func:`~eomt.visualize.draw_instances`). ``options``: the :class:`Tracker`'s; ``model`` can be one, too."""
    if every < 1 or every > 1 and options.get("steady") is False:
        raise ValueError(f"every={every}: 1 (each frame), or more, but not with steady=False, which shows nothing between two looks")
    if whole and plot and isinstance(source, Iterator):
        raise ValueError("whole=True and plot=True go over the frames twice: give a file, a folder or a list")
    tracker = model if isinstance(model, Tracker) else Tracker(model, **options)
    return Track(tracker, _follow(tracker, source, plot, Path(save), fps, whole, every, verbose, dict(alpha=alpha, show_scores=show_scores)))


def _follow(tracker: Tracker, source, plot: bool, save: Path, fps: float | None, whole: bool, every: int, verbose: bool, draw: dict) -> Iterator[dict]:
    """The results of :func:`track`."""
    frames, own = _frames(source)
    if whole:
        results = tracker.whole(progress(frames, desc="track", unit="frame", leave=False, disable=not verbose), every)
        pairs = zip(results, _frames(source)[0] if plot else repeat(None))
    else:
        pairs = ((tracker(frame, look=t % every == 0), frame) for t, frame in enumerate(frames))
    writer, path, began = None, save / f"{Path(source).stem if isinstance(source, (str, Path)) else 'video'}.mp4", time.perf_counter()
    try:
        for result, frame in pairs:
            if plot:
                drawn = np.asarray(tracker.draw(frame, result, **draw))
                if writer is None:
                    save.mkdir(parents=True, exist_ok=True)
                    size = drawn.shape[1::-1]
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps or own or 10.0, size)
                drawn = drawn if drawn.shape[1::-1] == size else cv2.resize(drawn, size)  # a folder can have images of several sizes
                writer.write(cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR))
                result["plot_path"] = str(path)
            yield result
    finally:
        if writer is not None:
            writer.release()
        if verbose and tracker.frame:
            LOG.info(f"[track] {tracker.frame} frames, {len(tracker.inventory())} things, {tracker.frame / (time.perf_counter() - began):.1f} frames/s"
                     + (f" -> {path}" if writer is not None else ""))


def _frames(source) -> tuple[Iterator, float | None]:
    """The frames of a source of :func:`track`, and how many a second it says that it has."""
    if isinstance(source, int) or isinstance(source, (str, Path)) and not Path(source).is_dir() and Path(source).suffix.lower() not in _IMAGE_EXTS:
        video = cv2.VideoCapture(source if isinstance(source, int) else str(source))
        if not video.isOpened():
            raise FileNotFoundError(f"{source}: no video that can be read")
        return _read(video), video.get(cv2.CAP_PROP_FPS) or None
    if isinstance(source, (str, Path, list, tuple)):
        return (open_image(x) if isinstance(x, (str, Path)) else x for x in _sources(source)), None
    return iter(source), None


def _read(video: cv2.VideoCapture) -> Iterator[np.ndarray]:
    try:
        while (frame := video.read()[1]) is not None:
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        video.release()


def _array(x) -> np.ndarray:
    return x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
