"""A model at work on a video: :class:`Tracker` follows the objects frame by frame, :func:`track` runs it over a file, and
:func:`evaluate_clips` scores it on clips whose objects are known.

Who is who comes from the model itself: what an object's query ends a frame as (the embedding that the class and attribute
heads read) is the object's mark, and what comes back is known by it (:class:`_Objects`). A model trained on video
(``train(mode="video")``) also starts each query from what it was at the end of the frame before
(:attr:`eomt.model.EoMTEncoder.propagate`), and flickers less."""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from collections import deque
from collections.abc import Collection, Container, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from importlib.util import find_spec
from itertools import repeat
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
from torchvision.ops import box_area

from .._log import LOG
from ..box_loss import box_cxcywh_to_xyxy
from ..data.clips import collate_clips
from ..data.coco import init_worker
from ..loss import upsample_logits
from ..postprocess import aux_result, is_iou_aware, query_scores
from ..preprocess import open_image, rect_inputs
from ..progress import progress
from ..visualize import draw_instances
from .context import Context
from .distributed import shard, sum_over_processes
from .predict import _amp_dtype, _aux_scopes, _forward, _postprocess, _preprocess, _size, _sources, _stack, _to_cpu
from .steady import Steady, _cv2, _Motion, gray_of, shapes_of
from .validate import LOADER_TIMEOUT, _autocast, _greedy_pairs, _in_ignore, _shape_iou, binarize_gt, encode_masks
from .views import Views


#: How the finds of a frame are given to the objects of a video (:class:`_Objects`). How alike the embeddings are counts most;
#: ``_AGREE`` is the power of how well the attributes agree, ``_THERE`` what being where it was a moment ago (``_RECENT``
#: frames) adds, times the IoU; under ``_ALIKE`` in all it is another object. Of two objects as alike, the one seen for longer
#: goes first, by up to ``_KNOWN``: a find that was double for a moment stays who it was. The choice is flat around these: 0.4
#: to 0.6 of ``_ALIKE``, 0 to 1 of ``_THERE`` and 0.1 to 0.4 of ``_KNOWN`` give the same.
_ALIKE, _AGREE, _THERE, _RECENT, _KNOWN = 0.5, 0.5, 0.3, 30, 0.2
#: ``one_place``: a find that lies on an object by this IoU may be it whatever its class, and counts ``_ON`` more like it; one
#: elsewhere, if the object has this share of its votes for that class. And of two finds of a frame of the same class and
#: attributes, one that lies by ``_INSIDE`` of it in the other is a part of it.
_PLACE, _ON, _CLAIM, _INSIDE = 0.3, 0.3, 0.2, 0.6
#: Two objects whose places go with the picture are one when, after ``_LOOKS`` frames that had both or more, they lie on each
#: other by this on the mean: an IoU of ``same_iou``; or, if they are of one class and their attributes agree by ``_SAYS``, one
#: of ``_PLACE``, or one of them ``_WITHIN`` the other.
_LOOKS, _SAYS, _WITHIN = 4, 0.5, 0.8
#: What each frame leaves of an object's embedding of before.
_FADE = 0.9
#: With a ``window``, the finds over this share of ``conf_thres`` count for the score of an object, though they show nothing.
_LOW = 0.2
#: How much of a score of 0 a new object starts with: at a ``conf_thres`` of 0.5, one frame at 0.75 shows it at once.
_DOUBT = 0.5
#: On a screen (``steady``), an object also goes on when the mean of its last ``_SOON`` scores is ``_CLEARLY`` over
#: ``conf_thres``, and goes off when that of its ``window`` is under ``_STAYS`` of it: it shows sooner, and blinks less.
_SOON, _CLEARLY, _STAYS = 3, 1.2, 0.8
#: Of a video that is over (``whole``), the share of ``conf_thres`` over which a frame shows what the video has.
_CLEAR = 0.7
#: The overlaps are measured on masks of about this many pixels a side.
_GRID = 320
#: ``places``: the grid of the picture, in cells of its long side; a find of fewer cells than ``_LEAST`` counts as one of as many;
#: and with less than ``_CUT`` of the picture whose motion is sure, it is another one: what was said of its places is forgotten.
_CELLS, _LEAST, _CUT = 160, 9, 0.15
#: What an object lies on (``Tracker(on=...)``) covers this share of it or more; and of two that cover it alike, the smaller
#: one, by up to ``_SMALL``.
_LIES, _SMALL = 0.3, 0.1


@dataclass
class _Object:
    """An object of a video: its class, that of most of its ``votes`` (its scores by the class they said); the running sum of its
    embeddings, per attribute the sum of the logarithms of its probabilities and their number, the frames it was seen in, the
    last of them and where it was there; its scores of late (0 where a frame missed it) and the sum and number of all of them;
    and, once it was shown, its number, the first frame that did, how many did and the frame of its best score. One that turned
    out to be another says which (``of``): it is still followed, as another look of it, and that one has the numbers it
    ``had``."""

    cls: int
    votes: dict[int, float] = field(default_factory=dict)
    embed: np.ndarray | float = 0.0
    attrs: dict = field(default_factory=dict)
    seen: int = 0
    last: int = -1
    shape: torch.Tensor | None = None
    place: torch.Tensor | None = None  # where it is in the last frame, carried there since it was last found; a soft mask, or a box
    scores: list = field(default_factory=list)
    total: tuple[float, int] = (0.0, 0)
    number: int | None = None
    first: int = -1
    shown: int = 0
    best: tuple[float, int] = (-1.0, -1)
    of: int | None = None
    had: list[int] = field(default_factory=list)
    there: dict[int, float] = field(default_factory=dict)  # ``places``: as ``votes`` and ``attrs``, by what was said of where it was
    around: dict = field(default_factory=dict)

    def add(self, frame: int, shape: torch.Tensor, embed: np.ndarray, attrs: dict[str, np.ndarray], score: float, window: int,
            votes: list[tuple[int, float]], said: tuple[dict[int, float], dict[str, np.ndarray]] | None = None) -> None:
        """Seen again. The frames that missed it count as a score of 0: it blinks, or it is not there at all. From half a
        window of them on, it had left, and they say nothing of it."""
        missed = frame - self.last - 1 if self.seen else 0
        missed = missed if missed < window // 2 else 0
        self.scores = [*self.scores, *[0.0] * missed, score][-window:]
        self.total = self.total[0] + score, self.total[1] + missed + 1
        self.best = max(self.best, (score, frame), key=lambda b: b[0])
        for c, s in votes:
            self.votes[c] = self.votes.get(c, 0.0) + s
        self.cls = max(self.votes, key=self.votes.get)
        self.embed = _FADE * self.embed + embed
        self._hear(self.attrs, attrs)
        if said is not None:
            for c, s in said[0].items():
                self.there[c] = self.there.get(c, 0.0) + s
            self._hear(self.around, said[1])
        self.seen, self.last, self.shape, self.place = self.seen + 1, frame, shape, shape

    @staticmethod
    def _hear(logs: dict[str, np.ndarray], attrs: dict[str, np.ndarray]) -> None:
        for name, p in attrs.items():
            if p.any():  # zeros: not an attribute of its class
                logs[name] = logs.get(name, 0.0) + np.append(np.log(p + 1e-4), 1.0)

    @property
    def kind(self) -> int:
        """Its class, for who asks what it is: by what was said of its place, if that is asked for. ``cls`` is by its own finds,
        and it is that one that says which finds are its."""
        return max(self.there, key=self.there.get) if self.there else self.cls

    def join(self, other: _Object, frame: int, window: int) -> None:
        """What ``other`` was is this one's too, from the frame number ``frame`` on."""
        for mine, its in ((self.votes, other.votes), (self.attrs, other.attrs), (self.there, other.there), (self.around, other.around)):
            for key, v in its.items():
                mine[key] = mine.get(key, 0.0) + v
        self.cls = max(self.votes, key=self.votes.get)
        last = max(self.last, other.last)
        a, b = ([0.0] * window + o.scores + [0.0] * min(last - o.last, window) for o in (self, other))
        n = min(window, max(len(o.scores) + last - o.last for o in (self, other)))
        self.scores = [max(pair) for pair in zip(a[-n:], b[-n:])]
        self.total = self.total[0] + other.total[0], self.total[1] + other.total[1]
        self.best, self.seen, self.last = max(self.best, other.best, key=lambda b: b[0]), self.seen + other.seen, last
        if other.number is not None:
            self.had = sorted({*self.had, *other.had, *(n for n in (self.number, other.number) if n is not None)})
            self.first = other.first if self.number is None else min(self.first, other.first)
            self.number = self.had.pop(0)
            self.shown = min(self.shown + other.shown, frame - self.first)

    def score(self, window: int, whole: bool = False, missed: int = 0) -> float:
        """How likely it is there: the mean of its last ``window`` scores (``whole``: of all of them), with a 0 for each of the
        ``missed`` frames since. While they are fewer, ``_DOUBT`` of a 0 counts with them: what one frame was not sure of has
        to be seen again. A whole 0 for ``whole``."""
        scores = [*self.scores, *[0.0] * missed][-window:]
        total, n = self.total if whole else (sum(scores), len(scores))
        return total / (n if n >= window else n + (1.0 if whole else _DOUBT))

    def attribute(self, name: str, values: int, own: bool = False) -> np.ndarray:
        """Its probabilities, by all the frames it was seen in: their geometric mean, so that a frame that is sure counts and
        one that is not hardly does. An attribute is of the object, not of the frame: which side of its subject a part is on
        shows from afar, and not in a close-up. Zeros if it has none. ``own``: by its own finds, and not by what was said of its
        place."""
        logs = self.attrs.get(name)
        if not own and logs is not None:
            logs = self.around.get(name, logs)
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
    other queries forget: they look at the next frame as at a photo.

    ``one_place``: there is one object in a place. Finds that overlap so are one whatever their classes (without a memory, the
    best score stays), and one that lies inside another of its class and attributes is a part of it; a find goes on with the
    object that lies there, also if it says another class; and the class of an object is what all its finds say, by their scores.
    And if :meth:`take` is told the ``motion`` from a frame to the next, the places of the objects go with it for as long as
    they are in the picture, found or not, and two objects that keep to one place are one from then on, the first: a mark that
    is found in two halves, or again under another class. Both are still followed (``of``), each with what it looks like.

    ``places``: the attributes, and ``"class"`` for the class, that are of the place an object is in: they are what all the
    frames have said of that place (:meth:`_say`), and not only of the object. Who it is goes by its own finds all the same.

    ``window``: over how many frames the score of an object is taken (:meth:`_Object.score`)."""

    def __init__(self, max_gap: int | None = None, same_iou: float = 0.7, window: int = 1, one_place: bool = False,
                 places: Container[str] = ()):
        self.max_gap, self.same_iou, self.window, self.one_place, self.places = max_gap, same_iou, window, one_place, places
        self._said: torch.Tensor | None = None  # (values, h, w): how much each place was said to be of each class and of each value
        self._words: list[int] = []  # the classes said, in the order of their rows in it, which are the last
        self.frame, self.memory, self.numbers = 0, None, 0
        self.objects: list[_Object] = []
        self._known: list[int] = []  # those a find may be
        self._since: dict[int, tuple[int, int]] = {}  # query -> the first and the last frame of what it holds
        # those, and for each two of them: the frames that had both places, and the sums of their IoU and of how much one is in the other
        self._pairs: tuple[list[int], np.ndarray] = [], np.zeros((3, 0, 0))

    def one(self, i: int) -> int:
        """The object that ``i`` is, a place in ``objects``: itself, or the one it turned out to be."""
        while self.objects[i].of is not None:
            i = self.objects[i].of
        return i

    @property
    def shown(self) -> list[int]:
        """The objects that were shown, each once, in the order of their numbers."""
        numbers = {o.number: i for i, o in enumerate(self.objects) if o.number is not None and o.of is None}
        return [numbers[n] for n in sorted(numbers)]

    def take(self, queries: list[int], classes: list[int], shapes: torch.Tensor, embed: torch.Tensor,
             memory: torch.Tensor | None = None, attrs: dict[str, torch.Tensor] | None = None,
             scores: list[float] | None = None, sure: float = 0.0, motion: _Motion | None = None,
             size: tuple[int, int] | None = None) -> tuple[list[int], list[int]]:
        """A frame's finds, the best first: ``shapes`` their masks or ``xyxy`` boxes, ``embed`` ``(N, hidden)``, ``attrs`` the
        probabilities ``(N, K)`` of each attribute (a row of zeros: it has none), the frame's ``memory`` ``(1, Q, hidden)`` and
        their ``scores``: those under ``sure`` take only what the others leave. ``motion``: from the frame before to this one.
        Returns the places of those that stay, and who each of them is (a place in ``objects``)."""
        if shapes.dim() == 3:
            step = max(1, round(max(shapes.shape[-2:]) / _GRID))
            shapes = shapes[:, ::step, ::step]
        self._forget(motion if self.one_place else None)
        scores = [1.0] * len(queries) if scores is None else scores
        said = self._say(classes, shapes, attrs or {}, scores, motion, size) if self.places else None
        attrs = {name: p.float().cpu().numpy() for name, p in (attrs or {}).items()}
        keep, stands = self._once(queries, classes, shapes, [x >= sure for x in scores], attrs, memory is not None)
        now = {q: (self._since[q][0] if self._lately(q) else self.frame, self.frame) for q in (queries[k] for k in keep)}
        copies = [q for q in queries if q not in now]
        self._since = {**{q: v for q, v in self._since.items() if self._lately(q) and q not in copies}, **now}
        if memory is not None and copies:
            memory = memory.clone()
            memory[0, copies] = 0
        self.memory = memory

        embed = _unit(embed[torch.tensor(keep, dtype=torch.long, device=embed.device)].float().cpu().numpy())
        shapes, attrs = shapes[torch.tensor(keep, dtype=torch.long, device=shapes.device)], {n: p[keep] for n, p in attrs.items()}
        who = [-1] * len(keep)
        for these in ([k for k, i in enumerate(keep) if (scores[i] >= sure) is first] for first in (True, False)):
            if these:
                found = self._who([classes[keep[k]] for k in these], shapes[these], embed[these],
                                  {name: p[these] for name, p in attrs.items()}, taken=set(who))
                for k, i in zip(these, found):
                    who[k] = i
        ones = set()
        for k, i in enumerate(who):
            if i < 0:  # one never seen
                who[k] = i = len(self.objects)
                self.objects.append(_Object(classes[keep[k]]))
                self._known.append(i)
            what = (embed[k], {name: p[k] for name, p in attrs.items()}, scores[keep[k]], self.window,
                    [(classes[j], scores[j]) for j in stands[keep[k]]], said[keep[k]] if said else None)
            self.objects[i].add(self.frame, shapes[k], *what)
            if (one := self.one(i)) != i and one not in ones:
                self.objects[one].add(self.frame, None, *what)
            ones.add(one)
        if self.one_place and motion is not None and self.same_iou < 1:
            self._join()
        self.frame += 1
        ones = [self.one(i) for i in who]  # of two finds of one, the best
        first = [k for k, i in enumerate(ones) if i not in ones[:k]]
        return [keep[k] for k in first], [ones[k] for k in first]

    def _say(self, classes: list[int], shapes: torch.Tensor, attrs: dict[str, torch.Tensor], scores: list[float],
             motion: _Motion | None, size: tuple[int, int] | None) -> list[tuple[dict[int, float], dict[str, np.ndarray]]]:
        """Write what the finds of a frame say on the places they are in, and read what has been said there: of each find, the
        votes for the classes and the probabilities of the attributes, those of ``places``.

        What was said goes with the picture (``motion``), so what a frame said of a place from afar is still there when the
        next ones are close to it, whatever object it was said of. A find says it to each of its pixels, by its score and by
        how small it is in the picture: from afar there is more around it that tells what it is."""
        attrs = {name: p for name, p in attrs.items() if name in self.places}
        device, values = shapes.device, sum(p.shape[1] for p in attrs.values())
        if shapes.dim() == 3:  # how much of each cell of a grid of the picture is of each find
            step = max(1, round(max(shapes.shape[-2:]) / _CELLS))
            marks = F.avg_pool2d(shapes[:, None].float(), step, ceil_mode=True)[:, 0]
        else:
            k = _CELLS / max(size)
            y, x = (torch.arange(math.ceil(side * k), device=device) for side in size)
            x0, y0, x1, y1 = (shapes.float() * k).T[..., None]
            tall, wide = ((torch.minimum(b, at + 1) - torch.maximum(a, at)).clamp(min=0) for a, b, at in ((y0, y1, y), (x0, x1, x)))
            marks = tall[:, :, None] * wide[:, None]
        if self._said is not None:
            if motion is None or motion.sure.mean() < _CUT:
                self._said = None
            else:
                came = F.interpolate(motion.came(device)[None], self._said.shape[-2:], mode="bilinear", align_corners=False)[0]
                self._said = F.grid_sample(self._said[None], came[None, :2].permute(0, 2, 3, 1), mode="bilinear", align_corners=False)[0]
                self._said *= 0.5 + 0.5 * (came[2] >= 0.5)
        if self._said is None:
            self._said, self._words = marks.new_zeros(values, *marks.shape[-2:]), []
        new = [c for c in dict.fromkeys(classes) if c not in self._words]
        if new:
            self._words += new
            self._said = torch.cat((self._said, self._said.new_zeros(len(new), *self._said.shape[-2:])))
        if not classes:
            return []
        said = [p.to(marks) for p in attrs.values()] + [F.one_hot(torch.tensor([self._words.index(c) for c in classes], device=device),
                                                                  len(self._words)).to(marks)]
        share = marks.mean((1, 2)).clamp(min=_LEAST / marks[0].numel())
        self._said += torch.einsum("nhw,nc->chw", marks * (torch.tensor(scores, device=device) / share)[:, None, None], torch.cat(said, 1))
        there = torch.einsum("nhw,chw->nc", marks, self._said).split([*(p.shape[1] for p in attrs.values()), len(self._words)], 1)
        *there, words = ((p / p.sum(1, keepdim=True).clamp(min=1e-12)).cpu().numpy() for p in there)
        return [({c: s * float(w) for c, w in zip(self._words, words[k]) if w > 0 and "class" in self.places},
                 {name: p[k] for name, p in zip(attrs, there)}) for k, s in enumerate(scores)]

    def show(self, who: list[int], conf: float, on: Container[int] | None = None) -> tuple[list[int], list[int], list[float]]:
        """Of the objects a frame found (``who``, as :meth:`take` gives them; call it after), the places of those it shows,
        whose score is ``conf`` or more, their numbers (in the order they were first shown) and those scores. ``on``, for a
        screen: the objects that are on, which stay with a little less; and the others can go on by fewer frames."""
        places, numbers, scores = [], [], []
        for k, i in enumerate(who):
            o, score = self.objects[i], self.objects[i].score(self.window)
            if on is not None:
                soon = o.score(min(_SOON, self.window))
                if not (score >= conf or soon >= conf * _CLEARLY or i in on and score >= conf * _STAYS):
                    continue
                score = max(score, soon)
            elif score < conf:
                continue
            if o.number is None:
                o.number, o.first = self.numbers, self.frame - 1
                self.numbers += 1
            o.shown += 1
            places.append(k)
            numbers.append(o.number)
            scores.append(score)
        return places, numbers, scores

    def settle(self, frames: list[list[int]], conf: float) -> None:
        """The video is over: who it has is who scores ``conf`` or more by all its frames, numbered in the order of ``frames``
        (who each frame shows, if the video has it)."""
        for o in self.objects:
            o.number, o.shown, o.had = None, 0, []
        self.numbers = 0
        for t, who in enumerate(frames):
            for o in (self.objects[i] for i in who):
                if o.number is None:
                    if o.score(self.window, whole=True) < conf:
                        continue
                    o.number, o.first = self.numbers, t
                    self.numbers += 1
                o.shown, o.last = o.shown + 1, t

    def attributes(self, who: list[int], name: str, values: int) -> np.ndarray:
        """The probabilities ``(N, values)`` of an attribute of each object of ``who`` (:meth:`_Object.attribute`)."""
        return np.stack([self.objects[i].attribute(name, values) for i in who])

    def _forget(self, motion: _Motion | None) -> None:
        """Leave out the objects that can be nobody any more, away for longer than ``max_gap`` or never shown and gone for a
        window, and where those that left a while ago were; and take the places of the others along with the ``motion``."""
        known = []
        for i in self._known:
            o = self.objects[i]
            away = self.frame - o.last
            if away > _RECENT:
                o.shape = None
            if motion is None:
                o.place = None
            if (self.max_gap is None or away <= self.max_gap) and (
                    self.window == 1 or self.objects[self.one(i)].number is not None or away <= max(self.window, _RECENT)):
                known.append(i)
        self._known = known
        if motion is not None:
            self._carry([o for o in (self.objects[i] for i in known) if o.place is not None], motion)

    def _carry(self, objects: list[_Object], motion: _Motion) -> None:
        """Their places, where they are in this frame."""
        if objects and objects[0].place.dim() == 1:
            for o in objects:
                box = motion(o.place.double().cpu().numpy(), motion.hw)
                o.place = None if box is None else torch.as_tensor(box, dtype=o.place.dtype, device=o.place.device)
        elif objects:
            soft, there = motion.all_masks(torch.stack([o.place.float() for o in objects]))
            for o, m, on in zip(objects, soft, there):
                o.place = m if on else None

    def _join(self) -> None:
        """Count how the places of the objects lie on each other in this frame, and make one of those that keep to one place."""
        there = [i for i in self._known if self.objects[i].place is not None]
        known = {i: n for n, i in enumerate(self._pairs[0])}
        old = [known.get(i, -1) for i in self._known]  # those that are no more go, and the new ones start at 0
        pairs = np.pad(self._pairs[1], ((0, 0), (0, 1), (0, 1)))[:, old][:, :, old]
        self._pairs = list(self._known), pairs
        if len(there) < 2:
            return
        places = torch.stack([self.objects[i].place.float() for i in there])
        places = places >= 0.5 if places.dim() == 3 else places
        iou = _shape_iou(places, places)
        at = np.array([self._known.index(i) for i in there])
        pairs[:, at[:, None], at] += np.stack([np.ones_like(iou), iou, _inside(iou, _areas(places))])
        looks, lie, within = pairs
        near = (lie >= min(_PLACE, self.same_iou) * looks) | (within >= _WITHIN * looks)
        for a, b in zip(*np.nonzero(np.triu(near & (looks >= _LOOKS), 1))):
            pair = self.one(self._known[a]), self.one(self._known[b])
            one, two = sorted(pair, key=lambda i: (self.objects[i].number is None, self.objects[i].number or 0, i))
            if one != two and (lie[a, b] >= self.same_iou * looks[a, b] or _alike(self.objects[one], self.objects[two])):
                self._follow(one)
                self.objects[one].join(self.objects[two], self.frame, self.window)
                self.objects[two].of = one

    def _follow(self, i: int) -> None:
        """What is followed of ``i``, which is about to be two, is a look of it from now on, and not itself."""
        if i in self._known:
            o, new = self.objects[i], len(self.objects)
            self.objects.append(replace(o, votes=dict(o.votes), scores=list(o.scores), attrs=dict(o.attrs), there=dict(o.there),
                                        around=dict(o.around), had=[], of=i))
            o.shape = o.place = None
            for these in (self._known, self._pairs[0]):
                these[these.index(i)] = new

    def _lately(self, query: int) -> bool:
        return query in self._since and self.frame - self._since[query][1] <= _RECENT

    def _once(self, queries: list[int], classes: list[int], shapes: torch.Tensor, sure: list[bool],
              attrs: dict[str, np.ndarray], remembers: bool) -> tuple[list[int], dict[int, list[int]]]:
        """The places of the finds without those that repeat another one, and for each, the ones it stands for, itself first."""
        n = len(queries)
        if n < 2 or self.same_iou >= 1 or not self.one_place and len(set(classes)) == n:
            return list(range(n)), {k: [k] for k in range(n)}
        iou = _shape_iou(shapes, shapes)
        same = np.array(classes)[:, None] == np.array(classes)[None]
        if self.one_place:
            inside = _inside(iou, _areas(shapes))
            for p in attrs.values():  # a row of zeros: it has none, which is a value too
                value = np.where(p.any(1), p.argmax(1), -1)
                same = same & (value[:, None] == value[None])
            twins = (iou >= self.same_iou) | same & (inside >= _INSIDE)
        else:
            twins = same & (iou >= self.same_iou)
        since = [self._since[q][0] if self._lately(q) else self.frame for q in queries]
        stands: dict[int, list[int]] = {}
        for k in sorted(range(n), key=lambda k: (not sure[k], 0 if self.one_place and not remembers else since[k])):
            j = next((j for j in stands if twins[k, j]), k)
            stands.setdefault(j, []).append(k)
        return sorted(stands), stands

    def _who(self, classes: list[int], shapes: torch.Tensor, embed: np.ndarray, attrs: dict[str, np.ndarray],
             taken: set[int]) -> list[int]:
        """The object each find is (a place in ``objects`` that is not ``taken``), or -1: one never seen."""
        who = [-1] * len(classes)
        old = [i for i in self._known if i not in taken]
        if not classes or not old:
            return who
        objects = [self.objects[i] for i in old]
        like = embed @ _unit(np.stack([o.embed for o in objects])).T
        for name, p in attrs.items():
            like = like * _agreement(p, np.stack([o.attribute(name, p.shape[1], own=True) for o in objects])) ** _AGREE
        near = [j for j, o in enumerate(objects) if o.shape is not None and o.shape.shape == shapes.shape[1:]]
        lies = np.zeros(like.shape)
        if near:
            lies[:, near] = _shape_iou(shapes, torch.stack([objects[j].shape for j in near]))
        like = like + _THERE * lies
        if self.one_place:
            here = lies >= _PLACE
            claims = np.array([[o.votes.get(c, 0.0) >= _CLAIM * sum(o.votes.values()) for o in objects] for c in classes])
            like = np.where(here | claims, like + _ON * here, -1.0)
        else:
            like[np.array(classes)[:, None] != np.array([o.cls for o in objects])[None]] = -1.0
        seen = np.array([o.seen for o in objects], float)
        for k, j in zip(*linear_sum_assignment(-(like + _KNOWN * seen / (seen + 5)))):
            if like[k, j] >= _ALIKE:
                who[k] = old[j]
        return who


def _unit(x: np.ndarray) -> np.ndarray:
    """The rows of ``x`` with length 1."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _areas(shapes: torch.Tensor) -> np.ndarray:
    """Of masks ``(N, H, W)``, their pixels; of ``xyxy`` boxes ``(N, 4)``, their areas."""
    if shapes.dim() == 2:
        return box_area(shapes.float()).cpu().numpy()
    return shapes.flatten(1).sum(1).float().cpu().numpy()


def _inside(iou: np.ndarray, size: np.ndarray) -> np.ndarray:
    """The share of the smaller of two shapes that lies in the other, from their IoU ``(N, N)`` and their areas ``(N,)``."""
    return iou / (1 + iou) * (size[:, None] + size[None]) / np.maximum(np.minimum(size[:, None], size[None]), 1e-6)


def _alike(a: _Object, b: _Object) -> bool:
    """Whether they are of one class and their attributes do not say otherwise."""
    agree = 1.0 if a.cls == b.cls else 0.0
    for name in a.attrs.keys() & b.attrs.keys():
        agree *= float(_agreement(*(o.attribute(name, len(o.attrs[name]) - 1, own=True)[None] for o in (a, b)))[0, 0])
    return agree >= _SAYS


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

    A model of photos looks at each frame as at a photo, and its objects are told apart all the same. One trained on video can
    also remember the frame before (``memory``), and flickers less. A frame that remembers says again what that one said, so
    their mean says less than that of frames that looked on their own: by default (None) it remembers only with ``window=1``.

    ``window``: a frame shows an object if the mean of its scores in its last ``window`` frames (and half of a 0 while they
    are fewer) reaches ``conf_thres``; ``scores`` is that mean. So a dip does not hide it, and what a frame hardly took for an
    object and the next ones do not, as a reflection that slides over a surface, is never shown; a new object waits for
    another frame if the first was not sure (at 0.5: it scored under 0.75). A frame that misses it counts as 0, but not once it
    has been away for half a window. 1: each frame's own score. :meth:`inventory`: the objects of the video, once each.

    ``one_place``: in a place there is one object. A model that doubts between two classes, or between one mark and two, gives
    several finds of one thing, and says one class now and another then: the finds that overlap by ``same_iou`` are one, whatever
    their classes; one that lies inside another of its class and attributes is a part of it; a find goes on with the object that
    lay there, also if it says another class; and ``classes`` is what all the finds of the object say, by their scores. With
    OpenCV, the place of an object goes with the picture (its optical flow), found or not, and two objects that lie on each other
    look after look are one from then on: the one with the first number (``joined``, in :meth:`inventory`: the others). False: an
    object is of one class, and two classes in a place are two objects. None (the default): for masks, and not for boxes, where
    a thing and another one in front of it share most of theirs.

    ``max_gap``: the frames an object can be away and still be the same one (None: the whole video). ``same_iou``: two finds
    with that IoU, of any class with ``one_place`` (0.5 by default) and of the same one without it (0.7), are one object, and
    only one stays (1: all do). ``average``: the categorical attributes (``aux``)
    are the object's, by all the frames it was seen in so far (False: this frame's alone); the regressed ones are always the
    frame's.

    ``on``: the tracker of another model, whose objects these lie on, such as the marks on the parts of a thing. It is given the
    same frames, and each result says in ``on`` what each object lies on (:meth:`lies_on`). What an object is on, and on
    which side, shows from afar, and up close better by the large thing followed since than by the mark itself.

    ``steady``: what is shown goes with the picture (its optical flow; it needs OpenCV). The mask of an object is mixed with the
    one it had, carried to this frame, so that its contour does not dance, and what only one look sees of it or misses does not
    change it (nor does a box far from the one it had, until a second look says it too); one that a frame misses stays on where it is while
    the mean of its scores says so (``carried`` ``(N,)``: which those are); and ``tracker(frame, look=False)`` gives a frame that
    the model does not look at, in a few ms: what was shown, where it is now. An object goes on sooner, when the mean of its
    last 3 scores is clearly over ``conf_thres`` (1.2 of it), and off later, when that of its ``window`` is under 0.8 of it
    (so its score can be that low). ``looked``: the last frame that the model looked at. For a screen: a mask is less that
    frame's own.

    ``live``: no frame waits for the model. It looks up to so many times a second, in a thread of its own, at the frame that is
    there when its time comes; and each frame comes back in a few ms with what the last look that ended says, ``steady``, where
    it is now. Only the first frame waits. A number and not all it can: a mean of 8 looks is of a second at 8, and of a third of
    one at 25. ``look=False``: not at this frame. For a camera, not for a file that is read faster than it was taken.

    ``context``: the model sees a frame with what it saw in the ones before: between its ViT and its queries, the features of
    each patch are averaged with those of the same place in the last frames, carried by the optical flow
    (:class:`~eomt.engine.context.Context`; it needs OpenCV). Nothing is trained and it looks no more times. It changes its
    mind less from a frame to the next; it finds about the same.

    ``by_place``: the names of the attributes, and ``"class"`` for the class, that are of the place an object is in more than of
    the object, such as the part of a thing that a mark is on and its side. What a frame says of a place stays there and goes
    with the picture (it needs OpenCV), and an object is what all the frames have said of the place it is in, whatever object
    they said it of: near, where a mark fills the frame, what was seen from afar still counts, and most. What is found, what is
    shown and which number it has do not change.

    ``wide``: for a model that takes several photos of one thing (``xview``): each frame goes with one from before that was taken
    from farther and shows this place and what is around it, if there is one (:class:`~eomt.engine.views.Views`; it needs
    OpenCV). That one is not looked at again: what it left for the others was kept. So a close-up is seen as in a set of two
    photos, for hardly more than alone.

    The rest as in :meth:`eomt.EoMT.predict`. A compiled model (:meth:`eomt.EoMT.compile`) runs by its
    TensorRT engines, but not while it remembers, has a ``context`` or is ``wide``: they are of photos, and there it runs in
    PyTorch (or ``compile("torch")``)."""

    def __init__(self, model, *, conf_thres: float = 0.3, max_det: int = 100, mask_thresh: float = 0.5,
                 score: str = "quality", imgsz: int | None = None, amp: bool | str = "auto", max_gap: int | None = None,
                 same_iou: float | None = None, average: bool = True, window: int = 8, memory: bool | None = None,
                 on: Tracker | None = None, steady: bool = False, live: float | None = None, one_place: bool | None = None,
                 context: bool = False, by_place: Collection[str] = (), wide: bool = False):
        if window < 1:
            raise ValueError(f"window={window}: a number of frames, 1 (each on its own) or more")
        if max_gap is not None and max_gap < 1:
            raise ValueError(f"max_gap={max_gap}: a number of frames, 1 or more, or None")
        one_place = getattr(model, "family", "instance") != "detect" if one_place is None else bool(one_place)
        same_iou = (0.5 if one_place else 0.7) if same_iou is None else same_iou
        if not 0 < same_iou <= 1:
            raise ValueError(f"same_iou={same_iou}: an IoU, over 0 and up to 1 (off)")
        if live is not None and (isinstance(live, bool) or not live > 0):
            raise ValueError(f"live={live}: how many times a second the model looks, or None (at each frame, which waits for it)")
        can = ["class", *(spec.name for spec in model.aux_specs if not spec.regression)]
        if isinstance(by_place, str) or any(name not in can for name in by_place):
            raise ValueError(f"by_place={by_place!r}: a list of some of {can}")
        if wide and not getattr(model, "xview_cfg", None):
            raise ValueError("wide=True: this model takes one photo at a time: train it with cross-view layers first (xview)")
        has = bool(getattr(model, "propagate", False))
        if memory and not has:
            raise ValueError("memory=True: this model has no memory of the frame before: train it on video first (mode='video')")
        self.model, self.max_gap, self.same_iou = model.eval(), max_gap, float(same_iou)
        self.average, self.window, self.one_place, self._scopes = bool(average), int(window), one_place, _aux_scopes(model)
        self.remembers = has and (int(window) == 1 if memory is None else bool(memory))
        self.imgsz = int(imgsz if imgsz is not None else model.image_size)
        self._keep = dict(conf_thres=conf_thres, max_det=max_det, mask_thresh=mask_thresh, score=score)
        self._amp, self.on, self.live, self.steady, self.context = amp, on, live, bool(steady or live), bool(context)
        self.by_place, self.wide = tuple(by_place), bool(wide)
        self._moves = self.context or bool(by_place) or self.wide  # the looks need the motion between them
        if self._moves:
            _cv2()  # without it, now and not at the second frame
        self._moves = self._moves or one_place and find_spec("cv2") is not None
        self._worker = ThreadPoolExecutor(1, "eomt-live") if live else None
        self._job = None  # live: the look that is on its way, and the small picture of its frame
        self.reset()

    def reset(self) -> None:
        """Forget everything: the next frame is the first of another video."""
        if self._job is not None:
            wait([self._job[0]])
        self._job, self._due = None, -math.inf  # and from when on there can be another
        self._objects = _Objects(self.max_gap, self.same_iou, self.window, self.one_place, self.by_place)
        self._votes: dict[int, dict[int, float]] = {}  # object -> what it may lie on (a place in on's objects) -> how much
        self._steady = Steady() if self.steady else None
        self._context = Context() if self.context else None
        self._views = Views() if self.wide else None
        self._picture: tuple | None = None  # the last frame that the model looked at, small and gray, and its size
        self._rows: dict[int, dict] = {}  # what is on, by the last look (steady): object -> its row when it was last found
        self._looks: list[int] = []  # the frames that the model looked at
        self.frame = 0  # the frames seen
        if self.on is not None:
            self.on.reset()

    @property
    def objects(self) -> int:
        """The objects shown, each once."""
        self._wait()
        return len(self._objects.shown)

    def _wait(self) -> None:
        """Until the look that is on its way ends: what it counts is not to be read in the middle."""
        if self._job is not None:
            wait([self._job[0]])

    def inventory(self) -> list[dict]:
        """The objects of the video so far, one row for each: ``track_id``, ``class`` and ``name``, ``score`` (how likely it is
        there, by all its frames and not only by its best ones: to list what a video has, filter by it), ``aux`` (``{name:
        (value, probability)}``), the frames that showed it (``shown``), the ``first`` and the ``last`` and the ``best``, of its
        highest score; and what it lies ``on``, with a tracker of that. ``joined``: the other numbers that it had, of what turned
        out to be this one (``one_place``)."""
        self._wait()
        rows = []
        for i in self._objects.shown:
            o, at = self._objects.objects[i], self._looks
            rows.append({**self._what(i), "score": o.score(self.window, whole=True), "shown": o.shown, "first": at[o.first],
                         "last": at[o.last], "best": at[o.best[1]], "joined": list(o.had),
                         **({} if self.on is None else {"on": self.lies_on(i)})})
        return rows

    def _what(self, i: int) -> dict:
        """What the object ``i`` is, by all its frames."""
        o, names, aux = self._objects.objects[i], self.model.names, {}
        for spec in self.model.aux_specs:
            if spec.name in o.attrs and (spec.applies_to is None or o.kind in spec.applies_to):
                p = o.attribute(spec.name, len(o.attrs[spec.name]) - 1)
                aux[spec.name] = ((spec.names or {}).get(int(p.argmax()), int(p.argmax())), float(p.max()))
        return {"track_id": o.number, "class": o.kind, "name": names[o.kind] if names else str(o.kind), "aux": aux}

    def lies_on(self, i: int) -> dict | None:
        """What the object ``i`` lies on, of those the ``on`` tracker follows: the one that covered it most, by all the frames
        so far, as a row of :meth:`inventory` (``track_id``, ``class``, ``name``, ``aux``), or None."""
        votes: dict[int, float] = {}
        for j, on in self._votes.items():
            for k, v in on.items() if self._objects.one(j) == i else ():
                k = self.on._objects.one(k)
                votes[k] = votes.get(k, 0.0) + v
        return self.on._what(max(votes, key=votes.get)) if votes else None

    def _lay(self, frame, at: int, result: dict, keep: list[int], who: list[int], picture: tuple | None = None) -> None:
        """Count what the finds of the frame number ``at`` lie on: all that ``on`` shows there and covers ``_LIES`` of a find or more."""
        on = self.on
        below, kept, them = on._look(frame, picture)
        on._looks.append(at)
        on.frame = at + 1
        places = on._objects.show(them, on._keep["conf_thres"])[0]
        key = "masks" if "masks" in result and "masks" in below else "boxes"
        a, b = _pick(result[key], keep), _pick(below[key], [kept[p] for p in places])
        if not len(a) or not len(b):
            return
        share, size = _covered(a, b)
        score, sure = _pick(below["scores"], [kept[p] for p in places]).tolist(), _pick(result["scores"], keep).tolist()
        for k, i in enumerate(who):
            for j, p in enumerate(places):
                if share[k, j] >= _LIES:
                    votes = self._votes.setdefault(i, {})
                    much = share[k, j] * (1 + _SMALL * (1 - size[j])) * score[j] * sure[k]
                    votes[them[p]] = votes.get(them[p], 0.0) + float(much)

    @torch.no_grad()
    def __call__(self, frame, look: bool = True) -> dict:
        if not look and not self.steady:
            raise ValueError("look=False: what was shown goes on without the model with steady=True")
        at, steady = self.frame, self._steady
        if not self.steady:
            self.frame += 1
            return self._see(frame, at)
        steady.see(frame)
        self.frame += 1
        if self.live and at:
            result = self._beside(frame, at, look)
        else:
            result = steady.mix(*self._see(frame, at, steady.picture)) if look else steady.now()
        result["num_detections"], result["frame"] = len(result["scores"]), at
        return result

    def _beside(self, frame, at: int, look: bool) -> dict:
        """A frame, ``live``: what the last look that ended says, where it is now; and if none is on its way and it is time,
        this one is looked at in the other thread."""
        result = None
        if self._job is not None and self._job[0].done():
            (job, then), self._job = self._job, None
            result = self._steady.mix(*job.result(), then)
        now = time.monotonic()
        if look and self._job is None and now >= self._due:
            # its own copy: a camera may write the next frame over this one
            own = frame.copy() if isinstance(frame, (np.ndarray, Image.Image)) else frame
            self._job = self._worker.submit(self._see, own, at, self._steady.picture), self._steady.picture
            self._due = (self._due if now - self._due < 1 / self.live else now) + 1 / self.live
        return self._steady.now() if result is None else result

    @torch.no_grad()
    def _see(self, frame, at: int, picture: tuple | None = None):
        """The model looks at the frame number ``at`` (``picture``: its :func:`gray_of`, if it is there): its result; or,
        ``steady``, what :meth:`Steady.mix` takes."""
        result, keep, who = self._look(frame, picture)
        self._looks.append(at)
        if self.on is not None:
            self._lay(frame, at, result, keep, who, picture)
        places, numbers, scores = self._objects.show(who, self._keep["conf_thres"], self._rows if self.steady else None)
        found, keep, who = set(who), [keep[p] for p in places], [who[p] for p in places]
        result = result if len(keep) == len(result["scores"]) else _pick(result, keep)
        if not self.steady:
            return self._said(_to_cpu(result), who, numbers, scores, at)
        shapes = shapes_of(result)
        result = _to_cpu({**result, **({"masks": result["masks"][:, :0, :0]} if "masks" in result else {})})
        rows = {i: _pick(result, [k]) for k, i in enumerate(who)}
        for i, row in self._rows.items():
            i = self._objects.one(i)
            if i not in found and i not in rows and self._stays(i):
                rows[i] = row
        self._rows, who = rows, list(rows)
        result = _together(list(rows.values())) if rows else result
        numbers = [self._objects.objects[i].number for i in who]
        return {**self._said(result, who, numbers, [self._score(i) for i in who], at), "looked": at}, who, shapes

    def _score(self, i: int) -> float:
        """The score of the object ``i`` now, by its last few looks or by all of its window, with a 0 for each look since it was
        found."""
        o = self._objects.objects[i]
        return max(o.score(w, missed=self._objects.frame - 1 - o.last) for w in (min(_SOON, self.window), self.window))

    def _stays(self, i: int) -> bool:
        """Whether an object that is on, and that the last look did not find, is still on."""
        o = self._objects.objects[i]
        return o.score(self.window, missed=self._objects.frame - 1 - o.last) >= self._keep["conf_thres"] * _STAYS

    @torch.no_grad()
    def whole(self, frames) -> Iterator[dict]:
        """The results of a video that is over, seen to its end before the first of them: a frame shows what the video has, by
        the score of all its frames (:meth:`inventory`'s), where it found it with ``_CLEAR`` of ``conf_thres`` or more, or with
        less between two such frames a ``window`` apart: it did not blink. So an object shows from its first frame, and what
        the end of the video says it was not, never; its number, score and attributes are the same in all its frames. The masks
        wait as runs, a few MB each hundred frames."""
        if self.steady:
            raise ValueError("whole=True shows an object in every frame that has it: steady=True is for a video as it comes")
        conf, seen, clear = self._keep["conf_thres"], deque(), {}
        for t, frame in enumerate(frames):
            result, keep, who = self._look(frame)
            self._looks.append(t)
            self.frame = t + 1
            if self.on is not None:
                self._lay(frame, t, result, keep, who)
            self._objects.show(who, conf)
            result = _pick(result, keep)
            for i, score in zip(who, result["scores"].tolist()):
                if score >= conf * _CLEAR:
                    clear.setdefault(i, []).append(t)
            masks = result.pop("masks", None)
            seen.append((_to_cpu(result), None if masks is None else (encode_masks(masks), tuple(masks.shape[1:])), who))

        def shows(i: int, t: int) -> bool:
            k = bisect_left(clear.get(i, ()), t)
            after, before = clear.get(i, [])[k:k + 1], clear.get(i, [])[max(k - 1, 0):k]
            return after == [t] or bool(after and before) and after[0] - before[0] <= self.window + 1

        one = self._objects.one  # by the end, some turned out to be another
        seen = deque((result, runs, [one(i) for i in who]) for result, runs, who in seen)
        for i in [i for i in clear if one(i) != i]:
            clear[one(i)] = sorted({*clear.get(one(i), ()), *clear.pop(i)})
        places = [[k for k, i in enumerate(who) if i not in who[:k] and shows(i, t)] for t, (*_, who) in enumerate(seen)]
        self._objects.settle([[who[k] for k in there] for there, (*_, who) in zip(places, seen)], conf)
        for t, there in enumerate(places):
            result, runs, who = seen.popleft()
            there = [k for k in there if self._objects.objects[who[k]].number is not None]
            result, who = _pick(result, there), [who[k] for k in there]
            if runs is not None:
                result["masks"] = _decode([runs[0][k] for k in there], runs[1])
            objects = [self._objects.objects[i] for i in who]
            yield self._said(result, who, [o.number for o in objects], [o.score(self.window, whole=True) for o in objects], t)

    def _look(self, frame, picture: tuple | None = None) -> tuple[dict, list[int], list[int]]:
        """The next frame: what it finds (a result of ``predict``, on the device, the best first), the places of the finds that
        stay and the object that each of them is."""
        motion = None
        if self._moves:  # from the last look to this one
            before, self._picture = self._picture, picture or gray_of(frame)
            known = self._steady.motion if self._steady is not None else None
            if known is not None and known[0] is before and known[1] is self._picture:
                motion = known[2]
            elif before is not None and before[1] == self._picture[1]:
                motion = _Motion(before[0], *self._picture)
        model, device = self.model, next(self.model.parameters()).device
        prepared = _preprocess(model, frame, self.imgsz, bool(getattr(model, "preprocess_letterbox", True)), device)
        (_, x, metas), = rect_inputs(_stack([prepared], device), [prepared[1]], model)
        if self.remembers or self._context is not None or self._views is not None:
            dtype, before = _amp_dtype(device, self._amp), {}
            with torch.autocast(device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
                if self._context is not None:
                    grid = tuple(side // model.patch_size for side in x.shape[-2:])
                    holds = tuple(side / model.patch_size for side in metas[0].get("content_hw") or x.shape[-2:])
                    before["trunk"] = self._context(model.eomt.encode_trunk(x), grid, motion, holds)
                if self.remembers:
                    before["memory"] = self._objects.memory
                if self._views is not None:
                    small = self._picture[0].shape
                    before.update(beside=self._views.beside(motion, small), keep=self._views.keeps)
                out = type(model).forward(model, x, **before)
            if self._views is not None:
                self._views.keep(out.get("kept"), small)
        else:  # a photo after another: by the model's engines, if it has them
            out = _forward(model, x, device, self._amp)
        k = self._keep
        conf = k["conf_thres"]
        result = _postprocess(model, out, 0, _size(frame), metas[0], conf if self.window == 1 else conf * _LOW, k["max_det"],
                              k["mask_thresh"], k["score"])
        queries = result["query_idx"]
        return result, *self._objects.take(
            queries.tolist(), result["classes"].tolist(), result["masks" if "masks" in result else "boxes"],
            out["query_embed"][0, queries], out.get("memory"), {n: v["probs"] for n, v in (result.get("aux") or {}).items()},
            result["scores"].tolist(), conf, motion, _size(frame))

    def _said(self, result: dict, who: list[int], numbers: list[int], scores: list[float], at: int) -> dict:
        """A frame's result, on the CPU, with what is of its objects and not of the frame."""
        result["scores"] = torch.tensor(scores, dtype=result["scores"].dtype)
        result["track_ids"], result["frame"] = torch.tensor(numbers, dtype=torch.long), at
        result["num_detections"] = len(who)
        classes = [self._objects.objects[i].kind for i in who]
        result["classes"] = torch.tensor(classes, dtype=result["classes"].dtype)
        for name, said in (result.get("aux") or {}).items() if self.average and who else ():
            probs = torch.from_numpy(self._objects.attributes(who, name, said["probs"].shape[1])).to(said["probs"].dtype)
            if name in self._scopes:
                probs[[c not in self._scopes[name] for c in classes]] = 0
            said["probs"], said["ids"] = probs, torch.where(probs.any(-1), probs.argmax(-1), -1)
        if self.on is not None:
            result["on"] = [self.lies_on(i) for i in who]
        return result


def _covered(a: torch.Tensor, b: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """The share of each of ``a`` that each of ``b`` covers ``(n, m)``, and the share of the frame (of the largest of them,
    for boxes) that each of ``b`` takes ``(m,)``. Boolean masks ``(n, H, W)`` or ``xyxy`` boxes."""
    b = b.to(a.device)
    if a.dim() == 2:
        a, b = a.float(), b.float()
        wh = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0)
        own, size = ((x[:, 2:] - x[:, :2]).clamp(min=0).prod(1) for x in (a, b))
        inter, size = wh.prod(-1), size / size.max().clamp(min=1e-6)
    else:  # a small one is all of its pixels: the most of each cell, not one of them
        step = max(1, math.ceil(max(a.shape[-2:]) / (2 * _GRID)))
        a, b = (F.max_pool2d(x[None].float(), step, ceil_mode=True)[0].flatten(1) for x in (a, b))
        inter, own, size = a @ b.T, a.sum(1), b.mean(1)
    return (inter / own.clamp(min=1e-6)[:, None]).cpu().numpy(), size.cpu().numpy()


def _together(results: list):
    """The rows of several results, one after another."""
    first = results[0]
    if isinstance(first, dict):
        return {k: _together([r[k] for r in results]) for k in first}
    return torch.cat(results) if torch.is_tensor(first) else first


def _decode(runs: list[dict], hw: tuple[int, int]) -> torch.Tensor:
    """The boolean masks ``(N, H, W)`` of COCO runs."""
    from pycocotools import mask as mask_utils

    if not runs:
        return torch.zeros((0, *hw), dtype=torch.bool)
    return torch.from_numpy(np.ascontiguousarray(mask_utils.decode(runs).transpose(2, 0, 1))).bool()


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


class Track:
    """A video being followed: an iterator of its :class:`Tracker` results, one a frame, and, at any point, the
    :meth:`Tracker.inventory` of the objects it has shown so far."""

    def __init__(self, tracker: Tracker, results):
        self.tracker, self._results = tracker, results

    def __iter__(self):
        return self

    def __next__(self) -> dict:
        return next(self._results)

    def inventory(self) -> list[dict]:
        return self.tracker.inventory()

    def close(self) -> None:
        """Stop here: what was drawn so far is a whole file."""
        self._results.close()


def track(model, source, *, plot: bool = False, save: str = "runs/track", fps: float | None = None, whole: bool = False,
          every: int = 1, verbose: bool = True, alpha: float = 0.35, show_scores: bool = False, **kw) -> Track:
    """Follow the objects of a video: one :class:`Tracker` result a frame, as they are asked for (:class:`Track`), and in
    the end what the video has (``.inventory()``). ``source``: a video file (needs
    OpenCV, the ``track`` extra), a folder of images or a list of them, or any iterable of frames, such as a camera's.
    ``plot``: also write ``<save>/<name>.mp4`` with each object in a colour of its own (``fps``: the video's, else 10), as
    the results are read. ``whole``: see the video to its end first, and show in each frame what the video has
    (:meth:`Tracker.whole`): for a file, not for a camera. ``every``: the model looks at one frame out of so many, and what it
    showed goes with the picture in the others (with ``steady=True``). ``kw``: the :class:`Tracker`'s (its ``memory``: off with ``whole``)."""
    if whole and plot and isinstance(source, Iterator):
        raise ValueError("track(whole=True, plot=True) goes over the frames twice: give a video file, a folder or a list")
    if every < 1 or every > 1 and not kw.get("steady"):
        raise ValueError(f"every={every}: 1 (each frame), or more with steady=True, which shows the frames between two looks")
    if whole and kw.get("memory") is None:
        kw["memory"] = False  # all the frames are put together, as with a window
    tracker = Tracker(model, **kw)
    return Track(tracker, _follow(tracker, source, plot, save, fps, whole, every, verbose, alpha, show_scores))


def _follow(tracker: Tracker, source, plot: bool, save: str, fps: float | None, whole: bool, every: int, verbose: bool,
            alpha: float, show_scores: bool):
    """The results of :func:`track`, one a frame."""
    model = tracker.model
    frames, own = _frames(source)
    if whole:
        results = tracker.whole(progress(frames, desc="track", unit="frame", leave=False, disable=not verbose))
        pairs = zip(results, _frames(source)[0] if plot else repeat(None))
    else:
        pairs = ((tracker(frame, look=t % every == 0), frame) for t, frame in enumerate(frames))
    names, aux = model.names, {s.name: s.names for s in model.aux_specs}
    writer = dst = None
    t0 = time.perf_counter()
    try:
        for result, frame in pairs:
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
