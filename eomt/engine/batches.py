"""What a training run sees at each step: :class:`Batches` (the photos) and :class:`Seeded` (the random numbers of each
photo's augmentation). Both depend on the run's seed, the epoch and the photo only: a run sees the same with any number
of data workers, and one cut short goes on from the middle of an epoch as if it had never stopped."""

from __future__ import annotations

import hashlib
import math
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .distributed import rank, world_size


class Batches:
    """The batches of an epoch, keys ``(epoch, index, copy)`` of a :class:`Seeded` dataset: each of the ``n`` items once,
    ``batch`` per process at each step, in an order drawn from the seed and :attr:`epoch` alike in every process.

    ``shapes``, each item's input ``(height, width)`` (rectangular inputs): a step takes items of one shape, the same on
    every GPU. The few left over at the end of an epoch (less than one step per shape) go together, padded
    (:func:`~eomt.data.collate_train`): as many steps as without the shapes. ``shares``, of the steps at each input
    size: the dataset holds the items once per size (``ConcatDataset`` of :meth:`~eomt.data.CocoInstanceSeg.at_imgsz`
    views), and all of a step's move to the view drawn. ``weights``, how often each item is seen against the others: an
    epoch still has ``n``, some of them more than once (the copies count from 0) and others not at all. :attr:`start`: the
    epoch's first step (a run that goes on from the middle of it); the length stays the whole epoch's.

    With several input sizes (``shapes``; ``sizes``: the input size of each of the ``shares``; ``pixels``: those of each
    item, a set of photos), an epoch begins by its largest step: a batch that does not fit in memory stops the run there,
    not hours into it."""

    def __init__(self, n: int, batch: int, *, seed: int, drop_last: bool, shapes=None, shares=(), sizes=(), pixels=None,
                 weights=None):
        self.shapes = [()] * n if shapes is None else [tuple(s) for s in shapes]
        self.step, self.seed, self.drop_last, self.shares = batch * world_size(), seed, drop_last, tuple(shares)
        self.sizes, self.pixels = tuple(sizes) or (1,) * max(1, len(self.shares)), pixels
        self.weights = None if weights is None else [w * n / sum(weights) for w in weights]  # expected times an epoch
        self.epoch = self.start = 0

    def __len__(self) -> int:
        n = len(self.shapes)
        return n // self.step if self.drop_last else math.ceil(n / self.step)

    def _items(self, rng: random.Random) -> list[tuple[int, int]]:
        """The epoch's ``n`` items ``(index, copy)``. With ``weights``, each its expected number of times, rounded up or
        down at random (systematic sampling)."""
        order = rng.sample(range(len(self.shapes)), len(self.shapes))
        if self.weights is None:
            return [(i, 0) for i in order]
        out, expected, u = [], 0.0, rng.random()
        for i in order:
            expected += self.weights[i]
            out += [(i, copy) for copy in range(int(expected + u) - len(out))]
        out = (out + [(order[0], len(order))])[:len(order)]  # the last one may be lost to rounding
        rng.shuffle(out)
        return out

    def _load(self, step: list[tuple[int, int]], view: int) -> int:
        """The size of ``step`` against the others': of its sets, or of a photo's input, padded to the step's largest height
        and width."""
        if self.pixels is not None:
            return self.sizes[view] ** 2 * sum(self.pixels[i] for i, _ in step)
        return self.sizes[view] ** 2 * math.prod(max(side) for side in zip(*(self.shapes[i] for i, _ in step)))

    def __iter__(self):
        n, world = len(self.shapes), world_size()
        rng = random.Random(f"{self.seed}-{self.epoch}")
        steps, waiting = [], {}
        for i, copy in self._items(rng):
            same = waiting.setdefault(self.shapes[i], [])
            same.append((i, copy))
            if len(same) == self.step:
                steps.append(waiting.pop(self.shapes[i]))
        rest = [i for shape in sorted(waiting) for i in waiting[shape]]
        steps += [rest[k:k + self.step] for k in range(0, len(rest), self.step)]
        steps = steps[:len(self)]  # drop_last: the last, incomplete one
        rng.shuffle(steps)
        views = rng.choices(range(len(self.shares)), self.shares, k=len(steps)) if self.shares else [0] * len(steps)
        if steps:
            largest = max(range(len(steps)), key=lambda k: self._load(steps[k], views[k]))
            for x in (steps, views):
                x[0], x[largest] = x[largest], x[0]
        for step, view in zip(steps[self.start:], views[self.start:]):
            # an incomplete step (no drop_last): some items twice, so that every process has as many
            mine = (step * world)[:math.ceil(len(step) / world) * world][rank()::world]
            yield [(self.epoch, view * n + i, copy) for i, copy in mine]


class Seeded(Dataset):
    """``data`` read by the keys ``(epoch, index, copy)``, each item with random numbers of its own (torch's, Python's and
    numpy's), drawn from the seed and the key. Those of the model, in the same process without workers, stay apart."""

    def __init__(self, data, seed: int):
        self.data, self.seed = data, seed

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, key: tuple[int, int, int]):
        epoch, i, copy = key
        digest = hashlib.blake2b(f"{self.seed}-{epoch}-{i}{f'-{copy}' if copy else ''}".encode(), digest_size=8).digest()
        seed = int.from_bytes(digest, "little")
        random.seed(seed)
        np.random.seed(seed % 2**32)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed % 2**63)  # torch.manual_seed would queue a call for the GPUs too
            return self.data[i]
