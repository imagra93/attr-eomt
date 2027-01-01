"""The photo that goes with a frame of a video: :class:`Views`, for ``Tracker(wide=True)``.

Near a thing, a frame does not show what it is a part of. A model that takes several photos of one thing (``xview``) can be given
one more: a frame from before, taken from farther, that shows this place and what is around it. It does not run twice for that:
what a photo leaves for the others (the keys and the values of its cross-view layers) is kept when it is seen, and read later by as
many frames as want it (:meth:`eomt.model.EoMTEncoder.forward`, ``keep`` and ``beside``).

Which one goes with a frame is told by the picture alone. From a frame to the next it shifts, turns and zooms; one after
another, these say where in each frame kept the present one lies, and how much wider that one was."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .motion import Motion

#: The frame that goes with another holds this share of its picture or more, and is so many times wider or more.
_HOLDS, _WIDER = 0.7, 1.3
#: One look of so many is kept, at most so many of them (the narrowest goes), and for so many looks: where the kept ones are is
#: a little less known with each.
_EVERY, _MOST, _OLD = 8, 6, 480


@dataclass(eq=False)
class View:
    """A frame that is kept: the ``size`` of its small picture, what others can read of it (``said``: None until the model has
    seen it), how many looks ago it was, and the matrix that takes a pixel of the present picture to where it was in it."""

    size: tuple[int, int]
    said: list | None = None
    age: int = 0
    to: np.ndarray = field(default_factory=lambda: np.eye(3))

    @property
    def wider(self) -> float:
        """How many times wider than the present frame it is."""
        return 1 / max(float(np.hypot(self.to[0, 0], self.to[1, 0])), 1e-6)

    def holds(self) -> float:
        """The share of the present picture that is in it."""
        h, w = self.size
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        now = (corners @ self.to[:2, :2].T + self.to[:2, 2]).astype(np.float32)
        return cv2.intersectConvexConvex(now, corners)[0] / max(cv2.contourArea(now), 1e-3)


class Views:
    """The frames kept of a video: :meth:`move` at each frame, and at each look :meth:`next`."""

    def __init__(self):
        self._kept: list[View] = []
        self._looks = 0

    def move(self, motion: Motion | None) -> None:
        """The picture went on by ``motion`` (None: it is another one)."""
        step = None if motion is None else motion.whole
        if step is None:
            self._kept = []
        for v in self._kept:
            v.to = v.to @ step

    def next(self, size: tuple[int, int]) -> tuple[View | None, View | None]:
        """For a look at the present frame, whose small picture is of ``size``: the frame that goes with it, the widest of those
        that hold its place, if there is one; and the :class:`View` of this one to fill, if it is one to keep."""
        self._kept = [v for v in self._kept if v.said is not None and v.age < _OLD]
        there = [v for v in self._kept if v.wider >= _WIDER and v.holds() >= _HOLDS]
        new = View(size) if self._looks % _EVERY == 0 else None
        for v in self._kept:
            v.age += 1
        self._looks += 1
        if new is not None:
            if len(self._kept) >= _MOST:
                self._kept.remove(min(self._kept, key=lambda v: v.wider))
            self._kept.append(new)
        return max(there, key=lambda v: v.wider, default=None), new
