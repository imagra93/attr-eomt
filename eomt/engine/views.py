"""The photo that goes with a frame of a video: :class:`Views`, what ``Tracker(wide=True)`` uses.

Near a thing, a frame does not show what it is a part of. A model that takes several photos of one thing (``xview``) can be
given one more: a frame from before, taken from farther, that shows this place and what is around it. It does not run twice for
that: what a photo leaves for the others (the keys and the values of its cross-view layers) is kept when it is seen, and read
later by as many frames as want it (``EoMTEncoder.forward(keep=True)`` and ``beside``).

Which one goes with a frame is told by the picture alone. The optical flow from a look to the next says how it moved: a shift, a
turn and a zoom. One after another, they say where in each kept frame the present one lies, and how much wider that one was."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .steady import _cv2, _Motion

#: The frame that goes with another holds this share of its picture or more, and is so many times wider or more.
_HOLDS, _WIDER = 0.7, 1.3
#: One look of so many is kept, up to so many of them (the narrowest goes), and for so many looks: each adds its error to where
#: the kept ones are.
_EVERY, _MOST, _OLD = 8, 6, 480
#: The motion is that of one shift, turn and zoom if so many of the points it is measured on, one each ``_STEP`` pixels, are
#: sure, and this share of them all; and a zoom from a look to the next is of less than ``_ZOOM``. If not, it is another picture.
_POINTS, _SHARE, _STEP, _ZOOM = 40, 0.15, 8, 2.0


@dataclass(eq=False)
class _View:
    """A frame that was kept: what others read of it, the size of its small picture, how many looks ago it was, and the matrix
    that takes a pixel of the present picture to where it was in it."""

    said: list
    size: tuple[int, int]
    age: int
    to: np.ndarray

    @property
    def wider(self) -> float:
        """How many times wider than the present frame it is."""
        return 1 / max(float(np.hypot(self.to[0, 0], self.to[1, 0])), 1e-6)

    def holds(self, size: tuple[int, int]) -> float:
        """The share of the present picture, of ``size``, that is in it."""
        (h, w), (rows, cols) = size, self.size
        corners = (self.to @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1.0]]))[:2].T.astype(np.float32)
        its = np.array([[0, 0], [cols, 0], [cols, rows], [0, rows]], np.float32)
        return _cv2().intersectConvexConvex(corners, its)[0] / max(_cv2().contourArea(corners), 1e-3)


class Views:
    """The frames kept of a video. For each look, in order: ``beside(motion, size)`` gives what goes with it, and
    :meth:`keep` takes what it leaves, if it :attr:`keeps`."""

    def __init__(self):
        self._kept: list[_View] = []
        self._looks = 0

    @property
    def keeps(self) -> bool:
        """Whether this look is one to be kept."""
        return self._looks % _EVERY == 0

    def beside(self, motion: _Motion | None, size: tuple[int, int]) -> list:
        """What goes with a frame whose small picture is of ``size`` (rows, columns), and that ``motion`` brought here from the
        look before (None: another video, or a cut): of the frames kept that hold its place, the widest; or nothing."""
        step = None if motion is None else moved(motion)
        self._kept = [] if step is None else [_View(v.said, v.size, v.age + 1, v.to @ step) for v in self._kept if v.age < _OLD]
        there = [v for v in self._kept if v.wider >= _WIDER and v.holds(size) >= _HOLDS]
        return [max(there, key=lambda v: v.wider).said] if there else []

    def keep(self, said: list | None, size: tuple[int, int]) -> None:
        """The look is over. ``said``: what the model left of it for others, if it is to be kept."""
        self._looks += 1
        if said is None:
            return
        if len(self._kept) >= _MOST:
            self._kept.remove(min(self._kept, key=lambda v: v.wider))
        self._kept.append(_View(said, size, 0, np.eye(3)))


def moved(motion: _Motion) -> np.ndarray | None:
    """The shift, turn and zoom ``(3, 3)`` that takes a pixel of a picture to where it was in the one before; None if its motion
    is not one: another picture."""
    h, w = motion.sure.shape
    y, x = (n.ravel() for n in np.mgrid[_STEP // 2:h:_STEP, _STEP // 2:w:_STEP])
    sure = motion.sure[y, x]
    if sure.sum() < max(_POINTS, _SHARE * len(sure)):
        return None
    here = np.stack([x, y], 1)[sure].astype(np.float32)
    step, _ = _cv2().estimateAffinePartial2D(here, here + motion.back[y, x][sure], method=_cv2().RANSAC, ransacReprojThreshold=2.0,
                                             maxIters=300)
    if step is None or not 1 / _ZOOM < np.hypot(step[0, 0], step[1, 0]) < _ZOOM:
        return None
    return np.vstack([step, [0, 0, 1]])
