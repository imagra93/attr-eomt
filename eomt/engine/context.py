"""What a model saw of a place in the frames before, as context for this one: :class:`Context`, what ``Tracker(context=True)`` uses.

A model of photos looks at each frame anew, and a noise that no eye sees is enough for it to change its mind. Its ViT turns a
frame into a grid of features and its last blocks, with the queries, look for the objects there. In between, the feature of each
patch is averaged with the one of the same place in the frames before, carried along with the picture (its optical flow). It is
the aggregation of features of video detectors (FGFA, arXiv 1703.10025), with one memory for all the frames and nothing trained:
of a frame alone the model says what it says of a photo."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812

from .steady import _Motion

#: The most frames that the memory of a patch counts for against the new one, and how alike they must be: a memory weighs
#: ``frames * exp((cosine - 1) / _ALIKE)``.
_FRAMES, _ALIKE = 4, 0.1
#: The share of a patch whose motion must be sure for it to have a memory.
_SURE = 0.7


class Context:
    """The features of the frames of a video, in order: ``context(trunk, grid, motion)`` gives those of a frame with what is
    remembered of the ones before, to go on with (``model(x, trunk=...)``)."""

    def __init__(self):
        # the patches of the last frame (1, n, hidden), and how many frames each holds (1, n)
        self._memory: tuple[torch.Tensor, torch.Tensor] | None = None

    @torch.no_grad()
    def __call__(self, trunk: torch.Tensor, grid: tuple[int, int], motion: _Motion | None = None,
                 holds: tuple[float, float] | None = None) -> torch.Tensor:
        """``trunk``: a frame's ``encode_trunk``, ``(1, prefix + n, hidden)``, of ``grid`` rows and columns of patches.
        ``motion``: from the frame before to this one; without it, what was remembered is forgotten. ``holds``: the rows and
        columns of patches that the picture takes, from the first on (all of them): the rest is padding."""
        start = trunk.shape[1] - grid[0] * grid[1]  # the class and register tokens come first
        patches = trunk[:, start:].float()
        frames = torch.ones(patches.shape[:2], device=trunk.device)
        if motion is not None and self._memory is not None and self._memory[0].shape == patches.shape:
            memory, held = self._carried(motion, grid, holds or grid)
            weight = held.clamp(max=_FRAMES) * torch.exp((F.cosine_similarity(memory, patches, dim=-1) - 1) / _ALIKE)
            patches = (patches + weight[..., None] * memory) / (1 + weight)[..., None]
            frames = 1 + weight
            trunk = torch.cat((trunk[:, :start], patches.to(trunk.dtype)), dim=1)
        self._memory = patches, frames
        return trunk

    def _carried(self, motion: _Motion, grid: tuple[int, int], holds: tuple[float, float]) -> tuple[torch.Tensor, torch.Tensor]:
        """The memory of what each patch of this frame shows, ``(1, n, hidden)``, and the frames in it ``(1, n)``: 0 where the
        motion is not sure or it was out of the picture."""
        memory, frames = self._memory
        rows, cols = (max(1, min(n, round(k))) for n, k in zip(grid, holds))
        came = F.interpolate(motion.came(memory.device)[None], (rows, cols), mode="area")[0]
        known = torch.cat((memory, frames[..., None]), dim=-1).transpose(1, 2).unflatten(2, grid)
        known = F.grid_sample(known[..., :rows, :cols], came[:2].permute(1, 2, 0)[None], mode="bilinear", align_corners=False,
                              padding_mode="border")
        known[:, -1] *= came[2] >= _SURE
        known = F.pad(known, (0, grid[1] - cols, 0, grid[0] - rows)).flatten(2).transpose(1, 2)
        return known[..., :-1], known[..., -1]
