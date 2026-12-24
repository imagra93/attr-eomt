"""What a model saw of a place in the frames before, as context for this one: :class:`Context`, what ``Tracker(context=True)`` uses.

A model of photos looks at each frame anew, and a noise that no eye sees is enough for it to change its mind. Its ViT turns a
frame into a grid of features and its last blocks, with the queries, look for the objects there. In between, the feature of each
patch is averaged with the one of the same place in the frames before, carried along with the picture (its optical flow). It is
the aggregation of features of video detectors (FGFA, arXiv 1703.10025), with one memory for all the frames and nothing trained:
of a frame alone the model says what it says of a photo."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from .steady import _SIDE, _cv2, _mesh, _Motion

#: The most frames that the memory of a patch counts for against the new one, and how alike they must be: a memory weighs
#: ``frames * exp((cosine - 1) / _ALIKE)``.
_FRAMES, _ALIKE = 4, 0.1
#: The share of a patch whose motion must be sure for it to have a memory.
_SURE = 0.7


class Context:
    """The features of the frames of a video, in order: ``context(x, trunk)`` gives those of a frame with what is remembered of
    the ones before, to go on with (``model(x, trunk=...)``)."""

    def __init__(self, model):
        _cv2()  # without it, now and not at the second frame
        self.model = model
        self._picture: np.ndarray | None = None  # the last frame, small and gray
        self._memory: tuple[torch.Tensor, torch.Tensor] | None = None  # its patches (1, n, hidden), and the frames in each (1, n)

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, trunk: torch.Tensor) -> torch.Tensor:
        """``x`` ``(1, 3, H, W)``: the frame as the model takes it. ``trunk``: its ``encode_trunk``, ``(1, prefix + n, hidden)``."""
        grid = tuple(side // self.model.patch_size for side in x.shape[-2:])
        start = trunk.shape[1] - grid[0] * grid[1]  # the class and register tokens come first
        before, self._picture = self._picture, self._small(x)
        patches = trunk[:, start:].float()
        frames = torch.ones(patches.shape[:2], device=x.device)
        if before is not None and before.shape == self._picture.shape:
            memory, held = self._carried(_Motion(before, self._picture), grid)
            weight = held.clamp(max=_FRAMES) * torch.exp((F.cosine_similarity(memory, patches, dim=-1) - 1) / _ALIKE)
            patches = (patches + weight[..., None] * memory) / (1 + weight)[..., None]
            frames = 1 + weight
            trunk = torch.cat((trunk[:, :start], patches.to(trunk.dtype)), dim=1)
        self._memory = patches, frames
        return trunk

    def _small(self, x: torch.Tensor) -> np.ndarray:
        """The input as a gray picture of ``_SIDE``, for the flow."""
        std, mean = (torch.as_tensor(getattr(self.model, name), device=x.device).float().view(1, 3, 1, 1) for name in ("pixel_std", "pixel_mean"))
        gray = (x.float() * std + mean).mean(1, keepdim=True)
        k = _SIDE / max(x.shape[-2:])
        gray = F.interpolate(gray, [max(16, round(side * k)) for side in x.shape[-2:]], mode="area")[0, 0]
        return (gray * 255).round().clamp(0, 255).byte().cpu().numpy()

    def _carried(self, motion: _Motion, grid: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        """The memory of what each patch of this frame shows, ``(1, n, hidden)``, and the frames in it ``(1, n)``: 0 where the
        motion is not sure or it was out of the picture."""
        memory, frames = self._memory
        h, w = motion.sure.shape
        xs, ys = _mesh(h, w)
        came = np.stack([(xs + motion.back[..., 0] + 0.5) / w * 2 - 1, (ys + motion.back[..., 1] + 0.5) / h * 2 - 1,
                         motion.sure.astype(np.float32)])
        came = F.interpolate(torch.from_numpy(came)[None].to(memory.device), grid, mode="area")[0]
        known = torch.cat((memory, frames[..., None]), dim=-1).transpose(1, 2).unflatten(2, grid)
        known = F.grid_sample(known, came[:2].permute(1, 2, 0)[None], mode="bilinear", align_corners=False, padding_mode="border")
        known = known.flatten(2).transpose(1, 2)
        return known[..., :-1], known[..., -1] * (came[2].flatten()[None] >= _SURE)
