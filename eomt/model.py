"""EoMT architecture, model wrapper and DINOv2 backbone initialization.

This module holds the full pure-PyTorch EoMT forward path plus the trainable
wrapper around it:

* :class:`EoMTEncoder` reimplements ``transformers.EomtForUniversalSegmentation``'s
  forward — a DINOv2-with-registers ViT whose last ``num_blocks`` layers carry
  learnable queries with masked attention, plus the mask/class prediction heads —
  using only ``torch`` (no transformers *model code*). Submodule attribute names
  mirror the HF model **exactly**, so a checkpoint trained with the HF model loads
  with zero missing/unexpected keys and produces numerically identical outputs
  (verified on CPU/fp32 in ``tests/test_parity.py``). Only the config
  (``transformers.EomtConfig``) and the DINOv2 backbone loader are still sourced
  from transformers.
* :class:`EoMTModel` is a thin ``nn.Module`` around :class:`EoMTEncoder`. Its
  forward returns the segmentation loss during training (class CE + mask CE + dice,
  computed with Hungarian matching on the mask-logit grid and per-layer deep
  supervision) and the raw query logits dict at inference. It also owns the
  optional secondary per-instance classification heads (attributes).
* :func:`load_dinov2_backbone` initializes the ViT encoder from pretrained
  DINOv2-with-registers weights; the mask/class prediction head is left random and
  learned during training. :func:`load_eomt_weights` starts all but the classes from
  a trained EoMT instead (e.g. on COCO), and :func:`load_pretrained` picks either.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch.utils.checkpoint import checkpoint

from ._log import LOG
from .aux_cls import _index
from .box_loss import DetectionLoss
from .config import (
    DEFAULT_IMAGE_SIZE,
    EOMT_CONFIGS,
    PATCH_SIZE,
    AuxHeadSpec,
    build_eomt_config,
    normalize_loss_weights,
)
from .loss import EoMTLoss, MaskTargets, match_clips, match_predictions
from .matcher import DEFAULT_MATCHER, SetMatcher
from .preprocess import IMAGENET_MEAN, IMAGENET_STD

_is_exporting = getattr(torch.compiler, "is_exporting", torch.compiler.is_compiling)  # torch 2.6: an export compiles

#: Supported task families. ``"instance"`` is the original mask-classification head;
#: ``"detect"`` swaps the mask head for a DETR-style box-regression head.
FAMILIES = ("instance", "detect")


# ---------------------------------------------------------------------------
# EoMT architecture (pure PyTorch; submodule names mirror the HF model exactly)
# ---------------------------------------------------------------------------


@dataclass
class EoMTOutput:
    """Minimal output object; attribute access mirrors the HF dataclass.

    ``masks_queries_logits`` is populated for the ``"instance"`` family;
    ``pred_boxes`` (per-query normalized ``cxcywh``) for the ``"detect"`` family.
    """

    loss: torch.Tensor | None = None
    class_queries_logits: torch.Tensor | None = None
    masks_queries_logits: torch.Tensor | None = None
    pred_boxes: torch.Tensor | None = None
    quality_logits: torch.Tensor | None = None  # instance family: predicted mask IoU (logits) of the quality head
    last_hidden_state: torch.Tensor | None = None
    indices: list | None = None  # training: the final prediction's query -> target matching
    xview_attn: list | None = None  # keep_xview_attn: per cross-view sublayer and set, its query rows and keys
    memory: torch.Tensor | None = None  # a model for video: its queries after the last block, what the next frame takes
    kept: list | None = None  # keep: what another photo reads of this one, per cross-view sublayer (its keys and values)


def _act(name: str):
    """Resolve an activation by config name (only 'gelu' is used by the presets)."""
    if name == "gelu":
        return nn.GELU()  # exact erf gelu, matches ACT2FN['gelu']
    raise NotImplementedError(f"hidden_act={name!r} not supported by EoMTEncoder.")


class PatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        ps = config.patch_size
        self.num_channels = config.num_channels
        self.num_patches = (config.image_size // ps) * (config.image_size // ps)
        self.projection = nn.Conv2d(config.num_channels, config.hidden_size, kernel_size=ps, stride=ps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.projection(pixel_values).flatten(2).transpose(1, 2)


class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.register_tokens = nn.Parameter(torch.zeros(1, config.num_register_tokens, config.hidden_size))
        self.patch_embeddings = PatchEmbeddings(config)
        num_patches = self.patch_embeddings.num_patches
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.num_prefix_tokens = 1 + config.num_register_tokens
        self.position_embeddings = nn.Embedding(num_patches, config.hidden_size)
        self.register_buffer("position_ids", torch.arange(num_patches).expand((1, -1)), persistent=False)
        # The pos-embed table is stored at the *trained* grid; ``forward`` interpolates
        # it to whatever grid the actual input implies, so the model runs at any size.
        self.patch_size = config.patch_size
        g = config.image_size // config.patch_size
        self.base_grid = (g, g)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch_size = pixel_values.shape[0]
        target_dtype = self.patch_embeddings.projection.weight.dtype
        embeddings = self.patch_embeddings(pixel_values.to(dtype=target_dtype))
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        register_tokens = self.register_tokens.expand(batch_size, -1, -1)
        grid = (pixel_values.shape[-2] // self.patch_size, pixel_values.shape[-1] // self.patch_size)
        embeddings = embeddings + self.positions(grid)
        embeddings = torch.cat([cls_tokens, register_tokens, embeddings], dim=1)
        return self.dropout(embeddings)

    def positions(self, grid: tuple[int, int]) -> torch.Tensor:
        """The patches' position embeddings ``(1, patches, hidden)`` for an input of ``grid`` (rows, columns): the
        trained table, bicubically interpolated to the grid's longer side when that is another, and its top left part
        when the input is not square: a photo without the padding of its letterbox (:func:`eomt.preprocess.rect_canvas`),
        whose patches stay where they are in the square."""
        side = max(grid)
        if (side, side) == self.base_grid:
            pos = self.position_embeddings(self.position_ids)
        else:
            pos = _interp_pos_grid(self.position_embeddings.weight, self.base_grid, (side, side))[None]
        if grid != (side, side):
            pos = pos.unflatten(1, (side, side))[:, :grid[0], :grid[1]].flatten(1, 2)
        return pos


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.scale = self.head_dim**-0.5
        self.dropout = config.attention_dropout
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def qkv(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The queries, keys and values. In training the three projections are one product: under autocast each linear
        layer casts its input to bf16 and keeps the copy for the backward, so three of them do it three times."""
        projections = (self.q_proj, self.k_proj, self.v_proj)
        if not self.training:
            return tuple(proj(hidden_states) for proj in projections)
        weight = torch.cat([proj.weight for proj in projections])
        bias = torch.cat([proj.bias for proj in projections])
        return F.linear(hidden_states, weight, bias).chunk(3, dim=-1)

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None):
        """The op HF's sdpa path runs. Dropout only in training."""
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale,
                                              dropout_p=self.dropout if self.training else 0.0)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None,
                query_span: tuple[int, int] | None = None):
        """``attention_mask`` (True: may attend) has the rows of the first tokens (the queries); the others attend to
        every token. With ``query_span`` ``(nq, start)``, also returns where the first ``nq`` tokens (the queries) look:
        their attention over the tokens from ``start`` on (the patches), softmax per head then averaged ``(B, nq, P)``."""
        b, n, _ = hidden_states.shape
        shape = (b, n, self.num_heads, self.head_dim)
        q, k, v = (x.view(shape).transpose(1, 2) for x in self.qkv(hidden_states))
        looks = None
        if query_span is not None:
            nq, start = query_span
            with torch.no_grad():
                scores = torch.matmul(q[:, :, :nq], k[:, :, start:].transpose(-1, -2)).float() * self.scale
                looks = scores.softmax(-1).mean(1)
        if attention_mask is None:
            attn = self._attend(q, k, v)
        else:  # the masked rows apart: a mask takes the slower kernel, with every row in it
            rows = attention_mask.shape[-2]
            attn = torch.cat((self._attend(q[:, :, :rows], k, v, attention_mask), self._attend(q[:, :, rows:], k, v)), dim=2)
        attn = attn.transpose(1, 2).reshape(b, n, self.embed_dim)
        if query_span is not None:
            return self.out_proj(attn), looks
        return self.out_proj(attn)


class LayerScale(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.lambda1 = nn.Parameter(config.layerscale_value * torch.ones(config.hidden_size))

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return hidden_state * self.lambda1


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_features = int(config.hidden_size * config.mlp_ratio)
        self.fc1 = nn.Linear(config.hidden_size, hidden_features, bias=True)
        self.activation = _act(config.hidden_act)
        self.fc2 = nn.Linear(hidden_features, config.hidden_size, bias=True)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation(self.fc1(hidden_state)))


class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.use_swiglu_ffn:
            raise NotImplementedError("use_swiglu_ffn=True is not supported by EoMTEncoder.")
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = Attention(config)
        self.layer_scale1 = LayerScale(config)
        self.drop_path = nn.Identity()  # drop_path_rate is 0 for all presets
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = MLP(config)
        self.layer_scale2 = LayerScale(config)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None,
                query_span: tuple[int, int] | None = None):
        """``query_span``: also return where the queries look (:class:`Attention`)."""
        attn = self.attention(self.norm1(hidden_states), attention_mask, query_span)
        looks = None
        if query_span is not None:
            attn, looks = attn
        attn = self.layer_scale1(attn)
        hidden_states = self.drop_path(attn) + hidden_states
        out = self.norm2(hidden_states)
        out = self.mlp(out)
        out = self.layer_scale2(out)
        out = self.drop_path(out) + hidden_states
        return (out, looks) if query_span is not None else out


class LayerNorm2d(nn.LayerNorm):
    def __init__(self, num_channels, eps=1e-6, affine=True):
        super().__init__(num_channels, eps=eps, elementwise_affine=affine)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = hidden_state.permute(0, 2, 3, 1)
        hidden_state = F.layer_norm(hidden_state, self.normalized_shape, self.weight, self.bias, self.eps)
        return hidden_state.permute(0, 3, 1, 2)


class ScaleLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        self.conv1 = nn.ConvTranspose2d(h, h, kernel_size=2, stride=2)
        self.activation = _act(config.hidden_act)
        self.conv2 = nn.Conv2d(h, h, kernel_size=3, padding=1, groups=h, bias=False)
        self.layernorm2d = LayerNorm2d(h)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.conv2(hidden_states)
        return self.layernorm2d(hidden_states)


class ScaleBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.block = nn.ModuleList([ScaleLayer(config) for _ in range(config.num_upscale_blocks)])

    def forward(self, hidden_states: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """``steps`` runs only the first ``steps`` upscale steps (``None`` = all)."""
        for block in self.block[:steps]:
            hidden_states = block(hidden_states)
        return hidden_states


#: The pixel-detail branch (``EoMTModel(detail_branch=...)``, saved in the checkpoint as ``detail_branch``): its width,
#: whether it feeds the FPN's fine level (``fine``), whether the final mask gets one more upscale step from its
#: stride-2 features (``upscale``: masks at 8x the patch grid, 368 x 368 at 644 px), and whether every query block gains
#: a deformable cross-attention into its stride-4 features and the FPN's fine level (``deform``).
DEFAULT_DETAIL_BRANCH: dict = {"width": 128, "fine": True, "upscale": False, "deform": False}


def check_detail_branch(detail_branch: dict | None, *, fpn_scales, num_upscale_blocks: int | None) -> None:
    """What the pixel-detail branch needs of the rest of the model, raised as building it would (and
    :func:`eomt.engine.train.check_train` before a run): ``fine`` adds to the FPN's 2x level, ``upscale`` follows the
    mask head's 4x (``num_upscale_blocks`` 2; ``None`` = the size presets', 2)."""
    if not detail_branch:
        return
    if detail_branch.get("fine") and 2.0 not in (fpn_scales or ()):
        raise ValueError("detail_branch fine=True adds to the FPN's 2x level: fpn_scales must include 2.0")
    if detail_branch.get("upscale") and (num_upscale_blocks or 2) != 2:
        # its step goes to the stride-2 features' fixed 8x grid: one x2 step only after the head's 4x
        raise ValueError(f"the detail branch's upscale needs num_upscale_blocks 2 (4x), not {num_upscale_blocks}")

#: The deformable cross-attention's shape: value width, heads, levels' sampling points per head.
DEFORM_DIM, DEFORM_HEADS, DEFORM_POINTS = 256, 8, 4


class DeformableQueryAttention(nn.Module):
    """One query block's deformable cross-attention (Deformable DETR) into the detail levels: each query samples
    ``points`` points per head and level around its reference point, at learned offsets (in cells of each level) and
    with learned weights (softmax over the levels' points). The reference point is where the query looks in its block
    (the centroid of its attention over the patches). Sampling is ``F.grid_sample`` (bilinear), which TensorRT
    converts; the output projection starts at zero, so the sublayer starts as the identity."""

    def __init__(self, hidden: int, levels: int, dim: int = DEFORM_DIM, heads: int = DEFORM_HEADS,
                 points: int = DEFORM_POINTS):
        super().__init__()
        self.heads, self.levels, self.points, self.dim = heads, levels, points, dim
        self.norm = nn.LayerNorm(hidden)
        self.offsets = nn.Linear(hidden, heads * levels * points * 2)
        self.weights = nn.Linear(hidden, heads * levels * points)
        self.out = nn.Linear(dim, hidden)
        with torch.no_grad():  # Deformable DETR's init: each head's points on a ray of its own, 1..points cells out
            nn.init.zeros_(self.offsets.weight)
            theta = torch.arange(heads, dtype=torch.float32) * (2.0 * math.pi / heads)
            ray = torch.stack([theta.cos(), theta.sin()], -1)
            ray = ray / ray.abs().max(-1, keepdim=True)[0]
            grid = ray[:, None, None, :].repeat(1, levels, points, 1)
            grid = grid * torch.arange(1, points + 1, dtype=torch.float32)[None, None, :, None]
            self.offsets.bias.copy_(grid.flatten())
            nn.init.zeros_(self.weights.weight)
            nn.init.zeros_(self.weights.bias)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, queries: torch.Tensor, ref: torch.Tensor, values: list[torch.Tensor],
                size: torch.Tensor | None = None) -> torch.Tensor:
        """``queries`` ``(B, Q, hidden)``; ``ref`` ``(B, Q, 2)``, (x, y) in [0, 1]; ``values`` one map per level,
        ``(B * heads, dim / heads, H, W)``. ``size`` ``(B, Q, 2)``, the (width, height) in [0, 1] of the box around each
        reference point: the offsets are then in ``points``-ths of half of it, so the points start inside the box, the
        last ones on its edges. Returns the queries plus what they sampled."""
        b, nq, _ = queries.shape
        h, lv, pt = self.heads, self.levels, self.points
        x = self.norm(queries)
        off = self.offsets(x).view(b, nq, h, lv, pt, 2)
        w = self.weights(x).view(b, nq, h, lv * pt).softmax(-1).view(b, nq, h, lv, pt)
        out = None
        for i, v in enumerate(values):
            hh, ww = v.shape[-2:]
            move = off[:, :, :, i] / off.new_tensor([ww, hh]) if size is None else (
                off[:, :, :, i] * (size * (0.5 / pt))[:, :, None, None, :])
            loc = ref[:, :, None, None, :] + move  # (B, Q, heads, P, 2)
            grid = (2.0 * loc - 1.0).permute(0, 2, 1, 3, 4).reshape(b * h, nq, pt, 2)
            s = F.grid_sample(v, grid.to(v.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
            s = (s * w[:, :, :, i].permute(0, 2, 1, 3).reshape(b * h, 1, nq, pt).to(s.dtype)).sum(-1)
            out = s if out is None else out + s  # (B * heads, dim / heads, Q)
        out = out.view(b, h, self.dim // h, nq).permute(0, 3, 1, 2).reshape(b, nq, self.dim)
        return queries + self.out(out.to(queries.dtype))


def attention_centroid(looks: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """The centre ``(B, Q, 2)``, (x, y) in [0, 1], of each query's attention ``looks`` ``(B, Q, P)`` over the patch
    ``grid`` (rows, columns). Sums, not a matrix product: autocast would make that one in bf16, whose numbers are 1/256
    apart in [0.5, 1]: 2.5 px at 644 px."""
    rows, cols = grid
    at = looks.unflatten(-1, grid)
    ys = (torch.arange(rows, device=looks.device, dtype=looks.dtype) + 0.5) / rows
    xs = (torch.arange(cols, device=looks.device, dtype=looks.dtype) + 0.5) / cols
    return torch.stack([(at.sum(-2) * xs).sum(-1), (at.sum(-1) * ys).sum(-1)], -1)


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    return F.interpolate(x, size=tuple(size), mode="bilinear", align_corners=False)


class DetailBranch(nn.Module):
    """Pixels the ViT only sees through its patches: a small CNN on the normalized image, at stride 2 and 4.

    * Every mask prediction reads its stride-4 features: each query projects its mask embedding onto them (``q4``),
      which is the same as adding a 1 x 1 projection of them to the mask features, at a fraction of the cost.
    * ``fine``: a 1 x 1 projection of them is added to the FPN's fine level (stride 7), which the queries read.
    * ``upscale``: the final mask gets one more step, to 8x the patch grid: its logits upsampled x2 (bilinear) plus
      each query's readout of the stride-2 features (``q2``).

    Every output projection starts at zero, so a model warm-started with the branch begins as its checkpoint (with
    ``upscale``, its final masks upsampled x2). Plain convs, LayerNorm, GELU and bilinear resizes only: no transposed
    conv, no attention (TensorRT-friendly)."""

    def __init__(self, hidden: int, width: int = 128, fine: bool = True, upscale: bool = False,
                 deform_blocks: int = 0, deform_levels: int = 2):
        super().__init__()
        if width < 2 or width % 2:
            raise ValueError(f"detail_branch width must be even and >= 2, got {width}")
        half = width // 2
        self.s2 = nn.Sequential(
            nn.Conv2d(3, half, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(half, half, 3, padding=1), LayerNorm2d(half), nn.GELU(),
        )
        self.s4 = nn.Sequential(
            nn.Conv2d(half, width, 3, stride=2, padding=1), LayerNorm2d(width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), LayerNorm2d(width), nn.GELU(),
        )
        self.q4 = nn.Linear(hidden, width)
        self.to_fine = nn.Conv2d(width, hidden, 1) if fine else None
        self.q2 = nn.Linear(hidden, half) if upscale else None
        # deformable cross-attention of the queries: the values (stride-4 features; the FPN's fine level), projected
        # once and shared by the query blocks, and one sublayer per block
        self.deform = None
        if deform_blocks:
            self.v4 = nn.Conv2d(width, DEFORM_DIM, 1)
            self.v_fine = nn.Conv2d(hidden, DEFORM_DIM, 1) if deform_levels > 1 else None
            self.deform = nn.ModuleList([DeformableQueryAttention(hidden, deform_levels) for _ in range(deform_blocks)])
        for proj in (self.q4, self.to_fine, self.q2):
            if proj is not None:
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)

    def forward(self, pixel_values: torch.Tensor, grid: tuple[int, int]) -> dict[str, torch.Tensor]:
        """The branch's features for an input whose patch grid is ``grid``: ``mask`` (stride-4 features on the 4x
        grid), ``fine`` (the projection added to the FPN's 2x level) and ``mask2`` (stride-2 features on the 8x grid)."""
        f2 = self.s2(pixel_values)
        f4 = self.s4(f2)
        out = {"mask": _resize(f4, (4 * grid[0], 4 * grid[1]))}
        if self.deform is not None:
            out["f4"] = f4
        if self.to_fine is not None:
            out["fine"] = self.to_fine(_resize(f4, (2 * grid[0], 2 * grid[1])))
        if self.q2 is not None:
            out["mask2"] = _resize(f2, (8 * grid[0], 8 * grid[1]))
        return out

    def deform_values(self, detail: dict[str, torch.Tensor], fine_level: torch.Tensor | None) -> list[torch.Tensor]:
        """The deformable attention's value maps, ``(B * heads, dim / heads, H, W)``: the stride-4 features and, with
        two levels, the FPN's fine level. In fp32 where they come out in bf16: ``grid_sample`` takes the points in the
        maps' precision, and bf16 moves them by up to a pixel (:func:`attention_centroid`)."""
        maps = [self.v4(detail["f4"])]
        if self.v_fine is not None:
            maps.append(self.v_fine(fine_level))
        maps = [m.float() if m.dtype == torch.bfloat16 else m for m in maps]
        return [m.reshape(m.shape[0] * DEFORM_HEADS, DEFORM_DIM // DEFORM_HEADS, *m.shape[-2:]) for m in maps]

    def refine(self, mask_logits: torch.Tensor, mask_embed: torch.Tensor, detail: dict[str, torch.Tensor],
               final: bool) -> torch.Tensor:
        """Mask logits ``(B, Q, h, w)`` plus each query's readout of the stride-4 features; for the ``final`` mask
        with ``upscale``, one more step: x2 bilinear plus the readout of the stride-2 features."""
        feats = _resize(detail["mask"], mask_logits.shape[-2:])
        mask_logits = mask_logits + torch.einsum("bqc, bchw -> bqhw", self.q4(mask_embed), feats)
        if final and self.q2 is not None:
            fine = detail["mask2"]
            mask_logits = _resize(mask_logits, fine.shape[-2:])
            mask_logits = mask_logits + torch.einsum("bqc, bchw -> bqhw", self.q2(mask_embed), fine)
        return mask_logits


class MaskHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        self.fc1 = nn.Linear(h, h)
        self.fc2 = nn.Linear(h, h)
        self.fc3 = nn.Linear(h, h)
        self.activation = _act(config.hidden_act)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.activation(self.fc1(hidden_states))
        hidden_states = self.activation(self.fc2(hidden_states))
        return self.fc3(hidden_states)


class BoxHead(nn.Module):
    """DETR-style box-regression head: per-query MLP -> sigmoid ``(cx, cy, w, h)``.

    Reads the same per-query embedding the mask head does and emits a normalized
    ``cxcywh`` box in ``[0, 1]`` (relative to the square model input). A 3-layer MLP
    (mirrors :class:`MaskHead`'s depth); the final layer maps to 4.
    """

    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        self.fc1 = nn.Linear(h, h)
        self.fc2 = nn.Linear(h, h)
        self.fc3 = nn.Linear(h, 4)
        self.activation = _act(config.hidden_act)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.activation(self.fc1(hidden_states))
        hidden_states = self.activation(self.fc2(hidden_states))
        return self.fc3(hidden_states).sigmoid()


#: The least side of a predicted box, in shares of the input: a third of a pixel at 644 px.
MIN_BOX = 5e-4


def _span(line: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the logits ``line`` ``(..., n)`` are above 0, from the first cell to the last: ``(start, end)`` in [0, 1], each
    where the logits cross 0 between two cells. With none above, around the highest."""
    n = line.shape[-1]
    line = line - line.amax(-1, keepdim=True).clamp(max=0.0)  # the highest of a line below 0 is on it
    on = (line >= 0).to(line.dtype)
    first, last = on.argmax(-1, keepdim=True), n - 1 - on.flip(-1).argmax(-1, keepdim=True)

    def edge(at: torch.Tensor, out: int) -> torch.Tensor:
        """The share of a cell between the centre of ``at`` and the crossing towards its neighbour ``out``."""
        inner, outer = line.gather(-1, at), line.gather(-1, (at + out).clamp(0, n - 1))
        cross = inner / (inner - outer).clamp(min=0.1)  # a bounded gradient where the map is flat
        return torch.where((at + out < 0) | (at + out >= n), 0.5, cross.clamp(0.0, 1.0))  # the last cell: to its border

    start, end = first + 0.5 - edge(first, -1), last + 0.5 + edge(last, 1)
    return (start / n)[..., 0], (end / n)[..., 0]


def map_boxes(maps: torch.Tensor) -> torch.Tensor:
    """The box ``(..., 4)``, normalised ``cxcywh``, around what each of the logit ``maps`` ``(..., h, w)`` marks: the detect
    family's boxes. Each query marks its object on a map of the photo, as the instance family's masks do but learned from
    the boxes alone (:meth:`eomt.box_loss.DetectionLoss.loss_maps`), and the box's own errors teach the map too. A map is
    learned far sooner than a box out of nothing, starts from the mask head of a pretrained EoMT, and masks the next
    block's attention while the annealing says so."""
    maps = maps.float()
    (x0, x1), (y0, y1) = _span(maps.amax(-2)), _span(maps.amax(-1))
    return torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0).clamp(min=MIN_BOX), (y1 - y0).clamp(min=MIN_BOX)], -1)


class BoxPlace(nn.Module):
    """What a query of the detect family is told of the box it has before it looks at the pixel detail inside it: the
    box's sine-cosine embedding, projected and added."""

    #: The frequencies of a coordinate's embedding: from the whole input to 1/128 of it.
    BANDS = 8

    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        self.proj = nn.Sequential(nn.Linear(8 * self.BANDS, h), _act(config.hidden_act), nn.Linear(h, h))
        nn.init.zeros_(self.proj[-1].weight)  # the queries start as they are
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, box: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """For boxes ``(..., 4)`` (normalised ``cxcywh``)."""
        freq = math.pi * 2.0 ** torch.arange(self.BANDS, device=box.device, dtype=torch.float32)
        a = box[..., None] * freq
        return self.proj(torch.cat([a.sin(), a.cos()], -1).flatten(-2).to(dtype))


#: Upscale steps of the intermediate (query-block) predictions: at most 4x the patch grid (184 x 184 at 644 px). They
#: build 46 x 46 attention masks; making them at 368 x 368 with a 3-step head ran out of memory at batch 2.
INTERMEDIATE_UPSCALE_STEPS = 2

#: Default ViTDet-style pyramid scales relative to the native stride-14 grid:
#: 2x (fine, the small-object win), 1x (native), 0.5x (coarse). Used when
#: ``fpn_scales`` is enabled without an explicit tuple, and by the serialization
#: inferer (the conv weights don't encode the scale, so this is the recovery prior).
DEFAULT_FPN_SCALES: tuple[float, ...] = (2.0, 1.0, 0.5)


def _sincos_2d(h: int, w: int, dim: int, device, dtype) -> torch.Tensor:
    """Standard DETR 2D sine-cosine positional embedding, ``[h*w, dim]``.

    Computed on the fly per level (no fixed table) so the model still runs at any
    input size. ``dim`` must be divisible by 4 (half the channels encode the row
    coordinate, half the column; each half split into sin/cos).
    """
    if dim % 4:
        raise ValueError(f"_sincos_2d needs dim divisible by 4, got {dim}.")
    quarter = dim // 4
    omega = 1.0 / (10000.0 ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )

    def _emb(coord: torch.Tensor) -> torch.Tensor:  # coord [h, w] -> [h*w, dim//2]
        a = coord.reshape(-1, 1) * omega[None, :]
        return torch.cat([a.sin(), a.cos()], dim=1)

    return torch.cat([_emb(yy), _emb(xx)], dim=1).to(dtype)  # [h*w, dim]


class SimpleFPN(nn.Module):
    """ViTDet-style multi-scale pyramid from a single ViT feature map.

    Input  : native patch features ``[B, hidden, Hn, Wn]`` (stride-14 grid).
    Output : list of ``[B, hidden, H_l, W_l]`` at each scale. ``scale > 1`` upsamples
    (the fine level that buys small-object recall), ``== 1`` refines, ``< 1``
    downsamples. All levels stay hidden-dim so the cross-attention bank is cheap.
    """

    def __init__(self, config, scales: tuple[float, ...]):
        super().__init__()
        h = config.hidden_size
        self.scales = tuple(scales)
        self.blocks = nn.ModuleList()
        for s in self.scales:
            if s > 1:  # upsample x2 -> fine (stride-7)
                blk = nn.Sequential(
                    nn.ConvTranspose2d(h, h, kernel_size=2, stride=2),
                    LayerNorm2d(h),
                    _act(config.hidden_act),
                )
            elif s == 1:  # depthwise refine -> native
                blk = nn.Sequential(
                    nn.Conv2d(h, h, kernel_size=3, padding=1, groups=h, bias=False),
                    LayerNorm2d(h),
                )
            else:  # downsample x2 -> coarse
                blk = nn.Sequential(
                    nn.Conv2d(h, h, kernel_size=2, stride=2),
                    LayerNorm2d(h),
                    _act(config.hidden_act),
                )
            self.blocks.append(blk)

    def forward(self, feat: torch.Tensor) -> list[torch.Tensor]:
        return [blk(feat) for blk in self.blocks]


class MultiScaleBank(nn.Module):
    """Flatten SimpleFPN levels into one token bank with level + 2D-sincos position.

    ``forward`` returns ``(feats, pos)``: ``feats`` ``[B, sum(H_l*W_l), hidden]`` are the level features (the
    cross-attn values), ``pos`` ``[1, sum(H_l*W_l), hidden]`` the additive positional encoding (sincos per level + a
    learned per-level embedding) added to the keys, the same for every photo.
    """

    def __init__(self, config, num_levels: int):
        super().__init__()
        self.level_embed = nn.Embedding(num_levels, config.hidden_size)

    def forward(self, levels: list[torch.Tensor]):
        feats, poss = [], []
        for lvl, x in enumerate(levels):
            c, h, w = x.shape[1:]
            feats.append(x.flatten(2).transpose(1, 2))  # [B, h*w, c]
            poss.append(_sincos_2d(h, w, c, x.device, x.dtype)[None] + self.level_embed.weight[lvl][None, None])
        return torch.cat(feats, dim=1), torch.cat(poss, dim=1)


class QueryCrossAttention(nn.Module):
    """Additive cross-attention sublayer: queries attend to the multi-scale bank.

    Pre-norm + LayerScale + residual, mirroring :class:`Layer`. No FFN — the queries
    already get self-attention + MLP from the shared stream they sit in; this only
    injects multi-scale context. Cost is ``O(Q * N_bank)`` (Q ~= 100), so it stays
    cheap even with a fine level in the bank — the point of B1.
    """

    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.scale = self.head_dim**-0.5
        self.norm_q = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm_kv = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_scale = LayerScale(config)

    def forward(self, queries: torch.Tensor, bank_feats: torch.Tensor, bank_pos: torch.Tensor) -> torch.Tensor:
        q_in = self.norm_q(queries)
        kv = self.norm_kv(bank_feats)
        b, q_n, _ = q_in.shape
        n = kv.shape[1]

        def _split(x, length):
            return x.view(b, length, self.num_heads, self.head_dim).transpose(1, 2)

        q = _split(self.q_proj(q_in), q_n)
        k = _split(self.k_proj(kv + bank_pos), n)  # position added to keys only (DETR)
        v = _split(self.v_proj(kv), n)
        attn = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = attn.transpose(1, 2).reshape(b, q_n, -1)
        return queries + self.layer_scale(self.out_proj(attn))


def _set_groups(set_ids) -> list[list[int]]:
    """Batch indices of every set of at least two photos (``set_ids`` ``[B]``: photos with equal ids form one set).
    A photo alone in its set is in no group: the cross-view modules leave it exactly as it is."""
    if set_ids is None:
        return []
    groups: dict[int, list[int]] = {}
    for b, s in enumerate(torch.as_tensor(set_ids).tolist()):
        groups.setdefault(int(s), []).append(b)
    return [g for g in groups.values() if len(g) > 1]


class _Photos:
    """The photos of a batch that share an input shape, on their way through :class:`EoMTEncoder`: their places in the
    batch (``rows``), their pixels ``x``, their patch ``grid``, and what each block leaves for the next ones."""

    def __init__(self, rows: list[int], x: torch.Tensor, patch: int):
        self.rows, self.x = rows, x
        self.grid = (x.shape[-2] // patch, x.shape[-1] // patch)
        self.hidden = self.detail = self.bank = self.deform_values = None
        #: what its queries take of the frame before (:meth:`EoMTEncoder.recall`), what they end as, its quality logits
        self.recall = self.memory = self.quality = None
        self.geometry, self.classes = [], []  # its predictions, one per supervised block and the final one
        self.maps, self.marked = [], None  # and, with boxes from maps, those maps, and the last of them

    @classmethod
    def of(cls, pixel_values: torch.Tensor, canvas, patch: int) -> list["_Photos"]:
        """The batch by input shape, in the order they appear. ``canvas``: each photo's own ``(height, width)``, from the
        top left corner of the batch's; ``None``: all of it."""
        if canvas is None:
            return [cls(list(range(pixel_values.shape[0])), pixel_values, patch)]
        rows: dict[tuple[int, int], list[int]] = {}
        for b, (h, w) in enumerate(canvas):
            rows.setdefault((int(h), int(w)), []).append(b)
        whole = len(rows) == 1
        return [cls(r, (pixel_values if whole else pixel_values[_index(r, pixel_values.device)])[..., :h, :w], patch)
                for (h, w), r in rows.items()]


class CrossViewAttention(nn.Module):
    """Cross-view sublayer, applied after a query block: the queries of each photo, and its patch tokens pooled
    ``pool`` x ``pool``, attend to every token of the OTHER photos of its set (their patches: local evidence, a clearer
    view of an instance; their queries: the instances forming there).

    What each row takes is gated per head by ``tanh(W x + b)`` of the row itself (``W``, ``b`` start at 0, so the
    sublayer starts as the identity and each query learns how much, and when, to use the other photos). The pooled
    patch rows have their own gate; their update is spread back over the patches they pool, so the evidence of the
    other photos reaches the mask features directly and a photo's masks can sharpen where another photo sees better.
    The attention starts as a copy of the block's own (:meth:`init_from`): from the first step a query looks in another
    photo for what it looks for in its own.

    The keys of each photo are the tokens of the others (:meth:`attend_others`). Optionally (``cache``) each set's
    query rows and keys are kept, for the loss that supervises where the queries look
    (:func:`eomt.aux_cls.xview_attention_loss`).

    ``queries=False`` is the trunk's sublayer (after a ViT block below the queries, ``xview["trunk"]``): only the pooled
    patches attend (there are no queries yet), and it is called with ``num_queries=0``.
    """

    def __init__(self, config, *, patches: bool = True, pool: int = 2, queries: bool = True):
        super().__init__()
        h = config.num_attention_heads
        self.patches = bool(patches)
        self.pool = int(pool)
        if not (queries or self.patches):
            raise ValueError("a cross-view sublayer with neither queries nor patches attends with nothing")
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = Attention(config)
        self.attention.out_proj.register_parameter("bias", None)  # a closed gate adds nothing, not even a bias
        self.gate = None
        if queries:
            self.gate = nn.Linear(config.hidden_size, h)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        if self.patches:
            self.patch_gate = nn.Linear(config.hidden_size, h)
            nn.init.zeros_(self.patch_gate.weight)
            nn.init.zeros_(self.patch_gate.bias)

    @torch.no_grad()
    def init_from(self, block: "Layer") -> None:
        self.norm.load_state_dict(block.norm1.state_dict())
        self.attention.load_state_dict({k: v for k, v in block.attention.state_dict().items() if k != "out_proj.bias"})

    def attend_others(self, q: list[torch.Tensor], k: list[torch.Tensor], v: list[torch.Tensor]):
        """What the rows ``q[i]`` ``(heads, R_i, dim)`` of each photo of a set read in the tokens ``k``, ``v`` (each
        ``(N_i, heads, dim)``) of its other photos: ``(out, keys, others)``, ``out[i]`` as ``q[i]``, and per photo the
        keys it read ``(heads, their N, dim)`` and the photos they are of, in order.

        Photo ``i`` reads photos ``i + 1 ... i + V - 1`` (modulo ``V``), which are contiguous in the tokens of photos
        ``1 ... V - 1, 0 ... V - 2`` laid one after the other: one call per photo, on a window of them. So a set keeps
        its tokens twice, not ``V - 1`` times, and its memory grows with the photos, not with their square."""
        views, sizes = len(k), [t.shape[0] for t in k]
        k, v = (torch.cat((*t[1:], *t[:-1])).transpose(0, 1) for t in (k, v))  # [heads, the tokens twice less two's, dim]
        starts = [sum(sizes[1:i + 1]) for i in range(views)]
        windows = [slice(at, at + sum(sizes) - own) for at, own in zip(starts, sizes)]
        keys = [k[:, w] for w in windows]
        out = [F.scaled_dot_product_attention(q[i][None], keys[i][None], v[None, :, w], scale=self.attention.scale)[0]
               for i, w in enumerate(windows)]
        return out, keys, [[(i + j) % views for j in range(1, views)] for i in range(views)]

    def keep(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What another photo reads of one ``[1, N, D]``: its keys and values, ``(N, heads, dim)`` each."""
        a, x = self.attention, self.norm(hidden)[0]
        return a.k_proj(x).view(-1, a.num_heads, a.head_dim), a.v_proj(x).view(-1, a.num_heads, a.head_dim)

    def read(self, hidden: torch.Tensor, grid: tuple[int, int], kept: list[tuple[torch.Tensor, torch.Tensor]], num_queries: int,
             num_prefix: int) -> torch.Tensor:
        """The tokens ``[B, N, D]`` of photos of one shape, after each read those of the photos ``kept`` (:meth:`keep`), which
        do not read it: what :meth:`forward` does for a photo of a set."""
        a, nq, start = self.attention, num_queries, num_queries + num_prefix
        rows, pgrid = self._rows(self.norm(hidden), grid, nq, start)
        q = a.q_proj(rows).view(hidden.shape[0], rows.shape[1], a.num_heads, a.head_dim).transpose(1, 2)
        k, v = (torch.cat(t).transpose(0, 1)[None].expand(hidden.shape[0], -1, -1, -1) for t in zip(*kept))
        queries, patches = self._took(F.scaled_dot_product_attention(q, k, v, scale=a.scale), rows, grid, pgrid, nq)
        hidden = hidden.clone()
        if queries is not None:
            hidden[:, :nq] += queries.to(hidden.dtype)
        if patches is not None:
            hidden[:, start:] += patches.to(hidden.dtype)
        return hidden

    def _rows(self, x: torch.Tensor, grid: tuple[int, int], nq: int, start: int) -> tuple[torch.Tensor, tuple[int, int] | None]:
        """The rows ``[n, Q + P, D]`` of photos that read the others: their queries and their pooled patches, and the grid of
        these."""
        rows, pgrid = x[:, :nq], None
        if self.patches:
            pooled = F.avg_pool2d(x[:, start:].transpose(1, 2).reshape(x.shape[0], x.shape[2], *grid), self.pool,
                                  ceil_mode=any(side % self.pool for side in grid))  # exportable when it divides
            pgrid = pooled.shape[-2:]
            rows = torch.cat((rows, pooled.flatten(2).transpose(1, 2)), dim=1)
        return rows, pgrid

    def _took(self, out: torch.Tensor, rows: torch.Tensor, grid: tuple[int, int], pgrid: tuple[int, int] | None,
              nq: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """What the queries and the patches of photos take of what their ``rows`` read, ``out`` ``[n, heads, Q + P, dim]``."""
        a, n, queries, patches = self.attention, out.shape[0], None, None
        if nq:
            gate = torch.tanh(self.gate(rows[:, :nq])).transpose(1, 2)[..., None]  # [n, h, Q, 1]
            queries = a.out_proj((out[:, :, :nq] * gate).transpose(1, 2).reshape(n, nq, a.embed_dim))
        if self.patches:
            pgate = torch.tanh(self.patch_gate(rows[:, nq:])).transpose(1, 2)[..., None]  # [n, h, P, 1]
            pupd = a.out_proj((out[:, :, nq:] * pgate).transpose(1, 2).reshape(n, -1, a.embed_dim))
            pupd = F.interpolate(pupd.transpose(1, 2).reshape(n, a.embed_dim, *pgrid), size=grid, mode="nearest")
            patches = pupd.flatten(2).transpose(1, 2)
        return queries, patches

    def forward(self, hidden: list[torch.Tensor], grids: list[tuple[int, int]], sets: list, num_queries: int,
                num_prefix: int, cache: list | None = None) -> list[torch.Tensor]:
        """``hidden``: the tokens ``[B, N, D]`` of the batch's photos by input shape, and ``grids`` the patch grid of each
        shape. ``sets``: each set's photos and where they are (:func:`_places`). Returns ``hidden`` updated."""
        a, nq = self.attention, num_queries
        h, dh = a.num_heads, a.head_dim
        start = nq + num_prefix  # the first patch token
        queries, patches = [x[:, :nq] for x in hidden], [x[:, start:] for x in hidden]
        for photos, members in sets:
            views = len(photos)
            q, k, v, kept = [None] * views, [None] * views, [None] * views, []  # of each photo, at its place in the set
            for shape, idx, places in members:
                x, grid = self.norm(hidden[shape][idx]), grids[shape]  # [n, N, D]: every token of these photos
                n, tokens = len(places), x.shape[1]
                ks, vs = a.k_proj(x).view(n, tokens, h, dh), a.v_proj(x).view(n, tokens, h, dh)
                rows, pgrid = self._rows(x, grid, nq, start)  # [n, Q + P, D]
                qs = a.q_proj(rows).view(n, rows.shape[1], h, dh).transpose(1, 2)  # [n, h, R, dh]
                kept.append((rows, pgrid))
                for i, place in enumerate(places):
                    q[place], k[place], v[place] = qs[i], ks[i], vs[i]
            if cache is None and _is_exporting():  # exported (TensorRT): one call, as its engines have it
                ar = torch.arange(views - 1, device=x.device)  # photo i's partners: every other photo, in order
                others = ar[None] + (ar[None] >= torch.arange(views, device=x.device)[:, None]).long()
                kk, vv = (t[others].reshape(views, (views - 1) * tokens, h, dh).transpose(1, 2) for t in (ks, vs))
                read = F.scaled_dot_product_attention(qs, kk, vv, scale=a.scale)  # photos of one shape: [V, h, R, dh]
            else:
                read, keys, others = self.attend_others(q, k, v)
                if cache is not None and nq:
                    of = {place: grids[shape] for shape, _, places in members for place in places}
                    cache.append({"photos": photos, "grids": [of[i] for i in range(views)], "q": [t[:, :nq] for t in q],
                                  "k": keys, "others": others})
            for (shape, idx, places), (rows, pgrid) in zip(members, kept):
                out = read if torch.is_tensor(read) else torch.stack([read[place] for place in places])  # [n, h, R, dh]
                upd, pupd = self._took(out, rows, grids[shape], pgrid, nq)
                if upd is not None:
                    queries[shape] = queries[shape].index_add(0, idx, upd.to(queries[shape].dtype))
                if pupd is not None:
                    patches[shape] = patches[shape].index_add(0, idx, pupd.to(patches[shape].dtype))
        return [torch.cat((qu, x[:, nq:start], pa), dim=1) for qu, x, pa in zip(queries, hidden, patches)]


def _places(groups: list[list[int]], shapes: list[_Photos], device) -> list[tuple]:
    """Each set (its batch indices) as ``(photos, members)``: those, and the set's photos by input shape, ``(shape, rows,
    places)`` each: the shape's index, their rows in its tokens and their places in the set."""
    at = {b: (i, row) for i, p in enumerate(shapes) for row, b in enumerate(p.rows)}
    sets = []
    for photos in groups:
        by: dict[int, tuple[list[int], list[int]]] = {}
        for place, b in enumerate(photos):
            shape, row = at[b]
            rows, places = by.setdefault(shape, ([], []))
            rows.append(row)
            places.append(place)
        sets.append((photos, [(shape, _index(rows, device), places) for shape, (rows, places) in by.items()]))
    return sets


#: What a mask logit is outside a photo's own input, where a batch of several shapes is padded: no mask.
NO_MASK = -50.0


#: Cross-view settings (``EoMTModel(xview=...)``, saved in the checkpoint): whether the pooled patch tokens take part
#: (``patches``, pooled ``pool`` x ``pool``) and the most photos predicted together. ``mode`` is always "blocks".
#: Optional ``trunk``: indices of ViT blocks below the queries after which a patch-only cross-view sublayer runs too
#: (e.g. ``[16, 17, 18, 19]``, or ``4``: the 4 blocks right below the queries), so the queries are born on features that
#: already saw the other photos; absent or empty (every checkpoint before it), none. A new post-training adds it
#: (``MultiviewConfig.trunk``); it is not a default here, so that a checkpoint without it loads as it was trained.
DEFAULT_XVIEW: dict = {"mode": "blocks", "patches": True, "pool": 2, "max_views": 4}


class EoMTEncoder(nn.Module):
    """Pure-PyTorch ``EomtForUniversalSegmentation`` (forward + loss).

    ``family="instance"`` is the original mask-classification head (mask + class).
    ``family="detect"`` swaps the mask head for a :class:`BoxHead` and the mask/dice
    criterion for :class:`~eomt.box_loss.DetectionLoss`; masked attention is not used
    (there is no predicted mask to focus on), so the last blocks do full attention.

    When ``config.fpn_scales`` is set, a :class:`SimpleFPN` builds a multi-scale token
    bank from the patch features at the query-injection point and each query block
    gains a :class:`QueryCrossAttention` sublayer so queries can attend to it. Left
    unset, the module is bit-for-bit the original EoMT, with state-dict parity with the HF model.

    Masked attention: :attr:`mask_probs` holds the probability of each query block masking its queries (1 = always,
    0 = mask-free, how every checkpoint is saved and deployed). It is a plain list, set by :meth:`set_attn_mask_probs`,
    so the forward branches on it without reading the GPU.
    """

    def __init__(self, config, family: str = "instance"):
        super().__init__()
        self.config = config
        self.family = family
        self.num_hidden_layers = config.num_hidden_layers
        self.embeddings = Embeddings(config)
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.query = nn.Embedding(config.num_queries, config.hidden_size)
        self.layers = nn.ModuleList([Layer(config) for _ in range(config.num_hidden_layers)])
        self.class_predictor = nn.Linear(config.hidden_size, config.num_labels + 1)
        self.grid_size = (config.image_size // config.patch_size, config.image_size // config.patch_size)

        class_loss_weight = config.class_weight * float(getattr(config, "class_scale", 1.0))  # the matcher's: class_weight
        #: Whether the boxes are those around what the queries mark on their maps (:func:`map_boxes`).
        self.box_maps = family == "detect" and bool(getattr(config, "box_maps", False))
        if family == "detect":
            # Box head only; no mask head / upscale block. ``l1_weight``/``giou_weight`` are stashed on the config by
            # ``EoMTModel`` (EomtConfig has no box-weight fields).
            self.box_head = None
            if self.box_maps:  # made as the masks are
                self.upscale_block, self.mask_head = ScaleBlock(config), MaskHead(config)
            else:
                self.box_head = BoxHead(config)
            self.weight_dict = {
                "loss_cross_entropy": class_loss_weight,
                "loss_bbox": float(getattr(config, "l1_weight", 5.0)),
                "loss_giou": float(getattr(config, "giou_weight", 2.0)),
            }
            if self.box_maps:
                self.weight_dict["loss_map"] = float(getattr(config, "map_weight", 2.0))
            self.criterion = DetectionLoss(config=config, weight_dict=self.weight_dict)
        else:
            self.upscale_block = ScaleBlock(config)
            self.mask_head = MaskHead(config)
            self.weight_dict = {
                "loss_cross_entropy": class_loss_weight,
                "loss_mask": config.mask_weight,
                "loss_dice": config.dice_weight,
            }
            self.criterion = EoMTLoss(config=config)
        #: Masked-attention probability of each query block (see the class docstring): mask-free, as every model is run,
        #: unless a training's annealing schedule sets them.
        self.mask_probs: list[float] = [0.0] * config.num_blocks
        #: Training: recompute each prediction (:meth:`predict`) in the backward pass instead of keeping what it needs.
        self.recompute_masks = False

        # Optional mask-quality head (instance family): per query, the IoU of its mask with its matched GT (Mask Scoring
        # R-CNN), trained on the final prediction; postprocess then scores class prob x predicted IoU. Off unless
        # ``config.quality_weight``.
        self.quality_head = None
        if float(getattr(config, "quality_weight", 0.0)) > 0:
            h = config.hidden_size
            self.quality_head = nn.Sequential(nn.Linear(h, h), _act(config.hidden_act), nn.Linear(h, 1))
            self.weight_dict["loss_quality"] = float(config.quality_weight)

        # Optional multi-scale: SimpleFPN bank + one query->bank cross-attention per query block. Built only when
        # enabled, so the model without it keeps state-dict parity with the HF EoMT.
        fpn_scales = getattr(config, "fpn_scales", None)
        self.fpn_scales = tuple(fpn_scales) if fpn_scales else None
        if self.fpn_scales:
            self.fpn = SimpleFPN(config, self.fpn_scales)
            self.bank = MultiScaleBank(config, num_levels=len(self.fpn_scales))
            self.cross_blocks = nn.ModuleList(
                [QueryCrossAttention(config) for _ in range(config.num_blocks)]
            )

        # Optional cross-view sublayers (several photos of one subject predicted together, ``forward(set_ids=...)``):
        # a :class:`CrossViewAttention` after every query block. Built only when configured.
        xv = getattr(config, "xview", None)
        self.xview = None
        if xv:
            if xv.get("mode", "blocks") != "blocks":
                raise ValueError(f"xview mode {xv['mode']!r}: only 'blocks' is supported")
            kw = {k: xv[k] for k in ("patches", "pool") if k in xv}
            self.xview = nn.ModuleList([CrossViewAttention(config, **kw) for _ in range(config.num_blocks)])
        # ... and, optionally, a patch-only one after some ViT blocks below the queries (``xview["trunk"]``)
        first_query_block = config.num_hidden_layers - config.num_blocks
        trunk = (xv or {}).get("trunk") or ()
        if isinstance(trunk, int):  # n: the n blocks right below the queries, kept as their indices
            trunk = list(range(max(0, first_query_block - trunk), first_query_block))
        trunk = sorted({int(i) for i in trunk})
        if xv:
            xv["trunk"] = trunk  # the model's xview_cfg (and so the checkpoint) records the blocks
        if trunk and not 0 <= trunk[0] <= trunk[-1] < first_query_block:
            raise ValueError(f"xview trunk {trunk}: blocks 0-{first_query_block - 1} (below the queries)")
        if trunk and not (xv or {}).get("patches", True):
            raise ValueError("xview trunk needs patches=True: the trunk's sublayers attend with the pooled patches")
        self.xview_trunk = nn.ModuleDict({str(i): CrossViewAttention(config, pool=int(xv.get("pool", 2)), queries=False)
                                          for i in trunk}) if trunk else None
        # encode_trunk stops below the first trunk sublayer: up to there a photo is the same alone and in its set
        self.trunk_split = trunk[0] + 1 if trunk else first_query_block

        # Optional pixel-detail branch (instance family): built only when configured, so a model without it keeps its
        # state dict. Named ``detail_branch``: ``eomt.detail.*`` was an older pathway that no longer loads.
        db = getattr(config, "detail_branch", None)
        self.detail_branch = None
        if db:
            if db.get("fine") and 2.0 not in (self.fpn_scales or ()):
                raise ValueError("detail_branch fine=True adds to the FPN's 2x level: fpn_scales must include 2.0")
            has_fine = 2.0 in (self.fpn_scales or ())
            self.detail_branch = DetailBranch(config.hidden_size, int(db["width"]), bool(db.get("fine")),
                                              bool(db.get("upscale")),
                                              deform_blocks=config.num_blocks if db.get("deform") else 0,
                                              deform_levels=2 if has_fine else 1)
        self.box_place = BoxPlace(config) if self.box_maps and db and db.get("deform") else None

        # Optional memory of the frame before (video, as VidEoMT): what each query ended the last frame as, through a
        # linear layer, is added to the learned query it starts the next one from. At 0 when new: the model of photos.
        # ``propagate="found"``: as much as the query held an object there (1 - its "no object"), so that an empty one looks
        # at the next frame as at a photo and finds what comes in (MOTR and TrackFormer carry on what was found alone).
        how = getattr(config, "propagate", False)
        self.propagate, self.recall_found = None, how == "found"
        if how:
            self.propagate = nn.Linear(config.hidden_size, config.hidden_size)
            nn.init.zeros_(self.propagate.weight)
            nn.init.zeros_(self.propagate.bias)
        #: Training on clips: the share of the queries that forget the frame before, at each frame.
        self.query_drop = 0.0

    # --- loss plumbing (mirrors HF get_loss_dict / get_loss) ----------------

    def get_loss_dict(self, masks_queries_logits, class_queries_logits, mask_labels, class_labels,
                      pred_quality=None, ignore_masks=None, neg_weight=None, indices=None, maps=None):
        """Weighted loss terms of one prediction layer, and its query->target matching (``indices``: already made)."""
        extra = {"indices": indices} if maps is None else {"indices": indices, "maps": maps}
        if pred_quality is not None:
            extra["pred_quality"] = pred_quality
        if ignore_masks is not None or neg_weight is not None:
            extra.update(ignore_masks=ignore_masks, neg_weight=neg_weight)  # partial labels (eomt.data.subjects)
        loss_dict, indices = self.criterion(
            masks_queries_logits=masks_queries_logits,
            class_queries_logits=class_queries_logits,
            mask_labels=mask_labels,
            class_labels=class_labels,
            **extra,
        )
        for key, weight in self.weight_dict.items():
            for loss_key, loss in loss_dict.items():
                if key in loss_key:
                    loss_dict[loss_key] = loss * weight
        return loss_dict, indices

    def get_loss(self, loss_dict):
        return sum(loss_dict.values())

    # --- prediction heads (mirrors HF predict) ------------------------------

    def predict(self, logits: torch.Tensor, grid_size: tuple[int, int] | None = None,
                upscale_steps: int | None = None, detail: dict | None = None):
        """Per-query heads. Returns ``(geometry, class_logits)``: mask logits
        ``(B, Q, h, w)`` for the instance family, box preds ``(B, Q, 4)`` for detect.

        ``grid_size`` is the actual patch grid of the current input (default: the trained one). ``upscale_steps``
        limits the mask resolution (``None`` = the full head). ``detail``: the pixel-detail branch's features of this
        input (:class:`DetailBranch`), when the model has one.
        """
        grid_size = grid_size or self.grid_size
        num_queries = self.config.num_queries
        query_tokens = logits[:, :num_queries, :]
        class_logits = self.class_predictor(query_tokens)

        if self.family == "detect" and self.box_head is not None:
            return self.box_head(query_tokens), class_logits

        num_prefix = self.embeddings.num_prefix_tokens
        prefix_tokens = logits[:, num_queries + num_prefix :, :]
        prefix_tokens = prefix_tokens.transpose(1, 2)
        prefix_tokens = prefix_tokens.reshape(prefix_tokens.shape[0], -1, *grid_size)

        query_tokens = self.mask_head(query_tokens)
        prefix_tokens = self.upscale_block(prefix_tokens, steps=upscale_steps)
        mask_logits = torch.einsum("bqc, bchw -> bqhw", query_tokens, prefix_tokens)
        if detail is not None and self.detail_branch is not None:
            mask_logits = self.detail_branch.refine(mask_logits, query_tokens, detail, final=upscale_steps is None)
        return mask_logits, class_logits

    def _predict(self, *args):
        """:meth:`predict`, recomputed in the backward pass when :attr:`recompute_masks` is set (the same gradients)."""
        if self.recompute_masks and torch.is_grad_enabled():
            return checkpoint(self.predict, *args, use_reentrant=False)
        return self.predict(*args)

    def set_attn_mask_probs(self, probs) -> None:
        """Set the per-block masked-attention probabilities (:attr:`mask_probs`)."""
        probs = [float(x) for x in probs]
        if len(probs) != self.config.num_blocks:
            raise ValueError(f"{len(probs)} masked-attention probabilities for {self.config.num_blocks} query blocks")
        self.mask_probs = probs

    def _build_attention_mask(self, hidden_states, masks_queries_logits, prob, grid_size=None):
        """Masked attention as the queries' rows of a boolean mask, ``[B, 1, Q, N]`` (True = may attend), over all heads.

        Each query may attend to the patches its current mask prediction touches and to every other token; the other
        tokens (without rows: :class:`Attention`) attend to everything. A patch is touched when any of its mask-logit
        cells is positive (max-pool). The reference EoMT downsamples bilinearly, which reads only the centre of each
        patch and drops most masks smaller than a patch, and leaves a query whose mask touches no patch unable to see
        any: the queries of small objects were blind through most of the masked phase. Here such a query attends to
        every patch instead, as in Mask2Former.
        With probability ``1 - prob`` a query is unmasked (full attention), which is how the masking is annealed away.
        """
        grid_size = grid_size or self.grid_size
        num_query_tokens = self.config.num_queries
        encoder_start_tokens = num_query_tokens + self.embeddings.num_prefix_tokens
        b = hidden_states.shape[0]
        allowed = F.adaptive_max_pool2d(masks_queries_logits, grid_size).flatten(2) > 0  # [B, Q, patches]
        allowed |= ~allowed.any(-1, keepdim=True)
        if prob < 1:
            allowed |= torch.rand(b, num_query_tokens, 1, device=hidden_states.device) > prob
        others = torch.ones(b, num_query_tokens, encoder_start_tokens, device=hidden_states.device, dtype=torch.bool)
        return torch.cat([others, allowed], dim=-1)[:, None]

    def forward(
        self,
        pixel_values: torch.Tensor,
        mask_labels: list[torch.Tensor] | None = None,
        class_labels: list[torch.Tensor] | None = None,
        box_labels: list[torch.Tensor] | None = None,
        set_ids: torch.Tensor | None = None,
        ignore_masks: list[torch.Tensor | None] | None = None,
        neg_weight: torch.Tensor | None = None,
        trunk: torch.Tensor | list[torch.Tensor] | None = None,
        keep_xview_attn: bool = False,
        one_set: bool = False,
        canvas: list[tuple[int, int]] | None = None,
        memory: torch.Tensor | None = None,
        clip: int | None = None,
        inst_ids: list[torch.Tensor] | None = None,
        carry: dict | None = None,
        beside: list[list] | None = None,
        keep: bool = False,
    ) -> EoMTOutput:
        """``set_ids`` ``[B]`` groups the photos into sets of the same subject predicted together (equal ids = one set)
        for the cross-view sublayers; ``None``, or a photo alone in its set, is the single-photo model. ``ignore_masks``
        and ``neg_weight`` (training only) leave regions and partly annotated photos out of the "no object" loss
        (:class:`~eomt.loss.EoMTLoss`). In training every query block's prediction is supervised (deep supervision) and
        ``indices`` is the final prediction's query->target matching.

        ``canvas``: the ``(height, width)`` of each photo's own input, from the top left corner of the batch's: the rest of
        ``pixel_values`` is padding, which the network does not see. Each photo gives what it gives alone on its
        canvas (and its set's photos read its own tokens only); the masks, the labels and the loss are of the batch's
        size, with no mask in the padding.

        ``trunk``: the hidden states :meth:`encode_trunk` returned for ``pixel_values`` (and ``canvas``), to run only the
        query blocks (e.g. a set predicted alone and together). ``keep_xview_attn`` keeps each cross-view sublayer's query
        rows and keys (``xview_attn``) for :func:`eomt.aux_cls.xview_attention_loss`. ``one_set`` makes every photo of the
        batch one set, as ``set_ids`` all equal would, without reading ids (so the forward exports, e.g. to
        TensorRT).

        A model for video (:attr:`propagate`): ``memory`` ``(B, Q, hidden)`` is the output's ``memory`` of the frame before
        each photo's (None: a first frame, as any photo). ``clip``: the batch is clips of that many frames, each one's in a
        row, predicted frame by frame with their memory; in training ``inst_ids``, per photo, says which instance of its
        clip each target is, and an instance keeps the query it was first matched to
        (:func:`~eomt.loss.match_clips`). ``carry``, for clips that come in parts: a dict, empty for the first part, that
        takes what one leaves to the next (the memory, without its gradient, and the query of each instance).

        A cross-view model, one photo after another: ``keep=True`` (a batch of one) leaves in the output's ``kept`` what the
        other photos of a set would read of it, and ``beside`` is a list of those, of photos seen before: the photos of the batch
        read them as those of their set. A photo seen once goes so with any number of others, for hardly more than each of them
        costs alone. It is not the set to the last digit: there, that photo reads the others too."""
        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")
        if (memory is not None or clip) and self.propagate is None:
            raise ValueError("this model has no memory of the frame before: train it on video first (mode='video')")
        if clip:
            return self._forward_clips(pixel_values, clip, trunk, box_labels if self.family == "detect" else mask_labels,
                                       class_labels, inst_ids, ignore_masks, neg_weight, carry)
        if (beside or keep) and (self.xview is None or set_ids is not None or one_set):
            raise ValueError("beside / keep: with a cross-view model (xview) and without set_ids or one_set")
        if keep and pixel_values.shape[0] != 1:
            raise ValueError(f"keep=True takes one photo at a time, got {pixel_values.shape[0]}")
        device = pixel_values.device
        shapes = _Photos.of(pixel_values, canvas, self.config.patch_size)
        kept = [] if keep else None
        if self.xview is None:
            sets = []
        elif one_set and canvas is None:
            n = pixel_values.shape[0]
            sets = [(list(range(n)), [(0, torch.arange(n, device=device), list(range(n)))])] if n > 1 else []
        else:
            groups = _set_groups(torch.zeros(pixel_values.shape[0]) if one_set else set_ids)
            sets = _places(groups, shapes, device)
        xview_cache = [] if keep_xview_attn and sets else None
        geom_labels = box_labels if self.family == "detect" else mask_labels  # GT geometry for this family
        training = self.training and geom_labels is not None
        hw = tuple(pixel_values.shape[-2:])
        if memory is not None:
            recall = self.recall(memory)
            for p in shapes:
                p.recall = recall if len(shapes) == 1 else recall[_index(p.rows, device)]
        self._run(shapes, trunk, sets, training, xview_cache, beside, kept)
        out = self._finish(shapes, hw, geom_labels if training else None, class_labels, ignore_masks, neg_weight)
        out.xview_attn, out.kept = xview_cache, kept
        return out

    def recall(self, memory: torch.Tensor) -> torch.Tensor:
        """What each query takes of what it was at the end of the frame before, ``(B, Q, hidden)`` both. A row of zeros is no
        memory: that query starts as it does in a photo."""
        recall = self.propagate(memory) * memory.detach().any(-1, keepdim=True)
        if self.recall_found:
            with torch.no_grad():
                empty = self.class_predictor(self.layernorm(memory)).float().softmax(-1)[..., -1:]
            recall = recall * (1 - empty).to(recall.dtype)
        return recall

    def _forward_clips(self, pixel_values, frames: int, trunk, geom_labels, class_labels, inst_ids, ignore_masks,
                       neg_weight, carry: dict | None = None) -> EoMTOutput:
        """:meth:`forward` for clips of ``frames`` photos in a row: the blocks below the queries on all of them at once,
        the query blocks frame after frame, each frame's queries with what those of the one before ended as."""
        b, hw = pixel_values.shape[0], tuple(pixel_values.shape[-2:])
        if b % frames:
            raise ValueError(f"{b} photos are no whole number of clips of {frames} frames")
        training = self.training and geom_labels is not None
        trunk = self._trunk(pixel_values) if trunk is None else trunk
        carry = {} if carry is None else carry
        owners = carry.setdefault("owners", [{} for _ in range(b // frames)])
        runs, memory, forgot = [], carry.get("memory"), []
        for t in range(frames):  # frame t of every clip
            p = _Photos(list(range(b // frames)), pixel_values[t::frames], self.config.patch_size)
            forgot.append(None)
            if memory is not None:
                p.recall = self.recall(memory)
                if training and self.query_drop > 0:
                    forgot[-1] = torch.rand(p.recall.shape[:2]) < self.query_drop  # on the CPU: the matching reads it
                    p.recall = p.recall.masked_fill(forgot[-1].to(p.recall.device, non_blocking=True)[..., None], 0.0)
            self._run([p], trunk[t::frames], [], training, None)
            memory = p.memory
            runs.append(p)
        carry["memory"] = memory.detach()

        def in_a_row(parts: list[torch.Tensor]) -> torch.Tensor:
            return torch.stack(parts, 1).flatten(0, 1)  # the batch's order: each clip's frames together

        whole = _Photos(list(range(b)), pixel_values, self.config.patch_size)
        for name in ("geometry", "classes", "maps"):
            setattr(whole, name, [in_a_row(list(x)) for x in zip(*(getattr(p, name) for p in runs))])
        whole.hidden, whole.memory = in_a_row([p.hidden for p in runs]), in_a_row([p.memory for p in runs])
        whole.quality = in_a_row([p.quality for p in runs]) if self.quality_head is not None else None
        return self._finish([whole], hw, geom_labels if training else None, class_labels, ignore_masks, neg_weight,
                            partial(match_clips, inst_ids=inst_ids, frames=frames, forgot=forgot, owners=owners))

    def _run(self, shapes: list[_Photos], trunk, sets: list, training: bool, xview_cache: list | None,
             beside: list[list] | None = None, kept: list | None = None) -> None:
        """The blocks on the photos of ``shapes`` (those below the queries but for what ``trunk`` holds), and the
        predictions they leave in each: every query block's in training, and the final one. ``kept`` takes what others can read
        of the photo, and ``beside`` is that of others."""
        nq, prefix = self.config.num_queries, self.embeddings.num_prefix_tokens
        first_query_block = self.num_hidden_layers - self.config.num_blocks
        if trunk is None:
            trunk = [self._trunk(p.x) for p in shapes]
        for p, hidden in zip(shapes, [trunk] if torch.is_tensor(trunk) else trunk):
            p.hidden = hidden
            p.detail = self.detail_branch(p.x, p.grid) if self.detail_branch is not None else None

        met = iter(zip(*beside or ()))  # of each sublayer, in order, what each photo beside left for it

        def together(sublayer, queries: int, cache=None) -> None:
            """Each photo takes what the other photos of its set show."""
            if kept is not None:
                kept.append(sublayer.keep(shapes[0].hidden))
            if beside:
                there = next(met)
                for p in shapes:
                    p.hidden = sublayer.read(p.hidden, p.grid, there, queries, prefix)
            if not sets:
                return
            hidden = sublayer([p.hidden for p in shapes], [p.grid for p in shapes], sets, queries, prefix, cache)
            for p, x in zip(shapes, hidden):
                p.hidden = x

        views = bool(sets or beside or kept is not None)
        for idx, layer in enumerate(self.layers):
            block = idx - first_query_block
            if block < 0:  # the trunk blocks above encode_trunk's, each with its cross-view sublayer
                for p in shapes if idx >= self.trunk_split else ():
                    p.hidden = layer(p.hidden)
                if self.xview_trunk is not None and views and str(idx) in self.xview_trunk:
                    together(self.xview_trunk[str(idx)], 0)
                continue
            for p in shapes:
                if block == 0:
                    self._add_queries(p)
                self._query_block(p, block, layer, training)
            if views:
                together(self.xview[block], nq, xview_cache)

        for p in shapes:
            p.memory = p.hidden[:, :nq] if self.propagate is not None else None
            p.hidden = self.layernorm(p.hidden)
            geom, cls = self._predict(p.hidden, p.grid, None, p.detail)
            if self.box_maps:
                p.maps.append(geom)
                geom = map_boxes(geom)
            p.geometry.append(geom)
            p.classes.append(cls)
            p.quality = self.quality_head(p.hidden[:, :nq])[..., 0] if self.quality_head is not None else None

    def _finish(self, shapes: list[_Photos], hw: tuple[int, int], geom_labels, class_labels, ignore_masks, neg_weight,
                match=match_predictions) -> EoMTOutput:
        """The final prediction of the photos of ``shapes`` as one batch of ``hw`` px and, given what they show
        (training), the loss of every supervised prediction, with the targets of each query as ``match`` gives them."""
        is_detect = self.family == "detect"
        geom_per_layer, class_per_layer, quality_logits, sequence_output = self._as_batch(
            shapes, hw, [p.quality for p in shapes] if self.quality_head is not None else [])
        geom_final, class_queries_logits = geom_per_layer[-1], class_per_layer[-1]

        loss = indices = None
        if geom_labels is not None and class_labels is not None:
            loss = 0.0
            last = len(geom_per_layer) - 1
            # the targets prepared once for every prediction, and all their matchings solved together
            targets = geom_labels if is_detect else MaskTargets(geom_labels)
            predictions = list(zip(geom_per_layer, class_per_layer))
            matchings = match(self.criterion.matcher, predictions, targets, class_labels)
            maps = self._batch_maps(shapes, hw) if self.box_maps else [None] * len(predictions)
            for i, ((g, c), indices) in enumerate(zip(predictions, matchings)):
                loss_dict, _ = self.get_loss_dict(g, c, targets, class_labels, quality_logits if i == last else None,
                                                  ignore_masks, neg_weight, indices, maps[i])
                loss = loss + self.get_loss(loss_dict)

        memory = None
        if self.propagate is not None:
            memory = shapes[0].memory if self._is_batch(shapes, hw) else self._batch(shapes, hw, [p.memory for p in shapes])
        return EoMTOutput(
            loss=loss,
            masks_queries_logits=None if is_detect else geom_final,
            pred_boxes=geom_final if is_detect else None,
            quality_logits=quality_logits,
            class_queries_logits=class_queries_logits,
            last_hidden_state=sequence_output,
            indices=indices,
            memory=memory,
        )

    def _add_queries(self, p: _Photos) -> None:
        """What the query blocks read of the photos ``p`` besides their tokens (the multi-scale bank, the detail the
        deformable attention samples), made once from the last tokens without queries, and the queries before them."""
        levels = None
        if self.fpn_scales:
            patch = p.hidden[:, self.embeddings.num_prefix_tokens:]  # [B, Hn*Wn, hidden]
            levels = self.fpn(patch.transpose(1, 2).reshape(patch.shape[0], -1, *p.grid))
            if p.detail is not None and "fine" in p.detail:  # pixel detail into the 2x level
                i = self.fpn_scales.index(2.0)
                levels = [lv + p.detail["fine"].to(lv.dtype) if j == i else lv for j, lv in enumerate(levels)]
            p.bank = self.bank(levels)
        if p.detail is not None and self.detail_branch.deform is not None:
            fine = levels[self.fpn_scales.index(2.0)] if levels is not None and 2.0 in self.fpn_scales else None
            p.deform_values = self.detail_branch.deform_values(p.detail, fine)
        query = self.query.weight[None, :, :].expand(p.hidden.shape[0], -1, -1).to(p.hidden.device)
        if p.recall is not None:  # a frame after another: what its queries were at the end of the one before
            query = query + p.recall.to(query.dtype)
        p.hidden = torch.cat((query, p.hidden), dim=1)

    def _query_block(self, p: _Photos, block: int, layer: Layer, training: bool) -> None:
        """Query block ``block`` on the photos ``p``: in training the prediction before it (deep supervision), the ViT
        block, with the attention masked while the annealing says so, and the queries' own sublayers."""
        is_detect, nq = self.family == "detect", self.config.num_queries
        if self.box_maps:
            return self._box_block(p, block, layer, training)
        attention_mask = None
        prob = 0.0 if is_detect else self.mask_probs[block]
        if training or prob > 0:
            norm_hidden_states = self.layernorm(p.hidden)
            if training:  # deep supervision: every query block's prediction
                geom, cls = self._predict(norm_hidden_states, p.grid, None if is_detect else INTERMEDIATE_UPSCALE_STEPS,
                                          p.detail)
                p.geometry.append(geom)
                p.classes.append(cls)
            else:  # masked inference: only the attention mask needs this prediction
                with torch.no_grad():
                    geom, _ = self.predict(norm_hidden_states, p.grid, INTERMEDIATE_UPSCALE_STEPS, p.detail)
            if prob > 0:  # a block whose annealing probability reached 0 builds no mask at all
                attention_mask = self._build_attention_mask(p.hidden, geom.detach(), prob, p.grid)

        looks = None
        if p.deform_values is not None:
            span = (nq, nq + self.embeddings.num_prefix_tokens)
            p.hidden, looks = layer(p.hidden, attention_mask, span)
        else:
            p.hidden = layer(p.hidden, attention_mask)
        if self.fpn_scales:  # the queries gather fine / coarse context from the bank
            refined = self.cross_blocks[block](p.hidden[:, :nq], *p.bank)
            p.hidden = torch.cat((refined, p.hidden[:, nq:]), dim=1)
        if looks is not None:  # the queries sample pixel detail around where they look (deformable attention)
            ref = attention_centroid(looks, p.grid)
            refined = self.detail_branch.deform[block](p.hidden[:, :nq], ref, p.deform_values)
            p.hidden = torch.cat((refined, p.hidden[:, nq:]), dim=1)

    def _box_block(self, p: _Photos, block: int, layer: Layer, training: bool) -> None:
        """Query block ``block`` of the detect family with boxes from maps: the ViT block and the pyramid, a prediction
        (supervised in training), and the pixel detail sampled inside each box."""
        nq, prob = self.config.num_queries, self.mask_probs[block]
        if block == 0 and (training or prob > 0):  # what the queries mark before any block
            self._box_step(p, training)
        mask = self._build_attention_mask(p.hidden, p.marked, prob, p.grid) if prob > 0 else None
        p.hidden = layer(p.hidden, mask)
        if self.fpn_scales:
            p.hidden = torch.cat((self.cross_blocks[block](p.hidden[:, :nq], *p.bank), p.hidden[:, nq:]), dim=1)
        if not training and p.deform_values is None and not any(self.mask_probs[block + 1:]):
            return  # nothing reads this block's boxes
        box = self._box_step(p, training)
        if p.deform_values is not None:
            queries = p.hidden[:, :nq] + self.box_place(box, p.hidden.dtype)
            queries = self.detail_branch.deform[block](queries, box[..., :2], p.deform_values, box[..., 2:])
            p.hidden = torch.cat((queries, p.hidden[:, nq:]), dim=1)

    def _box_step(self, p: _Photos, training: bool) -> torch.Tensor:
        """A prediction of the boxes ``(B, Q, 4)``, its map left in ``p.marked`` for the next block's attention."""
        tokens = self.layernorm(p.hidden)
        maps, cls = self._predict(tokens, p.grid, INTERMEDIATE_UPSCALE_STEPS, p.detail)
        box = map_boxes(maps)
        if training:  # deep supervision: every query block's prediction
            p.geometry.append(box)
            p.classes.append(cls)
            p.maps.append(maps)
        p.marked = maps.detach()
        return box.detach()

    @staticmethod
    def _is_batch(shapes: list[_Photos], hw: tuple[int, int]) -> bool:
        """Whether every photo is of the batch's shape ``hw``, in its order."""
        return len(shapes) == 1 and tuple(shapes[0].x.shape[-2:]) == hw

    def _batch(self, shapes: list[_Photos], hw: tuple[int, int], parts: list[torch.Tensor], maps: bool = False,
               fill: float = 0.0) -> torch.Tensor:
        """``parts``, one per shape, as one tensor in the batch's order; ``maps``: on the photos' grids, or a multiple of
        them, padded to that of the batch's ``hw``."""
        x, first = parts[0], shapes[0]
        size = tuple(side // self.config.patch_size * x.shape[-1] // first.grid[1] for side in hw) if maps else x.shape[2:]
        out = x.new_full((sum(len(p.rows) for p in shapes), x.shape[1], *size), fill)
        for p, part in zip(shapes, parts):
            at = _index(p.rows, x.device)
            if maps:
                out[at, :, :part.shape[-2], :part.shape[-1]] = part
            else:
                out[at] = part
        return out

    def _batch_maps(self, shapes: list[_Photos], hw: tuple[int, int]) -> list[torch.Tensor]:
        """What the queries mark in every supervised prediction of the boxes, as :meth:`_as_batch` gives the masks."""
        if self._is_batch(shapes, hw):
            return shapes[0].maps
        return [self._batch(shapes, hw, list(m), True, NO_MASK) for m in zip(*(p.maps for p in shapes))]

    def _as_batch(self, shapes: list[_Photos], hw: tuple[int, int], quality: list[torch.Tensor]):
        """The predictions of every supervised block, the quality logits and the final tokens of the whole batch, in its
        order: those of the photos of a smaller shape than the batch's ``hw`` padded to it (boxes: in shares of it)."""
        first = shapes[0]
        if self._is_batch(shapes, hw):
            return first.geometry, first.classes, quality[0] if quality else None, first.hidden
        batch = partial(self._batch, shapes, hw)
        detect, start = self.family == "detect", self.config.num_queries + self.embeddings.num_prefix_tokens
        # boxes are in shares of their photo's own input: of the batch's
        own = [(p.x.shape[-1] / hw[1], p.x.shape[-2] / hw[0]) * 2 for p in shapes]
        geometry = [batch([x * x.new_tensor(s) for x, s in zip(g, own)]) if detect else batch(list(g), True, NO_MASK)
                    for g in zip(*(p.geometry for p in shapes))]
        classes = [batch(list(c)) for c in zip(*(p.classes for p in shapes))]
        patches = batch([p.hidden[:, start:].transpose(1, 2).unflatten(-1, p.grid) for p in shapes], maps=True)
        hidden = torch.cat((batch([p.hidden[:, :start] for p in shapes]), patches.flatten(2).transpose(1, 2)), 1)
        return geometry, classes, batch(quality) if quality else None, hidden

    def encode_trunk(self, pixel_values: torch.Tensor, canvas=None, run=None) -> torch.Tensor | list[torch.Tensor]:
        """The hidden states a photo has the same alone and in its set: the embeddings and every block before the
        queries, or before the first trunk cross-view sublayer's block included (``trunk_split``); ``forward(trunk=)``
        runs the rest. With ``canvas``, a list: of the photos of each shape. ``run``: what gives them for a batch of one
        shape in place of these blocks (a TensorRT engine)."""
        run = run or self._trunk
        if canvas is None:
            return run(pixel_values)
        return [run(p.x) for p in _Photos.of(pixel_values, canvas, self.config.patch_size)]

    def _trunk(self, pixel_values: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(pixel_values)
        for layer_module in self.layers[: self.trunk_split]:
            hidden_states = layer_module(hidden_states)
        return hidden_states


# ---------------------------------------------------------------------------
# Trainable model wrapper + secondary heads
# ---------------------------------------------------------------------------


#: Default secondary-head architecture for new runs: a small 2-layer MLP.
#: ``hidden=None`` means "use the encoder ``hidden_size``"; ``layers=1`` is a bare
#: linear probe (the pre-MLP behaviour, kept for old checkpoints).
DEFAULT_AUX_HEAD_ARCH: dict = {"layers": 2, "hidden": None, "dropout": 0.0}


def _normalize_aux_arch(arch: dict | None) -> dict:
    """Fill an aux-head arch dict with defaults (``layers`` / ``hidden`` / ``dropout``)."""
    arch = dict(arch or {})
    return {
        "layers": int(arch.get("layers", DEFAULT_AUX_HEAD_ARCH["layers"])),
        "hidden": arch.get("hidden", DEFAULT_AUX_HEAD_ARCH["hidden"]),
        "dropout": float(arch.get("dropout", DEFAULT_AUX_HEAD_ARCH["dropout"])),
    }


class _Heads(nn.ModuleDict):
    """The attribute heads by name. An ``nn.ModuleDict`` refuses the names of its own methods (``type``, ``half``...); the
    heads are never read as attributes of it, so an attribute of the data may have any."""

    def add_module(self, name: str, module: nn.Module) -> None:
        self._modules[name] = module


def _build_aux_head(in_dim: int, num_classes: int, arch: dict) -> nn.Module:
    """Build one secondary-head module from a normalized arch dict.

    ``layers <= 1`` ⇒ a bare ``nn.Linear`` (linear probe). Otherwise a small MLP:
    ``(Linear -> LayerNorm -> GELU -> [Dropout]) x (layers-1) -> Linear``.
    """
    layers = int(arch["layers"])
    if layers <= 1:
        return nn.Linear(in_dim, num_classes)
    hidden = int(arch["hidden"] or in_dim)
    dropout = float(arch["dropout"])
    mods: list[nn.Module] = []
    d = in_dim
    for _ in range(layers - 1):
        mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
        if dropout > 0:
            mods.append(nn.Dropout(dropout))
        d = hidden
    mods.append(nn.Linear(d, num_classes))
    return nn.Sequential(*mods)


def build_model(
    size: str = "l",
    *,
    nc: int = 80,
    imgsz: int = DEFAULT_IMAGE_SIZE,
    names: dict[int, str] | None = None,
    family: str = "instance",
    aux_heads: list[AuxHeadSpec] | None = None,
    aux_head_arch: dict | None = None,
    loss_weights: dict | None = None,
    num_upscale_blocks: int | None = None,
    fpn_scales: tuple[float, ...] | list[float] | None = None,
    xview: dict | None = None,
    matcher: dict | None = None,
    detail_branch: dict | None = None,
    patch_size: int = PATCH_SIZE,
    box_maps: bool = False,
    propagate: bool | str = False,
) -> "EoMTModel":
    """Build an :class:`EoMTModel`.

    ``family`` selects the prediction head: ``"instance"`` (mask + class, the default) or ``"detect"`` (DETR-style box
    + class). ``aux_heads`` adds one per-instance attribute head per spec; ``aux_head_arch`` sets their shared network
    shape (see ``_build_aux_head``). ``loss_weights`` overrides the criterion weights (see ``normalize_loss_weights``);
    ``num_upscale_blocks`` the mask-head upsampling depth (instance only; ``None`` = the size preset's). ``fpn_scales``
    enables the multi-scale path (SimpleFPN + query cross-attention); ``None`` = the original single-scale model.
    ``xview`` (see :data:`DEFAULT_XVIEW`) adds the cross-view sublayers that let several photos of one subject be
    predicted together, and ``matcher`` (see :data:`~eomt.matcher.DEFAULT_MATCHER`) the set matcher that links the
    instances of several photos (:class:`~eomt.matcher.SetMatcher`). ``detail_branch`` (see
    :data:`DEFAULT_DETAIL_BRANCH`) adds the pixel-detail branch (:class:`DetailBranch`). ``box_maps``: the detect
    family's boxes read from maps of the photo (:func:`map_boxes`), not regressed from the queries. ``propagate``: for
    video, each query starts a frame from what it was at the end of the one before (:attr:`EoMTEncoder.propagate`),
    or with ``"found"`` those alone that held an object there.
    ``patch_size``:
    the input pixels a token covers, which divides ``imgsz`` (21 at 966 px makes the tokens of 14 at 644 px, from a finer
    photo; pretrained weights are resized to it).
    """
    if family not in FAMILIES:
        raise ValueError(f"family={family!r} is not one of {FAMILIES}.")
    return EoMTModel(
        size=size,
        nc=nc,
        image_size=imgsz,
        patch_size=patch_size,
        names=names,
        family=family,
        aux_heads=aux_heads,
        aux_head_arch=aux_head_arch,
        loss_weights=loss_weights,
        num_upscale_blocks=num_upscale_blocks,
        fpn_scales=fpn_scales,
        xview=xview,
        matcher=matcher,
        detail_branch=detail_branch,
        box_maps=box_maps,
        propagate=propagate,
    )


class EoMTModel(nn.Module):
    """The trainable model: the encoder (:class:`EoMTEncoder`) plus the per-instance attribute heads and the optional
    set matcher (:class:`~eomt.matcher.SetMatcher`, applied to the detections by the linker and the trainer).

    The forward returns a dict: the raw query outputs (``class_queries_logits``, ``masks_queries_logits`` or
    ``pred_boxes``, ``query_embed`` and, with heads, ``aux_queries_logits`` / ``aux_queries_values``), plus ``loss``,
    ``indices`` (the final query->target matching) and, when asked, ``xview_attn`` in training.
    """

    def __init__(
        self,
        size: str = "l",
        nc: int = 80,
        image_size: int = DEFAULT_IMAGE_SIZE,
        patch_size: int = PATCH_SIZE,
        names: dict[int, str] | None = None,
        family: str = "instance",
        aux_heads: list[AuxHeadSpec] | None = None,
        aux_head_arch: dict | None = None,
        loss_weights: dict | None = None,
        num_upscale_blocks: int | None = None,
        fpn_scales: tuple[float, ...] | list[float] | None = None,
        xview: dict | None = None,
        matcher: dict | None = None,
        detail_branch: dict | None = None,
        box_maps: bool = False,
        propagate: bool | str = False,
    ):
        super().__init__()
        self.size = size
        self.nc = nc
        self.image_size = image_size
        self.patch_size = patch_size
        self.names = names
        self.family = family
        #: Trained on rectangular inputs, each photo without most of its letterbox's padding (``train(rect=True)``):
        #: predicted and evaluated so too (:func:`eomt.preprocess.rect_inputs`). Kept in the checkpoint.
        self.rect = False
        # Pixel normalization (ImageNet), persisted in the checkpoint so eval/predict reproduce preprocessing.
        self.pixel_mean: tuple[float, float, float] = tuple(float(x) for x in IMAGENET_MEAN)
        self.pixel_std: tuple[float, float, float] = tuple(float(x) for x in IMAGENET_STD)
        # Criterion weights and mask-head depth, persisted in the checkpoint so a tuned objective / head shape is
        # rebuilt identically on reload. The valid keys depend on the family (mask/dice vs box L1/GIoU).
        self.loss_weights = normalize_loss_weights(loss_weights, family=family)
        cfg_weights = {
            k: v for k, v in self.loss_weights.items()
            if k in ("no_object_weight", "class_weight", "mask_weight", "dice_weight")
        }
        config = build_eomt_config(
            size,
            nc=nc,
            image_size=image_size,
            patch_size=patch_size,
            names=names,
            num_upscale_blocks=num_upscale_blocks,
            **cfg_weights,
        )
        # Settings EomtConfig has no field for, stashed on it for the encoder (which only receives the config).
        config.class_scale = float(self.loss_weights["class_scale"])
        config.quality_weight = float(self.loss_weights["quality_weight"])
        self.box_maps = config.box_maps = bool(box_maps) and family == "detect"
        if propagate not in (True, False, None, "found"):
            raise ValueError(f"propagate={propagate!r}: False, True (every query) or 'found' (those that held an object)")
        self.propagate = config.propagate = propagate or False
        if family == "detect":
            config.l1_weight = float(self.loss_weights["l1_weight"])
            config.giou_weight = float(self.loss_weights["giou_weight"])
            config.map_weight = float(self.loss_weights["map_weight"])
        else:
            config.iou_aware_cls = bool(self.loss_weights["iou_aware_cls"])
            config.mal_gamma = float(self.loss_weights["mal_gamma"])
            config.near_points = float(self.loss_weights["near_points"])
        self.fpn_scales = tuple(float(s) for s in fpn_scales) if fpn_scales else None
        if self.fpn_scales:
            config.fpn_scales = self.fpn_scales
        self.xview_cfg = {**DEFAULT_XVIEW, **xview} if xview is not None else None  # {}: the defaults
        if self.xview_cfg:
            config.xview = self.xview_cfg
        self.detail_cfg = {**DEFAULT_DETAIL_BRANCH, **detail_branch} if detail_branch else None
        if self.detail_cfg and family == "detect":
            # no final mask to upscale, and the points are sampled inside the boxes, which regressed ones do not give
            self.detail_cfg.update(upscale=False, deform=bool(self.detail_cfg.get("deform")) and self.box_maps)
            if not (self.detail_cfg["deform"] or self.detail_cfg.get("fine")):
                self.detail_cfg = None  # nothing would read it
        if self.detail_cfg:
            config.detail_branch = self.detail_cfg
        self.config = config
        self.num_upscale_blocks = int(config.num_upscale_blocks)
        check_detail_branch(self.detail_cfg, fpn_scales=self.fpn_scales, num_upscale_blocks=self.num_upscale_blocks)
        #: Upscale steps of the final mask: the head's, plus one with the detail branch's ``upscale``.
        self.mask_steps = self.num_upscale_blocks + int(bool(self.detail_cfg and self.detail_cfg.get("upscale")))
        self.eomt = EoMTEncoder(config, family=family)

        # Per-instance attribute heads. Each reads the per-query embedding — the leading ``num_queries`` rows of the
        # encoder's final hidden state, exactly what ``class_predictor`` is fed. ``aux_head_arch`` (a small MLP by
        # default) is persisted in the checkpoint so reload rebuilds the same modules.
        self.aux_specs: list[AuxHeadSpec] = list(aux_heads or [])
        self.aux_head_arch: dict = _normalize_aux_arch(aux_head_arch)
        self.aux_heads = _Heads(
            {
                s.name: _build_aux_head(config.hidden_size, s.num_classes, self.aux_head_arch)
                for s in self.aux_specs
            }
        )
        # The set matcher (multi-view post-training): links the detections of several photos. ``match_thres`` is the
        # probability floor for "same instance", calibrated on the validation sets and restored from the checkpoint,
        # and ``link_group_by`` the gate keys the links were validated with.
        self.matcher_cfg = {**DEFAULT_MATCHER, **matcher} if matcher is not None else None
        self.matcher = SetMatcher(config.hidden_size, **self.matcher_cfg) if self.matcher_cfg else None
        self.match_thres: float | None = None
        self.link_group_by: tuple[str, ...] | None = None

    def compile_blocks(self, dynamic: bool | None = None) -> None:
        """The blocks a step repeats, each through ``torch.compile`` in place: the ViT blocks, the mask upscaling and
        head, the pyramid and its cross-attention, the pixel-detail branch. The state dict keeps its keys, so the
        checkpoints are the same; the first steps of each input shape take longer (the compilation). ``dynamic=False``
        compiles each input shape apart (for several input sizes: the pyramid's graph for any size does not compile)."""
        e = self.eomt
        parts = [*e.layers, *(getattr(e, "cross_blocks", None) or [])]
        names = ["fpn", "detail_branch"]
        if not e.recompute_masks:  # the recomputation could pick another compiled graph than the forward: an error
            names += ["upscale_block", "mask_head", "box_head"]  # the masks' or, in the detect family, the boxes'
        parts += [m for m in (getattr(e, name, None) for name in names) if m is not None]
        if dynamic is False:  # a ViT block has up to 3 graphs per shape (without queries, with them, masked or not) and
            # its code is every block's: past PyTorch's limit (8 per function) the rest would run uncompiled, in silence
            config = torch._dynamo.config
            for name in ("recompile_limit", "cache_size_limit"):  # its name, and the one before torch 2.6
                if hasattr(config, name):
                    setattr(config, name, max(getattr(config, name), 64))
                    break
        for m in parts:
            m.compile(dynamic=dynamic)

    def uncompile_blocks(self) -> None:
        """Take :meth:`compile_blocks` back."""
        for m in self.modules():
            m.__dict__.pop("_compiled_call_impl", None)

    @torch.no_grad()
    def init_xview(self, loaded=()) -> None:
        """Start every cross-view sublayer as a copy of its block's attention (call after loading weights); those with a
        weight among ``loaded`` (state-dict keys) keep it."""
        enc = self.eomt
        loaded = set(loaded)
        subs = []
        if enc.xview is not None:
            first = enc.num_hidden_layers - self.config.num_blocks
            subs += [(f"eomt.xview.{i}.", sub, first + i) for i, sub in enumerate(enc.xview)]
        if enc.xview_trunk is not None:
            subs += [(f"eomt.xview_trunk.{i}.", sub, int(i)) for i, sub in enc.xview_trunk.items()]
        for prefix, sub, block in subs:
            if not any(k.startswith(prefix) for k in loaded):
                sub.init_from(enc.layers[block])

    def forward(
        self,
        pixel_values: torch.Tensor,
        mask_labels: list[torch.Tensor] | None = None,
        class_labels: list[torch.Tensor] | None = None,
        box_labels: list[torch.Tensor] | None = None,
        set_ids: torch.Tensor | None = None,
        ignore_masks: list[torch.Tensor | None] | None = None,
        neg_weight: torch.Tensor | None = None,
        trunk: torch.Tensor | list[torch.Tensor] | None = None,
        keep_xview_attn: bool = False,
        one_set: bool = False,
        canvas: list[tuple[int, int]] | None = None,
        memory: torch.Tensor | None = None,
        clip: int | None = None,
        inst_ids: list[torch.Tensor] | None = None,
        carry: dict | None = None,
        beside: list[list] | None = None,
        keep: bool = False,
    ):
        video = {} if memory is None and not clip else {"memory": memory, "clip": clip, "inst_ids": inst_ids, "carry": carry}
        out = self.eomt(
            pixel_values=pixel_values,
            mask_labels=mask_labels,
            class_labels=class_labels,
            box_labels=box_labels,
            set_ids=set_ids,
            ignore_masks=ignore_masks,
            neg_weight=neg_weight,
            trunk=trunk,
            keep_xview_attn=keep_xview_attn,
            one_set=one_set,
            canvas=canvas,
            **video,
            **({"beside": beside, "keep": keep} if beside or keep else {}),
        )
        training = out.loss is not None
        if self.family == "detect":
            result = {"pred_boxes": out.pred_boxes, "class_queries_logits": out.class_queries_logits}
            if out.quality_logits is not None:
                result["quality_logits"] = out.quality_logits
        else:
            result = {"masks_queries_logits": out.masks_queries_logits, "class_queries_logits": out.class_queries_logits}
            if out.quality_logits is not None:
                result["quality_logits"] = out.quality_logits
        # The per-query embedding [B, Q, hidden]: what ``class_predictor`` consumes. Always exposed: the attribute heads
        # read it, and so does re-identification on checkpoints without a set matcher.
        q = out.last_hidden_state[:, : self.config.num_queries, :]
        result["query_embed"] = q
        if out.memory is not None:  # what the next frame of a video takes (``memory``)
            result["memory"] = out.memory
        if out.kept is not None:  # what other photos can read of this one (``keep``, ``beside``)
            result["kept"] = out.kept
        # The photo's embedding [B, hidden]: the mean of its final patch tokens over the photo itself, what comparing
        # photos by appearance reads (e.g. grouping a subject's photos, :func:`eomt.engine.predict.similar_groups`).
        # A patch whose pixels are all exactly 0 is letterbox padding (the preprocessing fills it with 0, which no
        # normalized pixel equals) and is left out, so photos of other shapes compare alike. A mean: always exposed.
        first_patch = self.config.num_queries + self.eomt.embeddings.num_prefix_tokens
        patches = out.last_hidden_state[:, first_patch:]
        ps = self.config.patch_size
        content = F.max_pool2d(pixel_values.detach().abs().amax(1, keepdim=True).float(), ps).flatten(1) > 0
        if content.shape[1] != patches.shape[1]:  # not one input patch per token: every token
            content = torch.ones(patches.shape[:2], dtype=torch.bool, device=patches.device)
        if canvas is not None:  # outside a photo's own input there are no tokens, whatever the pixels
            inside = torch.zeros(len(canvas), *(side // ps for side in pixel_values.shape[-2:]), dtype=torch.bool)
            for own, (h, w) in zip(inside, canvas):
                own[:h // ps, :w // ps] = True
            content &= inside.flatten(1).to(content.device, non_blocking=True)
        content |= ~content.any(1, keepdim=True)  # an all-zero input: every patch
        w = content.to(patches.dtype).unsqueeze(-1)
        result["photo_embed"] = (patches * w).sum(1) / w.sum(1)
        if self.aux_heads and not training:
            # In training the attribute loss applies each head to the matched queries only.
            specs = {s.name: s for s in self.aux_specs}
            outs = {name: head(q) for name, head in self.aux_heads.items()}
            logits = {n: o for n, o in outs.items() if not specs[n].regression}
            if logits:
                result["aux_queries_logits"] = logits
            # Regression heads: their values in real units, ``{name: (B, Q)}``.
            values = {n: specs[n].decode(o[..., 0].float()) for n, o in outs.items() if specs[n].regression}
            if values:
                result["aux_queries_values"] = values
        if training:
            result["loss"] = out.loss
            result["indices"] = out.indices
            if out.xview_attn is not None:
                result["xview_attn"] = out.xview_attn
        return result


# ---------------------------------------------------------------------------
# DINOv2 backbone weight loading
# ---------------------------------------------------------------------------


def _remap_dinov2_key(key: str) -> str | None:
    """Map a ``Dinov2WithRegistersModel`` state-dict key onto an EoMT param name.

    Returns ``None`` for DINOv2 keys with no EoMT counterpart (e.g. mask_token).
    """
    # Final layernorm + embeddings are shared 1:1, except position embeddings
    # (DINOv2: plain parameter; EoMT: nn.Embedding -> ``.weight``) handled by caller.
    if key == "embeddings.mask_token":
        return None
    if key in (
        "embeddings.cls_token",
        "embeddings.register_tokens",
        "embeddings.patch_embeddings.projection.weight",
        "embeddings.patch_embeddings.projection.bias",
        "layernorm.weight",
        "layernorm.bias",
    ):
        return key

    if key.startswith("encoder.layer."):
        rest = key[len("encoder.layer.") :]
        idx, tail = rest.split(".", 1)
        tail = (
            tail.replace("attention.attention.query", "attention.q_proj")
            .replace("attention.attention.key", "attention.k_proj")
            .replace("attention.attention.value", "attention.v_proj")
            .replace("attention.output.dense", "attention.out_proj")
        )
        return f"layers.{idx}.{tail}"

    return None


def _resize_patch_projection(weight: torch.Tensor, target_patch: int) -> torch.Tensor:
    """The ``(out, 3, p, p)`` patch-embed conv kernel for ``target_patch`` px patches: it answers to a patch as ``weight``
    does to the same patch resized to ``p`` px (that resize, transposed, applied to the kernel)."""
    p = weight.shape[-1]
    if p == target_patch:
        return weight
    pixels = torch.eye(target_patch ** 2, dtype=torch.float32, device=weight.device).view(-1, 1, target_patch, target_patch)
    resized = F.interpolate(pixels, size=(p, p), mode="bilinear", align_corners=False, antialias=p < target_patch)
    return (weight.float().flatten(2) @ resized.flatten(1).T).reshape(*weight.shape[:2], target_patch, target_patch).to(weight)


def _interp_pos_grid(
    weight: torch.Tensor, src_hw: tuple[int, int], dst_hw: tuple[int, int]
) -> torch.Tensor:
    """Bicubically resize a flat ``(src_h*src_w, dim)`` patch pos-embed table to ``dst_hw``.

    Returns a ``(dst_h*dst_w, dim)`` table; a no-op (returns ``weight`` unchanged)
    when the grids already match. Used both at load time (DINOv2 -> EoMT) and at
    inference time (trained grid -> the actual input grid) so the model can run at
    any image size without a fixed-resolution pos-embed.
    """
    if src_hw == dst_hw:
        return weight
    sh, sw = src_hw
    dh, dw = dst_hw
    dim = weight.shape[-1]
    grid = weight.reshape(1, sh, sw, dim).permute(0, 3, 1, 2).float()
    grid = F.interpolate(grid, size=(dh, dw), mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(dh * dw, dim).to(weight.dtype)


def _resize_pos_embed(dinov2_pos: torch.Tensor, target_weight: torch.Tensor) -> torch.Tensor:
    """Map DINOv2 position embeddings onto EoMT's patches-only pos-embed table.

    ``dinov2_pos`` is ``(1, 1 + Hd*Wd, dim)`` (cls + patches). EoMT's
    ``position_embeddings.weight`` is patches-only ``(He*We, dim)`` — the cls /
    register / query tokens carry no learned position there. The DINOv2 cls
    position is dropped; the patch grid is bicubically interpolated when the grids
    differ (e.g. DINOv2 pretrained at 518 -> our 644).
    """
    import math

    src_patches = dinov2_pos[0][1:]  # drop cls position
    hs = int(math.isqrt(src_patches.shape[0]))
    ht = int(math.isqrt(target_weight.shape[0]))
    return _interp_pos_grid(src_patches, (hs, hs), (ht, ht))


def load_dinov2_backbone(model: EoMTModel, *, verbose: bool = True) -> dict[str, int]:
    """Initialize the EoMT ViT encoder from pretrained DINOv2-with-registers weights.

    Loads ``facebook/dinov2-with-registers-<size>`` (Apache-2.0) and copies the
    encoder/embedding tensors into the EoMT model in place. The EoMT prediction
    head (queries, upscale blocks, mask MLP, class head) stays randomly
    initialized and is learned during training.

    Returns a ``{"matched", "skipped", "interpolated"}`` count dict.
    """
    from transformers import Dinov2WithRegistersModel

    size_cfg = EOMT_CONFIGS[model.size]
    if verbose:
        LOG.info(f"[eomt] loading DINOv2 backbone: {size_cfg.dinov2_repo}")
    dino = Dinov2WithRegistersModel.from_pretrained(size_cfg.dinov2_repo)
    dino_sd = dino.state_dict()

    eomt_sd = model.eomt.state_dict()
    target_patch = model.patch_size

    new_sd: dict[str, torch.Tensor] = {}
    matched = skipped = interpolated = 0

    for dk, dv in dino_sd.items():
        if dk == "embeddings.position_embeddings":
            tgt = eomt_sd["embeddings.position_embeddings.weight"]
            resized = _resize_pos_embed(dv, tgt)
            if resized.shape != tgt.shape:
                skipped += 1
                continue
            new_sd["embeddings.position_embeddings.weight"] = resized
            matched += 1
            if dv.shape[1] - 1 != tgt.shape[0]:
                interpolated += 1
            continue

        ek = _remap_dinov2_key(dk)
        if ek is None or ek not in eomt_sd:
            skipped += 1
            continue

        tv = eomt_sd[ek]
        if ek == "embeddings.patch_embeddings.projection.weight":
            dv = _resize_patch_projection(dv, target_patch)
            if dv.shape[-1] != target_patch:
                interpolated += 1
        if dv.shape != tv.shape:
            skipped += 1
            continue
        new_sd[ek] = dv
        matched += 1

    model.eomt.load_state_dict(new_sd, strict=False)
    if verbose:
        LOG.info(
            f"[eomt] DINOv2 -> EoMT: matched={matched} skipped={skipped} "
            f"interpolated={interpolated}; prediction head left random."
        )
    # Guard against a silent half-random backbone: if a future transformers key
    # rename broke the remap, ``strict=False`` would hide it and only this count
    # would drop. Expect ~ all encoder/embedding tensors to copy across.
    expected = sum(1 for dk in dino_sd if _remap_dinov2_key(dk) is not None) + 1  # +pos-embed
    if matched < 0.8 * expected:
        import warnings

        warnings.warn(
            f"[eomt] DINOv2 backbone load matched only {matched}/{expected} expected "
            "tensors — the encoder is largely RANDOM. The DINOv2->EoMT key remap is "
            "likely stale (transformers version change). Training will be far worse.",
            RuntimeWarning,
            stacklevel=2,
        )
    return {"matched": matched, "skipped": skipped, "interpolated": interpolated}


#: EoMT trained on COCO by its authors (https://huggingface.co/tue-mps, MIT licence), per size: what a new model starts
#: from (``pretrained="coco"``, the default). Instance segmentation for L, panoptic for S and B, the only ones there are
#: of them.
COCO_WEIGHTS = {"s": "tue-mps/coco_panoptic_eomt_small_640_2x", "b": "tue-mps/coco_panoptic_eomt_base_640_2x",
                "l": "tue-mps/coco_instance_eomt_large_640"}


def load_eomt_weights(model: EoMTModel, source: str, *, verbose: bool = True) -> dict[str, int]:
    """Start a new model from a trained EoMT in Hugging Face's format (``source``: a Hub repository or a folder): the
    ViT, the queries and the mask head with its upscaling, all but its classes. The patch embedding and the positions
    are resized to the model's; what that EoMT has no weights for (the class head, the pyramid, the pixel-detail branch,
    the attribute heads) keeps its fresh start. Returns ``{"matched", "fresh", "interpolated"}`` counts."""
    from safetensors.torch import load_file

    folder = Path(source)
    if folder.is_dir():
        file = folder / "model.safetensors"
    else:
        from huggingface_hub import hf_hub_download

        file = hf_hub_download(source, "model.safetensors")
    src, own = load_file(str(file)), model.eomt.state_dict()
    pos, proj, query = (f"{k}.weight" for k in ("embeddings.position_embeddings", "embeddings.patch_embeddings.projection",
                                                "query"))
    if query not in src or src[query].shape[1] != model.config.hidden_size:
        raise ValueError(f"{source}: not an EoMT of size {model.size!r} in Hugging Face's format")
    new, resized = {}, 0
    for k, v in src.items():
        if k == "attn_mask_probs" or k.startswith(("class_predictor.", "criterion.")):
            continue
        if k == pos:
            grids = [(round(len(t) ** 0.5),) * 2 for t in (v, own[k])]
            resized += grids[0] != grids[1]
            v = _interp_pos_grid(v, *grids)
        elif k == proj:
            resized += v.shape[-1] != model.patch_size
            v = _resize_patch_projection(v, model.patch_size)
        elif k == query:  # with more queries than it has, the rest start fresh
            n = min(len(v), len(own[k]))
            v = torch.cat([v[:n], own[k][n:].to(v)])
        if k in own and own[k].shape == v.shape:
            new[k] = v
        elif model.family != "detect" and (k in own or not k.startswith("upscale_block.")):
            # what a model may do without: a detector, the mask head; fewer ``num_upscale_blocks``, the last ones
            raise ValueError(f"{source}: {k} {tuple(v.shape)} does not fit the model")
    model.eomt.load_state_dict(new, strict=False)
    if verbose:
        LOG.info(f"[eomt] {source}: {len(new)} tensors loaded, {resized} of them resized; {len(own) - len(new)} start fresh")
    return {"matched": len(new), "fresh": len(own) - len(new), "interpolated": resized}


def load_pretrained(model: EoMTModel, pretrained: bool | str = "coco", *, verbose: bool = True) -> dict[str, int]:
    """The weights a new model starts from: ``"coco"``, EoMT trained on COCO (:data:`COCO_WEIGHTS`); ``True`` or
    ``"dinov2"``, the DINOv2 backbone alone (:func:`load_dinov2_backbone`); a Hub repository or a folder, that EoMT
    (:func:`load_eomt_weights`)."""
    if pretrained is True or pretrained == "dinov2":
        return load_dinov2_backbone(model, verbose=verbose)
    return load_eomt_weights(model, COCO_WEIGHTS[model.size] if pretrained == "coco" else str(pretrained), verbose=verbose)


def check_pretrained(pretrained) -> None:
    """Raise unless ``pretrained`` is a value :func:`load_pretrained` takes, or ``False``."""
    if not (isinstance(pretrained, bool) or pretrained in ("dinov2", "coco")
            or isinstance(pretrained, str) and ("/" in pretrained or Path(pretrained).is_dir())):
        raise ValueError(f"pretrained={pretrained!r}: 'coco' (EoMT trained on COCO), True or 'dinov2' (the DINOv2 "
                         "backbone), a Hub repository ('org/name') or a folder of an EoMT in Hugging Face's format, or "
                         "False")
