"""Training loop for EoMT (instance segmentation or detection) with per-instance attribute heads.

:func:`train` follows the reference EoMT recipe (a pretrained start, AdamW with layer-wise LR decay, a two-stage
warmup and polynomial decay, masked attention annealed block by block, EMA of the weights) and validates with COCO mAP
in the regime the model is trained in, as the official code does. Its settings are grouped by concern, each section a
dataclass or a plain mapping of its fields (the run config YAML's sections, :mod:`eomt.data.config`):

* the keywords of :func:`train`: the data, the model size, the length of the schedule, the batch, the device, the run
  folder, resume / warm start;
* ``model`` (:class:`ModelConfig`): the architecture and loss weights of a new model;
* ``optim`` (:class:`OptimConfig`): optimizer, LR schedule, EMA and masked-attention annealing;
* ``aux`` (:class:`AuxConfig`): how the attribute heads train;
* ``aug`` (:class:`~eomt.data.transforms.AugConfig`): the augmentation;
* ``val`` (:class:`ValConfig`): validation and the metric ``best.pt`` is chosen on;
* ``multiview`` (:class:`MultiviewConfig`): the post-training on sets of photos of one subject — cross-view attention
  and / or a set matcher that links instances across photos;
* ``video`` (:class:`~eomt.data.clips.VideoConfig`), with ``mode="video"``: the training of a checkpoint on clips made of
  the photos, so that it follows objects from frame to frame;
* ``attributes`` and ``inference``: which attribute heads train and how; the predict defaults saved with the model.

``device="0,1"`` trains on several GPUs, one process each (DistributedDataParallel).
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import difflib
import hashlib
import inspect
import math
import random
import re
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import ConcatDataset, DataLoader

from .._log import LOG
from ..aux_cls import aux_loss, gate_indices, xview_attention_loss
from ..lora import add_lora, has_lora, merge_state
from ..matcher import DEFAULT_MATCHER, set_match_loss
from ..config import (
    AUTO,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_LOSS_WEIGHTS,
    DETECT_LOSS_WEIGHTS,
    EOMT_CONFIGS,
    INFERENCE_DEFAULTS,
    PATCH_SIZE,
    aux_specs_from_meta,
    check_score,
    normalize_loss_weights,
    read_settings,
)
from ..data import (CocoDetection, CocoInstanceSeg, CocoSubjectSets, CocoValImages, collate_sets, collate_train,
                    init_worker)
from ..data.clips import CocoClips, VideoConfig, collate_clips
from ..data.coco import _attr_label, check_behaviors
from ..data.subjects import SubjectSetConfig
from ..data.transforms import AugConfig
from ..device import compile_error, gpu_ids, resolve_device
from ..ema import ModelEMA
from ..model import (DEFAULT_FPN_SCALES, DEFAULT_XVIEW, _interp_pos_grid, _resize_patch_projection, build_model,
                     check_detail_branch, check_pretrained, load_pretrained)
from ..plotting import plot_aux_per_class, plot_metrics_csv
from ..postprocess import is_iou_aware, query_scores
from ..progress import progress
from ..serialization import (
    is_hf_ref,
    load_raw,
    migrate_checkpoint,
    module_counts,
    resolve_checkpoint,
    save_checkpoint,
    wrap_checkpoint,
)
from .batches import Batches, Seeded
from .distributed import broadcast, is_main, launch, rank, sum_over_processes, world_size
from .video import clip_metric_keys, evaluate_clips
from .validate import (
    _PHOTO_KEYS,
    _SEGM_KEYS,
    LOADER_TIMEOUT,
    MatchedAttributes,
    attr_metric_names,
    evaluate,
    evaluate_sets,
    group_values,
    photo_subjects,
    set_group_values,
    set_metric_keys,
)

# ---------------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """The architecture and loss weights of a new model. A warm start (``init_weights``) keeps its checkpoint's
    architecture (FPN, mask-head depth, attribute-head shape) and takes the loss weights from here; a resume or a
    multi-view post-training keeps everything of its checkpoint.

    ``patch_size``: the input pixels a token of the ViT covers (``None`` = 14, or a warm start's checkpoint's), which
    divides ``imgsz``. Larger, with ``imgsz`` in proportion (21 at 966 px, for 14 at 644), the ViT costs the same and the
    pixel-detail branch and the mask loss see a finer photo; the weights a run starts from are resized to it. The
    settings of ``aug`` in pixels are of the input: scale them too.
    ``fpn_scales``: the multi-scale pyramid read by the queries (``None`` = the original single-scale EoMT).
    ``num_upscale_blocks``: mask-head upsampling steps (``None`` = the size preset's, 2; 3 gives finer masks).
    ``detail_width``: the pixel-detail branch (:class:`~eomt.model.DetailBranch`; on by default, ``0`` or ``None`` =
    off): a small CNN on the pixels, at stride 2 and 4, read by every mask prediction; ``detail_fine`` also adds it to
    the FPN's fine level, ``detail_upscale`` gives the final mask one more step (8x the patch grid) from its stride-2
    features, and ``detail_deform`` gives every query block a deformable cross-attention (Deformable DETR) into its
    stride-4 features and the FPN's fine level, around where each query looks. ``detail_fine`` / ``detail_upscale``
    ``None`` (the default) = on when the architecture has room for them: an FPN with its 2x level, two mask-head
    upsampling steps. A warm start takes ``patch_size`` and ``num_upscale_blocks`` from here when set; it keeps its checkpoint's
    detail branch when the checkpoint has one, else adds the one set here (``0`` = none). What fits loads; the rest
    starts fresh: a new upscale step, the branch at zero output. Checkpoints from before the branch load without it.
    The loss weights are those of the reference recipe. ``class_weight`` counts in the matching and in the class loss,
    ``class_scale`` in the class loss alone: it is an average over all the queries, so with few instances per photo it
    counts little against the mask losses. ``iou_aware_cls`` (off by default) trains a matched query's class
    probability towards ``(1 + mask IoU) / 2``, not 1, and ``quality_weight > 0`` adds a head that
    predicts each mask's IoU (Mask Scoring R-CNN). ``mal_gamma`` > 0 (with ``iou_aware_cls``) makes the class loss
    DEIM's MAL on the softmax: target ``IoU ** mal_gamma`` for a matched query, and the "no object" term of an unmatched
    one weighted by its objectness ``** mal_gamma``; 0 keeps ``(1 + IoU) / 2``. Inference is the same either way, but the
    scores come out lower: a threshold tuned on a model without it does not carry over. ``near_points`` (0 to 1) is the
    share of the mask BCE's points drawn around each object instead of over the whole photo, where a small object gets
    a handful of the 12,544. ``l1_weight`` / ``giou_weight`` are the detect family's box terms.
    ``box_maps`` (the detect family, on for a new model; a checkpoint keeps its own): each query marks its object on a map
    of the photo, learned from the boxes with the weight ``map_weight``, its box is the one around what the map marks,
    and the pixel detail is sampled inside it (:func:`~eomt.model.map_boxes`); its ``quality_weight``
    is of the predicted box IoU. ``False``: the box comes out of a regression head alone, as up to 3.2.0.
    The attribute heads are MLPs of ``aux_head_layers`` layers (1 = linear) of width ``aux_head_hidden`` (``None`` = the
    encoder's) with ``aux_head_dropout``.
    """

    fpn_scales: tuple[float, ...] | None = DEFAULT_FPN_SCALES
    num_upscale_blocks: int | None = None
    no_object_weight: float = 0.1
    class_weight: float = 2.0
    class_scale: float = 1.0
    mask_weight: float = 5.0
    dice_weight: float = 5.0
    iou_aware_cls: bool = False
    quality_weight: float = 2.0
    mal_gamma: float = 0.0
    near_points: float = 0.0
    l1_weight: float = 5.0
    giou_weight: float = 2.0
    map_weight: float = 2.0
    box_maps: bool = True
    aux_head_layers: int = 2
    aux_head_hidden: int | None = None
    aux_head_dropout: float = 0.0
    detail_width: int | None = 128
    detail_fine: bool | None = None
    detail_upscale: bool | None = None
    detail_deform: bool = True
    patch_size: int | None = None

    def __post_init__(self) -> None:
        self.fpn_scales = tuple(float(s) for s in self.fpn_scales) if self.fpn_scales else None
        if self.patch_size is not None and self.patch_size < 1:
            raise ValueError(f"model.patch_size={self.patch_size}: input pixels, 1 or more")
        if not self.class_scale > 0:
            raise ValueError(f"model.class_scale={self.class_scale}: more than 0 (1: the class loss as it is)")
        if not 0 <= self.near_points <= 1:
            raise ValueError(f"model.near_points={self.near_points}: a share of the points, 0 to 1")
        if self.mal_gamma < 0:
            raise ValueError(f"model.mal_gamma={self.mal_gamma}: 0 (off) or more")
        if self.mal_gamma and not self.iou_aware_cls:
            raise ValueError(f"model.mal_gamma={self.mal_gamma} needs model.iou_aware_cls: true, the class target it changes")

    def detail_branch(self, fpn_scales: tuple[float, ...] | None = None,
                      num_upscale_blocks: int | None = None) -> dict | None:
        """The branch for a model with this FPN and mask-head depth (``None`` = the size presets', 2)."""
        if not self.detail_width:
            return None
        fine = self.detail_fine if self.detail_fine is not None else 2.0 in (fpn_scales or ())
        upscale = self.detail_upscale if self.detail_upscale is not None else (num_upscale_blocks or 2) == 2
        return {"width": int(self.detail_width), "fine": bool(fine), "upscale": bool(upscale),
                "deform": bool(self.detail_deform)}

    def loss_weights(self, family: str) -> dict:
        keys = ("no_object_weight", "class_weight", "class_scale") + (
            ("l1_weight", "giou_weight", "map_weight", "quality_weight") if family == "detect"
            else ("mask_weight", "dice_weight", "iou_aware_cls", "quality_weight", "mal_gamma", "near_points"))
        return normalize_loss_weights({k: getattr(self, k) for k in keys}, family=family)

    def aux_head_arch(self) -> dict:
        return {"layers": self.aux_head_layers, "hidden": self.aux_head_hidden, "dropout": self.aux_head_dropout}


#: ``optim.freeze_blocks`` by default, per model size: on a ViT-L, its first 8 blocks (a third). Measured on two datasets,
#: one from DINOv2 and one from a model of a related task: mAP +0.009 and +0.0035 (class-agnostic), both above the
#: seed-to-seed spread; steps 9-18 % faster and 2.8 GiB less. 12 blocks lost 0.007 on the first. Not measured on the
#: 12-layer S / B, which keep every block training.
DEFAULT_FREEZE_BLOCKS = {"l": 8}


@dataclass
class OptimConfig:
    """AdamW at ``lr0`` for the heads; the DINOv2 encoder at ``lr0 * backbone_lr_mult`` with layer-wise decay ``llrd``
    (the top block at that LR, each block below ``llrd`` times the one above), no weight decay on norms, biases and
    embeddings. The LR decays polynomially (``poly_power``) to 0 after a two-stage warmup in optimizer steps,
    ``warmup_steps = (head, vit)``: the head warms up while the encoder is held at 0, then the encoder ramps up.
    Gradients are clipped to ``clip_norm``. ``ema``: the validated and exported weights are an exponential moving
    average (``ema_decay``, ramped up over ``ema_tau`` steps). ``mask_anneal``: masked attention is annealed away block by
    block over the run, as in the reference recipe (the last sixth is mask-free); ``False`` trains mask-free from the
    first step, e.g. to fine-tune a model deployed mask-free. ``mask_anneal_span``: the fractions of training the
    annealing starts and ends at (default the reference recipe's 1/6 and 5/6), split evenly between the query blocks;
    an earlier end leaves more mask-free steps for the EMA before the end. A short fine-tune wants a lower ``lr0``, a
    shorter warmup and a lower ``ema_decay``."""

    lr0: float = 1e-4
    weight_decay: float = 0.05
    llrd: float = 0.8
    backbone_lr_mult: float = 1.0
    poly_power: float = 0.9
    warmup_steps: tuple[int, int] = (500, 1000)
    clip_norm: float = 0.01
    ema: bool = True
    ema_decay: float = 0.9999
    ema_tau: float = 2000.0
    mask_anneal: bool = True
    mask_anneal_span: tuple[float, float] = (1 / 6, 5 / 6)
    #: Freeze the patch embedding and the first ``freeze_blocks`` ViT blocks (0: none). With ``llrd`` they learn little
    #: anyway (block 0 at ``llrd ** 23`` of the head's LR: 0.6 % at 0.8); frozen, they need no backward, no optimizer
    #: state and no stored activations. Only blocks below the query blocks; not with ``multiview`` (``trainable``).
    #: ``None`` (the default): :data:`DEFAULT_FREEZE_BLOCKS` of the model's size, 0 for a multi-view post-training
    #: (its trunk is frozen anyway), and what the resumed run used for a resume.
    freeze_blocks: int | None = None

    def __post_init__(self) -> None:
        self.warmup_steps = tuple(int(x) for x in self.warmup_steps)
        if len(self.warmup_steps) != 2:
            raise ValueError("optim.warmup_steps must be (head_steps, vit_steps)")
        self.mask_anneal_span = tuple(float(x) for x in self.mask_anneal_span)
        if len(self.mask_anneal_span) != 2 or not 0 <= self.mask_anneal_span[0] < self.mask_anneal_span[1] <= 1:
            raise ValueError(f"optim.mask_anneal_span must be (start, end) with 0 <= start < end <= 1, "
                             f"got {self.mask_anneal_span}")


@dataclass
class AuxConfig:
    """How the attribute heads train: on the queries the detector matched to an instance, kept when their mask IoU
    with it reaches ``iou_gate`` and (``class_gate``) their class is right. Each head's loss (cross-entropy, or Huber on
    a regression head's standardized value) is weighted by ``per_head`` (default 1) and the sum by ``w``.
    ``class_weights`` re-weights the categories of each categorical head by inverse-sqrt frequency."""

    w: float = 1.0
    per_head: dict[str, float] = field(default_factory=dict)
    class_weights: bool = False
    iou_gate: float = 0.5
    class_gate: bool = True

    def __post_init__(self) -> None:
        for name, w in self.per_head.items():
            if isinstance(w, bool) or not isinstance(w, (int, float)) or w < 0:
                raise ValueError(f"aux.per_head.{name}={w!r}: a weight, 0 or more")


@dataclass
class ValConfig:
    """Validation every ``interval`` epochs (default: every epoch), every epoch of the last ``final_epochs`` and after
    the last one, at ``imgsz`` (default: the training size), keeping
    every detection up to ``max_det`` per image scoring at least ``conf_thres`` (0: COCO mAP's convention).
    ``group_by`` (an image field, or several) adds the main metrics per value of that field. ``best_key`` is the
    ``metrics.csv`` validation column (without ``val/``) ``best.pt`` is chosen on, highest first (default: ``segm/mAP``,
    ``bbox/mAP`` for the detect family, ``sets/segm/mAP_set`` (``sets/bbox/mAP_set``) for a multi-view post-training, ``sets/match/f1`` for a
    set matcher alone, ``clips/idf1`` for a training on video)."""

    interval: int = 1
    final_epochs: int = 0
    imgsz: int | None = None
    conf_thres: float = 0.0
    max_det: int = 100
    group_by: str | list[str] | None = None
    best_key: str | None = None


#: What trains in a multi-view post-training (``MultiviewConfig.trainable``): parameter group -> multiplier of
#: ``optim.lr0``. Every other parameter of the checkpoint stays frozen. "new": only the modules the post-training adds
#: (the cross-view sublayers, the set matcher and the LoRA factors), so a photo predicted alone gives the checkpoint's
#: result (without LoRA); "query_blocks": also the query blocks and the prediction heads, slower.
TRAINABLE_PRESETS: dict[str, dict[str, float]] = {
    "new": {"xview": 1.0, "matcher": 1.0, "lora": 1.0},
    "query_blocks": {"xview": 1.0, "matcher": 1.0, "lora": 1.0, "query_blocks": 0.4, "heads": 0.2},
}


def _matcher_config(src: Mapping | None, rel_pos: bool) -> dict:
    """The set matcher of a post-training: a checkpoint's as it is (one from before the relative positions keeps going
    without them), else the default one, with or without them (``multiview.match_rel_pos``)."""
    return {**DEFAULT_MATCHER, **({"rel_pos": False, **src} if src else {"rel_pos": bool(rel_pos)})}


def _post_loss_weights(ckpt: Mapping, own: Mapping | None, family: str = "instance") -> dict:
    """The loss weights of a new multi-view post-training: its checkpoint's, with ``multiview.loss_weights`` over
    them. The quality head is the checkpoint's, so its weight cannot go to or from 0."""
    out = normalize_loss_weights({**ckpt, **{k: v for k, v in (own or {}).items() if v is not None}}, family=family)
    if bool(out["quality_weight"]) != bool(ckpt["quality_weight"]):
        raise ValueError("multiview.loss_weights cannot add or remove the quality head (quality_weight 0 or not): "
                         "the head is the checkpoint's")
    return out


@dataclass
class MultiviewConfig:
    """A post-training of a checkpoint (``init_weights``), of masks or of boxes, on sets of photos of one subject: the
    images' ``subject_id`` groups the photos, and the annotations' ``instance_id`` links the instances across them
    (:mod:`eomt.data.subjects`).

    ``xview``: cross-view attention, so that the photos of a set are predicted together, each photo's queries and
    (pooled) patches taking what the others show (a photo alone is predicted as before); ``attn_w`` weighs a loss that
    points the queries' cross-view attention at the same instance in the other photos (0: off). ``matching``: the set
    matcher (:class:`~eomt.matcher.SetMatcher`), which links the detections of the photos of a subject, trained on the
    ``instance_id`` links (``match_w`` weighs its loss), with or without ``xview``. ``gate`` (``"class"`` and
    categorical attribute heads) restricts the links to instances that agree on those, and the links' threshold is
    calibrated that way on the validation sets. ``lora``: ``{rank, blocks, alpha}`` adapts the attention of the
    ``blocks`` frozen ViT blocks below the query blocks (:mod:`eomt.lora`; ``None``: off).

    ``trainable``: what trains, a preset of :data:`TRAINABLE_PRESETS` or ``{group or parameter-name prefix: LR
    multiplier}`` (groups ``xview``, ``matcher``, ``lora``, ``query_blocks``, ``heads``; a prefix such as
    ``aux_heads.area`` wins over the groups, and 0 freezes it). ``sets``: how the sets are drawn
    (:class:`~eomt.data.subjects.SubjectSetConfig`; its ``max_views`` is the most photos predicted together).
    ``val_sets``: a file of fixed validation sets (every run writes its own as ``val_sets.json``), to score runs on the
    same sets. ``trunk``: cross-view sublayers in the trunk too (patches only), after the ``trunk`` ViT blocks right below
    the queries (an int: 4 is blocks 16-19 of L) or after the blocks listed; 0 or ``[]``, the default: none. It applies
    to a post-training from a checkpoint without cross-view attention: one with it keeps its own. ``match_deep``: the
    set matcher's loss on every one of its layers, not only the last (LightGlue); off by default. Both are options: no
    full-length training has shown them better yet. ``match_rel_pos``: relative positions in
    a new set matcher's attention within a photo (:data:`~eomt.matcher.DEFAULT_MATCHER`); a checkpoint's matcher keeps
    its own. ``loss_weights``: a post-training trains with the loss weights of its checkpoint (the ``model`` section's
    are not read); the keys given here replace them in a new one, e.g. ``{"iou_aware_cls": False}`` for a class target
    without the mask overlap. They act on what ``trainable`` trains (the heads are frozen with ``"new"``), and
    ``quality_weight`` cannot go to or from 0: the quality head is the checkpoint's.
    """

    xview: bool = True
    matching: bool = True
    match_w: float = 1.0
    attn_w: float = 0.0
    lora: dict | None = None
    gate: list[str] | None = None
    trainable: str | dict = "new"
    sets: SubjectSetConfig | dict = field(default_factory=SubjectSetConfig)
    val_sets: str | None = None
    trunk: int | list[int] = 0
    match_deep: bool = False
    match_rel_pos: bool = True
    loss_weights: dict | None = None

    def __post_init__(self) -> None:
        if not (self.xview or self.matching):
            raise ValueError("multiview: xview and matching are both off, nothing to train")
        if self.loss_weights is not None:
            if not isinstance(self.loss_weights, Mapping):
                raise ValueError(f"multiview.loss_weights is a dict of loss weights, got {self.loss_weights!r}")
            known = {**DEFAULT_LOSS_WEIGHTS, **DETECT_LOSS_WEIGHTS}  # (of which family: with the checkpoint)
            if set(self.loss_weights) - set(known):  # refused here, before the checkpoint is read
                normalize_loss_weights(self.loss_weights)
            self.loss_weights = dict(self.loss_weights)
        if isinstance(self.sets, Mapping):
            self.sets = SubjectSetConfig(**self.sets)
        if isinstance(self.trainable, str) and self.trainable not in TRAINABLE_PRESETS:
            raise ValueError(f"multiview.trainable {self.trainable!r}: a preset of {sorted(TRAINABLE_PRESETS)} or a dict")
        if isinstance(self.gate, str):
            self.gate = [self.gate]

    def groups(self) -> dict[str, float]:
        """The LR multiplier of each trainable group or prefix, without the modules this post-training has not."""
        groups = dict(TRAINABLE_PRESETS[self.trainable]) if isinstance(self.trainable, str) else dict(self.trainable)
        return {g: m for g, m in groups.items() if (g != "xview" or self.xview) and (g != "matcher" or self.matching)
                and (g != "lora" or self.lora)}


def _section(cls, value, name: str):
    """``value`` (an instance, a mapping of its fields or ``None``) as a ``cls``; an unknown key stops the run."""
    if value is None:
        return cls()
    if isinstance(value, cls):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(f"{name}: a mapping of {cls.__name__} fields, got {type(value).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(value) - names
    if unknown:
        raise ValueError(f"{name}: unknown keys {sorted(unknown)} (valid: {', '.join(sorted(names))})")
    return cls(**read_settings(cls, value, name))


def _record(cfg):
    """A settings section as plain data (``args.yaml`` / the checkpoints' ``run_config``)."""
    if dataclasses.is_dataclass(cfg):
        return _record(dataclasses.asdict(cfg))
    if isinstance(cfg, Mapping):
        return {k: _record(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [_record(v) for v in cfg]
    return str(cfg) if isinstance(cfg, Path) else cfg


# ---------------------------------------------------------------------------------------------------------------------
# Optimizer and schedules
# ---------------------------------------------------------------------------------------------------------------------

_ENCODER_PREFIXES = ("eomt.embeddings", "eomt.layers", "eomt.layernorm")
# No weight decay on 1-D tensors (norms, biases) and token / positional embeddings: the usual ViT fine-tuning policy.
_NO_DECAY_TOKENS = ("position_embeddings", "cls_token", "register_tokens")


def _seed_everything(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _llrd_scale(name: str, num_layers: int, llrd: float) -> float:
    """Layer-wise LR decay factor of an encoder parameter, as in the reference EoMT recipe: block ``i`` scales by
    ``llrd ** (num_layers - 1 - i)`` (the top block at the base LR), the embeddings follow the first block and the
    final norm is at the base LR. The last blocks process the queries, so they must not be starved of LR."""
    if llrd >= 1.0 or num_layers <= 0:
        return 1.0
    if name.startswith("eomt.layers."):
        return llrd ** (num_layers - 1 - int(name.split("eomt.layers.")[1].split(".")[0]))
    if name.startswith("eomt.embeddings"):
        return llrd ** (num_layers - 1)
    return 1.0


def _default_freeze_blocks(size: str, groups: bool, resume_ckpt: dict | None) -> int:
    """``optim.freeze_blocks`` left unset: a resume keeps its run's (its optimizer state holds exactly the parameters
    that trained; a run from before the option froze none), a post-training whose ``trainable`` ``groups`` choose what trains 0,
    else the size's default."""
    if resume_ckpt is not None:
        return int(((resume_ckpt.get("run_config") or {}).get("optim") or {}).get("freeze_blocks") or 0)
    return 0 if groups else DEFAULT_FREEZE_BLOCKS.get(size, 0)


def _adamw(groups: list[dict], lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW over the parameter ``groups``, each with its ``initial_lr``. On the GPU with its fused kernels: the same
    update in one pass over the tensors, without the temporary copies of the parameters the default one makes."""
    fused = all(p.device.type == "cuda" for g in groups for p in g["params"])
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, fused=fused or None)
    for g in opt.param_groups:
        g["initial_lr"] = g["lr"]
    return opt


def build_optimizer(model, lr: float, weight_decay: float, backbone_lr_mult: float, llrd: float = 1.0):
    """AdamW with layer-wise LR decay on the encoder, an optional encoder multiplier, and no weight decay on norms,
    biases and embeddings (see :class:`OptimConfig`). Each group is labelled ``is_backbone`` for the warmup."""
    num_layers = model.config.num_hidden_layers
    groups: dict[tuple, dict] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_backbone = name.startswith(_ENCODER_PREFIXES)
        lr_i = lr * backbone_lr_mult * _llrd_scale(name, num_layers, llrd) if is_backbone else lr
        wd_i = 0.0 if p.ndim <= 1 or any(tok in name for tok in _NO_DECAY_TOKENS) else weight_decay
        # ``is_backbone`` is part of the key: the top block and the final norm have the head's LR, but warm up with the
        # encoder (LR held at 0 during the head's warmup).
        key = (round(lr_i, 12), wd_i, is_backbone)
        groups.setdefault(key, {"params": [], "lr": lr_i, "weight_decay": wd_i, "is_backbone": is_backbone})["params"].append(p)
    return _adamw(list(groups.values()), lr, weight_decay)


#: Parameter groups of a multi-view post-training -> name prefixes (the query blocks are added per model). The detail
#: branch: its deformable attention goes with the query blocks it lives in, its readouts of the mask with the heads; its
#: CNN stays frozen, like the FPN. In the detect family, what tells a query its box goes with the blocks. "memory": what a
#: query takes of the frame before (a training on video).
_MULTIVIEW_GROUPS = {
    "xview": ("eomt.xview.", "eomt.xview_trunk."),
    "matcher": ("matcher.",),
    "memory": ("eomt.propagate.",),
    "query_blocks": ("eomt.cross_blocks.", "eomt.query.", "eomt.detail_branch.deform.", "eomt.detail_branch.v4.",
                     "eomt.detail_branch.v_fine.", "eomt.box_place."),
    "heads": ("eomt.class_predictor.", "eomt.mask_head.", "eomt.upscale_block.", "eomt.quality_head.", "eomt.box_head.",
              "eomt.layernorm.", "aux_heads.", "eomt.detail_branch.q4.", "eomt.detail_branch.q2."),
}


def build_multiview_optimizer(model, lr: float, weight_decay: float, trainable: dict[str, float]):
    """Freeze every parameter outside the ``trainable`` groups and give each group ``lr`` times its multiplier (AdamW, no
    decay on 1-D tensors). A key is one of :data:`_MULTIVIEW_GROUPS` (the embeddings, the blocks before the queries and
    the FPN always stay frozen) or a parameter-name prefix, which wins over the groups (the longest prefix first):
    ``{"heads": 0.2, "aux_heads.area": 1.0}`` moves one head faster than the others, ``{"aux_heads.area": 0.0}`` freezes
    it. The query blocks warm up with the encoder (``is_backbone``), the rest with the heads."""
    n, nb = model.config.num_hidden_layers, model.config.num_blocks
    named = {**_MULTIVIEW_GROUPS, "query_blocks": _MULTIVIEW_GROUPS["query_blocks"]
             + tuple(f"eomt.layers.{i}." for i in range(n - nb, n)), "lora": ()}  # the LoRA factors: by name below
    names = [name for name, _ in model.named_parameters()]
    explicit = sorted((k for k in trainable if k not in named), key=len, reverse=True)
    unknown = [k for k in explicit if not any(nm == k or nm.startswith(k + ".") for nm in names)]
    if unknown:
        raise ValueError(f"trainable {unknown}: neither a group ({sorted(named)}) nor a parameter-name prefix")

    def group_of(name: str):
        if ".parametrizations.weight.0.lora_" in name:  # a LoRA factor (eomt.lora)
            return "lora"
        hit = next((k for k in explicit if name == k or name.startswith(k + ".")), None)
        return hit if hit is not None else next((g for g, pre in named.items() if name.startswith(pre)), None)

    groups: dict[tuple, dict] = {}
    for name, p in model.named_parameters():
        g = group_of(name)
        on = g in trainable and float(trainable[g]) > 0
        p.requires_grad_(on)
        if not on:
            continue
        wd = 0.0 if p.ndim <= 1 else weight_decay
        groups.setdefault((g, wd), {"params": [], "lr": lr * float(trainable[g]), "weight_decay": wd,
                                    "is_backbone": name.startswith(named["query_blocks"])})["params"].append(p)
    if not groups:
        raise ValueError(f"trainable {trainable}: no parameter of the model trains")
    return _adamw(list(groups.values()), lr, weight_decay)


def _poly_two_stage_factors(opt_step, total_steps, warmup_steps, power):
    """``(head_factor, vit_factor)`` of the reference two-stage warmup + polynomial schedule: the head warms up linearly
    over ``warmup_steps[0]`` optimizer steps while the ViT LR is held at 0, the ViT then ramps up over
    ``warmup_steps[1]``; both then decay as ``(1 - progress) ** power`` to 0, each measured from the end of its warmup
    (``TwoStageWarmupPolySchedule`` of the official code)."""
    w_head, w_vit = int(warmup_steps[0]), int(warmup_steps[1])

    def poly(adjusted, span):
        return (1.0 - min(1.0, adjusted / max(1, span))) ** power

    head = opt_step / w_head if w_head > 0 and opt_step < w_head else poly(max(0, opt_step - w_head), total_steps - w_head)
    if opt_step < w_head:
        vit = 0.0
    elif w_vit > 0 and opt_step < w_head + w_vit:
        vit = (opt_step - w_head) / w_vit
    else:
        vit = poly(max(0, opt_step - w_head - w_vit), total_steps - w_head - w_vit)
    return head, vit


#: Per-block masked-attention annealing windows (fractions of training) of the reference recipe: the four query blocks
#: are annealed one after the other, and the last sixth of training is mask-free.
EOMT_MASK_ANNEAL_START = (1 / 6, 2 / 6, 3 / 6, 4 / 6)
EOMT_MASK_ANNEAL_END = (2 / 6, 3 / 6, 4 / 6, 5 / 6)


def _attn_mask_windows(span=None) -> list[tuple[float, float]]:
    """The query blocks' annealing windows (fractions of training): ``span`` = (start, end) split evenly between them;
    the reference recipe's windows when ``span`` is ``None`` or theirs."""
    ref = (EOMT_MASK_ANNEAL_START[0], EOMT_MASK_ANNEAL_END[-1])
    if span is None or tuple(span) == ref:  # exactly the reference fractions, not a recomputed split
        return list(zip(EOMT_MASK_ANNEAL_START, EOMT_MASK_ANNEAL_END))
    a, b = span
    n = len(EOMT_MASK_ANNEAL_START)
    edges = [a + (b - a) * i / n for i in range(n + 1)]
    return list(zip(edges[:-1], edges[1:]))


def _attn_mask_probs(it: int, total_iters: int, power: float = 0.9, span=None) -> list[float]:
    """Masked-attention probability of every query block at iteration ``it``: 1 until the start of the block's window,
    ``(1 - progress) ** power`` inside it, 0 after it. ``span``: as :func:`_attn_mask_windows`."""
    out = []
    for a, b in _attn_mask_windows(span):
        start, end = a * total_iters, b * total_iters
        out.append(1.0 if it < start else 0.0 if it >= end else (1.0 - (it - start) / max(1.0, end - start)) ** power)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Attribute-head helpers
# ---------------------------------------------------------------------------------------------------------------------


def _in_scope_labels(train_ds, spec) -> list:
    """Labels (ignored ones included) of the train annotations a head applies to (no image decoded)."""
    out = []
    for a in getattr(train_ds.coco, "dataset", {}).get("annotations", []) or []:
        cls = train_ds.cat2contig.get(a.get("category_id"))
        if cls is None or (spec.applies_to is not None and cls not in spec.applies_to):
            continue
        out.append(_attr_label(spec, train_ds._attr_id_maps, a.get("attributes", {}), cls))
    return out


def _valid_labels(spec, labels: list) -> list:
    return [v for v in labels if (v == v if spec.regression else v >= 0)]  # NaN != NaN


def _class_weights(train_ds) -> dict:
    """Inverse-sqrt-frequency CE weights per categorical head, mean-normalized to 1."""
    out: dict = {}
    for spec in train_ds.aux_specs:
        if spec.regression:
            continue
        counts = torch.zeros(spec.num_classes)
        for cid in _valid_labels(spec, _in_scope_labels(train_ds, spec)):
            counts[cid] += 1
        w = 1.0 / counts.clamp(min=1).sqrt()
        out[spec.name] = w * (spec.num_classes / w.sum())
    return out


def _head_banner(spec, names: dict, train_ds) -> str:
    """One head in the training banner: its kind, scope and how many train instances carry a value."""
    labels = _in_scope_labels(train_ds, spec)
    if spec.regression:
        crop = f", crop {spec.crop}" + (f" < {spec.min_visible:g}" if spec.crop == "ignore" else "") if spec.crop else ""
        kind = f"regression{', log' if spec.log else ''}{crop}, mean {spec.mean:.4g} std {spec.std:.4g}"
    else:
        pairs = [f"{spec.names.get(a, a)}<->{spec.names.get(b, b)}" for a, b in (spec.flip_aware or {}).items() if a < b]
        kind = str(spec.num_classes) + (f", flips {' '.join(pairs)}" if pairs else "")
    scope = ""
    if spec.applies_to is not None:
        scope = (f" on {len(spec.applies_to)} classes" if len(spec.applies_to) > 6
                 else " on {" + ",".join(sorted(names.get(c, str(c)) for c in spec.applies_to)) + "}")
    return f"{spec.name}({kind}){scope}: {len(_valid_labels(spec, labels))}/{len(labels)} tagged"


def _head_record(spec, class_names: dict) -> dict:
    """How one attribute head learns, as the run records it, in names rather than contiguous ids."""
    if spec.regression:
        rec = {"type": "regression", "log": spec.log, "range": list(spec.value_range) if spec.value_range else None,
               "crop": spec.crop, "min_visible": spec.min_visible if spec.crop == "ignore" else None,
               "bins": list(spec.bins) if spec.bins else None,
               "mean": round(float(spec.mean), 6), "std": round(float(spec.std), 6)}
    else:
        rec = {"type": "categorical", "categories": [spec.names.get(i, str(i)) for i in range(spec.num_classes)],
               "flip_aware": {spec.names.get(a, a): spec.names.get(b, b) for a, b in spec.flip_aware.items() if a < b}
               if spec.flip_aware else None}
    if spec.applies_to is not None:
        rec["applies_to"] = sorted(class_names.get(c, str(c)) for c in spec.applies_to)
    return {k: v for k, v in rec.items() if v is not None}


def _aux_metric(spec) -> str:
    """The matched-query metric of a head: ``aux_acc`` (accuracy), or ``aux_mae`` (mean absolute error, real units)."""
    return "aux_mae" if spec.regression else "aux_acc"


def _adopt_checkpoint_aux(ds, ckpt: dict, chosen=None) -> None:
    """Keep a post-trained checkpoint's attribute heads as they were trained: its standardization of the regression
    values, its flip-aware swaps and scopes, over the dataset's vocabularies (which must be the same). ``chosen``: the heads
    the run asks for (None: all of the checkpoint's); one that the checkpoint has not is new."""
    saved = {s.name: s for s in aux_specs_from_meta(ckpt.get("aux_heads")) if chosen is None or s.name in chosen}
    missing = set(saved) - {s.name for s in ds.aux_specs}
    if missing:  # the post-trained checkpoint would silently lose them
        raise ValueError(f"the dataset does not define the checkpoint's attribute heads {sorted(missing)}")
    for s in ds.aux_specs:
        if s.name not in saved:
            continue
        ck = saved[s.name]
        if not s.regression and s.names != ck.names:
            raise ValueError(f"attribute {s.name!r}: the dataset's categories {s.names} differ from the checkpoint's {ck.names}")
        s.mean, s.std, s.value_range, s.flip_aware = ck.mean, ck.std, ck.value_range, ck.flip_aware
        s.log, s.applies_to = ck.log, ck.applies_to
        s.bins = s.bins or ck.bins  # reporting only: the run config's when it sets them


@torch.no_grad()
def _extra_negatives(model, out: dict, indices, extras: dict | None, conf: float, score: str = "quality") -> torch.Tensor:
    """``(B, Q)`` bool: the queries no target matched that score at least ``conf`` (by ``score``, as inference scores
    them), in a fully annotated photo and outside its ignore regions: the false detections and duplicates that make false links at
    inference, negatives of the matching loss."""
    cls, masks, quality = out["class_queries_logits"], out.get("masks_queries_logits"), out.get("quality_logits")
    unmatched = torch.ones(cls.shape[:2], dtype=torch.bool, device=cls.device)
    for b, (src, _) in enumerate(indices):
        unmatched[b, src.to(cls.device)] = False
    scores = torch.stack([query_scores(cls[b], None if masks is None else masks[b], None if quality is None else quality[b],
                                       score=score, iou_aware=is_iou_aware(model))[0] for b in range(cls.shape[0])])
    if extras is not None:
        shapes = out["pred_boxes"] if masks is None else masks
        unmatched &= model.eomt.criterion.negative_weights(shapes, extras["ignore"], extras["neg_weight"]) >= 1.0
    return unmatched & (scores >= conf)


# ---------------------------------------------------------------------------------------------------------------------
# Validation of a run
# ---------------------------------------------------------------------------------------------------------------------


def build_val_parts(*, val_images, val_json, imgsz: int, aug_cfg, aux, is_detect: bool = False,
                    sets: SubjectSetConfig | None = None, fixed=None, rect: bool = False,
                    patch_size: int = PATCH_SIZE, video: VideoConfig | None = None) -> dict:
    """The validation data of a run: ``photos`` (the val images one by one, COCO mAP), with their annotations for the
    matched-query attribute metrics when there are heads, and, for a multi-view post-training (``sets``), ``sets``: fixed
    sets of the val photos of each subject, unaugmented (``fixed`` file names, else drawn with seed 0; ``rect``: each
    photo in its own shape, for a model of rectangular inputs), and, for a training on ``video``, ``clips``: fixed clips made
    of ``video.val_clips`` of the photos. ``aux`` is the ``(specs, id maps)`` the attribute labels
    are read with."""
    parts: dict = {}
    if not (val_images and val_json):
        return parts
    parts["photos"] = CocoValImages(val_images, val_json, imgsz=imgsz, shared_aux=aux,
                                    targets=("boxes" if is_detect else "masks") if aux[0] else None)
    if sets is not None:
        parts["sets"] = CocoSubjectSets(val_images, val_json, imgsz=imgsz, aug=aug_cfg, seed=0, augment=False,
                                        sets={**dataclasses.asdict(sets), "p_single": 0.0, "p_hard": 0.0, "p_random": 0.0},
                                        shared_aux=aux, fixed=fixed, rect=rect, patch_size=patch_size, boxes=is_detect)
    if video is not None and video.val_clips:
        parts["clips"] = CocoClips(val_images, val_json, imgsz=imgsz, video=video, boxes=is_detect, aug=aug_cfg, seed=0,
                                   augment=False, limit=video.val_clips, shared_aux=aux, rect=rect, patch_size=patch_size)
    return parts


def val_metric_keys(parts: dict, specs, *, is_detect: bool = False, link_group_by=None, group_by=None) -> list[str]:
    """The keys :func:`validate_parts` returns for ``parts`` (the ``metrics.csv`` validation columns, without ``val/``)."""
    keys: list[str] = []
    if "photos" in parts:
        ds = parts["photos"]
        keys += [] if is_detect else [f"segm/{k}" for k in _SEGM_KEYS]
        keys += [f"bbox/{k}" for k in _SEGM_KEYS]
        units = ("photo", "subject") if photo_subjects(ds) else ("photo",)
        keys += [f"{unit}/{k}" for unit in units for k in _PHOTO_KEYS]
        if ds.targets:
            keys += [n for s in specs for n in attr_metric_names(s)]
        for f, values in group_values(ds.coco, ds.ids, group_by).items():
            keys += [f"{f}={v}/{t}/mAP" for v in values for t in (("bbox",) if is_detect else ("segm", "bbox"))]
    if "sets" in parts:
        keys += set_metric_keys("sets", specs, gated=bool(link_group_by), groups=set_group_values(parts["sets"], group_by),
                                boxed=is_detect)
    if "clips" in parts:
        keys += clip_metric_keys()
    return keys


def fitted_conf(metrics: Mapping, best_key: str | None = None) -> float | None:
    """What ``inference.conf_thres: auto`` stands for, from the ``metrics`` of a validation: the ``presence`` of the best F1
    of what each subject has when that chooses the best epoch (``best_key``), else of what each photo has."""
    conf = metrics.get("subject/conf" if (best_key or "").startswith("subject/") else "photo/conf", math.nan)
    return round(conf, 4) if math.isfinite(conf) else None


def _check_best_key(key: str, keys: list[str]) -> None:
    """Raise unless ``val.best_key`` is one of ``keys``, the metrics of the run's validation (none: no validation data)."""
    if keys and key not in keys:
        why = ("no subject has two val photos: `subject_id`" if key.startswith("subject/") and "subject/f1" not in keys else
               f"the nearest: {', '.join(difflib.get_close_matches(key, keys, 3, 0.0))}")
        raise ValueError(f"val.best_key {key!r}: not a validation metric of this run ({why})")


def _best_so_far(last: dict, best_path: Path, key: str) -> float:
    """The best ``key`` (``val.best_key``) of a run that goes on, which no worse epoch may overwrite: what its ``last.pt``
    and its ``best.pt`` record (this one may be newer: written after it, before a crash). When another metric chose them,
    what the epoch of ``best.pt`` scored by this one."""
    found = [last] + ([load_raw(best_path)] if best_path.is_file() else [])
    if all(c.get("best_key") in (None, key) for c in found):
        return max(float(c.get("best_metric", "-inf")) for c in found)
    score = float((found[-1].get("metrics") or {}).get(f"val/{key}", "nan"))
    return score if len(found) > 1 and math.isfinite(score) else float("-inf")


def _fmt(x, nd: int = 3) -> str:
    return "-" if x is None or x != x else f"{x:.{nd}f}"


def validate_parts(model, parts: dict, *, device, batch: int = 4, workers: int = 4, conf_thres: float = 0.0,
                   max_det: int = 100, amp: bool = True, verbose: bool = True, is_detect: bool = False,
                   aux_iou_gate: float = 0.5, aux_class_gate: bool = True, link_group_by=None, link_conf: float = 0.3,
                   link_score: str = "quality", thres: float | None = None, group_by=None,
                   tag: str = "[val]") -> tuple[dict, dict | None]:
    """Validate ``model`` on the ``parts`` of :func:`build_val_parts` as the trainer does at the end of an epoch:
    ``(metrics, per-class attribute counts)``, the metrics keyed as in ``metrics.csv`` without ``val/``
    (:func:`val_metric_keys`). The model is run as given (the trainer sets its masked-attention regime). ``thres`` is
    the stored link threshold the links are also scored at; ``link_group_by``, ``link_conf``, ``link_score`` and
    ``group_by`` as in
    :func:`~eomt.engine.validate.evaluate_sets`. On several GPUs every process runs its share and the main process gets
    the metrics."""
    main = is_main()
    metrics: dict = {}
    aux_pc = None
    if "photos" in parts:
        photos = parts["photos"]
        matched = MatchedAttributes(model, photos.aux_specs, iou_gate=aux_iou_gate,
                                    class_gate=aux_class_gate, imgsz=photos.imgsz) if photos.targets else None
        metrics.update(evaluate(model, photos, device=device, batch_size=batch, num_workers=workers, conf_thres=conf_thres,
                                max_det=max_det, amp=amp, verbose=verbose and main, group_by=group_by, matched=matched))
        if main:
            t = "bbox" if is_detect else "segm"
            LOG.info(f"{tag} {t} mAP {metrics.get(f'{t}/mAP', 0):.4f} mAP50 {metrics.get(f'{t}/mAP50', 0):.4f}"
                  + ("" if is_detect else f" bbox mAP {metrics.get('bbox/mAP', 0):.4f}")
                  + f"; what each photo has: F1 {metrics.get('photo/f1', 0):.4f} at presence "
                    f"{_fmt(metrics.get('photo/conf'), 2)}"
                  + (f"; each subject, photo by photo: F1 {metrics['subject/f1']:.4f} at {_fmt(metrics['subject/conf'], 2)}"
                     if "subject/f1" in metrics else ""))
        if matched is not None:  # held-out matched-query accuracy per head
            val_aux, aux_pc = matched.result()
            metrics.update(val_aux)
            if main:
                LOG.info(f"{tag} val aux: " + "  ".join(
                    f"{k.split('/', 1)[1]} {k.split('/', 1)[0][4:]}={v:.3f}" for k, v in val_aux.items()
                    if k.startswith(("aux_acc/", "aux_mae/")) and "@" not in k))
    if "sets" in parts:
        metrics.update(evaluate_sets(model, parts["sets"], device=device, num_workers=workers, amp=amp,
                                     verbose=verbose and main, link_group_by=link_group_by, link_conf=link_conf,
                                     link_score=link_score, thres=thres, group_by=group_by))
        if main:
            g = "_gated" if link_group_by else ""
            m, t = lambda k: metrics.get(f"sets/{k}", float("nan")), "bbox" if is_detect else "segm"  # noqa: E731
            LOG.info(f"{tag} val sets: {t} mAP {_fmt(m(f'{t}/mAP_alone'), 4)} alone -> {_fmt(m(f'{t}/mAP_set'), 4)} with "
                  f"the set (linked instances {_fmt(m(f'{t}/mAP_linked_alone'), 4)} -> {_fmt(m(f'{t}/mAP_linked_set'), 4)});"
                  f" what each set has: F1 {_fmt(m('subject/f1_alone'), 4)} -> {_fmt(m('subject/f1_set'), 4)};"
                  f" links F1 {_fmt(m(f'match{g}/f1'))} at {_fmt(m(f'match{g}/thres'), 2)} (re-ID of the photos alone "
                  f"{_fmt(m(f'reid{g}/f1'))}), at the stored threshold {_fmt(m('match/f1_stored'))}; identities per "
                  f"subject (B-cubed F1) {_fmt(m('match/cluster_f1'))}")
    if "clips" in parts:  # with the settings inference runs with: what a tracker shows
        metrics.update(evaluate_clips(model, parts["clips"], device=device, num_workers=workers, amp=amp, conf_thres=link_conf,
                                      score=link_score, max_det=max_det, verbose=verbose and main))
        if main:
            LOG.info(f"{tag} val clips, each frame alone -> after the one before: " + "; ".join(
                f"{what} {_fmt(metrics[f'clips/{k}_alone'])} -> {_fmt(metrics[f'clips/{k}'])}" for k, what in (
                    ("idf1", "IDF1"), ("f1", "F1"), ("kept", "identities kept"), ("new", "new objects found at once"),
                    ("flicker", "flicker"))))
    return metrics, aux_pc


# ---------------------------------------------------------------------------------------------------------------------
# Run bookkeeping
# ---------------------------------------------------------------------------------------------------------------------


def _sha256(path) -> str | None:
    p = Path(path) if path else None
    if p is None or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _same_categories(a, b, what: str) -> None:
    """Raise unless datasets ``a`` and ``b`` name the same primary classes in the same order."""
    na = a.names if isinstance(a.names, dict) else dict(enumerate(a.names))
    nb = b.names if isinstance(b.names, dict) else dict(enumerate(b.names))
    if na != nb or a.cat2contig != b.cat2contig:
        raise ValueError(f"{what}: the categories differ from the train data's ({nb} vs {na})")


class _CsvLogger:
    """Per-epoch metrics in ``<run_dir>/metrics.csv``, with fixed columns (a value an epoch lacks is ``nan``). A resumed
    run keeps the prior rows, rewritten under the new header when the columns changed."""

    def __init__(self, path: Path, fields: list[str]):
        self.path = path
        self.fields = fields
        self.epochs: set[int] | None = None  # those of a run that goes on in its own folder
        if not path.exists() or path.stat().st_size == 0:
            with path.open("w", newline="") as f:
                csv.writer(f).writerow(fields)
            return
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            old, rows = reader.fieldnames or [], list(reader)
        self.epochs = {int(r["epoch"]) for r in rows if (r.get("epoch") or "").isdigit()}
        if old != fields:
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(fields)
                w.writerows([[r.get(k) if r.get(k) not in (None, "") else float("nan") for k in fields] for r in rows])

    def lacks(self, epoch: int) -> bool:
        """Whether the file was there before and has no row of ``epoch``: the run was cut short before its end."""
        return self.epochs is not None and epoch not in self.epochs

    def append(self, row: dict):
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(k, float("nan")) for k in self.fields])


def _clip_parts(micro: tuple, frames: int, chunk: int) -> list[tuple]:
    """A micro-batch of clips of ``frames`` photos in a row as one for each ``chunk`` of their frames, in order."""
    pixels, geom, classes, aux, set_ids, inst_ids, extras = micro
    out = []
    for first in range(0, frames, chunk):
        at = [c + t for c in range(0, len(pixels), frames) for t in range(first, first + chunk)]

        def of(x):
            return x[at] if torch.is_tensor(x) else None if x is None else [x[i] for i in at]

        out.append((pixels[at], of(geom), of(classes), {k: of(v) for k, v in aux.items()}, set_ids, of(inst_ids),
                    None if extras is None else {k: of(v) for k, v in extras.items()}))
    return out


class _Forward(torch.nn.Module):
    """``fn(model, *args)`` as a module's forward, so that DistributedDataParallel sees every parameter a training step
    uses: the attribute, matcher and attention losses run on the model's outputs, outside ``model.forward``."""

    def __init__(self, model, fn):
        super().__init__()
        self.model, self.fn = model, fn

    def forward(self, *args):
        return self.fn(self.model, *args)


class _Logger:
    """Optional TensorBoard / Weights & Biases scalar logger."""

    def __init__(self, kind: str, logdir: Path, run_name: str):
        self.kind = kind
        self.writer = None
        if kind == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(logdir))
        elif kind == "wandb":
            import wandb

            self.writer = wandb
            wandb.init(project="attr-eomt", name=run_name, dir=str(logdir))
        elif kind != "none":
            raise ValueError(f"logger {kind!r}: 'none', 'tensorboard' or 'wandb'")

    def log(self, scalars: dict, step: int):
        if self.kind == "tensorboard":
            for k, v in scalars.items():
                self.writer.add_scalar(k, v, step)
        elif self.kind == "wandb":
            self.writer.log(scalars, step=step)

    def close(self):
        if self.kind == "tensorboard":
            self.writer.close()
        elif self.kind == "wandb":
            self.writer.finish()


#: Micro-steps between two refreshes of the progress bar (each reads the loss off the GPU, a synchronisation).
LOG_EVERY = 10


@contextlib.contextmanager
def _inference_numerics():
    """PyTorch's default numerics (no TF32 matmuls, no cuDNN autotuning), which training turns on for speed: validated
    in them, the trainer's metrics are exactly those a standalone validation, or the deployed model, reproduces."""
    b = torch.backends
    saved = (b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32, b.cudnn.benchmark)
    b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32, b.cudnn.benchmark = False, True, False
    try:
        yield
    finally:
        b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32, b.cudnn.benchmark = saved


# ---------------------------------------------------------------------------------------------------------------------
# train()
# ---------------------------------------------------------------------------------------------------------------------


def _save_epoch_set(save_epochs, epochs: int) -> set[int]:
    """``train(save_epochs=...)`` as the epochs (numbered from 0) whose weights are kept: ``k`` -> every ``k``-th."""
    if save_epochs is None:
        return set()
    if isinstance(save_epochs, int) and not isinstance(save_epochs, bool):
        if save_epochs < 1:
            raise ValueError(f"save_epochs={save_epochs}: every k-th epoch needs k >= 1")
        return {e for e in range(epochs) if (e + 1) % save_epochs == 0}
    if isinstance(save_epochs, (str, bytes, Mapping)) or not all(
            isinstance(e, int) and not isinstance(e, bool) for e in save_epochs):
        raise TypeError(f"save_epochs: a list of epochs (from 0) or k (every k-th epoch), got {save_epochs!r}")
    out = set(save_epochs)
    bad = sorted(e for e in out if not 0 <= e < epochs)
    if bad:
        raise ValueError(f"save_epochs: {bad} outside the run's epochs 0-{epochs - 1} (numbered from 0)")
    return out


def _balance(ds, balance: float) -> tuple[list[float], dict[str, float]]:
    """How often each photo of ``ds`` is seen against one of common classes only, as its rarest class asks for (repeat
    factor sampling, LVIS), and that factor for each class it makes more frequent."""
    held = [{a["category_id"] for a in ds.coco.imgToAnns.get(i, []) if not a["iscrowd"]} for i in ds.ids]
    photos = Counter(c for classes in held for c in classes)
    factor = {c: max(1.0, math.sqrt(balance * len(held) / n)) for c, n in photos.items()}
    rare = {ds.names[ds.cat2contig[c]]: f for c, f in sorted(factor.items(), key=lambda x: -x[1]) if f > 1}
    return [max((factor[c] for c in classes), default=1.0) for classes in held], rare


def _check_sizes(patch: int, imgsz: int, val_imgsz: int | None, imgsz_mix: dict | None) -> None:
    """Raise unless every input size of a run is a whole number of patches."""
    sizes = [("imgsz", imgsz), *([("val.imgsz", val_imgsz)] if val_imgsz else []), *(("imgsz_mix", s) for s in imgsz_mix or ())]
    for name, size in sizes:
        if size % patch:
            low = size // patch * patch
            raise ValueError(f"{name} {size}: not divisible by {patch}, the patch size (model.patch_size); near it: "
                             f"{f'{low} or ' if low else ''}{low + patch}")


def _groups(mv, vid) -> dict[str, float] | None:
    """The LR multipliers of the parameter groups a post-training trains (``trainable``); None: the whole model trains."""
    return mv.groups() if mv is not None else vid.groups() if vid is not None else None


def _check_freeze_blocks(n: int | None, size: str, groups: bool) -> None:
    """Raise unless a model of ``size`` can train with its first ``n`` blocks frozen (``optim.freeze_blocks``)."""
    below = EOMT_CONFIGS[size].num_hidden_layers - EOMT_CONFIGS[size].num_blocks
    if n and (groups or not 0 < n <= below):
        raise ValueError(f"optim.freeze_blocks={n}: 1 to {below} (the blocks below the queries), and not with multiview or "
                         "video.trainable (their groups choose what trains)")


def _check_group_by(group_by, photos) -> None:
    """Raise when none of the validation ``photos`` has a field of ``val.group_by``."""
    absent = [f for f, values in group_values(photos.coco, photos.ids, group_by).items() if not values]
    if absent:
        raise ValueError(f"val.group_by: no validation photo has the field(s) {absent}")


def _rect(rect: bool | None, family: str, train_transform, src: dict | None = None) -> bool:
    """``rect`` as the run uses it. Not given: as the checkpoint it starts from (``src``) was trained, or, a new model,
    on wherever a training can take each photo in its own shape."""
    can = train_transform is None
    if rect and not can:
        raise ValueError("rect: with the built-in augmentation only (a train_transform of your own takes square inputs)")
    if rect is None:
        rect = True if src is None else src.get("rect")
    return bool(rect) and can


#: The on / off keywords of :func:`train` (with ``rect``, which may be left out).
_SWITCHES = ("amp", "keep_empty", "compile", "recompute_masks")


#: What a run trains on (``train(mode=...)``).
MODES = ("photos", "video")


def _video(mode, video, multiview, train_transform, start) -> VideoConfig | None:
    """The settings of a training on video, or None: a training on photos."""
    if mode not in MODES:
        raise ValueError(f"mode={mode!r}: one of {', '.join(MODES)}")
    if mode == "photos":
        if video is not None:
            raise ValueError("a `video` section needs mode='video' (train: {mode: video} in a run config)")
        return None
    if multiview is not None:
        raise ValueError("mode='video' and multiview are two trainings: one, then the other")
    if train_transform is not None:
        raise ValueError("mode='video' uses the built-in augmentation: train_transform is not supported")
    if not start:
        raise ValueError("mode='video' goes on from a model of photos: pass init_weights (or resume), as "
                         "EoMT('best.pt').train(data, mode='video') does")
    return _section(VideoConfig, video, "video")


def _settings(*, model, optim, aux, val, multiview, mode, video, aug, attributes, imgsz, imgsz_mix, rect, family,
              train_transform, epochs, inference, resume, init_weights, pretrained, save_epochs, balance, val_json, switches):
    """The settings sections of a run, checked: an unknown key, a bad value or a conflict stops the run before anything
    is loaded (:func:`train` and :func:`check_train` alike). ``switches``: its on / off keywords."""
    for name, value in {**switches, "rect": False if rect is None else rect}.items():
        if value not in (True, False):  # the text "no" would be on
            raise ValueError(f"{name}={value!r}: true or false")
    if imgsz_mix and not (isinstance(imgsz_mix, Mapping) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for item in imgsz_mix.items() for v in item)):
        raise ValueError(f"imgsz_mix={imgsz_mix!r}: a mapping {{input size: share of the batches}}, such as {{966: 0.33}}")
    if isinstance(balance, bool) or not isinstance(balance, (int, float)):
        raise ValueError(f"balance={balance!r}: a share of the photos, 0 (off) to 1")
    if attributes:
        check_behaviors(attributes if isinstance(attributes, Mapping) else dict.fromkeys(attributes))  # a list of names
    mcfg, ocfg = _section(ModelConfig, model, "model"), _section(OptimConfig, optim, "optim")
    acfg, vcfg = _section(AuxConfig, aux, "aux"), _section(ValConfig, val, "val")
    mv = None if multiview is None else _section(MultiviewConfig, multiview, "multiview")
    vid = _video(mode, video, multiview, train_transform, resume or init_weights)
    aug_cfg = AugConfig.resolve(aug)
    if mcfg.patch_size or not (resume or init_weights):  # else the start checkpoint's, checked with it
        _check_sizes(mcfg.patch_size or PATCH_SIZE, imgsz or DEFAULT_IMAGE_SIZE, vcfg.imgsz, imgsz_mix)
    if imgsz_mix:
        if any(s <= 0 or not 0 < p < 1 for s, p in imgsz_mix.items()) or sum(imgsz_mix.values()) >= 1:
            raise ValueError(f"imgsz_mix={imgsz_mix}: {{input size: share of the batches}}, the shares summing to less "
                             "than 1 (the rest trains at imgsz)")
        if train_transform is not None:
            raise ValueError("imgsz_mix: with the built-in augmentation only")
    _rect(rect, family, train_transform)
    if aug_cfg.ignore_px and (train_transform is not None or mv is not None):
        raise ValueError("aug.ignore_px: photo by photo, with the built-in augmentation, only")
    if inference and set(inference) - set(INFERENCE_DEFAULTS):
        raise ValueError(f"inference: unknown keys {sorted(set(inference) - set(INFERENCE_DEFAULTS))} "
                         f"(allowed: {', '.join(INFERENCE_DEFAULTS)})")
    inference = inference or {}
    if inference.get("score") is not None:
        check_score(inference["score"])
    conf = inference.get("conf_thres")
    if conf == AUTO:
        if inference.get("score") != "presence" or not val_json:
            raise ValueError("inference.conf_thres: auto is the `presence` that lists what the validation photos have best: "
                             "it needs `score: presence` and validation data")
    elif conf is not None and (isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1):
        raise ValueError(f"inference.conf_thres={conf!r}: a number from 0 to 1, or auto")
    if resume and init_weights:
        raise ValueError("pass either resume (continue a run) or init_weights (warm-start a new run), not both")
    check_pretrained(pretrained)
    if not 0 <= balance <= 1 or (balance and mv is not None):
        raise ValueError(f"balance={balance}: a share of the photos, 0 (off) to 1, for a training photo by photo (the sets "
                         "of a multi-view post-training are not balanced)")
    if epochs < 1:
        raise ValueError(f"epochs={epochs}: a run needs at least one")
    return mcfg, ocfg, acfg, vcfg, mv, vid, aug_cfg, _save_epoch_set(save_epochs, epochs)


def _trained_family(a: Mapping) -> str:
    """The family a run of :func:`train` with these keywords trains: its start checkpoint's (one of masks starts a model of
    boxes too), or the one asked for when it has none (or one on the Hub, not read here)."""
    start = a["resume"] or a["init_weights"]
    if not start or is_hf_ref(start):
        return a["family"]
    task = load_raw(resolve_checkpoint(start, prefer="last" if a["resume"] else "best"), mmap=True).get("task")
    boxes = a["family"] == "detect" and not a["resume"] and a["multiview"] is None and a["mode"] == "photos"
    return "detect" if boxes or task == "detect" else "instance"


def check_train(**kw) -> dict:
    """Check a :func:`train` run without training it, in seconds and without a GPU: its keywords, every settings
    section as :func:`train` checks it (unknown keys, bad values, conflicts), the files it reads (the data, the
    checkpoint it starts from, the fixed validation sets; a Hub checkpoint is not downloaded), and that the validation
    data has what ``val.best_key`` and ``val.group_by`` ask for. The training data is not read: an attribute that it lacks
    is found by :func:`train`, before it trains. Raises on the first problem, else returns the run's settings as
    :func:`train` would record them (``args.yaml``) before the data: ``size``, ``family``, ``imgsz`` and ``rect`` (None:
    the start checkpoint's), ``epochs``, ``save_epochs``, the start (a checkpoint, or a new model's ``pretrained``) and
    each section."""
    params = inspect.signature(train).parameters
    unknown = sorted(set(kw) - set(params))
    if unknown:
        raise TypeError(f"train() has no keyword(s) {unknown}")
    missing = sorted(k for k, p in params.items() if p.default is inspect.Parameter.empty and k not in kw)
    if missing:
        raise TypeError(f"train() needs {missing}")
    a = {k: p.default for k, p in params.items() if p.default is not inspect.Parameter.empty} | kw
    mcfg, ocfg, acfg, vcfg, mv, vid, aug_cfg, keep_epochs = _settings(
        **{k: a[k] for k in inspect.signature(_settings).parameters if k != "switches"},
        switches={k: a[k] for k in _SWITCHES})
    if mv is not None and not (a["init_weights"] or a["resume"]):
        raise ValueError("multiview post-trains a checkpoint: pass init_weights (or resume)")
    if not (a["init_weights"] or a["resume"]) and a["family"] != "detect":
        # a new model's architecture is the model section's: its detail branch can be checked now
        check_detail_branch(mcfg.detail_branch(mcfg.fpn_scales, mcfg.num_upscale_blocks),
                            fpn_scales=mcfg.fpn_scales, num_upscale_blocks=mcfg.num_upscale_blocks)
    if mv is not None and a["train_transform"] is not None:
        raise ValueError("multiview uses the built-in augmentation: train_transform is not supported")
    for key, want_dir in (("train_images", True), ("train_json", False), ("val_images", True), ("val_json", False)):
        p = a[key]
        if p is not None and not (Path(p).is_dir() if want_dir else Path(p).is_file()):
            raise FileNotFoundError(f"{key}: no {'folder' if want_dir else 'file'} {p}")
    if mv is not None and mv.val_sets and not Path(mv.val_sets).is_file():
        raise FileNotFoundError(f"multiview.val_sets: no file {mv.val_sets}")
    if (vcfg.best_key or vcfg.group_by) and a["val_images"] and a["val_json"]:
        photos = CocoValImages(a["val_images"], a["val_json"], shared_aux=([], {}))
        _check_group_by(vcfg.group_by, photos)
        # (an attribute head's metric needs the train data's heads: train() checks it)
        if vcfg.best_key and not re.search(r"(^|/)aux_", vcfg.best_key):
            boxed = _trained_family(a) == "detect"
            keys = val_metric_keys({"photos": photos}, (), is_detect=boxed, group_by=vcfg.group_by)
            if mv is not None:
                keys += set_metric_keys("sets", (), gated=bool(mv.gate), boxed=boxed,
                                        groups=group_values(photos.coco, photos.ids, vcfg.group_by))
            keys += clip_metric_keys() if vid is not None and vid.val_clips else []
            _check_best_key(vcfg.best_key, keys)
    start, size = None, a["size"]
    for key, prefer in (("resume", "last"), ("init_weights", "best")):
        if a[key] and not is_hf_ref(a[key]):
            start = str(resolve_checkpoint(a[key], prefer=prefer))  # FileNotFoundError when it is not there
            if not (a["imgsz_mix"] or a["imgsz"] or vcfg.imgsz or mcfg.patch_size or ocfg.freeze_blocks):
                continue  # all of it as the checkpoint has it
            ck = load_raw(start, mmap=True)
            own, size = key == "resume" or mv is not None, ck.get("size", size)
            _check_sizes(int((None if own or vid is not None else mcfg.patch_size) or ck.get("patch_size") or PATCH_SIZE),
                         int((None if own else a["imgsz"]) or ck.get("imgsz") or DEFAULT_IMAGE_SIZE), vcfg.imgsz, a["imgsz_mix"])
        elif a[key]:
            start, size = str(a[key]), None  # on the Hub: its size is not known
    if size:
        _check_freeze_blocks(ocfg.freeze_blocks, size, _groups(mv, vid) is not None)
    # the input size as train() resolves it; None: the start checkpoint's (a resume, a multi-view post-training, or a
    # warm start without one given)
    imgsz = (int(a["imgsz"] or DEFAULT_IMAGE_SIZE) if start is None else
             None if a["resume"] or mv is not None or not a["imgsz"] else int(a["imgsz"]))
    rect = _rect(a["rect"], a["family"], a["train_transform"])
    if a["resume"] or (rect and start is not None and a["rect"] is None):
        rect = None
    return {"size": a["size"], "family": a["family"], "imgsz": imgsz, "imgsz_mix": a["imgsz_mix"], "rect": rect,
            "balance": a["balance"], "epochs": a["epochs"], "save_epochs": sorted(keep_epochs) or None,
            "resume" if a["resume"] else "init_weights": start, "pretrained": a["pretrained"] if start is None else None,
            "model": _record(mcfg), "optim": _record(ocfg), "aux": _record(acfg),
            "aug": aug_cfg.to_dict() if a["train_transform"] is None else "custom train_transform",
            "val": _record(vcfg), "multiview": _record(mv) if mv is not None else None,
            "mode": a["mode"], "video": _record(vid) if vid is not None else None}


def train(
    *,
    train_images: str,
    train_json: str,
    val_images: str | None = None,
    val_json: str | None = None,
    size: str = "l",
    family: str = "instance",
    imgsz: int | None = None,
    imgsz_mix: dict[int, float] | None = None,
    rect: bool | None = None,
    epochs: int = 12,
    batch: int = 4,
    nominal_batch: int = 16,
    device: str = "auto",
    workers: int = 8,
    seed: int | None = None,
    amp: bool = True,
    project: str = "runs/train",
    name: str | None = None,
    resume: str | None = None,
    init_weights: str | None = None,
    pretrained: bool | str = "coco",
    keep_empty: bool = False,
    balance: float = 0.0,
    stop_after_epochs: int | None = None,
    save_epochs: int | list[int] | None = None,
    save_minutes: float | None = 30,
    logger: str = "none",
    model: ModelConfig | dict | None = None,
    optim: OptimConfig | dict | None = None,
    aux: AuxConfig | dict | None = None,
    aug: AugConfig | dict | None = None,
    val: ValConfig | dict | None = None,
    multiview: MultiviewConfig | dict | None = None,
    mode: str = "photos",
    video: VideoConfig | dict | None = None,
    attributes: dict | None = None,
    inference: dict | None = None,
    train_transform=None,
    compile: bool = True,
    recompute_masks: bool = False,
) -> dict:
    """Train an EoMT model on a COCO-format dataset (the module docstring lists the settings sections).

    ``size`` (``"s"``, ``"b"``, ``"l"``) and ``family`` (``"instance"`` masks, ``"detect"`` boxes) define a new model,
    which starts from ``pretrained``: ``"coco"``, EoMT trained on COCO, all but its classes (or a Hub repository or
    folder of another EoMT in Hugging Face's format: :func:`eomt.model.load_pretrained`); ``True``, the DINOv2 backbone,
    the rest random; ``False``, all random. ``init_weights`` warm-starts from a checkpoint instead
    (weights only, a new run from epoch 0); ``resume`` continues a run from its ``last.pt`` exactly (epoch, optimizer,
    schedule, EMA, best, random numbers), from the middle of an epoch too: what it sees next are the photos and
    augmentations it would have seen. The two exclude each other, and both keep their checkpoint's size and family; its
    input size too, but for a warm start with ``imgsz`` (its position embeddings are resized), and a warm start with
    ``family="detect"`` makes a detect model of an instance one (its mask head marks the boxes' maps). ``seed`` fixes the
    initial weights, the order of the photos and each one's augmentation, whatever the number of ``workers``; a resume keeps its
    run's.

    ``mode="video"`` trains a checkpoint (``init_weights``) to follow objects through a video, on clips made of the photos
    (:mod:`eomt.data.clips`; the ``video`` section, :class:`~eomt.data.clips.VideoConfig`): each query starts a frame from
    what it was in the one before (:attr:`~eomt.model.EoMTEncoder.propagate`). ``batch`` then counts clips, of
    ``video.frames`` frames each. As a multi-view post-training, it keeps its checkpoint's architecture, loss weights,
    attribute heads (``attributes`` may leave some out) and ``inference`` settings, and trains mask-free, as the
    checkpoint runs; the model section is not read. The first frame of a clip is a photo as in any training, so the model
    still predicts photos. :meth:`eomt.EoMT.track` runs it.

    ``imgsz_mix`` trains part of the batches at other input sizes, with the same augmentation settings: ``{966: 0.33}``
    makes a third of them 966 px, the rest ``imgsz`` (for a model also run larger, as ``augment=True`` does). Validation
    and the checkpoints keep ``imgsz``. With the built-in augmentation only.
    ``rect`` trains each photo in its own shape, ``imgsz`` along its long side and 9/16, 3/4 or 1 of it along the other
    (:func:`eomt.preprocess.rect_canvas`), not in a padded square: about 30 % fewer patches for 4:3 and 16:9 photos. The
    batches take photos of one shape, and the checkpoint keeps it: its model is validated and predicts so too. The sets of
    a multi-view post-training mix shapes: there each photo goes through the network on its own, and reads the others'
    tokens in the cross-view attention only. Default: on for a new model with the built-in
    augmentation, and as its checkpoint for a warm start or a post-training (one trained on squares keeps them); a resume
    keeps its run's.

    ``epochs`` sets the schedule: the LR decay and the masked-attention annealing span it (12 is the official COCO
    instance recipe); ``stop_after_epochs`` ends the run earlier on the same schedule (truncated A/B runs). ``batch`` is
    the micro-batch per GPU and ``nominal_batch`` the global effective batch, the rest accumulated, so one GPU and
    several follow the same optimizer steps. ``workers`` are data-loader workers per GPU. ``amp`` trains in bf16 where
    the GPU has it (else fp16 with a gradient scaler). ``keep_empty`` keeps the images without annotations as
    negatives. ``balance`` shows the photos of rare classes more often (repeat factor sampling, as LVIS does): a
    class that fewer than this share of the photos hold brings its photos ``sqrt(balance / share)`` times as often as the
    others, in epochs of as many photos (``0``: off; ``0.2``: the classes in less than a fifth of the photos).
    ``train_transform`` replaces the built-in augmentation with your own ``(image, masks) -> (image,
    masks)`` callable. ``logger``: ``"tensorboard"`` or ``"wandb"`` (needs the ``logging`` extra). ``compile``: on a GPU,
    the blocks a step repeats go through ``torch.compile`` (:meth:`~eomt.model.EoMTModel.compile_blocks`; 8-11 % faster
    and 1-2 GiB less on an RTX 5090, the first steps of each input shape slower); the checkpoints are the same.
    ``recompute_masks`` recomputes the masks of every supervised query block in the backward pass instead of keeping
    them: the same gradients with less memory (29.9 -> 22.4 GiB in a multi-view post-training of sets of 4 photos at
    770 px), about 10 % slower.

    The run folder (``project/name``, default ``eomt-<size>``) receives ``args.yaml`` (the resolved run), ``metrics.csv``
    and ``metrics.png``, and ``weights/``: ``last.pt`` (the trainer state, written every ``save_minutes`` within an epoch,
    None: never, and before each validation: a run cut short, by a reboot for example, loses no more than that, and a
    resume starts by a validation that was cut short), ``best.pt`` (the EMA weights, mask-free, of the best validation on
    ``val.best_key``; only once the masked-attention annealing is over, so it runs as predict runs it) and, once the
    schedule is complete, ``final.pt`` (the last epoch's EMA weights, mask-free, LoRA merged: the checkpoint to deploy
    when the last epoch, not the best validation, is the rule). ``save_epochs``
    also keeps the EMA weights of chosen epochs, as ``best.pt`` is stored, in ``weights/epoch<N>.pt``: a list of epochs
    (numbered from 0, as ``metrics.csv`` and the log number them) or ``k``, every ``k``-th epoch (``k - 1``,
    ``2k - 1``, ...), so that models can be compared on a test the validation does not stand for. Every checkpoint
    records its epoch, metrics row and the resolved run, with the warm-start weights and the data files and their
    SHA-256 (``run_config.provenance``), and how its weights were chosen (``selection``: ``best``, ``last`` or
    ``epoch``), what they are (``weights``: ``ema`` or ``raw``) and the EMA's memory then (``ema_memory``, in optimizer
    steps). :func:`check_train` checks the same settings without training.
    """
    gpus = gpu_ids(device)
    if len(gpus) > 1 and not dist.is_initialized():  # one process per GPU, each running this function on its own
        return launch(train, gpus, {k: v for k, v in locals().items() if k != "gpus"})
    mcfg, ocfg, acfg, vcfg, mv, vid, aug_cfg, keep_epochs = _settings(
        model=model, optim=optim, aux=aux, val=val, multiview=multiview, mode=mode, video=video, aug=aug,
        attributes=attributes, imgsz=imgsz, imgsz_mix=imgsz_mix, rect=rect, family=family,
        train_transform=train_transform, epochs=epochs, inference=inference, resume=resume,
        init_weights=init_weights, pretrained=pretrained, save_epochs=save_epochs, balance=balance, val_json=val_json,
        switches=dict(zip(_SWITCHES, (amp, keep_empty, compile, recompute_masks))))
    world, main = world_size(), is_main()
    if seed is not None:
        _seed_everything(seed + rank())  # DDP copies process 0's initial weights to the others
    elif world > 1:
        torch.seed()  # torch's default seed is the same in every process: draw distinct augmentations
    dev = resolve_device(device)
    numerics = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    if dev.type == "cuda":  # TF32 matmuls and the cuDNN autotuner: free speed, the input is a fixed square
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    accum_steps = max(1, round(nominal_batch / (batch * world)))
    eff_batch = batch * accum_steps * world
    LOG.info(f"[batch] micro={batch} x accum={accum_steps}" + (f" x {world} GPUs" if world > 1 else "")
          + f" -> effective {eff_batch}")

    # --- the checkpoint the run starts from: its size, family and input size, and (resume, multi-view) architecture
    resume_ckpt = init_ckpt = resume_path = init_path = None
    if resume:
        resume_path = resolve_checkpoint(resume, prefer="last")
        resume_ckpt = migrate_checkpoint(load_raw(resume_path))
        if "optimizer" not in resume_ckpt:
            raise ValueError("resume continues a run from its last.pt (it holds the trainer state); to fine-tune from a "
                             "best.pt pass it as init_weights")
    if init_weights:
        init_path = resolve_checkpoint(init_weights, prefer="best")
        init_ckpt = migrate_checkpoint(load_raw(init_path))
    src = resume_ckpt if resume_ckpt is not None else init_ckpt
    if resume_ckpt is not None and bool(resume_ckpt.get("propagate")) != (vid is not None):
        raise ValueError(f"{resume_path} is of a training on {'video' if vid is None else 'photos'}: resume it with "
                         f"mode={'video' if vid is None else 'photos'!r}")
    keeps = mv is not None or vid is not None  # a post-training: the checkpoint as it is, with what it adds
    if src is not None:
        # a warm start trains at the imgsz given (its position embeddings resized); a resume or a multi-view
        # post-training, and a warm start without one, at its checkpoint's
        # (and as a detect model when asked to, from the masks of an instance one)
        to_boxes = family == "detect" and src["task"] == "instance" and not resume and not keeps
        size, family, given = src["size"], "detect" if to_boxes else src["task"], imgsz
        imgsz = int(src["imgsz"]) if resume or multiview is not None or not imgsz else int(imgsz)
        LOG.info(f"[{'resume' if resume else 'init'}] {resume_path or init_path} (size={size}, family={family}, "
              f"imgsz={imgsz})" + ("" if resume else ": weights only, a new run from epoch 0"))
        if main and given and int(given) != imgsz:
            LOG.info(f"[{'resume' if resume else 'multiview'}] imgsz={given} is not read: "
                     f"{'a resume' if resume else 'a post-training'} keeps its checkpoint's, {imgsz}")
    imgsz = int(imgsz or DEFAULT_IMAGE_SIZE)
    patch_size = int((src or {}).get("patch_size") or PATCH_SIZE)
    if not resume and not keeps and mcfg.patch_size:  # a new model, or a warm start with another
        patch_size = mcfg.patch_size
    _check_sizes(patch_size, imgsz, vcfg.imgsz, imgsz_mix)
    is_detect = family == "detect"
    rect = bool(resume_ckpt.get("rect")) if resume_ckpt is not None else _rect(rect, family, train_transform, src)
    if name is None and resume_path is not None and Path(resume_path).parent.name == "weights":
        run_dir = Path(resume_path).parent.parent  # a resume continues in the run's own folder
    else:
        run_dir = Path(project) / (name or f"eomt-{size}")
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    # --- architecture: the model section for a new model; a checkpoint's own for a resume or a post-training;
    # a warm start keeps its checkpoint's architecture and takes the loss weights of the model section
    loss_weights = mcfg.loss_weights(family)
    aux_head_arch, fpn_scales, num_upscale_blocks = mcfg.aux_head_arch(), mcfg.fpn_scales, mcfg.num_upscale_blocks
    detail_branch, own_branch = None, False
    box_maps = is_detect and mcfg.box_maps
    if src is not None:
        aux_head_arch = src.get("aux_head_arch") or aux_head_arch
        fpn_scales = src.get("fpn_scales")
        warm = not resume and not keeps  # a warm start: the model section may add an upscale step or the detail branch
        if not (warm and mcfg.num_upscale_blocks is not None):
            num_upscale_blocks = src.get("num_upscale_blocks")
        # the checkpoint's detail branch stays, except on a warm start from one without it (the model section's is
        # added) or with the branch set off (0): a resume and a post-training keep their checkpoint's
        if not warm or (src.get("detail_branch") and mcfg.detail_width):
            detail_branch, own_branch = src.get("detail_branch"), True
        box_maps = is_detect and (mcfg.box_maps if src["task"] == "instance" else bool(src.get("box_maps")))
        own_branch = own_branch or is_detect and not box_maps  # regressed boxes, as up to 3.2.0: no branch
        if resume or keeps:
            loss_weights = normalize_loss_weights(src.get("loss_weights"), family=family)
            if keeps and not resume:
                changed = mv.loss_weights if mv is not None else None
                kept, loss_weights = loss_weights, _post_loss_weights(loss_weights, changed, family)
                own = {k: v for k, v in loss_weights.items() if v != kept[k]}
                unread = ", ".join(f"{k}={kept[k]} (model section: {v})" for k, v in mcfg.loss_weights(family).items()
                                   if v != kept[k] and k not in (changed or {}))
                if main and own:
                    LOG.info(f"[multiview] loss weights of this post-training, over its checkpoint's: {own}")
                if main and unread:
                    LOG.info(f"[{'multiview' if mv is not None else 'video'}] a post-training keeps its checkpoint's loss "
                             f"weights: {unread}. The model section is not read"
                             + ("; multiview.loss_weights changes them" if mv is not None else ""))
    if not own_branch:
        detail_branch = mcfg.detail_branch(fpn_scales, num_upscale_blocks)
    mask_anneal = ocfg.mask_anneal and (not is_detect or box_maps) and not keeps
    if mv is not None:
        if src is None:
            raise ValueError("multiview post-trains a checkpoint: pass init_weights (or resume)")
        if train_transform is not None:
            raise ValueError("multiview uses the built-in augmentation: train_transform is not supported")
    # the predict defaults saved with the weights: a resume keeps its run's, a post-training its checkpoint's
    if inference is None and resume_ckpt is not None:
        inference = (resume_ckpt.get("run_config") or {}).get("inference") or resume_ckpt.get("inference")
    elif inference is None and keeps:
        inference = src.get("inference")
    # a threshold fitted at each validation; until the first one, that of the start (a resume's: its run's last)
    fit_conf = (inference or {}).get("conf_thres") == AUTO
    saved_inference = {k: v for k, v in inference.items() if v is not None} if inference else inference
    if fit_conf:
        start_inference = (src or {}).get("inference") or {}
        saved_inference.pop("conf_thres")
        if start_inference.get("score") == "presence" and start_inference.get("conf_thres") is not None:
            saved_inference["conf_thres"] = start_inference["conf_thres"]
    # the detections whose links are trained against and scored: those inference keeps
    link_conf = float((saved_inference or {}).get("conf_thres", INFERENCE_DEFAULTS["conf_thres"]))
    link_score = check_score((inference or {}).get("score") or INFERENCE_DEFAULTS["score"])

    # --- data
    if train_transform is not None:
        LOG.info("[aug] a custom train_transform: the aug settings are ignored")
    else:
        LOG.info(f"[aug] active: {', '.join(aug_cfg.active())}; LSJ {aug_cfg.min_scale}-{aug_cfg.max_scale}")
    if mv is not None:  # sets of photos of one subject, with the checkpoint's attribute heads
        ck_heads = [h["name"] for h in src.get("aux_heads") or []]
        train_ds = CocoSubjectSets(train_images, train_json, imgsz=imgsz, aug=aug_cfg, sets=mv.sets,
                                   attributes={n: attributes.get(n) for n in ck_heads} if attributes else ck_heads,
                                   rect=rect, patch_size=patch_size, boxes=is_detect)
        _adopt_checkpoint_aux(train_ds, src)
        from ..reid import validate_group_by

        mv.gate = list(validate_group_by(mv.gate, train_ds.aux_specs)) or None
        LOG.info(f"[data] train: {len(train_ds)} sets of up to {mv.sets.max_views} photos, {train_ds.num_subjects} "
              f"subjects; {mv.sets}")
    elif vid is not None:  # clips made of the photos, with the checkpoint's attribute heads
        heads = list(attributes or [h["name"] for h in src.get("aux_heads") or []])
        train_ds = CocoClips(train_images, train_json, imgsz=imgsz, video=vid, boxes=is_detect, aug=aug_cfg,
                             attributes=attributes or heads, keep_empty=bool(keep_empty), rect=rect, patch_size=patch_size)
        _adopt_checkpoint_aux(train_ds, src, heads)
        LOG.info(f"[data] train: a clip of {vid.frames} frames of each of {len(train_ds)} images; {vid}")
        many = [k for k in ("mosaic_prob", "copy_paste_prob", "mixup_prob") if getattr(aug_cfg, k)]
        if many:
            LOG.info(f"[data] aug.{', aug.'.join(many)}: of photos, not of clips (video.paste_prob lays the instances of other "
                     "photos over them)")
    else:
        train_ds = (CocoDetection if is_detect else CocoInstanceSeg)(
            train_images, train_json, imgsz=imgsz, transform=train_transform, aug=aug_cfg,
            attributes=True if attributes is None else attributes, **({"keep_empty": True} if keep_empty else {}),
            **({"rect": True, "patch_size": patch_size} if rect else {}))
        n_neg = sum(1 for i in train_ds.ids if not train_ds.coco.getAnnIds(imgIds=i, iscrowd=False)) if keep_empty else 0
        LOG.info(f"[data] train: {len(train_ds)} images" + (f" (incl. {n_neg} negatives)" if keep_empty else ""))
    if not len(train_ds):
        raise ValueError(f"no training data: {train_json} has no photo" + ("" if keep_empty else " with annotations")
                         + (" of a subject" if mv is not None else ""))
    nc, names, aux_specs = train_ds.num_classes, train_ds.names, train_ds.aux_specs
    LOG.info(f"[data] {nc} classes" + ("; attribute heads: " + "; ".join(_head_banner(s, names, train_ds) for s in aux_specs)
                                    if aux_specs else ""))
    drop_last = len(train_ds) >= batch * world  # a dataset smaller than one batch trains on a partial one
    # the seed of what the run sees (the order of the photos, their augmentations): a resume keeps its run's; without a
    # seed, one of its own
    data_seed = (resume_ckpt or {}).get("data_seed")
    if data_seed is None:
        data_seed = seed if seed is not None else broadcast(random.SystemRandom().randrange(2**31))
    if rect:
        shapes, photos = Counter(tuple(c) for c in train_ds.canvas.tolist()), len(train_ds.canvas)
        patches = sum(n * h * w for (h, w), n in shapes.items()) / (photos * imgsz * imgsz)
        LOG.info("[data] rectangular inputs: " + ", ".join(f"{w} x {h} px {n / photos:.0%}" for (h, w), n in
                                                         shapes.most_common()) + f"; {1 - patches:.0%} fewer patches")
    shares = (1 - sum(imgsz_mix.values()), *imgsz_mix.values()) if imgsz_mix else ()
    if imgsz_mix:  # one view of the data per size, and each batch from one of them
        LOG.info("[data] share of the batches at each size: "
                 + ", ".join(f"{s} px {p:.0%}" for s, p in zip((imgsz, *imgsz_mix), shares)))
    weights, rare = _balance(train_ds, balance) if balance else (None, {})
    if rare:
        LOG.info(f"[data] balance {balance:g}: the photos of {', '.join(f'{n} x{f:.1f}' for n, f in rare.items())}; the "
                 f"others {len(weights) / sum(weights):.2f} times an epoch")
    batches = Batches(len(train_ds), batch, seed=data_seed, drop_last=drop_last, shares=shares, weights=weights,
                      sizes=(imgsz, *imgsz_mix) if imgsz_mix else (),
                      shapes=train_ds.canvas.tolist() if rect and mv is None else None,
                      pixels=train_ds.pixels() if mv is not None else None)
    seen = train_ds if not imgsz_mix else ConcatDataset([train_ds, *(train_ds.at_imgsz(s) for s in imgsz_mix)])
    train_loader = DataLoader(
        Seeded(seen, data_seed), batch_sampler=batches, num_workers=workers,
        generator=torch.Generator().manual_seed(0),  # of its own: the model's random numbers stay apart
        collate_fn=collate_sets if mv is not None else collate_clips if vid is not None else collate_train,
        pin_memory=dev.type == "cuda",
        persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
        timeout=LOADER_TIMEOUT if workers > 0 else 0, worker_init_fn=init_worker,
    )
    val_size = vcfg.imgsz or imgsz
    fixed = CocoSubjectSets.read_sets(mv.val_sets) if mv is not None and mv.val_sets else None
    val_parts = build_val_parts(val_images=val_images, val_json=val_json, imgsz=val_size, aug_cfg=aug_cfg,
                                aux=(aux_specs, train_ds._attr_id_maps), is_detect=is_detect,
                                sets=mv.sets if mv is not None else None, fixed=fixed, rect=rect, patch_size=patch_size,
                                video=vid)
    if "photos" in val_parts:
        LOG.info(f"[data] val: {len(val_parts['photos'])} images" + (f" at {val_size} px" if val_size != imgsz else ""))
        _check_group_by(vcfg.group_by, val_parts["photos"])
    if "sets" in val_parts:
        vs = val_parts["sets"]
        _same_categories(train_ds, vs, "val sets")
        got = f" from {mv.val_sets} ({vs.fixed_report})" if fixed is not None else ""
        LOG.info(f"[data] val sets: {len(vs)} fixed sets of {vs.num_subjects} subjects{got}")
        if main:  # the sets, so that another run or model can be scored on the same ones (multiview.val_sets)
            vs.write_sets(run_dir / "val_sets.json")
    if "clips" in val_parts:
        LOG.info(f"[data] val clips: {len(val_parts['clips'])} fixed clips of {vid.frames} frames, made of the val images")
    unknown = sorted(set(acfg.per_head) - {s.name for s in aux_specs})
    if unknown:
        raise ValueError(f"aux.per_head: unknown attribute head(s) {unknown}; the heads are {[s.name for s in aux_specs]}")
    aux_class_weight = _class_weights(train_ds) if aux_specs and acfg.class_weights else None

    # --- the cross-view sublayers and the set matcher of a multi-view post-training
    xview_cfg = matcher_cfg = None
    if mv is not None:
        if mv.xview:
            # a checkpoint's cross-view settings as they are; a new post-training's, with the trunk's sublayers
            xview_cfg = {**DEFAULT_XVIEW, **(src.get("xview") or {"trunk": mv.trunk}), "max_views": mv.sets.max_views}
            if main and mv.trunk and src.get("xview") and not src["xview"].get("trunk"):
                LOG.info("[multiview] the checkpoint's cross-view attention has no trunk sublayers and stays so: "
                         "multiview.trunk does not apply")
        if mv.matching:
            matcher_cfg = _matcher_config(src.get("matcher"), mv.match_rel_pos)

    if ocfg.freeze_blocks is None:
        ocfg.freeze_blocks = _default_freeze_blocks(size, _groups(mv, vid) is not None, resume_ckpt)
    _check_freeze_blocks(ocfg.freeze_blocks, size, _groups(mv, vid) is not None)

    # --- the run, as args.yaml and every checkpoint's run_config record it
    if isinstance(pretrained, str) and pretrained not in ("dinov2", "coco") and Path(pretrained).is_dir():
        pretrained = str(Path(pretrained).resolve())  # not to be taken for a Hub repository
    run_cfg = {
        "size": size, "family": family, "imgsz": imgsz, "imgsz_mix": imgsz_mix, "rect": rect, "nc": nc,
        **_record({"train_images": train_images, "train_json": train_json, "val_images": val_images, "val_json": val_json}),
        "epochs": epochs, "stop_after_epochs": stop_after_epochs, "save_epochs": sorted(keep_epochs) or None,
        "gpus": world, "batch": batch, "accum": accum_steps,
        "effective_batch": eff_batch, "workers": workers, "seed": seed, "amp": amp, "pretrained": pretrained,
        "keep_empty": keep_empty, "balance": balance, "compile": bool(compile), "recompute_masks": bool(recompute_masks),
        "model": {**_record(mcfg), "patch_size": patch_size, "fpn_scales": list(fpn_scales) if fpn_scales else None,
                  "num_upscale_blocks": num_upscale_blocks, "detail_branch": detail_branch,
                  "aux_head_arch": aux_head_arch, "loss_weights": loss_weights},
        "optim": {**_record(ocfg), "mask_anneal": mask_anneal},
        "aux": _record(acfg),
        "aug": aug_cfg.to_dict() if train_transform is None else "custom train_transform",
        "val": {**_record(vcfg), "imgsz": val_size},
        "multiview": _record(mv) if mv is not None else None,
        "mode": mode, "video": _record(vid) if vid is not None else None,
        "attributes": {s.name: _head_record(s, names) for s in aux_specs},
        "inference": inference,
    }
    if main:  # where the run started from and what it read: the files and their SHA-256
        init_src = resume_path or init_path
        run_cfg["provenance"] = {
            "init_weights": str(Path(init_src).resolve()) if init_src else None,
            "init_sha256": _sha256(init_src) if init_src else None,
            "data": {k: {"path": str(Path(v).resolve()), "sha256": _sha256(v)}
                     for k, v in (("train_json", train_json), ("val_json", val_json),
                                  ("val_sets", mv.val_sets if mv is not None else None)) if v},
        }
        import yaml

        with (run_dir / "args.yaml").open("w") as f:
            yaml.safe_dump(run_cfg, f, sort_keys=False)

    # --- model
    net = build_model(size, nc=nc, imgsz=imgsz, names=names, family=family, aux_heads=aux_specs,
                      aux_head_arch=aux_head_arch, loss_weights=loss_weights, num_upscale_blocks=num_upscale_blocks,
                      fpn_scales=fpn_scales, xview=xview_cfg, matcher=matcher_cfg, detail_branch=detail_branch,
                      patch_size=patch_size, box_maps=box_maps, propagate=vid is not None and (vid.memory == "all" or vid.memory)).to(dev)
    net.rect = rect
    if vid is not None:
        net.eomt.query_drop = vid.query_drop
    LOG.info(f"[model] loss weights: {loss_weights}; upscale blocks {net.num_upscale_blocks}"
          + (f"; FPN {net.fpn_scales}" if net.fpn_scales else "")
          + (f"; detail branch {net.detail_cfg}" if net.detail_cfg else "")
          + (f"; attribute heads {net.aux_head_arch}" if aux_specs else ""))
    start_epoch, best_metric = 0, float("-inf")
    lora_cfg = None
    if vid is None and (src or {}).get("propagate"):
        LOG.info("[init] the checkpoint follows objects from frame to frame; this training is of photos, and its model does "
                 "not (mode='video' goes on with it)")
    if resume_ckpt is None and init_ckpt is not None:
        # Weights only; a tensor whose shape differs (another number of classes, a new head) keeps its fresh init.
        cur = net.state_dict()
        ckpt_sd = init_ckpt["model"]
        if has_lora(ckpt_sd):  # an exported training state: its LoRA factors merged
            lora = init_ckpt.get("lora") or {}
            ckpt_sd = merge_state(ckpt_sd, scale=float(lora.get("alpha", 1)) / float(lora.get("rank", 1)))
        pos_key = "eomt.embeddings.position_embeddings.weight"
        if pos_key in ckpt_sd and pos_key in cur and ckpt_sd[pos_key].shape != cur[pos_key].shape:
            n_old, n_new = ckpt_sd[pos_key].shape[0], cur[pos_key].shape[0]
            g_old, g_new = round(n_old ** 0.5), round(n_new ** 0.5)
            ckpt_sd = {**ckpt_sd, pos_key: _interp_pos_grid(ckpt_sd[pos_key].float(), (g_old, g_old), (g_new, g_new))
                       .to(ckpt_sd[pos_key].dtype)}
            LOG.info(f"[init] position embeddings resized {g_old}x{g_old} -> {g_new}x{g_new} (imgsz {imgsz})")
        proj_key = "eomt.embeddings.patch_embeddings.projection.weight"
        if proj_key in ckpt_sd and ckpt_sd[proj_key].shape[-1] != patch_size:
            LOG.info(f"[init] patch embedding resized {ckpt_sd[proj_key].shape[-1]} -> {patch_size} px")
            ckpt_sd = {**ckpt_sd, proj_key: _resize_patch_projection(ckpt_sd[proj_key], patch_size)}
        filtered = {k: v for k, v in ckpt_sd.items() if k in cur and cur[k].shape == v.shape}
        skipped = [k for k, v in ckpt_sd.items() if k in cur and cur[k].shape != v.shape]
        missing, unexpected = net.load_state_dict(filtered, strict=False)
        if skipped:
            LOG.info(f"[init] re-initialized {len(skipped)} shape-mismatched tensors: {module_counts(skipped)}")
        if missing:
            LOG.info(f"[init] fresh (not in the checkpoint): {module_counts(missing)}")
        if unexpected:
            LOG.info(f"[init] in the checkpoint, not in the model: {module_counts(unexpected)}")
        if net.eomt.xview is not None:
            net.init_xview(filtered)  # each new cross-view sublayer starts as a copy of its block's attention
    elif resume_ckpt is None and pretrained:
        load_pretrained(net, pretrained)
        net.to(dev)
    if mv is not None and mv.lora:  # after the weights (a resumed run's come with its factors): they start at 0
        lora_cfg = add_lora(net, **mv.lora)

    if ocfg.freeze_blocks:
        frozen = ("eomt.embeddings.", *(f"eomt.layers.{i}." for i in range(ocfg.freeze_blocks)))
        n_frozen = 0
        for pname, p in net.named_parameters():
            if pname.startswith(frozen):
                p.requires_grad_(False)
                n_frozen += p.numel()
        LOG.info(f"[freeze] the patch embedding and ViT blocks 0-{ocfg.freeze_blocks - 1} frozen ({n_frozen / 1e6:.1f} M "
                 "parameters)")

    def make_optimizer():
        if _groups(mv, vid) is not None:
            return build_multiview_optimizer(net, ocfg.lr0, ocfg.weight_decay, _groups(mv, vid))
        return build_optimizer(net, ocfg.lr0, ocfg.weight_decay, ocfg.backbone_lr_mult, ocfg.llrd)

    optimizer = make_optimizer()
    if mv is not None:
        n_train = sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6
        LOG.info(f"[multiview] {'cross-view attention' if net.eomt.xview is not None else 'no cross-view attention'}, "
              + (f"set matcher {net.matcher_cfg}" if net.matcher is not None else "no set matcher")
              + (f", LoRA {lora_cfg} on blocks {sorted({int(n.split('.')[2]) for n, _ in net.named_parameters() if '.lora_' in n})}"
                 if lora_cfg else "")
              + f"; training {mv.groups()} ({n_train:.1f} M parameters), the rest of the checkpoint is frozen")
    elif _groups(mv, vid) is not None:
        n_train = sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6
        LOG.info(f"[video] training {vid.groups()} ({n_train:.1f} M parameters), the rest of the checkpoint is frozen")
    if resume_ckpt is not None:
        net.load_state_dict(resume_ckpt["model"])
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        start_epoch = int(resume_ckpt.get("epoch", -1)) + 1  # the first epoch not complete
    cross_view = net.eomt.xview is not None
    geom_key = "box_labels" if is_detect else "mask_labels"

    def micro_step(m, pixel_values, geom_labels, class_labels, aux_labels, set_ids=None, inst_ids=None, extras=None,
                   carry=None):
        """One micro-batch: the model's loss (detection, in the forward) plus the matching and attribute losses on the
        final prediction's matching, gated. Returns ``(loss, stats)``, the stats as device tensors."""
        partial = {} if extras is None else {"ignore_masks": extras["ignore"], "neg_weight": extras["neg_weight"],
                                             "canvas": extras.get("canvas")}
        if vid is not None:
            partial.update(clip=vid.chunk or vid.frames, inst_ids=inst_ids, carry=carry)
        attn_w = mv.attn_w if mv is not None and cross_view else 0.0
        out = m(pixel_values, class_labels=class_labels, set_ids=set_ids if cross_view else None,
                keep_xview_attn=attn_w > 0, **{geom_key: geom_labels}, **partial)
        loss, stats = out["loss"], {}
        gated = None
        matching = m.matcher is not None and set_ids is not None
        if aux_specs or matching or attn_w > 0:
            gated = gate_indices(out, out["indices"], geom_labels, class_labels, iou_thr=acfg.iou_gate,
                                 require_class=acfg.class_gate)
        if matching:
            negatives = _extra_negatives(m, out, out["indices"], extras, link_conf, link_score)
            mstats: dict = {}
            m_loss = set_match_loss(m, out, gated, inst_ids, set_ids, negatives=negatives, stats=mstats,
                                    every_layer=mv.match_deep)
            loss = loss + mv.match_w * m_loss
            stats["match"] = (m_loss.detach(), mstats)
        if attn_w > 0:
            x_loss = xview_attention_loss(m, out, gated, inst_ids, geom_labels, tuple(pixel_values.shape[-2:]))
            loss = loss + attn_w * x_loss
            stats["attn"] = x_loss.detach()
        if aux_specs:
            astats: dict = {}
            a_loss, _ = aux_loss(m, out, geom_labels, class_labels, aux_labels, weights=acfg.per_head, indices=gated,
                                 class_weights=aux_class_weight, stats=astats)
            loss = loss + acfg.w * a_loss
            stats["aux"] = astats
        if world > 1 or not loss.requires_grad:
            # every trainable parameter joins the graph (a module that took no part this step, e.g. the cross-view
            # sublayers for a photo alone, gets a zero gradient): DDP then needs no search for unused parameters,
            # and a step where nothing trained took part still runs its backward
            loss = loss + sum(p.sum() for p in m.parameters() if p.requires_grad) * 0.0
        return loss, stats

    # Precision: bf16 where the GPU has it (no gradient scaler), else fp16 with one.
    amp_on = amp and dev.type == "cuda"
    autocast_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if amp_on else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=autocast_dtype == torch.float16)
    LOG.info(f"[amp] {'off' if not amp_on else str(autocast_dtype).split('.')[-1]}"
          + (" (+ gradient scaler)" if scaler.is_enabled() else ""))

    step_model = _Forward(net, micro_step)
    if world > 1:  # the masked-attention probabilities are set alike on every process
        step_model = DistributedDataParallel(step_model, device_ids=[dev.index] if dev.type == "cuda" else None,
                                             broadcast_buffers=False,
                                             gradient_as_bucket_view=True)  # the gradients live in DDP's buckets
    ema_model = ModelEMA(net, decay=ocfg.ema_decay, tau=ocfg.ema_tau, device=dev) if ocfg.ema else None
    if ema_model is not None and resume_ckpt is not None and resume_ckpt.get("ema"):
        ema = dict(resume_ckpt["ema"])
        ema["module"] = migrate_checkpoint({**resume_ckpt, "model": ema["module"]})["model"]
        ema_model.load_state_dict(ema)
        LOG.info(f"[resume] restored EMA ({ema_model.updates} updates)")
    net.eomt.recompute_masks = bool(recompute_masks)
    if compile and dev.type == "cuda":  # after the EMA's copy: the averaged model stays plain
        error = compile_error(dev)
        if rect and mv is not None:  # up to max_views photos of each shape: too many kinds of input to compile
            LOG.info("[compile] the photos of a set in shapes of their own: this training goes without torch.compile")
        elif error is None:
            net.compile_blocks(dynamic=False if imgsz_mix or rect else None)
            LOG.info("[compile] the repeated blocks go through torch.compile: the first steps of each input shape are "
                     "slower")
        else:
            LOG.info(f"[compile] torch.compile does not work here ({error}): training without it, slower")

    iters_per_epoch = len(train_loader)
    total_iters = epochs * iters_per_epoch
    total_opt_steps = max(1, math.ceil(total_iters / accum_steps))
    if main and "photos" in val_parts and mask_anneal:
        free = ocfg.mask_anneal_span[1] * epochs
        windows = ", ".join(f"{a * epochs:.1f}-{b * epochs:.1f}" for a, b in _attn_mask_windows(ocfg.mask_anneal_span))
        LOG.info(f"[val] every {vcfg.interval} epoch(s) and after the last, in the training regime (as the official EoMT): "
              f"masked attention at the current annealing (query-block windows at epochs {windows}). best.pt runs "
              f"mask-free: it is chosen from epoch {free:.1f} on.")
    if main and ema_model is not None:  # what the exported EMA averages at the end, and the masked steps' share of it
        mem = ema_model.memory(total_opt_steps)
        masked = ema_model.decay_at(total_opt_steps) ** ((1 - ocfg.mask_anneal_span[1]) * total_opt_steps)
        LOG.info(f"[ema] decay {ema_model.decay:g}, ramped over {ema_model.tau:g} steps: at the end it averages "
                 f"~{mem:,.0f} optimizer steps (~{mem * epochs / total_opt_steps:.1f} epochs)"
                 + (f"; the masked-attention steps weigh ~{masked:.0%} of it" if mask_anneal else ""))
    head_group = next((g for g in reversed(optimizer.param_groups) if not g.get("is_backbone")), optimizer.param_groups[-1])
    tb = _Logger(logger, run_dir, run_dir.name) if main else None

    # The links' calibration: the threshold of the linking embedding and the gate keys, from the last validation of
    # the sets (a post-trained checkpoint's until then).
    link = {"match_thres": (src or {}).get("match_thres") if net.matcher is not None or cross_view else None,
            "link_group_by": list(mv.gate) if mv is not None and mv.gate else None}

    def _save(path: Path, *, state_dict, trainer_state: bool, row: dict, best: float, selection: str | None = None,
              step: int = 0):
        """``step``: that many batches into the epoch, whose number is then the last complete one's."""
        extra = {"epoch": epoch - bool(step), "best_metric": best, "best_key": best_key, "metrics": row,
                 "weights": "ema" if ema_model is not None and not trainer_state else "raw"}
        if selection:
            extra["selection"] = selection
        if ema_model is not None:
            extra["ema_memory"] = round(ema_model.memory())
        if trainer_state:
            extra["optimizer"] = optimizer.state_dict()
            if ema_model is not None:
                extra["ema"] = ema_model.state_dict()
            extra["lora"] = lora_cfg  # the factors stay apart in the trainer state (resume)
            extra.update(data_seed=data_seed, step=[step, iters_per_epoch], scaler=scaler.state_dict() or None,
                         rng={"cpu": torch.get_rng_state(),
                              **({"cuda": torch.cuda.get_rng_state(dev)} if dev.type == "cuda" else {})})
        elif lora_cfg:  # an exported checkpoint: the LoRA factors merged into the weights
            state_dict = merge_state(state_dict, scale=lora_cfg["alpha"] / lora_cfg["rank"])
        save_checkpoint(wrap_checkpoint(
            state_dict, size=size, nc=nc, imgsz=imgsz, names=names, task=family, aux_heads=aux_specs,
            aux_head_arch=aux_head_arch, letterbox=True, loss_weights=loss_weights,
            num_upscale_blocks=net.num_upscale_blocks, fpn_scales=net.fpn_scales, detail_branch=net.detail_cfg,
            box_maps=net.box_maps or None, propagate=net.propagate or None,
            norm_mean=net.pixel_mean,
            norm_std=net.pixel_std, patch_size=net.patch_size, inference=saved_inference, run_config=run_cfg,
            xview=net.xview_cfg, matcher=net.matcher_cfg, rect=net.rect or None, **link,
            **extra,
        ), path)

    # metrics.csv: the train loss and each attribute head's matched-query accuracy (MAE for a regression head), the
    # matching loss and what it sees, the share of time spent waiting for data, then the validation columns
    metric_of = {s.name: _aux_metric(s) for s in aux_specs}
    csv_fields = ["epoch", "train/loss"] + [f"train/{metric_of[s.name]}/{s.name}" for s in aux_specs]
    matching = net.matcher is not None
    attn_on = mv is not None and cross_view and mv.attn_w > 0
    if matching:
        csv_fields += ["train/match_loss"] + [f"train/match/{k}" for k in ("pos_p", "paired")]
    if attn_on:
        csv_fields.append("train/attn_loss")
    csv_fields.append("train/data_wait")
    val_keys = val_metric_keys(val_parts, aux_specs, is_detect=is_detect, group_by=vcfg.group_by,
                               link_group_by=mv.gate if mv is not None else None)
    csv_fields += [f"val/{k}" for k in val_keys]
    csv_log = _CsvLogger(run_dir / "metrics.csv", csv_fields) if main else None
    shape = "bbox" if is_detect else "segm"
    own_key = "clips/idf1" if "clips" in val_parts else f"{shape}/mAP" if "sets" not in val_parts else \
        f"sets/{shape}/mAP_set" if cross_view else "sets/match/f1"
    best_key = vcfg.best_key or own_key
    _check_best_key(best_key, val_keys)

    # --- where a resumed run goes on: the first batch it had not trained on, or the validation it did not finish
    start_step = 0
    if resume_ckpt is not None:
        best_metric = _best_so_far(resume_ckpt, weights_dir / "best.pt", best_key)
        done, of = resume_ckpt.get("step") or (0, 1)
        start_step = done if of == iters_per_epoch else min(  # another batch: the nearest optimizer step
            iters_per_epoch, round(done / of * iters_per_epoch / accum_steps) * accum_steps)
        if not done and start_epoch and broadcast(csv_log.lacks(start_epoch - 1) if main else None):
            start_epoch, start_step = start_epoch - 1, iters_per_epoch
        scaler.load_state_dict(resume_ckpt.get("scaler") or scaler.state_dict())
        if main and resume_ckpt.get("rng"):  # the main process's: the others draw new ones
            torch.set_rng_state(resume_ckpt["rng"]["cpu"])
            if dev.type == "cuda" and "cuda" in resume_ckpt["rng"]:
                torch.cuda.set_rng_state(resume_ckpt["rng"]["cuda"], dev)
        elif resume_ckpt.get("rng"):
            torch.manual_seed(random.Random(f"{data_seed}-{rank()}-{start_epoch}-{start_step}").getrandbits(63))
        at = (f"the validation of epoch {start_epoch}" if start_step == iters_per_epoch else f"epoch {start_epoch}"
              + (f", batch {start_step} of {iters_per_epoch}" if start_step else ""))
        LOG.info(f"[resume] at {at} (best {best_metric:.4f})")

    # --- epochs
    epoch, written = start_epoch, set()  # written: the deployable checkpoints ("best", "final") this call wrote
    saved_at = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        step_model.train()
        batches.epoch, batches.start = epoch, start_step if epoch == start_epoch else 0
        first, trained = batches.start, iters_per_epoch - batches.start  # the batches of the epoch this call trains on
        tf = getattr(train_ds, "transform", None)
        if hasattr(tf, "progress"):  # the multi-image augmentations stop at aug.multi_until of the epochs
            tf.progress.fill_(epoch / epochs)
            c = tf.cfg
            if main and (c.mosaic_prob or c.copy_paste_prob or c.mixup_prob) and \
                    (epoch - 1) / epochs < c.multi_until <= epoch / epochs:
                LOG.info(f"[aug] mosaic / copy-paste / mixup off from epoch {epoch} on (aug.multi_until {c.multi_until:g})")
        zero = lambda: torch.zeros((), device=dev)  # noqa: E731
        running, running_match, running_attn = zero(), zero(), zero()
        match_sums = {k: [zero(), zero()] for k in ("pos_p", "paired")}  # sum, count of the finite
        aux_sums = {s.name: [zero(), zero()] for s in aux_specs}  # correct (abs. error), counted
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        epoch_t0 = data_t = time.perf_counter()
        data_wait = 0.0
        pbar = progress(train_loader, desc=f"epoch {epoch}/{epochs - 1}", unit="batch", disable=not main, initial=first)
        for step, batch_data in enumerate(pbar, first):
            data_wait += time.perf_counter() - data_t
            pixel_values, geom_labels, class_labels, aux_labels = batch_data[:4]
            if mv is not None:
                set_ids, inst_ids, extras = batch_data[4:7]
            elif vid is not None:
                set_ids, inst_ids, extras = None, *batch_data[5:7]
            else:
                set_ids, inst_ids, extras = None, None, batch_data[4] if len(batch_data) > 4 else None
            it = epoch * iters_per_epoch + step
            head_factor, vit_factor = _poly_two_stage_factors(it // accum_steps, total_opt_steps, ocfg.warmup_steps,
                                                              ocfg.poly_power)
            for g in optimizer.param_groups:
                g["lr"] = g["initial_lr"] * (vit_factor if g.get("is_backbone") else head_factor)
            if mask_anneal:
                net.eomt.set_attn_mask_probs(_attn_mask_probs(it, total_iters, ocfg.poly_power, ocfg.mask_anneal_span))
            pixel_values = pixel_values.to(dev, non_blocking=True)
            geom_labels = [g.to(dev, non_blocking=True) for g in geom_labels]
            class_labels = [c.to(dev, non_blocking=True) for c in class_labels]
            aux_labels = {k: [t.to(dev, non_blocking=True) for t in v] for k, v in aux_labels.items()}
            if extras is not None:
                neg = extras["neg_weight"]
                extras = {**extras, "neg_weight": None if neg is None else neg.to(dev, non_blocking=True),
                          "ignore": [None if t is None else t.to(dev, non_blocking=True) for t in extras["ignore"]]}

            # gradient accumulation: zero at the start of each window, step on its boundary (or the epoch's last batch);
            # on several GPUs the gradients are averaged over them on the boundary only
            if step % accum_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            boundary = (step + 1) % accum_steps == 0 or (step + 1) == iters_per_epoch
            micro = (pixel_values, geom_labels, class_labels, aux_labels, set_ids, inst_ids, extras)
            parts = [micro] if vid is None or not vid.chunk else _clip_parts(micro, vid.frames, vid.chunk)
            loss, stats, carry = 0.0, {}, {}  # carry: what a part of a clip leaves to the next one
            for k, part in enumerate(parts):
                with step_model.no_sync() if world > 1 and not (boundary and k + 1 == len(parts)) else contextlib.nullcontext():
                    with torch.amp.autocast("cuda", enabled=amp_on, dtype=autocast_dtype):
                        part_loss, part_stats = step_model(*part, carry)
                    scaler.scale(part_loss / (accum_steps * len(parts))).backward()
                loss = loss + part_loss.detach() / len(parts)
                part_aux, stats_aux = part_stats.get("aux", {}), stats.get("aux", {})
                stats = {**part_stats, **({"aux": {n: tuple(a + b for a, b in zip(v, stats_aux[n])) if n in stats_aux else v
                                                   for n, v in part_aux.items()}} if part_aux else {})}
            if boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), ocfg.clip_norm)
                scaler.step(optimizer)
                scaler.update()
                if ema_model is not None:
                    ema_model.update(net)
                if main and save_minutes and step + 1 < iters_per_epoch \
                        and time.perf_counter() - saved_at >= 60 * save_minutes:
                    _save(weights_dir / "last.pt", state_dict=net.state_dict(), trainer_state=True, row={},
                          best=best_metric, step=step + 1)
                    saved_at = time.perf_counter()

            running += loss.detach()
            if "match" in stats:
                running_match += stats["match"][0]
                for k, v in stats["match"][1].items():
                    ok = torch.isfinite(v)
                    match_sums[k][0] += torch.where(ok, v, 0.0)
                    match_sums[k][1] += ok.float()
            if "attn" in stats:
                running_attn += stats["attn"]
            for n, (hit, cnt) in stats.get("aux", {}).items():
                aux_sums[n][0] += hit
                aux_sums[n][1] += cnt
            if main and (step % LOG_EVERY == 0 or step + 1 == iters_per_epoch):  # the only reads of the GPU in a step
                postfix = {"loss": f"{float(loss.detach()):.3f}", "avg": f"{float(running) / (step + 1 - first):.3f}",
                           "lr": f"{head_group['lr']:.2e}"}
                if aux_specs:
                    postfix["aux"] = " ".join(f"{n}={_fmt(float(s) / float(c) if float(c) else float('nan'), 2)}"
                                              for n, (s, c) in aux_sums.items())
                if matching:
                    postfix["match"] = f"{float(running_match) / (step + 1 - first):.3f}"
                if attn_on:
                    postfix["attn"] = f"{float(running_attn) / (step + 1 - first):.3f}"
                pbar.set_postfix(postfix)
                if tb is not None:
                    tb.log({"train/loss": float(loss.detach()), "lr/head": head_group["lr"]}, it)
            data_t = time.perf_counter()

        # --- the epoch's train metrics (of the batches since a resume), summed over the GPUs on the main process
        epoch_s = time.perf_counter() - epoch_t0
        totals = sum_over_processes((float(running), float(running_match),
                                     {k: [float(s), float(c)] for k, (s, c) in match_sums.items()}, data_wait,
                                     {n: [float(s), float(c)] for n, (s, c) in aux_sums.items()}, float(running_attn)))
        row: dict = {"epoch": epoch} if trained else {**(resume_ckpt.get("metrics") or {}), "epoch": epoch}
        if main and trained:
            running_f, match_f, match_tot, wait_f, aux_tot, attn_f = totals
            row["train/loss"] = running_f / (trained * world)
            row["train/data_wait"] = wait_f / world / max(epoch_s, 1e-9)
            aux_acc = {n: s / c if c else float("nan") for n, (s, c) in aux_tot.items()}
            row.update({f"train/{metric_of[n]}/{n}": v for n, v in aux_acc.items()})
            LOG.info(f"[epoch {epoch}] mean loss {row['train/loss']:.4f}; waited for data {100 * row['train/data_wait']:.0f} "
                  "% of the epoch" + ("; attribute heads (train) " + "  ".join(
                      f"{n} {metric_of[n][4:]}={v:.3f}" for n, v in aux_acc.items()) if aux_specs else ""))
            if matching:
                seen = {k: s / c if c else float("nan") for k, (s, c) in match_tot.items()}
                row["train/match_loss"] = match_f / (trained * world)
                row.update({f"train/match/{k}": v for k, v in seen.items()})
                LOG.info(f"[epoch {epoch}] set matcher loss {row['train/match_loss']:.4f}: true pairs at probability "
                         f"{_fmt(seen['pos_p'])}, {_fmt(100 * seen['paired'], 0)} % of the instances of a set of several "
                         "photos with a partner in it")
            if attn_on:
                row["train/attn_loss"] = attn_f / (trained * world)
                LOG.info(f"[epoch {epoch}] cross-view attention loss {row['train/attn_loss']:.4f}")
            if tb is not None and aux_specs:
                tb.log({f"train/{metric_of[n]}/{n}": v for n, v in aux_acc.items()}, epoch)

        # --- validation, in the regime the model is trained in (official EoMT): masked attention at the annealing
        # probabilities of the epoch's end; the EMA is what is validated and exported as best.pt
        eval_model = ema_model.module if ema_model is not None else net
        val_probs = (_attn_mask_probs((epoch + 1) * iters_per_epoch, total_iters, ocfg.poly_power,
                                      ocfg.mask_anneal_span) if mask_anneal else [0.0] * net.config.num_blocks)
        deployable = not any(val_probs)  # best.pt must run mask-free, as predict runs it
        last_epoch = epoch + 1 in (epochs, stop_after_epochs)
        if main and trained:  # the trainer state first: a resume starts by the validation, if that is cut short
            _save(weights_dir / "last.pt", state_dict=net.state_dict(), trainer_state=True, row=row, best=best_metric)
            saved_at = time.perf_counter()
        metrics: dict = {}
        aux_pc = None
        if val_parts and (last_epoch or (epoch + 1) % max(1, vcfg.interval) == 0
                          or epoch >= epochs - vcfg.final_epochs):
            eval_model.eomt.set_attn_mask_probs(val_probs)
            if dev.type == "cuda":
                train_peak = torch.cuda.max_memory_allocated(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            # a block mid-window unmasks a random share of its queries: the same ones at every validation
            with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []), _inference_numerics():
                torch.manual_seed(0)
                metrics, aux_pc = validate_parts(
                    eval_model, val_parts, device=dev, batch=batch * (vid.chunk or vid.frames if vid is not None else 1), workers=workers,
                    conf_thres=vcfg.conf_thres, max_det=vcfg.max_det, amp=amp, verbose=main, is_detect=is_detect,
                    aux_iou_gate=acfg.iou_gate,
                    aux_class_gate=acfg.class_gate, link_group_by=link["link_group_by"], link_conf=link_conf,
                    link_score=link_score, thres=link["match_thres"], group_by=vcfg.group_by, tag=f"[epoch {epoch}]")
            eval_model.eomt.set_attn_mask_probs([0.0] * net.config.num_blocks)
            gs = "_gated" if link["link_group_by"] else ""
            if main and math.isfinite(metrics.get(f"sets/match{gs}/thres", float("nan"))):
                link["match_thres"] = metrics[f"sets/match{gs}/thres"]  # the links' calibration
            conf = fitted_conf(metrics, best_key) if main and fit_conf else None
            if conf is not None:
                saved_inference["conf_thres"] = conf
                LOG.info(f"[epoch {epoch}] conf_thres {conf}, the presence of the best F1 of what "
                         f"{'each subject' if best_key.startswith('subject/') else 'each photo'} has, saved with the weights")
            if fit_conf and mv is not None:  # the links follow it, on every GPU
                link_conf = float(broadcast(saved_inference.get("conf_thres", link_conf)))
            if tb is not None:
                tb.log({f"val/{k}": v for k, v in metrics.items()}, epoch)
            if dev.type == "cuda":  # validation's peak, then its cache back to training
                val_peak = torch.cuda.max_memory_allocated(dev)
                torch.cuda.empty_cache()
                if main:
                    LOG.info(f"[epoch {epoch}] peak GPU memory: training {train_peak / 2**30:.1f} GiB, validation "
                          f"{val_peak / 2**30:.1f} GiB")

        if main:  # the main process alone writes the checkpoints, the metrics row and the plots
            row.update({f"val/{k}": v for k, v in metrics.items()})
            row = {k: v for k, v in row.items() if k in csv_log.fields}
            cur = metrics.get(best_key)
            if deployable and cur is not None and math.isfinite(cur) and cur > best_metric:
                best_metric = cur
                _save(weights_dir / "best.pt", state_dict=eval_model.state_dict(), trainer_state=False, row=row,
                      best=best_metric, selection="best")
                written.add("best")
                LOG.info(f"[epoch {epoch}] new best {best_key} {best_metric:.4f} -> best.pt")
            if epoch in keep_epochs:
                _save(weights_dir / f"epoch{epoch}.pt", state_dict=eval_model.state_dict(), trainer_state=False,
                      row=row, best=best_metric, selection="epoch")
                LOG.info(f"[epoch {epoch}] weights -> epoch{epoch}.pt" + ("" if deployable else
                         " (masked attention still annealing: predict runs it mask-free, unlike its training)"))
            if epoch + 1 == epochs:  # the schedule complete: its last epoch, deployed when the last epoch is the rule
                _save(weights_dir / "final.pt", state_dict=eval_model.state_dict(), trainer_state=False, row=row,
                      best=best_metric, selection="last")
                written.add("final")
                LOG.info(f"[epoch {epoch}] the last epoch's {'EMA' if ema_model is not None else 'raw'} weights "
                         f"-> final.pt")
            csv_log.append(row)
            try:  # plots never stop a run
                plot_metrics_csv(run_dir / "metrics.csv", run_dir / "metrics.png")
                if aux_pc:
                    plot_aux_per_class(aux_pc, names, run_dir / "aux_per_class.png",
                                       regression={n for n in aux_pc if metric_of[n] == "aux_mae"})
            except Exception as e:  # noqa: BLE001
                LOG.info(f"[plot] failed: {e}")
        if stop_after_epochs is not None and epoch + 1 >= stop_after_epochs:
            LOG.info(f"[stop] stopping after {epoch + 1} epoch(s) as requested; the schedule spans {epochs}")
            break

    if tb is not None:
        tb.close()
    # the process's own numerics again (a predict() after train() in the same process runs without TF32)
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = numerics
    # this run's: written by this call, or by the run it resumes (an earlier run in the same folder left its own)
    best, final = (str(weights_dir / f"{k}.pt") if (k in written or resume_path) and (weights_dir / f"{k}.pt").exists()
                   else None for k in ("best", "final"))
    return {"best_metric": best_metric, "best_key": best_key, "last": str(weights_dir / "last.pt"),
            "best": best, "final": final, "weights_dir": str(weights_dir)}
