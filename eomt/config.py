"""EoMT size presets and HuggingFace config construction.

EoMT (Encoder-only Mask Transformer, "Your ViT is Secretly an Image
Segmentation Model", CVPR 2025) wraps a DINOv2-with-registers ViT whose last
``num_blocks`` transformer layers are augmented with learnable queries that
produce mask-classification output. Both upstream pieces are permissive
(Apache-2.0 EoMT/transformers, Apache-2.0 DINOv2-with-registers), so weights
trained from a DINOv2 initialization are yours to release.

The three size codes map to the DINOv2 backbone widths:

    s -> DINOv2-small   (hidden 384, 12 layers, 6 heads)
    b -> DINOv2-base    (hidden 768, 12 layers, 12 heads)
    l -> DINOv2-large   (hidden 1024, 24 layers, 16 heads)

The default ``image_size``/``patch_size`` (644 / 14) are chosen so the
DINOv2-with-registers patch grid loads 1:1 with no kernel interpolation
(644 = 14 x 46).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields

#: Default square input size (patch-14 aligned: 644 = 14 x 46).
DEFAULT_IMAGE_SIZE = 644
#: DINOv2 / EoMT patch size.
PATCH_SIZE = 14
#: What a detection's score can be (``inference.score``): the number ``conf_thres`` cuts and the detections are ranked
#: by. ``quality``: the class probability times the mask score (the predicted mask IoU of a model with the quality
#: head, else the mask's mean probability), which ranks the better masks first (what COCO mAP rewards). ``class``: the
#: class probability alone. ``presence``: how likely it is that the object is there, however good its mask: for a
#: model whose class target carries the mask IoU (``iou_aware_cls``: ``(1 + IoU) / 2``) and that predicts it, the class
#: probability with the predicted IoU taken back out, ``2p / (1 + q)``; for any other model (trained without it, with
#: the MAL class loss or without the quality head) the class probability.
SCORES = ("quality", "class", "presence")
#: ``inference.conf_thres`` of a run config: the threshold that lists what the validation photos have best, fitted at each
#: validation and saved with the weights.
AUTO = "auto"

#: The inference settings a run config may save in a checkpoint (``inference:``), with the defaults of predict() /
#: match() for a checkpoint that saves none.
INFERENCE_DEFAULTS = {"conf_thres": 0.3, "max_det": 100, "mask_thresh": 0.5, "score": "quality"}


def read_numbers(value):
    """``value`` (a setting as YAML gives it) with the numbers YAML takes for text as numbers, also inside lists and
    mappings: ``5e-5``, to which YAML 1.1 wants a dot (``5.0e-5``)."""
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+\.?\d*[eE][+-]?\d+", value.strip()):
        return float(value)
    if isinstance(value, Mapping):
        return {k: read_numbers(v) for k, v in value.items()}
    return type(value)(map(read_numbers, value)) if isinstance(value, (list, tuple)) else value


def read_settings(cls, values: Mapping, name: str) -> dict:
    """The ``values`` of the settings dataclass ``cls``, its numbers read (:func:`read_numbers`); text where the field
    takes none raises here, not hours or minutes into a run."""
    values, types = read_numbers(values), {f.name: str(f.type) for f in fields(cls)}
    for k, v in values.items():
        if isinstance(v, str) and "str" not in types.get(k, "str"):
            raise ValueError(f"{name}.{k}={v!r}: text, where it takes {types[k]}")
    return values


def check_score(score: str) -> str:
    """``score`` if it names one of :data:`SCORES` (a ``ValueError`` otherwise)."""
    if score not in SCORES:
        raise ValueError(f"score={score!r}: one of {', '.join(SCORES)}")
    return score


def check_name(name: str) -> str:
    """``name`` if an attribute can have it (a ``ValueError`` otherwise): it is part of its head's weights' names."""
    if not isinstance(name, str) or not name or "." in name:
        raise ValueError(f"attribute {name!r}: a name, without a dot")
    return name


@dataclass
class AuxHeadSpec:
    """One secondary per-instance classifier ("attribute") riding on EoMT.

    ``name`` keys the head everywhere (model ``ModuleDict``, COCO ``attributes``
    field, checkpoint metadata). ``names`` maps the contiguous ``0..num_classes-1``
    ids to human labels. Several specs ⇒ several independent heads.

    ``applies_to`` optionally scopes the head to a subset of **primary** classes
    (contiguous ids): the head is only supervised on — and only emitted for —
    instances whose primary class is in the set. ``None`` (the default) ⇒ the head
    applies to every class (the original behaviour). This is the hard class-routing
    that lets different attributes attach to different primary classes.

    ``regression=True`` makes the head regress one real number instead (``num_classes`` is then 1, its output
    size). It is trained on ``(t(y) - mean) / std`` with ``t = log1p`` when ``log`` else the identity, the
    statistics of the train split; :meth:`encode` / :meth:`decode` map between real values and that space.
    ``value_range`` (optional) bounds the valid values and clips the predictions.

    ``crop`` makes a regression value follow the fraction of the instance the training augmentation keeps in view
    (crop, warp, copy-paste occlusion): ``"scale"`` multiplies it by that fraction (an extensive quantity such as a
    surface in cm²), ``"ignore"`` drops it when less than ``min_visible`` is kept (a property of the whole
    instance). ``None`` (the default) ⇒ the value does not change under augmentation. Training only; not stored in
    checkpoints.

    ``flip_aware`` (categorical heads) maps a contiguous id to the one it becomes when the training augmentation flips
    the instance horizontally (``{left: right, right: left}``), so a left / right attribute survives ``flip_prob > 0``.
    Ids it does not list stay as they are. Stored in checkpoints: the horizontal-flip test-time augmentation
    (:mod:`eomt.tta`) swaps it back in a mirrored view's prediction. A regression head is flip-invariant (a length
    does not change when the photo is mirrored), so the merge averages it as it is.

    ``bins`` (regression heads, increasing GT values, e.g. ``(10, 35)``) has validation also report the head's errors per
    GT-value bucket (:func:`eomt.engine.validate.regression_metrics`). Stored in checkpoints.
    """

    name: str
    num_classes: int
    names: dict[int, str] = field(default_factory=dict)
    applies_to: frozenset[int] | None = None
    regression: bool = False
    log: bool = False
    mean: float = 0.0
    std: float = 1.0
    value_range: tuple[float, float] | None = None
    crop: str | None = None
    min_visible: float = 0.9
    flip_aware: dict[int, int] | None = None
    bins: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        check_name(self.name)

    def flip_perm(self):
        """``(num_classes,)`` long tensor: index it by a mirrored view's class probabilities' columns to get the original
        image's (``flip_aware`` is an involution: left <-> right); None when the head is not flip-aware."""
        if not self.flip_aware:
            return None
        import torch

        perm = torch.arange(self.num_classes)
        perm[list(self.flip_aware)] = torch.tensor(list(self.flip_aware.values()))
        return perm

    def encode(self, y):
        """Real values -> the standardized space the head is trained in (tensor in, tensor out)."""
        t = y.log1p() if self.log else y
        return (t - self.mean) / self.std

    def decode(self, z):
        """Head outputs -> real values, clipped to ``value_range`` when set."""
        t = z * self.std + self.mean
        y = t.expm1() if self.log else t
        return y.clamp(*self.value_range) if self.value_range is not None else y


def aux_specs_to_meta(specs: list[AuxHeadSpec] | None) -> list[dict]:
    """Serialize aux-head specs for a checkpoint."""
    out: list[dict] = []
    for s in specs or []:
        d = {"name": s.name, "num_classes": int(s.num_classes), "names": dict(s.names)}
        if s.applies_to is not None:
            d["applies_to"] = sorted(int(c) for c in s.applies_to)
        if s.flip_aware:
            d["flip_aware"] = {int(a): int(b) for a, b in s.flip_aware.items()}
        if s.regression:
            d.update(regression=True, log=s.log, mean=float(s.mean), std=float(s.std))
            if s.value_range is not None:
                d["value_range"] = [float(v) for v in s.value_range]
            if s.bins:
                d["bins"] = [float(v) for v in s.bins]
        out.append(d)
    return out


def aux_specs_from_meta(meta: list[dict] | None) -> list[AuxHeadSpec]:
    """Rebuild aux-head specs from checkpoint metadata."""
    out: list[AuxHeadSpec] = []
    for d in meta or []:
        names = {int(k): str(v) for k, v in (d.get("names") or {}).items()}
        raw = d.get("applies_to")
        applies_to = frozenset(int(c) for c in raw) if raw is not None else None
        vr = d.get("value_range")
        flip = d.get("flip_aware")
        out.append(AuxHeadSpec(
            str(d["name"]), int(d["num_classes"]), names, applies_to, regression=bool(d.get("regression", False)),
            log=bool(d.get("log", False)), mean=float(d.get("mean", 0.0)), std=float(d.get("std", 1.0)),
            value_range=tuple(float(v) for v in vr) if vr is not None else None,
            flip_aware={int(a): int(b) for a, b in flip.items()} if flip else None,
            bins=tuple(float(v) for v in d["bins"]) if d.get("bins") else None,
        ))
    return out


@dataclass(frozen=True)
class EoMTSizeConfig:
    """Per-size EoMT / DINOv2 hyper-parameters."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    dinov2_repo: str
    num_queries: int = 200
    num_blocks: int = 4
    num_register_tokens: int = 4
    num_upscale_blocks: int = 2


# DINOv2-with-registers backbones (Apache-2.0, facebook/*).
EOMT_CONFIGS: dict[str, EoMTSizeConfig] = {
    "s": EoMTSizeConfig(
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=6,
        dinov2_repo="facebook/dinov2-with-registers-small",
        num_queries=100,
    ),
    "b": EoMTSizeConfig(
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        dinov2_repo="facebook/dinov2-with-registers-base",
        num_queries=200,
    ),
    "l": EoMTSizeConfig(
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        dinov2_repo="facebook/dinov2-with-registers-large",
        num_queries=200,
    ),
}

#: Available size codes.
SIZES = tuple(EOMT_CONFIGS.keys())

#: Encoder hidden_size -> size code (used to detect size from a checkpoint).
HIDDEN_TO_SIZE = {cfg.hidden_size: code for code, cfg in EOMT_CONFIGS.items()}

#: Segmentation-loss / criterion hyper-parameters exposed for tuning. Values are
#: the upstream (Mask2Former/EoMT) defaults — passing the defaults reproduces the
#: previous behaviour. ``build_eomt_config`` did NOT previously forward these, so
#: every build silently reset them to these defaults; they are now threaded and
#: persisted in the checkpoint so a tuned objective survives reload.
DEFAULT_LOSS_WEIGHTS: dict = {
    "no_object_weight": 0.1,
    "class_weight": 2.0,
    # The class loss times this, with the matching as it is (class_weight counts in both). That loss is an average over
    # all the queries, the mask losses one over the instances: with 1.5 instances per photo it counts against them a
    # fifth of what it does with 10.
    "class_scale": 1.0,
    "mask_weight": 5.0,
    "dice_weight": 5.0,
    # Class target of a matched query = (1 + mask IoU) / 2 instead of 1: the quality head has the mask's IoU already.
    "iou_aware_cls": False,
    # Mask-quality head: predicts each matched query's mask IoU (BCE); postprocess scores class x predicted IoU. 0 = off.
    "quality_weight": 2.0,
    # MAL (DEIM's matchability-aware loss) on the softmax: a matched query's class target is IoU**gamma (not
    # (1 + IoU) / 2), and an unmatched query's "no object" term is weighted by its objectness**gamma, so the confident
    # false detections dominate the negatives. Needs iou_aware_cls. 0 = off, the default: in fine-tuning tests it lost a
    # lot, with and without mosaic and copy-paste. An adaptation of DEIM's loss, not a copy (EoMTLoss.loss_labels).
    "mal_gamma": 0.0,
    # The share of the mask BCE's 12,544 points drawn around each object (its box at twice its size) instead of over the
    # whole photo, where a small object gets a handful. 0 = off.
    "near_points": 0.0,
}

#: Detection (box-head) criterion weights. The shared ``no_object_weight`` /
#: ``class_weight`` / ``class_scale`` keep the same meaning as for masks; the mask/dice terms are
#: replaced by DETR's box ``l1_weight`` and ``giou_weight``, and ``quality_weight`` is the box IoU's (see
#: :mod:`eomt.box_loss`).
DETECT_LOSS_WEIGHTS: dict = {
    "no_object_weight": 0.1,
    "class_weight": 2.0,
    "class_scale": 1.0,
    "l1_weight": 5.0,
    "giou_weight": 2.0,
    # The maps the boxes come from (:class:`eomt.model.BoxRefiner`), learned from the boxes (DetectionLoss.loss_maps).
    "map_weight": 5.0,
    # Box-quality head, as the masks': predicts each matched query's box IoU (BCE); the score is class x predicted IoU.
    "quality_weight": 2.0,
}


#: Point-sampling knobs of the old PointRend mask loss (the mask terms are now dense on the logit grid, see
#: :mod:`eomt.loss`), matcher options that were tried and dropped, and (instance family) the weights of the removed
#: auxiliary box head. Checkpoints still carry them in ``loss_weights``, so they are dropped on load.
_OBSOLETE_LOSS_KEYS = (
    "train_num_points", "oversample_ratio", "importance_sample_ratio", "match_class_weight", "match_full_res",
    "quality_detach", "o2m_k", "sem_weight",
)
_OBSOLETE_INSTANCE_KEYS = ("l1_weight", "giou_weight")


def _loss_weight_defaults(family: str) -> dict:
    return DETECT_LOSS_WEIGHTS if family == "detect" else DEFAULT_LOSS_WEIGHTS


def normalize_loss_weights(lw: dict | None, family: str = "instance") -> dict:
    """Fill a loss-weight dict with defaults for ``family``, rejecting unknown keys.

    ``None`` values fall back to the default (so partial dicts work). Raises on keys
    that are not real criterion params for the family to catch typos early. The
    ``"instance"`` family validates against the mask/dice keys; ``"detect"`` against
    the box L1/GIoU keys.
    """
    out = dict(_loss_weight_defaults(family))
    obsolete = _OBSOLETE_LOSS_KEYS + (() if family == "detect" else _OBSOLETE_INSTANCE_KEYS)
    lw = {k: v for k, v in (lw or {}).items() if k not in obsolete}
    if lw:
        unknown = set(lw) - set(out)
        if unknown:
            raise ValueError(
                f"unknown loss_weights keys {sorted(unknown)} for family {family!r}; "
                f"valid keys are {sorted(out)}."
            )
        out.update({k: v for k, v in lw.items() if v is not None})
    return out


def build_eomt_config(
    size: str,
    *,
    nc: int,
    image_size: int = DEFAULT_IMAGE_SIZE,
    patch_size: int = PATCH_SIZE,
    names: dict[int, str] | None = None,
    num_upscale_blocks: int | None = None,
    no_object_weight: float = 0.1,
    class_weight: float = 2.0,
    mask_weight: float = 5.0,
    dice_weight: float = 5.0,
):
    """Build a ``transformers.EomtConfig`` for the given size code.

    Args:
        size: One of ``"s"``, ``"b"``, ``"l"``.
        nc: Number of foreground classes (the HF model adds the +1 null class).
        image_size: Square input size; must be divisible by ``patch_size``.
        patch_size: Patch size (14 for DINOv2-with-registers).
        names: Optional ``{class_index: name}`` mapping for ``id2label``.
        num_upscale_blocks: Mask-head upsampling blocks (``None`` = size preset
            default, 2). Each block doubles the mask-logit resolution; raising it
            sharpens small/thin masks but changes the ``upscale_block`` weight
            shapes (a 2-block checkpoint cannot warm-start a 3-block head 1:1).
        no_object_weight: CE weight on the null class for unmatched queries; lower
            ⇒ the model fires more queries (higher recall / more detections).
        class_weight / mask_weight / dice_weight: matcher + loss weights for the
            classification, per-pixel mask BCE and (scale-invariant) dice terms.
    """
    from transformers import EomtConfig

    if size not in EOMT_CONFIGS:
        raise ValueError(f"Unknown EoMT size {size!r}; choose from {list(EOMT_CONFIGS)}.")
    if image_size % patch_size:
        raise ValueError(
            f"image_size={image_size} must be divisible by patch_size={patch_size} "
            "(DINOv2 grid)."
        )
    cfg = EOMT_CONFIGS[size]

    id2label = names if names is not None else {i: f"class_{i}" for i in range(nc)}
    id2label = {int(k): str(v) for k, v in id2label.items()}
    label2id = {v: k for k, v in id2label.items()}

    return EomtConfig(
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_queries=cfg.num_queries,
        num_blocks=cfg.num_blocks,
        num_register_tokens=cfg.num_register_tokens,
        num_upscale_blocks=(
            cfg.num_upscale_blocks if num_upscale_blocks is None else int(num_upscale_blocks)
        ),
        image_size=image_size,
        patch_size=patch_size,
        id2label=id2label,
        label2id=label2id,
        no_object_weight=no_object_weight,
        class_weight=class_weight,
        mask_weight=mask_weight,
        dice_weight=dice_weight,
    )
