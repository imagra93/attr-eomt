"""Postprocessing for EoMT instance segmentation.

EoMT emits mask-classification output (Mask2Former-style): per-query class logits
``(Q, C+1)`` and per-query mask logits ``(Q, h, w)``. We convert that to the
instance contract — ``boxes`` / ``scores`` / ``classes`` / ``masks`` — by taking
the best non-background class per query, weighting its confidence by the mask's
"objectness" (Mask2Former-style), thresholding, upsampling the masks to the
original image, and deriving each box from its mask's extent (EoMT has no
box-regression head).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812

from .config import check_score

#: Bytes of float32 full-resolution mask logits upsampled at once (the masks are binarized chunk by chunk).
_UPSAMPLE_BUDGET = 1 << 28


def _build_aux_result(aux_logits: dict, sel, classes, aux_scopes: dict | None) -> dict:
    """Per-head ``{name: {"ids", "probs"}}`` for the kept queries, class-scope-gated (see :func:`aux_result`)."""
    return aux_result({name: lg[0].float().softmax(dim=-1)[sel] for name, lg in aux_logits.items()}, classes, aux_scopes)


def aux_result(aux_probs: dict, classes, aux_scopes: dict | None) -> dict:
    """Per-head ``{name: {"ids", "probs"}}`` from per-detection probabilities ``{name: (N, ns)}``, class-scope-gated.

    For a class-scoped head (``aux_scopes[name]`` a set of primary class ids), any kept
    detection whose class is out of scope gets ``ids = -1`` (the "not applicable"
    sentinel) and zeroed ``probs`` — the inference side of the hard routing, so
    downstream (plotting / track) can skip heads that don't apply to a class.
    """
    aux_scopes = aux_scopes or {}
    res: dict = {}
    for name, probs in aux_probs.items():
        ids = probs.argmax(dim=-1)
        scope = aux_scopes.get(name)
        if scope is not None and ids.numel():
            out_of_scope = _out_of_scope(classes, scope)
            ids = ids.clone()
            ids[out_of_scope] = -1
            probs = probs.clone()
            probs[out_of_scope] = 0.0
        res[name] = {"ids": ids, "probs": probs}
    return res


def _out_of_scope(classes: torch.Tensor, scope) -> torch.Tensor:
    """Per detection, whether its class is outside a head's ``scope`` (a set of class ids), on the classes' device."""
    return ~torch.isin(classes, torch.tensor(sorted(int(c) for c in scope), device=classes.device, dtype=classes.dtype))


def aux_value_result(aux_values: dict, classes, aux_scopes: dict | None) -> dict:
    """Per regression head ``{name: (N,)}`` real values of the kept detections, class-scope-gated: NaN where a
    class-scoped head does not apply (the regression counterpart of ``ids = -1``)."""
    aux_scopes = aux_scopes or {}
    res: dict = {}
    for name, v in aux_values.items():
        scope = aux_scopes.get(name)
        if scope is not None and v.numel():
            v = v.masked_fill(_out_of_scope(classes, scope), float("nan"))
        res[name] = v
    return res


def boxes_from_masks(masks: torch.Tensor) -> torch.Tensor:
    """Derive ``xyxy`` boxes (pixel coords) from boolean masks ``(N, H, W)``; an empty mask gives zeros.

    Vectorised over the masks (the per-mask ``torch.where`` loop it replaces cost tens of ms per image
    for 100 detections of a 1024 px image).
    """
    n = masks.shape[0]
    boxes = masks.new_zeros((n, 4), dtype=torch.float32)
    if n == 0:
        return boxes
    h, w = masks.shape[-2:]
    rows, cols = masks.any(2), masks.any(1)  # (N, H), (N, W)
    ys = torch.arange(h, device=masks.device)
    xs = torch.arange(w, device=masks.device)
    nonempty = rows.any(1)
    y0 = torch.where(rows, ys, h).min(1).values
    y1 = torch.where(rows, ys, -1).max(1).values + 1
    x0 = torch.where(cols, xs, w).min(1).values
    x1 = torch.where(cols, xs, -1).max(1).values + 1
    boxes = torch.stack([x0, y0, x1, y1], dim=1).to(torch.float32)
    return boxes * nonempty[:, None]


def _canvas(preprocess_meta: dict) -> tuple[int, int]:
    """The ``(height, width)`` of the input a letterboxed photo was predicted on."""
    h, w = preprocess_meta.get("canvas_hw") or (preprocess_meta["input_size"],) * 2
    return int(h), int(w)


def _masks_to_original(mask_logits, orig_h, orig_w, preprocess_meta):
    """Upsample low-res mask logits ``(N, h, w)`` back to the original image size.

    For **stretch** preprocessing (no meta, or ``letterbox=False``) the logits cover
    the whole square input, so we resize straight to ``(orig_h, orig_w)``. For
    **letterbox** we first upscale to the canvas (the square, or what
    :func:`eomt.preprocess.rect_inputs` left of it), crop off the bottom/right
    padding (keeping only the real content region), then resize to the original —
    exactly inverting :func:`eomt.preprocess.preprocess_numpy`.
    """
    if preprocess_meta and preprocess_meta.get("letterbox"):
        ch, cw = (int(v) for v in preprocess_meta["content_hw"])
        canvas = F.interpolate(
            mask_logits.unsqueeze(0), size=_canvas(preprocess_meta), mode="bilinear", align_corners=False
        )[0]
        content = canvas[:, :ch, :cw]
        return F.interpolate(
            content.unsqueeze(0), size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )[0]
    return F.interpolate(
        mask_logits.unsqueeze(0), size=(orig_h, orig_w), mode="bilinear", align_corners=False
    )[0]


def masks_to_original(mask_logits: torch.Tensor, orig_h: int, orig_w: int, preprocess_meta, mask_thresh: float):
    """Boolean masks ``(N, orig_h, orig_w)`` of mask logits ``(N, h, w)``: upsampled as :func:`_masks_to_original` does,
    a chunk of masks at a time (a hundred float masks of a 12 MP photo would take ~5 GB), and binarized on the logits
    (``sigmoid(x) > t`` is ``x > logit(t)``: no full-resolution sigmoid)."""
    out = torch.empty((mask_logits.shape[0], orig_h, orig_w), dtype=torch.bool, device=mask_logits.device)
    t = min(max(float(mask_thresh), 0.0), 1.0)
    cut = -math.inf if t <= 0 else math.inf if t >= 1 else math.log(t / (1 - t))
    canvas = math.prod(_canvas(preprocess_meta)) if preprocess_meta and preprocess_meta.get("letterbox") else 0
    chunk = max(1, _UPSAMPLE_BUDGET // (4 * max(orig_h * orig_w, canvas)))
    for i in range(0, mask_logits.shape[0], chunk):
        out[i:i + chunk] = _masks_to_original(mask_logits[i:i + chunk], orig_h, orig_w, preprocess_meta) > cut
    return out


def boxes_to_original(
    boxes_cxcywh: torch.Tensor, orig_h: int, orig_w: int, preprocess_meta: dict | None
) -> torch.Tensor:
    """Map normalized ``cxcywh`` box preds (of the model's input) to ``xyxy`` original pixels.

    Inverts :func:`eomt.preprocess.preprocess_numpy` exactly as :func:`_masks_to_original`
    does for masks: for **letterbox** the boxes are scaled to the input's pixels, then the
    top-left content region is rescaled to the original size (padding is bottom/right, so
    box origins need no shift); for **stretch** the normalized coords map straight onto the
    original dimensions.
    """
    from .box_loss import box_cxcywh_to_xyxy

    xyxy = box_cxcywh_to_xyxy(boxes_cxcywh).clone()  # normalized [0,1]
    if preprocess_meta and preprocess_meta.get("letterbox"):
        size = int(preprocess_meta["input_size"])
        ch, cw = (int(v) for v in preprocess_meta["content_hw"])
        ih, iw = preprocess_meta.get("canvas_hw") or (size, size)  # the model's input: the square, or a photo's own
        xyxy *= xyxy.new_tensor([iw, ih, iw, ih])  # -> its pixels
        xyxy[:, [0, 2]] *= orig_w / cw
        xyxy[:, [1, 3]] *= orig_h / ch
    else:
        xyxy[:, [0, 2]] *= orig_w
        xyxy[:, [1, 3]] *= orig_h
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, orig_w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, orig_h)
    return xyxy


def postprocess_detection(
    output: dict,
    conf_thres: float,
    original_size: tuple[int, int],
    *,
    max_det: int = 100,
    preprocess_meta: dict | None = None,
    aux_scopes: dict | None = None,
    score: str = "quality",
) -> dict:
    """Convert raw EoMT **detection** output to the canonical instance dict (no masks).

    Args:
        output: ``{"pred_boxes": (1, Q, 4) normalized cxcywh,
                   "class_queries_logits": (1, Q, C+1)}``, and ``"quality_logits": (1, Q)`` with a box-quality head.
        conf_thres: minimum score to keep a query.
        original_size: ``(width, height)`` of the source image.
        max_det: cap on returned detections; they are returned highest score first.
        preprocess_meta: letterbox/stretch metadata from
            :func:`eomt.preprocess.preprocess_numpy` (used to map boxes back).
        score: ``"quality"``, the class probability times the predicted box IoU (the class probability for a model
            without the box-quality head); ``"class"`` and ``"presence"``, the class probability.

    Returns:
        ``{"num_detections", "boxes": (N,4) xyxy original px, "scores": (N,),
        "classes": (N,), "query_idx": (N,)}``, where ``query_idx`` holds the kept
        query indices into ``[0, Q)`` — the mapping back to per-query embeddings. If the model has secondary heads, ``output`` also carries
        ``"aux_queries_logits": {name: (1, Q, ns)}`` and the result gains
        ``"aux": {name: {"ids": (N,), "probs": (N, ns)}}`` for the same kept queries; regression heads
        (``"aux_queries_values"``) give ``"aux_values": {name: (N,)}`` in real units.
    """
    pred_boxes = output["pred_boxes"][0].float()  # (Q, 4) cxcywh in [0,1]
    class_logits = output["class_queries_logits"][0].float()  # (Q, C+1)
    aux_logits = output.get("aux_queries_logits")
    aux_values = output.get("aux_queries_values")

    quality = output.get("quality_logits")
    scores, classes = query_scores(class_logits, None, None if quality is None else quality[0], score=score)

    orig_w, orig_h = original_size
    sel = (scores >= conf_thres).nonzero(as_tuple=True)[0]
    sel = sel[scores[sel].sort(descending=True, stable=True).indices[:max_det]]  # highest score first, always

    scores, classes = scores[sel], classes[sel]
    boxes = boxes_to_original(pred_boxes[sel], orig_h, orig_w, preprocess_meta)
    result = {
        "num_detections": int(scores.numel()),
        "boxes": boxes,
        "scores": scores,
        "classes": classes.long(),
        "query_idx": sel,
    }
    if aux_logits is not None:
        result["aux"] = _build_aux_result(aux_logits, sel, classes, aux_scopes)
    if aux_values is not None:
        result["aux_values"] = aux_value_result({n: v[0].float()[sel] for n, v in aux_values.items()}, classes, aux_scopes)
    return result


def slice_batch(output: dict, b: int) -> dict:
    """Photo ``b`` of a batched model output, in the batch-of-one layout :func:`postprocess_instance` reads."""
    return {
        k: v[b:b + 1] if torch.is_tensor(v) else {n: t[b:b + 1] for n, t in v.items()}
        for k, v in output.items()
        if torch.is_tensor(v) or isinstance(v, dict)
    }


def is_iou_aware(model) -> bool:
    """Whether ``model`` was trained with the class target ``(1 + mask IoU) / 2`` (``iou_aware_cls``): what the
    ``presence`` score takes back out (:func:`query_scores`). False for a model, or a wrapper of one, that does not
    say, and for one trained with the MAL class loss (``mal_gamma``), whose target ``IoU ** gamma`` has no floor to
    divide by: its ``presence`` is the class probability."""
    weights = getattr(model, "loss_weights", None) or {}
    return bool(weights.get("iou_aware_cls", False)) and not float(weights.get("mal_gamma", 0.0) or 0.0) > 0


def query_scores(class_logits, mask_logits, quality_logits, mask_thresh: float = 0.5, score: str = "quality",
                 iou_aware: bool = False):
    """Per-query ``(scores, classes)`` ``(Q,)`` of one image, from ``class_logits`` ``(Q, C+1)``, ``mask_logits``
    ``(Q, h, w)`` (None: boxes, whose quality without a head for it is 1) and ``quality_logits`` ``(Q,)`` or None. ``score`` (:data:`eomt.config.SCORES`): ``"quality"``, the
    best non-background class probability times the mask score; ``"class"``, that probability alone; ``"presence"``,
    how likely the object is there whatever its mask: ``2p / (1 + q)`` (at most 1) for a model trained with the class
    target ``(1 + mask IoU) / 2`` (``iou_aware``, :func:`is_iou_aware`) that predicts that IoU (``q``), the class
    probability for any other."""
    # Last column is the "no-object" class — drop it.
    cls_scores, classes = class_logits.float().softmax(dim=-1)[:, :-1].max(dim=-1)  # (Q,)
    if check_score(score) != "quality":
        if score == "presence" and iou_aware and quality_logits is not None:
            # the class target of a matched query was (1 + IoU) / 2: dividing by it with the predicted IoU leaves
            # the probability that there is an object at all
            cls_scores = (2.0 * cls_scores / (1.0 + quality_logits.float().sigmoid())).clamp(max=1.0)
        return cls_scores, classes

    # Mask2Former-style score: weight the class confidence by mask "objectness"
    # (mean sigmoid over the binarized region), computed on the low-res logits.
    # This ranks crisp, confident masks above diffuse ones and lifts mAP. A model with a
    # mask-quality head weights it by the predicted mask IoU instead (Mask Scoring R-CNN).
    if quality_logits is not None:
        mask_scores = quality_logits.float().sigmoid()
    elif mask_logits is None:
        return cls_scores, classes
    else:
        mask_prob = mask_logits.float().sigmoid()  # (Q, h, w)
        binar = mask_prob > mask_thresh
        mask_scores = (mask_prob * binar).flatten(1).sum(1) / (binar.flatten(1).sum(1) + 1e-6)
    return cls_scores * mask_scores, classes


def postprocess_instance(
    output: dict,
    conf_thres: float,
    original_size: tuple[int, int],
    *,
    max_det: int = 100,
    mask_thresh: float = 0.5,
    min_mask_area: float = 0.0,
    preprocess_meta: dict | None = None,
    aux_scopes: dict | None = None,
    score: str = "quality",
    iou_aware: bool = False,
) -> dict:
    """Convert raw EoMT output to the canonical instance-seg dict.

    Args:
        output: ``{"masks_queries_logits": (1, Q, h, w),
                   "class_queries_logits": (1, Q, C+1)}``.
        conf_thres: minimum score to keep a query.
        score, iou_aware: what the score is (:func:`query_scores`).
        original_size: ``(width, height)`` of the source image.
        max_det: cap on returned instances; they are returned highest score first.
        mask_thresh: sigmoid threshold for binarizing masks.
        min_mask_area: drop binarized masks smaller than this many pixels (in the
            original image). ``0`` (default) keeps every non-empty mask — raise it
            to suppress speck false-positives on small-object data.
        preprocess_meta: letterbox/stretch metadata from
            :func:`eomt.preprocess.preprocess_numpy`; when it marks a letterbox the
            padding is cropped before resizing masks back to the original size.

    Returns:
        ``{"num_detections", "boxes": (N,4), "scores": (N,), "classes": (N,),
        "masks": (N,H,W), "query_idx": (N,)}``, where ``query_idx`` holds the kept
        query indices into ``[0, Q)`` — the mapping back to per-query embeddings. If the model has secondary heads, ``output`` also
        carries ``"aux_queries_logits": {name: (1, Q, ns)}`` and the result gains
        ``"aux": {name: {"ids": (N,), "probs": (N, ns)}}`` for the same kept queries; regression heads
        (``"aux_queries_values"``) give ``"aux_values": {name: (N,)}`` in real units.
    """
    mask_logits = output["masks_queries_logits"][0].float()  # (Q, h, w)
    aux_logits = output.get("aux_queries_logits")  # {name: (1, Q, ns)} or None
    aux_values = output.get("aux_queries_values")  # {name: (1, Q)} real values of the regression heads, or None
    quality = output.get("quality_logits")
    scores, classes = query_scores(
        output["class_queries_logits"][0], mask_logits, None if quality is None else quality[0], mask_thresh,
        score=score, iou_aware=iou_aware,
    )

    orig_w, orig_h = original_size
    sel = (scores >= conf_thres).nonzero(as_tuple=True)[0]  # indices into Q
    sel = sel[scores[sel].sort(descending=True, stable=True).indices[:max_det]]  # highest score first, always

    scores, classes = scores[sel], classes[sel]
    masks = masks_to_original(mask_logits[sel], orig_h, orig_w, preprocess_meta, mask_thresh)  # (N, H, W) bool

    # Drop tiny masks (speck false-positives) at the original resolution. Keep the
    # selection indices ``sel`` aligned so the aux heads index the same instances.
    if min_mask_area > 0:
        keep = masks.flatten(1).sum(1) >= min_mask_area
        scores, classes, masks, sel = scores[keep], classes[keep], masks[keep], sel[keep]

    boxes = boxes_from_masks(masks)
    result = {
        "num_detections": int(scores.numel()),
        "boxes": boxes,
        "scores": scores,
        "classes": classes.long(),
        "masks": masks,
        "query_idx": sel,
    }
    if aux_logits is not None:
        result["aux"] = _build_aux_result(aux_logits, sel, classes, aux_scopes)
    if aux_values is not None:
        result["aux_values"] = aux_value_result({n: v[0].float()[sel] for n, v in aux_values.items()}, classes, aux_scopes)
    return result
