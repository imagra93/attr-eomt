"""Pure-PyTorch DETR-style detection loss: Hungarian matcher + L1/GIoU + class CE.

The detection counterpart to :mod:`eomt.loss` (the mask-classification stack). It
keeps the **same** query→GT assignment machinery — a Hungarian matcher exposed as
``DetectionLoss.matcher`` with a ``(geometry, class_queries_logits, geom_labels,
class_labels)`` signature and the same list-of-``(src, tgt)`` return — so
:func:`eomt.aux_cls.match_queries` can drive attribute supervision identically for
the box head. The only difference from :mod:`eomt.loss` is the geometry term: per-query
mask BCE + dice is replaced by per-query box **L1 + GIoU** (DETR's box loss).

All boxes here are normalized ``cxcywh`` in ``[0, 1]`` (the box head emits sigmoid
``cxcywh``; the detection dataset stores GT the same way), so no image size is needed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from .loss import solve_assignments


def box_cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    """``(..., 4)`` boxes from center form ``(cx, cy, w, h)`` to corner form ``(x1, y1, x2, y2)``."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def _box_area(boxes: Tensor) -> Tensor:
    return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)


def box_iou(boxes1: Tensor, boxes2: Tensor) -> tuple[Tensor, Tensor]:
    """Pairwise IoU and union between two sets of ``xyxy`` boxes ``([N,4], [M,4])``."""
    area1 = _box_area(boxes1)
    area2 = _box_area(boxes2)
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp(min=1e-6)
    return iou, union


def paired_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """The IoU of each pair of two lists of ``xyxy`` boxes ``(N, 4)``."""
    wh = (torch.min(boxes1[:, 2:], boxes2[:, 2:]) - torch.max(boxes1[:, :2], boxes2[:, :2])).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    return inter / (_box_area(boxes1) + _box_area(boxes2) - inter).clamp(min=1e-9)


def generalized_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Pairwise GIoU between two sets of ``xyxy`` boxes (DETR's enclosing-box variant)."""
    iou, union = box_iou(boxes1, boxes2)
    lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    area = wh[..., 0] * wh[..., 1]
    return iou - (area - union) / area.clamp(min=1e-6)


def share_inside(boxes: Tensor, region: Tensor) -> Tensor:
    """The share of the area of each of ``boxes`` ``(N, 4)`` (``xyxy``, in pixels of ``region``) that lies in ``region``
    ``(H, W)`` (1: in it), read at the nearest pixel edges; 0 for a box without area."""
    h, w = region.shape
    total = F.pad(region.double().cumsum(0).cumsum(1), (1, 0, 1, 0))  # [y, x]: what is above and to the left of an edge
    x0, y0, x1, y1 = boxes.round().long().unbind(-1)
    (x0, x1), (y0, y1) = (e.clamp(0, w) for e in (x0, x1)), (e.clamp(0, h) for e in (y0, y1))
    inside = total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]
    return (inside / ((x1 - x0) * (y1 - y0)).clamp(min=1)).float()


def masks_to_norm_boxes(masks: Tensor, thresh: float = 0.1) -> Tensor:
    """Tight boxes of ``(N, H, W)`` instance masks as normalized ``cxcywh`` ``(N, 4)`` in ``[0, 1]``.

    A pixel belongs to the instance when its (possibly soft, area-averaged) value exceeds ``thresh``;
    a thin or tiny instance can have no pixel above 0.5 after resizing, which is why the threshold is
    low. An instance with no pixel above it falls back to a one-pixel box at its strongest pixel, so
    every row is a valid box. Edges are pixel edges (``x1`` is the last column + 1).
    """
    n, h, w = masks.shape
    if n == 0:
        return masks.new_zeros((0, 4), dtype=torch.float32)
    m = masks > thresh
    empty = ~m.flatten(1).any(1)
    if empty.any():  # fallback: the strongest pixel
        peak = masks.flatten(1).argmax(1)
        fix = torch.zeros_like(m.flatten(1))
        fix[torch.arange(n, device=m.device), peak] = True
        m = torch.where(empty[:, None, None], fix.view(n, h, w), m)
    ys = torch.arange(h, device=m.device)
    xs = torch.arange(w, device=m.device)
    rows, cols = m.any(2), m.any(1)  # (N, H), (N, W)
    big = max(h, w) + 1
    y0 = torch.where(rows, ys, big).min(1).values
    y1 = torch.where(rows, ys, -1).max(1).values + 1
    x0 = torch.where(cols, xs, big).min(1).values
    x1 = torch.where(cols, xs, -1).max(1).values + 1
    boxes = torch.stack([(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h], dim=1)
    return boxes.to(torch.float32)


class DetectionHungarianMatcher(nn.Module):
    """1-to-1 assignment between queries and GT boxes via class + L1 + GIoU cost."""

    def __init__(self, cost_class: float = 1.0, cost_bbox: float = 1.0, cost_giou: float = 1.0):
        super().__init__()
        if cost_class == 0 and cost_bbox == 0 and cost_giou == 0:
            raise ValueError("All costs can't be 0")
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    @torch.no_grad()
    def costs(self, pred_boxes: Tensor, class_queries_logits: Tensor, box_labels: list[Tensor],
              class_labels: list[Tensor]) -> list[Tensor]:
        """Each photo's cost matrix ``(Q, num_tgt)``."""
        costs = []
        for i in range(pred_boxes.shape[0]):
            # Cost math in fp32: cdist/GIoU are not implemented for fp16 on CUDA, and the matcher is called both inside
            # autocast (training) and outside it (eval/aux), where the tensors stay half.
            tgt_boxes = box_labels[i].to(device=pred_boxes.device, dtype=torch.float32)
            pred_probs = class_queries_logits[i].float().softmax(-1)  # [Q, C+1]
            out_boxes = pred_boxes[i].float()  # [Q, 4]
            if tgt_boxes.numel() == 0:
                costs.append(out_boxes.new_zeros((out_boxes.shape[0], 0)))
                continue
            cost_class = -pred_probs[:, class_labels[i]]  # [Q, num_tgt]
            cost_bbox = torch.cdist(out_boxes, tgt_boxes, p=1)  # [Q, num_tgt]
            cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_boxes), box_cxcywh_to_xyxy(tgt_boxes))
            costs.append(self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou)
        return costs

    def forward(self, pred_boxes: Tensor, class_queries_logits: Tensor, box_labels: list[Tensor],
                class_labels: list[Tensor]) -> list[tuple[Tensor, Tensor]]:
        return solve_assignments(self.costs(pred_boxes, class_queries_logits, box_labels, class_labels))


class DetectionLoss(nn.Module):
    """DETR-style detection loss (class CE + box L1 + GIoU), matching EoMTLoss's API.

    ``weight_dict`` carries ``{"loss_cross_entropy", "loss_bbox", "loss_giou"}``; the
    matcher reuses ``class_weight`` (from the config) and the L1/GIoU weights from
    ``weight_dict``. ``forward`` returns the three *unweighted* loss terms and the matching — the caller
    (``EoMTEncoder.get_loss_dict``) applies ``weight_dict``, exactly as for the mask loss.
    """

    def __init__(self, config, weight_dict: dict[str, float]):
        super().__init__()
        self.num_labels = config.num_labels
        self.eos_coef = config.no_object_weight
        empty_weight = torch.ones(self.num_labels + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

        self.matcher = DetectionHungarianMatcher(
            cost_class=config.class_weight,
            cost_bbox=weight_dict["loss_bbox"],
            cost_giou=weight_dict["loss_giou"],
        )

    def _get_predictions_permutation_indices(self, indices):
        batch_indices = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        predictions_indices = torch.cat([src for (src, _) in indices])
        return batch_indices, predictions_indices

    @torch.no_grad()
    def negative_weights(self, pred_boxes: Tensor, ignore_masks: list[Tensor | None] | None, neg_weight: Tensor | None,
                         inside: float = 0.5) -> Tensor | None:
        """As :meth:`eomt.loss.EoMTLoss.negative_weights`: ``(B, Q)`` weights of the "no object" term of every query, 0
        for one whose predicted box has at least ``inside`` of its area in the photo's ignore region."""
        if ignore_masks is None and neg_weight is None:
            return None
        w = torch.ones(pred_boxes.shape[:2], device=pred_boxes.device)
        if neg_weight is not None:
            w = w * neg_weight.to(w).view(-1, 1)
        for i, region in enumerate(ignore_masks or ()):
            if region is not None:
                side = pred_boxes.new_tensor(region.shape[::-1], dtype=torch.float32).repeat(2)
                boxes = box_cxcywh_to_xyxy(pred_boxes[i].float()) * side
                w[i] = w[i] * (share_inside(boxes, region.to(w)) < inside).to(w)
        return w

    def loss_labels(self, class_queries_logits, class_labels, indices, negatives: Tensor | None = None) -> dict[str, Tensor]:
        """Class CE. ``negatives`` ``(B, Q)`` scales the "no object" term of each unmatched query
        (:meth:`negative_weights`); the normalisation stays that of the full loss."""
        pred_logits = class_queries_logits
        batch_size, num_queries, _ = pred_logits.shape
        idx = self._get_predictions_permutation_indices(indices)
        target_classes_o = torch.cat(
            [target[j] for target, (_, j) in zip(class_labels, indices)]
        ).to(pred_logits.device)
        target_classes = torch.full(
            (batch_size, num_queries), fill_value=self.num_labels, dtype=torch.int64,
            device=pred_logits.device,
        )
        target_classes[idx] = target_classes_o
        if negatives is None:
            criterion = nn.CrossEntropyLoss(weight=self.empty_weight)
            return {"loss_cross_entropy": criterion(pred_logits.transpose(1, 2), target_classes)}
        weight, kept = self.empty_weight[target_classes], negatives.to(pred_logits.device, torch.float32).clone()
        kept[idx] = 1.0  # the matched ones
        loss = F.cross_entropy(pred_logits.float().transpose(1, 2), target_classes, reduction="none")
        return {"loss_cross_entropy": (weight * kept * loss).sum() / weight.sum()}

    def loss_boxes(self, pred_boxes, box_labels, indices, num_boxes) -> dict[str, Tensor]:
        idx = self._get_predictions_permutation_indices(indices)
        src_boxes = pred_boxes[idx].float()  # [N, 4] cxcywh, fp32 under autocast too
        tgt_boxes = torch.cat(
            [t[j] for t, (_, j) in zip(box_labels, indices)]
        ).to(src_boxes)  # [N, 4] cxcywh
        if src_boxes.numel() == 0:  # no matched query this batch — keep graph alive
            zero = pred_boxes.sum() * 0.0
            return {"loss_bbox": zero, "loss_giou": zero}

        loss_bbox = F.l1_loss(src_boxes, tgt_boxes, reduction="sum") / num_boxes
        giou = generalized_box_iou(
            box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes)
        ).diagonal()
        loss_giou = (1 - giou).sum() / num_boxes
        return {"loss_bbox": loss_bbox, "loss_giou": loss_giou}

    def loss_maps(self, maps: Tensor, box_labels, indices, num_boxes) -> dict[str, Tensor]:
        """What each matched query marks on its map ``(B, Q, h, w)`` (logits), from its box alone (BoxInst's projection
        loss): the highest logit of every column is on where the box spans it and off elsewhere (BCE and dice), the
        rows alike, and every cell outside the box is off."""
        idx = self._get_predictions_permutation_indices(indices)
        m = maps[idx].float()
        if m.numel() == 0:
            return {"loss_map": maps.sum() * 0.0}
        (x0, y0, x1, y1), (h, w) = box_cxcywh_to_xyxy(
            torch.cat([t[j] for t, (_, j) in zip(box_labels, indices)]).to(m)).unbind(-1), m.shape[-2:]
        loss, on = 0.0, []
        for lo, hi, n, line in ((x0, x1, w, m.amax(1)), (y0, y1, h, m.amax(2))):
            cell = torch.arange(n, device=m.device, dtype=m.dtype)
            target = (torch.minimum(hi[:, None] * n, cell + 1) - torch.maximum(lo[:, None] * n, cell)).clamp(0, 1)
            p = line.sigmoid()
            loss = loss + 0.5 * F.binary_cross_entropy_with_logits(line, target, reduction="none").mean(1)
            loss = loss + 0.5 * (1 - (2 * (p * target).sum(1) + 1) / (p.sum(1) + target.sum(1) + 1))
            on.append(target > 0)
        outside = ~(on[0][:, None, :] & on[1][:, :, None])
        loss = loss + (F.softplus(m) * outside).flatten(1).mean(1)
        return {"loss_map": loss.sum() / num_boxes}

    def get_num_boxes(self, class_labels, device) -> Tensor:
        num = sum(len(c) for c in class_labels)
        return torch.clamp(torch.as_tensor(num, dtype=torch.float, device=device), min=1)

    def forward(
        self,
        masks_queries_logits: Tensor,  # unused; kept for signature symmetry with EoMTLoss
        class_queries_logits: Tensor,
        mask_labels: list[Tensor],  # actually box_labels (cxcywh) for the detect family
        class_labels: list[Tensor],
        indices: list[tuple[Tensor, Tensor]] | None = None,  # the matching, already made (loss.match_predictions)
        pred_quality: Tensor | None = None,  # (B, Q) box-quality logits: adds loss_quality, as EoMTLoss's
        maps: Tensor | None = None,  # (B, Q, h, w) logits the boxes come from: adds loss_map (:meth:`loss_maps`)
        ignore_masks: list[Tensor | None] | None = None,  # partial labels (:meth:`negative_weights`)
        neg_weight: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], list]:
        pred_boxes, box_labels = masks_queries_logits, mask_labels
        if indices is None:
            indices = self.matcher(pred_boxes, class_queries_logits, box_labels, class_labels)
        num_boxes = self.get_num_boxes(class_labels, device=class_queries_logits.device)
        losses = {
            **self.loss_boxes(pred_boxes, box_labels, indices, num_boxes),
            **self.loss_labels(class_queries_logits, class_labels, indices,
                               self.negative_weights(pred_boxes, ignore_masks, neg_weight)),
        }
        if maps is not None:
            losses.update(self.loss_maps(maps, box_labels, indices, num_boxes))
        if pred_quality is not None:
            idx = self._get_predictions_permutation_indices(indices)
            pred = pred_quality[idx].float()
            if pred.numel():
                gt = torch.cat([t[j] for t, (_, j) in zip(box_labels, indices)]).to(pred)
                iou = paired_box_iou(box_cxcywh_to_xyxy(pred_boxes[idx].detach().float()), box_cxcywh_to_xyxy(gt))
                losses["loss_quality"] = F.binary_cross_entropy_with_logits(pred, iou, reduction="sum") / num_boxes
            else:
                losses["loss_quality"] = pred_quality.sum() * 0.0
        return losses, indices
