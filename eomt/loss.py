"""Pure-PyTorch EoMT loss: Hungarian matcher + mask BCE/dice + class CE.

A reimplementation of ``transformers.models.eomt.modeling_eomt``'s loss stack (``EomtHungarianMatcher`` /
``EomtLoss``) with no dependency on the transformers *model code* — only ``scipy`` (already a project dep) and
``torch``. Deliberate deviations:

* **Mask terms.** Matching is dense and deterministic: every query is scored on every cell of the mask-logit grid
  against the GT area-averaged onto it (:func:`grid_targets`). The reference scores 12,544 random points instead, one
  per ~33 px^2 at a 644 px input, so an instance of a few dozen pixels often got no point and its assigned query changed
  from one draw to the next. The mask loss of the matched queries has two parts with different jobs: dice on every GT
  pixel against the logits bilinearly upsampled to the GT resolution (:func:`upsample_logits`, as inference reads
  them), so every instance is supervised however small; and the reference's BCE on 12,544 points, three quarters of
  them where the prediction is least certain (:func:`uncertain_points`), which concentrates it on the boundaries.
* ``get_num_masks`` counts the instances of this process's batch: on several GPUs each process normalises by its own
  count (the reference all-reduces it), and DistributedDataParallel averages the gradients.
* **Partial labels** (:mod:`eomt.data.subjects`). ``ignore_masks`` (one map per photo, 1 = leave out) spare the
  unmatched queries whose mask lies mostly inside an ignore region the "no object" class loss, and ``neg_weight`` (one
  value per photo) scales that loss for every unmatched query of the photo: 0 for a photo whose annotations list only
  some of its instances, so nothing unannotated is taught as background. Matched queries are untouched.

The matcher is exposed as ``EoMTLoss.matcher`` with the ``(masks_queries_logits, class_queries_logits, mask_labels,
class_labels)`` -> list-of-(src, tgt) signature that :func:`eomt.aux_cls.match_queries` calls; the loss also returns the
matching it used.

A training step supervises several predictions (deep supervision: one per query block and the final one) against the
same targets: :class:`MaskTargets` prepares the GT once for all of them, and :func:`match_predictions` solves all their
assignments with one wait for the GPU.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn


def upsample_logits(logits: Tensor, size) -> Tensor:
    """Mask logits ``(N, h, w)`` bilinearly upsampled to the GT resolution ``size``, as inference reads them."""
    if tuple(logits.shape[-2:]) == tuple(size):
        return logits
    return F.interpolate(logits[:, None], size=tuple(size), mode="bilinear", align_corners=False)[:, 0]


def sample_point(features: Tensor, coords: Tensor) -> Tensor:
    """Bilinear samples of ``features`` ``(N, C, H, W)`` at ``coords`` ``(N, P, 2)`` in [0, 1] -> ``(N, C, P)``."""
    return F.grid_sample(features, 2.0 * coords[:, :, None].to(features.dtype) - 1.0, align_corners=False)[..., 0]


@torch.no_grad()
def uncertain_points(logits: Tensor, num_points: int = 12544, oversample: float = 3.0, importance: float = 0.75,
                     boxes: Tensor | None = None, near: float = 0.0) -> Tensor:
    """PointRend importance sampling: ``importance`` of the points where ``|logit|`` is smallest among ``oversample`` x
    as many random candidates, the rest uniform. ``logits`` ``(N, 1, h, w)`` -> coords ``(N, num_points, 2)``. With
    ``boxes`` ``(N, 4)`` (xyxy in [0, 1]), the share ``near`` of the candidates and of the rest is drawn in each one's."""
    n = logits.shape[0]
    k = int(importance * num_points)

    def draw(m: int) -> Tensor:
        points = torch.rand(n, m, 2, device=logits.device)
        if boxes is not None and near > 0:
            first = points[:, :int(near * m)]
            first.mul_(boxes[:, None, 2:] - boxes[:, None, :2]).add_(boxes[:, None, :2])
        return points

    cand = draw(int(num_points * oversample))
    idx = (-sample_point(logits, cand)[:, 0].abs()).topk(k, dim=1).indices
    picked = torch.gather(cand, 1, idx[..., None].expand(-1, -1, 2))
    return torch.cat([picked, draw(num_points - k)], dim=1)


def grid_targets(masks: Tensor, size) -> Tensor:
    """GT masks ``(N, H, W)`` area-averaged onto the ``size`` mask-logit grid: the share of each cell an instance covers.

    Every instance keeps its whole mass however small (one of 15 px, of 644, takes ~1.2 cells of a 184 x 184 grid).
    """
    size = tuple(size)
    if masks.shape[0] == 0:
        return masks.new_zeros((0, *size), dtype=torch.float32)
    return F.interpolate(masks[:, None].float(), size=size, mode="area")[:, 0]


class GtMasks:
    """GT masks ``(N, H, W)`` and what the mask losses read of them, each made once."""

    def __init__(self, masks: Tensor):
        self.masks = masks.float()
        self.flat = self.masks.flatten(1)  # (N, H * W)

    def __len__(self) -> int:
        return self.masks.shape[0]

    @cached_property
    def mass(self) -> Tensor:
        """The sum of each (soft) mask."""
        return self.flat.sum(-1)

    @cached_property
    def binary(self) -> Tensor:
        """``(N, H * W)`` bool: a soft GT binarised at half its peak, as the attribute gate does."""
        return self.flat >= (0.5 * self.flat.amax(1)).clamp(min=1e-6)[:, None]

    @cached_property
    def area(self) -> Tensor:
        """The pixels of each binary mask."""
        return self.binary.sum(1)

    @cached_property
    def around(self) -> Tensor:
        """``(N, 4)`` xyxy in [0, 1]: the box of each mask at twice its size, and 4 px or more past it."""
        h, w = self.masks.shape[-2:]
        sides = []
        for axis, size in ((1, w), (2, h)):
            at, here = torch.arange(size, device=self.masks.device), (self.masks > 0).any(axis)
            lo = torch.where(here, at, size).amin(1)
            hi = torch.where(here, at + 1, 0).amax(1)
            margin = ((hi - lo) / 2).clamp(min=4)
            sides.append(((lo - margin).clamp(min=0) / size, (hi + margin).clamp(max=size) / size))
        (x0, x1), (y0, y1) = sides
        return torch.stack([x0, y0, x1, y1], 1)

    @torch.no_grad()
    def iou(self, pred: Tensor) -> Tensor:
        """IoU of each prediction (mask logits at the GT resolution, ``(N, H * W)``; inside: > 0) with its GT."""
        pred = pred > 0
        inter = (pred & self.binary).sum(1)
        return inter.float() / (pred.sum(1) + self.area - inter).float().clamp(min=1)


class MaskTargets:
    """The GT masks of a batch, one ``(G, H, W)`` tensor per photo, prepared once for all the predictions a step
    supervises: on each mask-logit grid for the matching (:meth:`cells`), and as :class:`GtMasks` for the losses."""

    def __init__(self, mask_labels: list[Tensor]):
        self.labels = list(mask_labels)
        self._cells: dict[tuple, list[tuple[Tensor, Tensor]]] = {}

    @classmethod
    def of(cls, mask_labels) -> MaskTargets:
        return mask_labels if isinstance(mask_labels, cls) else cls(mask_labels)

    def __len__(self) -> int:
        return sum(len(m) for m in self.labels)

    def cells(self, grid, device) -> list[tuple[Tensor, Tensor]]:
        """Per photo, its GT on the ``grid`` (:func:`grid_targets`), ``(G, cells)``, and the sum of each ``(G,)``."""
        grid = tuple(grid)
        if grid not in self._cells:
            flat = [grid_targets(m, grid).flatten(1).to(device) for m in self.labels]
            self._cells[grid] = [(c, c.sum(-1)) for c in flat]
        return self._cells[grid]

    @cached_property
    def all(self) -> GtMasks:
        return GtMasks(torch.cat(self.labels))

    def matched(self, indices) -> GtMasks:
        """The GT of the matched pairs ``indices`` (``(src, tgt)`` per photo), in their order."""
        return GtMasks(torch.cat([m[j.to(m.device)] for m, (_, j) in zip(self.labels, indices)]))


def pair_wise_dice_loss(inputs: Tensor, labels: Tensor, labels_mass: Tensor) -> Tensor:
    """Dice loss of every (mask logits, GT) pair, ``(Q, cells)`` x ``(G, cells)`` -> ``(Q, G)``; ``labels_mass``: the
    sum of each GT."""
    inputs = inputs.sigmoid()
    numerator = 2 * torch.matmul(inputs, labels.T)
    denominator = inputs.sum(-1)[:, None] + labels_mass[None, :]
    return 1 - (numerator + 1) / (denominator + 1)


def pair_wise_sigmoid_cross_entropy_loss(inputs: Tensor, labels: Tensor) -> Tensor:
    """Mean BCE of every (mask logits, GT) pair, as :func:`pair_wise_dice_loss`. With logits ``x`` and a target ``y``
    the BCE is ``softplus(x) - x y``: a sum per query and one product, not a product for each sign."""
    return (F.softplus(inputs).sum(1)[:, None] - torch.matmul(inputs, labels.T)) / inputs.shape[1]


def dice_loss(inputs: Tensor, labels: Tensor, labels_mass: Tensor, num_masks) -> Tensor:
    probs = inputs.sigmoid()
    numerator = 2 * (probs * labels).sum(-1)
    denominator = probs.sum(-1) + labels_mass
    return (1 - (numerator + 1) / (denominator + 1)).sum() / num_masks


def sigmoid_cross_entropy_loss(inputs: Tensor, labels: Tensor, num_masks) -> Tensor:
    return F.binary_cross_entropy_with_logits(inputs, labels, reduction="none").mean(1).sum() / num_masks


def solve_assignments(costs: list[Tensor]) -> list[tuple[Tensor, Tensor]]:
    """Hungarian assignment of each cost matrix ``(queries, targets)``: its ``(src, tgt)`` pairs, in the order of the
    targets. On the costs' device, with ONE device-to-host copy for all of them (one per image would wait for the GPU
    once per image) and one non-blocking copy of all the indices back: indices on the CPU would make every CUDA tensor
    they index wait for the GPU."""
    pairs = []
    for c in _on_host(costs):
        tgt, src = linear_sum_assignment(c.T)  # sorted by its rows: the targets
        pairs.append((src, tgt))
    return _pairs_on(costs[0].device if costs else torch.device("cpu"), pairs)


def _on_host(costs: list[Tensor]) -> list[np.ndarray]:
    """The cost matrices in the host's memory, with one copy for all of them."""
    costs = [torch.nan_to_num(c.float().clamp(-1e10, 1e10), 0) for c in costs]
    flat = torch.cat([c.flatten() for c in costs]).cpu().numpy() if costs else np.zeros(0)
    out, at = [], 0
    for c in costs:
        out.append(flat[at:at + c.numel()].reshape(c.shape))
        at += c.numel()
    return out


def _pairs_on(dev: torch.device, pairs: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[Tensor, Tensor]]:
    """``(src, tgt)`` pairs as tensors on ``dev``, with one copy for all of them."""
    if dev.type != "cuda":
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in pairs]
    sizes = [len(i) for i, _ in pairs]
    host = torch.empty(2 * sum(sizes), dtype=torch.int64, pin_memory=True)
    if sizes and sum(sizes):
        host.copy_(torch.from_numpy(np.concatenate([np.concatenate([i, j]) for i, j in pairs]).astype(np.int64)))
    on_dev = host.to(dev, non_blocking=True)
    out, at = [], 0
    for n in sizes:
        out.append((on_dev[at:at + n], on_dev[at + n:at + 2 * n]))
        at += 2 * n
    return out


def match_predictions(matcher, predictions, targets, class_labels) -> list[list[tuple[Tensor, Tensor]]]:
    """The assignment of every ``(masks or boxes, class logits)`` prediction of a step to the same ``targets``: what
    ``matcher`` gives for each, with one wait for the GPU for all of them."""
    costs = [c for geometry, classes in predictions for c in matcher.costs(geometry, classes, targets, class_labels)]
    pairs, b = solve_assignments(costs), len(class_labels)
    return [pairs[i:i + b] for i in range(0, len(pairs), b)]


def match_clips(matcher, predictions, targets, class_labels, *, inst_ids: list[Tensor], frames: int,
                forgot: list[Tensor | None] | None = None,
                owners: list[dict[int, int]] | None = None) -> list[list[tuple[Tensor, Tensor]]]:
    """:func:`match_predictions` for clips of ``frames`` photos in a row: an instance (``inst_ids``, per photo the
    instance each of its targets is) goes with one query through its clip, as a tracker should have it.

    In the first frame that shows it, it takes the query that suits it best (:class:`HungarianMatcher`), of those no other
    instance of the clip has taken; each supervised prediction may choose its own there, as with a photo, and the final
    one's is the query it keeps. From then on every prediction has it at that query, whatever it costs; while it is out of
    sight that query is of nothing ("no object") and still its own. ``forgot`` ``(clips, Q)`` bool, per frame (None: none):
    the queries that lost their memory before it, whose instances are matched afresh. A negative id: matched in each frame
    on its own. ``owners``, per clip the query each instance has: of the frames before these, if the clip comes in parts;
    updated."""
    costs = _on_host([c for geometry, classes in predictions for c in matcher.costs(geometry, classes, targets, class_labels)])
    b, dev = len(class_labels), predictions[0][1].device
    out: list[list] = [[None] * b for _ in predictions]
    for first in range(0, b, frames):
        owner: dict[int, int] = {} if owners is None else owners[first // frames]  # instance -> its query
        for t in range(frames):
            k = first + t
            if forgot is not None and forgot[t] is not None:
                lost = set(forgot[t][first // frames].nonzero().flatten().tolist())
                for i in [i for i, q in owner.items() if q in lost]:
                    del owner[i]
            ids = inst_ids[k].tolist()
            known = [j for j, i in enumerate(ids) if i in owner]
            new = [j for j, i in enumerate(ids) if i not in owner]
            free = np.setdiff1d(np.arange(costs[k].shape[0]), list(owner.values()))
            for layer in range(len(predictions)):
                cost = costs[layer * b + k]
                rows, cols = linear_sum_assignment(cost[free][:, new].T) if new else (np.zeros(0, int),) * 2
                tgt = np.array(known + [new[r] for r in rows], dtype=np.int64)
                src = np.array([owner[ids[j]] for j in known] + free[cols].tolist(), dtype=np.int64)
                order = np.argsort(tgt)  # the order of the targets, as the losses take them
                out[layer][k] = (src[order], tgt[order])
            owner.update({ids[j]: int(q) for q, j in zip(*out[-1][k]) if ids[j] >= 0})
    flat = _pairs_on(dev, [p for layer in out for p in layer])
    return [flat[i:i + b] for i in range(0, len(flat), b)]


class HungarianMatcher(nn.Module):
    """1-to-1 assignment between queries and GT masks via class + mask + dice cost (dense, on the logit grid).

    An instance smaller than a grid cell has a near-flat mask cost on the grid, so its class cost picks its query. Scoring
    the masks at the GT's resolution would fix that but nearly doubles the step (all queries x every pixel).
    """

    def __init__(self, cost_class: float = 1.0, cost_mask: float = 1.0, cost_dice: float = 1.0):
        super().__init__()
        if cost_class == 0 and cost_mask == 0 and cost_dice == 0:
            raise ValueError("All costs can't be 0")
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    @torch.no_grad()
    def costs(self, masks_queries_logits: Tensor, class_queries_logits: Tensor, mask_labels: list[Tensor] | MaskTargets,
              class_labels: list[Tensor]) -> list[Tensor]:
        """Each photo's cost matrix ``(Q, G)``."""
        dev = masks_queries_logits.device
        costs = []
        # fp32 costs: under the training autocast the matmuls of the pairwise losses would otherwise run in bf16 and
        # flip near-tied assignments (as Mask2Former's matcher, autocast is off here)
        with torch.autocast(dev.type, enabled=False):
            targets = MaskTargets.of(mask_labels).cells(masks_queries_logits.shape[-2:], dev)
            for i, (target_mask, mass) in enumerate(targets):  # [G, cells], [G]
                pred_probs = class_queries_logits[i].float().softmax(-1)
                cost_class = -pred_probs[:, class_labels[i]]
                pred_mask = masks_queries_logits[i].flatten(1).float()  # [Q, cells]
                cost_mask = pair_wise_sigmoid_cross_entropy_loss(pred_mask, target_mask)
                cost_dice = pair_wise_dice_loss(pred_mask, target_mask, mass)
                costs.append(self.cost_mask * cost_mask + self.cost_class * cost_class + self.cost_dice * cost_dice)
        return costs

    def forward(self, masks_queries_logits: Tensor, class_queries_logits: Tensor,
                mask_labels: list[Tensor] | MaskTargets, class_labels: list[Tensor]) -> list[tuple[Tensor, Tensor]]:
        return solve_assignments(self.costs(masks_queries_logits, class_queries_logits, mask_labels, class_labels))


class EoMTLoss(nn.Module):
    """EoMT mask-classification loss (class CE + mask BCE + dice on the logit grid)."""

    def __init__(self, config):
        super().__init__()
        self.num_labels = config.num_labels
        self.eos_coef = config.no_object_weight
        empty_weight = torch.ones(self.num_labels + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)
        self.matcher = HungarianMatcher(
            cost_class=config.class_weight, cost_dice=config.dice_weight, cost_mask=config.mask_weight
        )
        # IoU-aware class targets: a matched query's class target is (1 + IoU) / 2 of its mask instead of 1, so the score
        # ranks masks by quality; above 0.5, so a matched query stays classified as its GT class (the attribute gate).
        self.iou_aware_cls = bool(getattr(config, "iou_aware_cls", False))
        # MAL (DEIM) on the softmax: with gamma > 0 the matched target is IoU**gamma and each unmatched query's
        # "no object" term is weighted by its objectness**gamma (:meth:`loss_labels`)
        self.mal_gamma = float(getattr(config, "mal_gamma", 0.0)) if self.iou_aware_cls else 0.0
        self.near_points = float(getattr(config, "near_points", 0.0))  # the share of the BCE's points around each object

    def loss_labels(self, class_queries_logits, class_labels, indices, quality: Tensor | None = None,
                    negatives: Tensor | None = None) -> dict[str, Tensor]:
        """Class CE. ``quality`` (IoU of each matched query, in permutation order) softens the matched targets to
        ``(1 + IoU) / 2`` for the GT class and the rest for "no object"; every query keeps its weight (1 matched,
        ``no_object_weight`` unmatched), so hard targets give exactly the weighted CE. ``negatives`` ``(B, Q)`` scales
        the "no object" term of each unmatched query (:meth:`negative_weights`); the normalisation stays that of the
        full loss, so a left-out query only removes its term.

        With ``mal_gamma`` > 0 (MAL, DEIM's matchability-aware loss, on the softmax with "no object"): the matched
        target is ``IoU ** gamma`` (the rest "no object"), and an unmatched query's term is also weighted by its
        objectness ``(1 - p(no object)) ** gamma``: an easy negative adds almost nothing, a confident false detection
        weighs as before. An adaptation, not DEIM's criterion: that one is a BCE on the sigmoid scores whose negatives
        are weighted by the detached score alone; here it is the softmax CE, the weight keeps its gradient and it
        multiplies ``no_object_weight``."""
        pred_logits = class_queries_logits
        batch_size, num_queries, _ = pred_logits.shape
        idx = self._get_predictions_permutation_indices(indices)
        target_classes_o = torch.cat([target[j] for target, (_, j) in zip(class_labels, indices)])
        target_classes = torch.full(
            (batch_size, num_queries), fill_value=self.num_labels, dtype=torch.int64, device=pred_logits.device
        )
        target_classes[idx] = target_classes_o
        if quality is None and negatives is None:
            criterion = nn.CrossEntropyLoss(weight=self.empty_weight)
            return {"loss_cross_entropy": criterion(pred_logits.transpose(1, 2), target_classes)}
        target = F.one_hot(target_classes, self.num_labels + 1).float()
        log_p = F.log_softmax(pred_logits.float(), -1)
        if quality is not None:
            iou = quality.to(device=pred_logits.device, dtype=torch.float32)
            q = iou.clamp(min=0) ** self.mal_gamma if self.mal_gamma > 0 else 0.5 + 0.5 * iou
            target[idx] = target[idx] * q[:, None]
            target[idx[0], idx[1], -1] = 1 - q
        weight = self.empty_weight[target_classes]
        kept = weight
        unmatched = None
        if negatives is not None or self.mal_gamma > 0:
            unmatched = torch.ones_like(weight, dtype=torch.bool)
            unmatched[idx] = False
        if negatives is not None:
            kept = torch.where(unmatched, weight * negatives.to(weight), weight)
        if self.mal_gamma > 0:  # the negatives weighted by their objectness, with its gradient (DEIM detaches it)
            # not down to 0, where p("no object") rounds to 1: the slope of a power under 1 is infinite there
            objectness = (1 - log_p[..., -1].exp()).clamp(min=1e-6) ** self.mal_gamma
            kept = torch.where(unmatched, kept * objectness, kept)
        loss = -(target * log_p).sum(-1)
        return {"loss_cross_entropy": (kept * loss).sum() / weight.sum()}

    @torch.no_grad()
    def negative_weights(self, masks_queries_logits: Tensor, ignore_masks: list[Tensor | None] | None,
                         neg_weight: Tensor | None, inside: float = 0.5) -> Tensor | None:
        """``(B, Q)`` weights of the "no object" term of every query: ``neg_weight[b]`` for photo ``b`` (1 when
        omitted), and 0 for a query whose predicted mask has at least ``inside`` of its (soft) mass in the photo's
        ignore region. ``None`` when there is nothing to leave out (the plain class loss)."""
        if ignore_masks is None and neg_weight is None:
            return None
        b, q = masks_queries_logits.shape[:2]
        w = torch.ones((b, q), device=masks_queries_logits.device)
        if neg_weight is not None:
            w = w * neg_weight.to(w).view(-1, 1)
        if ignore_masks is not None:
            grid = masks_queries_logits.shape[-2:]
            for i, ign in enumerate(ignore_masks):
                if ign is None:  # an all-zero map would leave every weight as it is: no need to check (and wait)
                    continue
                cells = grid_targets(ign[None].to(masks_queries_logits.device), grid)[0]  # share of each cell ignored
                prob = masks_queries_logits[i].float().sigmoid()
                share = (prob * cells).flatten(1).sum(1) / prob.flatten(1).sum(1).clamp(min=1e-6)
                w[i] = w[i] * (share < inside).to(w)
        return w

    def _matched_masks(self, masks_queries_logits, gt: GtMasks, indices) -> tuple[Tensor, Tensor]:
        """The matched queries' mask logits: on their grid ``(N, h, w)``, and at the GT resolution ``(N, H * W)``."""
        logits = masks_queries_logits[self._get_predictions_permutation_indices(indices)].float()
        return logits, upsample_logits(logits, gt.masks.shape[-2:]).flatten(1) if len(gt) else gt.flat

    @torch.no_grad()
    def matched_iou(self, masks_queries_logits, mask_labels, indices) -> Tensor:
        """Mask IoU of each matched query with its GT at the GT resolution, in permutation order (prediction > 0 after
        :func:`upsample_logits`; a soft GT binarised at half its peak, as the attribute gate does)."""
        gt = MaskTargets.of(mask_labels).matched(indices)
        return gt.iou(self._matched_masks(masks_queries_logits, gt, indices)[1])

    def loss_masks(self, masks_queries_logits, mask_labels, indices, num_masks) -> dict[str, Tensor]:
        """Mask loss of the matched queries: dice on every GT pixel (see :func:`upsample_logits`), so every instance is
        supervised however small; BCE on 12,544 points, three quarters of them where the prediction is least certain
        (:func:`uncertain_points`), which concentrates it on the boundaries."""
        gt = MaskTargets.of(mask_labels).matched(indices)
        logits, pred = self._matched_masks(masks_queries_logits, gt, indices)
        return self._mask_losses(masks_queries_logits, logits, pred, gt, num_masks)

    def _mask_losses(self, masks_queries_logits, logits: Tensor, pred: Tensor, gt: GtMasks,
                     num_masks) -> dict[str, Tensor]:
        """:meth:`loss_masks` of the matched ``logits`` (``pred`` at the GT resolution) against their ``gt``."""
        if not len(gt):  # no matched query this batch: keep the graph alive
            zero = masks_queries_logits.sum() * 0.0
            return {"loss_mask": zero, "loss_dice": zero}
        coords = uncertain_points(logits[:, None], boxes=gt.around if self.near_points > 0 else None, near=self.near_points)
        point_labels = sample_point(gt.masks[:, None], coords)[:, 0]
        point_logits = sample_point(logits[:, None], coords)[:, 0]
        return {
            "loss_mask": sigmoid_cross_entropy_loss(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss(pred, gt.flat, gt.mass, num_masks),
        }

    def _get_predictions_permutation_indices(self, indices):
        batch_indices = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        predictions_indices = torch.cat([src for (src, _) in indices])
        return batch_indices, predictions_indices

    def forward(
        self,
        masks_queries_logits: Tensor,
        class_queries_logits: Tensor,
        mask_labels: list[Tensor] | MaskTargets,
        class_labels: list[Tensor],
        pred_quality: Tensor | None = None,
        ignore_masks: list[Tensor | None] | None = None,
        neg_weight: Tensor | None = None,
        indices: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[dict[str, Tensor], list[tuple[Tensor, Tensor]]]:
        """``(losses, indices)``: the unweighted loss terms and the query->target matching they used.
        ``pred_quality`` ``(B, Q)`` (mask-quality logits) adds ``loss_quality``: BCE of the matched queries' predicted
        against their measured mask IoU (Mask Scoring R-CNN); it does not enter the matching. ``ignore_masks`` and
        ``neg_weight`` leave unannotated regions and partly annotated photos out of the "no object" loss (see the module
        docstring). ``indices``: this prediction's matching, already made (:func:`match_predictions`), each photo's
        pairs in the order of its targets."""
        targets = MaskTargets.of(mask_labels)
        if indices is None:
            indices = self.matcher(masks_queries_logits, class_queries_logits, targets, class_labels)
        num_masks = self.get_num_masks(class_labels, device=class_labels[0].device)
        # The matcher lists the pairs in the order of the targets: with every target matched (always, unless a photo has
        # more instances than queries) their GT is the batch's as it is, the same tensors for every prediction
        every = sum(len(j) for _, j in indices) == len(targets)
        gt = targets.all if every else targets.matched(indices)
        logits, pred = self._matched_masks(masks_queries_logits, gt, indices)
        iou = gt.iou(pred) if self.iou_aware_cls or pred_quality is not None else None
        quality = iou if self.iou_aware_cls else None
        negatives = self.negative_weights(masks_queries_logits, ignore_masks, neg_weight)
        losses: dict[str, Tensor] = {
            **self._mask_losses(masks_queries_logits, logits, pred, gt, num_masks),
            **self.loss_labels(class_queries_logits, class_labels, indices, quality, negatives),
        }
        if pred_quality is not None:
            pred = pred_quality[self._get_predictions_permutation_indices(indices)].float()
            losses["loss_quality"] = (
                F.binary_cross_entropy_with_logits(pred, iou.to(pred), reduction="sum") / num_masks
                if pred.numel() else pred_quality.sum() * 0.0
            )
        return losses, indices

    def get_num_masks(self, class_labels, device) -> float:
        """The instances of this batch (at least 1), a Python number: dividing by it is exact (float32 holds every
        count), and making a CUDA scalar of it would wait for the GPU."""
        return float(max(1, sum(len(classes) for classes in class_labels)))
