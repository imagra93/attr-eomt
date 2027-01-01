"""Secondary per-instance classification heads ("attributes") for EoMT.

The primary task (instance segmentation over ``nc`` classes) is unchanged. Each
aux head predicts an extra attribute per *detected instance* — color, material,
size, … — read from the matched query's embedding.

The supervision reuses EoMT's own Hungarian matcher
(``model.eomt.criterion.matcher``) so each attribute is trained on the **same**
query→GT assignment the detection loss used. Several specs ⇒ several independent
heads, summed (optionally weighted) into one scalar. A regression head
(``AuxHeadSpec.regression``) regresses one real number per instance instead: a
Huber loss on its standardized value (O(1), like the cross-entropy of the
categorical heads), evaluated as the mean absolute error in real units.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812


def _index(values: list, device) -> torch.Tensor:
    """Indices made on the CPU, on ``device`` without waiting for the GPU (as a copy from ordinary memory would)."""
    t = torch.tensor(values, dtype=torch.long)
    return t.pin_memory().to(device, non_blocking=True) if torch.device(device).type == "cuda" else t.to(device)


@torch.no_grad()
def match_queries(model, out: dict, geom_labels, class_labels):
    """Hungarian query→GT indices from EoMT's matcher (list of ``(src, tgt)``).

    ``geom_labels`` is the GT geometry for the model's family — instance masks for the
    ``"instance"`` family, normalized ``cxcywh`` boxes for ``"detect"``. The right
    matcher (mask-cost or box-cost) is selected by what the model emitted in ``out``.
    """
    if "pred_boxes" in out:  # detect family
        return model.eomt.criterion.matcher(out["pred_boxes"], out["class_queries_logits"], geom_labels, class_labels)
    return model.eomt.criterion.matcher(out["masks_queries_logits"], out["class_queries_logits"], geom_labels,
                                        class_labels)


def _gather_matched(out: dict, indices):
    """Return ``(matched_feats [N, hidden], [(b, tgt_idx)...])`` for matched queries."""
    q = out["query_embed"]  # [B, Q, hidden]
    feats, batch_tgt = [], []
    for b, (src, tgt) in enumerate(indices):
        if src.numel() == 0:
            continue
        feats.append(q[b, src])
        batch_tgt.append((b, tgt))
    if not feats:
        return None, batch_tgt
    return torch.cat(feats), batch_tgt


@torch.no_grad()
def gate_indices(
    out: dict,
    indices,
    geom_labels,
    class_labels,
    *,
    iou_thr: float = 0.5,
    require_class: bool = False,
):
    """Keep only well-localized (and optionally correctly-classified) matched pairs.

    The Hungarian matcher assigns *every* GT a query, even one whose prediction barely
    overlaps it (common early in training). For attribute supervision we want queries
    that actually localize the instance, so we drop matched ``(src, tgt)`` pairs whose
    predicted↔GT IoU is ``< iou_thr`` (mask IoU for the instance family, box IoU for
    detect). With ``require_class`` we also drop pairs whose predicted primary class ≠
    the GT class. Returns the same ``[(src, tgt), ...]`` structure with each pair
    filtered (possibly to empty).

    A no-op (returns ``indices`` unchanged) when ``iou_thr <= 0`` and not
    ``require_class`` — i.e. the pre-gate behaviour.
    """
    if iou_thr <= 0 and not require_class:
        return indices
    is_detect = "pred_boxes" in out
    cls = out["class_queries_logits"]  # [B, Q, C+1]
    dev = cls.device
    gated = []
    for b, (src, tgt) in enumerate(indices):
        src = src.to(dev)
        tgt = tgt.to(dev)
        if src.numel() == 0:
            gated.append((src, tgt))
            continue
        keep = torch.ones(src.numel(), dtype=torch.bool, device=dev)
        if iou_thr > 0:
            keep &= _localization_iou(out, b, src, tgt, geom_labels, is_detect, dev) >= iou_thr
        if require_class:  # the most likely real class ("no object" is the localisation's, not the class's)
            pred_cls = cls[b, src, :-1].argmax(-1)
            keep &= pred_cls == class_labels[b][tgt].to(dev)
        gated.append((src[keep], tgt[keep]))
    return gated


def _localization_iou(out, b, src, tgt, geom_labels, is_detect, dev):
    """Per-pair predicted↔GT IoU for the matched queries (box IoU or mask IoU)."""
    if is_detect:
        from .box_loss import box_cxcywh_to_xyxy, box_iou

        pred = box_cxcywh_to_xyxy(out["pred_boxes"][b, src].to(dev))  # [n, 4]
        gt = box_cxcywh_to_xyxy(geom_labels[b][tgt].to(dev).float())  # [n, 4]
        return box_iou(pred, gt)[0].diagonal()  # per-matched-pair IoU
    # Compared at the GT's resolution: shrinking the GT to the logit grid with "nearest" erases many instances of a
    # few pixels (IoU 0, so they never trained the attribute heads). A thin or tiny soft GT can have no pixel above
    # 0.5, so each GT is binarised at half its own peak.
    logits = out["masks_queries_logits"][b, src].float()  # [n, h, w]
    gm = geom_labels[b][tgt].to(dev).float()  # [n, H, W], soft or binary
    if logits.shape[-2:] != gm.shape[-2:]:
        logits = F.interpolate(logits.unsqueeze(1), size=gm.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    pm = logits > 0
    gm = gm >= (0.5 * gm.flatten(1).amax(1)).clamp(min=1e-6)[:, None, None]
    inter = (pm & gm).flatten(1).sum(1).float()
    union = (pm | gm).flatten(1).sum(1).float().clamp(min=1.0)
    return inter / union


def aux_loss(
    model,
    out: dict,
    mask_labels,
    class_labels,
    aux_labels: dict[str, list[torch.Tensor]],
    weights: dict[str, float] | None = None,
    *,
    indices=None,
    class_weights: dict | None = None,
    ignore_index: int = -100,
    stats: dict | None = None,
):
    """Weighted sum of per-attribute losses over matched queries: CE, or Huber for a regression head.

    ``aux_labels`` maps head name → per-image label tensors (line-aligned with ``class_labels``). Labels equal to
    ``ignore_index`` (missing / out-of-vocab attributes; NaN for a regression head) are skipped — they contribute no
    loss instead of being trained as class 0. ``weights`` scales each head; ``class_weights`` optionally re-weights the
    classes within a categorical head (imbalance). Pass ``indices`` to reuse a matching already computed this step.
    ``stats`` (a dict) receives per head ``(correct, counted)`` as device tensors (no host sync; for a regression head
    the summed absolute error in real units instead of ``correct``), from the same logits.
    Returns ``(total_loss, {name: per_head_loss})``, the per-head losses unweighted.
    """
    if indices is None:
        indices = match_queries(model, out, mask_labels, class_labels)
    matched, batch_tgt = _gather_matched(out, indices)
    if matched is None:  # no query matched in this batch — keep the graph alive
        zero = out["query_embed"].sum() * 0.0
        return zero, {name: zero.detach() for name in model.aux_heads}

    weights = weights or {}
    class_weights = class_weights or {}
    specs = {s.name: s for s in model.aux_specs}
    total: torch.Tensor | None = None
    per_head: dict[str, torch.Tensor] = {}
    gts = {name: torch.cat([aux_labels[name][b][tgt] for (b, tgt) in batch_tgt]).to(matched.device)
           for name in model.aux_heads}
    # which heads have a label to learn here, read for all heads at once: one wait for the GPU instead of one per head
    learnable = dict(zip(gts, torch.stack([(~g.isnan()).any() if specs[n].regression else (g != ignore_index).any()
                                           for n, g in gts.items()]).tolist())) if gts else {}
    for name, head in model.aux_heads.items():
        logits = head(matched)  # [N, ns]
        gt = gts[name]
        if specs[name].regression:
            valid = ~gt.isnan()
            if learnable[name]:
                z = specs[name].encode(gt[valid].float())
                loss = F.huber_loss(logits[valid, 0].float(), z, delta=1.0)
            else:  # every matched value ignored — keep the graph alive with a zero
                loss = logits.sum() * 0.0
        elif learnable[name]:
            cw = class_weights.get(name)
            loss = F.cross_entropy(logits, gt, weight=None if cw is None else cw.to(logits.device, logits.dtype),
                                   ignore_index=ignore_index)
        else:  # every matched label ignored — keep the graph alive with a zero
            loss = logits.sum() * 0.0
        per_head[name] = loss
        if stats is not None:
            with torch.no_grad():
                hit, valid = _hits(specs[name], logits, aux_labels[name], batch_tgt, ignore_index)
                stats[name] = (hit.float().sum(), valid.sum())
        w = float(weights.get(name, 1.0))
        total = w * loss if total is None else total + w * loss
    return total, per_head


def _patches_of_boxes(boxes: torch.Tensor, grid: tuple[int, int], hw: tuple[float, float]) -> torch.Tensor:
    """``(N, h * w)`` bool: the patches of ``grid`` that each of ``boxes`` ``(N, 4)`` (``cxcywh``, in shares of an input of
    ``hw`` patches) overlaps."""
    from .box_loss import box_cxcywh_to_xyxy

    x0, y0, x1, y1 = box_cxcywh_to_xyxy(boxes.float())[:, :, None].unbind(1)
    row, col = (torch.arange(n, device=boxes.device)[None] for n in grid)
    rows, cols = (row < y1 * hw[0]) & (row + 1 > y0 * hw[0]), (col < x1 * hw[1]) & (col + 1 > x0 * hw[1])
    return (rows[:, :, None] & cols[:, None]).flatten(1)


def xview_attention_loss(model, out: dict, indices, inst_ids: list[torch.Tensor],
                         geom_labels: list[torch.Tensor], hw: tuple[int, int] | None = None) -> torch.Tensor:
    """Where the queries look in the other photos of their set (``out["xview_attn"]``, a forward with
    ``keep_xview_attn=True``): for each query matched (``indices``) to an instance of known id that another photo of
    the set shows, in every cross-view sublayer, ``-log`` of the attention (averaged over the heads) it puts on that
    instance in the other photos: the patches under its mask there (``geom_labels``, at the input size), or that its box
    overlaps (the detect family's, in shares of the batch's input of ``hw`` pixels), and the query matched to it there. The
    mean over those queries and sublayers; 0 when no instance is shown by two photos."""
    cache = out.get("xview_attn") or []
    zero = out["query_embed"].sum() * 0.0
    if not cache:
        return zero
    start, dev = model.config.num_queries + model.eomt.embeddings.num_prefix_tokens, zero.device
    ps, boxed = model.config.patch_size, "pred_boxes" in out
    ids = [i.tolist() for i in inst_ids]
    target_of = [{i: t for t, i in enumerate(photo) if i >= 0} for photo in ids]  # photo -> {id: its target}
    query_of = [{ids[b][t]: q for q, t in zip(src.tolist(), tgt.tolist()) if ids[b][t] >= 0}  # and its matched query
                for b, (src, tgt) in enumerate(indices)]

    def rows_of(photos: list[int], grids: list[tuple[int, int]], others: list[list[int]]) -> list[tuple]:
        """Per photo of a set, the queries that another photo can guide (the same for every sublayer): its place in
        the set, the queries, and the keys of the other photos each should look at ``(R, keys)``."""
        shown = []  # per photo, the ids of its matched instances that another photo shows
        for v, b in enumerate(photos):
            elsewhere = set().union(*(target_of[photos[j]] for j in others[v]))
            shown.append([i for i in query_of[b] if i in elsewhere])
        row = {i: n for n, i in enumerate(sorted(set().union(*shown)))}
        if not row:
            return []
        # the tokens of each photo that show each of those instances: the patches under its mask, and its query
        tokens = [torch.zeros(len(row), start + gh * gw, dtype=torch.bool, device=dev) for gh, gw in grids]
        for v, b in enumerate(photos):
            here, (gh, gw) = [i for i in row if i in target_of[b]], grids[v]
            if here:  # on its own input (the batch may be padded)
                shapes = geom_labels[b][_index([target_of[b][i] for i in here], dev)]
                if boxed:
                    under = _patches_of_boxes(shapes, grids[v], (hw[0] / ps, hw[1] / ps))
                else:
                    masks = shapes[:, :gh * ps, :gw * ps].float()
                    under = (F.adaptive_max_pool2d(masks[None], grids[v])[0] > 0.5).flatten(1)
                tokens[v][_index([row[i] for i in here], dev), start:] = under
            seen = [(row[i], q) for i, q in query_of[b].items() if i in row]
            if seen:
                tokens[v][_index(seen, dev).unbind(1)] = True
        return [(v, _index([query_of[b][i] for i in shown[v]], dev),
                 torch.cat([tokens[j] for j in others[v]], 1)[_index([row[i] for i in shown[v]], dev)])
                for v, b in enumerate(photos) if shown[v]]

    sets, losses, guided = {}, [], []
    for entry in cache:  # one per cross-view sublayer and set
        key = tuple(entry["photos"])
        if key not in sets:
            sets[key] = rows_of(entry["photos"], entry["grids"], entry["others"])
        for v, queries, wanted in sets[key]:
            q, k = entry["q"][v][:, queries].float(), entry["k"][v].float()  # [h, R, dh], [h, keys, dh]
            attn = (q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5).softmax(-1).mean(0)  # [R, keys]
            losses.append(-torch.log((attn * wanted).sum(-1).clamp_min(1e-6)))
            guided.append(wanted.any(-1))  # False: too small for a patch there, and with no query: left out
    if not losses:
        return zero
    guided = torch.cat(guided)
    return (torch.cat(losses) * guided).sum() / guided.sum().clamp_min(1)


@torch.no_grad()
def aux_accuracy(
    model,
    out: dict,
    mask_labels,
    class_labels,
    aux_labels: dict[str, list[torch.Tensor]],
    *,
    indices=None,
    ignore_index: int = -100,
) -> dict[str, tuple[int, int]]:
    """Top-1 ``{name: (correct, total)}`` on matched queries (the ``typ_acc`` analogue).

    For a regression head the pair is ``(sum of absolute errors in real units, total)``, so its ratio is the MAE.
    Ignored labels (``ignore_index``, NaN) are excluded from both correct and total.
    Pass ``indices`` to reuse a matching already computed this step.
    """
    if indices is None:
        indices = match_queries(model, out, mask_labels, class_labels)
    matched, batch_tgt = _gather_matched(out, indices)
    if matched is None:
        return {name: (0, 0) for name in model.aux_heads}
    specs = {s.name: s for s in model.aux_specs}
    res: dict[str, tuple] = {}
    for name, head in model.aux_heads.items():
        hit, valid = _hits(specs[name], head(matched), aux_labels[name], batch_tgt, ignore_index)
        res[name] = (hit.sum().item() if specs[name].regression else int(hit.sum()), int(valid.sum()))
    return res


@torch.no_grad()
def aux_confusion(model, out: dict, aux_labels: dict[str, list[torch.Tensor]], indices, ignore_index: int = -100) -> dict:
    """``{head: counts (categories, categories)}``, ``[annotated, predicted]``, of every categorical head over the matched
    queries ``indices`` with a label, as numpy arrays."""
    matched, batch_tgt = _gather_matched(out, indices)
    res = {}
    for spec in model.aux_specs:
        if spec.regression:
            continue
        n = spec.num_classes
        counts = torch.zeros(n * n, dtype=torch.long)
        if matched is not None:
            want = torch.cat([aux_labels[spec.name][b][tgt] for b, tgt in batch_tgt]).to(matched.device).long()
            said, valid = model.aux_heads[spec.name](matched).argmax(-1), want != ignore_index
            counts = torch.bincount(want[valid] * n + said[valid], minlength=n * n)
        res[spec.name] = counts.reshape(n, n).cpu().numpy()
    return res


@torch.no_grad()
def aux_regression_pairs(model, out: dict, aux_labels: dict[str, list[torch.Tensor]], indices):
    """``{head: (predictions, GT values)}`` of every regression head over the matched queries ``indices`` with a valid
    GT value, in real units, on the CPU (for :func:`eomt.engine.validate.regression_metrics`)."""
    matched, batch_tgt = _gather_matched(out, indices)
    res = {}
    for spec in model.aux_specs:
        if not spec.regression:
            continue
        if matched is None:
            res[spec.name] = (torch.zeros(0), torch.zeros(0))
            continue
        gt = torch.cat([aux_labels[spec.name][b][tgt] for (b, tgt) in batch_tgt]).to(matched.device).float()
        valid = ~gt.isnan()
        pred = spec.decode(model.aux_heads[spec.name](matched)[:, 0].float())
        res[spec.name] = (pred[valid].cpu(), gt[valid].cpu())
    return res


def _hits(spec, logits, labels, batch_tgt, ignore_index):
    """Per matched query: correct (bool), or for a regression head the absolute error in real units; and validity."""
    gt = torch.cat([labels[b][tgt] for (b, tgt) in batch_tgt]).to(logits.device)
    if spec.regression:
        valid = ~gt.isnan()
        return (spec.decode(logits[:, 0].float()) - gt).abs().nan_to_num(0.0), valid
    valid = gt != ignore_index
    return (logits.argmax(-1) == gt) & valid, valid


@torch.no_grad()
def aux_accuracy_by_primary(
    model,
    out: dict,
    mask_labels,
    class_labels,
    aux_labels: dict[str, list[torch.Tensor]],
    *,
    indices=None,
    ignore_index: int = -100,
) -> dict[str, dict[int, tuple[int, int]]]:
    """Per-head accuracy bucketed by GT **primary** class.

    Returns ``{head: {primary_class_id: (correct, total)}}`` over matched queries —
    a diagnostic for *which primary classes* the attribute is (in)accurate on (a regression head: the summed absolute
    error instead of ``correct``, as in :func:`aux_accuracy`). Pass
    ``indices`` (e.g. IoU-gated, but not class-gated, so weak primary classes still
    appear) to control the population. Ignored labels are excluded.
    """
    if indices is None:
        indices = match_queries(model, out, mask_labels, class_labels)
    matched, batch_tgt = _gather_matched(out, indices)
    res: dict[str, dict[int, tuple[int, int]]] = {name: {} for name in model.aux_heads}
    if matched is None:
        return res
    prim = torch.cat([class_labels[b][tgt] for (b, tgt) in batch_tgt]).to(matched.device)
    specs = {s.name: s for s in model.aux_specs}
    for name, head in model.aux_heads.items():
        hit, valid = _hits(specs[name], head(matched), aux_labels[name], batch_tgt, ignore_index)
        d: dict[int, tuple] = {}
        for c in prim[valid].unique().tolist():
            sel = (prim == c) & valid
            d[int(c)] = (hit[sel].sum().item() if specs[name].regression else int(hit[sel].sum()), int(sel.sum()))
        res[name] = d
    return res
