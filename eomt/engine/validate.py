"""COCO instance-segmentation validation (pycocotools ``COCOeval``).

Runs the model over a :class:`~eomt.data.coco.CocoValImages` set, converts each
prediction to a COCO result (RLE mask + score + original category id) and scores
it with ``COCOeval(iouType='segm')``. Optionally also reports bbox mAP using the
mask-extent boxes.

On several GPUs (:mod:`eomt.engine.distributed`) each process runs its share of the
images and the main process scores (or counts) them all; the others get ``{}``.

``group_by`` (an image field, or several) adds the main metrics per value of that field (e.g. the use case of each
photo): ``<field>=<value>/segm/mAP``, and for sets ``<prefix>/<field>=<value>/...``.
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
import multiprocessing
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch.utils.data import DataLoader, Subset

from ..box_loss import box_cxcywh_to_xyxy, box_iou, share_inside
from ..data import collate_val, init_worker
from ..matcher import link_probabilities, query_boxes
from ..postprocess import is_iou_aware, postprocess_detection, postprocess_instance, query_scores, slice_batch
from ..preprocess import rect_canvas, rect_inputs
from ..progress import progress
from ..tta import TTAConfig, predict_views
from .distributed import broadcast, gather, shard, shard_groups, sum_over_processes

#: Seconds a validation data loader may wait for one batch before it raises (a stalled read, e.g. on a network share,
#: then fails with a message instead of hanging every process until the distributed watchdog kills the run).
LOADER_TIMEOUT = 900


def _loader(ds, batch_size: int, num_workers: int, collate_fn) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn,
                      pin_memory=torch.cuda.is_available(), timeout=LOADER_TIMEOUT if num_workers > 0 else 0,
                      worker_init_fn=init_worker)


def _by_canvas(val_ds, model):
    """``val_ds``, for a model of rectangular inputs with the photos of each input shape together (:func:`_forwards`
    then runs whole batches of one)."""
    if not getattr(model, "rect", False):
        return val_ds
    canvas = [rect_canvas(i.get("height", 1), i.get("width", 1), val_ds.imgsz) for i in val_ds.coco.loadImgs(val_ds.ids)]
    return Subset(val_ds, sorted(range(len(canvas)), key=canvas.__getitem__))


def _forwards(model, loader, device, amp: bool, matched: MatchedAttributes | None = None):
    """``(out, image_ids, sizes, metas)`` of each forward over ``loader``'s batches (one per input shape in the batch).
    ``matched`` is given each forward's output with its photos' targets."""
    for x, image_ids, sizes, metas, *targets in loader:
        for idx, part, part_metas in rect_inputs(x.to(device, non_blocking=True), metas, model):
            with _autocast(device, amp):
                out = model(part)
            if matched is not None:
                matched.add(out, [targets[0][i] for i in idx], part.shape[-2:])
            yield out, [image_ids[i] for i in idx], [sizes[i] for i in idx], part_metas


def amp_dtype(device, amp: bool):
    """The autocast dtype of an evaluation forward: bf16 where the GPU has it (as training and inference run), else
    fp16; ``None`` (full precision) on the CPU or with ``amp=False``."""
    if not amp or torch.device(device).type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _autocast(device, amp: bool):
    dtype = amp_dtype(device, amp)
    return contextlib.nullcontext() if dtype is None else torch.autocast("cuda", dtype=dtype)


def binarize_gt(masks: torch.Tensor) -> torch.Tensor:
    """Soft (area-resized) GT masks ``(N, H, W)`` as boolean masks, each at half its own peak: a thin or tiny instance
    whose resized mask never reaches 0.5 keeps its pixels (the rule of the loss's IoU and the attribute gate)."""
    if not len(masks):
        return masks.bool()
    m = masks.float()
    return m >= (0.5 * m.flatten(1).amax(1)).clamp(min=1e-6)[:, None, None]


#: COCOeval.stats index -> metric name.
_SEGM_KEYS = [
    "mAP",
    "mAP50",
    "mAP75",
    "mAP_small",
    "mAP_medium",
    "mAP_large",
    "AR1",
    "AR10",
    "AR100",
    "AR_small",
    "AR_medium",
    "AR_large",
]


#: Mask pixels run-length encoded at once by :func:`encode_masks` (bounds its temporaries: two bytes per pixel).
_RLE_BUDGET = 1 << 28


def encode_masks(masks: torch.Tensor) -> list[dict]:
    """COCO RLEs (``counts`` as text) of boolean masks ``(N, H, W)`` on any device, byte for byte pycocotools'
    ``encode``: the runs are found in column-major order where the masks are, and only where they end is copied to
    the host (a hundred 12 MP masks are 1.2 GB, their run ends a few MB)."""
    from pycocotools import mask as mask_utils

    n, h, w = masks.shape
    size = h * w
    rles = []
    step = max(1, _RLE_BUDGET // max(size, 1))
    for start in range(0, n, step):
        flat = masks[start : start + step].bool().transpose(1, 2).reshape(-1, size)  # Fortran order
        first = flat[:, 0].tolist()
        # k: pixel k + 1 starts a run (int32: a chunk is under 2**31 pixels)
        ends = (flat[:, 1:] != flat[:, :-1]).flatten().nonzero().flatten().int().cpu().numpy()
        rows, cols = np.divmod(ends, size - 1) if len(ends) else (ends, ends)
        bounds = np.searchsorted(rows, np.arange(len(first) + 1))
        for i, one in enumerate(first):
            runs = np.diff(np.concatenate(([0], cols[bounds[i] : bounds[i + 1]] + 1, [size])))
            rles.append({"size": [h, w], "counts": np.concatenate(([0], runs)) if one else runs})  # runs start at 0s
    out = mask_utils.frPyObjects(rles, h, w) if rles else []
    for rle in out:
        rle["counts"] = rle["counts"].decode("ascii")
    return out



def _bin_labels(bins) -> list[str]:
    """``[10, 35]`` -> ``["<10", "10-35", ">=35"]``: the GT-value buckets of a regression head's ``bins``."""
    b = [f"{float(x):g}" for x in bins]
    return [f"<{b[0]}"] + [f"{lo}-{hi}" for lo, hi in zip(b, b[1:])] + [f">={b[-1]}"]


def attr_metric_names(spec) -> list[str]:
    """The validation metrics of one attribute head: ``aux_acc/<head>`` for a categorical head; for a regression head
    ``aux_mae/<head>`` (mean absolute error, real units), plus for a ``log`` head ``aux_logmae`` (the MAE of the
    ``log1p`` values) and ``aux_ratio`` (the median of prediction / GT), and all of them again per GT-value bucket of
    the head's ``bins`` (``aux_mae/<head>@10-35``)."""
    if not spec.regression:
        return [f"aux_acc/{spec.name}"]
    kinds = ["aux_mae"] + (["aux_logmae", "aux_ratio"] if spec.log else [])
    names = [f"{k}/{spec.name}" for k in kinds]
    for label in _bin_labels(spec.bins) if spec.bins else []:
        names += [f"{k}/{spec.name}@{label}" for k in kinds]
    return names


def regression_metrics(spec, pred, gt) -> dict[str, float]:
    """The :func:`attr_metric_names` of a regression head from its predictions and GT values (real units). A large value
    dominates the MAE; the log-space MAE and the median ratio weigh every instance alike, and the buckets show where the
    errors are."""
    pred = torch.as_tensor(pred, dtype=torch.float64).flatten()
    gt = torch.as_tensor(gt, dtype=torch.float64).flatten()

    def stats(sel: torch.Tensor) -> dict[str, float]:
        p, g = pred[sel], gt[sel]
        out = {"aux_mae": float((p - g).abs().mean()) if len(p) else math.nan}
        if spec.log:
            out["aux_logmae"] = float((p.clamp(min=-1 + 1e-9).log1p() - g.log1p()).abs().mean()) if len(p) else math.nan
            pos = g > 0
            out["aux_ratio"] = float((p[pos] / g[pos]).median()) if bool(pos.any()) else math.nan
        return out

    res = {f"{k}/{spec.name}": v for k, v in stats(torch.ones_like(gt, dtype=torch.bool)).items()}
    if spec.bins:
        edges = [-math.inf, *[float(b) for b in spec.bins], math.inf]
        for label, lo, hi in zip(_bin_labels(spec.bins), edges, edges[1:]):
            res.update({f"{k}/{spec.name}@{label}": v for k, v in stats((gt >= lo) & (gt < hi)).items()})
    return res


def _fields(group_by) -> tuple[str, ...]:
    return () if not group_by else (group_by,) if isinstance(group_by, str) else tuple(group_by)


def _field_value(coco, image_id, field: str) -> str | None:
    """An image's ``field`` as text (``None`` when it has none)."""
    v = coco.imgs.get(image_id, {}).get(field)
    return None if v is None else str(v)


def group_values(coco, image_ids, group_by) -> dict[str, list[str]]:
    """``{field: [value, ...]}``: the values each ``group_by`` field takes over ``image_ids``, sorted."""
    return {f: sorted({v for i in image_ids if (v := _field_value(coco, i, f)) is not None}) for f in _fields(group_by)}


def _check_class_vocab(model, val_ds) -> None:
    """Raise unless the val dataset names the model's primary classes in the same order: its contiguous ids are what the
    predictions are written to COCO as (``contig2cat``), so another order scores every class as another one."""
    mine = getattr(model, "names", None)
    if mine is None:
        return
    as_dict = lambda n: {int(k): str(v) for k, v in (n.items() if isinstance(n, dict) else enumerate(n))}  # noqa: E731
    if as_dict(mine) != as_dict(val_ds.names):
        raise ValueError(f"the val categories {as_dict(val_ds.names)} differ from the model's {as_dict(mine)}: export the "
                         "val JSON with the train JSON's categories")


def _check_attr_vocab(model, val_ds) -> list:
    """The val dataset's head specs that the model also has, after checking both use the same categories (a different
    contiguous-id order would score every prediction against the wrong label)."""
    model_specs = {s.name: s for s in getattr(model, "aux_specs", [])}
    specs = [s for s in val_ds.aux_specs if s.name in model_specs]
    for s in specs:
        if not s.regression and s.names != model_specs[s.name].names:
            raise ValueError(
                f"attribute {s.name!r}: the val categories {s.names} differ from the model's {model_specs[s.name].names}"
            )
    return specs


def _adopt_flip_aware(model, val_ds) -> None:
    """Mirrored views need each categorical head's flip mapping. A checkpoint saved before it was stored has none, so
    take the val dataset's (the definition the trainer swapped by), with a warning."""
    declared = {s.name: s for s in val_ds.aux_specs}
    for s in getattr(model, "aux_specs", []):
        d = declared.get(s.name)
        if not s.regression and not s.flip_aware and d is not None and d.flip_aware:
            pairs = {s.names[a]: s.names[b] for a, b in d.flip_aware.items() if a < b}
            warnings.warn(f"attribute {s.name!r}: the checkpoint stores no flip_aware mapping (saved by an older version); "
                          f"mirrored views swap {pairs} as the val dataset declares", stacklevel=3)
            s.flip_aware = dict(d.flip_aware)


def _greedy_pairs(iou: np.ndarray, gate: float) -> list[tuple[int, int]]:
    """One-to-one ``(row, col)`` pairs of an IoU matrix, highest IoU first, down to ``gate``."""
    pairs: list[tuple[int, int]] = []
    taken_r: set[int] = set()
    taken_c: set[int] = set()
    for flat in np.argsort(-iou, axis=None):
        r, c = divmod(int(flat), iou.shape[1])
        if iou[r, c] < gate:
            break
        if r not in taken_r and c not in taken_c:
            taken_r.add(r)
            taken_c.add(c)
            pairs.append((r, c))
    return pairs


def _count_attrs(res, shapes, val_ds, img_id, specs, iou_gate, hits, tot, reg) -> None:
    """Add one image's attributes to ``hits`` / ``tot`` (categorical heads) and ``reg`` (``{head: (predictions, GT
    values)}``, regression heads): each GT instance is matched to the kept detection of its class with the highest mask
    IoU (one to one, IoU >= ``iou_gate``; ``shapes``: the detections' RLEs, or their ``xywh`` boxes, then the box IoU) and
    every head is scored on it. Labels follow the trainer's (``_attr_label``:
    missing, out-of-vocabulary and out-of-scope values are ignored)."""
    from pycocotools import mask as mask_utils

    from ..data.coco import _attr_label

    gts = [a for a in val_ds.coco.imgToAnns.get(img_id, []) if not a.get("iscrowd")]
    if not gts or not len(shapes):
        return
    there = np.array([a["bbox"] for a in gts], dtype=float) if isinstance(shapes, np.ndarray) else [
        val_ds.coco.annToRLE(a) for a in gts]
    iou = np.asarray(mask_utils.iou(shapes, there, [0] * len(gts)))
    gt_cls = np.array([val_ds.cat2contig[a["category_id"]] for a in gts])
    iou[res["classes"].cpu().numpy()[:, None] != gt_cls[None, :]] = 0.0
    for d, g in _greedy_pairs(iou, iou_gate):
        for s in specs:
            label = _attr_label(s, val_ds._attr_id_maps, gts[g].get("attributes") or {}, int(gt_cls[g]))
            if s.regression:
                if label == label:  # not NaN
                    reg[s.name][0].append(float(res["aux_values"][s.name][d]))
                    reg[s.name][1].append(float(label))
            elif label != -100:
                hits[s.name] += int(res["aux"][s.name]["ids"][d]) == label
                tot[s.name] += 1


def _presence(out: dict, b: int, query_idx: torch.Tensor, aware: bool) -> list[float]:
    """The ``presence`` score (:data:`eomt.config.SCORES`) of the detections ``query_idx`` of photo ``b`` of a forward."""
    quality = out.get("quality_logits")
    scores, _ = query_scores(out["class_queries_logits"][b], None, None if quality is None else quality[b],
                             score="presence", iou_aware=aware)
    return scores[query_idx.to(scores.device)].tolist()


def _instance_labels(classes, attributes: dict, specs) -> list[tuple]:
    """``(class, attribute, ...)`` of each instance of a photo, over the categorical heads ``specs``: ``-1`` where a
    head does not apply to the class, ``-100`` where the attribute is not annotated."""
    cols = [[-1 if s.applies_to is not None and int(c) not in s.applies_to else int(v)
             for c, v in zip(classes, attributes[s.name])] for s in specs]
    return list(zip([int(c) for c in classes], *cols))


def _found_labels(labels: list[tuple], scores: list[float]) -> dict[tuple, float]:
    """The different labels of a photo's detections, each at the score of the best one that has it."""
    found: dict[tuple, float] = {}
    for label, s in zip(labels, scores):
        found[label] = max(s, found.get(label, 0.0))
    return found


def _label_hits(found: dict[tuple, float], there, crowd=()) -> tuple[list[tuple[float, bool]], int]:
    """What a photo has, against what was found in it: ``(score, right)`` of the labels ``found`` and the number of
    different ones ``there`` (:func:`_instance_labels` of its instances; ``crowd``: of its crowd regions). A label whose
    attributes are not all annotated is right with any value of them, and is one more to find only if no other label of
    the photo can be it; a found one that only such a label or a crowd region could explain takes no part."""
    agree = lambda a, b: all(x == y or -100 in (x, y) for x, y in zip(a, b))  # noqa: E731
    wanted: list[tuple] = []
    for label in sorted(set(there), key=lambda x: (x.count(-100), x)):  # the fully annotated ones first
        if not any(agree(label, w) for w in wanted):
            wanted.append(label)
    unsure = [x for x in there if -100 in x] + list(crowd)
    left, hits = list(wanted), []
    for label, s in sorted(found.items(), key=lambda x: -x[1]):
        same = next((w for w in left if agree(label, w)), None)
        if same is not None:
            left.remove(same)
        elif any(agree(label, u) for u in unsure):
            continue
        hits.append((s, same is not None))
    return hits, len(wanted)


def _photo_labels(val_ds, img_id: int, specs) -> tuple[list[tuple], list[tuple]]:
    """:func:`_instance_labels` of the annotated instances of a photo, and of its crowd regions."""
    from ..data.coco import _attr_label

    out: tuple[list, list] = ([], [])
    for a in val_ds.coco.imgToAnns.get(img_id, []):
        c = val_ds.cat2contig[a["category_id"]]
        labels = {s.name: [_attr_label(s, val_ds._attr_id_maps, a.get("attributes") or {}, c)] for s in specs}
        out[bool(a.get("iscrowd"))].extend(_instance_labels([c], labels, specs))
    return out


#: The metrics of what each photo has (``photo/<name>`` of :func:`evaluate`).
_PHOTO_KEYS = ("f1", "precision", "recall", "conf")


def photo_subjects(val_ds) -> dict:
    """``{image id: subject}`` of the photos of ``val_ds`` that say theirs (``subject_id``); empty unless a subject has two."""
    of = {i["id"]: i["subject_id"] for i in val_ds.coco.loadImgs(val_ds.ids) if i.get("subject_id") is not None}
    return of if len(set(of.values())) < len(of) else {}


def _subject_counts(photos: list[tuple]) -> list[tuple[list, int]]:
    """:func:`_label_hits` of each subject from ``(subject, labels found, there, crowd)`` of its photos: a label at the
    score of the photo that shows it best, against the labels its photos have between them."""
    subjects: dict = {}
    for subject, found, there, crowd in photos:
        seen = subjects.setdefault(subject, ({}, [], []))
        for label, s in found.items():
            seen[0][label] = max(s, seen[0].get(label, 0.0))
        seen[1].extend(there)
        seen[2].extend(crowd)
    return [_label_hits(*seen) for seen in subjects.values()]


def _photo_metrics(counts: list[tuple[list, int]]) -> dict[str, float]:
    """F1, precision and recall of the labels found in the photos (:func:`_label_hits` of each) at the score of the
    best F1 (``conf``)."""
    best = _link_f1([h for hits, _ in counts for h in hits], sum(n for _, n in counts))
    return {k: best["thres" if k == "conf" else k] for k in _PHOTO_KEYS}


#: Detections from which :func:`_cocoeval` shares its categories over processes (below, starting them costs more).
_PARALLEL_FROM = 20_000


def _coco_curves(coco_gt, results: list[dict], img_ids, iou_type: str, cat_ids: list | None = None):
    """The evaluated ``COCOeval`` of ``results`` (all of its categories, or ``cat_ids``), not summarized."""
    from pycocotools.cocoeval import COCOeval

    ev = COCOeval(coco_gt, coco_gt.loadRes(results), iouType=iou_type)
    ev.params.imgIds = img_ids
    if cat_ids is not None:
        ev.params.catIds = cat_ids
    ev.evaluate()
    ev.accumulate()
    return ev


#: What the processes of a shared evaluation inherit when they are forked (nothing is pickled to them).
_shared_eval: tuple = ()


def _category_curves(cat_id):
    """One category's precision and recall arrays, in a process of :func:`_cocoeval`."""
    coco_gt, by_category, img_ids, iou_type = _shared_eval
    results = by_category.get(cat_id) or next(iter(by_category.values()))[:1]  # none of it: loadRes wants one, of any
    results = [dict(r) for r in results]  # loadRes writes into them, and a process may meet that one again
    with contextlib.redirect_stdout(io.StringIO()):
        ev = _coco_curves(coco_gt, results, img_ids, iou_type, [cat_id])
    return ev.eval["precision"], ev.eval["recall"]


def _cocoeval(coco_gt, results, img_ids, iou_type: str, verbose: bool) -> dict:
    """pycocotools' COCO metrics of ``results``. A category is evaluated on its own, so with many detections the
    categories are shared over the CPU's cores (forked processes, where the platform has them): the same numbers."""
    global _shared_eval

    if not results:
        return {f"{iou_type}/{k}": 0.0 for k in _SEGM_KEYS}

    with contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO()):
        cats = sorted(coco_gt.getCatIds())
        workers = min(16, os.cpu_count() or 1, len(cats))
        if len(results) < _PARALLEL_FROM or workers < 2 or not sys.platform.startswith("linux"):
            ev = _coco_curves(coco_gt, results, img_ids, iou_type)
        else:
            by_category: dict[int, list] = {}
            for r in results:
                by_category.setdefault(r["category_id"], []).append(r)
            _shared_eval = (coco_gt, by_category, img_ids, iou_type)
            try:
                with multiprocessing.get_context("fork").Pool(workers, init_worker) as pool:
                    parts = pool.map(_category_curves, cats, chunksize=1)
            finally:
                _shared_eval = ()
            ev = _coco_curves(coco_gt, results[:1], img_ids[:1], iou_type)  # the whole evaluation's frame, filled in
            ev.eval.update(precision=np.concatenate([p for p, _ in parts], axis=2),
                           recall=np.concatenate([r for _, r in parts], axis=1))
        ev.summarize()
    return {f"{iou_type}/{k}": float(v) if v >= 0 else float("nan") for k, v in zip(_SEGM_KEYS, ev.stats)}  # -1: no GT


def _records(img_id, res: dict, contig2cat, *, segm: bool = True, bbox: bool = True) -> tuple[list, list, list]:
    """COCO result records of one image's detections ``(segm, bbox, rles)``, the masks encoded where they are
    (:func:`encode_masks`)."""
    classes, scores, boxes = res["classes"].tolist(), res["scores"].tolist(), res["boxes"].tolist()
    rles = encode_masks(res["masks"]) if segm else []
    seg, box = [], []
    for i in range(res["num_detections"]):
        common = {"image_id": int(img_id), "category_id": int(contig2cat[int(classes[i])]), "score": float(scores[i])}
        if segm:
            seg.append({**common, "segmentation": rles[i]})
        if bbox:
            x1, y1, x2, y2 = (float(v) for v in boxes[i])
            box.append({**common, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return seg, box, rles


def _group_metrics(coco, ids, group_by, results: dict[str, list[dict]]) -> dict[str, float]:
    """``<field>=<value>/<type>/mAP`` for every value of the ``group_by`` image fields, from the results per type."""
    out = {}
    for field, values in group_values(coco, ids, group_by).items():
        for v in values:
            sub = [i for i in ids if _field_value(coco, i, field) == v]
            wanted = set(sub)
            for t, res in results.items():  # copies: loadRes writes into the result dicts
                out[f"{field}={v}/{t}/mAP"] = _cocoeval(
                    coco, [dict(r) for r in res if r["image_id"] in wanted], sub, t, False)[f"{t}/mAP"]
    return out


@torch.no_grad()
def evaluate(
    model,
    val_ds,
    *,
    device,
    batch_size: int = 4,
    num_workers: int = 4,
    conf_thres: float = 0.0,
    max_det: int = 100,
    mask_thresh: float = 0.5,
    min_mask_area: float = 0.0,
    amp: bool = False,
    also_bbox: bool = True,
    verbose: bool = True,
    augment: bool | dict = False,
    tiles: bool | int | dict = False,
    attributes: bool = False,
    attr_iou: float = 0.5,
    group_by: str | list[str] | None = None,
    score: str = "quality",
    matched: MatchedAttributes | None = None,
) -> dict[str, float]:
    """Evaluate ``model`` on ``val_ds`` and return a COCO metrics dict: ``segm/*`` and ``bbox/*``, or, for the detect
    family, ``bbox/*`` (and where the rest of this text says mask, box).

    ``augment`` / ``tiles`` (see :mod:`eomt.tta`) evaluate with test-time augmentation / tiled inference: each image is
    predicted alone from its views, at ``val_ds.imgsz`` with its letterbox and normalisation. ``score``: what the
    detections are kept and ranked by (:data:`eomt.config.SCORES`); a training run validates with ``"quality"``.

    ``attributes`` adds the secondary heads' metrics, scored on the same predictions as the mAP (so also under
    ``augment`` / ``tiles``): ``aux_acc/<head>`` accuracy, or for a regression head ``aux_mae/<head>`` mean absolute
    error in real units (and the others of :func:`attr_metric_names`), over the GT instances matched to a same-class
    detection with mask IoU >= ``attr_iou``. That
    population is the deployed one (kept detections), not the trainer's matched queries, so the numbers are close to the
    ``val/aux_*`` columns of ``metrics.csv`` but not equal. ``val_ds`` needs the attribute definitions (it builds them
    from its JSON) and the model the same heads and categories. ``group_by`` adds ``<field>=<value>/segm/mAP`` and
    ``.../bbox/mAP`` per value of an image field. ``matched`` collects the trainer's attribute metrics on the way, from
    the same forwards (``val_ds`` with ``targets="masks"``, or ``"boxes"`` for the detect family).

    ``photo/{f1,precision,recall}``: what each photo has, whatever the masks, as an application that lists it counts it:
    the different labels of its instances, a label being the class and every categorical attribute ``val_ds`` reads and
    the model has, found by the detections scoring at least ``photo/conf``, the score of the best F1 (an optimistic
    number, as any threshold chosen on the photos it is scored on). The score is ``presence``
    (:data:`eomt.config.SCORES`), however the detections are ranked for the mAP; under ``augment`` / ``tiles``, theirs.
    ``subject/...``: the same of each subject (its photos' ``subject_id``), every photo predicted by itself: a label counts
    once, at the score of the photo that shows it best, against those its photos have between them. Only with photos that
    say their subject.
    """
    device = torch.device(device) if not isinstance(device, torch.device) else device
    model.eval()
    _check_class_vocab(model, val_ds)
    contig2cat = val_ds.contig2cat
    aware = is_iou_aware(model)
    boxed = getattr(model, "family", "instance") == "detect"
    also_bbox = also_bbox or boxed
    cfg = TTAConfig.resolve(augment, tiles)
    targets = "boxes" if boxed else "masks"
    if matched is not None and (cfg is not None or getattr(val_ds, "targets", None) != targets):
        raise ValueError(f"matched needs val_ds with targets={targets!r}, and no augment / tiles")
    if cfg is not None and not getattr(val_ds, "raw", False):  # the views are cut from the original image
        val_ds = copy.copy(val_ds)
        val_ds.raw = True
    loader = _loader(shard(_by_canvas(val_ds, model)), batch_size, num_workers, collate_val)

    segm_results: list[dict] = []
    bbox_results: list[dict] = []
    attr_specs = _check_attr_vocab(model, val_ds) if attributes else []
    if attr_specs and cfg is not None and cfg.flip:
        _adopt_flip_aware(model, val_ds)
    attr_hits = {s.name: 0 for s in attr_specs if not s.regression}
    attr_tot = {s.name: 0 for s in attr_specs if not s.regression}
    attr_reg = {s.name: ([], []) for s in attr_specs if s.regression}
    heads = {s.name: s for s in getattr(model, "aux_specs", []) if not s.regression}
    label_specs = [s for s in getattr(val_ds, "aux_specs", []) if s.name in heads and s.names == heads[s.name].names]
    photo_counts: list[tuple[list, int]] = []
    subjects, by_subject = photo_subjects(val_ds), []

    bar = progress(loader, desc="val", unit="batch", leave=False, disable=not verbose)
    if cfg is not None:
        predicted = ((image_ids, [
            predict_views(
                model, image, cfg, imgsz=val_ds.imgsz, conf_thres=conf_thres, max_det=max_det,
                mask_thresh=mask_thresh, min_mask_area=min_mask_area, letterbox=val_ds.letterbox,
                mean=val_ds.mean, std=val_ds.std, amp_dtype=amp_dtype(device, amp), score=score,
            )
            for image in images
        ]) for images, image_ids, _, _ in bar)
    else:
        kept = ("pred_boxes" if boxed else "masks_queries_logits", "class_queries_logits", "quality_logits",
                *(("aux_queries_logits", "aux_queries_values") if attr_specs or label_specs else ()))

        def one(out, b, size, meta):  # noqa: E306
            photo = slice_batch({k: out[k] for k in kept if k in out}, b)
            if boxed:
                res = postprocess_detection(photo, conf_thres, size, max_det=max_det, preprocess_meta=meta, score=score)
            else:
                res = postprocess_instance(
                    photo, conf_thres, size, max_det=max_det, mask_thresh=mask_thresh, min_mask_area=min_mask_area,
                    preprocess_meta=meta, score=score, iou_aware=aware,
                )
            return {**res, "presence": _presence(out, b, res["query_idx"], aware)}

        predicted = ((image_ids, [one(out, b, size, meta) for b, (size, meta) in enumerate(zip(sizes, metas))])
                     for out, image_ids, sizes, metas in _forwards(model, bar, device, amp, matched))

    for image_ids, results in predicted:
        for img_id, res in zip(image_ids, results):
            seg, box, rles = _records(img_id, res, contig2cat, segm=not boxed, bbox=also_bbox)
            segm_results += seg
            bbox_results += box
            if attr_specs:
                shapes = np.array([r["bbox"] for r in box]) if boxed else rles
                _count_attrs(res, shapes, val_ds, int(img_id), attr_specs, attr_iou, attr_hits, attr_tot, attr_reg)
            found = _found_labels(
                _instance_labels(res["classes"].tolist(), {s.name: res["aux"][s.name]["ids"].tolist() for s in label_specs},
                                 label_specs), res["presence"] if "presence" in res else res["scores"].tolist())
            there = _photo_labels(val_ds, int(img_id), label_specs)
            photo_counts.append(_label_hits(found, *there))
            if int(img_id) in subjects:
                by_subject.append((subjects[int(img_id)], found, *there))

    parts = gather((segm_results, bbox_results, attr_hits, attr_tot, attr_reg, photo_counts, by_subject))
    if parts is None:  # several GPUs: the main process scores the results of all
        return {}
    segm_results = [r for p in parts for r in p[0]]
    bbox_results = [r for p in parts for r in p[1]]
    # copies: ``loadRes`` writes ``bbox`` / ``area`` into the result dicts, which breaks a second evaluation of them
    metrics = {} if boxed else _cocoeval(val_ds.coco, [dict(r) for r in segm_results], val_ds.ids, "segm", verbose)
    if also_bbox:
        metrics.update(_cocoeval(val_ds.coco, [dict(r) for r in bbox_results], val_ds.ids, "bbox", verbose))
    for s in attr_specs:
        if s.regression:
            metrics.update(regression_metrics(s, [x for p in parts for x in p[4][s.name][0]],
                                              [x for p in parts for x in p[4][s.name][1]]))
        else:
            hit, tot = sum(p[2][s.name] for p in parts), sum(p[3][s.name] for p in parts)
            metrics[f"aux_acc/{s.name}"] = hit / tot if tot else float("nan")
    metrics.update({f"photo/{k}": v for k, v in _photo_metrics([c for p in parts for c in p[5]]).items()})
    if subjects:
        counts = _subject_counts([x for p in parts for x in p[6]])
        metrics.update({f"subject/{k}": v for k, v in _photo_metrics(counts).items()})
    metrics.update(_group_metrics(val_ds.coco, val_ds.ids, group_by,
                                  {**({} if boxed else {"segm": segm_results}),
                                   **({"bbox": bbox_results} if also_bbox else {})}))
    return metrics


#: :func:`evaluate`, which reads the family from the model: the name of when each family had its own.
evaluate_detection = evaluate


@torch.no_grad()
def sweep(
    model,
    val_ds,
    *,
    device,
    grid: list[dict],
    batch_size: int = 4,
    num_workers: int = 4,
    amp: bool = False,
    also_bbox: bool = False,
    verbose: bool = True,
) -> list[dict]:
    """Sweep postprocessing knobs over ``val_ds``, sharing one forward per batch.

    ``grid`` is a list of knob dicts, each with any of ``conf_thres`` / ``mask_thresh``
    / ``max_det`` / ``min_mask_area`` (missing keys take the postprocess defaults; a detect
    model has no masks to threshold: the first and ``max_det``).
    The model runs **once per batch**; every grid point re-runs only the (cheap)
    postprocess + COCO encoding on the shared logits, so the expensive forward is
    not repeated. Returns one row per grid point: ``{**knobs, **segm_metrics}``
    (plus ``bbox/*`` when ``also_bbox``, and only those of a detect model), in the same order as ``grid``.
    """
    device = torch.device(device) if not isinstance(device, torch.device) else device
    model.eval()
    _check_class_vocab(model, val_ds)
    contig2cat = val_ds.contig2cat
    boxed = getattr(model, "family", "instance") == "detect"
    unread = sorted({k for knobs in grid for k in knobs} & {"mask_thresh", "min_mask_area"})
    if boxed and unread:
        raise ValueError(f"sweep: {unread} of a detect model, which has no masks")
    loader = _loader(_by_canvas(val_ds, model), batch_size, num_workers, collate_val)

    # One result accumulator per grid point.
    segm_results: list[list[dict]] = [[] for _ in grid]
    bbox_results: list[list[dict]] = [[] for _ in grid]

    bar = progress(loader, desc="sweep", unit="batch", leave=False, disable=not verbose)
    for out, image_ids, sizes, metas in _forwards(model, bar, device, amp):
        kept = ("pred_boxes" if boxed else "masks_queries_logits", "class_queries_logits", "quality_logits")
        for b, (img_id, (orig_w, orig_h), meta) in enumerate(zip(image_ids, sizes, metas)):
            single = {k: out[k][b : b + 1] for k in kept if k in out}
            for gi, knobs in enumerate(grid):
                conf, max_det = knobs.get("conf_thres", 0.0), int(knobs.get("max_det", 100))
                if boxed:
                    res = postprocess_detection(single, conf, (orig_w, orig_h), max_det=max_det, preprocess_meta=meta)
                else:
                    res = postprocess_instance(
                        single,
                        conf,
                        (orig_w, orig_h),
                        max_det=max_det,
                        mask_thresh=float(knobs.get("mask_thresh", 0.5)),
                        min_mask_area=float(knobs.get("min_mask_area", 0.0)),
                        preprocess_meta=meta,
                    )
                seg, box, _ = _records(img_id, res, contig2cat, segm=not boxed, bbox=boxed or also_bbox)
                segm_results[gi] += seg
                bbox_results[gi] += box

    rows: list[dict] = []
    for gi, knobs in enumerate(grid):
        row = dict(knobs)
        if not boxed:
            row.update(_cocoeval(val_ds.coco, segm_results[gi], val_ds.ids, "segm", verbose=False))
        if boxed or also_bbox:
            row.update(_cocoeval(val_ds.coco, bbox_results[gi], val_ds.ids, "bbox", verbose=False))
        rows.append(row)
    return rows


class MatchedAttributes:
    """The attribute metrics of the matched queries: per secondary head, its accuracy on the queries that EoMT's matcher
    gives to the GT instances, over the forwards of a validation (``matched`` of :func:`evaluate` and
    :func:`evaluate_detection`, over a :class:`~eomt.data.coco.CocoValImages` with ``targets``).

    The scalar metrics use the same gate as training (``iou_gate`` + ``class_gate``), so they reflect the trained
    population. The per-primary diagnostic uses an IoU-only gate (no class gate), so primary classes the model often
    *misclassifies* still show up. Ignored labels (``-100``, NaN) do not count.
    """

    def __init__(self, model, specs, *, iou_gate: float = 0.5, class_gate: bool = True, imgsz: int | None = None):
        self.imgsz = imgsz  # the side of the square the boxes are normalised by (None: the input's)
        self.model, self.specs, self.iou_gate, self.class_gate = model, specs, iou_gate, class_gate
        self.hits = {s.name: 0 for s in specs}
        self.tot = {s.name: 0 for s in specs}
        self.per_class: dict[str, dict[int, list]] = {s.name: {} for s in specs}
        self.reg: dict[str, tuple[list, list]] = {s.name: ([], []) for s in specs if s.regression}

    @torch.no_grad()
    def add(self, out: dict, targets: list[tuple], hw: tuple[int, int]) -> None:
        """One forward's output and its photos' ``targets`` (of the square input: the masks are cut to ``hw``, the boxes
        normalised by it)."""
        from ..aux_cls import aux_accuracy, aux_accuracy_by_primary, aux_regression_pairs, gate_indices, match_queries

        dev = out["class_queries_logits"].device
        on_gpu = [g.to(dev, non_blocking=True) for g, _, _ in targets]
        s = self.imgsz or max(hw)
        geometry = [g * g.new_tensor([s / hw[1], s / hw[0]] * 2) if g.dim() == 2 else g[:, :hw[0], :hw[1]].float()
                    for g in on_gpu]
        classes = [c.to(dev, non_blocking=True) for _, c, _ in targets]
        labels = {s.name: [t[s.name].to(dev, non_blocking=True) for _, _, t in targets] for s in self.specs}
        indices = match_queries(self.model, out, geometry, classes)
        by_iou = gate_indices(out, indices, geometry, classes, iou_thr=self.iou_gate)
        gated = gate_indices(out, by_iou, geometry, classes, iou_thr=0.0, require_class=True) if self.class_gate else by_iou
        for name, (hit, n) in aux_accuracy(self.model, out, geometry, classes, labels, indices=gated).items():
            self.hits[name] += hit
            self.tot[name] += n
        for name, (pred, gt) in aux_regression_pairs(self.model, out, labels, gated).items():
            self.reg[name][0].extend(pred.tolist())
            self.reg[name][1].extend(gt.tolist())
        for name, buckets in aux_accuracy_by_primary(self.model, out, geometry, classes, labels, indices=by_iou).items():
            for c, (hit, n) in buckets.items():
                acc = self.per_class[name].setdefault(c, [0, 0])
                acc[0] += hit
                acc[1] += n

    def result(self) -> tuple[dict[str, float], dict[str, dict[int, tuple]]]:
        """``({metric: value}, {head: {primary class: (correct, total)}})``, the metrics keyed as
        :func:`attr_metric_names` names them (``aux_acc/<head>``, ``aux_mae/<head>``, ...); for a regression head the
        per-primary pairs hold the summed absolute error in place of ``correct``. On several GPUs, the counts of all,
        in the main process (the others: empty)."""
        counts = sum_over_processes((self.hits, self.tot, self.per_class))
        regs = gather(self.reg)
        if counts is None:
            return {}, {}
        hits, tot, per_class = counts
        scalar = {}
        for s in self.specs:
            if s.regression:
                scalar.update(regression_metrics(s, [x for r in regs for x in r[s.name][0]],
                                                 [x for r in regs for x in r[s.name][1]]))
            else:
                scalar[f"aux_acc/{s.name}"] = hits[s.name] / tot[s.name] if tot[s.name] else float("nan")
        return scalar, {n: {c: tuple(v) for c, v in buckets.items()} for n, buckets in per_class.items()}


class _Indexed(torch.utils.data.Dataset):
    """``(i, ds[i])``: keeps each set's index (its image id) through the sharding over several GPUs."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        return i, self.ds[i]


def _only(batch):
    return batch[0]


def _shape_iou(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """IoU of two stacks of boolean masks ``(n, H, W)`` x ``(m, H, W)``, or of ``xyxy`` boxes ``(n, 4)`` x ``(m, 4)``, ->
    ``(n, m)``."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    b = b.to(a.device)
    if a.dim() == 2:
        return box_iou(a.float(), b.float())[0].cpu().numpy()
    a, b = a.flatten(1).float(), b.flatten(1).float()
    inter = a @ b.T
    return (inter / (a.sum(1)[:, None] + b.sum(1)[None] - inter).clamp_min(1)).cpu().numpy()


def _in_ignore(masks: torch.Tensor, ignore: torch.Tensor | None) -> torch.Tensor:
    """Per detection (``masks`` ``(N, H, W)`` bool, or ``xyxy`` boxes ``(N, 4)`` in its pixels), whether at least half of
    it lies in the ``ignore`` map (1 = left out), on the CPU."""
    if ignore is None or not len(masks) or not bool(ignore.any()):
        return torch.zeros(len(masks), dtype=torch.bool)
    ign = ignore.to(masks.device) > 0.5
    if masks.dim() == 2:
        return (share_inside(masks, ign) >= 0.5).cpu()
    inside = (masks & ign).flatten(1).sum(1).float() / masks.flatten(1).sum(1).clamp(min=1)
    return (inside >= 0.5).cpu()


#: The embeddings the links between the photos of a set are scored with (:func:`evaluate_sets`): ``match``, the one
#: inference links with (the set matcher's probabilities, else the per-query embedding's cosine) in the forward of the set; and ``reid``, the
#: per-query embedding of the photos predicted alone (the baseline: re-identification with no training for it).
LINK_SOURCES = ("match", "reid")
_MODES = ("alone", "set")
_LINK_STATS = ("f1", "precision", "recall", "thres")


def _det_ids(shapes: torch.Tensor, sel: torch.Tensor, there: torch.Tensor, gt_ids: torch.Tensor, gate: float,
             unsure: torch.Tensor | None = None) -> np.ndarray:
    """Which instance each detection ``sel`` of a photo is: the id of the annotated instance (``there``) its mask or box
    (``shapes``) overlaps (IoU >= ``gate``, one to one), -1 for none, -2 when unknown (``unsure``: it may be an instance
    nobody annotated)."""
    d_ids = np.full(len(sel), -1)
    if unsure is not None and len(sel):
        d_ids[unsure[sel.cpu()].numpy()] = -2
    for d, g in _greedy_pairs(_shape_iou(shapes[sel.to(shapes.device)], there), gate):
        d_ids[d] = int(gt_ids[g])
    return d_ids


def _link_record(r: dict, out: dict, k: int, sel: torch.Tensor, d_ids: np.ndarray, gate_keys: tuple) -> dict:
    """What linking needs of the detections ``sel`` of photo ``k`` of a forward: their embeddings (L2-normalized as
    ``emb``, raw as ``feat``, on the CPU), their boxes (:func:`~eomt.matcher.query_boxes`, for the set matcher), instance
    ids (:func:`_det_ids`) and gate keys (the class and categorical attributes named by ``gate_keys``)."""
    q = r["query_idx"][sel.to(r["query_idx"].device)].to(out["query_embed"].device)
    feat = out["query_embed"][k][q].float()
    classes = r["classes"].tolist()
    aux_ids = {k: r["aux"][k]["ids"].tolist() for k in gate_keys if k != "class"}
    keys = [tuple(classes[i] if k == "class" else aux_ids[k][i] for k in gate_keys) for i in sel.tolist()]
    return {"emb": F.normalize(feat, dim=-1).cpu(), "feat": feat.cpu(), "ids": d_ids, "keys": keys,
            "box": query_boxes(out, k, q).cpu()}


def _flatten_records(records: list[dict], gated: bool, sim_fn=None):
    """``(similarity (M, M), photo (M,), keys, ids (M,))`` of the records of several photos: the cosine of their
    embeddings, or ``sim_fn(records)`` (the set matcher's probabilities)."""
    emb = torch.cat([r["emb"] for r in records]) if records else torch.zeros(0, 0)
    photo = torch.tensor([i for i, r in enumerate(records) for _ in r["ids"]], dtype=torch.long)
    keys = [k if gated else () for r in records for k in r["keys"]]
    ids = np.concatenate([r["ids"] for r in records]) if records else np.zeros(0, dtype=int)
    sim = sim_fn(records) if sim_fn is not None and len(ids) else emb @ emb.T
    return sim, photo, keys, ids


def _record_links(records: list[dict], gated: bool, sim_fn=None) -> list[tuple[float, bool]]:
    """Every link the linker proposes between two photos of a set, as at inference (:func:`eomt.reid.pairwise_matches`:
    Hungarian per photo pair, within each gate group when ``gated``), as ``(similarity, same instance)``; a link with a
    detection of unknown id is left out."""
    from ..reid import pairwise_matches

    sim, photo, keys, ids = _flatten_records(records, gated, sim_fn)
    if len(ids) < 2:
        return []
    out = []
    for p in pairwise_matches(sim, photo, keys, sim_thres=math.inf):
        a, b = int(ids[p["a"]]), int(ids[p["b"]])
        if min(a, b) >= -1:  # -2: unknown whether the two are one instance
            out.append((p["similarity"], a >= 0 and a == b))
    return out


def _prf(tp: int, n: int, n_true: int) -> tuple[float, float, float]:
    """Precision, recall and F1 of ``n`` kept links of which ``tp`` are right, ``n_true`` to find."""
    p, r = (tp / n if n else 0.0), tp / n_true
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _link_f1(pairs: list[tuple[float, bool]], n_true: int) -> dict[str, float]:
    """Precision / recall / F1 of the links at the similarity threshold of the best F1 (``thres``): a link is kept
    when its similarity reaches the threshold; ``n_true`` counts the instances shown by two photos (the links to find)."""
    best = {"f1": 0.0, "precision": 0.0, "recall": 0.0, "thres": float("nan")}
    if not len(pairs) or not n_true:
        return best
    sim = np.array([p[0] for p in pairs], dtype=np.float64)
    ok = np.array([p[1] for p in pairs], dtype=bool)
    order = np.argsort(-sim, kind="stable")
    s, tp = sim[order], np.cumsum(ok[order])
    last = np.r_[s[1:] != s[:-1], True]  # the last of each run of equal similarities: a threshold keeps all of them
    kept = np.nonzero(last)[0]  # every distinct threshold, as the index of the last link it keeps
    prec, rec = tp[kept] / (kept + 1), tp[kept] / n_true
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=prec + rec > 0)
    if f1.max() <= 0:
        return best
    i = int(np.flatnonzero(f1 == f1.max())[-1])  # ties: the lowest threshold (the most links)
    k = kept[i]
    # halfway to the next link down, so a new link at the kept one's similarity is not on the edge
    thres = (s[k] + s[k + 1]) / 2 if k + 1 < len(s) else s[k]
    return {"f1": float(f1[i]), "precision": float(prec[i]), "recall": float(rec[i]), "thres": float(thres)}


def _f1_at(pairs, n_true: int, thres) -> float:
    """F1 of the links kept at a given similarity threshold (NaN without a threshold or links to find)."""
    if thres is None or not math.isfinite(thres) or not n_true:
        return float("nan")
    sim = np.array([p[0] for p in pairs], dtype=np.float64)
    ok = np.array([p[1] for p in pairs], dtype=bool)
    sel = sim >= thres
    return _prf(int((sel & ok).sum()), int(sel.sum()), n_true)[2]


def _bcubed(identity: np.ndarray, ids: np.ndarray) -> tuple[float, float, int]:
    """B-cubed precision and recall, summed over the detections of annotated instances (``ids >= 0``): a detection's
    identity counts the detections of known status (``ids >= -1``) it holds, its instance the detections of that
    instance. A false detection merged into an identity costs precision; an instance split in two costs recall."""
    known = ids >= -1
    p_sum = r_sum = 0.0
    items = np.nonzero(ids >= 0)[0]
    for d in items:
        c = known & (identity == identity[d])
        g = ids == ids[d]
        both = float((c & g).sum())
        p_sum += both / float(c.sum())
        r_sum += both / float(g.sum())
    return p_sum, r_sum, len(items)


def _cluster_counts(records: list[dict], thres: float, gated: bool, sim_fn=None) -> tuple[float, float, int]:
    """Link the detections of every photo of one subject as :func:`eomt.engine.predict.predict_subject` does
    (``identities``: Hungarian per photo pair at ``thres``, union-find with its merge guard) and count the B-cubed
    sums (:func:`_bcubed`) of the identities."""
    from ..reid import cluster, gate_mask, pairwise_matches

    sim, photo, keys, ids = _flatten_records(records, gated, sim_fn)
    if not len(ids) or thres is None or not math.isfinite(thres):
        return 0.0, 0.0, 0
    pairs = pairwise_matches(sim, photo, keys, sim_thres=thres)
    identity, _ = cluster(pairs, sim, photo, num_instances=len(ids), sim_thres=thres, gate=gate_mask(photo, keys))
    return _bcubed(identity.numpy(), ids)


def _coco_gt(images: list[dict], anns: list[dict], names: dict, ignore=None):
    """A COCO ground truth of ``images`` / ``anns``; the annotations ``ignore(a)`` holds for become crowd regions
    (detections on them are neither true nor false), to score a subset of the instances."""
    from pycocotools.coco import COCO

    coco = COCO()
    coco.dataset = {"images": images,
                    "annotations": [{**{k: v for k, v in a.items() if k != "linked"}, "id": i + 1,
                                     "iscrowd": int(bool(ignore and ignore(a)))} for i, a in enumerate(anns)],
                    "categories": [{"id": c + 1, "name": n} for c, n in names.items()]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def set_metric_keys(prefix: str, specs, *, gated: bool = False, groups: dict | None = None, boxed: bool = False) -> list[str]:
    """The keys :func:`evaluate_sets` returns (the ``metrics.csv`` columns of a set validation, without ``val/``) of a model
    of masks, or of boxes (``boxed``)."""
    kind = "bbox" if boxed else "segm"
    keys = [f"{kind}/{k}_{m}" for k in ("mAP", "mAP50", "mAP_small", "AR100") for m in _MODES]
    keys += [f"{kind}/{k}_{sub}_{m}" for sub in ("linked", "unlinked") for k in ("mAP", "AR100") for m in _MODES]
    keys += [f"{n}_{m}" for s in specs for n in attr_metric_names(s) for m in _MODES]
    keys += [f"{unit}/{n}_{m}" for unit in ("photo", "subject") for n in _PHOTO_KEYS for m in _MODES]
    keys += [f"{src}{v}/{n}" for src in LINK_SOURCES for v in ("", "_gated")[: 1 + gated] for n in _LINK_STATS]
    keys += [f"{src}_oracle/{n}" for src in LINK_SOURCES for n in _LINK_STATS]
    keys += ["match/f1_stored"]
    keys += [f"{src}/cluster_{n}" for src in LINK_SOURCES for n in ("f1", "precision", "recall")]
    for field, values in (groups or {}).items():
        for v in values:
            keys += [f"{field}={v}/{kind}/mAP_{m}" for m in _MODES] + [f"{field}={v}/{src}/f1" for src in LINK_SOURCES]
    return [f"{prefix}/{k}" for k in keys]


def set_group_values(sets_ds, group_by) -> dict[str, list[str]]:
    """The values each ``group_by`` image field takes over the first photos of the sets of ``sets_ds``."""
    return group_values(sets_ds.coco, sets_ds.first_photos(), group_by)


@torch.no_grad()
def evaluate_sets(
    model,
    sets_ds,
    *,
    device,
    num_workers: int = 4,
    amp: bool = False,
    max_det: int = 100,
    link_conf: float = 0.3,
    link_score: str = "quality",
    iou_gate: float = 0.5,
    verbose: bool = True,
    prefix: str = "sets",
    link_group_by=None,
    thres: float | None = None,
    group_by: str | list[str] | None = None,
) -> dict[str, float]:
    """Score a model on fixed sets of photos of one subject (:class:`~eomt.data.subjects.CocoSubjectSets`, unaugmented),
    each photo predicted alone and with its set.

    Every fully annotated photo of a set is scored (those whose extras' ``neg`` is below 1 are not), and the detections
    lying mostly in a photo's ignore region are dropped first; a detection that is no annotated instance in a photo not
    fully annotated, or in an ignore region, takes no part in the links (whether it is an instance is unknown). The GT is
    each photo's own masks at the input resolution (so the size buckets are those of the input size), binarized as the
    loss does (:func:`binarize_gt`); for a detect model (``sets_ds`` with ``boxes=True``), their boxes, and the ``segm``
    below is ``bbox``. The keys start with ``prefix`` (:func:`set_metric_keys` lists them):

    * ``segm/<metric>_{alone,set}``: COCO segm of the scored photos, predicted alone and together with the rest of the
      set. A model without cross-view sublayers predicts each photo alone either way.
    * ``segm/{mAP,AR100}_linked_{alone,set}``: the same restricted to the **linked** instances, those with a known id
      that another photo of the set shows (where the other photos can help), the others left out as crowd regions;
      ``_unlinked_`` the rest.
    * ``aux_acc/<head>_{alone,set}`` (``aux_mae`` and the others of :func:`attr_metric_names` for a regression head): the
      scored photos' attributes on their GT instances matched to a same-class detection (mask IoU >= ``iou_gate``).
    * ``photo/{f1,precision,recall,conf}_{alone,set}``: what each scored photo has, whatever the masks (:func:`evaluate`);
      ``subject/...``: what the scored photos of a set have between them.
    * ``<source>/{f1,precision,recall,thres}`` for each of :data:`LINK_SOURCES`: the links between the photos of each set
      (Hungarian per photo pair, as at inference) of the detections scoring at least ``link_conf`` (by ``link_score``,
      :data:`eomt.config.SCORES`: the two inference keeps them by), at the similarity threshold of the best F1
      (``thres``). With ``link_group_by`` (gate keys: ``"class"`` and categorical heads) also
      ``<source>_gated/*``: the links only within each gate group.
    * ``<source>_oracle/{f1,precision,recall,thres}``: the same links between the instances themselves (oracle
      detections: the queries matched to the annotated instances of known id, as in training), ungated: how well the
      embedding / the set matcher links when detection is perfect.
    * ``match/f1_stored``: F1 at the given ``thres`` (e.g. the checkpoint's stored one) instead of the best one of this
      validation (an optimistic number); gated when ``link_group_by`` is set, as the links are then made.
    * ``<source>/cluster_{f1,precision,recall}``: the identities over each whole subject: the first photo of every set
      (each predicted with its own set) linked with all the others of its subject and clustered as
      ``predict_subject(identities=True)`` does, at ``thres`` (else this validation's best), scored B-cubed
      (:func:`_bcubed`): a transitive error costs more than a pair.
    * ``group_by`` (image fields): ``<field>=<value>/segm/mAP_{alone,set}`` and ``<field>=<value>/<source>/f1`` (at the
      overall best threshold) per value of the field of each set's first photo.
    """
    from pycocotools import mask as mask_utils

    from ..aux_cls import match_queries
    from ..reid import validate_group_by

    device = torch.device(device) if not isinstance(device, torch.device) else device
    model.eval()
    size = sets_ds.imgsz
    boxed = getattr(model, "family", "instance") == "detect"
    if boxed != sets_ds.boxes:
        raise ValueError(f"the sets have {'boxes' if sets_ds.boxes else 'masks'} and the model gives "
                         f"{'boxes' if boxed else 'masks'}: CocoSubjectSets(boxes={boxed})")
    aware = is_iou_aware(model)
    specs = _check_attr_vocab(model, sets_ds)
    label_specs = [s for s in specs if not s.regression]
    labels: dict[tuple, list] = {(unit, m): [] for unit in ("photo", "subject") for m in _MODES}  # their _label_hits
    gate_keys = validate_group_by(link_group_by, getattr(model, "aux_specs", []))
    variants = (False, True) if gate_keys else (False,)
    deployed = bool(gate_keys)  # the variant the stored threshold, the clusters and the groups use
    # a class-scoped head says -1 ("not applicable") outside its classes, as predict_set does: the gate groups of
    # the links are those of inference
    aux_scopes = {s.name: s.applies_to for s in getattr(model, "aux_specs", []) if s.applies_to is not None}
    cross_view = getattr(getattr(model, "eomt", None), "xview", None) is not None
    matcher = getattr(model, "matcher", None)
    # the "match" links: the set matcher's probabilities (the photos of a set together, those of several sets two by
    # two, as predict_subject links them), else the cosine of the query embeddings of the photos predicted together
    joint_sim = pair_sim = None
    if matcher is not None:
        def joint_sim(recs):  # noqa: E306
            return link_probabilities(matcher, [r["feat"] for r in recs], [r["box"] for r in recs],
                                      groups=[list(range(len(recs)))])

        def pair_sim(recs):  # noqa: E306
            return link_probabilities(matcher, [r["feat"] for r in recs], [r["box"] for r in recs])
    fields = _fields(group_by)
    indexed = _Indexed(sets_ds)
    mine = shard_groups(indexed, [sets_ds.subject_of_set(i) for i in range(len(sets_ds))])
    loader = DataLoader(mine, batch_size=1, shuffle=False, num_workers=num_workers, collate_fn=_only,
                        timeout=LOADER_TIMEOUT if num_workers > 0 else 0, worker_init_fn=init_worker)
    max_views = sets_ds.sets.max_views
    images, anns, img_group = [], [], {}
    dets: dict[str, list] = {m: [] for m in _MODES}
    hits = {m: {s.name: 0 for s in specs if not s.regression} for m in _MODES}
    tot = {m: {s.name: 0 for s in specs if not s.regression} for m in _MODES}
    reg = {m: {s.name: ([], []) for s in specs if s.regression} for m in _MODES}
    links = {(src, g): [] for src in LINK_SOURCES for g in variants}  # (similarity, same instance, set's groups)
    links.update({(f"{src}_oracle", False): [] for src in LINK_SOURCES})
    n_true: dict = {}  # set's groups -> instances shown by two photos (the links to find)
    anchors: dict = {}  # subject -> {source: [record of the first photo of each of its sets]}
    for idx, item in progress(loader, desc="val-sets", unit="set", leave=False, disable=not verbose):
        views = item["views"]
        pv = torch.stack([v[0] for v in views]).to(device)
        # the annotated instances: masks, or boxes in pixels
        gt = [box_cxcywh_to_xyxy(v[1].to(device)) * size if boxed else binarize_gt(v[1].to(device)) for v in views]
        targets = [v[1].to(device) for v in views] if boxed else [g.float() for g in gt]  # as the matching takes them
        gt_ids = [v[4] for v in views]
        extras = item["extras"]
        first = item["photos"][0]
        grp = tuple((f, _field_value(sets_ds.coco, first, f)) for f in fields)
        shown = [{i for i in ids.tolist() if i >= 0} for ids in gt_ids]  # linked instances only
        n_true[grp] = n_true.get(grp, 0) + sum(len(shown[a] & shown[b]) for a in range(len(views))
                                               for b in range(a + 1, len(views)))
        # the scored views (every fully annotated one) and their GT
        gt_of = {}
        for k in (k for k in range(len(views)) if extras[k].get("neg", 1.0) >= 1.0):
            image_id = idx * max_views + k
            keep = gt[k].flatten(1).any(1).cpu()
            others = set().union(*(shown[j] for j in range(len(views)) if j != k))
            a_ids = gt_ids[k][keep]
            gt_of[k] = (image_id, gt[k][keep.to(device)], views[k][2][keep],
                        {n: t[keep] for n, t in views[k][3].items()})
            images.append({"id": image_id, "width": size, "height": size})
            img_group[image_id] = grp
            for g, shape in enumerate(_shape_records(gt_of[k][1])):
                if boxed:
                    shape["area"] = shape["bbox"][2] * shape["bbox"][3]
                else:
                    rle = shape["segmentation"]
                    shape.update(area=float(mask_utils.area(rle)), bbox=[float(x) for x in mask_utils.toBbox(rle)])
                anns.append({"image_id": image_id, "category_id": int(gt_of[k][2][g]) + 1, **shape,
                             "linked": int(a_ids[g]) >= 0 and int(a_ids[g]) in others})
        records = {src: [] for src in LINK_SOURCES}
        oracle = {src: [] for src in LINK_SOURCES}
        out = None
        own = {"canvas": item["canvas"]} if "canvas" in item else {}  # each photo's own input (a model of rectangular ones)
        with _autocast(device, amp):  # the blocks below the queries: the same for the photos alone and in their set
            trunk = model.eomt.encode_trunk(pv, **own)
        for m in _MODES:  # one forward at a time, each photo's masks dropped once used (validation memory)
            if out is None or cross_view:  # without cross-view sublayers a photo's prediction is the same in its set
                with _autocast(device, amp):
                    out = (model(pv, trunk=trunk, **own) if m == "alone"
                           else model(pv, set_ids=torch.zeros(len(views), dtype=torch.long), trunk=trunk, **own))
            src = "reid" if m == "alone" else "match"
            # oracle detections: the queries matched to the annotated instances (each its own detection)
            matched = match_queries(model, out, targets, [v[2].to(device) for v in views])
            for k, (q_i, t_i) in enumerate(matched):
                rec_ids = gt_ids[k][t_i.cpu()].numpy()
                rec_ids = np.where(rec_ids >= 0, rec_ids, -2)  # an instance whose links are unknown takes no part
                feat = out["query_embed"][k][q_i.to(device)].float()
                oracle[src].append({"emb": F.normalize(feat, dim=-1).cpu(), "feat": feat.cpu(),
                                    "box": query_boxes(out, k, q_i.to(device)).cpu(),
                                    "ids": rec_ids, "keys": [() for _ in rec_ids]})
            seen: tuple[dict, list] = ({}, [])  # the labels found in the scored photos of the set, and theirs
            for k in range(len(views)):
                r = (postprocess_detection if boxed else postprocess_instance)(
                    slice_batch(out, k), 0.0, (size, size), max_det=max_det, aux_scopes=aux_scopes)
                shapes = r["boxes" if boxed else "masks"]
                # the detections that may be an instance nobody annotated: all of a photo not fully annotated, else
                # those lying in its ignore region
                unsure = (torch.ones(r["num_detections"], dtype=torch.bool) if extras[k].get("neg", 1.0) < 1.0
                          else _in_ignore(shapes, extras[k].get("ignore")))
                if k in gt_of:
                    image_id, a_shapes, a_cls, a_attrs = gt_of[k]
                    classes, scores = r["classes"].tolist(), r["scores"].tolist()
                    counted = (~unsure).nonzero().flatten()  # detections in an ignore region do not count
                    for i, shape in zip(counted.tolist(), _shape_records(shapes[counted.to(shapes.device)])):
                        dets[m].append({"image_id": image_id, "category_id": classes[i] + 1, "score": scores[i], **shape})
                    iou = _shape_iou(shapes, a_shapes)
                    iou[np.array(classes)[:, None] != a_cls.numpy()[None]] = 0.0
                    aux_ids = {s.name: r["aux"][s.name]["ids"].tolist() for s in specs if not s.regression}
                    aux_vals = {s.name: r["aux_values"][s.name].tolist() for s in specs if s.regression}
                    presence = _presence(out, k, r["query_idx"], aware)
                    of_det = _instance_labels(classes, aux_ids, label_specs)
                    found = _found_labels([of_det[i] for i in counted.tolist()], [presence[i] for i in counted.tolist()])
                    there = _instance_labels(a_cls.tolist(), {s.name: a_attrs[s.name].tolist() for s in label_specs},
                                             label_specs)
                    labels["photo", m].append(_label_hits(found, there))
                    seen[0].update({x: max(s, seen[0].get(x, 0.0)) for x, s in found.items()})
                    seen[1].extend(there)
                    for d, g in _greedy_pairs(iou, iou_gate):
                        for s in specs:
                            label = a_attrs[s.name][g]
                            if s.regression and not torch.isnan(label):
                                reg[m][s.name][0].append(float(aux_vals[s.name][d]))
                                reg[m][s.name][1].append(float(label))
                            elif not s.regression and int(label) != -100:
                                hits[m][s.name] += aux_ids[s.name][d] == int(label)
                                tot[m][s.name] += 1
                kept_by = r["scores"] if link_score == "quality" else query_scores(
                    out["class_queries_logits"][k], None, out["quality_logits"][k] if "quality_logits" in out else None,
                    score=link_score, iou_aware=aware)[0][r["query_idx"]]
                sel = (kept_by >= link_conf).nonzero().flatten()
                d_ids = _det_ids(shapes, sel, gt[k], gt_ids[k], iou_gate, unsure)
                records[src].append(_link_record(r, out, k, sel, d_ids, gate_keys))
                del r, shapes
            if gt_of:
                labels["subject", m].append(_label_hits(*seen))
        del out, trunk
        for src, recs in records.items():
            sim_fn = joint_sim if src == "match" else None
            for g in variants:
                links[(src, g)] += [(sim, ok, grp) for sim, ok in _record_links(recs, g, sim_fn)]
            links[(f"{src}_oracle", False)] += [(sim, ok, grp) for sim, ok in _record_links(oracle[src], False, sim_fn)]
            anchors.setdefault(sets_ds.subject_of_set(idx), {}).setdefault(src, []).append(recs[0])

    parts = gather((images, anns, dets, hits, tot, reg, links, n_true, img_group, labels))
    metrics: dict[str, float] = {}
    cluster_thres = None
    if parts is not None:  # the main process scores the sets of all
        metrics, cluster_thres = _score_sets(sets_ds, parts, specs, prefix, deployed, thres, fields)
    cluster_thres = broadcast(cluster_thres)  # every process clusters its own subjects, at the main process's thresholds
    counts = {src: [0.0, 0.0, 0] for src in LINK_SOURCES}
    for by_src in anchors.values():
        for src, recs in by_src.items():
            p, r, n = _cluster_counts(recs, cluster_thres[src], deployed, pair_sim if src == "match" else None)
            counts[src] = [counts[src][0] + p, counts[src][1] + r, counts[src][2] + n]
    counts = sum_over_processes(counts)
    if counts is not None:
        for src, (p_sum, r_sum, n) in counts.items():
            p, r = (p_sum / n, r_sum / n) if n else (math.nan, math.nan)
            f = 2 * p * r / (p + r) if n and p + r else (math.nan if not n else 0.0)
            metrics.update({f"{prefix}/{src}/cluster_f1": f, f"{prefix}/{src}/cluster_precision": p,
                            f"{prefix}/{src}/cluster_recall": r})
    return metrics if parts is not None else {}


def _shape_records(shapes: torch.Tensor) -> list[dict]:
    """What COCO's records say of each mask ``(N, H, W)`` (``segmentation``) or ``xyxy`` box ``(N, 4)`` (``bbox``)."""
    if shapes.dim() == 2:
        return [{"bbox": [x0, y0, x1 - x0, y1 - y0]} for x0, y0, x1, y1 in shapes.tolist()]
    return [{"segmentation": rle} for rle in encode_masks(shapes)]


def _score_sets(sets_ds, parts, specs, prefix, deployed, thres, fields):
    """The metrics of :func:`evaluate_sets` from the gathered results of every process, and the thresholds the subjects
    are clustered at (the given ``thres`` for ``match``, else this validation's best)."""
    kind = "bbox" if sets_ds.boxes else "segm"
    images = [x for p in parts for x in p[0]]
    anns = [x for p in parts for x in p[1]]
    dets = {m: [x for p in parts for x in p[2][m]] for m in _MODES}
    links = {key: [x for p in parts for x in p[6][key]] for key in parts[0][6]}
    n_true: dict = {}
    for p in parts:
        for grp, n in p[7].items():
            n_true[grp] = n_true.get(grp, 0) + n
    n_all = sum(n_true.values())
    group_of = {im_id: grp for p in parts for im_id, grp in p[8].items()}
    ids = [i["id"] for i in images]
    names = sets_ds.names if isinstance(sets_ds.names, dict) else dict(enumerate(sets_ds.names))
    coco = _coco_gt(images, anns, names)
    subsets = {"linked": _coco_gt(images, anns, names, ignore=lambda a: not a["linked"]),
               "unlinked": _coco_gt(images, anns, names, ignore=lambda a: a["linked"])}
    metrics: dict[str, float] = {}
    for m in _MODES:
        # copies: ``loadRes`` writes ``bbox`` / ``area`` into the result dicts, which breaks a second evaluation of them
        ev = _cocoeval(coco, [dict(d) for d in dets[m]], ids, kind, False)
        metrics.update({f"{prefix}/{kind}/{k}_{m}": ev[f"{kind}/{k}"] for k in ("mAP", "mAP50", "mAP_small", "AR100")})
        for sub, sub_coco in subsets.items():
            ev = _cocoeval(sub_coco, [dict(d) for d in dets[m]], ids, kind, False)
            metrics.update({f"{prefix}/{kind}/{k}_{sub}_{m}": ev[f"{kind}/{k}"] if ev[f"{kind}/{k}"] >= 0 else math.nan
                            for k in ("mAP", "AR100")})
        for s in specs:
            if s.regression:
                got = regression_metrics(s, [x for p in parts for x in p[5][m][s.name][0]],
                                         [x for p in parts for x in p[5][m][s.name][1]])
                metrics.update({f"{prefix}/{k}_{m}": v for k, v in got.items()})
            else:
                hit, tot = sum(p[3][m][s.name] for p in parts), sum(p[4][m][s.name] for p in parts)
                metrics[f"{prefix}/aux_acc/{s.name}_{m}"] = hit / tot if tot else float("nan")
        for unit in ("photo", "subject"):
            got = _photo_metrics([c for p in parts for c in p[9][unit, m]])
            metrics.update({f"{prefix}/{unit}/{k}_{m}": v for k, v in got.items()})
    best = {}
    for (src, gated), pairs in links.items():
        res = _link_f1(pairs, n_all)
        metrics.update({f"{prefix}/{src}{'_gated' if gated else ''}/{n}": v for n, v in res.items()})
        if gated == deployed:
            best[src] = res["thres"]
    metrics[f"{prefix}/match/f1_stored"] = _f1_at(links[("match", deployed)], n_all, thres)
    for f in fields:  # per value of each field of the sets' first photos
        for v in sorted({dict(g).get(f) for g in n_true} - {None}):
            in_group = lambda g: dict(g).get(f) == v  # noqa: E731
            img_ids = [i for i in ids if in_group(group_of.get(i, ()))]
            wanted = set(img_ids)
            for m in _MODES:
                got = _cocoeval(coco, [dict(d) for d in dets[m] if d["image_id"] in wanted], img_ids, kind, False)
                metrics[f"{prefix}/{f}={v}/{kind}/mAP_{m}"] = got[f"{kind}/mAP"]
            n = sum(c for g, c in n_true.items() if in_group(g))
            for src in LINK_SOURCES:
                pairs = [x for x in links[(src, deployed)] if in_group(x[2])]
                metrics[f"{prefix}/{f}={v}/{src}/f1"] = _f1_at(pairs, n, best[src])
    stored = thres if thres is not None and math.isfinite(thres) else None
    cluster_thres = {"match": stored if stored is not None else best["match"], "reid": best["reid"]}
    return metrics, cluster_thres
