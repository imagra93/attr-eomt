#!/usr/bin/env python
"""Check a checkpoint's TensorRT engines on your photos, in every use a TensorRT setting covers: the outputs against
PyTorch's, every pass run in TensorRT, the same outputs every time, and how much faster.

    python scripts/tensorrt_check.py best.pt photos/                    # $EOMT_TENSORRT's setting, else compile's defaults
    python scripts/tensorrt_check.py best.pt photos/ --tensorrt "batch=1,tiles=on,max_image_side=2048"
    python scripts/tensorrt_check.py best.pt subjects/ --tensorrt "sets=on"   # multiview: a subfolder of photos each

The setting is the one a service gives ``EoMT(path, tensorrt=...)`` or ``$EOMT_TENSORRT``
(:func:`eomt.engine.tensorrt.setting`). The uses it covers: one photo; with ``batch`` > 1, predict's batches; with
``augment`` / ``tiles``, that test-time augmentation; with ``sets`` and a multiview model, each subject's photos
predicted together and linked. Each use runs in PyTorch float32 (the reference), PyTorch bfloat16 (predict's default)
and TensorRT float16 (one compile for all of them), and prints, for bfloat16 and for TensorRT against float32:

- the photos whose detections all match float32's (same class, mask IoU >= 0.5), the detections without a match, the
  largest score move and the mean mask IoU of the matched ones (and with sets, the subjects linked the same way).
  float16 engines are not bit-identical to PyTorch; TensorRT should be about as close to float32 as bfloat16 is;
- the passes that ran in TensorRT and in PyTorch (any in PyTorch: a use the setting does not cover);
- whether a second run gives bit-identical outputs, and the median time per photo of each;
- the GPU memory the engines take.

Last, the engines are loaded back from disk and their outputs checked bit-identical to the first ones': every process
that loads the same engines gives the same outputs.
"""

from __future__ import annotations

import argparse
import itertools
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from eomt import EoMT
from eomt.engine.predict import link_results, max_views
from eomt.engine.tensorrt import ENV, report, setting

SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def match(ref: dict, out: dict) -> tuple[int, list, list]:
    """Greedy one-to-one matching of ``out``'s detections to ``ref``'s, same class and mask IoU >= 0.5, best IoU
    first: (unmatched detections of both, [score move], [mask IoU]) of the matched pairs."""
    n, k = int(ref["num_detections"]), int(out["num_detections"])
    if not n or not k:
        return n + k, [], []
    a = torch.as_tensor(np.asarray(ref["masks"])).reshape(n, -1).float()
    b = torch.as_tensor(np.asarray(out["masks"])).reshape(k, -1).float()
    inter = a @ b.T
    iou = inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter).clamp(min=1)
    iou[torch.as_tensor(ref["classes"])[:, None] != torch.as_tensor(out["classes"])[None, :]] = 0
    moves, ious, used_a, used_b = [], [], set(), set()
    for flat in torch.argsort(iou.flatten(), descending=True).tolist():
        i, j = divmod(flat, k)
        if iou[i, j] < 0.5:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        moves.append(abs(float(ref["scores"][i]) - float(out["scores"][j])))
        ious.append(float(iou[i, j]))
    return n + k - 2 * len(used_a), moves, ious


def compare(refs: list, outs: list) -> dict:
    same, unmatched, moves, ious = 0, 0, [], []
    for ref, out in zip(refs, outs):
        u, m, i = match(ref, out)
        same += u == 0
        unmatched += u
        moves += m
        ious += i
    return {"same": same, "unmatched": unmatched, "move": max(moves, default=0.0),
            "iou": float(np.mean(ious)) if ious else 1.0}


def identical(xs: list, ys: list) -> bool:
    keys = ("num_detections", "classes", "scores", "boxes", "masks")
    return len(xs) == len(ys) and all(
        torch.equal(torch.as_tensor(np.asarray(x[k])), torch.as_tensor(np.asarray(y[k])))
        for x, y in zip(xs, ys) for k in keys if k in x)


def links(model, results: list) -> set:
    """Each subject's links (:func:`link_results`): pairs of detections of different photos given one identity, a
    detection named by its photo and its class and rank by score (comparable across runs that found the same)."""
    pairs = set()
    for subject, group in itertools.groupby(results, key=lambda r: Path(r["path"]).parent):
        group = [dict(r) for r in group]
        link_results(model, group)
        members: dict = {}
        for p, r in enumerate(group):
            classes, scores = torch.as_tensor(r["classes"]).tolist(), torch.as_tensor(r["scores"]).float().tolist()
            order = sorted(range(len(classes)), key=lambda j: (classes[j], -scores[j]))
            name = {j: (p, classes[j], order.index(j)) for j in order}
            for j, ident in enumerate(torch.as_tensor(r.get("identity_ids", torch.zeros(0))).tolist()):
                members.setdefault(ident, []).append(name[j])
        pairs |= {(str(subject), a, b) for ms in members.values() for a, b in itertools.combinations(sorted(ms), 2)
                  if a[0] != b[0]}
    return pairs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights")
    p.add_argument("photos", help="a folder of photos (with sets: a subfolder of photos per subject)")
    p.add_argument("--tensorrt", default=None, help=f"the setting (default: ${ENV}, else on with compile's defaults)")
    p.add_argument("--limit", type=int, default=64, help="at most this many photos (default 64)")
    a = p.parse_args()
    spec = setting(a.tensorrt if a.tensorrt is not None else os.environ.get(ENV) or "on")
    if spec is None:
        raise SystemExit("the setting is off: nothing to check")
    model = EoMT(a.weights, device="cuda", tensorrt=False)
    m = model.model
    root = Path(a.photos)
    photos = sorted(str(x) for x in root.rglob("*") if x.suffix.lower() in SUFFIXES)[: a.limit]
    if not photos:
        raise SystemExit(f"no photos in {root}")
    batch = int(spec.get("batch", 8))
    uses = {"one photo": {"batch": 1}}
    if batch > 1:
        uses[f"batches of {batch}"] = {"batch": batch}
    if spec.get("augment"):
        uses["augment"] = {"batch": 1, "augment": spec["augment"]}
    if spec.get("tiles"):
        uses["tiles"] = {"batch": 1, "tiles": spec["tiles"]}
    sets = spec.get("sets") and max_views(m) > 1
    if sets:
        uses["subjects"] = {"subject": True}

    def run(use: str, amp) -> tuple[list, float]:
        kw = uses[use]
        torch.cuda.synchronize()
        t = time.perf_counter()
        res = model.predict(str(root) if kw.get("subject") else photos, save=None, amp=amp, **kw)
        torch.cuda.synchronize()
        return res, (time.perf_counter() - t) * 1000 / max(len(res), 1)

    with torch.no_grad():
        fp32, bf16, ms, twice = {}, {}, {}, {}
        for use in uses:
            fp32[use] = run(use, False)[0]
            bf16[use], _ = run(use, "auto")
            again, ms[use, "bf16"] = run(use, "auto")
            twice[use, "bf16"] = identical(bf16[use], again)
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]
        t = time.perf_counter()
        built = model.compile(**spec)
        torch.cuda.empty_cache()
        taken = (free - torch.cuda.mem_get_info()[0]) / 2**30
        print(f"compile: {time.perf_counter() - t:.0f} s, engines: "
              + ", ".join(f"{e['shape']} (gaps {e['gap']} / {e['mask_gap']} / {e['other_gap']}"
                          f"{', from disk' if e['loaded'] else ''})" for e in built["engines"])
              + (f"; refused: {[e['shape'] for e in built['refused']]}" if built["refused"] else "")
              + (f"; failed: {[(e['shape'], e['error']) for e in built['failed']]}" if built["failed"] else "")
              + (f"; skipped: {built['skipped']}" if built["skipped"] else "")
              + f"; GPU memory they take: {taken:.1f} GB (the device's, other processes' changes included)")
        if report(m) is None:
            raise SystemExit("no engine in use")
        trt = {}
        print(f"\n{'':26} {'photos':>6} | {'same as fp32':>12} {'unmatched':>9} {'max move':>8} {'mask IoU':>8} | "
              f"{'passes in TRT':>13} {'in PyTorch':>10} | {'run twice':>9} {'ms/photo':>8}")
        for use in uses:
            before = dict(report(m)["passes"])
            trt[use], _ = run(use, "auto")
            again, ms[use, "trt"] = run(use, "auto")
            twice[use, "trt"] = identical(trt[use], again)
            passes = {k: (v - before[k]) // 2 for k, v in report(m)["passes"].items()}
            for name, key, out in (("PyTorch bf16", "bf16", bf16[use]), ("TensorRT", "trt", trt[use])):
                c = compare(fp32[use], out)
                where = f"{passes['tensorrt']:>13} {passes['pytorch']:>10}" if key == "trt" else f"{'':>24}"
                linked = ""
                if use == "subjects":
                    linked = f"  links as fp32's: {'yes' if links(m, fp32[use]) == links(m, out) else 'no'}"
                print(f"{use + ', ' + name:26} {len(out):>6} | {c['same']:>12} {c['unmatched']:>9} {c['move']:>8.3f} "
                      f"{c['iou']:>8.4f} | {where} | {'identical' if twice[use, key] else 'DIFFERS':>9} "
                      f"{ms[use, key]:>8.1f}{linked}")
        model.uncompile()
        loaded = model.compile(**spec)
        same = {use: identical(trt[use], run(use, "auto")[0]) for use in uses}
        print(f"\nfrom disk: {sum(e['loaded'] for e in loaded['engines'])}/{len(loaded['engines'])} engines loaded; "
              f"outputs bit-identical to the first: {', '.join(f'{u} {s}' for u, s in same.items())}")
        b, t = statistics.median(ms[u, "bf16"] for u in uses), statistics.median(ms[u, "trt"] for u in uses)
        print(f"median over the uses: bf16 {b:.1f} ms/photo, TensorRT {t:.1f} ms/photo ({b / t:.2f}x)")


if __name__ == "__main__":
    main()
