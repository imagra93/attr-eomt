#!/usr/bin/env python
"""Check a checkpoint's TensorRT engines on real images: the same detections as PyTorch, and how much faster.

    python scripts/tensorrt_check.py runs/train/x/weights/best.pt images/
    python scripts/tensorrt_check.py runs/train/x/weights/best.pt images/ --tiles --scales 1.0 1.5 --max-side 1024
    python scripts/tensorrt_check.py runs/train/x/weights/best.pt images/ --sets 4   # multiview sets of 4 photos

For each image (or set of consecutive images): PyTorch bfloat16 (predict's default), PyTorch float32 (the precision
noise every run already has) and TensorRT float16. Prints, for TensorRT vs bf16 and for float32 vs bf16: the images
with the same classes, the largest score move, the lowest / mean mask IoU over instances matched by class and score
order; with ``--sets``, the sets whose detections are linked the same way; then the median time of each. TensorRT
should stay within about twice float32's noise.
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eomt import EoMT
from eomt.engine.predict import link_results, predict_image, predict_set
from eomt.engine.tensorrt import install, plan
from eomt.tta import TTAConfig


def detections(res: dict) -> list:
    """A result's detections as (class, score, mask, index), by class then score."""
    if res["num_detections"] == 0:
        return []
    dets = zip(res["classes"].tolist(), res["scores"].float().tolist(), res["masks"].cpu().numpy(), itertools.count())
    return sorted(dets, key=lambda d: (d[0], -d[1]))


def compare(a: list, b: list) -> tuple[bool, float, list]:
    same = [d[0] for d in a] == [d[0] for d in b]
    moves, ious = [], []
    if same:
        for (_, sa, ma, _), (_, sb, mb, _) in zip(a, b):
            moves.append(abs(sa - sb))
            union = np.logical_or(ma, mb).sum()
            ious.append(np.logical_and(ma, mb).sum() / union if union else 1.0)
    return same, max(moves, default=0.0), ious


def links(results: list) -> set:
    """The pairs of detections of different photos linked into one identity, each detection named by its photo and
    its place in :func:`detections`' order (comparable across runs that found the same classes)."""
    name = {}
    for p, res in enumerate(results):
        for rank, d in enumerate(detections(res)):
            name[(p, d[3])] = (p, rank)
    by_id: dict = {}
    for p, res in enumerate(results):
        for j, ident in enumerate(res.get("identity_ids", torch.zeros(0)).tolist()):
            by_id.setdefault(ident, []).append(name[(p, j)])
    return {(a, b) for members in by_id.values() for a, b in itertools.combinations(sorted(members), 2) if a[0] != b[0]}


def summary(name: str, rows: list) -> None:
    ious = [i for _, _, r in rows for i in r]
    print(f"{name:30} same classes {sum(s for s, _, _ in rows)}/{len(rows)}, largest score move "
          f"{max((m for _, m, _ in rows), default=0):.3f}, mask IoU lowest {min(ious, default=1):.3f} "
          f"mean {np.mean(ious or [1]):.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights")
    p.add_argument("images")
    p.add_argument("--imgsz", type=int, default=None, help="input size (default: the checkpoint's)")
    p.add_argument("--tiles", action="store_true", help="TTA tiles")
    p.add_argument("--scales", type=float, nargs="*", default=None, help="TTA scales, e.g. 1.0 1.5")
    p.add_argument("--max-side", type=int, default=None, help="resize images to this long side first (TTA crops)")
    p.add_argument("--sets", type=int, default=0, help="predict consecutive images in multiview sets of this size")
    p.add_argument("--limit", type=int, default=None, help="the first N images only")
    a = p.parse_args()
    m = EoMT(a.weights, device="cuda").model
    imgsz = a.imgsz or int(m.image_size)
    augment = {"flip": False, "scales": a.scales} if a.scales else False
    cfg = TTAConfig.resolve(augment, a.tiles)
    paths = sorted(x for x in Path(a.images).iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    imgs = []
    for x in paths[: a.limit]:
        im = Image.open(x).convert("RGB")
        if a.max_side and max(im.size) > a.max_side:
            s = a.max_side / max(im.size)
            im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
        imgs.append(im)
    if a.sets:
        units = [imgs[i:i + a.sets] for i in range(0, len(imgs) - a.sets + 1, a.sets)]

        def run(unit, amp):
            res = predict_set(m, unit, device="cuda", imgsz=imgsz, amp=amp)
            link_results(m, res)
            return res
    else:
        units = imgs

        def run(unit, amp):
            return [predict_image(m, unit, device="cuda", imgsz=imgsz, amp=amp, augment=augment, tiles=a.tiles)]

    with torch.no_grad():
        bf16 = [run(u, "bf16") for u in units]
        fp32 = [run(u, False) for u in units]
        report = install(m, plan(m, imgsz, tta=cfg, max_image_side=a.max_side,
                                 set_sizes=(a.sets,) if a.sets > 1 else ()))
        print("engines:", report["engines"], "refused:", report["refused"], "skipped:", report["skipped"])
        trt = [run(u, "bf16") for u in units]
        for name, other in (("TensorRT vs PyTorch bf16", trt), ("PyTorch fp32 vs bf16 (noise)", fp32)):
            summary(name, [compare(detections(x), detections(y))
                           for us, vs in zip(bf16, other) for x, y in zip(us, vs)])
            if a.sets:
                same = sum(all(compare(detections(x), detections(y))[0] for x, y in zip(us, vs))
                           and links(us) == links(vs) for us, vs in zip(bf16, other))
                print(f"{'':30} sets with the same detections and links {same}/{len(units)}")
        engine_forward = m.__dict__.get("forward")
        times = {"bf16": [], "tensorrt": []}
        for r in range(3):
            for i, u in enumerate(units):
                for mode in (("bf16", "tensorrt") if (i + r) % 2 == 0 else ("tensorrt", "bf16")):
                    if mode == "tensorrt" and engine_forward is not None:
                        m.forward = engine_forward
                    else:
                        m.__dict__.pop("forward", None)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    run(u, "bf16")
                    torch.cuda.synchronize()
                    if r:
                        times[mode].append((time.perf_counter() - t) * 1000)
        if engine_forward is not None:
            m.forward = engine_forward
    b, t = statistics.median(times["bf16"]), statistics.median(times["tensorrt"])
    unit = f"set of {a.sets}" if a.sets else "image"
    print(f"median per {unit}: bf16 {b:.1f} ms, TensorRT {t:.1f} ms ({b / t:.2f}x)")


if __name__ == "__main__":
    main()
