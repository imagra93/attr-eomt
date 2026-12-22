#!/usr/bin/env python
"""Write the average of several checkpoints' weights: a fine-tuned model with the one it started from (WiSE-FT), or several
trainings from one start (a model soup). It runs at the cost of one.

    python scripts/average.py mixed.pt runs/fine:0.5 runs/post:0.5              # a multi-view post-training goes last
    python scripts/average.py mixed.pt runs/fine:0.5 runs/post:0.5 --calibrate  # and the threshold of its links
    python scripts/average.py soup.pt runs/a runs/b runs/c                      # all alike

Each checkpoint is a .pt or a run folder (best.pt preferred), with its share after a colon (all or none; they sum to 1).
Everything but the weights is the last one's. --calibrate validates the average as the last one's post-training did (on its
validation data, or on --data's) and saves the links' threshold it finds: the one the last checkpoint holds is of other
weights.
"""

from __future__ import annotations

import argparse
import math

from eomt import EoMT
from eomt.serialization import average_checkpoints, save_checkpoint


def share_of(arg: str) -> tuple[str, float | None]:
    """``"runs/fine:0.5"`` -> ``("runs/fine", 0.5)``; without a share (or a colon of a Windows drive), ``None``."""
    path, colon, share = arg.rpartition(":")
    try:
        return (path, float(share)) if colon else (arg, None)
    except ValueError:
        return arg, None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="The checkpoint to write.")
    p.add_argument("weights", nargs="+", metavar="WEIGHTS[:SHARE]", help="Checkpoints or run folders, two or more.")
    p.add_argument("--calibrate", action="store_true", help="Then set the links' threshold on the validation sets (multiview).")
    p.add_argument("--data", default=None, help="Run config YAML of those sets (default: the last checkpoint's own run).")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    paths, shares = zip(*map(share_of, args.weights))
    if len({x is None for x in shares}) > 1:
        raise SystemExit("give a share to every checkpoint, or to none")
    ckpt = average_checkpoints(paths, None if shares[0] is None else shares)
    if args.calibrate and not (ckpt.get("xview") or ckpt.get("matcher")):
        raise SystemExit(f"--calibrate: {paths[-1]} is no multi-view post-training, it has no links between photos")
    save_checkpoint(ckpt, args.out)
    print(f"[average] {args.out}: " + ", ".join(f"{x:.3g} x {path}" for path, x in ckpt["averaged"]))
    if args.calibrate:
        model = EoMT(args.out, device=args.device)
        metrics = model.val(data=args.data, multiview=True, workers=args.workers)
        links = "sets/match_gated" if model.model.link_group_by else "sets/match"
        if math.isfinite(metrics[f"{links}/thres"]):
            model.model.match_thres = metrics[f"{links}/thres"]
            model.save(args.out)
        else:
            print("[average] the validation sets give no threshold: the links keep the last checkpoint's")
        for key in (f"{links}/thres", f"{links}/f1", "sets/segm/mAP_alone", "sets/segm/mAP_set"):
            print(f"{key}: {metrics.get(key, math.nan):.4f}")


if __name__ == "__main__":
    main()
