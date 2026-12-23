#!/usr/bin/env python
"""Write the average of several checkpoints' weights: a fine-tuned model with the one it started from (WiSE-FT), or several
trainings from one start (a model soup). It runs at the cost of one.

    python scripts/average.py mixed.pt runs/fine:0.5 runs/post:0.5              # a multi-view post-training goes last
    python scripts/average.py mixed.pt runs/fine:0.5 runs/post:0.5 --calibrate  # and thresholds of its own
    python scripts/average.py soup.pt runs/a runs/b runs/c                      # all alike
    python scripts/average.py mixed.pt runs/post:0.5 runs/new:0.5 --alone       # for photos predicted one by one

Each checkpoint is a .pt or a run folder (best.pt preferred), with its share after a colon (all or none; they sum to 1).
Everything but the weights is the last one's, which may have attribute heads that the others lack.
--alone leaves out what multi-view post-trainings have for sets of photos: then they need not go last.
--calibrate validates the average as the last one's run did (on its validation data, or on --data's) and saves the
thresholds it finds, as those the last checkpoint holds are of other weights: that of the links of a multi-view
post-training, and that of the detections when the run fits it (conf_thres: auto).
"""

from __future__ import annotations

import argparse
import math

from eomt import EoMT
from eomt.config import AUTO
from eomt.engine.train import fitted_conf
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
    p.add_argument("--alone", action="store_true", help="Without the multi-view parts: each photo by itself.")
    p.add_argument("--calibrate", action="store_true", help="Then fit its thresholds on the validation data.")
    p.add_argument("--data", default=None, help="Run config YAML of that data (default: the last checkpoint's own run).")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    paths, shares = zip(*map(share_of, args.weights))
    if len({x is None for x in shares}) > 1:
        raise SystemExit("give a share to every checkpoint, or to none")
    ckpt = average_checkpoints(paths, None if shares[0] is None else shares, alone=args.alone)
    linked, run = bool(ckpt.get("xview") or ckpt.get("matcher")), ckpt.get("run_config") or {}
    fit_conf = (run.get("inference") or {}).get("conf_thres") == AUTO
    if args.calibrate and not (linked or fit_conf):
        raise SystemExit(f"--calibrate: {paths[-1]} has no threshold to fit: it is no multi-view post-training (no links "
                         "between photos) and its run gives conf_thres a number")
    save_checkpoint(ckpt, args.out)
    print(f"[average] {args.out}: " + ", ".join(f"{x:.3g} x {path}" for path, x in ckpt["averaged"]))
    if args.calibrate:
        model, best_key = EoMT(args.out, device=args.device), (run.get("val") or {}).get("best_key")
        metrics = model.val(data=args.data, multiview=linked, workers=args.workers)
        kind = "bbox" if model.model.family == "detect" else "segm"
        keys = dict.fromkeys([f"{kind}/mAP", "photo/f1", *([best_key] if best_key in metrics else [])])
        if fit_conf:
            conf = fitted_conf(metrics, best_key)
            if conf is not None:
                model.model.inference["conf_thres"] = conf
            print(f"conf_thres: {model.model.inference.get('conf_thres')}")
        if linked:
            links = "sets/match_gated" if model.model.link_group_by else "sets/match"
            if math.isfinite(metrics[f"{links}/thres"]):
                model.model.match_thres = metrics[f"{links}/thres"]
            else:
                print("[average] the validation sets give no threshold: the links keep the last checkpoint's")
            keys = [f"{links}/thres", f"{links}/f1", f"sets/{kind}/mAP_alone", f"sets/{kind}/mAP_set"]
        model.save(args.out)
        for key in keys:
            print(f"{key}: {metrics.get(key, math.nan):.4f}")


if __name__ == "__main__":
    main()
