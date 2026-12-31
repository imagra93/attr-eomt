#!/usr/bin/env python
"""Make a faster model out of a trained one, on photos without labels and with that model as the only teacher.

    python scripts/slim.py best.pt --faster 0.3 --out fast.pt                      # 30 % less time: what this model misses least
    python scripts/slim.py best.pt --data photos/ --mlp 0.5 --blocks 4 --out fast.pt  # half the neurons of the ViT's MLPs, 4 blocks less
    python scripts/slim.py best.pt --data run.yaml --mlp 0.5 --steps 0             # fitted in seconds, not trained

What is left is fitted to what the whole model gives and then trained to answer the same (EoMT.slim). Compare the two with
scripts/val.py.
"""

from __future__ import annotations

import argparse
import json

from eomt import EoMT


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", help="Checkpoint .pt or a run/weights folder.")
    p.add_argument("--data", default=None, help="Photos like those it will see, whose labels are not read: a folder or a run config "
                   "YAML (its training photos). Default: those the model was trained on.")
    p.add_argument("--out", default="runs/slim/fast.pt", help="The checkpoint to write.")
    p.add_argument("--faster", type=float, default=None, metavar="SHARE",
                   help="Share of the time to save (0: nothing goes; what TensorRT needs to run it in INT8 is measured), or say what goes:")
    p.add_argument("--blocks", type=int, nargs="+", default=None, metavar="N",
                   help="how many ViT blocks (one number), or which ones (from 0, two or more)")
    p.add_argument("--mlp", type=float, default=None, help="share of the neurons of the other blocks' MLPs to keep")
    p.add_argument("--fpn-blocks", type=int, nargs="+", default=None, metavar="I",
                   help="query blocks, from 0, that go on reading the multi-scale bank")
    p.add_argument("--fpn-scales", type=float, nargs="+", default=None, metavar="S", help="levels of the bank that stay, as 1 0.5")
    p.add_argument("--detail-branch", type=json.loads, default=None, metavar="JSON",
                   help="""settings to change of the pixel-detail branch, as '{"fine": false}'; false: without it""")
    p.add_argument("--steps", type=int, default=1500, help="Training steps after the fit (0: none).")
    p.add_argument("--batch", type=int, default=4, help="Photos per step.")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    cuts = {k: getattr(args, k) for k in ("blocks", "mlp", "fpn_blocks", "fpn_scales", "detail_branch")
            if getattr(args, k) is not None}
    if len(cuts.get("blocks", ())) == 1:
        cuts["blocks"] = cuts["blocks"][0]
    EoMT(args.weights, device=args.device, tensorrt=False).slim(args.data, save=args.out, faster=args.faster, steps=args.steps,
                                                                batch=args.batch, lr=args.lr, workers=args.workers, **cuts)


if __name__ == "__main__":
    main()
