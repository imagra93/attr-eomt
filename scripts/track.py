#!/usr/bin/env python
"""Follow the objects of a video with a trained EoMT model (``pip install "attr-eomt[track]"``): the video drawn, and what it had.

    python scripts/track.py runs/train/eomt-l video.mp4              # each frame, as they come
    python scripts/track.py runs/train/eomt-l video.mp4 --whole      # the video seen to its end before the first frame is drawn
    python scripts/track.py runs/train/eomt-l video.mp4 --every 4    # the model looks at one frame out of 4; the marks go with the picture

Writes ``<out>/<name>.mp4``, each object in a colour of its own, and ``<out>/<name>.json``, a row for each (``Tracker.inventory``).
The confidence threshold and the other inference settings default to the checkpoint's (its run config's ``inference``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eomt import EoMT
from eomt.config import SCORES


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", help="Checkpoint .pt or a run/weights folder.")
    p.add_argument("source", help="Video file, folder of images in order, or camera (its number or its address).")
    p.add_argument("--out", default="runs/track", help="Output folder.")
    p.add_argument("--conf", type=float, default=None, help="Confidence threshold (default: the checkpoint's).")
    p.add_argument("--score", choices=SCORES, default=None, help="What --conf cuts (default: the checkpoint's).")
    p.add_argument("--imgsz", type=int, default=None, help="Input size (default: the trained size).")
    p.add_argument("--window", type=int, default=8, help="Looks that decide together what is shown (1: each by itself).")
    p.add_argument("--every", type=int, default=1, metavar="N", help="The model looks at one frame out of N.")
    p.add_argument("--whole", action="store_true", help="See the video to its end first, and show in each frame what it has.")
    p.add_argument("--by-place", default="", metavar="NAMES",
                   help="Attributes ('class' too) that are of the place where an object is, comma-separated.")
    p.add_argument("--least", type=int, default=1, metavar="N", help="List the objects that were shown in N looks or more.")
    p.add_argument("--no-plot", action="store_true", help="Only the list.")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    model = EoMT(args.weights, device=args.device)
    video = model.track(int(args.source) if args.source.isdigit() else args.source, plot=not args.no_plot, save=args.out, whole=args.whole,
                        every=args.every, conf_thres=args.conf, score=args.score, imgsz=args.imgsz, window=args.window,
                        by_place=[name for name in args.by_place.split(",") if name])
    rows = video.run().inventory(least=args.least)
    out = Path(args.out) / f"{Path(args.source).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"#{r['track_id']} {' '.join([r['class_name'], *r['attributes'].values()])} {r['score']:.2f}: frames {r['first']} to {r['last']}")
    print(out)


if __name__ == "__main__":
    main()
