#!/usr/bin/env python
"""Write a checkpoint for deployment: a copy with its Linear and Conv weights in bf16 (or fp16), about half the file, or with
--onnx its ONNX graphs, for what runs without PyTorch.

In the copy, norms, embeddings and the other parameters stay fp32, and everything the checkpoint records is kept (classes,
heads, inference settings, link calibration, the run that made it, its epoch and metrics).

    python scripts/export.py runs/train/multiview/weights/best.pt deploy/best_bf16.pt
    python scripts/export.py runs/train/multiview deploy/best_fp16.pt --dtype fp16
    python scripts/export.py runs/old/weights/last.pt deploy/last_bf16.pt --ema   # a trainer state's EMA weights
    python scripts/export.py best.pt deploy/onnx --onnx --imgsz 644 504           # a graph per input shape, one file of weights

A run of attr-eomt >= 3.2.0 writes its last epoch's EMA weights itself (weights/final.pt); --ema takes them from an
older run's last.pt (its EMA, LoRA merged).

EoMT(path) loads it back into an fp32 model, with the rounded weights.
"""

from __future__ import annotations

import argparse

from eomt import EoMT


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", help="Checkpoint .pt or a run/weights folder (best.pt preferred).")
    p.add_argument("out", help="The checkpoint to write, or with --onnx the folder.")
    p.add_argument("--dtype", default=None, choices=("bf16", "fp16"),
                   help="Precision of the weights (default bf16; with --onnx fp32, or fp16 for a GPU).")
    p.add_argument("--onnx", action="store_true", help="ONNX graphs instead of a checkpoint (EoMT.export).")
    p.add_argument("--imgsz", type=int, nargs="+", default=None, help="With --onnx: the input sizes (default: the trained one).")
    p.add_argument("--ema", action="store_true", help="From a trainer state (last.pt): its EMA weights, not the raw.")
    args = p.parse_args()
    if args.onnx and args.dtype == "bf16" or args.imgsz and not args.onnx:
        p.error("--onnx takes fp32 or fp16, and --imgsz is for --onnx")
    model = EoMT(args.weights, device="cpu", ema=args.ema, tensorrt=False)
    if args.onnx:
        model.export("onnx", args.out, imgsz=args.imgsz, dtype=args.dtype or "fp32")
        return
    dtype = args.dtype or "bf16"
    model.save(args.out, dtype=dtype)
    print(f"[export] {args.out}: {dtype} Linear / Conv weights")


if __name__ == "__main__":
    main()
