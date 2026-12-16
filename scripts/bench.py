#!/usr/bin/env python
"""Time and GPU memory of training and inference, by how many photos go together: batches, and sets of one subject.

    python scripts/bench.py step --size l --batch 1 2 4 8              # training: ms per photo and peak memory
    python scripts/bench.py step --size l --batch 4 --compile          # the same with the blocks through torch.compile
    python scripts/bench.py step --size l --package ../attr-eomt-main  # another checkout (a git worktree of main)
    python scripts/bench.py infer --size l --batch 1 2 4 8 16 32       # inference: batches of unrelated photos
    python scripts/bench.py views --size l                             # sets of 1, 2, 4, 8 ... photos of one subject

Each goes on until a size does not fit. The photos and their masks are made up (random pixels, soft discs) and the
weights random: no dataset or checkpoint is needed, and neither changes the time. ``step`` is the trainer's: bfloat16,
masked attention, matching, losses, backward, and for every ``--nominal`` photos, whatever the batch, one step of the
optimizer (gradient clipping, AdamW) and the EMA. ``infer`` is the network alone, in PyTorch (``tensorrt_check.py``
times TensorRT on your photos). ``views`` runs the photos of one set together: the forward at inference, and a step of
a multi-view post-training (cross-view attention and set matcher) with each preset of what trains. Run it with nothing
else on the GPU; the lines are rows of a Markdown table.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import time
from pathlib import Path


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("step", "infer", "views"))
    p.add_argument("--size", default="l", choices=("s", "b", "l"))
    p.add_argument("--imgsz", type=int, default=644)
    p.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4, 8, 16], help="step, infer: photos per batch")
    p.add_argument("--nominal", type=int, default=16, help="step: photos per optimizer step (train.nominal_batch)")
    p.add_argument("--views", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 24, 32, 48, 64],
                   help="views: photos per set")
    p.add_argument("--modes", nargs="+", default=["predict", "new", "query_blocks"],
                   choices=("predict", "new", "query_blocks"), help="views: inference, and what a post-training trains")
    p.add_argument("--instances", type=int, default=10, help="instances per photo (default 10)")
    p.add_argument("--classes", type=int, default=80)
    p.add_argument("--freeze", type=int, default=None, help="step: optim.freeze_blocks (default: the trainer's)")
    p.add_argument("--no-detail", action="store_true", help="without the pixel-detail branch (detail_width: 0)")
    p.add_argument("--mask-free", action="store_true", help="step: no masked attention, as at the end of a training")
    p.add_argument("--compile", action="store_true", help="the model's blocks through torch.compile")
    p.add_argument("--steps", type=int, default=12, help="timed steps (the median is shown), after --warmup")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--package", default=None, help="import eomt from this checkout instead of this one")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def make_batch(torch, n: int, instances: int, classes: int, size: int, device):
    """``n`` random photos with ``instances`` soft discs each; the same instances (ids) in every photo."""
    g = torch.Generator().manual_seed(0)
    at = torch.arange(size) + 0.5
    masks = []
    for _ in range(n):
        c, r = torch.rand(instances, 2, generator=g) * size, size * (0.01 + 0.15 * torch.rand(instances, generator=g))
        far = ((at[None, :, None] - c[:, 0, None, None]) ** 2 + (at[None, None] - c[:, 1, None, None]) ** 2).sqrt()
        masks.append((r[:, None, None] - far + 0.5).clamp(0, 1).to(device))
    x = torch.randn(n, 3, size, size, generator=g).to(device)
    return x, masks, [torch.randint(0, classes, (instances,), generator=g).to(device) for _ in range(n)]


def compile_blocks(net) -> None:
    """The blocks a training step repeats, each through ``torch.compile`` in place (the state dict keeps its keys)."""
    e = net.eomt
    parts = [*e.layers, e.upscale_block, e.mask_head, *getattr(e, "cross_blocks", [])]
    parts += [m for m in (getattr(e, "fpn", None), getattr(e, "detail_branch", None)) if m is not None]
    for m in parts:
        m.compile()


class Meter:
    """Median time of a repeated call and the peak memory of the GPU over it."""

    def __init__(self, torch, device, steps: int, warmup: int):
        self.torch, self.device, self.steps, self.warmup = torch, device, steps, warmup

    def _wait(self) -> None:
        if self.device.type in ("cuda", "mps"):
            getattr(self.torch, self.device.type).synchronize()

    def __call__(self, step) -> tuple[float, float]:
        """``(seconds, GiB)`` of ``step()``."""
        cuda = self.torch.cuda if self.device.type == "cuda" else None
        if cuda:
            cuda.reset_peak_memory_stats()
        times = []
        for i in range(self.warmup + self.steps):
            self._wait()
            t = time.perf_counter()
            step()
            self._wait()
            times.append(time.perf_counter() - t)
        gib = cuda.max_memory_allocated() if cuda else (
            self.torch.mps.driver_allocated_memory() if self.device.type == "mps" else float("nan"))
        return statistics.median(times[self.warmup:]), gib / 2**30


def main() -> None:
    a = parse()
    sys.path.insert(0, str(Path(a.package or Path(__file__).resolve().parents[1]).resolve()))
    import torch

    import eomt
    from eomt.ema import ModelEMA
    from eomt.engine.train import DEFAULT_FREEZE_BLOCKS, TRAINABLE_PRESETS, build_multiview_optimizer, build_optimizer
    from eomt.matcher import set_match_loss
    from eomt.model import build_model

    dev = torch.device(a.device)
    name = torch.cuda.get_device_name() if dev.type == "cuda" else str(dev)
    if dev.type == "cuda":  # as the trainer sets them
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.benchmark = True
    print(f"EoMT-{a.size.upper()} at {a.imgsz} px, {a.instances} instances per photo, {name}, "
          f"torch {torch.__version__}, eomt of {Path(eomt.__file__).parents[1]}"
          + (", compiled" if a.compile else "") + "\n", flush=True)
    meter = Meter(torch, dev, a.steps, a.warmup)
    detail = None if a.no_detail else {"width": 128, "fine": True, "upscale": True, "deform": True}

    def build(**kw):
        torch.manual_seed(0)
        net = build_model(a.size, nc=a.classes, imgsz=a.imgsz, fpn_scales=(2.0, 1.0, 0.5), detail_branch=detail, **kw)
        net.to(dev)
        if a.compile:
            compile_blocks(net)
        return net

    def training(net, opt, batch, set_ids=None, accum: int = 1):
        """An optimizer step of the trainer over ``accum`` micro-batches (``batch`` each time)."""
        ema = ModelEMA(net)
        x, masks, classes = batch
        ids = [torch.arange(len(m)) for m in masks]  # every photo of a set shows the same instances

        def step():
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.autocast(dev.type, dtype=torch.bfloat16):
                    out = net(x, mask_labels=masks, class_labels=classes, set_ids=set_ids)
                    loss = out["loss"]
                    if set_ids is not None:
                        loss = loss + set_match_loss(net, out, out["indices"], ids, set_ids)
                (loss / accum).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)
            opt.step()
            ema.update(net)

        return step

    def inference(net, n: int, set_ids=None):
        """The forward of ``n`` photos."""
        x = make_batch(torch, n, 1, a.classes, a.imgsz, dev)[0]

        @torch.no_grad()
        def step():
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                net(x, set_ids=set_ids)

        return step

    def series(values, make, accum=lambda n: 1):
        """A table row per value of ``values`` (photos; ``accum`` of them run per step), until one does not fit."""
        for n in values:
            step = None
            try:
                step = make(n)
                seconds, gib = meter(step)
                ms = 1e3 * seconds / accum(n)
                print(f"| {n} | {ms:.0f} | {ms / n:.1f} | {gib:.2f} |", flush=True)
            except torch.OutOfMemoryError:
                print(f"| {n} | does not fit | | |", flush=True)
                break
            finally:
                del step
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        print(flush=True)

    if a.what == "step":
        net = build().train()
        net.eomt.set_attn_mask_probs([0.0 if a.mask_free else 1.0] * net.config.num_blocks)
        freeze = DEFAULT_FREEZE_BLOCKS.get(a.size, 0) if a.freeze is None else a.freeze
        for n, p in net.named_parameters():
            if freeze and n.startswith(("eomt.embeddings.", *(f"eomt.layers.{i}." for i in range(freeze)))):
                p.requires_grad_(False)
        opt = build_optimizer(net, 1e-4, 0.05, 1.0, 0.8)

        def accum(n: int) -> int:  # as the trainer
            return max(1, round(a.nominal / n))

        print(f"Training, {freeze} blocks frozen, an optimizer step every {a.nominal} photos (its share in the times)\n"
              "\n| batch | ms per batch | ms per photo | peak GiB |\n|---|---|---|---|")
        series(a.batch, lambda n: training(net, opt, make_batch(torch, n, a.instances, a.classes, a.imgsz, dev),
                                           accum=accum(n)), accum)
        return

    if a.what == "infer":
        net = build().eval()
        print("Inference, unrelated photos\n\n| batch | ms per batch | ms per photo | peak GiB |\n|---|---|---|---|")
        series(a.batch, lambda n: inference(net, n))
        return

    for mode in a.modes:
        net = build(xview={"max_views": max(a.views)}, matcher={})
        title = "Photos of a set predicted together" if mode == "predict" else f"Post-training step, trainable: {mode}"
        print(f"{title}\n\n| photos together | ms | ms per photo | peak GiB |\n|---|---|---|---|", flush=True)
        if mode == "predict":
            net.eval()

            def make(n):
                return inference(net, n, torch.zeros(n, dtype=torch.long))
        else:
            net.train()
            opt = build_multiview_optimizer(net, 1e-4, 0.05, TRAINABLE_PRESETS[mode])

            def make(n):
                batch = make_batch(torch, n, a.instances, a.classes, a.imgsz, dev)
                return training(net, opt, batch, torch.zeros(n, dtype=torch.long))
        series(a.views, make)
        del net, make
        gc.collect()


if __name__ == "__main__":
    main()
