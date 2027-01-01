"""Slimming: a faster model made from a trained one, with that one as its only teacher.

:func:`cut` takes parts out of a copy of a model and fits what is left to what the whole one gives, block by block: linear
least squares on the tokens of about a hundred photos without labels, in seconds. :func:`heal` then trains it a little, on more
photos without labels, to answer what the whole one answers: query ``i`` of one learns from query ``i`` of the other, so nothing
has to be matched.
"""

from __future__ import annotations

import collections
import copy
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .._log import LOG
from ..box_loss import box_cxcywh_to_xyxy, generalized_box_iou, paired_box_iou
from ..config import INFERENCE_DEFAULTS
from ..data.coco import init_worker
from ..model import DEFORM_HEADS, Bridge, _resize
from ..preprocess import open_image, preprocess_numpy, rect_canvas
from ..serialization import checkpoint_of, model_of, save_checkpoint
from .batches import Batches
from .fast import fused
from .int8 import measure
from .predict import _amp_dtype, _iter_sources, predict_batch
from .validate import _greedy_pairs, _shape_iou

#: What each part of the answers weighs in :func:`healing_loss`. The attributes as much as the masks: with less, what only one of
#: them needs would look free (left and right live in the last query block's reading of the bank, and the masks do not miss it).
WEIGHTS = {"class": 2.0, "mask": 5.0, "dice": 5.0, "box": 2.0, "quality": 2.0, "attributes": 5.0, "embedding": 1.0, "tokens": 10.0}
#: What a distance of :func:`scan` still costs after the healing, by what goes, against the neurons': from the mAP that each lost
#: in the models measured. What the queries read in the finest level of the bank, or with the deformable attention, they learn to
#: read elsewhere; a whole detail branch, half the masks' resolution with it, is not made up for.
LEFT = {"fine": 0.25, "deform": 0.25, "detail_branch": 3.0, "fpn_blocks": 0.5, "fpn_scales": 0.25, "mlp": 1.0, "blocks": 2.5}
#: The error with which a fit reads its inputs: that of a neuron in float16.
READ = 1e-3
#: What is nearly free (:func:`choose`): what costs less than this for the whole time of a photo, in proportion. Healed, what is
#: under it cost 0.003 of mAP at most, 0.001 of F1 and no attribute in the models measured.
FREE = 2.5


def _amp(device: torch.device):
    """The autocast that :func:`eomt.engine.predict.predict` runs in on ``device``, to enter as often as needed."""
    dtype = _amp_dtype(device, "auto")
    return lambda: torch.autocast(device.type, dtype, enabled=dtype is not None)


# ------------------------------------------------------------------------------------------------------------------- photos


class Photos(Dataset):
    """Photo files as ``model`` reads them, each on its own canvas (:func:`eomt.preprocess.rect_canvas`): no labels. ``most``:
    of more, some ``most`` of them."""

    def __init__(self, files, model, *, most: int | None = None, seed: int = 0):
        self.files = [Path(f) for f in files] if isinstance(files, (list, tuple)) else list(_iter_sources(files))
        if not self.files:
            raise ValueError(f"no photos in {files}")
        if most and len(self.files) > most:
            self.files = random.Random(seed).sample(self.files, most)
        self.imgsz, self.patch, self.norm = model.image_size, model.patch_size, (model.pixel_mean, model.pixel_std)
        self.letterbox = bool(getattr(model, "preprocess_letterbox", True))
        self.rect = bool(getattr(model, "rect", False)) and self.letterbox
        with ThreadPoolExecutor(16) as pool:
            self.canvas = list(pool.map(self._canvas, self.files))

    def _canvas(self, file: Path) -> tuple[int, int]:
        if not self.rect:
            return self.imgsz, self.imgsz
        with Image.open(file) as img:  # the header alone
            sides = img.size if img.getexif().get(0x0112, 1) < 5 else img.size[::-1]  # turned upright, as it will be read
        return rect_canvas(*sides[::-1], self.imgsz, self.patch)

    def __len__(self) -> int:
        return len(self.files)

    def split(self, n: int, *, seed: int) -> tuple[Photos, Photos]:
        """``n`` of the photos, at random, and the others."""
        some, parts = set(random.Random(seed).sample(range(len(self)), n)), (copy.copy(self), copy.copy(self))
        for part, inside in zip(parts, (True, False)):
            part.files, part.canvas = ([x for i, x in enumerate(xs) if (i in some) == inside] for xs in (self.files, self.canvas))
        return parts

    def image(self, file: Path) -> Image.Image:
        """The photo; or a blank one, from which nothing is learned, if the file is cut short: one in thousands ends nothing."""
        try:
            return open_image(file)
        except OSError as e:
            if e.errno:  # the disk's error, not the file's
                raise
            LOG.warning(f"[slim] a photo cannot be read ({type(e).__name__}): a blank one in its place")
            return Image.new("RGB", (self.imgsz, self.imgsz))

    def __getitem__(self, key: tuple[int, int, int]) -> torch.Tensor:
        i, (mean, std) = key[1], self.norm
        x, _ = preprocess_numpy(self.image(self.files[i]), self.imgsz, letterbox=self.letterbox, mean=mean, std=std)
        h, w = self.canvas[i]
        return torch.from_numpy(x[:, :h, :w].copy())

    def batches(self, batch: int, steps: int, *, seed: int, workers: int):
        """``steps`` batches of photos of one shape, in as many passes over the photos as they take."""
        order = Batches(len(self), batch, seed=seed, drop_last=len(self) >= batch, shapes=self.canvas)
        loader = DataLoader(self, batch_sampler=order, num_workers=workers, collate_fn=_stack, worker_init_fn=init_worker,
                            persistent_workers=workers > 0, prefetch_factor=4 if workers else None)
        done = 0
        while True:
            for x in loader:
                yield x
                done += 1
                if done == steps:
                    return
            order.epoch += 1

    def sample(self, n: int, device, *, seed: int, workers: int) -> list[torch.Tensor]:
        """Some ``n`` of the photos, on ``device``, in batches of 4 of one shape."""
        batch = min(4, len(self))
        steps = max(1, min(n, len(self)) // batch)
        return [x.to(device) for x in self.batches(batch, steps, seed=seed, workers=workers)]


def _stack(photos: list[torch.Tensor]) -> torch.Tensor:
    """A batch; the last few of an epoch may be of several shapes: padded."""
    h, w = (max(p.shape[d] for p in photos) for d in (1, 2))
    return torch.stack([F.pad(p, (0, w - p.shape[2], 0, h - p.shape[1])) for p in photos])


# ------------------------------------------------------------------------------------------------------------------ the cut


class _Fit:
    """The linear map from ``z`` to ``y`` with the least squared error, from batches of rows of both. Each input counts in units
    of its own deviation: a few activations of a ViT are thousands of times the others."""

    def __init__(self):
        self.n = 0

    def add(self, z: torch.Tensor, y: torch.Tensor) -> None:
        z, y = (t.float().flatten(0, -2) for t in ((z.cpu(), y.cpu()) if z.is_mps else (z, y)))  # no float64 on an Apple GPU
        if not self.n:
            self.z0, self.scale, self.y0 = z.mean(0), z.std(0).clamp(min=1e-6), y.mean(0)
            self.zz = self.yz = self.z = self.y = 0.0
        z, y = (z - self.z0) / self.scale, y - self.y0
        for a, b in zip(z.split(512), y.split(512)):  # few at a time: a long sum in fp32 strays by more than the ridge
            self.zz, self.yz = self.zz + (a.T @ a).double(), self.yz + (b.T @ a).double()
        self.z, self.y, self.n = self.z + z.double().sum(0), self.y + y.double().sum(0), self.n + len(z)

    def solve(self, keep: int | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(kept, weight, bias)``: the ``keep`` inputs (all) that give ``y`` best together and the map from them. An input that
        leaves costs its weight squared over its own entry of the inverse (optimal brain surgeon), and the others are fitted
        again without it; a tenth of them leave at each round."""
        mz, my = self.z / self.n, self.y / self.n
        c, d = self.zz / self.n - mz[:, None] * mz, self.yz / self.n - my[:, None] * mz
        dev = c.diagonal().clamp(min=1e-12).sqrt()
        c, d, left = c / dev[:, None] / dev, d / dev, torch.arange(len(c), device=c.device)
        # fp32 on a GPU strays by 2e-4: with less, some inputs that say the same blow up. And float16 reads each with an error:
        # neurons that hardly ever move would take weights of thousands, for nothing but that
        ridge = 1e-3 + (READ / (self.scale * dev)).square()
        while True:
            a = c[left][:, left]
            a.diagonal().add_(ridge[left])
            root = torch.linalg.cholesky(a)
            extra = len(left) - (keep or len(left))
            if not extra:
                break
            inverse = torch.cholesky_inverse(root)
            cost = (inverse @ d[:, left].T).square().sum(1) / inverse.diagonal()
            left = left[cost.topk(len(left) - min(extra, max(1, len(left) // 10))).indices.sort().values]
        weight = torch.cholesky_solve(d[:, left].T, root).T / (self.scale * dev)[left]
        bias = self.y0 + my - weight @ (self.z0 + self.scale * mz)[left]
        return left, weight.float(), bias.float()


def _linear(like: torch.nn.Linear, weight: torch.Tensor, bias: torch.Tensor) -> torch.nn.Linear:
    new = torch.nn.Linear(weight.shape[1], weight.shape[0], device="meta")
    new.weight, new.bias = (torch.nn.Parameter(t.to(like.weight).contiguous()) for t in (weight, bias))
    return new


@torch.no_grad()
def _lighten(model, inputs: list[torch.Tensor], out: set[int], mlp: float, amp) -> list[int]:
    """Take the ViT blocks ``out`` and the neurons beyond the share ``mlp`` out of ``model``, in place, and fit the rest. Two
    copies of the photos' tokens go up the blocks: those of the whole model and those of the slimmed one. What is fitted at each
    block takes the slimmed one's to where the whole one's are after it, so the error of the blocks before is taken out too.
    Returns the ``layers`` of its ``arch`` (:func:`eomt.model.check_arch`)."""
    e, first, layers = model.eomt, model.config.num_hidden_layers - model.config.num_blocks, []

    def run(step, tokens: list[torch.Tensor]) -> list[torch.Tensor]:
        with amp():
            return [step(h).float() for h in tokens]

    whole = run(e.embeddings, inputs)
    slim, i = whole, 0
    while i < first:
        block, last, alike, fit = e.layers[i], i, slim is whole, _Fit()
        while i in out and last + 1 in out:
            last += 1
        for gone in e.layers[i:last + 1]:
            whole = run(gone, whole)
        if i in out:  # a bridge in place of the run
            for h, y in zip(slim, whole):
                fit.add(h, y - h)
            _, weight, bias = fit.solve()
            block, alike = Bridge(model.config).to(weight), False
            block.proj = _linear(block.proj, weight, bias)
        elif not isinstance(block, Bridge) and (mlp < 1 or not alike):  # a thinner MLP, or the same one, to repair with
            net, width, alike = block.mlp, block.mlp.fc1.out_features, False
            for h, y in zip(slim, whole):
                with amp():
                    h = h + block.layer_scale1(block.attention(block.norm1(h)))
                    z = net.activation(net.fc1(block.norm2(h)))
                fit.add(z, (y - h) / block.layer_scale2.lambda1)
            left, weight, bias = fit.solve(width if mlp >= 1 else max(1, round(width * mlp / 64)) * 64)
            # an output whose layer scale is nearly 0 would need weights that float16 cannot hold: the scale grows, and they stay
            # as large as they were
            grow = (weight.norm(dim=1) / net.fc2.weight.norm(dim=1)).clamp(min=1)
            block.layer_scale2.lambda1.mul_(grow)
            net.fc1, net.fc2 = (_linear(net.fc1, net.fc1.weight[left], net.fc1.bias[left]),
                                _linear(net.fc2, weight / grow[:, None], bias / grow))
        slim = whole if alike else run(block, slim)
        layers.append((0 if isinstance(block, Bridge) else block.mlp.fc1.out_features, block))
        i = last + 1
    layers += [(b.mlp.fc1.out_features, b) for b in e.layers[first:]]
    e.layers = torch.nn.ModuleList([b for _, b in layers])
    return [w for w, _ in layers]


def _levels(ckpt: dict, scales) -> None:
    """Leave only the levels ``scales`` in the pyramid of a checkpoint. Without the finest, the detail branch has no level to add
    its own detail to, and the deformable attention samples only the branch's features."""
    had = [float(s) for s in ckpt["fpn_scales"]]
    stay = [i for i, s in enumerate(had) if s in {float(s) for s in scales}]
    if len(stay) != len(set(scales)) or not stay:
        raise ValueError(f"fpn_scales={list(scales)}: some of the pyramid's levels, {had}")
    state = {}
    for key, value in ckpt["model"].items():
        if key.startswith("eomt.fpn.blocks."):
            level, rest = key.removeprefix("eomt.fpn.blocks.").split(".", 1)
            if int(level) not in stay:
                continue
            key = f"eomt.fpn.blocks.{stay.index(int(level))}.{rest}"
        elif key == "eomt.bank.level_embed.weight":
            value = value[stay]
        elif 2.0 in had and had.index(2.0) not in stay and key.startswith("eomt.detail_branch.deform."):
            if key.split(".")[4] in ("offsets", "weights"):  # (heads, levels, ...): the branch's own level
                value = value.unflatten(0, (DEFORM_HEADS, 2, -1))[:, 0].flatten(0, 1)
        state[key] = value
    ckpt["model"], ckpt["fpn_scales"] = state, tuple(had[i] for i in stay)
    if 2.0 not in ckpt["fpn_scales"] and ckpt.get("detail_branch"):
        ckpt["detail_branch"] = {**ckpt["detail_branch"], "fine": False}


@torch.no_grad()
def _run(model, inputs: list[torch.Tensor], n: int, amp) -> range:
    """The ``n`` consecutive ViT blocks below the queries that a bridge stands for best: the ones without which the answers move
    least, with nothing else fitted."""
    e, first = model.eomt, model.config.num_hidden_layers - model.config.num_blocks
    with amp():
        at = [[e.embeddings(x) for x in inputs]]  # the tokens before each block, and after the last
        for layer in e.layers[:first]:
            at.append([layer(h) for h in at[-1]])
        whole = [_answers(model, x, h, first) for x, h in zip(inputs, at[first])]

    def cost(i: int) -> float:
        fit, total = _Fit(), 0.0
        for h, y in zip(at[i], at[i + n]):
            fit.add(h, y.float() - h.float())
        _, weight, bias = fit.solve()
        with amp():
            for x, h, t in zip(inputs, at[i], whole):
                h = h + F.linear(h, weight, bias)
                for layer in e.layers[i + n:first]:
                    h = layer(h)
                total += _far(model, model, t, _answers(model, x, h, first))
        return total

    start = min(range(first - n + 1), key=cost)
    return range(start, start + n)


def cut(model: torch.nn.Module, photos=None, *, blocks=(), mlp: float = 1.0, fpn_blocks=None, fpn_scales=None,
        detail_branch: dict | bool | None = None, sample: int = 96, workers: int = 8, seed: int = 0) -> torch.nn.Module:
    """A copy of ``model`` with less in it.

    ``blocks``: the ViT blocks to take out, among those below the queries (from 0), or how many: the run of them that the answers
    miss least. Each run of consecutive ones leaves a :class:`~eomt.model.Bridge`. ``mlp``: the share of the neurons of the other
    blocks' MLPs to keep. Both need ``photos`` (a folder or a list of files): what is left is fitted on ``sample`` of them.
    ``fpn_blocks``: the query blocks (from 0) that go on reading the multi-scale bank; ``fpn_scales``: the levels that stay in it.
    ``detail_branch``: the settings to change of the pixel-detail branch (``{"deform": False}``), or ``False``: without it."""
    first = model.config.num_hidden_layers - model.config.num_blocks
    many, out = (blocks, set()) if isinstance(blocks, int) else (0, set(blocks))
    if out and not 0 <= min(out) <= max(out) < first or not 0 <= many < first:
        raise ValueError(f"blocks {blocks}: only those below the queries can go, 0 to {first - 1}")
    if not 0 < mlp <= 1:
        raise ValueError(f"mlp={mlp}: the share of the neurons to keep, more than 0 and up to 1")
    if (out or many) and (model.xview_cfg or {}).get("trunk"):
        raise ValueError("this model's cross-view attention lives in the ViT blocks too (xview.trunk): they cannot go")
    if not (fpn_blocks is None and fpn_scales is None) and not model.fpn_scales:
        raise ValueError("fpn_blocks and fpn_scales: this model has no multi-scale bank")
    if fpn_blocks is not None and not (fpn_blocks and set(fpn_blocks) <= model.eomt.fpn_blocks):
        raise ValueError(f"fpn_blocks={list(fpn_blocks)}: some of {sorted(model.eomt.fpn_blocks)}, the query blocks that read the "
                         "bank")
    if not isinstance(detail_branch or {}, dict) or not set(detail_branch or ()) <= {"fine", "upscale", "deform"}:
        raise ValueError(f"detail_branch={detail_branch}: False, or which of fine, upscale and deform to turn off")
    if (out or many or mlp < 1) and photos is None:
        raise ValueError("taking out blocks or neurons needs photos (without labels), to fit what is left")
    slim, dev, arch = copy.deepcopy(model).eval(), next(model.parameters()).device, dict(model.arch or {})
    if out or many or mlp < 1:
        started, amp = time.perf_counter(), _amp(dev)
        photos = photos if isinstance(photos, Photos) else Photos(photos, model)
        inputs = photos.sample(sample, dev, seed=seed, workers=workers)
        out = out or set(_run(slim, inputs[:6], many, amp) if many else ())
        arch["layers"] = _lighten(slim, inputs, out, mlp, amp)
        LOG.info(f"[slim] {sum(w > 0 for w in arch['layers'])} ViT blocks" + (f", without {sorted(out)}," if out else "")
                 + f" fitted on {sum(map(len, inputs))} photos in {time.perf_counter() - started:.0f} s")
    ckpt = checkpoint_of(slim, dtype="fp32")
    if fpn_blocks is not None:
        arch["fpn_blocks"] = sorted(set(fpn_blocks))
    if detail_branch is not None and model.detail_cfg:
        ckpt["detail_branch"] = {**model.detail_cfg, **(detail_branch or {})} if detail_branch is not False else None
        if detail_branch is False:
            arch["detail_branch"] = False
    if fpn_scales is not None:
        _levels(ckpt, fpn_scales)
    for key in ("metrics", "best_metric", "best_key", "epoch", "selection", "int8"):  # those of the whole model
        ckpt.pop(key, None)
    return model_of({**ckpt, "arch": arch or None}, spare=True).to(dev).train(model.training)


# ----------------------------------------------------------------------------------------------------------------- the choice


def _ms(model, photos: Photos) -> float:
    """The time of the network for a photo of the commonest shape of ``photos``, as ``EoMT.compile("torch")`` runs it but for
    ``torch.compile``. On a GPU, in batches of 4: one by one, a small model's time is that of launching its operations from
    Python, which an engine does not have. The least of a second and a half of passes, 5 or more, as all else that the machine
    does adds to it."""
    dev, fast, times = next(model.parameters()).device, fused(model), []
    hw, gpu = collections.Counter(photos.canvas).most_common(1)[0][0], dev.type == "cuda"
    if gpu:
        fast.half()
    x = torch.zeros(4 if gpu else 1, 3, *hw, device=dev, dtype=torch.float16 if gpu else torch.float32)
    while len(times) < 5 or sum(times) < 1500:
        started = time.perf_counter()
        fast(x)
        if gpu:
            torch.cuda.synchronize(dev)
        elif dev.type == "mps":
            torch.mps.synchronize()
        times.append(1e3 * (time.perf_counter() - started))
    return min(times) / len(x)


@torch.no_grad()
def scan(model: torch.nn.Module, photos, *, sample: int = 48, workers: int = 8, seed: int = 0) -> dict:
    """What each thing that can go from ``model`` saves and costs, on its own and before any training: ``{"ms": the time of a
    photo, "parts": [{"cut": the arguments of :func:`cut`, "ms": what it saves of it, "distance": how far the answers go from
    the whole model's}]}``. The time is that of the network here (:func:`_ms`); the distance, the healing's loss
    (:func:`healing_loss`, :data:`WEIGHTS`) but for the tokens, on ``sample`` ``photos``."""
    dev, photos = next(model.parameters()).device, photos if isinstance(photos, Photos) else Photos(photos, model)
    amp = _amp(dev)
    inputs = photos.sample(sample, dev, seed=seed + 1, workers=workers)
    branch, reads = model.detail_cfg or {}, sorted(model.eomt.fpn_blocks) if model.fpn_scales else []
    options = [{"detail_branch": {key: False}} for key in ("fine", "deform") if branch.get(key)]
    options += [{"detail_branch": False}] if branch else []
    options += [{"fpn_blocks": [b for b in reads if b != i]} for i in reads if len(reads) > 1]
    options += [{"fpn_scales": sorted(model.fpn_scales, reverse=True)[1:]}] if len(model.fpn_scales or ()) > 1 else []
    options += [{"mlp": 0.75}, {"mlp": 0.5}]
    if not (model.xview_cfg or {}).get("trunk"):
        options += [{"blocks": n} for n in (1, 2, 4) if n < model.config.num_hidden_layers - model.config.num_blocks]
    parts = []
    for kw in options:
        less = cut(model, photos, workers=workers, seed=seed, **kw)
        with amp():  # the whole model's again each time: those of all the photos take gigabytes
            far = sum(_far(model, less, _answers(model, x), _answers(less, x)) for x in inputs) / len(inputs)
        ms, whole = _ms(less, photos), _ms(model, photos)  # so is its time: a GPU that heats loses as much as a small part saves
        parts.append({"cut": kw, "ms": round(whole - ms, 2), "distance": round(far, 4)})
        LOG.info(f"[slim] {kw}: {whole - ms:.1f} of {whole:.1f} ms less, distance {far:.3f}")
    return {"ms": round(whole, 2), "parts": parts}


def choose(found: dict, faster: float | None = None) -> dict:
    """The arguments of :func:`cut` that take the share ``faster`` off the time of a photo at the least cost, from what
    :func:`scan` ``found``: the parts that cost least for each ms they save (their distance by :data:`LEFT`), until it is reached.
    ``None``: those that are nearly free (:data:`FREE`)."""
    ladders, parts = {}, sorted(found["parts"], key=lambda p: p["distance"] if "fpn_blocks" in p["cut"] else -1.0)
    for i, part in enumerate(parts[:-1] if "fpn_blocks" in parts[-1]["cut"] else parts):  # one query block reads the bank still
        (kind, value), = part["cut"].items()
        cost = LEFT[next(iter(value)) if isinstance(value, dict) else kind] * part["distance"]
        ladders.setdefault(i if kind == "fpn_blocks" else kind, []).append((part["ms"], cost, part["cut"]))
    steps = []
    for ladder in ladders.values():  # more and more of the same: from each point, to the one that costs least for each ms more
        at = (0.0, 0.0)
        while ladder := [p for p in ladder if p[0] > at[0]]:
            to = min(ladder, key=lambda p: (p[1] - at[1]) / (p[0] - at[0]))
            steps.append(((to[1] - at[1]) / (to[0] - at[0]), to[0] - at[0], to[2]))
            at = to
    taken, left = {}, (1 if faster is None else faster) * found["ms"]
    for rate, ms, what in sorted(steps, key=lambda s: s[0]):
        if left <= 0 or faster is None and rate * found["ms"] > FREE:
            break
        if "mlp" in what and left < ms:  # no more neurons than it takes
            had = taken.get("mlp", 1.0)
            what = {"mlp": round(had - (had - what["mlp"]) * left / ms, 3)}
        left -= ms
        for key, value in what.items():
            taken[key] = sorted(set(taken.get(key, value)) & set(value)) if key == "fpn_blocks" else value
    if faster is not None and left > 0:
        LOG.warning(f"[slim] all that can go takes {100 * (faster - left / found['ms']):.0f} % off, not {100 * faster:.0f} %")
    return taken


# --------------------------------------------------------------------------------------------------------------- the healing


def _answers(model, x: torch.Tensor, tokens: torch.Tensor | None = None, start: int = 0, **kw) -> dict[str, torch.Tensor]:
    """What the healing compares: the outputs, with the patches' tokens below the queries as ``tokens``. ``tokens``: those that
    reach the ViT block ``start``, when they are known. ``kw``: for the forward."""
    tokens = model.eomt.embeddings(x) if tokens is None else tokens
    for block in model.eomt.layers[start:model.eomt.trunk_split]:
        tokens = block(tokens)
    return {**model(x, trunk=tokens, keep_maps=True, **kw), "tokens": tokens}


def _alike(a, b) -> int:
    """How many of the first ViT blocks, below the queries, are the same in both models."""
    for i, (one, other) in enumerate(zip(*(m.eomt.layers[:m.eomt.trunk_split] for m in (a, b)))):
        one, other = one.state_dict(), other.state_dict()
        if one.keys() != other.keys() or not all(torch.equal(v, other[k]) for k, v in one.items()):
            return i
    return min(a.eomt.trunk_split, b.eomt.trunk_split)


def _kl(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    t, s = t.float().log_softmax(-1), s.float().log_softmax(-1)
    return (t.exp() * (t - s)).sum(-1)


def _bce(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The cross-entropy of the logits ``s`` against those of ``t``, less its own: 0 where both are the same."""
    p = t.float().sigmoid()
    return F.binary_cross_entropy_with_logits(s.float(), p, reduction="none") - F.binary_cross_entropy_with_logits(
        t.float(), p, reduction="none")


def healing_loss(teacher, model, t: dict, s: dict) -> dict[str, torch.Tensor]:
    """How far the answers ``s`` of ``model`` are from those of its ``teacher``, ``t`` (:func:`_answers`), by part, each the mean
    over the queries weighted by how sure the teacher is that they see an object."""
    prob = t["class_queries_logits"].float().softmax(-1)
    there = 1 - prob[..., -1]
    b, q = (there > 0.1).nonzero(as_tuple=True)
    w = there[b, q]
    n = there.sum().clamp(min=1)
    out = {"class": (_kl(t["class_queries_logits"], s["class_queries_logits"]) * (there + 0.1)).sum() / (there + 0.1).sum()}
    if "masks_queries_logits" in t:  # a detect model's maps too
        tm, sm = (x["masks_queries_logits"][b, q].float() for x in (t, s))
        sm = _resize(sm[:, None], tm.shape[-2:])[:, 0]  # half the teacher's side without the detail branch's last step
        out["mask"] = (_bce(tm, sm).mean((1, 2)) * w).sum() / n
        on, own = tm > 0, sm > 0
        alike = (on & own).sum((1, 2)) > 0.5 * (on | own).sum((1, 2))
        tm, sm = tm.sigmoid(), sm.sigmoid()  # squares: least where both are the same, soft edges too
        out["dice"] = ((tm - sm).square().sum((1, 2)) / (tm.square().sum((1, 2)) + sm.square().sum((1, 2)) + 1) * w).sum() / n
    if "pred_boxes" in t:  # as DETR weighs them: L1, 2.5 times the GIoU
        tb, sb = (x["pred_boxes"][b, q].float() for x in (t, s))
        to, so = box_cxcywh_to_xyxy(tb), box_cxcywh_to_xyxy(sb)
        out["box"] = ((2.5 * (tb - sb).abs().sum(-1) + 1 - generalized_box_iou(to, so).diagonal()) * w).sum() / n
        alike = paired_box_iou(to, so) > 0.5
    if "quality_logits" in t:
        out["quality"] = (_bce(t["quality_logits"][b, q], s["quality_logits"][b, q]) * w).sum() / n
    te, se = t["query_embed"][b, q], s["query_embed"][b, q]
    out["embedding"] = ((1 - F.cosine_similarity(te.float(), se.float(), dim=-1)) * w).sum() / n
    # the attributes, of the queries that see the same object as the teacher's: one that looks at another has no right answer
    # yet, and its error, dozens of times the others', would be all that the heads teach
    alike &= prob[b, q, :-1].argmax(-1) == s["class_queries_logits"][b, q, :-1].argmax(-1)
    attributes = []
    for spec in teacher.aux_specs:
        with torch.no_grad():
            a = teacher.aux_heads[spec.name](te).float()
        c = model.aux_heads[spec.name](se).float()
        each = F.smooth_l1_loss(c[..., 0], a[..., 0], reduction="none") if spec.regression else _kl(a, c)
        mine = (w if spec.applies_to is None else prob[b, q][:, sorted(spec.applies_to)].sum(-1)) * alike
        attributes.append((each * mine).sum() / mine.sum().clamp(min=1))
    if attributes:
        out["attributes"] = sum(attributes)
    a, c = (F.layer_norm(x["tokens"].float(), x["tokens"].shape[-1:]) for x in (t, s))
    out["tokens"] = F.mse_loss(c, a)
    return out


def _far(teacher, model, t: dict, s: dict) -> float:
    """:func:`healing_loss` in one number, without the tokens: they guide the healing, but nobody reads them."""
    return float(sum(WEIGHTS[k] * v for k, v in healing_loss(teacher, model, t, s).items() if k != "tokens"))


def heal(model: torch.nn.Module, teacher: torch.nn.Module, photos, *, steps: int = 6000, batch: int = 4, lr: float = 3e-5,
         weight_decay: float = 0.01, workers: int = 8, seed: int = 0) -> dict[str, float]:
    """Train ``model``, a :func:`cut` of ``teacher``, in place, to answer what ``teacher`` answers on ``photos`` (a folder or a
    list of files; no labels). AdamW at ``lr``, warmed up and then down to 0 along a cosine, in bf16. What comes before the first
    ViT block cut is the teacher's: it stays and runs once for both, so a cut that leaves all of them learns in a quarter of the
    time and memory. A multi-view model takes every other batch as one set of photos: of several subjects, but its cross-view
    layers learn from them. Returns the loss by part (:func:`healing_loss`), the mean of the last tenth of the steps."""
    dev, was = next(model.parameters()).device, model.training
    photos, amp = photos if isinstance(photos, Photos) else Photos(photos, model), _amp(dev)
    teacher.eval()
    model.train().requires_grad_(True)
    alike, sets = _alike(teacher, model), model.eomt.xview is not None
    for part in (model.eomt.embeddings, *model.eomt.layers[:alike]):
        part.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for p in params if p.ndim > 1], "weight_decay": weight_decay},
                             {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0}], lr=lr, fused=dev.type == "cuda")
    warm = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 + 0.5 * math.cos(math.pi * min(1, i / steps))))
    started, seen, sums, last = time.perf_counter(), 0, {}, {}
    every = max(1, steps // 10)
    for i, x in enumerate(photos.batches(batch, steps, seed=seed, workers=workers), 1):
        x, one_set = x.to(dev, non_blocking=True), sets and i % 2 == 0
        with amp():
            with torch.no_grad():
                tokens = teacher.eomt.embeddings(x)
                for block in teacher.eomt.layers[:alike]:
                    tokens = block(tokens)
                t = _answers(teacher, x, tokens, alike, one_set=one_set)
            parts = healing_loss(teacher, model, t, _answers(model, x, tokens, alike, one_set=one_set))
        parts["loss"] = sum(WEIGHTS[k] * v for k, v in parts.items())
        opt.zero_grad(set_to_none=True)
        parts["loss"].backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        schedule.step()
        seen += len(x)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v.detach()
        if i % every == 0 or i == steps:
            last, sums = {k: float(v) / ((i - 1) % every + 1) for k, v in sums.items()}, {}
            LOG.info(f"[slim] healing {i}/{steps}, {seen} photos, {time.perf_counter() - started:.0f} s: "
                     + "  ".join(f"{k} {v:.4f}" for k, v in last.items()))
    model.requires_grad_(True).train(was)
    return last


@torch.no_grad()
def rescale(model: torch.nn.Module, teacher: torch.nn.Module, inputs: list[torch.Tensor]) -> float:
    """Multiply the class logits of ``model`` by the factor with which its scores spread as its ``teacher``'s on the photos
    ``inputs``, which the healing did not see, and return it. Where the teacher doubts, its student learns to be less sure than it
    (by 3 or 4 % on small objects), and a threshold set for the teacher would find less. With under 100 objects it stays as it is."""
    dev = next(model.parameters()).device
    amp = _amp(dev)

    def odds(m):
        with amp():
            found = [m(x.to(dev))["class_queries_logits"].float().softmax(-1)[..., :-1].amax(-1).flatten() for x in inputs]
        return torch.cat(found).logit(eps=1e-6).sort(descending=True).values

    whole, less = odds(teacher), odds(model)
    n = int((whole > 0).sum())
    if n < 100:
        return 1.0
    factor = float((whole[:n] * less[:n]).sum() / less[:n].square().sum())
    for part in model.eomt.class_predictor.parameters():
        part.mul_(factor)
    return factor


# ------------------------------------------------------------------------------------------------------------------ all of it


@torch.no_grad()
def agreement(whole: torch.nn.Module, model: torch.nn.Module, photos: Photos) -> dict[str, float]:
    """How alike the detections of two models are on ``photos``, without labels, as :meth:`eomt.EoMT.predict` gives them with
    the settings of ``whole``: ``found``, the share of its objects that ``model`` finds too (same class, IoU of 0.5 or more);
    ``extra``, how many more ``model`` finds, over the same total; and, of the objects both find, for each attribute the share
    with the same category or, of a numeric one, the mean difference."""
    dev, seen, by = next(model.parameters()).device, collections.Counter(), collections.defaultdict(list)
    kw = {"device": dev, "imgsz": whole.image_size, **INFERENCE_DEFAULTS, **(getattr(whole, "inference", None) or {})}
    for file in photos.files:
        image = photos.image(file)
        size = tuple(max(1, round(side * whole.image_size / max(image.size))) for side in image.size)
        a, b = (predict_batch(m, [image], sizes=[size], **kw)[0] for m in (whole, model))
        iou = _shape_iou(*(r.get("masks", r["boxes"]) for r in (a, b)))
        iou[(a["classes"][:, None] != b["classes"][None]).cpu().numpy()] = 0
        pairs = _greedy_pairs(iou, 0.5) if iou.size else []
        seen.update(all=len(iou), found=len(pairs), extra=iou.shape[1] - len(pairs))
        for i, j in pairs:
            for name, aux in a.get("aux", {}).items():
                if aux["ids"][i] >= 0:  # not outside the head's classes
                    by[name].append(float(aux["ids"][i] == b["aux"][name]["ids"][j]))
            for name, values in a.get("aux_values", {}).items():
                if values[i] == values[i]:  # not NaN: outside the head's classes
                    by[name].append(float((values[i] - b["aux_values"][name][j]).abs()))
    return {**{k: seen[k] / max(1, seen["all"]) for k in ("found", "extra")}, **{k: sum(v) / len(v) for k, v in by.items()}}


def slim(model: torch.nn.Module, photos, *, faster: float | None = None, steps: int = 6000, batch: int = 4, lr: float = 3e-5,
         workers: int = 8, seed: int = 0, save=None, **cuts) -> torch.nn.Module:
    """:meth:`eomt.EoMT.slim` on a built model: :func:`scan` and :func:`choose`, or what ``cuts`` say; :func:`cut`;
    :func:`heal` and :func:`rescale`; the checkpoint, written to ``save``; and :func:`agreement` on 200 photos (or a fifth of them, of fewer than
    1,000) that the healing did not see."""
    if faster is not None and cuts:
        raise ValueError(f"slim: how much faster (faster={faster}) or what goes ({', '.join(cuts)}), not both")
    if not 0 <= (faster or 0) < 1:
        raise ValueError(f"slim: faster={faster}: the share of the time to take off, from 0 to 1")
    photos = Photos(photos, model, most=max(steps * batch, 1000) + 200, seed=seed)  # no more headers read than photos used
    held, photos = photos.split(min(200, len(photos) // 5), seed=seed)
    found = None if cuts or faster == 0 else scan(model, photos, workers=workers, seed=seed)
    asked, done = faster, False
    while not done:
        before, cuts = cuts, choose(found, asked) if found else cuts
        less = cut(model, photos, workers=workers, seed=seed, **cuts)
        ms, whole = _ms(less, photos), _ms(model, photos)
        LOG.info(f"[slim] {cuts}: {ms:.1f} ms a photo in the network, {whole:.1f} before")
        short = faster - (1 - ms / whole) if faster else 0.0  # what is missing: together, the parts save less than one by one
        asked, done = (asked or 0.0) + short, short < 0.01 or cuts == before
    if steps and cuts:
        heal(less, model, photos, steps=steps, batch=batch, lr=lr, workers=workers, seed=seed)
        if len(held):
            LOG.info(f"[slim] class logits x {rescale(less, model, held.sample(len(held), 'cpu', seed=seed, workers=workers)):.3f}, for "
                     "the scores of the whole model")
    dev = next(less.parameters()).device
    less.meta["int8"] = measure(less, photos.sample(240, "cpu", seed=seed, workers=workers), _amp(dev))
    if save:
        save_checkpoint(checkpoint_of(less), save)
        LOG.info(f"[slim] {save}")
    if len(held):
        same = agreement(model, less, held)
        LOG.info(f"[slim] {len(held)} other photos: it finds {100 * same.pop('found'):.1f} % of the objects that the whole model "
                 f"finds, and {100 * same.pop('extra'):.1f} % more" + "".join(
                     f"; {s.name} " + (f"{same[s.name]:.3g} apart" if s.regression else f"{100 * same[s.name]:.1f} % the same")
                     for s in model.aux_specs if s.name in same))
    return less
