"""What makes a training step cheaper gives the same step: each rewrite against the plain computation it replaces."""

from __future__ import annotations

import pickle

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torchvision import tv_tensors

from eomt.aux_cls import xview_attention_loss
from eomt.data.transforms import build_val_transform
from eomt.loss import HungarianMatcher, MaskTargets, grid_targets, match_predictions, upsample_logits
from eomt.model import CrossViewAttention, attention_centroid, build_model

NC, IMGSZ, GRID = 3, 112, (8, 8)


def _model(**kw):
    """A tiny model whose zero-initialised projections and gates are open, so that every module takes part."""
    torch.manual_seed(0)
    m = build_model("s", nc=NC, imgsz=IMGSZ, fpn_scales=(2.0, 1.0, 0.5),
                    detail_branch={"width": 16, "fine": True, "upscale": True, "deform": True}, **kw)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return m


def _targets(counts, seed=0, size=IMGSZ):
    """Soft discs, ``counts`` per photo, and a class for each."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    masks = []
    for n in counts:
        c, r = torch.rand(n, 2, generator=g) * size, 2 + torch.rand(n, generator=g) * size / 4
        masks.append(torch.sigmoid(r[:, None, None] - ((yy - c[:, :1, None]) ** 2 + (xx - c[:, 1:, None]) ** 2).sqrt()))
    return masks, [torch.randint(0, NC, (n,), generator=g) for n in counts]


def _fixed_points(monkeypatch, n=500):
    """The BCE's points, the same for every instance: they are random, so two computations could not be compared."""
    points = torch.rand(1, n, 2, generator=torch.Generator().manual_seed(7))
    monkeypatch.setattr("eomt.loss.uncertain_points", lambda logits, **k: points.expand(logits.shape[0], -1, -1))


# ------------------------------------------------------------------------------------------------- matching and loss


def test_matching_costs_are_the_pairwise_bce_and_dice():
    g = torch.Generator().manual_seed(0)
    masks, classes = _targets((4, 0, 2))
    logits, cls = 8 * torch.randn(3, 10, 32, 32, generator=g), torch.randn(3, 10, NC + 1, generator=g)
    costs = HungarianMatcher(cost_class=2.0, cost_mask=5.0, cost_dice=3.0).costs(logits, cls, masks, classes)
    assert [tuple(c.shape) for c in costs] == [(10, 4), (10, 0), (10, 2)]
    for b, cost in enumerate(costs):
        y = grid_targets(masks[b], (32, 32)).flatten(1)
        for q in range(0, 10, 3):
            for t in range(len(y)):
                x = logits[b, q].flatten()
                dice = 1 - (2 * (x.sigmoid() * y[t]).sum() + 1) / (x.sigmoid().sum() + y[t].sum() + 1)
                want = 5 * F.binary_cross_entropy_with_logits(x, y[t]) + 3 * dice
                want = want - 2 * cls[b, q].softmax(-1)[classes[b][t]]
                assert float(cost[q, t]) == pytest.approx(float(want), abs=1e-4)


def test_every_prediction_matched_at_once_is_each_matched_alone():
    g = torch.Generator().manual_seed(0)
    masks, classes = _targets((4, 0, 12))  # no instance, and more instances than queries
    preds = [(torch.randn(3, 10, s, s, generator=g), torch.randn(3, 10, NC + 1, generator=g)) for s in (32, 32, 64)]
    matcher = HungarianMatcher(cost_class=2.0, cost_mask=5.0, cost_dice=5.0)
    together = match_predictions(matcher, preds, MaskTargets(masks), classes)
    for (m, c), pairs in zip(preds, together):
        alone = matcher(m, c, masks, classes)
        assert len(pairs) == len(alone) == 3
        for (src, tgt), (src1, tgt1) in zip(pairs, alone):
            assert torch.equal(src, src1) and torch.equal(tgt, tgt1) and src.unique().numel() == len(src)
            assert tgt.tolist() == sorted(tgt.tolist())  # in the order of the targets, as the loss relies on
    assert [len(src) for src, _ in together[0]] == [4, 0, 10]


@pytest.mark.parametrize("counts", [(5, 0, 2), (0, 0, 0), (3, 12, 1)])
def test_the_loss_with_shared_targets_is_the_loss_of_each_prediction(monkeypatch, counts):
    """The targets prepared once and the matching given: the terms and gradients of a prediction on its own, also with
    no instance at all and with more instances than queries; and they are the plain BCE and dice."""
    _fixed_points(monkeypatch)
    crit = build_model("s", nc=NC, imgsz=IMGSZ).eomt.criterion
    masks, classes = _targets(counts)
    g = torch.Generator().manual_seed(1)
    logits = (4 * torch.randn(3, 10, 32, 32, generator=g)).requires_grad_()
    cls, quality = torch.randn(3, 10, NC + 1, generator=g), torch.randn(3, 10, generator=g)
    targets = MaskTargets(masks)
    (indices,) = match_predictions(crit.matcher, [(logits, cls)], targets, classes)
    shared, used = crit(logits, cls, targets, classes, pred_quality=quality, indices=indices)
    plain, own = crit(logits, cls, masks, classes, pred_quality=quality)
    assert used is indices
    assert set(shared) == set(plain) == {"loss_mask", "loss_dice", "loss_cross_entropy", "loss_quality"}
    for k in plain:
        assert torch.allclose(shared[k], plain[k], atol=1e-6), k
    (a,), (b,) = (torch.autograd.grad(sum(terms.values()), logits, retain_graph=True) for terms in (shared, plain))
    assert torch.allclose(a, b, atol=1e-7)
    # the dice and the matched IoU, pair by pair
    dice, n, logits = 0.0, max(1, sum(counts)), logits.detach()
    ious = iter(crit.matched_iou(logits, masks, indices).tolist())
    for b, (src, tgt) in enumerate(indices):
        for q, t in zip(src.tolist(), tgt.tolist()):
            x, y = upsample_logits(logits[b, q][None], (IMGSZ, IMGSZ))[0], masks[b][t]
            dice += 1 - (2 * (x.sigmoid() * y).sum() + 1) / (x.sigmoid().sum() + y.sum() + 1)
            hit, real = x > 0, y >= 0.5 * y.max()
            assert next(ious) == pytest.approx(float((hit & real).sum() / (hit | real).sum()), abs=1e-5)
    assert shared["loss_dice"].item() == pytest.approx(float(dice) / n, abs=1e-4)


# -------------------------------------------------------------------------------------------------------- the model


def test_one_projection_for_queries_keys_and_values_is_the_three():
    att = _model().eomt.layers[0].attention.double()
    x = torch.randn(2, 30, att.embed_dim, dtype=torch.float64)
    grads = []
    for mode in (True, False):  # training: one product; evaluation: the three layers
        att.train(mode).zero_grad()
        out = att(x)
        out.square().sum().backward()
        grads.append([out] + [p.grad.clone() for p in att.parameters()])
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-10)


def test_the_deformable_attentions_points_are_not_rounded_to_bf16():
    """Where a query looks, under the training's autocast: exact, not on bf16's steps (1/256 of the photo from its
    middle on), and the maps are sampled there in fp32."""
    looks = torch.rand(2, 5, 46 * 46).softmax(-1)
    ys, xs = torch.meshgrid((torch.arange(46) + 0.5) / 46, (torch.arange(46) + 0.5) / 46, indexing="ij")
    want = torch.stack([(looks * xs.flatten()).sum(-1), (looks * ys.flatten()).sum(-1)], -1)
    m, seen = _model().train(), []
    branch, sample = m.eomt.detail_branch, F.grid_sample
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = attention_centroid(looks, (46, 46))
        maps = branch.deform_values({"f4": torch.randn(1, 16, 28, 28)}, torch.randn(1, 384, 16, 16))
    assert got.dtype == torch.float32 and torch.allclose(got, want, atol=1e-6)
    assert [v.dtype for v in maps] == [torch.float32] * 2
    with pytest.MonkeyPatch.context() as mp, torch.autocast("cpu", dtype=torch.bfloat16):
        mp.setattr(F, "grid_sample", lambda v, grid, **kw: (seen.append(grid.dtype), sample(v, grid, **kw))[1])
        m(torch.randn(1, 3, IMGSZ, IMGSZ))
    assert seen == [torch.float32] * 8  # two levels in each query block


@pytest.mark.parametrize("views", [2, 3, 5])
def test_photos_read_the_others_through_windows_of_the_same_tokens(monkeypatch, views):
    """Each photo's keys are a window of the set's tokens: the same output and gradients as one call with the others'
    tokens copied for each photo (what an exported graph does), and the memory kept for the backward grows with the
    photos, not with their square."""
    m = _model(xview={"max_views": 5}).double()
    block: CrossViewAttention = m.eomt.xview[0]
    nq, prefix = m.config.num_queries, m.eomt.embeddings.num_prefix_tokens
    x = torch.randn(views + 1, nq + prefix + 64, m.config.hidden_size, dtype=torch.float64)
    sets = [(list(range(views)), [(0, torch.arange(views), list(range(views)))])]
    res, kept = [], []
    for exporting in (False, True):
        monkeypatch.setattr(torch.compiler, "is_exporting", lambda: exporting)
        block.zero_grad()
        stores: dict = {}

        def keep(t):
            stores[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
            return t

        with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
            (out,) = block([x], [GRID], sets, nq, prefix)
        kept.append(sum(stores.values()))
        out.square().sum().backward()
        res.append([out] + [p.grad.clone() for p in block.parameters()])
    for a, b in zip(*res):
        assert torch.allclose(a, b, atol=1e-9)
    assert torch.equal(res[0][0][views], x[views])  # a photo of no set is left as it is
    # K and V: the tokens of 2V - 2 photos are kept, not V (V - 1) (and what each photo's rows read, once more)
    tokens, rows = ((nq + n) * m.config.hidden_size * 8 for n in (prefix + 64, 16))
    assert kept[1] - kept[0] >= (views - 1) * (views - 2) * 2 * tokens - views * rows


@pytest.mark.parametrize("canvas", [None, [(112, 112), (84, 112), (112, 84), (84, 112), (112, 112)]])
def test_the_attention_loss_is_the_mass_on_the_instance_in_the_other_photos(canvas):
    """``xview_attention_loss`` against its definition, query by query: ids shared by two or three photos, ids of one
    photo only, unknown links, two sets, and an instance (id 5) the other photo shows in no patch and no query. With
    ``canvas``, photos of several shapes."""
    m = _model(xview={"max_views": 4}).train()
    x = torch.randn(5, 3, IMGSZ, IMGSZ)
    sets = torch.tensor([0, 0, 0, 1, 1])
    masks, classes = _targets((4, 3, 5, 2, 3), seed=3)
    ids = [torch.tensor(v) for v in ([0, 1, 2, 5], [1, 0, 5], [2, 1, 9, -2, 0], [0, 3], [3, 4, -1])]
    masks[1][2] = 0.0
    for own, (h, w) in zip(masks, canvas or ()):  # nothing past a photo's own input
        own[:, h:], own[:, :, w:] = 0.0, 0.0
    grids = [GRID] * 5 if canvas is None else [(h // 14, w // 14) for h, w in canvas]
    out = m(x, mask_labels=masks, class_labels=classes, set_ids=sets, keep_xview_attn=True, canvas=canvas)
    indices = [(src[: len(src) - (b == 1)], tgt[: len(tgt) - (b == 1)]) for b, (src, tgt) in enumerate(out["indices"])]
    start = m.config.num_queries + m.eomt.embeddings.num_prefix_tokens
    terms, unguided = [], 0
    for entry in out["xview_attn"]:
        photos = entry["photos"]
        for v, b in enumerate(photos):
            for q, t in zip(*(i.tolist() for i in indices[b])):
                iid, wanted = int(ids[b][t]), []
                if iid < 0:
                    continue
                for j in entry["others"][v]:
                    o = photos[j]
                    h, w = grids[o]
                    at = torch.zeros(start + h * w, dtype=torch.bool)
                    for t2 in (ids[o] == iid).nonzero().flatten().tolist():
                        at[start:] |= (F.max_pool2d(masks[o][t2][None, None, :14 * h, :14 * w], 14) > 0.5).flatten()
                        at[[q2 for q2, t3 in zip(*(i.tolist() for i in indices[o])) if t3 == t2]] = True
                    wanted.append(at)
                wanted = torch.cat(wanted)
                unguided += iid == 5 and not wanted.any()
                if wanted.any():
                    scores = (entry["q"][v][:, q][:, None] @ entry["k"][v].transpose(-1, -2))[:, 0]
                    attn = (scores * (m.config.hidden_size // m.config.num_attention_heads) ** -0.5).softmax(-1)
                    terms.append(-attn.mean(0)[wanted].sum().clamp_min(1e-6).log())
    assert len(terms) >= 4 * 8 and unguided == 4
    loss = xview_attention_loss(m, out, indices, ids, masks)
    assert loss.item() == pytest.approx(torch.stack(terms).mean().item(), rel=1e-5)
    loss.backward()
    assert m.eomt.xview[0].attention.q_proj.weight.grad.abs().sum() > 0
    none = [torch.full_like(i, -1) for i in ids]  # nothing linked: 0, and it still has a gradient to give
    assert float(xview_attention_loss(m, m(x, set_ids=sets, keep_xview_attn=True), indices, none, masks)) == 0.0


# ------------------------------------------------------------------------------------------------- data and updates


def test_the_evaluation_transform_travels_to_spawned_data_workers():
    """Every dataset keeps one: where workers are spawned (macOS, Python 3.14) the dataset is pickled to them."""
    img = tv_tensors.Image(torch.randint(0, 255, (3, 40, 60), dtype=torch.uint8))
    masks = tv_tensors.Mask(torch.ones(2, 40, 60, dtype=torch.uint8))
    for letterbox in (True, False):
        fn = build_val_transform(IMGSZ, letterbox=letterbox)
        for a, b in zip(fn(img, masks), pickle.loads(pickle.dumps(fn))(img, masks)):
            assert torch.equal(a, b) and a.shape[-2:] == (IMGSZ, IMGSZ)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fused_adamw_is_the_same_update():
    from eomt.engine.train import build_optimizer

    updates = []
    for fused in (True, False):
        m = _model().cuda()
        opt = build_optimizer(m, 1e-3, 0.05, 1.0, llrd=0.8)
        assert all(g["fused"] for g in opt.param_groups)
        if not fused:
            opt = torch.optim.AdamW([{**g, "fused": None} for g in opt.param_groups], lr=1e-3)
        g = torch.Generator("cuda").manual_seed(0)
        for _ in range(3):
            for p in m.parameters():
                p.grad = torch.randn(p.shape, generator=g, device="cuda")
            opt.step()
        updates.append([p.detach().clone() for p in m.parameters()])
    for a, b in zip(*updates):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-7)
