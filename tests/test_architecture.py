"""Auxiliary box head, deep-supervision switch, attention mask, dense matcher / mask loss, attribute
gate and bf16 inference (CPU, no network). The HF-parity of the default model is in test_parity.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
import yaml
from PIL import Image

from eomt import build_model
from eomt.box_loss import masks_to_norm_boxes
from eomt.postprocess import boxes_from_masks, postprocess_instance
from eomt.serialization import load_model, save_checkpoint, wrap_checkpoint

from test_augment import _mini_coco  # noqa: E402  (tests/ is on sys.path)

IMGSZ, NC = 140, 3


def _batch(b=2, size=IMGSZ, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, 3, size, size, generator=g)
    masks = [(torch.rand(n, size, size, generator=g) > 0.7).float() for n in (2, 1)[:b]]
    classes = [torch.tensor([0, 1]), torch.tensor([2])][:b]
    return x, masks, classes


def _model(**kw):
    torch.manual_seed(0)
    return build_model("s", nc=NC, imgsz=IMGSZ, **kw)


# ------------------------------------------------------------------------------------------- attention mask


def test_compact_attention_mask_semantics():
    m = _model().eval()
    enc = m.eomt
    nq, start = enc.config.num_queries, enc.config.num_queries + enc.embeddings.num_prefix_tokens
    n = start + 100
    hidden = torch.zeros(2, n, 8)
    logits = torch.full((2, nq, 20, 20), -1.0)
    logits[:, 3, :10] = 1.0  # query 3 predicts the top half of the image
    mask = enc._build_attention_mask(hidden, logits, 1.0, grid_size=(10, 10))
    assert mask.shape == (2, 1, nq, n) and mask.dtype == torch.bool  # the queries' rows, broadcast over heads
    q3 = mask[0, 0, 3, start:].view(10, 10)
    assert q3[:5].all() and not q3[5:].any()        # may only attend to the patches inside its predicted mask
    assert mask[0, 0, 0, start:].all()              # an empty prediction attends to every patch (Mask2Former), not none
    assert mask[:, 0, :, :start].all()              # the other tokens are unrestricted
    # probability 0 unmasks every query
    assert enc._build_attention_mask(hidden, logits, 0.0, grid_size=(10, 10)).all()


def test_attention_mask_keeps_a_small_predicted_mask():
    """A mask covering a single logit cell still opens its patch (bilinear downsampling dropped it: blind query)."""
    m = _model().eval()
    enc = m.eomt
    nq, start = enc.config.num_queries, enc.config.num_queries + enc.embeddings.num_prefix_tokens
    hidden = torch.zeros(1, start + 100, 8)
    logits = torch.full((1, nq, 40, 40), -1.0)      # 4 x 4 logit cells per patch, as 184 -> 46
    logits[0, 5, 13, 30] = 1.0                      # query 5: one cell, off the centre of patch (3, 7)
    q5 = enc._build_attention_mask(hidden, logits, 1.0, grid_size=(10, 10))[0, 0, 5, start:].view(10, 10)
    assert q5[3, 7] and q5.sum() == 1


def test_blocks_at_probability_zero_build_no_mask_and_no_extra_prediction():
    m = _model()
    enc = m.eomt
    built, predicted = [], []
    orig_build, orig_predict = enc._build_attention_mask, enc.predict
    enc._build_attention_mask = lambda *a, **k: (built.append(1), orig_build(*a, **k))[1]
    enc.predict = lambda *a, **k: (predicted.append(1), orig_predict(*a, **k))[1]
    x, masks, classes = _batch()
    m.eval()
    m.eomt.set_attn_mask_probs([0.0, 0.0, 0.0, 0.0])
    with torch.no_grad():
        m(x)
    assert built == [] and len(predicted) == 1        # mask-free inference: only the final prediction
    built.clear(); predicted.clear()
    m.eomt.set_attn_mask_probs([0.0, 0.0, 0.5, 1.0])
    with torch.no_grad():
        m(x)
    assert len(built) == 2 and len(predicted) == 3    # two masked blocks (+ the final output) predict for the mask
    built.clear(); predicted.clear()
    m.train()
    m(x, mask_labels=masks, class_labels=classes)
    assert len(built) == 2 and len(predicted) == 5    # training supervises every block (deep supervision) + final
    built.clear(); predicted.clear()
    m.eomt.set_attn_mask_probs([0.0, 0.0, 0.0, 0.0])
    m(x, mask_labels=masks, class_labels=classes)
    assert built == [] and len(predicted) == 5        # supervised blocks still predict, but build no (all-True) mask


def test_intermediate_predictions_stop_at_four_times_the_patch_grid():
    """With a 3-step head only the final output is made at 8x the patch grid; the block predictions (which build 1x
    attention masks) are made and supervised at 4x."""
    m = _model(num_upscale_blocks=3).train()
    shapes = []
    orig = m.eomt.get_loss_dict
    m.eomt.get_loss_dict = lambda g, *a, **k: (shapes.append(tuple(g.shape[-2:])), orig(g, *a, **k))[1]
    x, masks, classes = _batch()
    out = m(x, mask_labels=masks, class_labels=classes)
    out["loss"].backward()
    grid = IMGSZ // 14
    assert shapes == [(4 * grid, 4 * grid)] * 4 + [(8 * grid, 8 * grid)]
    assert out["masks_queries_logits"].shape[-2:] == (8 * grid, 8 * grid)


def test_attention_mask_probabilities_are_a_plain_list():
    """No buffer: the forward branches on a Python list (no GPU read), checkpoints carry nothing (saved mask-free)."""
    m = _model()
    assert m.eomt.mask_probs == [0.0] * 4                      # mask-free unless an annealing schedule sets them
    m.eomt.set_attn_mask_probs([1.0, 0.5, 0.0, 0.0])
    assert m.eomt.mask_probs == [1.0, 0.5, 0.0, 0.0]
    assert not any("attn_mask_probs" in k for k in m.state_dict())
    with pytest.raises(ValueError, match="query blocks"):
        m.eomt.set_attn_mask_probs([0.0, 0.0])


def test_masks_to_boxes_and_vectorised_boxes_from_masks():
    rng = np.random.default_rng(0)
    masks = torch.from_numpy(rng.random((7, 30, 40)) > 0.97)
    masks[3] = False                                                     # an empty mask stays all zeros
    masks[5, 4:9, 10:30] = True
    ref = torch.zeros(7, 4)
    for i in range(7):                                                   # the loop the vectorised version replaces
        ys, xs = torch.where(masks[i])
        if ys.numel():
            ref[i] = torch.tensor([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=torch.float32)
    assert torch.equal(boxes_from_masks(masks), ref)
    assert boxes_from_masks(torch.zeros(0, 5, 5, dtype=torch.bool)).shape == (0, 4)
    soft = torch.zeros(1, 20, 20)
    soft[0, 4:8, 6:12] = 0.3                                             # soft, thin masks never reach 0.5
    assert masks_to_norm_boxes(soft)[0].tolist() == pytest.approx([9 / 20, 6 / 20, 6 / 20, 4 / 20])


def _chip(size=644, y=300, x=400, side=4):
    gt = torch.zeros(1, size, size)
    gt[0, y : y + side, x : x + side] = 1.0
    return gt


def _cells(gt, size=(184, 184)):
    """The logit-grid cells an instance touches."""
    return F.adaptive_max_pool2d(gt[None].float(), size)[0] > 0


def test_dense_matcher_assigns_a_tiny_instance_to_the_query_that_predicts_it():
    """A 16 px chip at 644 px (~1.3 cells of the 184 grid) is matched to the query predicting it, every time. The point
    sampler it replaces put no point inside such a chip ~60 % of the time, and then preferred an empty query."""
    from eomt.loss import HungarianMatcher

    gt = _chip()
    logits = torch.full((1, 10, 184, 184), -8.0)
    logits[0, 6][_cells(gt)[0]] = 8.0                          # query 6 predicts the chip
    logits[0, 2, :60] = 8.0                                    # query 2 predicts a large region elsewhere
    cls = torch.zeros(1, 10, 4)                                # equal class scores: the mask terms decide
    matcher = HungarianMatcher(cost_class=2.0, cost_mask=5.0, cost_dice=5.0)
    for _ in range(3):
        src, tgt = matcher(logits, cls, [gt], [torch.tensor([1])])[0]
        assert src.tolist() == [6] and tgt.tolist() == [0]


def test_dense_mask_loss_sees_a_tiny_instance():
    crit = _model().eomt.criterion
    gt = _chip()
    y = F.interpolate(gt[None], size=(184, 184), mode="area")[0, 0]
    logits = torch.full((1, 2, 184, 184), -8.0)
    logits[0, 0] = torch.logit(y.clamp(1e-4, 1 - 1e-4))      # query 0 predicts the chip exactly; query 1 predicts nothing
    hit = crit.loss_masks(logits, [gt], [(torch.tensor([0]), torch.tensor([0]))], 1.0)
    miss = crit.loss_masks(logits, [gt], [(torch.tensor([1]), torch.tensor([0]))], 1.0)
    assert hit["loss_dice"] < miss["loss_dice"] - 0.1               # dice is dense: it always sees the chip
    again = crit.loss_masks(logits, [gt], [(torch.tensor([0]), torch.tensor([0]))], 1.0)
    assert torch.equal(again["loss_dice"], hit["loss_dice"])        # and deterministic (the BCE samples points)


def test_an_instance_smaller_than_a_logit_cell_is_cheaper_to_predict_than_to_miss():
    """A 2 x 2 px instance at a 644 px input straddles four 3.5 px cells of the 184 grid. Scored on the grid against its
    area-averaged GT (0.08 per cell), dice preferred a query predicting nothing; at the GT resolution a query predicting
    a tight blob there wins. (The point-sampled BCE rarely lands on such an instance; dice carries it.)"""
    crit = _model().eomt.criterion
    gt = _chip(y=300, x=300, side=2)                           # pixels 300-301: cells 85-86 on both axes
    logits = torch.full((1, 2, 184, 184), -8.0)
    logits[0, 0, 85:87, 85:87] = 1.0                           # query 0 predicts the instance; query 1 predicts nothing
    hit = crit.loss_masks(logits, [gt], [(torch.tensor([0]), torch.tensor([0]))], 1.0)
    miss = crit.loss_masks(logits, [gt], [(torch.tensor([1]), torch.tensor([0]))], 1.0)
    assert hit["loss_dice"] < miss["loss_dice"]


def test_checkpoints_of_dropped_matcher_options_still_load(tmp_path):
    m = _model().eval()
    lw = {**m.loss_weights, "match_class_weight": 0.0, "match_full_res": True}   # written by runs of the dropped options
    save_checkpoint(wrap_checkpoint(m.state_dict(), size="s", nc=NC, imgsz=IMGSZ, loss_weights=lw), tmp_path / "m.pt")
    assert load_model(tmp_path / "m.pt", device="cpu").eomt.criterion.matcher.cost_class == 2.0


def test_iou_aware_class_targets_reduce_to_the_weighted_ce_and_follow_mask_quality():
    crit = _model(loss_weights={"mal_gamma": 0.0}).eomt.criterion             # the (1 + IoU) / 2 target, without MAL
    assert crit.iou_aware_cls and not _model(loss_weights={"iou_aware_cls": False}).eomt.criterion.iou_aware_cls
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 5, NC + 1, generator=g)
    labels = [torch.tensor([1, 2]), torch.tensor([0])]
    idx = [(torch.tensor([3, 0]), torch.tensor([0, 1])), (torch.tensor([4]), torch.tensor([0]))]
    hard = crit.loss_labels(logits, labels, idx)["loss_cross_entropy"]
    soft = crit.loss_labels(logits, labels, idx, quality=torch.ones(3))["loss_cross_entropy"]
    assert torch.allclose(hard, soft, atol=1e-6)                       # IoU 1: exactly the weighted CE
    # a matched query is pushed towards (1 + IoU) / 2: the class logit that minimises its loss tracks its mask IoU
    best = []
    for iou in (0.2, 0.8):
        x = torch.zeros(1, 1, NC + 1, requires_grad=True)
        opt = torch.optim.SGD([x], lr=1.0)
        for _ in range(300):
            opt.zero_grad()
            crit.loss_labels(x, [torch.tensor([0])], [(torch.tensor([0]), torch.tensor([0]))],
                             quality=torch.tensor([iou]))["loss_cross_entropy"].backward()
            opt.step()
        best.append(float(x.softmax(-1)[0, 0, 0]))
    assert abs(best[0] - 0.6) < 0.02 and abs(best[1] - 0.9) < 0.02
    # matched IoU is measured per pair, in permutation order
    gt = torch.zeros(2, 64, 64)
    gt[0, :32] = 1.0
    gt[1, 32:] = 1.0
    mql = torch.full((1, 3, 16, 16), -10.0)
    mql[0, 2, :8] = 10.0                                               # query 2 predicts GT 0 exactly
    mql[0, 1, :, :8] = 10.0                                            # query 1 predicts the left half: IoU 1/3 with GT 1
    iou = crit.matched_iou(mql, [gt], [(torch.tensor([2, 1]), torch.tensor([0, 1]))])
    assert torch.allclose(iou, torch.tensor([1.0, 1 / 3]), atol=1e-3)


def test_mask_quality_head_learns_the_matched_iou_and_scores_the_masks(tmp_path):
    assert _model(loss_weights={"quality_weight": 0.0}).eomt.quality_head is None
    m = _model()                                                       # on by default: every shipped model has it
    enc = m.eomt
    assert enc.quality_head is not None and enc.weight_dict["loss_quality"] == 2.0
    x, masks, cls = _batch()
    m.train()(x, mask_labels=masks, class_labels=cls)["loss"].backward()
    assert enc.quality_head[-1].weight.grad.abs().sum() > 0           # trained through the final prediction
    # the loss pulls each matched query's predicted IoU towards its measured one
    crit = enc.criterion
    gt = torch.zeros(1, 64, 64)
    gt[0, :32] = 1.0
    mql = torch.full((1, 2, 16, 16), -10.0)
    mql[0, 0, :, :8] = 10.0                                            # IoU 1/3 with the GT
    cql = torch.zeros(1, 2, NC + 1)
    lo = crit(mql, cql, [gt], [torch.tensor([0])], pred_quality=torch.tensor([[torch.logit(torch.tensor(1 / 3)), 0.0]]))[0]
    hi = crit(mql, cql, [gt], [torch.tensor([0])], pred_quality=torch.tensor([[4.0, 0.0]]))[0]
    assert lo["loss_quality"] < hi["loss_quality"]
    # postprocess scores class prob x predicted IoU when the head is there
    out = {"masks_queries_logits": mql, "class_queries_logits": cql, "quality_logits": torch.tensor([[2.0, -2.0]])}
    res = postprocess_instance(out, 0.0, (64, 64), max_det=2)
    p = cql[0].softmax(-1)[:, :-1].max(-1).values
    assert torch.allclose(res["scores"].sort().values, (p * torch.tensor([2.0, -2.0]).sigmoid()).sort().values)
    save_checkpoint(wrap_checkpoint(m.state_dict(), size="s", nc=NC, imgsz=IMGSZ, loss_weights=m.loss_weights),
                    tmp_path / "m.pt")
    back = load_model(tmp_path / "m.pt", device="cpu")
    assert back.eomt.quality_head is not None and "quality_logits" in back.eval()(x)


def test_attribute_gate_keeps_a_tiny_instance():
    """The IoU gate compares at the GT's resolution: a predicted 4 px chip passes (nearest-shrinking the GT erased it)."""
    from eomt.aux_cls import gate_indices

    gt = 0.8 * _chip(y=298, x=298, side=2)   # soft, as training masks are; between the pixels a 644 -> 184 "nearest" reads
    logits = torch.full((1, 3, 184, 184), -8.0)
    logits[0, 1][_cells(gt)[0]] = 8.0
    out = {"masks_queries_logits": logits, "class_queries_logits": torch.zeros(1, 3, 4)}
    kept = gate_indices(out, [(torch.tensor([1]), torch.tensor([0]))], [gt], [torch.tensor([1])], iou_thr=0.05)
    assert kept[0][0].tolist() == [1]


# ------------------------------------------------------------------------------------------- checkpoints


def test_checkpoint_round_trip_rebuilds_the_new_modules(tmp_path):
    m = _model(fpn_scales=None).eval()
    ckpt = wrap_checkpoint(m.state_dict(), size="s", nc=NC, imgsz=IMGSZ, fpn_scales=None, loss_weights=m.loss_weights)
    path = tmp_path / "m.pt"
    save_checkpoint(ckpt, path)
    back = load_model(path, device="cpu")
    assert not back.fpn_scales and back.eomt.quality_head is not None
    x = torch.randn(1, 3, IMGSZ, IMGSZ)
    assert torch.allclose(m(x)["masks_queries_logits"], back(x)["masks_queries_logits"], atol=1e-5)
    # an FPN checkpoint stripped of its metadata is rebuilt from its tensors (the default scales)
    f = _model(fpn_scales=(2.0, 1.0, 0.5)).eval()
    save_checkpoint({"model": f.state_dict(), "size": "s", "nc": NC, "imgsz": IMGSZ, "task": "instance",
                     "loss_weights": f.loss_weights}, tmp_path / "bare.pt")
    assert load_model(tmp_path / "bare.pt", device="cpu").fpn_scales == (2.0, 1.0, 0.5)


def test_an_auxiliary_box_head_checkpoint_loads_without_it(tmp_path):
    """The box head was removed: its weights are dropped with a warning, the masks are unchanged."""
    m = _model().eval()
    state = {**m.state_dict(), "eomt.aux_box_head.fc3.weight": torch.zeros(4, 384), "eomt.attn_mask_probs": torch.zeros(4)}
    save_checkpoint({**wrap_checkpoint(state, size="s", nc=NC, imgsz=IMGSZ, loss_weights=m.loss_weights),
                     "aux_box_head": True}, tmp_path / "box.pt")
    with pytest.warns(RuntimeWarning, match="auxiliary box head"):
        back = load_model(tmp_path / "box.pt", device="cpu")
    x = torch.randn(1, 3, IMGSZ, IMGSZ)
    assert torch.equal(m(x)["masks_queries_logits"], back(x)["masks_queries_logits"])


def test_a_pixel_detail_checkpoint_fails_to_load_with_a_clear_error(tmp_path):
    state = {**_model().state_dict(), "eomt.detail.stem.0.weight": torch.zeros(32, 3, 3, 3)}
    for name, ckpt in {"meta": {"detail": ["mask"]}, "bare": {}}.items():
        save_checkpoint({"model": state, "size": "s", "nc": NC, "imgsz": IMGSZ, **ckpt}, tmp_path / f"{name}.pt")
        with pytest.raises(ValueError, match="pixel-detail pathway"):
            load_model(tmp_path / f"{name}.pt", device="cpu")


# ------------------------------------------------------------------------------------------- training / inference


def _quick(tmp_path, **kw):
    img_dir, jf = _mini_coco(tmp_path)
    return dict(train_images=str(img_dir), train_json=str(jf), size="s", imgsz=112, batch=1, nominal_batch=1,
                workers=0, device="cpu", amp=False, pretrained=False, seed=0, project=str(tmp_path / "runs"), **kw)


def test_train_with_the_new_architecture_then_resume_keeps_it(tmp_path):
    from eomt.engine.train import train

    kw = _quick(tmp_path, name="a", optim={"warmup_steps": (1, 1)})
    res = train(epochs=1, model={"fpn_scales": None, "quality_weight": 0.0}, **kw)
    args = yaml.safe_load((tmp_path / "runs" / "a" / "args.yaml").read_text())
    assert args["model"]["fpn_scales"] is None and args["model"]["loss_weights"]["quality_weight"] == 0.0
    ck = torch.load(res["last"], weights_only=True)
    assert not ck.get("fpn_scales") and {"epoch", "optimizer", "ema"} <= set(ck)
    # resuming ignores the (default) model section and keeps the checkpoint's architecture
    res2 = train(epochs=2, resume=res["last"], **kw)
    ck2 = torch.load(res2["last"], weights_only=True)
    assert ck2["epoch"] == 1 and not ck2.get("fpn_scales")
    back = load_model(res2["last"], device="cpu")
    assert back.fpn_scales is None and back.eomt.quality_head is None


def _hf_eomt(folder, patch=16, side=8, queries=200, nc=7):
    """A trained EoMT in Hugging Face's format (its key names, a config of its own), with random weights."""
    from safetensors.torch import save_file

    from eomt.config import build_eomt_config
    from eomt.model import EoMTEncoder

    torch.manual_seed(1)
    cfg = build_eomt_config("s", nc=nc, image_size=14 * side)
    cfg.patch_size, cfg.image_size, cfg.num_queries = patch, patch * side, queries
    state = {k: v.clone() for k, v in EoMTEncoder(cfg).state_dict().items()}
    folder.mkdir()
    save_file({**state, "attn_mask_probs": torch.ones(3)}, str(folder / "model.safetensors"))
    return state


def test_a_new_model_starts_from_a_trained_eomt(tmp_path):
    from safetensors.torch import save_file

    from eomt.engine.train import check_train, train
    from eomt.model import load_eomt_weights, load_pretrained

    src = _hf_eomt(tmp_path / "coco")
    kw = dict(fpn_scales=(2.0, 1.0, 0.5), detail_branch={"width": 32})
    m, fresh = _model(**kw), _model(**kw).eomt.state_dict()  # 140 px: a 10 x 10 grid of 14 px patches
    got = load_pretrained(m, str(tmp_path / "coco"), verbose=False)
    new = m.eomt.state_dict()
    same = {k for k in new if k in src and new[k].shape == src[k].shape and torch.equal(new[k], src[k])}
    resized = {"embeddings.position_embeddings.weight", "embeddings.patch_embeddings.projection.weight"}
    part = {"query.weight"}  # the size has 100 queries: the first ones
    own = {k for k in new if torch.equal(new[k], fresh[k])}
    assert {k for k in new if k.startswith(("layers.", "layernorm.", "mask_head.", "upscale_block."))} <= same
    assert not (resized | part) & (same | own) and torch.equal(new["query.weight"], src["query.weight"][:100])
    assert all(k in own for k in new if k.startswith(("class_predictor.", "fpn.", "detail_branch.", "quality_head.")))
    assert got["interpolated"] == 2 and got["matched"] + got["fresh"] == len(new)
    # a 14 px patch gives the token that the source gives to the same patch enlarged to its 16 px
    x, proj = torch.randn(4, 3, 14, 14), "embeddings.patch_embeddings.projection."
    big = F.interpolate(x, size=(16, 16), mode="bilinear", align_corners=False)
    want = F.conv2d(big, src[proj + "weight"], src[proj + "bias"])
    assert torch.allclose(F.conv2d(x, new[proj + "weight"], new[proj + "bias"]), want, atol=1e-5)
    # more queries than the source has: the rest are fresh
    few = _hf_eomt(tmp_path / "few", patch=14, side=10, queries=60)
    m = _model()
    load_eomt_weights(m, str(tmp_path / "few"), verbose=False)
    q = m.eomt.query.weight
    assert torch.equal(q[:60], few["query.weight"]) and torch.equal(q[60:], fresh["query.weight"][60:])
    (tmp_path / "wide").mkdir()
    save_file({"query.weight": torch.zeros(200, 768)}, str(tmp_path / "wide" / "model.safetensors"))
    with pytest.raises(ValueError, match="not an EoMT of size 's'"):
        load_eomt_weights(m, str(tmp_path / "wide"))
    # a run says where it started from
    kw = {**_quick(tmp_path, name="c", optim={"warmup_steps": (1, 1), "lr0": 1e-12, "ema": False}),
          "pretrained": str(tmp_path / "coco")}
    back = load_model(train(epochs=1, **kw)["last"], device="cpu")
    assert torch.allclose(back.eomt.mask_head.fc1.weight, src["mask_head.fc1.weight"], atol=1e-6)
    assert yaml.safe_load((tmp_path / "runs" / "c" / "args.yaml").read_text())["pretrained"] == kw["pretrained"]
    with pytest.raises(ValueError, match="pretrained='cocoo'"):
        check_train(**{**kw, "pretrained": "cocoo"})


def test_a_larger_patch_makes_the_same_tokens_from_a_finer_photo(tmp_path):
    """``model.patch_size=21`` at 1.5 times the input: a warm start from a 14 px checkpoint begins as that model, each
    token the one of its patch reduced to 14 px; the run and its checkpoint keep the size."""
    from test_rect import _data

    from eomt.engine.train import check_train, train

    images, ann = (str(p) for p in _data(tmp_path / "data"))
    kw = dict(train_images=images, train_json=ann, val_images=images, val_json=ann, size="s", batch=2, nominal_batch=2,
              workers=0, device="cpu", amp=False, seed=0, pretrained=False, project=str(tmp_path / "runs"),
              optim={"warmup_steps": (1, 1), "lr0": 1e-12, "ema": False})
    small = train(**kw, epochs=1, imgsz=112, name="p14")["last"]
    fine = dict(imgsz=168, rect=True, init_weights=small, model={"patch_size": 21})
    big = train(**kw, **fine, epochs=2, stop_after_epochs=1, name="p21")["last"]
    a, b = load_model(small, device="cpu"), load_model(big, device="cpu")
    assert (a.patch_size, b.patch_size, b.image_size, b.rect) == (14, 21, 168, True)
    proj, wa, wb = "eomt.embeddings.patch_embeddings.projection.", a.state_dict(), b.state_dict()
    assert wa.keys() == wb.keys() and all(torch.allclose(wb[k], v, atol=1e-6) for k, v in wa.items() if k != proj + "weight")
    x = torch.randn(4, 3, 21, 21)
    reduced = F.interpolate(x, size=(14, 14), mode="bilinear", align_corners=False, antialias=True)
    assert torch.allclose(F.conv2d(x, wb[proj + "weight"], wb[proj + "bias"]),
                          F.conv2d(reduced, wa[proj + "weight"], wa[proj + "bias"]), atol=1e-5)
    assert b.eomt.embeddings.positions((6, 8)).shape[-2] == 48  # 126 x 168 px: 6 x 8 patches of 21 px
    with torch.no_grad():
        assert b(torch.randn(1, 3, 126, 168))["masks_queries_logits"].shape[-2:] == (48, 64)  # 8 times the patch grid
    r = train(**{**kw, "seed": None}, epochs=2, resume=big)["last"]  # goes on with it
    assert torch.load(r, weights_only=True)["patch_size"] == 21
    for bad, msg in (({**fine, "imgsz": 112}, "imgsz 112: not divisible by 21.*105 or 126"), ({"imgsz": 650}, "by 14"),
                     ({"init_weights": big, "imgsz": 182}, "imgsz 182: not divisible by 21"),
                     ({**fine, "val": {"imgsz": 644}}, "val.imgsz 644: not divisible by 21")):
        with pytest.raises(ValueError, match=msg):
            check_train(**kw, epochs=1, **bad)
    assert check_train(**kw, epochs=1, init_weights=big, imgsz=189)["imgsz"] == 189


def test_predict_image_amp_flag(tmp_path):
    from eomt.engine.predict import _amp_dtype, predict_image

    assert _amp_dtype("cpu", True) is None and _amp_dtype("cpu", "bf16") is None and _amp_dtype("cuda", False) is None
    with pytest.raises(ValueError):
        _amp_dtype("cuda", "fp8")
    m = _model().eval()
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (60, 80, 3), dtype=np.uint8))
    a = predict_image(m, img, device=torch.device("cpu"), imgsz=IMGSZ, conf_thres=0.0, max_det=5, amp=False)
    b = predict_image(m, img, device=torch.device("cpu"), imgsz=IMGSZ, conf_thres=0.0, max_det=5)  # "auto" on CPU: fp32
    assert torch.equal(a["scores"], b["scores"]) and a["masks"].shape == b["masks"].shape


def test_stop_after_epochs_truncates_a_run_but_keeps_its_schedule(tmp_path):
    from eomt.engine.train import _poly_two_stage_factors, train

    kw = _quick(tmp_path, name="t", optim={"ema": False, "warmup_steps": (1, 1)})
    res = train(epochs=3, stop_after_epochs=1, **kw)
    ck = torch.load(res["last"], weights_only=True)
    assert ck["epoch"] == 0                                              # one epoch ran, not three
    head_f, _ = _poly_two_stage_factors(3, 12, (1, 1), 0.9)             # last micro-step of epoch 0 in a 3-epoch schedule
    group = next(g for g in ck["optimizer"]["param_groups"] if not g["is_backbone"])
    assert group["lr"] == pytest.approx(group["initial_lr"] * head_f, rel=1e-6) and group["lr"] > 0.5 * group["initial_lr"]
    res2 = train(epochs=3, stop_after_epochs=2, resume=res["last"], **{**kw, "seed": None})   # composes with resume
    assert torch.load(res2["last"], weights_only=True)["epoch"] == 1


def test_last_pt_is_written_before_validation_and_resume_keeps_the_best(tmp_path, monkeypatch):
    """A crash in validation (a stalled read) costs nothing: the epoch is in last.pt, and the resume validates it. And a
    resumed run never overwrites best.pt with a worse epoch: the best so far is read from best.pt too."""
    import sys

    from eomt.engine.train import train

    mod = sys.modules["eomt.engine.train"]
    kw = _quick(tmp_path, name="b", val={"interval": 1}, optim={"ema": False, "warmup_steps": (1, 1), "mask_anneal": False})
    kw.update(val_images=kw["train_images"], val_json=kw["train_json"])
    last = tmp_path / "runs" / "b" / "weights" / "last.pt"
    monkeypatch.setattr(mod, "evaluate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stalled read")))
    with pytest.raises(RuntimeError, match="stalled"):
        train(epochs=3, **kw)
    assert torch.load(last, weights_only=True)["epoch"] == 0
    scores = iter([0.6, 0.7])  # of epoch 0, whose validation was cut short, and of epoch 1
    monkeypatch.setattr(mod, "evaluate", lambda *a, **k: {"segm/mAP": next(scores)})
    assert train(epochs=3, stop_after_epochs=2, resume=str(last), **{**kw, "seed": None})["best_metric"] == 0.7
    assert torch.load(last, weights_only=True)["best_metric"] == 0.6    # last.pt was written before epoch 1's validation
    monkeypatch.setattr(mod, "evaluate", lambda *a, **k: {"segm/mAP": 0.5})
    res = train(epochs=3, resume=str(last), **{**kw, "seed": None})
    assert res["best_metric"] == 0.7 and torch.load(res["best"], weights_only=True)["best_metric"] == 0.7


def test_a_resume_by_another_best_key_goes_on_from_what_best_pt_scored_by_it(tmp_path):
    from eomt.engine.train import _best_so_far

    best, last = tmp_path / "best.pt", {"best_key": "segm/mAP", "best_metric": 0.6, "metrics": {"val/photo/f1": 0.9}}
    assert _best_so_far(last, best, "segm/mAP") == 0.6 and _best_so_far(last, best, "photo/f1") == float("-inf")
    torch.save({"best_key": "segm/mAP", "best_metric": 0.7,
                "metrics": {"val/segm/mAP": 0.7, "val/photo/f1": 0.4, "val/aux_acc/kind": float("nan")}}, best)
    assert _best_so_far(last, best, "segm/mAP") == 0.7  # the newer of the two
    assert _best_so_far(last, best, "photo/f1") == 0.4  # not 0.7, which is of another metric
    assert _best_so_far(last, best, "aux_acc/kind") == _best_so_far(last, best, "subject/f1") == float("-inf")


def test_save_epochs_keeps_the_ema_weights_of_chosen_epochs(tmp_path, monkeypatch):
    """``save_epochs`` writes ``epoch<N>.pt`` (N from 0) as best.pt is written: the EMA weights, deployable, with that
    epoch's metrics row, and no trainer state."""
    import sys

    from eomt.engine.train import train

    mod = sys.modules["eomt.engine.train"]
    scores = iter([0.3, 0.6, 0.4])
    monkeypatch.setattr(mod, "evaluate", lambda *a, **k: {"segm/mAP": next(scores)})
    kw = _quick(tmp_path, name="s", optim={"warmup_steps": (1, 1), "mask_anneal": False})
    kw.update(val_images=kw["train_images"], val_json=kw["train_json"])
    res = train(epochs=3, save_epochs=[0, 2], **kw)
    weights = tmp_path / "runs" / "s" / "weights"
    assert sorted(p.name for p in weights.glob("epoch*.pt")) == ["epoch0.pt", "epoch2.pt"]
    for n, score in ((0, 0.3), (2, 0.4)):
        ck = torch.load(weights / f"epoch{n}.pt", weights_only=True)
        assert ck["epoch"] == n and ck["metrics"]["val/segm/mAP"] == score and "optimizer" not in ck and "ema" not in ck
    assert torch.load(res["best"], weights_only=True)["epoch"] == 1           # best.pt is unaffected
    assert yaml.safe_load((tmp_path / "runs" / "s" / "args.yaml").read_text())["save_epochs"] == [0, 2]
    back = load_model(weights / "epoch2.pt", device="cpu")
    assert back.nc == 1


def test_the_last_epoch_is_written_as_final_pt_and_each_checkpoint_says_how_it_was_chosen(tmp_path):
    from eomt.engine.train import train

    kw = _quick(tmp_path, name="f", optim={"warmup_steps": (1, 1)})
    kw.update(val_images=kw["train_images"], val_json=kw["train_json"])
    res = train(epochs=2, **kw)
    final, last = (torch.load(res[k], weights_only=True) for k in ("final", "last"))
    assert final["epoch"] == 1 and final["selection"] == "last" and final["weights"] == "ema" and final["ema_memory"] >= 1
    assert "optimizer" not in final and "ema" not in final
    assert last["weights"] == "raw" and "selection" not in last and "ema" in last
    if res["best"]:
        assert torch.load(res["best"], weights_only=True)["selection"] == "best"
    # final.pt is the trainer state's EMA, which load_model(ema=True) takes; the raw weights differ
    ema = load_model(res["last"], device="cpu", ema=True)
    assert ema.meta["weights"] == "ema"
    want = load_model(res["final"], device="cpu").state_dict()
    assert all(torch.equal(want[k], v) for k, v in ema.state_dict().items())
    raw = load_model(res["last"], device="cpu").state_dict()
    assert not all(torch.equal(want[k], v) for k, v in raw.items())
    with pytest.raises(ValueError, match="no EMA"):
        load_model(res["final"], device="cpu", ema=True)
    folder = load_model(Path(res["weights_dir"]).parent, device="cpu", ema=True)  # a run folder: its last.pt's EMA
    assert all(torch.equal(want[k], v) for k, v in folder.state_dict().items())
    # a run stopped before the end of its schedule has no final.pt
    kw["name"] = "g"
    assert train(epochs=3, stop_after_epochs=1, **kw)["final"] is None
    kw["name"] = "f"  # nor has one stopped early in the folder of a run that had one: that one is not this run's
    assert train(epochs=3, stop_after_epochs=1, **kw)["final"] is None and Path(res["final"]).is_file()


def test_the_ema_memory():
    from eomt.ema import ModelEMA

    ema = ModelEMA(torch.nn.Linear(2, 2), decay=0.9999, tau=2000)
    assert ema.memory(10**6) == pytest.approx(10_000, rel=1e-6)  # ramped: 1 / (1 - decay)
    assert ema.memory(13_422) == pytest.approx(780, rel=0.05)     # a short run: the ramp sets it
    assert ema.memory(0) == 1.0


def test_save_epochs_values():
    from eomt.engine.train import _save_epoch_set

    assert _save_epoch_set(None, 5) == set()
    assert _save_epoch_set(2, 5) == {1, 3} and _save_epoch_set(1, 3) == {0, 1, 2} and _save_epoch_set(5, 5) == {4}
    assert _save_epoch_set([4, 0], 5) == {0, 4}
    with pytest.raises(ValueError, match="outside"):
        _save_epoch_set([5], 5)
    with pytest.raises(ValueError, match="k >= 1"):
        _save_epoch_set(0, 5)
    for bad in (True, "3", [1.5], {"a": 1}):
        with pytest.raises(TypeError):
            _save_epoch_set(bad, 5)


def test_validation_runs_every_epoch_by_default():
    from eomt.engine.train import ValConfig

    assert ValConfig().interval == 1


def _run_yaml(tmp_path, **sections):
    tmp_path.mkdir(parents=True, exist_ok=True)
    img_dir, jf = _mini_coco(tmp_path)
    cfg = {"train_images": str(img_dir), "train_json": str(jf), "val_images": str(img_dir), "val_json": str(jf),
           "train": {"epochs": 4, "project": str(tmp_path / "runs")}, **sections}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_check_train_checks_a_run_without_training_it(tmp_path):
    from eomt import check_train

    path = _run_yaml(tmp_path, optim={"lr0": 5e-5}, val={"interval": 2})
    out = check_train(path, model="s", save_epochs=2)
    assert out["size"] == "s" and out["epochs"] == 4 and out["save_epochs"] == [1, 3]
    assert out["optim"]["lr0"] == 5e-5 and out["val"]["interval"] == 2 and out["init_weights"] is None
    assert out["imgsz"] == 644  # resolved as train() would: the default size
    assert not (tmp_path / "runs").exists()                                  # nothing written
    # the `model` section, as train() takes it (the start first, or as `model` when it is a size or a checkpoint)
    assert check_train(path, "s", model={"class_weight": 3.0})["model"]["class_weight"] == 3.0
    assert check_train(path)["size"] == "l"
    with pytest.raises(ValueError, match="unknown keys"):
        check_train(path, "s", model={"class_wait": 3.0})
    with pytest.raises(ValueError, match="unknown keys"):
        check_train(_run_yaml(tmp_path / "a", optim={"lr00": 1}), model="s")
    with pytest.raises(ValueError, match="cannot set"):
        check_train(_run_yaml(tmp_path / "b", train={"size": "l"}), model="s")
    with pytest.raises(TypeError, match="no keyword"):
        check_train(path, model="s", epochz=3)
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        check_train(path, model="s", init_weights=str(tmp_path / "missing" / "best.pt"))
    with pytest.raises(FileNotFoundError):
        check_train(path, model=str(tmp_path / "missing.pt"))
    with pytest.raises(ValueError, match="init_weights"):                    # a multi-view post-training needs a start
        check_train(path, model="s", multiview={"xview": True})
    with pytest.raises(ValueError, match="outside"):
        check_train(path, model="s", save_epochs=[4])
    with pytest.raises(ValueError, match="num_upscale_blocks 2"):  # what building the model would refuse
        check_train(_run_yaml(tmp_path / "c", model={"detail_upscale": True, "num_upscale_blocks": 3}), model="s")
    with pytest.raises(ValueError, match="must include 2.0"):
        check_train(_run_yaml(tmp_path / "d", model={"detail_fine": True, "fpn_scales": None}), model="s")
    for key in ("photo/f1", "segm/mAP50", "aux_acc/kind"):  # a head's metric: train() checks it, with the train data
        assert check_train(path, model="s", val={"best_key": key})["val"]["best_key"] == key
    with pytest.raises(ValueError, match="not a validation metric of this run .the nearest: segm/mAP"):
        check_train(path, model="s", val={"best_key": "segn/mAP"})
    with pytest.raises(ValueError, match="no subject has two val photos"):
        check_train(path, model="s", val={"best_key": "subject/f1"})


def test_check_train_reads_the_start_checkpoint_from_the_yaml(tmp_path):
    from eomt import check_train

    (tmp_path / "a").mkdir()
    ck = tmp_path / "a" / "start.pt"
    save_checkpoint(wrap_checkpoint(build_model("s", nc=1, imgsz=112).state_dict(), size="s", nc=1, imgsz=112,
                                    names={0: "object"}), ck)
    path = _run_yaml(tmp_path / "b", train={"epochs": 2, "init_weights": str(ck)})
    out = check_train(path)
    assert out["init_weights"] == str(ck) and out["imgsz"] is None  # a warm start without one: the checkpoint's


def test_the_points_of_the_mask_loss_around_each_object():
    """``near_points``: that share of the BCE's points falls in each object's box at twice its size; at 0 the draws are
    those of before."""
    from eomt.loss import GtMasks, uncertain_points

    masks = torch.zeros(3, 100, 200)
    masks[0, 40:50, 100:104] = 1  # 4 x 10 px: 4 px or more around it
    masks[1, :80, 20:180] = 0.3  # past the borders: cut there
    boxes = GtMasks(masks).around
    want = torch.tensor([[96 / 200, 35 / 100, 108 / 200, 55 / 100], [0, 0, 1, 1]])
    torch.testing.assert_close(boxes[:2], want)
    assert (boxes[2] >= 0).all() and (boxes[2] <= 1).all()  # an empty mask
    logits = torch.randn(3, 1, 25, 50)
    draw = lambda **kw: (torch.manual_seed(0), uncertain_points(logits, 4000, **kw))[1]  # noqa: E731
    inside = lambda p: ((p[0] >= want[0, :2]) & (p[0] <= want[0, 2:])).all(-1).float().mean()  # noqa: E731
    plain, near = draw(), draw(boxes=boxes, near=0.25)
    assert torch.equal(plain, draw(boxes=boxes)) and plain.shape == near.shape == (3, 4000, 2)
    assert inside(plain) < 0.03 and 0.2 < inside(near) < 0.35  # the box is 1.2 % of the photo
    assert near.min() >= 0 and near.max() <= 1

    def bce(near_points):
        crit = _model(loss_weights={"near_points": near_points}).eomt.criterion
        torch.manual_seed(0)
        pred = torch.full((1, 5, 56, 56), -8.0)
        pred[0, 2, 20:23, 20:23] = 8.0
        gt = torch.zeros(1, 224, 224)
        gt[0, 80:92, 84:96] = 1  # a small object, its mask one cell off
        at = [(torch.tensor([2]), torch.tensor([0]))]
        return crit.loss_masks(pred, [gt], at, 1)

    off, on = bce(0.0), bce(0.25)
    assert on["loss_mask"] > 5 * off["loss_mask"] > 0 and torch.equal(on["loss_dice"], off["loss_dice"])


@pytest.mark.parametrize("family", ["instance", "detect"])
def test_class_scale_weighs_the_class_loss_and_not_the_matching(family):
    """``class_scale``: the class loss of every prediction times that, with the same matching (``class_weight`` counts in
    it too)."""
    x = torch.randn(1, 3, IMGSZ, IMGSZ)
    classes = [torch.tensor([0, 1])]
    if family == "detect":
        target = {"box_labels": [torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.6, 0.3, 0.1]])]}
    else:
        masks = torch.zeros(2, IMGSZ, IMGSZ)
        masks[0, 10:40, 10:40] = masks[1, 60:90, 20:100] = 1
        target = {"mask_labels": [masks]}

    def run(scale):
        torch.manual_seed(0)
        m = build_model("s", nc=NC, imgsz=IMGSZ, family=family, loss_weights={"class_scale": scale}).train()
        parts, get_loss = [], m.eomt.get_loss
        m.eomt.get_loss = lambda d: (parts.append({k: v.detach() for k, v in d.items()}), get_loss(d))[1]
        torch.manual_seed(1)  # the same points of the mask loss
        return m(x, class_labels=classes, **target), parts

    (one, parts), (four, scaled) = run(1.0), run(4.0)
    assert len(parts) == len(scaled) > 1
    for a, b in zip(parts, scaled):
        assert set(a) == set(b) and all(torch.allclose(b[k], a[k] * (4 if "cross_entropy" in k else 1)) for k in a)
    assert four["loss"] > one["loss"]
    assert all(torch.equal(i, j) for p, q in zip(one["indices"], four["indices"]) for i, j in zip(p, q))


# ------------------------------------------------------------------------------------------- denoising queries


@pytest.mark.parametrize("kw", [{}, {"fpn_scales": (2.0, 1.0, 0.5), "num_upscale_blocks": 2,
                                     "detail_branch": {"width": 16, "fine": True, "upscale": True, "deform": True}}])
def test_denoising_queries_learn_and_nothing_sees_them(kw):
    """The model's own predictions and loss are those it has without them, masked attention included; theirs is what is at
    the places they start from, whatever the photo's number of instances."""
    from eomt.model import DenoisingQueries

    m = _model(**kw).train()
    x = torch.randn(3, 3, IMGSZ, IMGSZ)
    masks = [torch.zeros(3, IMGSZ, IMGSZ), torch.zeros(1, IMGSZ, IMGSZ), torch.zeros(0, IMGSZ, IMGSZ)]
    for i in range(3):
        masks[0][i, 10 + 20 * i:25 + 20 * i, 20:40] = 1
    masks[1][0, 30:50, 10:50] = 1
    labels = [torch.tensor([0, 1, 1]), torch.tensor([2]), torch.zeros(0, dtype=torch.long)]
    m.eomt.set_attn_mask_probs([1.0] * m.config.num_blocks)

    def run():
        torch.manual_seed(1)
        with torch.no_grad():
            return m(x, mask_labels=masks, class_labels=labels)

    plain, calls = run(), []
    own = m.eomt.get_loss_dict
    m.eomt.get_loss_dict = lambda g, *a, **k: calls.append((g.shape[1], a, k)) or own(g, *a, **k)
    m.eomt.denoise = DenoisingQueries(m.config, 8, m.eomt.query.weight)  # 4 of them of a photo's instances
    noisy = run()
    for k in ("masks_queries_logits", "class_queries_logits", "query_embed", "photo_embed", "quality_logits"):
        assert noisy[k].shape == plain[k].shape
        torch.testing.assert_close(noisy[k], plain[k], atol=2e-5, rtol=2e-5)
    layers = m.config.num_blocks + 1
    assert [n for n, *_ in calls] == [m.config.num_queries] * layers + [8] * layers  # each prediction, theirs apart
    _, (_, back, given, _), k = calls[-1]
    assert [len(src) for src, _ in k["indices"]] == [4, 4, 0]  # every instance, some of them more than once
    assert set(given[0].tolist()) == {0, 1} and given[1].tolist() == [2] * 4
    assert all(any(torch.equal(x, y) for x in back.labels[0]) for y in masks[0])
    weights = k["class_weights"]
    assert weights[:2, :4].all() and not weights[2, :4].any() and weights[2, 4:].all()  # the empty photo: only places
    assert noisy["loss"] > plain["loss"]
    m(x, mask_labels=masks, class_labels=labels)["loss"].backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.eomt.denoise.parameters())
    assert "eomt.denoise.token" in m.state_dict()
    alone = m.eval()(x)  # to predict: not used
    m.eomt.denoise = None
    assert torch.equal(m(x)["masks_queries_logits"], alone["masks_queries_logits"])


def test_denoising_queries_start_from_their_place():
    """Each holds the patches of its box, on an input of any shape: an instance's, moved by up to its noise, or a place
    where nothing is annotated and that is not left out of the loss either."""
    from eomt.loss import MaskTargets
    from eomt.model import DenoisingQueries

    m, rows, cols = _model(), 6, 8
    tokens = torch.zeros(2, rows * cols, m.config.hidden_size)
    tokens[..., 0] = torch.arange(cols).repeat(rows) + 0.5  # each patch says where it is
    tokens[..., 1] = torch.arange(rows).repeat_interleave(cols) + 0.5
    ps = m.config.patch_size
    masks = [torch.zeros(1, rows * ps, cols * ps), torch.zeros(0, rows * ps, cols * ps)]
    masks[0][0, 2 * ps:4 * ps, 5 * ps:7 * ps] = 1  # rows 2-3, columns 5-6: its centre is at (6, 3)
    left_out = torch.zeros(rows * ps, cols * ps)
    left_out[:, :2 * ps] = 1
    torch.manual_seed(0)
    for noise in (0.0, 0.4):
        dn = DenoisingQueries(m.config, 64, box_noise=noise)
        queries, (back, labels, pairs, weights) = dn(tokens, (rows, cols), MaskTargets(masks),
                                                     [torch.tensor([1]), torch.zeros(0, dtype=torch.long)], [None, left_out])
        at = queries[..., :2]
        assert (at[0, :32] - torch.tensor([6.0, 3.0])).abs().max() <= noise * 1.25 + 1e-4  # half its size x the noise, in patches
        assert back.labels[0].shape[0] == 32 and labels[0].tolist() == [1] * 32 and len(pairs[1][0]) == 0
        used = weights > 0
        assert used[0, :32].all() and not used[1, :32].any() and used[:, 32:].any(1).all() and not used[:, 32:].all()
        if not noise:  # boxes of 2 x 2 patches, with at most 1 % of them on the instance or on what is left out
            x, y = at[0, 32:][used[0, 32:]].T
            assert ((2 - (x - 6).abs()).clamp(min=0) * (2 - (y - 3).abs()).clamp(min=0) / 4 <= 0.011).all()
            assert (at[1, 32:][used[1, 32:]][:, 0] >= 2.97).all()


def test_no_checkpoint_to_predict_with_keeps_the_denoising_queries(tmp_path):
    from test_augment import _mini_coco

    from eomt.engine.train import check_train, train
    from eomt.serialization import load_model

    img_dir, jf = _mini_coco(tmp_path)
    kw = dict(train_images=str(img_dir), train_json=str(jf), size="s", imgsz=112, epochs=1, pretrained=False)
    run = train(**kw, val_images=str(img_dir), val_json=str(jf), batch=2, nominal_batch=2, workers=0, device="cpu", amp=False,
                seed=0, optim={"warmup_steps": (1, 1)}, model={"denoising_queries": 4}, project=str(tmp_path), name="d")
    keys = {n: set(torch.load(run[n], weights_only=True)["model"]) for n in ("last", "best", "final")}
    extra = {k for k in keys["last"] if k.startswith("eomt.denoise.")}
    assert extra == {"eomt.denoise.token", "eomt.denoise.slots"} and keys["last"] - extra == keys["best"] == keys["final"]
    for ema in (False, True):
        assert load_model(run["last"], device="cpu", ema=ema).eomt.denoise is None
    for bad in ({"family": "detect"}, {"multiview": {}, "init_weights": run["best"]}):
        with pytest.raises(ValueError, match="denoising_queries"):
            check_train(**kw, model={"denoising_queries": 4}, **bad)
