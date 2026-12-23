"""The training defaults and options added after 3.2.0, each on and checked: the trunk's cross-view sublayers of a new
post-training, torch.compile, mosaic and copy-paste in the first half, the MAL class loss, the set matcher's relative
positions and per-layer loss; and the checkpoints from before them load and train as they did."""

from __future__ import annotations

import importlib
import json
from collections import Counter

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from eomt import build_model
from eomt.aux_cls import gate_indices
from eomt.data.transforms import AugConfig, TrainAugment
from eomt.engine.batches import Batches, Seeded
from eomt.engine.train import MultiviewConfig
from eomt.matcher import DEFAULT_MATCHER, SetMatcher, rotary_2d
from eomt.serialization import migrate_checkpoint

NC, IMGSZ = 3, 112


def _model(**kw):
    torch.manual_seed(0)
    return build_model("s", nc=NC, imgsz=IMGSZ, **kw)


# --------------------------------------------------------------------------------------- cross-view in the trunk


def test_a_new_post_training_puts_cross_view_after_the_blocks_right_below_the_queries():
    assert MultiviewConfig().trunk == 0 and MultiviewConfig().match_deep is False  # options, off until a full run shows a gain
    m = _model(xview={"trunk": 2})
    first = m.config.num_hidden_layers - m.config.num_blocks
    assert m.xview_cfg["trunk"] == [first - 2, first - 1]  # recorded as the blocks, as the checkpoint keeps it
    assert sorted(int(k) for k in m.eomt.xview_trunk) == [first - 2, first - 1]
    old = _model(xview={})  # a checkpoint's settings from before the trunk: none, and the same state dict as then
    assert old.eomt.xview_trunk is None and not any(k.startswith("eomt.xview_trunk.") for k in old.state_dict())


# --------------------------------------------------------------------------------------------------- compile


def test_compiling_the_blocks_keeps_the_checkpoint_keys():
    m = _model()
    keys = list(m.state_dict())
    m.compile_blocks()  # lazy: nothing compiles until a forward
    assert list(m.state_dict()) == keys


# -------------------------------------------------------------------------------------------- mosaic / copy-paste


def _sample(n=2, base=0):
    masks = torch.zeros(n, 96, 96, dtype=torch.uint8)
    for i in range(n):
        masks[i, 10 + 30 * i: 30 + 30 * i, 20:60] = 1
    return (torch.randint(0, 255, (3, 96, 96), dtype=torch.uint8), masks, torch.arange(n) + base,
            {"typ": torch.zeros(n, dtype=torch.long)})


def test_the_multi_image_ops_stop_at_multi_until():
    tf = TrainAugment(96, AugConfig(mosaic_prob=1.0, multi_until=0.5))
    img, masks, labels, attrs = _sample()
    for progress, fires in ((0.0, "mosaic"), (0.4, "mosaic"), (0.5, None), (0.9, None)):
        tf.progress.fill_(progress)
        tf(img, masks, labels, attrs, sampler=lambda: dict(zip(("image", "target", "labels", "attrs"), _sample(base=5))))
        assert tf.last_info["multi"] == fires


class _Progress(Dataset):
    """What a data worker's copy of the augmentation sees of the progress."""

    def __init__(self):
        self.transform = TrainAugment(32)

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return float(self.transform.progress)


def test_a_spawned_persistent_worker_sees_the_progress_the_trainer_sets():
    ds = _Progress()
    loader = DataLoader(ds, batch_size=2, num_workers=1, persistent_workers=True, multiprocessing_context="spawn")
    assert next(iter(loader)).tolist() == [0.0, 0.0]
    ds.transform.progress.fill_(0.75)  # as the trainer does at an epoch's start, after the worker was made
    assert next(iter(loader)).tolist() == [0.75, 0.75]


# --------------------------------------------------------------------------------------------------------- MAL


def test_mal_trains_a_matched_query_towards_iou_to_the_gamma_and_lets_easy_negatives_go():
    assert _model().eomt.criterion.mal_gamma == 0.0  # off by default
    crit = _model(loss_weights={"iou_aware_cls": True, "mal_gamma": 1.5}).eomt.criterion
    best = []
    for iou in (0.4, 0.8):
        x = torch.zeros(1, 1, NC + 1, requires_grad=True)
        opt = torch.optim.SGD([x], lr=1.0)
        for _ in range(400):
            opt.zero_grad()
            crit.loss_labels(x, [torch.tensor([0])], [(torch.tensor([0]), torch.tensor([0]))],
                             quality=torch.tensor([iou]))["loss_cross_entropy"].backward()
            opt.step()
        best.append(float(x.softmax(-1)[0, 0, 0]))
    assert abs(best[0] - 0.4 ** 1.5) < 0.02 and abs(best[1] - 0.8 ** 1.5) < 0.02
    # an unmatched query: a confident false detection weighs (almost) as without MAL, an easy negative almost nothing
    plain = _model(loss_weights={"iou_aware_cls": True, "mal_gamma": 0.0}).eomt.criterion
    matched = [(torch.tensor([0]), torch.tensor([0]))]

    def loss(c, objectness):
        logits = torch.zeros(1, 2, NC + 1)
        logits[0, 0, 0] = 8.0  # query 0: matched, sure of its class
        logits[0, 1, -1] = float(torch.logit(torch.tensor(1 - objectness, dtype=torch.float64)))  # query 1: unmatched
        return float(c.loss_labels(logits, [torch.tensor([0])], matched, quality=torch.ones(1))["loss_cross_entropy"])

    def negative_term(c, objectness):  # the unmatched query's share: the loss minus that of a sure negative
        return loss(c, objectness) - loss(c, 1e-6)

    assert negative_term(crit, 0.99) / negative_term(plain, 0.99) > 0.9
    assert negative_term(crit, 0.01) / negative_term(plain, 0.01) < 0.05


def test_checkpoints_from_before_mal_keep_their_class_loss():
    ck = {"task": "instance", "size": "s", "nc": NC, "imgsz": IMGSZ, "schema_version": "2.0",
          "loss_weights": {"iou_aware_cls": True, "quality_weight": 2.0}, "model": _model().state_dict()}
    assert migrate_checkpoint(ck)["loss_weights"]["mal_gamma"] == 0.0


def test_the_attribute_gate_reads_the_class_not_the_objectness():
    logits = torch.tensor([[[0.0, 2.0, 0.0, 3.0]]])  # "no object" first, its class (1) second: the class is right
    out = {"class_queries_logits": logits, "masks_queries_logits": torch.full((1, 1, 8, 8), 5.0)}
    pairs = gate_indices(out, [(torch.tensor([0]), torch.tensor([0]))], [torch.ones(1, 8, 8)], [torch.tensor([1])],
                         iou_thr=0.5, require_class=True)
    assert pairs[0][0].tolist() == [0]


# ------------------------------------------------------------------------------------------------------ matcher


def test_rotary_positions_make_the_attention_depend_on_where_two_instances_sit_relative_to_each_other():
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 1, 16, generator=g), torch.randn(1, 1, 16, generator=g)
    a, b = torch.tensor([[0.2, 0.3]]), torch.tensor([[0.5, 0.1]])
    shift = torch.tensor([[0.13, -0.07]])
    score = (rotary_2d(q, a) * rotary_2d(k, b)).sum()
    moved = (rotary_2d(q, a + shift) * rotary_2d(k, b + shift)).sum()
    assert torch.allclose(score, moved, atol=1e-3) and not torch.allclose(score, (q * k).sum(), atol=1e-2)


def test_the_matcher_is_read_at_every_layer_and_a_matcher_from_before_loads_without_relative_positions():
    assert DEFAULT_MATCHER["rel_pos"] is True and SetMatcher(32).rel_pos is False
    torch.manual_seed(0)
    m = SetMatcher(32, dim=32, layers=3, heads=2, rel_pos=True).eval()
    feats, boxes = torch.randn(5, 32), torch.rand(5, 2).repeat(1, 2) * torch.tensor([1, 1, 0, 0]) + 0.1
    photo, group = torch.tensor([0, 0, 1, 1, 1]), torch.zeros(5, dtype=torch.long)
    layers = m(feats, boxes, photo, group, every_layer=True)
    last = m(feats, boxes, photo, group)
    assert len(layers) == 3 and all(torch.equal(x, y) for x, y in zip(layers[-1], last))
    assert set(SetMatcher(32, dim=32, heads=2, rel_pos=True).state_dict()) == set(SetMatcher(32, dim=32, heads=2).state_dict())


def test_a_new_matcher_has_relative_positions_unless_the_run_says_no_and_a_checkpoints_matcher_keeps_its_own():
    from eomt.engine.train import _matcher_config

    assert MultiviewConfig().match_rel_pos is True
    assert _matcher_config(None, True) == DEFAULT_MATCHER
    assert _matcher_config(None, False) == {**DEFAULT_MATCHER, "rel_pos": False}
    before = {"dim": 128, "layers": 2, "heads": 4}  # a matcher recorded before the relative positions
    assert _matcher_config(before, True) == {**before, "rel_pos": False}
    assert _matcher_config({**before, "rel_pos": True}, False)["rel_pos"] is True


def test_a_post_training_keeps_its_checkpoints_loss_weights_unless_the_run_gives_its_own():
    from eomt.config import normalize_loss_weights
    from eomt.engine.train import _post_loss_weights

    ckpt = normalize_loss_weights({"iou_aware_cls": True, "quality_weight": 2.0, "class_weight": 3.0})
    assert MultiviewConfig().loss_weights is None and _post_loss_weights(ckpt, None) == ckpt
    assert _post_loss_weights(ckpt, {"iou_aware_cls": False, "mask_weight": None}) == {**ckpt, "iou_aware_cls": False}
    assert _post_loss_weights(ckpt, {"quality_weight": 1.0})["quality_weight"] == 1.0
    for start, own in ((ckpt, 0.0), ({**ckpt, "quality_weight": 0.0}, 1.0)):  # the quality head is the checkpoint's
        with pytest.raises(ValueError, match="quality head"):
            _post_loss_weights(start, {"quality_weight": own})
    with pytest.raises(ValueError, match="unknown loss_weights keys"):
        MultiviewConfig(loss_weights={"iou_aware": False})
    with pytest.raises(ValueError, match="a dict of loss weights"):
        MultiviewConfig(loss_weights="untied")


# ----------------------------------------------------------------------------- input sizes by batch, memory option


def test_each_batch_has_one_size_and_every_photo_is_seen_once():
    n = 400
    s = Batches(n, 2, seed=0, drop_last=False, shares=[0.7, 0.3])
    first = [[i for _, i, _ in b] for b in s]
    assert len(first) == len(s) == n // 2 and sorted(i % n for b in first for i in b) == list(range(n))
    assert all(len({i // n for i in b}) == 1 for b in first)  # one view of the data, so one size
    assert 0.2 < sum(b[0] >= n for b in first) / len(first) < 0.4
    assert [[i for _, i, _ in b] for b in s] == first  # the same draws on every process
    s.epoch = 1
    assert [[i for _, i, _ in b] for b in s] != first
    for epoch in range(4):  # it begins by a step at the largest size
        s = Batches(n, 2, seed=0, drop_last=False, shares=[0.3, 0.7], sizes=[168, 112])
        s.epoch = epoch
        assert all(i < n for _, i, _ in next(iter(s)))
    s.epoch = 1
    whole = list(s)
    s.start = 150
    assert list(s) == whole[150:] and len(s) == 200 and {e for b in whole for e, *_ in b} == {1}


def test_balance_shows_the_photos_of_rare_classes_more(tmp_path):
    from test_augment import _mini_coco

    from eomt.data import CocoInstanceSeg

    T = importlib.import_module("eomt.engine.train")
    img_dir, jf = _mini_coco(tmp_path, n_images=5, n_negatives=3)
    coco = json.loads(jf.read_text())
    coco["categories"].append({"id": 7, "name": "rare"})
    coco["annotations"][0]["category_id"] = 7  # one photo of 8 holds it
    coco["annotations"].append({**coco["annotations"][2], "id": 999, "category_id": 7, "iscrowd": 1})  # a region is no instance
    jf.write_text(json.dumps(coco))
    ds = CocoInstanceSeg(img_dir, jf, 112, keep_empty=True)
    weights, rare = T._balance(ds, 0.5)
    assert rare == {"rare": 2.0} and sorted(weights) == [1.0] * 7 + [2.0]  # sqrt(0.5 / (1 / 8))
    at = weights.index(2.0)
    s, n = Batches(8, 1, seed=0, drop_last=False, weights=weights), 400
    counts = torch.zeros(8)
    for s.epoch in range(n):
        items = [b[0] for b in s]
        assert len(items) == len(set(items)) == 8  # as many as without it, and each copy has its own augmentation
        times = Counter(i for _, i, _ in items)
        assert all(times[i] <= 1 for i in range(8) if i != at) and 1 <= times[at] <= 2
        counts += torch.tensor([times[i] for i in range(8)])
    assert abs(counts[at] / n - 16 / 9) < 0.06 and (counts / n - 8 / 9).abs()[[i for i in range(8) if i != at]].max() < 0.06
    seeded = Seeded(CocoInstanceSeg(img_dir, jf, 112), 0)
    assert not torch.equal(seeded[0, 0, 0][0], seeded[0, 0, 1][0]) and torch.equal(seeded[0, 0, 1][0], seeded[0, 0, 1][0])
    kw = dict(train_images=str(img_dir), train_json=str(jf), size="s", imgsz=112, epochs=1, batch=2, nominal_batch=2,
              workers=0, device="cpu", pretrained=False, project=str(tmp_path), seed=0, name="b")
    assert T.train(**kw, balance=0.5, rect=True)["final"]
    for bad in ({"balance": 20}, {"balance": 0.2, "multiview": {}, "init_weights": "x.pt"}):
        with pytest.raises(ValueError, match="balance"):
            T.check_train(**kw, **bad)


def test_training_at_two_sizes(tmp_path, monkeypatch):
    from test_augment import _mini_coco

    T = importlib.import_module("eomt.engine.train")  # eomt.engine.train is also the function's name
    img_dir, jf = _mini_coco(tmp_path)
    kw = dict(train_images=str(img_dir), train_json=str(jf), size="s", imgsz=IMGSZ, epochs=1, batch=1, nominal_batch=1,
              workers=0, device="cpu", pretrained=False, project=str(tmp_path), seed=0, recompute_masks=True)
    seen, forward = [], T._Forward.forward
    monkeypatch.setattr(T._Forward, "forward",
                        lambda self, x, *a: seen.append(tuple(x.shape[-2:])) or forward(self, x, *a))
    # every photo once per epoch; the shares at 50 % with this seed give both sizes, each photo (4:3) in its own shape
    res = T.train(**kw, imgsz_mix={IMGSZ + 56: 0.5}, name="mix")
    assert set(seen) == {(84, IMGSZ), (140, IMGSZ + 56)} and seen[0] == (140, IMGSZ + 56)  # the largest first
    assert torch.load(res["final"], weights_only=False)["imgsz"] == IMGSZ  # the checkpoint's size stays
    for bad in ({100: 0.5}, {IMGSZ: 1.0}, {IMGSZ: 0.5, 2 * IMGSZ: 0.5}):
        with pytest.raises(ValueError, match="imgsz_mix"):
            T.check_train(**kw, imgsz_mix=bad)
    with pytest.raises(ValueError, match="instance family"):
        T.check_train(**kw, imgsz_mix={2 * IMGSZ: 0.5}, family="detect")


def test_the_sets_at_another_size_share_the_training_progress(tmp_path):
    from test_multiview import _subject_coco

    from eomt.data import CocoSubjectSets

    img_dir, jf = _subject_coco(tmp_path)
    ds = CocoSubjectSets(img_dir, jf, imgsz=IMGSZ)
    big = ds.at_imgsz(IMGSZ + 56)
    assert len(big) == len(ds) and {v[0].shape[-1] for v in big[0]["views"]} == {IMGSZ + 56}
    assert {v[0].shape[-1] for v in ds[0]["views"]} == {IMGSZ}
    ds.transform.progress.fill_(0.5)
    assert float(big.transform.progress) == 0.5


def test_recomputing_the_masks_gives_the_same_gradients():
    def grads(recompute):
        m = _model(fpn_scales=[2.0, 1.0, 0.5],
                   detail_branch={"width": 32, "fine": True, "deform": True, "upscale": True}).train()
        m.eomt.recompute_masks = recompute
        g = torch.Generator().manual_seed(1)
        masks = [(torch.rand(2, IMGSZ, IMGSZ, generator=g) > 0.5).float() for _ in range(2)]
        torch.manual_seed(0)
        m(torch.randn(2, 3, IMGSZ, IMGSZ, generator=g), mask_labels=masks,
          class_labels=[torch.tensor([0, 1])] * 2)["loss"].backward()
        return {n: p.grad for n, p in m.named_parameters() if p.grad is not None}

    kept, again = grads(False), grads(True)
    assert kept.keys() == again.keys() and len(kept) > 100
    assert all(torch.equal(kept[n], again[n]) for n in kept)
