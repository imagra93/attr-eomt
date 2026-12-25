"""Video: clips made of photos, the memory of the frame before, identities through a clip, the tracker. CPU, no network."""

import csv
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.ops import masks_to_boxes

from eomt import EoMT, check_train
from eomt.box_loss import box_cxcywh_to_xyxy
from eomt.config import AuxHeadSpec
from eomt.data.clips import CocoClips, VideoConfig, collate_clips
from eomt.engine.context import Context
from eomt.engine.predict import predict_image
from eomt.engine.steady import Steady, _Motion, gray_of, shapes_of
from eomt.engine.train import _clip_parts
from eomt.engine.video import ClipScores, Tracker, _covered, _Objects, clip_metric_keys, evaluate_clips, track
from eomt.engine import views
from eomt.engine.views import Views, moved
from eomt.loss import match_clips
from eomt.model import build_model
from eomt.serialization import load_model, save_checkpoint, wrap_checkpoint

FAMILIES = ("instance", "detect")
STILL = {"pan": 0.0, "zoom": 1.0, "rotate": 0.0, "light": 0.0, "motion_blur_prob": 0.0, "paste_prob": 0.0, "occlude_prob": 0.0}


def _model(family="instance", propagate=True, **kw):
    torch.manual_seed(0)
    return build_model("s", nc=2, imgsz=112, family=family, box_maps=family == "detect", propagate=propagate, **kw)


def _remember(model):
    """A memory that says something: a new one is at 0."""
    torch.manual_seed(1)
    torch.nn.init.normal_(model.eomt.propagate.weight, std=0.02)
    return model


@pytest.fixture
def data(tmp_path):
    """Four photos of 160 x 120, each a big rectangle (class a) and a small one (b) of a flat colour of their own."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    images, anns = [], []
    rng = np.random.default_rng(0)
    for i in range(4):
        photo = rng.integers(0, 90, (120, 160, 3), dtype=np.uint8)
        for (x, y, w, h), c in (([30, 25, 70, 50], 1), ([112, 80, 24, 20], 2)):
            photo[y:y + h, x:x + w] = (250, 40, 40) if c == 1 else (40, 250, 40)
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": c, "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
                         "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]})
        Image.fromarray(photo).save(img_dir / f"{i}.png")
        images.append({"id": i, "file_name": f"{i}.png", "width": 160, "height": 120})
    jf = tmp_path / "a.json"
    jf.write_text(json.dumps({"images": images, "annotations": anns,
                              "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}))
    return img_dir, jf


@pytest.mark.parametrize("family", FAMILIES)
def test_a_new_memory_changes_nothing(family):
    photo, video = _model(family, propagate=False).eval(), _model(family).eval()
    missing = video.load_state_dict(photo.state_dict(), strict=False).missing_keys
    assert missing == ["eomt.propagate.weight", "eomt.propagate.bias"]
    x = torch.randn(4, 3, 112, 112)
    with torch.no_grad():
        a, b = photo(x), video(x, clip=2)
    assert "memory" not in a and b["memory"].shape == b["query_embed"].shape
    for k in ("class_queries_logits", "quality_logits", "pred_boxes" if family == "detect" else "masks_queries_logits"):
        assert torch.allclose(a[k], b[k], atol=1e-4), k
    with pytest.raises(ValueError, match="no memory"):
        photo(x, clip=2)
    with pytest.raises(ValueError, match="whole number of clips"):
        video(x, clip=3)


@pytest.mark.parametrize("propagate", [True, "found"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_clip_is_its_frames_one_after_another(family, propagate):
    m = _remember(_model(family, propagate=propagate)).eval()
    x = torch.randn(6, 3, 112, 112)  # two clips of three frames
    with torch.no_grad():
        whole, memory = m(x, clip=3), None
        for t in range(3):
            out = m(x[t::3], memory=memory)
            memory = out["memory"]
            assert torch.allclose(out["class_queries_logits"], whole["class_queries_logits"][t::3], atol=1e-4)
            assert torch.allclose(memory, whole["memory"][t::3], atol=1e-3)
        alone = m(x[2::3])
    assert not torch.allclose(alone["class_queries_logits"], whole["class_queries_logits"][2::3], atol=1e-3)


@pytest.mark.parametrize("family", FAMILIES)
def test_every_weight_trains_on_clips(family, data):
    ds = CocoClips(*data, imgsz=112, boxes=family == "detect", seed=0, video={"frames": 3})
    x, shapes, classes, _, frames, ids, _ = collate_clips([ds[0], ds[1]])
    m = _remember(_model(family)).train()
    m.eomt.query_drop = 0.2
    out = m(x, class_labels=classes, clip=frames, inst_ids=ids, **{"box_labels" if family == "detect" else "mask_labels": shapes})
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and not [n for n, p in m.named_parameters() if p.grad is None]


@pytest.mark.parametrize("family", FAMILIES)
def test_a_clip_in_parts_is_the_clip(family, data):
    ds = CocoClips(*data, imgsz=112, boxes=family == "detect", seed=0, video={"frames": 4})
    x, shapes, classes, aux, _, ids, extras = collate_clips([ds[0], ds[1]])
    m = _remember(_model(family)).train()
    m.eomt.query_drop = 0.0
    key = "box_labels" if family == "detect" else "mask_labels"
    whole = m(x, class_labels=classes, clip=4, inst_ids=ids, **{key: shapes})
    parts, carry = _clip_parts((x, shapes, classes, aux, None, ids, extras), 4, 2), {}
    assert len(parts) == 2 and torch.equal(parts[1][0], x[[2, 3, 6, 7]])
    for k, (px, sh, cl, _, _, who, _) in enumerate(parts):
        at, out = [2 * k, 2 * k + 1, 4 + 2 * k, 5 + 2 * k], m(px, class_labels=cl, clip=2, inst_ids=who, carry=carry, **{key: sh})
        assert torch.allclose(out["class_queries_logits"], whole["class_queries_logits"][at], atol=1e-3)
        for (q, t), j in zip(out["indices"], at):  # and each instance at the query it had
            assert torch.equal(q, whole["indices"][j][0]) and torch.equal(t, whole["indices"][j][1])
        assert not carry["memory"].requires_grad and len(carry["owners"]) == 2
        out["loss"].backward()  # each part on its own: the graph of the one before is gone
    assert m.eomt.propagate.weight.grad.abs().sum() > 0


class _Costs:
    """A matcher whose costs, ``(Q, targets)`` per frame, are given."""

    def __init__(self, costs):
        self.given = costs

    def costs(self, *_):
        return self.given


def _owners(costs, ids, forgot=None):
    costs = [torch.tensor(c, dtype=torch.float32).reshape(3, -1) for c in costs]
    pairs = match_clips(_Costs(costs), [(None, torch.zeros(1))], None, [torch.zeros(len(i)) for i in ids],
                        inst_ids=[torch.tensor(i, dtype=torch.long) for i in ids], frames=len(ids), forgot=forgot)[0]
    return [{ids[t][int(g)]: int(q) for q, g in zip(*p)} for t, p in enumerate(pairs)]


def test_an_instance_keeps_its_query_through_the_clip():
    a, b = [0, 9, 9], [9, 0, 9]  # what suits query 0, and query 1
    both = np.array([a, b]).T.tolist()
    swapped = np.array([b, a]).T.tolist()
    assert _owners([both, swapped], [[7, 8], [7, 8]]) == [{7: 0, 8: 1}, {7: 0, 8: 1}]  # whatever it costs later
    # out of sight, its query is still its own: who comes in meanwhile takes another, and it comes back to it
    assert _owners([a, a, swapped], [[7], [8], [7, 8]])[1:] == [{8: 1}, {7: 0, 8: 1}]
    # a query that forgot lets go of its instance, matched afresh
    lost = torch.tensor([[True, False, False]])
    assert _owners([a, b], [[7], [7]], [None, lost]) == [{7: 0}, {7: 1}]
    # an unknown identity is matched in each frame on its own
    assert _owners([a, b], [[-1], [-1]]) == [{-1: 0}, {-1: 1}]


@pytest.mark.parametrize("boxes", [False, True])
def test_the_targets_of_a_clip_follow_its_objects(data, boxes):
    video = {**STILL, "frames": 4, "pan": 0.15, "zoom": 1.15, "rotate": 0.0 if boxes else 5.0}
    ds = CocoClips(*data, imgsz=112, boxes=boxes, seed=3, augment=False, video=video)
    moved = 0
    for clip in (ds[i] for i in range(len(ds))):
        assert len(clip) == 4
        for img, shapes, classes, _, _, ids in clip:
            assert len(shapes) == len(classes) == len(ids) and classes.tolist() == ids.tolist()  # one instance a class here
            for s, c in zip(shapes, classes.tolist()):
                own = (img[c] > 0.7) & (img[1 - c] < 0.45)  # the pixels of its colour
                if boxes:
                    x0, y0, x1, y1 = (box_cxcywh_to_xyxy(s) * 112).round().long().tolist()
                    s = torch.zeros(112, 112)
                    s[y0:y1, x0:x1] = 1
                assert ((s > 0.5) & own).sum() / ((s > 0.5) | own).sum() > 0.8
        moved += not torch.equal(clip[0][0], clip[-1][0])
    assert moved == len(ds)


@pytest.mark.parametrize("boxes", [False, True])
def test_a_camera_that_inspects_goes_up_to_an_object(data, boxes):
    video = {**STILL, "frames": 5, "closeup_prob": 1.0, "closeup_zoom": 4.0}
    ds = CocoClips(*data, imgsz=112, boxes=boxes, seed=1, augment=False, video=video)
    nearest = []
    for clip in (ds[i] for i in range(len(ds))):
        sizes = {}
        for img, shapes, classes, _, _, ids in clip:
            assert classes.tolist() == ids.tolist()
            for s, c in zip(shapes, classes.tolist()):
                own = (img[c] > 0.7) & (img[1 - c] < 0.45)
                if boxes:
                    x0, y0, x1, y1 = (box_cxcywh_to_xyxy(s) * 112).round().long().tolist()
                    s = torch.zeros(112, 112)
                    s[y0:y1, x0:x1] = 1
                assert ((s > 0.5) & own).sum() / ((s > 0.5) | own).sum() > 0.8
                sizes.setdefault(c, []).append(float((s > 0.5).float().mean()))
        nearest.append(max(max(v) / min(v) for v in sizes.values()))
    assert min(nearest) > 1.5  # some object of each clip is seen from afar and from near
    with pytest.raises(ValueError, match="closeup_zoom"):
        VideoConfig(closeup_zoom=1.0)


def test_clips_with_a_seed_are_the_same_each_time(data):
    ds = CocoClips(*data, imgsz=112, seed=0, limit=2, video={"paste_prob": 1.0, "occlude_prob": 1.0})
    assert len(ds) == 2
    a, b = ds[1], ds[1]
    assert all(torch.equal(p[0], q[0]) and torch.equal(p[1], q[1]) for p, q in zip(a, b))
    assert max(int(f[5].max()) for i in range(2) for f in ds[i] if len(f[5])) > 1  # what was pasted has an identity too
    with pytest.raises((ValueError, TypeError)):
        VideoConfig(frames=0)


@pytest.mark.parametrize("propagate", [True, "found"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_checkpoint_keeps_the_memory(family, propagate, tmp_path):
    m = _remember(_model(family, propagate=propagate))
    save_checkpoint(wrap_checkpoint(m.state_dict(), size="s", nc=2, imgsz=112, names=["a", "b"], propagate=propagate,
                                    task=family, loss_weights=m.loss_weights,
                                    box_maps=family == "detect" or None), tmp_path / "v.pt")
    EoMT(str(tmp_path / "v.pt"), device="cpu").save(tmp_path / "again.pt")
    again = EoMT(str(tmp_path / "again.pt"), device="cpu").model
    assert again.propagate == propagate and torch.equal(again.eomt.propagate.weight, m.eomt.propagate.weight)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_tracker_gives_a_frame_what_predict_gives_a_photo(family, data):
    frames = [Image.open(p).convert("RGB") for p in sorted(data[0].iterdir())]
    m = _model(family).eval()  # a memory at 0
    kw = {"conf_thres": 0.0, "max_det": 5}
    results = list(track(m, frames, verbose=False, same_iou=1, window=1, **kw))  # untrained: its finds are all alike
    for t, (r, f) in enumerate(zip(results, frames)):
        p = predict_image(m, f, device="cpu", imgsz=112, **kw)
        assert r["frame"] == t and torch.equal(r["classes"], p["classes"]) and torch.allclose(r["scores"], p["scores"], atol=1e-4)
        assert len(r["track_ids"]) == len(r["classes"]) == len(set(r["track_ids"].tolist()))
    if family == "instance":  # the attributes: the frame's, or the object's
        m = _model(family, aux_heads=[AuxHeadSpec("side", 2, {0: "l", 1: "r"})]).eval()
        x = [frames[0], frames[1]]
        own, all_ = (list(track(m, x, verbose=False, same_iou=1, window=1, average=v, **kw)) for v in (False, True))
        assert torch.equal(own[1]["aux"]["side"]["probs"], predict_image(m, x[1], device="cpu", imgsz=112, **kw)["aux"]["side"]["probs"])
        assert torch.allclose(own[0]["aux"]["side"]["probs"], all_[0]["aux"]["side"]["probs"], atol=1e-3)
        assert torch.equal(all_[1]["aux"]["side"]["ids"], all_[1]["aux"]["side"]["probs"].argmax(-1))
    with pytest.raises(ValueError, match="same_iou"):
        Tracker(m, same_iou=0)


def _mask(x0, y0, x1, y1):
    m = torch.zeros(20, 20, dtype=torch.bool)
    m[y0:y1, x0:x1] = True
    return m


def test_an_object_is_known_by_its_embedding():
    here, there = _mask(1, 1, 8, 8), _mask(11, 11, 18, 18)
    a, b = torch.tensor([1.0, 0, 0]), torch.tensor([0, 1.0, 0])
    objects = _Objects()
    assert objects.take([4, 1], [0, 0], torch.stack([here, there]), torch.stack([a, b])) == ([0, 1], [0, 1])
    objects.take([], [], torch.zeros(0, 20, 20, dtype=torch.bool), torch.zeros(0, 3))  # both are hidden
    # they come back at other queries and in other places: who each is, its embedding says
    assert objects.take([9, 7], [0, 0], torch.stack([here, there]), torch.stack([b, a]))[1] == [1, 0]
    assert objects.take([9, 7], [0, 1], torch.stack([here, there]), torch.stack([b, a]))[1] == [1, 2]  # a class of its own
    assert objects.take([5], [0], here[None], torch.tensor([[0, 0, 1.0]]))[1] == [3]  # like none of them
    lately = _Objects(max_gap=1)
    for _ in range(2):
        assert lately.take([4], [0], here[None], a[None])[1] == [0]
    lately.take([], [], torch.zeros(0, 20, 20, dtype=torch.bool), torch.zeros(0, 3))
    assert lately.take([4], [0], here[None], a[None])[1] == [1]  # away for longer than max_gap


def test_the_attributes_and_the_place_tell_alike_objects_apart():
    here, there = _mask(1, 1, 8, 8), _mask(11, 11, 18, 18)
    same = torch.ones(2, 3)
    left, right = torch.tensor([0.9, 0.1]), torch.tensor([0.1, 0.9])
    by_attr = _Objects()
    by_attr.take([0, 1], [0, 0], torch.stack([here, there]), same, attrs={"side": torch.stack([left, right])})
    assert by_attr.take([0, 1], [0, 0], torch.stack([here, there]), same, attrs={"side": torch.stack([right, left])})[1] == [1, 0]
    by_place = _Objects()
    by_place.take([0, 1], [0, 0], torch.stack([here, there]), same, attrs={"side": torch.zeros(2, 2)})  # not of its class
    assert by_place.take([0, 1], [0, 0], torch.stack([there, here]), same, attrs={"side": torch.zeros(2, 2)})[1] == [1, 0]


def test_the_attributes_of_an_object_are_those_of_all_its_frames():
    here, mark = _mask(1, 1, 8, 8)[None], torch.ones(1, 3)
    objects = _Objects()
    for p in ([0.95, 0.05], [0.45, 0.55], [0.4, 0.6]):  # sure at first, then it cannot tell
        who = objects.take([0], [0], here, mark, attrs={"side": torch.tensor([p]), "other": torch.zeros(1, 4)})[1]
    side = objects.attributes(who, "side", 2)
    assert side.argmax() == 0 and side.sum() == pytest.approx(1)
    want = np.exp(np.log(np.array([[0.95, 0.05], [0.45, 0.55], [0.4, 0.6]]) + 1e-4).mean(0))
    assert side[0] == pytest.approx(want / want.sum())
    assert not objects.attributes(who, "other", 4).any()  # it has none


def test_of_two_queries_on_the_same_object_the_newer_lets_go():
    one, two = _mask(2, 2, 12, 12), _mask(13, 13, 18, 18)
    a, b = torch.tensor([1.0, 0, 0]), torch.tensor([0, 1.0, 0])
    objects, memory = _Objects(), torch.ones(1, 6, 4)
    objects.take([4, 1], [0, 0], torch.stack([one, two]), torch.stack([a, b]), memory)
    # query 2 finds what query 4 holds, with a better score: query 4 stays, and query 2 forgets
    keep, who = objects.take([2, 4, 1], [0, 0, 0], torch.stack([one, one, two]), torch.stack([a, a, b]), memory)
    assert (keep, who) == ([1, 2], [0, 1])
    assert objects.memory[0].any(-1).tolist() == [True, True, False, True, True, True] and memory.all()
    assert objects.take([2, 4], [1, 0], torch.stack([one, one]), torch.stack([a, a]), memory) == ([0, 1], [2, 0])  # of two classes
    both = _Objects(same_iou=1.0)
    assert both.take([2, 4], [0, 0], torch.stack([one, one]), torch.stack([a, b]), memory) == ([0, 1], [0, 1])


@pytest.mark.parametrize("boxes", [False, True])
def test_one_object_in_a_place(boxes):
    """The finds that lie on each other are one object, whatever class each says; its class is what they say together."""
    def shapes(*xyxy):
        return torch.tensor(xyxy, dtype=torch.float32) if boxes else torch.stack([_mask(*b) for b in xyxy])

    one, near, inside, far = (1, 1, 11, 11), (2, 1, 12, 11), (3, 3, 8, 11), (13, 13, 19, 19)
    like, other = torch.tensor([1.0, 0, 0]), torch.tensor([0, 1.0, 0])

    def take(o, finds, attrs=None):
        """``finds``: a place, a class and a score each, the best first."""
        return o.take(list(range(len(finds))), [c for _, c, _ in finds], shapes(*(b for b, *_ in finds)), torch.stack([like] * len(finds)),
                      attrs=attrs, scores=[s for *_, s in finds], sure=0.5)

    o = _Objects(window=8, same_iou=0.5, one_place=True)
    assert take(o, [(one, 0, 0.9), (near, 1, 0.8)]) == ([0], [0]) and o.objects[0].votes == {0: 0.9, 1: 0.8}
    assert take(o, [(near, 1, 0.6)])[1] == [0] and o.objects[0].cls == 1  # 1.4 to 0.9
    assert take(o, [(one, 2, 0.6)])[1] == [0] and o.objects[0].cls == 1  # one it had never said, in its place
    assert take(o, [(far, 3, 0.6)])[1] == [1]  # as much like it, but it is elsewhere and says what it never did
    # a part of another one: of its class and attributes only
    side = {"side": torch.tensor([[0.9, 0.1], [0.8, 0.2]])}
    assert take(_Objects(same_iou=0.5, one_place=True), [(one, 0, 0.9), (inside, 0, 0.8)], side) == ([0], [0])
    assert take(_Objects(same_iou=0.5, one_place=True), [(one, 0, 0.9), (inside, 1, 0.8)], side)[1] == [0, 1]
    side["side"] = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    assert take(_Objects(same_iou=0.5, one_place=True), [(one, 0, 0.9), (inside, 0, 0.8)], side)[1] == [0, 1]
    # without it, two classes are two objects, now and in the next frame
    o = _Objects(window=8, same_iou=0.5)
    assert take(o, [(one, 0, 0.9), (near, 1, 0.8)])[1] == [0, 1] and take(o, [(one, 2, 0.6)])[1] == [2]
    assert take(_Objects(same_iou=1.0, one_place=True), [(one, 0, 0.9), (one, 0, 0.8)])[1] == [0, 1]
    # with a memory, the query that has held it stays, and the other one forgets
    o, memory = _Objects(same_iou=0.5, one_place=True), torch.ones(1, 3, 4)
    o.take([2], [0], shapes(one), like[None], memory)
    assert o.take([1, 2], [1, 0], shapes(one, near), torch.stack([other, like]), memory) == ([1], [0])
    assert o.memory[0].any(-1).tolist() == [True, False, True]


@pytest.mark.parametrize("boxes", [False, True])
def test_objects_that_keep_to_one_place_are_one(boxes):
    """A mark found as two that lie on each other by 0.4 (an IoU that does not make them one in a frame), while the picture
    moves: 4 frames after the first they are one, the first; and one found elsewhere stays another."""
    def shapes(*places):
        if boxes:
            return torch.tensor(places, dtype=torch.float32)
        m = torch.zeros(len(places), 120, 160, dtype=torch.bool)
        for k, (x0, y0, x1, y1) in enumerate(places):
            m[k, y0:y1, x0:x1] = True
        return m

    pictures = [gray_of(_scene(4 * k)) for k in range(14)]
    embed = torch.eye(8)

    def frame(o, k, finds, side=None, moves=True):
        """``finds``: a name (its embedding), a place in the first picture and a class each."""
        at = [(x0 + 4 * k, y0, x1 + 4 * k, y1) for _, (x0, y0, x1, y1), _ in finds]
        motion = _Motion(pictures[k - 1][0], *pictures[k]) if k and moves else None
        attrs = {"side": torch.tensor(side)} if side else None
        out = o.take(list(range(len(finds))), [c for *_, c in finds], shapes(*at) if at else shapes((0, 0, 0, 0))[:0],
                     embed[[e for e, *_ in finds]], attrs=attrs, scores=[0.9 - 0.05 * n for n in range(len(finds))], sure=0.5, motion=motion)
        return (*out, o.show(out[1], 0.5)[1])

    new = lambda: _Objects(window=4, same_iou=0.5, one_place=True)  # noqa: E731
    left, right, far = (0, (20, 30, 60, 60), 0), (1, (37, 30, 77, 60), 0), (2, (30, 70, 60, 100), 0)
    o = new()
    seen = [frame(o, k, [left, right, far]) for k in range(6)]
    assert [n for *_, n in seen] == [[0, 1, 2]] * 4 + [[0, 2]] * 2 and seen[4][0] == [0, 2]  # of the two, the best
    assert len(o.shown) == 2 and o.objects[o.shown[0]].had == [1] and o.numbers == 3
    one = o.objects[o.shown[0]]
    assert (one.first, one.last, one.shown, one.votes) == (0, 5, 6, {0: pytest.approx(0.9 * 6 + 0.85 * 5)})
    assert one.scores == pytest.approx([0.9] * 4)
    # each half is still known as it
    assert frame(o, 6, [right])[2] == [0] and frame(o, 7, [left])[2] == [0] and frame(o, 8, [far])[2] == [2]
    # not for long enough, or without the motion, or if they say another thing and lie on each other by less than same_iou
    o = new()
    assert [frame(o, k, [left, right])[2] for k in range(4)][-1] == [0, 1]
    for more in (dict(moves=False), dict(side=[[0.9, 0.1], [0.1, 0.9]])):
        o = new()
        assert [frame(o, k, [left, right], **more)[2] for k in range(6)] == [[0, 1]] * 6
    o = new()
    assert [frame(o, k, [left, (1, right[1], 1)])[2] for k in range(6)] == [[0, 1]] * 6
    # what is not found keeps its place in the picture until it leaves it, and one that comes to it under another name is it
    o = new()
    frame(o, 0, [left])
    for k in range(1, 3):
        frame(o, k, [])
    assert [frame(o, k, [(5, left[1], 0)])[2] for k in range(3, 8)] == [[1]] * 3 + [[0]] * 2 and o.objects[o.shown[0]].had == [1]
    o = new()
    frame(o, 0, [(0, (110, 30, 150, 60), 0)])
    assert o.objects[0].place is not None
    for k in range(1, 14):
        frame(o, k, [])
    assert o.objects[0].place is None


@pytest.mark.parametrize("boxes", [False, True])
def test_what_was_said_of_a_place_goes_with_it(boxes):
    """A mark seen from afar, and then, twice as near, another find of that place, which says another class and another side."""
    def take(o, finds, motion=None):
        """``finds``: a place, a class, the probability of the first side, a score and a name (its embedding) each."""
        at = torch.tensor([b for b, *_ in finds], dtype=torch.float32)
        at = at if boxes else torch.cat([_marks(b, False)["masks"] for b, *_ in finds])
        side = torch.tensor([[p, 1 - p] for _, _, p, *_ in finds])
        return o.take(list(range(len(finds))), [c for _, c, *_ in finds], at, torch.eye(8)[[e for *_, e in finds]], None,
                      {"side": side, "type": side}, [s for *_, s, _ in finds], 0.5, motion, (120, 160))

    def twice(sure):  # the picture is now the middle of what it was
        y, x = torch.meshgrid(torch.linspace(-0.5, 0.5, 60), torch.linspace(-0.5, 0.5, 80), indexing="ij")
        return SimpleNamespace(sure=np.full((60, 80), sure), came=lambda device: torch.stack((x, y, torch.full_like(x, sure))))

    afar, near, beside = ((70, 50, 90, 70), 1, 0.9, 0.6, 0), ((60, 40, 100, 80), 0, 0.1, 0.9, 1), ((0, 0, 20, 20), 0, 0.1, 0.9, 2)
    o = _Objects(places=("class", "side"))
    assert take(o, [afar])[1] == [0] and take(o, [near, beside], twice(1.0))[1] == [1, 2]
    _, a, b = o.objects
    assert (a.cls, a.kind, b.cls, b.kind) == (0, 1, 0, 0)
    assert a.there == {1: pytest.approx(0.9 * 28.8 / 39.6, abs=0.03), 0: pytest.approx(0.9 * 10.8 / 39.6, abs=0.03)}  # score / share of the picture
    assert a.attribute("side", 2).argmax() == 0 and a.attribute("side", 2, own=True).argmax() == 1 and b.attribute("side", 2).argmax() == 1
    assert a.attribute("type", 2).argmax() == 1  # not of the place: its own
    # another picture, and by default: each is what its own finds say
    for o, sure in ((_Objects(places=("class", "side")), 0.0), (_Objects(), 1.0)):
        take(o, [afar])
        take(o, [near], twice(sure))
        assert o.objects[1].kind == 0 and o.objects[1].attribute("side", 2).argmax() == 1
    o = _Objects(places=("side",))
    take(o, [afar])
    take(o, [near], twice(1.0))
    assert o.objects[1].kind == 0 and o.objects[1].attribute("side", 2).argmax() == 0
    assert o.take([], [], torch.zeros(0, 4) if boxes else torch.zeros(0, 120, 160, dtype=torch.bool), torch.zeros(0, 8), None,
                  {"side": torch.zeros(0, 2)}, [], 0.5, twice(1.0), (120, 160)) == ([], [])


@pytest.mark.parametrize("family", FAMILIES)
def test_a_tracker_by_place(family):
    """What is found, shown and numbered is the same; the class and the attribute are of the place."""
    m = _model(family, propagate=False, aux_heads=[AuxHeadSpec("side", 2, {0: "l", 1: "r"})])
    frames, kw = [_scene(4 * k) for k in range(5)], dict(conf_thres=0.05, max_det=6, window=4)
    plain, there = Tracker(m, **kw), Tracker(m, **kw, by_place=["class", "side"])
    a, b = [plain(f) for f in frames], [there(f) for f in frames]
    assert sum(len(r["track_ids"]) for r in a) > 0
    for x, y in zip(a, b):
        for key in ("track_ids", "scores", "boxes" if family == "detect" else "masks"):
            assert torch.equal(x[key], y[key])
        assert torch.equal(y["aux"]["side"]["ids"], y["aux"]["side"]["probs"].argmax(-1))
    said = there._objects
    assert said._said.shape[0] == 2 + len(said._words) and all(o.there and "side" in o.around for o in said.objects if o.seen)
    assert {r["track_id"]: r["class"] for r in there.inventory()} == {o.number: o.kind for o in (said.objects[i] for i in said.shown)}
    there.reset()
    assert there._objects._said is None
    for wrong in ("class", ["color"]):
        with pytest.raises(ValueError, match="by_place"):
            Tracker(m, by_place=wrong)


@pytest.mark.parametrize("way", ["plain", "steady", "whole", "on"])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_tracker_says_which_objects_turned_out_to_be_one(family, way, monkeypatch):
    """Two finds that lie on each other by 0.4 in a picture that moves: two numbers for four frames and then one."""
    boxes = family == "detect"

    def look(self, frame, picture=None):
        k = self._objects.frame
        now = gray_of(_scene(4 * k))
        finds = [_marks((x + 4 * k, 30, x + 40 + 4 * k, 60), boxes) for x in (20, 37)]
        r = {n: torch.cat([f[n] for f in finds]) for n in finds[0] if torch.is_tensor(finds[0][n])} | {"num_detections": 2, "aux": {}}
        r["query_idx"], r["scores"] = torch.tensor([3, 4]), torch.tensor([0.9, 0.8])
        motion = _Motion(gray_of(_scene(4 * k - 4))[0], *now) if k else None
        return r, *self._objects.take([3, 4], [0, 0], r["boxes" if boxes else "masks"], torch.eye(4)[:2], None, {}, [0.9, 0.8], 0.5, motion)

    monkeypatch.setattr(Tracker, "_look", look)
    model = _model(family, propagate=False, names={0: "a", 1: "b"})
    kw = dict(conf_thres=0.5, window=4, one_place=True)
    t = Tracker(model, **kw, steady=way == "steady", on=Tracker(model, **kw) if way == "on" else None)
    frames = [_scene(4 * k) for k in range(7)]
    out = list(t.whole(frames)) if way == "whole" else [t(f) for f in frames]
    assert [r["track_ids"].tolist() for r in out] == ([[0]] * 7 if way == "whole" else [[0, 1]] * 4 + [[0]] * 3)
    assert t.objects == 1
    row, = t.inventory()
    assert (row["track_id"], row["shown"], row["first"], row["last"]) == (0, 7, 0, 6) and row["joined"] == ([] if way == "whole" else [1])
    if way == "on":
        assert row["on"]["track_id"] == 0 and out[-1]["on"][0]["track_id"] == 0
    if way == "steady":  # and it is still one on a frame that nobody looks at
        assert t(_scene(28), look=False)["track_ids"].tolist() == [0]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_class_and_the_attributes_of_a_result_are_the_objects(family, monkeypatch):
    spec = AuxHeadSpec("side", 2, {0: "l", 1: "r"}, applies_to=frozenset({0}))  # an attribute of class 0 alone
    m = _model(family, propagate=False, names={0: "a", 1: "b"}, aux_heads=[spec])
    said = iter([(0, 0.9), (1, 0.6), (1, 0.8)])

    def look(self, frame, picture=None):
        c, score = next(said)
        side = torch.tensor([[0.9, 0.1]]) if c == 0 else torch.zeros(1, 2)
        r = {**_marks((40, 30, 80, 60), family == "detect", True), "classes": torch.tensor([c]), "scores": torch.tensor([score]),
             "aux": {"side": {"ids": torch.tensor([0 if c == 0 else -1]), "probs": side}}}
        return r, *self._objects.take([0], [c], r["boxes" if family == "detect" else "masks"], torch.eye(4)[:1], None, {"side": side}, [score], 0.5)

    monkeypatch.setattr(Tracker, "_look", look)
    t = Tracker(m, conf_thres=0.5, one_place=True)
    out = [t(np.zeros((90, 160, 3), np.uint8)) for _ in range(3)]
    assert [r["track_ids"].tolist() for r in out] == [[0]] * 3
    assert [r["classes"].tolist() for r in out] == [[0], [0], [1]]  # 0.9 to 0.6, and then 0.9 to 1.4
    assert [r["aux"]["side"]["ids"].tolist() for r in out] == [[0], [0], [-1]] and not out[2]["aux"]["side"]["probs"].any()
    row, = t.inventory()
    assert (row["name"], row["aux"]) == ("b", {})


def test_an_object_is_shown_by_what_its_frames_say_together():
    here, mark = _mask(1, 1, 8, 8)[None], torch.ones(1, 3)
    objects = _Objects(window=4)

    def frame(score):
        """What a frame with a find of this score (None: with none) shows, at 0.5."""
        found = [] if score is None else [0]
        n = len(found)
        _, who = objects.take(found, found, here[:n], mark[:n], scores=[score] * n, sure=0.5)
        return objects.show(who, 0.5)

    assert frame(0.6) == ([], [], [])  # one frame that was not sure: 0.6 / 1.5
    assert frame(0.9) == ([0], [0], [pytest.approx(1.5 / 2.5)])
    assert frame(0.3) == ([0], [0], [pytest.approx(1.8 / 3.5)])  # a dip does not hide it
    assert frame(None) == ([], [], [])
    assert frame(0.9)[2] == [pytest.approx((0.9 + 0.3 + 0 + 0.9) / 4)]  # the frame that missed it counts, and the first is out
    for _ in range(50):
        frame(None)
    assert frame(0.9)[2] == [pytest.approx((0.3 + 0 + 0.9 + 0.9) / 4)]  # it had left: what did not see it then says nothing
    o = objects.objects[0]
    assert (o.number, o.first, o.shown, o.best[0]) == (0, 1, 4, 0.9) and len(objects.objects) == 1
    assert o.score(4) == pytest.approx(2.1 / 4) and o.score(4, whole=True) == pytest.approx((0.6 + 0.9 + 0.3 + 0 + 0.9 + 0.9) / 6)
    # what was never shown is forgotten, and so is the place of what left long ago; not who that was
    objects.take([1], [1], here, mark, scores=[0.2], sure=0.5)
    for _ in range(40):
        frame(None)
    assert objects._known == [0] and objects.objects[0].shape is None and frame(0.9)[1] == [0]
    objects = _Objects(window=4)
    assert frame(0.8) == ([0], [0], [pytest.approx(0.8 / 1.5)])  # one that was sure is enough
    # a find of a low score takes what the others leave
    one, two = _mask(2, 2, 8, 8), _mask(12, 12, 18, 18)
    a = torch.tensor([[1.0, 0, 0], [1.0, 0, 0]])
    objects = _Objects(window=4)
    objects.take([0], [0], one[None], a[:1], scores=[0.9], sure=0.5)
    assert objects.take([1, 2], [0, 0], torch.stack([two, one]), a, scores=[0.8, 0.2], sure=0.5)[1] == [0, 1]


def test_the_inventory_of_a_video():
    m = _model(aux_heads=[AuxHeadSpec("side", 2, {0: "l", 1: "r"})], propagate=False, names={0: "a", 1: "b"})
    t = Tracker(m, conf_thres=1e-4, max_det=5, window=3)
    x = Image.new("RGB", (80, 60))
    shown = [t(x) for _ in range(4)]
    rows = t.inventory()
    assert len(rows) == t.objects > 0 and [r["track_id"] for r in rows] == list(range(len(rows)))
    for r in rows:
        there = [k for k, f in enumerate(shown) if r["track_id"] in f["track_ids"].tolist()]
        assert (r["shown"], r["first"], r["last"]) == (len(there), there[0], 3) and 0 < r["score"] <= 1 and r["best"] in range(4)
        assert r["name"] == "ab"[r["class"]] and r["aux"]["side"][0] in "lr"
    video = track(m, [x] * 4, conf_thres=1e-4, max_det=5, window=3, verbose=False)
    assert video.inventory() == [] and [r["track_ids"].tolist() for r in video] == [r["track_ids"].tolist() for r in shown]
    assert video.inventory() == rows
    with pytest.raises(ValueError, match="window"):
        Tracker(m, window=0)


def test_a_video_that_is_over_is_judged_by_all_its_frames():
    here, there, mark = _mask(1, 1, 8, 8)[None], _mask(10, 10, 18, 18)[None], torch.eye(3)
    objects = _Objects(window=4)
    who = [objects.take([0], [0], here, mark[:1], scores=[x], sure=0.5)[1] for x in (0.4, 0.9, 0.9)]
    who += [objects.take([1], [0], there, mark[1:2], scores=[x], sure=0.5)[1] for x in (0.8, 0.3, 0.2)]
    objects.settle(who, 0.5)  # the second one was shown at 0.8, and the video says it was nothing
    assert [(o.number, o.first, o.last, o.shown) for o in objects.objects] == [(0, 0, 2, 3), (None, -1, 5, 0)]
    # the results: the same objects, scores and attributes in every frame, and the masks as they were
    m = _model(aux_heads=[AuxHeadSpec("side", 2, {0: "l", 1: "r"})], propagate=False)
    x, kw = Image.new("RGB", (80, 60)), dict(conf_thres=1e-4, max_det=5, window=3, verbose=False)
    one, all_ = track(m, [x] * 4, **kw), track(m, [x] * 4, whole=True, **kw)
    a, b = list(one), list(all_)
    assert len(b) == 4 and len(b[0]["scores"]) == len(b[3]["scores"]) == len(all_.inventory()) > 0
    for k, r in enumerate(b):
        assert r["frame"] == k and torch.equal(r["scores"], b[0]["scores"]) and r["track_ids"].tolist() == b[0]["track_ids"].tolist()
        assert torch.equal(r["aux"]["side"]["probs"], b[0]["aux"]["side"]["probs"]) and r["masks"].dtype == torch.bool
        now = {i: k for k, i in enumerate(a[3]["track_ids"].tolist())}
        assert any(torch.equal(r["masks"][0], a[3]["masks"][j]) for j in now.values())
    assert [i["first"] for i in all_.inventory()] == [0] * len(b[0]["scores"]) and {i["shown"] for i in all_.inventory()} == {4}
    with pytest.raises(ValueError, match="twice"):
        track(m, iter([x]), whole=True, plot=True)
    boxes = list(track(_model("detect", propagate=False), [x] * 2, whole=True, **kw))
    assert "masks" not in boxes[0] and boxes[0]["boxes"].shape == boxes[1]["boxes"].shape


@pytest.mark.parametrize("remembers", (True, False))
def test_a_reset_forgets_and_a_model_of_photos_is_followed_too(remembers):
    x = Image.new("RGB", (80, 60))
    m = _remember(_model()) if remembers else _model(propagate=False)
    t = Tracker(m, conf_thres=0.0, max_det=5, window=1)
    first, second = t(x), t(x)
    assert torch.allclose(first["scores"], second["scores"]) != remembers
    assert t.frame == 2 and t.objects >= len(first["track_ids"])
    t(Image.new("RGB", (60, 90)))  # of another size
    if not remembers:
        assert torch.equal(first["track_ids"], second["track_ids"])  # the same photo: the same objects
    t.reset()
    again = t(x)
    assert torch.equal(first["scores"], again["scores"]) and again["track_ids"].tolist() == first["track_ids"].tolist() and again["frame"] == 0


def test_a_result_counts_what_it_shows():
    """With a window a tracker also finds what it does not show yet: ``num_detections`` is of what it shows."""
    x, m = Image.new("RGB", (80, 60)), _model(propagate=False)
    scores = Tracker(m, conf_thres=0.0, window=1, same_iou=1)(x)["scores"]
    r = Tracker(m, conf_thres=float(scores.median()), same_iou=1)(x)
    assert r["num_detections"] == len(r["scores"]) == len(r["track_ids"]) < len(scores)


def test_a_model_remembers_where_no_frames_are_averaged_and_its_engines_take_the_rest():
    x, calls = Image.new("RGB", (80, 60)), []
    m = _remember(_model())
    m.forward = lambda *args, **kw: calls.append(1) or type(m).forward(m, *args, **kw)  # as install() does: engines of photos
    for kw, engines in (({}, 1), ({"window": 1}, 0), ({"memory": True}, 0), ({"window": 1, "memory": False}, 1)):
        calls.clear()
        t = Tracker(m, conf_thres=0.0, max_det=5, **kw)
        first, second = t(x), t(x)
        assert len(calls) == 2 * engines and t.remembers != engines
        assert t.window > 1 or torch.allclose(first["scores"], second["scores"]) == (engines == 1)
    for kw, engines in (({}, 1), ({"window": 1}, 1), ({"memory": True}, 0)):  # a video that is over
        calls.clear()
        list(track(m, [x] * 2, whole=True, conf_thres=0.0, max_det=5, verbose=False, **kw))
        assert len(calls) == 2 * engines
    with pytest.raises(ValueError, match="no memory"):
        Tracker(_model(propagate=False), memory=True)


def test_on_a_screen_an_object_goes_on_soon_and_off_late():
    """Scores under the threshold and then over it: the mean of 3 is clearly over it at once, and that of 8 not even later; then
    it stays while that of 8 is over 0.8 of the threshold."""
    said = [0.3] * 4 + [0.55] + [0.8] * 3 + [0.1] * 4
    out = {}
    for screen in (False, True):
        o, on, out[screen] = _Objects(window=8), set(), []
        for score in said:
            _, who = o.take([0], [0], _mask(0, 0, 10, 10)[None], torch.eye(4)[:1], None, {}, [score], 0.5)
            places, _, scores = o.show(who, 0.5, on if screen else None)
            on = {who[p] for p in places}
            out[screen].append(round(scores[0], 2) if scores else None)
    assert out[False] == [None] * 7 + [0.52] + [None] * 4
    assert out[True] == [None] * 6 + [0.72, 0.8, 0.57, 0.47, 0.44, 0.42]


def test_what_an_object_lies_on_is_voted_by_its_frames(monkeypatch, tmp_path):
    """A mark on a plate for three frames; the first takes the plate for one of the other side, and in the last a cover is in front."""
    specs = [AuxHeadSpec("side", 2, {0: "l", 1: "r"})]
    parts = _model(aux_heads=specs, propagate=False, names={0: "plate", 1: "cover"})
    marks = _model(propagate=False, names={0: "a", 1: "b"})

    def finds(shapes, classes, side=None):
        n = len(classes)
        r = {"scores": torch.full((n,), 0.9), "classes": torch.tensor(classes), "masks": torch.stack(shapes), "query_idx": torch.arange(n)}
        return {**r, "boxes": masks_to_boxes(r["masks"])} | ({} if side is None else {"aux": {"side": {
            "probs": torch.tensor(side), "ids": torch.tensor(side).argmax(-1)}}})

    plate, cover, mark, far = _mask(0, 0, 12, 12), _mask(12, 0, 18, 18), _mask(2, 2, 5, 5), _mask(0, 14, 4, 18)
    left, right = [0.99, 0.01], [0.3, 0.7]
    script = {id(parts): [finds([plate], [0], [right]), finds([plate], [0], [left]),
                          finds([cover | mark, plate & ~mark], [1, 0], [right, left])],
              id(marks): [finds([mark, far], [0, 1])] * 3}

    def look(self, frame, picture=None):
        r = script[id(self.model)][self._objects.frame]
        embed = torch.eye(4)[r["classes"]]
        return dict(r), *self._objects.take(r["query_idx"].tolist(), r["classes"].tolist(), r["masks"], embed, None,
                                            {n: v["probs"] for n, v in r.get("aux", {}).items()}, r["scores"].tolist(), 0.5)

    monkeypatch.setattr(Tracker, "_look", look)
    kw = dict(conf_thres=0.5, window=4)
    t = Tracker(marks, on=Tracker(parts, **kw), **kw)
    for whole in (False, True):
        t.reset()
        out = list(t.whole(range(3))) if whole else [t(k) for k in range(3)]
        said = [r["on"][0] for r in out]
        assert [(s["track_id"], s["name"], s["aux"]["side"][0]) for s in said] == [(0, "plate", "l" if whole or k else "r") for k in range(3)]
        assert [r["on"][1] for r in out] == [None] * 3 and [r["on"] and r["on"]["name"] for r in t.inventory()] == ["plate", None]
    share, size = _covered(torch.tensor([[0.0, 0, 4, 4]]), torch.tensor([[2.0, 0, 8, 8], [5.0, 5, 6, 6]]))
    assert share.tolist() == [[0.5, 0.0]] and size.tolist() == pytest.approx([1.0, 1 / 48])
    big = torch.zeros(1, 1300, 900, dtype=torch.bool)
    big[:, 3, 5] = True  # one pixel, on what covers it
    assert _covered(big, torch.ones_like(big))[0] == 1
    monkeypatch.undo()
    save_checkpoint(wrap_checkpoint(_model(propagate=False).state_dict(), size="s", nc=2, imgsz=112), tmp_path / "m.pt")
    m = EoMT(str(tmp_path / "m.pt"), device="cpu")
    r = next(m.track([Image.new("RGB", (80, 60))], on=m, conf_thres=0.0, max_det=3, verbose=False))
    assert len(r["on"]) == len(r["scores"]) and "on" in m.tracker(on=m.tracker(window=1))(Image.new("RGB", (80, 60)))


def _scene(dx=0, dy=0, seed=0):
    """A textured picture of 160 x 120 that has moved by ``(dx, dy)``, as an RGB array."""
    big = np.random.default_rng(seed).integers(0, 256, (24, 28, 3), dtype=np.uint8)
    big = np.asarray(Image.fromarray(big).resize((280, 240), Image.Resampling.BICUBIC))
    return big[60 - dy:180 - dy, 60 - dx:220 - dx].copy()


def _marks(shape, boxes, on=True, class_=0):
    """A result with one find or none: a mask that covers ``shape`` (xyxy), or that box."""
    m = torch.zeros(1, 120, 160, dtype=torch.bool)
    m[0, shape[1]:shape[3], shape[0]:shape[2]] = True
    r = {"num_detections": 1, "boxes": torch.tensor([shape], dtype=torch.float32), "scores": torch.tensor([0.9]),
         "classes": torch.tensor([class_]), "query_idx": torch.tensor([3]), "aux": {}}
    r = r if boxes else {**r, "masks": m}
    return r if on else {k: v[:0] if torch.is_tensor(v) else 0 if k == "num_detections" else v for k, v in r.items()}


@pytest.mark.parametrize("boxes", [False, True])
def test_what_is_shown_goes_with_the_picture(boxes):
    """A picture that moves 4 px a frame, and what is on it with it, without the model."""
    s = Steady()
    with pytest.raises(ValueError, match="has to be looked at"):
        s.now()
    def look(shape, **kw):
        r = _marks(shape, boxes)
        return s.mix(r, [7], shapes_of(r), **kw)

    s.see(_scene())
    first = look((40, 30, 80, 60))
    assert first["boxes"].tolist() == [[40, 30, 80, 60]] and first["carried"].tolist() == [False]
    for k in range(1, 6):
        s.see(_scene(4 * k, 2 * k))
        r = s.now()
        assert r["carried"].tolist() == [True] and r["scores"].tolist() == first["scores"].tolist()
        assert (r["boxes"] - torch.tensor([[40 + 4 * k, 30 + 2 * k, 80 + 4 * k, 60 + 2 * k]])).abs().max() <= 1.5, k
        assert boxes or r["masks"].shape == (1, 120, 160)
    # the next look: its shape is mixed with the one that came along; one that is elsewhere waits for a second look
    r = look((60, 40, 100, 78))
    was = r["boxes"]
    assert (was - torch.tensor([[60, 40, 100, 70]])).abs().max() <= 4 and r["carried"].tolist() == [False]
    assert (look((110, 80, 150, 110))["boxes"] - was).abs().max() <= 1
    assert (look((60, 40, 100, 70))["boxes"] - was).abs().max() <= 1  # it was nothing
    look((110, 80, 150, 110))
    assert (look((110, 80, 150, 110))["boxes"] - torch.tensor([[110, 80, 150, 110]])).abs().max() <= 1
    assert (look((100, 60, 160, 118))["boxes"] - torch.tensor([[110, 80, 150, 110]])).abs().max() <= 1  # nor is one three times as large
    # what a look says of a picture of before comes from there
    then = s.picture
    for k in range(6, 9):
        s.see(_scene(4 * k, 2 * k))
    look((10, 40, 50, 70), then=then)
    r = look((10, 40, 50, 70), then=then)
    assert (r["boxes"] - torch.tensor([[22, 46, 62, 76]])).abs().max() <= 1.5 and r["carried"].tolist() == [True]
    # another picture, or another size of it, lets go of it
    s.see(_scene(seed=5))
    assert s.now()["boxes"].shape == (0, 4) and len(s.now()["scores"]) == 0
    look((40, 30, 80, 60))
    then = s.picture
    s.see(_scene()[:100])
    assert len(s.now()["scores"]) == 0 and len(look((40, 30, 80, 60), then=then)["scores"]) == 0


def test_a_mask_of_a_large_frame_is_carried_on_a_smaller_one():
    """2400 x 1800, carried on 960 x 720: what comes back is what went in, by a pixel or two."""
    frame = np.asarray(Image.fromarray(_scene()).resize((2400, 1800)))
    m = torch.zeros(2, 1800, 2400, dtype=torch.bool)
    m[0, 300:900, 500:1400] = m[1, 1700:, 2000:] = True
    r = {"boxes": torch.zeros(2, 4), "masks": m, "scores": torch.ones(2), "classes": torch.zeros(2), "query_idx": torch.arange(2)}
    s = Steady()
    s.see(frame)
    out = s.mix(r, [0, 1], shapes_of(r))
    assert ((out["masks"] & m).sum((1, 2)) / (out["masks"] | m).sum((1, 2)) > 0.99).all()
    assert (out["boxes"] - torch.tensor([[500, 300, 1400, 900], [2000, 1700, 2400, 1800]])).abs().max() <= 2


@pytest.mark.parametrize("boxes", [False, True])
def test_what_a_frame_misses_stays_on_while_its_scores_say_so(boxes, monkeypatch):
    """Seen four times at 0.9 and then never again: with a window of 4 its mean is 0.67 with one 0, 0.45 with two and 0.22 with
    three, and what is on stays down to 0.4 (0.8 of the threshold)."""
    model = _model("detect" if boxes else "instance", propagate=False, names={0: "a", 1: "b"})
    there = [True] * 4 + [False] * 3

    def look(self, frame, picture=None):
        k = self._objects.frame
        r = _marks((40 + 4 * k, 30, 80 + 4 * k, 60), boxes, there[k])
        return r, *self._objects.take(r["query_idx"].tolist(), r["classes"].tolist(), r["boxes" if boxes else "masks"],
                                      torch.eye(4)[r["classes"]], None, {}, r["scores"].tolist(), 0.5)

    monkeypatch.setattr(Tracker, "_look", look)
    shown = {}
    for steady in (False, True):
        t = Tracker(model, conf_thres=0.5, window=4, steady=steady)
        for _ in range(2):  # and the same after a reset
            t.reset()
            out = [t(_scene(4 * k)) for k in range(7)]
            shown[steady] = [r["num_detections"] for r in out]
    assert shown == {False: [1, 1, 1, 1, 0, 0, 0], True: [1, 1, 1, 1, 1, 1, 0]}
    kept = out[4]
    assert kept["carried"].tolist() == [True] and kept["track_ids"].tolist() == [0] and kept["frame"] == 4
    assert kept["scores"].tolist() == pytest.approx([0.675]) and (kept["boxes"] - torch.tensor([[56, 30, 96, 60]])).abs().max() <= 1.5
    # two looks and what is between them: the frames count, the model does not run
    t.reset()
    out = [t(_scene(2 * k), look=k % 2 == 0) for k in range(6)]
    assert [r["frame"] for r in out] == list(range(6)) and t.frame == 6 and t._objects.frame == 3
    assert [r["carried"].tolist() for r in out] == [[False], [True]] * 3
    assert t.inventory()[0]["last"] == 4 and (out[5]["boxes"][0, 0] - 50).abs() <= 1.5


@pytest.mark.parametrize("boxes", [False, True])
def test_live_no_frame_waits_for_the_model(boxes, monkeypatch):
    """A look that lasts for three frames: each frame comes back at once with what the last one that ended said, where it is
    now, and one that came to an error says so at the next frame."""
    model, go, said = _model("detect" if boxes else "instance", propagate=False), threading.Semaphore(0), []

    def look(self, frame, picture=None):
        at = next(k for k in range(8) if (frame == _scene(4 * k)).all())  # none is half another
        if at:
            assert go.acquire(timeout=20)
        if at == 7:
            raise RuntimeError("no more")
        said.append(at)
        r = _marks((40 + 4 * at, 30, 80 + 4 * at, 60), boxes)
        return r, *self._objects.take([3], [0], r["boxes" if boxes else "masks"], torch.eye(4)[:1], None, {}, [0.9], 0.5)

    monkeypatch.setattr(Tracker, "_look", look)
    t = Tracker(model, conf_thres=0.5, live=1e6)
    camera, out = np.empty((120, 160, 3), np.uint8), []
    for k in range(8):
        camera[:] = _scene(4 * k)  # a camera that writes over its last frame
        if k in (4, 7):  # the look at the frame 1 ends now, and that at the frame 4
            go.release()
            t._wait()
        out.append(t(camera))
    assert said == [0, 1, 4] and [r["looked"] for r in out] == [0, 0, 0, 0, 1, 1, 1, 4] and [r["frame"] for r in out] == list(range(8))
    for k, r in enumerate(out):
        assert (r["boxes"] - torch.tensor([[40 + 4 * k, 30, 80 + 4 * k, 60]])).abs().max() <= 2, k
        assert r["track_ids"].tolist() == [0] and r["carried"].tolist() == [k > 0]
    go.release()
    t._wait()
    with pytest.raises(RuntimeError, match="no more"):
        t(camera)
    t.reset()
    assert t(_scene())["looked"] == 0 and t.objects == 1 and t.inventory()[0]["shown"] == 1
    assert t(_scene(), look=False)["looked"] == 0 and t._job is None  # not this one
    for bad in (0, True):
        with pytest.raises(ValueError, match=f"live={bad}"):
            Tracker(model, live=bad)


def test_context_averages_a_patch_with_where_it_was():
    """A picture that moves by one patch: each patch is averaged with the one of its place, and not with its neighbour's; one
    that comes in has nothing before, and one that turned into another thing keeps its own."""
    world, noise = torch.randn(8, 9, 32), 0.1 * torch.randn(3, 1, 64, 32)
    first = torch.randn(3, 1, 5, 32)  # the class token and the registers
    pictures = [gray_of(_scene(dx=-14 * k)[:112, :112]) for k in range(2)]
    motion = _Motion(pictures[0][0], *pictures[1])
    a, b = (world[:, k:k + 8].reshape(1, 64, 32) + noise[k] for k in range(2))  # the columns 0-7 of the world, then 1-8
    context = Context()
    assert torch.equal(context(torch.cat((first[0], a), 1), (8, 8)), torch.cat((first[0], a), 1))  # as a photo
    b = b.unflatten(1, (8, 8)).clone()
    b[0, 3, 4] = -b[0, 3, 4]  # another thing
    out = context(torch.cat((first[1], b.flatten(1, 2)), 1), (8, 8), motion)
    assert torch.equal(out[:, :5], first[1])
    out, was = out[:, 5:].unflatten(1, (8, 8)), a.unflatten(1, (8, 8))[:, :, 1:]
    assert torch.equal(out[:, :, 7], b[:, :, 7])  # it was out of the picture
    assert torch.allclose(out[0, 3, 4], b[0, 3, 4], atol=1e-3)
    weight = torch.exp((torch.cosine_similarity(was, b[:, :, :7], dim=-1) - 1) / 0.1)[..., None]
    inner = slice(1, 7), slice(1, 6)
    assert weight[0][inner].median() > 0.8
    mean = (b[:, :, :7] + weight * was) / (1 + weight)
    assert (out[0][inner] - mean[0][inner]).abs().mean() < 0.3 * (b[0][inner] - mean[0][inner]).abs().mean()
    # a picture that takes a part of the grid: the padding has no past, and the rest is as if it was not there
    pad = lambda t: torch.nn.functional.pad(t.unflatten(1, (8, 8)), (0, 0, 0, 3, 0, 1), value=7.0).flatten(1, 2)  # noqa: E731
    wide = Context()
    wide(pad(a), (9, 11))
    got = wide(pad(b.flatten(1, 2)), (9, 11), motion, (8.0, 8.0)).unflatten(1, (9, 11))
    assert torch.allclose(got[:, :8, :8], out, atol=1e-5) and (got[:, 8] == 7).all() and (got[:, :, 8:] == 7).all()
    # without a motion it starts again
    assert torch.equal(context(a, (8, 8)), a)


@pytest.mark.parametrize("propagate", [False, True])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_tracker_with_context(family, propagate, monkeypatch):
    model = _model(family, propagate=propagate)
    kw = dict(conf_thres=0.0, max_det=5, window=1, amp=False)

    def run(frames, **more):
        t = Tracker(model, **kw, **more)
        return t, [t(f)["scores"] for f in frames]

    still, other = _scene(), np.clip(_scene().astype(int) + 25, 0, 255).astype(np.uint8)
    _, plain = run([still, still, other])
    t, seen = run([still, still, other], context=True)
    assert torch.allclose(plain[0], seen[0], atol=1e-5) and torch.allclose(plain[1], seen[1], atol=1e-4)  # nothing new to see
    assert not torch.allclose(plain[2], seen[2], atol=1e-4)
    t.reset()
    assert torch.allclose(t(other)["scores"], run([other])[1][0], atol=1e-5)  # it forgot
    assert t(np.asarray(Image.fromarray(still).resize((100, 140))))["frame"] == 1  # a frame of another shape: anew
    monkeypatch.setitem(__import__("sys").modules, "cv2", None)
    with pytest.raises(ImportError, match="OpenCV"):
        Tracker(model, context=True)


def _near(times, at=(0.5, 0.5), seed=0):
    """A picture of 160 x 120, seen so many times nearer around a point of it."""
    big = np.random.default_rng(seed).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    big = Image.fromarray(big).resize((640, 480), Image.Resampling.BICUBIC)
    w, h = 640 / times, 480 / times
    x, y = (at[0] * (640 - w), at[1] * (480 - h))
    return np.asarray(big.resize((160, 120), Image.Resampling.BILINEAR, box=(x, y, x + w, y + h)))


def test_the_photo_that_goes_with_a_frame_is_the_widest_that_shows_its_place(monkeypatch):
    monkeypatch.setattr(views, "_EVERY", 2)
    v, chosen, before = Views(), [], None

    def look(frame, name):
        nonlocal before
        now = gray_of(frame)
        motion, before = None if before is None else _Motion(before[0], *now), now
        chosen.append((v.beside(motion, now[0].shape) or [[None]])[0][0])
        v.keep([name, torch.zeros(2)] if v.keeps else None, now[0].shape)

    path = [1.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0]
    for k, times in enumerate(path):
        look(_near(times), k)
    assert chosen[:4] == [None] * 4 and chosen[5:] == [0] * 4  # the first one, as soon as it is wide enough
    whole, last = v._kept[0], v._kept[-1]
    assert abs(whole.wider - 2.0) < 0.05 and whole.holds((240, 320)) > 0.99 and [w.said[0] for w in v._kept] == [0, 2, 4, 6, 8]
    assert abs(whole.to @ [160, 120, 1] - [160, 120, 1]).max() < 4 and last.wider == 1  # the middle is where it was
    for k in range(1, 9):  # away to a side of it, as near: what is there was not in that photo's middle, but it was in it
        look(_near(2.0, at=(0.5 + 0.05 * k, 0.5)), 100 + k)
    assert chosen[-1] == 0 and len(v._kept) == views._MOST and v._kept[0].said[0] == 0  # of the narrow ones, some went
    lost = SimpleNamespace(sure=np.zeros((240, 320), bool), back=np.zeros((240, 320, 2), np.float32))
    assert moved(lost) is None and v.beside(lost, (240, 320)) == [] == v._kept  # another picture: forgotten
    monkeypatch.setattr(views, "_OLD", 3)
    for k in range(4):
        look(_near(1.0, seed=2), 300 + k)
        look(_near(1.0, seed=2), 400 + k)
    assert all(w.age <= 3 for w in v._kept)
    assert abs(moved(_Motion(*[gray_of(_near(1.0))[0]] * 2, (120, 160))) - np.eye(3)).max() < 1e-3  # still


@pytest.mark.parametrize("propagate", [False, True])
@pytest.mark.parametrize("family", FAMILIES)
def test_a_wide_tracker_sees_a_close_up_with_the_photo_from_before(family, propagate, monkeypatch, tmp_path):
    model = _model(family, propagate=propagate, xview={"max_views": 2})
    model.init_xview()
    for sub in model.eomt.xview:
        torch.nn.init.normal_(sub.gate.bias)
        torch.nn.init.normal_(sub.patch_gate.bias)
    kw, path = dict(conf_thres=0.0, max_det=5, window=1, amp=False), [1.0, 1.2, 1.5, 1.8]
    frames, seen, run = [_near(times) for times in path], [], type(model).forward

    def forward(self, x, **more):
        seen.append((x, more, run(self, x, **more)))
        return seen[-1][-1]

    def scores(frames, **more):
        t = Tracker(model, **kw, **more)
        return t, [t(f)["scores"] for f in frames]

    _, alone = scores(frames)
    _, near = scores(frames[3:])
    monkeypatch.setattr(type(model), "forward", forward)
    t, wide = scores(frames, wide=True)
    assert [len(more["beside"]) for _, more, _ in seen] == [0, 0, 1, 1]  # with the first, once it is much wider
    assert [more["keep"] for _, more, _ in seen] == [True, False, False, False]
    assert torch.allclose(wide[0], alone[0], atol=1e-6)
    assert len(wide[3]) != len(alone[3]) or not torch.allclose(wide[3], alone[3], atol=1e-4)
    if not propagate:  # it is the model given that photo
        x, first = seen[3][0], seen[0][0]
        with torch.no_grad():
            pair = run(model, x, beside=[run(model, first, keep=True)["kept"]])
        assert torch.allclose(pair["class_queries_logits"], seen[3][-1]["class_queries_logits"], atol=1e-5)
    t.reset()
    assert torch.allclose(t(frames[3])["scores"], near[0], atol=1e-6) and not seen[-1][1]["beside"]  # it forgot
    both = scores(frames, wide=True, context=True)[1]
    assert len(both) == 4 and torch.allclose(both[0], alone[0], atol=1e-6)
    save_checkpoint(wrap_checkpoint(model.state_dict(), size="s", nc=2, imgsz=112, names=["a", "b"], task=family,
                                    loss_weights=model.loss_weights, propagate=propagate, xview=model.xview_cfg, box_maps=family == "detect" or None), tmp_path / "x.pt")
    m = EoMT(str(tmp_path / "x.pt"), device="cpu")
    out = list(m.track([Image.fromarray(f) for f in frames], wide=True, **kw))
    again = m.tracker(wide=True, **kw)
    assert again.wide and all(torch.allclose(a["scores"], again(f)["scores"], atol=1e-5) for a, f in zip(out, frames))
    with pytest.raises(ValueError, match="one photo at a time"):
        Tracker(_model(family, propagate=False), wide=True)
    monkeypatch.setitem(__import__("sys").modules, "cv2", None)
    with pytest.raises(ImportError, match="OpenCV"):
        Tracker(model, wide=True)


@pytest.mark.parametrize("family", FAMILIES)
def test_live_looks_no_more_than_so_many_times_a_second(family, monkeypatch):
    t = Tracker(_model(family, propagate=False), live=8)
    clock = [100.0]
    monkeypatch.setattr("eomt.engine.video.time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter))
    for _ in range(60):  # two seconds at 30 a second
        t(_scene())
        t._wait()
        clock[0] += 1 / 30
    assert 15 <= len(t._looks) <= 17


@pytest.mark.parametrize("family", FAMILIES)
def test_track_looks_at_some_frames_and_shows_all(family, tmp_path):
    save_checkpoint(wrap_checkpoint(_model(family, propagate=False).state_dict(), size="s", nc=2, imgsz=112, family=family),
                    tmp_path / "m.pt")
    m = EoMT(str(tmp_path / "m.pt"), device="cpu")
    kw = dict(conf_thres=0.0, max_det=3, verbose=False)
    out = list(m.track([Image.fromarray(_scene(3 * k)) for k in range(5)], steady=True, every=2, save=str(tmp_path), plot=True, **kw))
    assert [r["frame"] for r in out] == list(range(5)) and all(len(r["carried"]) == len(r["scores"]) == r["num_detections"] for r in out)
    assert not out[0]["carried"].any() and out[1]["carried"].all() and Path(out[-1]["plot_path"]).stat().st_size
    out = list(m.track([Image.fromarray(_scene(3 * k)) for k in range(3)], context=True, **kw))
    assert [r["frame"] for r in out] == [0, 1, 2] and m.tracker(context=True).context
    for bad, error in ((dict(every=2), "steady=True"), (dict(every=0, steady=True), "every=0"), (dict(whole=True, steady=True), "whole=True")):
        with pytest.raises(ValueError, match=error):
            list(m.track([_scene()], **bad, **kw))
    with pytest.raises(ValueError, match="look=False"):
        m.tracker()(_scene(), look=False)


def test_clip_scores_by_hand():
    s = ClipScores()
    hit = np.eye(2)
    s.add([5, 6], [0, 1], hit)
    s.add([6, 5], [0, 1], hit)  # both found, each at the other's query
    s.add([6], [0, 1, 2], np.array([[1.0, 0, 0]]))  # one comes in and is not found
    s.close()
    m = s.metrics(s.n)
    assert s.n["tp"] == 5 and m["f1"] == pytest.approx(10 / 12) and m["kept"] == pytest.approx(1 / 3) and m["new"] == 0
    assert m["flicker"] == pytest.approx(1 / 4)  # of 2 + 2 pairs of frames, one instance goes from found to missed
    assert m["idf1"] == pytest.approx(2 * 3 / 12)  # 0 with 6 (twice), 1 with 5 (once)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_score_of_clips(family, data):
    ds = CocoClips(*data, imgsz=112, boxes=family == "detect", seed=0, augment=False, video={"frames": 3})
    out = evaluate_clips(_model(family), ds, device="cpu", num_workers=0, conf_thres=0.0, max_det=20, verbose=False)
    assert list(out) == clip_metric_keys()
    for k in ("idf1", "f1", "kept", "new", "flicker"):  # a memory at 0: a clip is its photos
        assert out[f"clips/{k}"] == pytest.approx(out[f"clips/{k}_alone"], nan_ok=True)
    with pytest.raises(ValueError, match="CocoClips"):
        evaluate_clips(_model(family), CocoClips(*data, imgsz=112, boxes=family != "detect"), device="cpu")


FAST = {"model": {"quality_weight": 0.0}, "optim": {"warmup_steps": (0, 0), "ema_tau": 1.0, "lr0": 1e-4}, "workers": 0, "batch": 2,
        "nominal_batch": 2, "device": "cpu", "seed": 0}


def _run_yaml(data, tmp_path, start, **sections):
    import yaml

    img_dir, jf = data
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump({"train_images": str(img_dir), "train_json": str(jf), "val_images": str(img_dir),
                                    "val_json": str(jf), **sections}))
    ck = tmp_path / "start.pt"
    save_checkpoint(wrap_checkpoint(start.state_dict(), size="s", nc=2, imgsz=112, names=["a", "b"],
                                    task=start.family, box_maps=start.box_maps or None,
                                    loss_weights=start.loss_weights, inference={"conf_thres": 0.0, "score": "class"}), ck)
    return path, ck


@pytest.mark.parametrize("family", FAMILIES)
def test_a_training_on_video_from_a_model_of_photos(family, data, tmp_path):
    start = _model(family, propagate=False)
    path, ck = _run_yaml(data, tmp_path, start, video={"frames": 3, "val_clips": 2}, train={"mode": "video"})
    kw = {**FAST, "project": str(tmp_path / "runs"), "name": "v"}
    check = check_train(str(path), str(ck), **kw)
    assert check["mode"] == "video" and check["video"]["frames"] == 3
    m = EoMT(str(ck), device="cpu")
    out = m.train(str(path), epochs=2, video={"val_clips": 3}, **kw)
    assert out["best_key"] == "clips/idf1" and m.model.propagate == "found"
    run = Path(out["weights_dir"]).parent
    rows = list(csv.DictReader((run / "metrics.csv").open()))
    assert len(rows) == 2 and all(rows[-1][f"val/{k}"] for k in (*clip_metric_keys()[:2], "bbox/mAP"))
    trained = EoMT(str(run / "weights" / "final.pt"), device="cpu").model
    assert trained.eomt.propagate.weight.abs().sum() > 0  # it learned to use its memory
    assert trained.loss_weights == start.loss_weights and trained.inference["score"] == "class"  # the checkpoint's own
    assert trained.meta["run_config"]["video"]["val_clips"] == 3 and trained.meta["run_config"]["mode"] == "video"

    photos = [Image.open(p) for p in sorted(data[0].iterdir())]
    results = list(EoMT(str(run), device="cpu").track(photos, max_det=4, same_iou=1))
    live = EoMT(str(run), device="cpu").tracker(max_det=4, same_iou=1)
    assert len(results) == 4 and all(len(r["track_ids"]) == 4 for r in results)
    assert all(torch.equal(live(p)["track_ids"], r["track_ids"]) for p, r in zip(photos, results))
    with pytest.raises(ValueError, match="mode='video'"):  # a resume is of the same kind
        EoMT(str(run / "weights" / "last.pt"), device="cpu").train(str(path), resume=True, epochs=3, mode="photos", video=None,
                                                                    **kw)


@pytest.mark.parametrize("family", FAMILIES)
def test_only_the_memory_trains_and_a_photo_stays_as_it_was(family, data, tmp_path):
    start = _model(family, propagate=False)
    path, ck = _run_yaml(data, tmp_path, start, video={"frames": 3, "val_clips": 0, "trainable": "memory"}, train={"mode": "video"})
    out = EoMT(str(ck), device="cpu").train(str(path), epochs=1, name="m", project=str(tmp_path / "runs"), **FAST)
    for name in ("best.pt", "last.pt"):  # the average and the live weights
        trained = load_model(str(Path(out["weights_dir"]) / name), device="cpu").state_dict()
        moved = {k for k, v in trained.items() if k not in start.state_dict() or not torch.equal(v, start.state_dict()[k])}
        assert moved == {"eomt.propagate.weight", "eomt.propagate.bias"}
    assert trained["eomt.propagate.weight"].abs().sum() > 0


def test_a_video_training_cut_short_goes_on_as_if_it_had_not(data, tmp_path):
    path, ck = _run_yaml(data, tmp_path, _model(propagate=False), video={"frames": 2, "val_clips": 0}, train={"mode": "video"})
    kw = {**FAST, "project": str(tmp_path / "runs"), "epochs": 2}
    whole = EoMT(str(ck), device="cpu").train(str(path), name="whole", **kw)
    assert whole["best_key"] == "segm/mAP"  # no clips to validate on
    EoMT(str(ck), device="cpu").train(str(path), name="cut", stop_after_epochs=1, **kw)
    last = tmp_path / "runs" / "cut" / "weights" / "last.pt"
    EoMT(str(last), device="cpu").train(str(path), resume=True, **{k: v for k, v in kw.items() if k != "project"})
    a, b = (torch.load(tmp_path / "runs" / n / "weights" / "last.pt", weights_only=False)["model"] for n in ("whole", "cut"))
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
    long = EoMT(str(ck), device="cpu").train(str(path), name="long", video={"frames": 4, "chunk": 2, "val_clips": 1}, **kw)
    assert long["best_key"] == "clips/idf1"  # a longer clip, in parts


@pytest.mark.parametrize("kw, error", [
    ({"video": {"frames": 3}}, "needs mode='video'"),
    ({"mode": "film"}, "one of photos, video"),
    ({"mode": "video", "multiview": {}}, "two trainings"),
    ({"mode": "video", "video": {"frame": 3}}, "unknown keys"),
    ({"mode": "video", "video": {"frames": 1}}, "2 or more"),
    ({"mode": "video", "video": {"frames": 5, "chunk": 2}}, "divide video.frames=5"),
    ({"mode": "video", "video": {"frames": 4, "chunk": 1}}, "2 or more"),
    ({"mode": "video", "video": {"trainable": "head"}}, "all, memory"),
    ({"mode": "video", "video": {"trainable": "memory"}, "optim": {"freeze_blocks": 4}}, "their groups choose"),
    ({"mode": "video", "val": {"best_key": "clips/idf"}}, "clips/idf1"),
])
def test_a_wrong_video_setting_stops_the_run(data, tmp_path, kw, error):
    path, ck = _run_yaml(data, tmp_path, _model(propagate=False))
    with pytest.raises(ValueError, match=error):
        check_train(str(path), str(ck), **kw)


def test_video_goes_on_from_a_checkpoint(data, tmp_path):
    path, _ = _run_yaml(data, tmp_path, _model(propagate=False))
    with pytest.raises(ValueError, match="goes on from a model of photos"):
        check_train(str(path), "s", mode="video")


@pytest.mark.parametrize("family", FAMILIES)
def test_no_memory_is_a_row_of_zeros(family):
    m = _remember(_model(family)).eval()
    x = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        first = m(x[:1])
        alone, blank = m(x[1:]), m(x[1:], memory=torch.zeros_like(first["memory"]))
        after = m(x[1:], memory=first["memory"])
    assert torch.equal(alone["class_queries_logits"], blank["class_queries_logits"])
    assert not torch.equal(alone["class_queries_logits"], after["class_queries_logits"])


@pytest.mark.parametrize("family", FAMILIES)
def test_a_query_that_found_nothing_starts_as_in_a_photo(family):
    m = _remember(_model(family, propagate="found")).eval()
    x = torch.randn(1, 3, 112, 112)
    with torch.no_grad():
        first = m(x)
        empty = first["class_queries_logits"].softmax(-1)[..., -1:]
        linear = m.eomt.propagate(first["memory"])
        assert torch.allclose(m.eomt.recall(first["memory"]), linear * (1 - empty), atol=1e-5)
        m.eomt.class_predictor.bias[-1] += 100.0  # nothing is found any more
        assert m.eomt.recall(first["memory"]).abs().max() < 1e-6
    with pytest.raises(ValueError, match="found"):
        _model(family, propagate="some")
