"""Following the things of a video: the motion of its picture, who is who, what is shown, where, and what it had. CPU, no network."""

import threading
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("cv2")

import cv2  # noqa: E402

import eomt  # noqa: E402
from eomt import EoMT  # noqa: E402
from eomt.config import AuxHeadSpec  # noqa: E402
from eomt.engine import motion, views  # noqa: E402
from eomt.engine import track as engine  # noqa: E402
from eomt.engine.motion import Box, Mask, Motion, masks_of, overlaps, pack, small, unpacked  # noqa: E402
from eomt.engine.predict import predict_batch  # noqa: E402
from eomt.engine.track import Tracker, track  # noqa: E402
from eomt.engine.views import Views  # noqa: E402
from eomt.model import build_model  # noqa: E402
from eomt.serialization import save_checkpoint, wrap_checkpoint  # noqa: E402

FAMILIES = ("instance", "detect")
HW = (120, 160)
KIND, SIDE = AuxHeadSpec("kind", 2, {0: "stain", 1: "tear"}), AuxHeadSpec("side", 2, {0: "l", 1: "r"})


def _build(family="instance", heads=(), **kw):
    """A model of four classes, untrained."""
    torch.manual_seed(0)
    return build_model("s", nc=4, imgsz=112, family=family, box_maps=family == "detect", names=dict(enumerate("abcd")), aux_heads=list(heads) or None, **kw).eval()


@lru_cache(None)
def _model(family="instance"):
    """With two attributes. In most of these tests what it finds is given."""
    return _build(family, (KIND, SIDE))


def _scene(dx=0, dy=0, seed=0):
    """A picture of 160 x 120 with a texture, that has moved by ``(dx, dy)``."""
    big = np.random.default_rng(seed).integers(0, 256, (24, 40, 3), dtype=np.uint8)
    big = np.asarray(Image.fromarray(big).resize((400, 240), Image.Resampling.BICUBIC))
    return big[60 - dy:180 - dy, 180 - dx:340 - dx].copy()


def _find(place, name=0, kind=0, score=0.9, **said):
    """One find: its place (xyxy), its name (the number of its embedding, or that), its class, its score and the probability of the first value of
    its attributes."""
    return SimpleNamespace(place=place, name=name, kind=kind, score=score, said={"kind": 0.9, "side": 0.9, **said})


def _finds(model, finds):
    """What ``predict`` with ``embed=True`` gives of a frame with these finds."""
    n, boxes = len(finds), torch.tensor([f.place for f in finds], dtype=torch.float32).reshape(-1, 4)
    out = {"num_detections": n, "boxes": boxes, "scores": torch.tensor([float(f.score) for f in finds]), "embed": torch.zeros(n, 8),
           "classes": torch.tensor([f.kind for f in finds], dtype=torch.long), "aux": {}, "aux_values": {}}
    for k, f in enumerate(finds):
        out["embed"][k] = torch.eye(8)[f.name] if isinstance(f.name, int) else f.name
    for s in model.aux_specs:
        if s.regression:
            out["aux_values"][s.name] = torch.tensor([float(f.said[s.name]) for f in finds])
            continue
        p = torch.tensor([[f.said[s.name], 1 - f.said[s.name]] if s.applies_to is None or f.kind in s.applies_to else [0, 0] for f in finds]).reshape(-1, 2)
        out["aux"][s.name] = {"ids": p.argmax(1), "probs": p}
    if model.family == "instance":
        out["masks"] = torch.zeros(n, *HW, dtype=torch.bool)
        for m, (x0, y0, x1, y1) in zip(out["masks"], boxes.int().tolist()):
            m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return out


def _play(tracker, looks, dx=0):
    """The results of a picture that moves ``dx`` px a frame, with what was found in each (the places, in the first picture)."""
    out = []
    for k, finds in enumerate(looks, tracker.frame):
        here = [SimpleNamespace(**{**vars(f), "place": tuple(v + dx * k * (i % 2 == 0) for i, v in enumerate(f.place))}) for f in finds]
        out.append(tracker(_scene(dx * k), finds=_finds(tracker.model, here)))
    return out


def _ids(results):
    return [r["track_ids"].tolist() for r in results]


# ------------------------------------------------------------------------------------------------ the motion of the picture
def test_a_thin_mask_goes_with_the_picture_for_long():
    """A line of 2 px in a picture that moves by 1.3 and 0.7 px a frame, 30 times: interpolated each time, it is still there, and where it was."""
    big = cv2.resize(_scene(), None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)

    def picture(k):
        gone = cv2.warpAffine(big, np.float32([[1, 0, 10.4 * k], [0, 1, 5.6 * k]]), (1280, 960), borderMode=cv2.BORDER_REFLECT)
        return small(cv2.resize(gone, HW[::-1], interpolation=cv2.INTER_AREA))

    m = Mask(np.ones((2, 60), np.float32), HW, 30, 20)
    for k in range(1, 31):
        m = m.carried(Motion(picture(k - 1), picture(k)))
    there = np.zeros(HW, bool)
    there[m.y:m.y + m.on.shape[0], m.x:m.x + m.on.shape[1]] = m.on
    assert 100 < m.area < 200 and not there[:49].any() and not there[55:].any() and there[49:55, 61:117].any(0).all()


@pytest.mark.parametrize("boxes", [False, True])
def test_a_place_goes_with_the_picture_until_it_leaves(boxes):
    def place(x0, y0, x1, y1):
        return Box((x0, y0, x1, y1), HW) if boxes else Mask(np.ones((y1 - y0, x1 - x0), np.float32), HW, y0, x0)

    pictures = [small(_scene(4 * k, 2 * k)) for k in range(9)]
    p = place(40, 30, 80, 60)
    for k in range(1, 6):
        p = p.carried(Motion(pictures[k - 1], pictures[k]))
        assert np.abs(p.box(HW) - [40 + 4 * k, 30 + 2 * k, 80 + 4 * k, 60 + 2 * k]).max() <= 1.5
    assert place(140, 30, 158, 60).carried(Motion(pictures[0], pictures[8])) is None  # out of the picture
    assert place(40, 30, 80, 60).carried(Motion(pictures[0], small(_scene(seed=5)))) is None  # another picture
    zoom = lambda times: cv2.warpAffine(_scene(), np.float32([[1 / times, 0, 80 - 80 / times], [0, 1 / times, 60 - 60 / times]]), HW[::-1],  # noqa: E731
                                        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC)
    p, seen = place(70, 50, 90, 70), [small(zoom(times)) for times in (1, 1.25, 1.6, 2)]
    for before, now in zip(seen, seen[1:]):
        p = p.carried(Motion(before, now))
    assert np.abs(p.box(HW) - [60, 40, 100, 80]).max() <= 3  # twice as near, it is twice as large


def test_a_fast_camera_is_followed_and_a_cut_is_another_picture():
    """A third of the picture in one frame, farther than the flow finds by itself; and, of pictures that have nothing in common, none goes on."""
    before, after = small(_scene()), small(_scene(55, 8))
    fast = Motion(before, after)
    assert Motion._flow(before, after)[2].mean() < motion._LOST < fast.sure.mean()
    assert np.abs(fast.whole @ [200, 120, 1] - [90, 104, 1]).max() < 1.5  # twice as many pixels as the scene has
    p = Mask(np.ones((40, 40), np.float32), before.shape, 60, 40).carried(fast)
    assert np.abs(p.box(before.shape) - [150, 76, 190, 116]).max() <= 2
    assert all(Motion(before, small(_scene(seed=k))).whole is None for k in range(1, 9))


def test_what_two_places_share_by_hand():
    a, b, c = (Mask(np.ones((10, 10), np.float32), HW, y, x) for y, x in ((10, 10), (10, 15), (50, 50)))
    iou, inside = overlaps([a, None, c], [b, a])
    assert iou == pytest.approx(np.array([[1 / 3, 1], [0, 0], [0, 0]])) and inside == pytest.approx(np.array([[0.5, 1], [0, 0], [0, 0]]))
    assert overlaps([a, b, c])[0] == pytest.approx(np.array([[1, 1 / 3, 0], [1 / 3, 1, 0], [0, 0, 1]]))
    boxes = [Box(v, HW) for v in ((10, 10, 20, 20), (15, 10, 25, 20), (50, 50, 60, 60))]
    assert overlaps(boxes)[0] == pytest.approx(overlaps([a, b, c])[0]) and overlaps([], boxes)[0].shape == (0, 3)
    for p in (a, boxes[0]):  # the cells of 4 px that it touches, and the share of each
        rows, cols, share = p.cells(4)
        assert (rows.start, cols.start, share.sum() * 16) == (2, 2, 100) and share[0, 0] == pytest.approx(4 / 16)


def test_masks_come_and_go_whole():
    """From the masks of a large frame to the grid, and back to it, or as outlines, within a pixel of the grid."""
    masks = torch.zeros(3, 1800, 2400, dtype=torch.bool)
    masks[0, 300:900, 500:1400] = masks[1, 1700:, 2000:] = True
    a, b, none = masks_of(masks, (480, 640))
    assert none is None
    for p, m in ((a, masks[0].numpy()), (b, masks[1].numpy())):
        for p in (p, unpacked(pack(p))):
            rows, cols, there = p.drawn(m.shape)
            out = np.zeros(m.shape, bool)
            out[rows, cols] = there
            assert (out & m).sum() / (out | m).sum() > 0.985
    line, = a.outlines((1800, 2400))
    assert np.abs(np.concatenate([line.min(0), line.max(0)]) - [500, 300, 1400, 900]).max() <= 4
    box = Box((1, 2, 3, 4), HW)
    assert unpacked(pack(box)) is box


# ------------------------------------------------------------------------------------------------ who is who
@pytest.mark.parametrize("family", FAMILIES)
def test_a_thing_is_known_by_its_embedding(family):
    here, there = (10, 10, 50, 50), (90, 60, 140, 110)
    t = Tracker(_model(family), conf_thres=0.5)
    assert _ids(_play(t, [[_find(here, 1), _find(there, 2)], [], [], [], []]))[0] == [0, 1]
    # both come back in other places: who each is, its embedding says
    r, = _play(t, [[_find(there, 1), _find(here, 2)]])
    assert r["track_ids"].tolist() == [0, 1] and r["boxes"][0, 0] > r["boxes"][1, 0]
    assert _ids(_play(t, [[_find((60, 5, 85, 40), 3)]]))[0][-1] == 2  # one like none of them
    assert [(row["track_id"], row["first"], row["last"]) for row in t.inventory()] == [(0, 0, 5), (1, 0, 5), (2, 6, 6)]
    lately = Tracker(_model(family), conf_thres=0.5, max_gap=3)
    out = _play(lately, [[_find(here)], [], [_find(here)], [_find(here)], [], [], [], [_find(here)]])
    assert out[3]["track_ids"].tolist() == [0] and out[7]["track_ids"].tolist() == [1]  # away for longer than max_gap
    assert [row["track_id"] for row in lately.inventory()] == [0, 1] and lately.where()["track_ids"].tolist() == [1]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_attributes_and_the_place_tell_alike_things_apart(family):
    here, there = (10, 10, 50, 50), (90, 60, 140, 110)
    for states, swapped in (((), True), (("side",), False)):  # an attribute that can change does not tell them: the place does
        t = Tracker(_model(family), conf_thres=0.5, states=states, steady=False)
        _play(t, [[_find(here, side=0.98), _find(there, side=0.02)]])
        r, = _play(t, [[_find(here, side=0.02), _find(there, side=0.98)]])
        assert r["track_ids"].tolist() == [0, 1] and (r["boxes"][0, 0] > r["boxes"][1, 0]) == swapped


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("known", [True, False])
def test_where_a_thing_should_be_tells_it_from_those_like_it(family, known, monkeypatch):
    """Three things that the model hardly tells apart. The camera goes away from the first one: the third, that comes in elsewhere, is not it. And what is
    found in its place, when the camera is back, is. If nothing were known of where they should be, the third would take its number."""
    if not known:
        monkeypatch.setattr(engine, "_NEAR", 0)
        monkeypatch.setattr(engine, "_FAR", 0)
    t, (one, two, three) = Tracker(_model(family), conf_thres=0.5), ((5, 10, 35, 40), (120, 10, 150, 40), (185, 70, 215, 100))

    def see(dx, *things):
        finds = [_find((x0 + dx, y0, x1 + dx, y1), 0.65 ** 0.5 * torch.eye(8)[7] + 0.35 ** 0.5 * torch.eye(8)[k]) for k, (x0, y0, x1, y1) in things]
        return t(_scene(dx), finds=_finds(t.model, finds))["track_ids"].tolist()

    assert [see(0, (0, one), (1, two)) for _ in range(2)] == [[0, 1]] * 2  # seen together: this is how alike two things can be
    for dx in range(-10, -60, -10):
        see(dx, (1, two))
    assert see(-60, (1, two), (2, three)) == ([1, 2] if known else [0, 1])
    for dx in range(-50, 0, 10):
        see(dx, (1, two))
    assert see(0, (3, one), (1, two)) == [0, 1] and len(t.inventory()) == (3 if known else 2)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_weak_find_takes_what_the_others_leave(family):
    one, two = (10, 10, 40, 40), (60, 10, 90, 40)
    t = Tracker(_model(family), conf_thres=0.5, steady=False)
    r = _play(t, [[_find(one)], [_find(one)], [_find(two), _find(one, score=0.2)]])[-1]  # alike, and the weak one lies where it was
    assert r["track_ids"].tolist() == [0] and r["boxes"].tolist() == [list(two)]


@pytest.mark.parametrize("family", FAMILIES)
def test_what_a_thing_is_is_said_by_all_its_looks(family):
    """Its class by its votes, its attributes by the geometric mean of what each look said, and those of ``states`` by the last ones."""
    scoped = AuxHeadSpec("side", 2, {0: "l", 1: "r"}, applies_to=frozenset({0}))  # an attribute of class 0 alone
    size = AuxHeadSpec("size", 1, regression=True)
    m, at = _build(family, (KIND, scoped, size)), (40, 30, 80, 60)
    t = Tracker(m, conf_thres=0.5, one_place=True)
    looks = [dict(kind=0, score=0.9, size=2.0), dict(kind=1, score=0.6, size=4.0), dict(kind=1, score=0.8, size=6.0)]
    out = _play(t, [[SimpleNamespace(**{**vars(_find(at, **{k: v for k, v in f.items() if k not in ("size", "kind")})), "kind": f["kind"],
                                        "said": {"kind": p, "side": 0.9, "size": f["size"]}})] for f, p in zip(looks, (0.95, 0.45, 0.4))])
    assert _ids(out) == [[0]] * 3 and [r["classes"].tolist() for r in out] == [[0], [0], [1]]  # 0.9 to 0.6, and then 0.9 to 1.4
    assert out[2]["class_probs"][0].tolist() == pytest.approx([0.9 / 2.3, 1.4 / 2.3, 0, 0])
    assert [r["aux"]["side"]["ids"].tolist() for r in out] == [[0], [0], [-1]] and not out[2]["aux"]["side"]["probs"].any()
    want = np.exp(np.log(np.array([[0.95, 0.05], [0.45, 0.55], [0.4, 0.6]]) + 1e-4).mean(0))
    assert out[2]["aux"]["kind"]["probs"][0].tolist() == pytest.approx((want / want.sum()).tolist(), abs=1e-4)  # sure once: it stays
    assert [r["aux_values"]["size"].tolist() for r in out] == [[2], [3], [4]]
    row, = t.inventory()
    assert (row["class_name"], row["attributes"], row["values"]) == ("b", {"kind": "stain"}, {"size": 4.0}) and set(row["probs"]) == {"class", "kind"}
    # a door that closes: told by the last looks
    for states, last in (((), "stain"), (("kind",), "tear")):
        t = Tracker(m, conf_thres=0.5, window=4, states=states)
        _play(t, [[SimpleNamespace(**{**vars(_find(at)), "said": {"kind": p, "side": 0.9, "size": 1}})] for p in [0.95] * 12 + [0.1] * 6])
        assert t.inventory()[0]["attributes"]["kind"] == last


# ------------------------------------------------------------------------------------------------ one thing in a place
@pytest.mark.parametrize("family", FAMILIES)
def test_one_thing_in_a_place(family):
    """The finds that lie on each other are one, whatever each says; its class is what they say together."""
    one, near, inside, far = (20, 20, 60, 60), (24, 20, 64, 60), (28, 28, 44, 60), (100, 70, 140, 110)
    new = lambda **kw: Tracker(_model(family), conf_thres=0.5, **{"one_place": True, **kw})  # noqa: E731
    t = new()
    r, = _play(t, [[_find(one, kind=0, score=0.9), _find(near, kind=1, score=0.8)]])
    assert r["track_ids"].tolist() == [0] and r["class_probs"][0].tolist() == pytest.approx([0.9 / 1.7, 0.8 / 1.7, 0, 0])
    r, = _play(t, [[_find(near, kind=1, score=0.6)]])
    assert r["track_ids"].tolist() == [0] and r["classes"].tolist() == [1]  # 1.4 to 0.9
    assert _ids(_play(t, [[_find(one, kind=2, score=0.6)]])) == [[0]]  # a class it had never said, in its place
    assert _ids(_play(t, [[_find(far, kind=3, score=0.9)]]))[0][-1] == 1  # as much like it, but elsewhere, and it says what it never did
    # a part of another one: one that says the same
    assert _ids(_play(new(), [[_find(one), _find(inside)]])) == [[0]]
    assert _ids(_play(new(), [[_find(one), _find(inside, 1, kind=1)]])) == [[0, 1]] == _ids(_play(new(), [[_find(one), _find(inside, 1, side=0.1)]]))
    # off: two classes are two things, now and in the next frame
    off = new(one_place=False, same_iou=0.5, steady=False)
    assert _ids(_play(off, [[_find(one), _find(near, 1, kind=1)], [_find(one, 2, kind=2)]])) == [[0, 1], [2]]
    assert _ids(_play(new(same_iou=1), [[_find(one), _find(one, 1)]])) == [[0, 1]]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("apart", ["kind", ["kind", "class"]])
def test_two_things_of_another_kind_can_be_in_one_place(family, apart):
    """A stain and a tear of one place, that seen from afar lie on each other look after look, and then are seen apart."""
    stain, tear, far = _find((20, 20, 60, 60), 0, kind=0), _find((24, 20, 64, 60), 1, score=0.8, **{"kind": 0}), (80, 20, 120, 60)
    tear.said["kind"] = 0.1
    looks = [[stain, tear]] * 6 + [[stain, SimpleNamespace(**{**vars(tear), "place": far})]] * 6
    joined = Tracker(_model(family), conf_thres=0.5, one_place=True)
    assert _ids(_play(joined, looks))[:6] == [[0]] * 6
    t = Tracker(_model(family), conf_thres=0.5, one_place=apart)
    assert _ids(_play(t, looks)) == [[0, 1]] * 12 and [row["attributes"]["kind"] for row in t.inventory()] == ["stain", "tear"]
    # what says the same is still one
    assert _ids(_play(Tracker(_model(family), conf_thres=0.5, one_place=apart), [[stain, _find((24, 20, 64, 60), 1, score=0.8)]] * 6)) == [[0]] * 6


@pytest.mark.parametrize("family", FAMILIES)
def test_things_that_keep_to_one_place_are_one(family):
    """One found as two that lie on each other by 0.4, less than what makes them one in a look, in a picture that moves: with 4 looks they are
    one, the first; each half is still known as it; and one found elsewhere is another."""
    left, right, far = _find((10, 30, 50, 60), 0), _find((27, 30, 67, 60), 1, score=0.85), _find((20, 70, 50, 100), 2)
    new = lambda **kw: Tracker(_model(family), conf_thres=0.5, **{"one_place": True, **kw})  # noqa: E731
    t = new()
    out = _play(t, [[left, far, right]] * 6, 4)
    assert _ids(out) == [[0, 1, 2]] * 3 + [[0, 1]] * 3 and out[3]["joined"] == [[2], []]
    row = t.inventory()[0]
    assert (row["track_id"], row["track_ids"], row["shown"], row["first"], row["last"], row["best"]) == (0, [0, 2], 6, 0, 5, 5)
    assert row["score"] == pytest.approx((0.9 * 6 + 0.85 * 3) / 10, abs=0.02)
    assert _ids(_play(t, [[right], [left], [far]], 4)) == [[0, 1]] * 3
    # if they say another thing, or for too few looks, or without what tells that they are on one place, they are two
    other = SimpleNamespace(**{**vars(right), "kind": 1})
    assert _ids(_play(new(), [[left, other]] * 8, 4)) == [[0, 1]] * 8
    assert _ids(_play(new(one_place=False), [[left, right]] * 8, 4)) == [[0, 1]] * 8
    assert _ids(_play(new(same_iou=1), [[left, right]] * 8, 4)) == [[0, 1]] * 8
    # one that was there before, unseen for a while, and that is found under another name
    t = new()
    assert _ids(_play(t, [[left], [left], [], []] + [[SimpleNamespace(**{**vars(left), "name": 5, "kind": 0})]] * 2, 4))[-1] == [0]


def test_a_long_video_takes_no_more_memory():
    """Two hundred looks of noise, each find like none of before: what was never shown is forgotten, and its row goes to another."""
    t, rng = Tracker(_model(), conf_thres=0.5), np.random.default_rng(0)
    for k in range(200):
        x, y = rng.integers(0, 100), rng.integers(0, 70)
        finds = _finds(t.model, [_find((x, y, x + 20, y + 20), score=0.3), _find((5, 5, 40, 40), 1)])
        finds["embed"] = torch.cat([torch.randn(1, 8), finds["embed"][1:]])
        t(_scene(seed=k), finds=finds)
    assert len(t._marks) <= engine._GONE + 3 and t._sums.shape[1] <= 64 and len(t.inventory()) == 1
    assert len(t._rows) + sum(m.row is not None for m in t._marks) == t._sums.shape[1]


# ------------------------------------------------------------------------------------------------ what is shown
@pytest.mark.parametrize("family", FAMILIES)
def test_a_thing_is_shown_by_what_its_looks_say_together(family):
    """At 0.5, with a window of 4: one look that was not sure does not show it, a dip does not hide it, and a miss counts as a 0."""
    at = (40, 30, 80, 60)
    look = lambda s: [] if s is None else [_find(at, score=s)]  # noqa: E731

    def shown(scores, **kw):
        out = _play(Tracker(_model(family), **{"conf_thres": 0.5, "window": 4, **kw}), [look(s) for s in scores])
        return [round(float(r["scores"][0]), 2) if r["num_detections"] else None for r in out]

    assert shown([0.6, 0.9, 0.3, None, None, None]) == [None, 0.6, 0.6, 0.45, None, None]  # and then, under 0.8 of 0.5
    assert shown([0.8]) == [0.53]  # one that was sure is enough
    assert shown([0.6, 0.45, 0.3], window=1) == [0.6, 0.45, None]  # each look by itself
    # soon: the mean of 3 is clearly over it before that of 8 is at all; and late: it stays while that of 8 is over 0.8 of it
    assert shown([0.3] * 4 + [0.55] + [0.8] * 3 + [0.1] * 4, window=8) == [None] * 6 + [0.72, 0.8, 0.57, 0.47, 0.44, 0.42]
    # it had left for half a window or more: what did not see it then says nothing of it
    t = Tracker(_model(family), conf_thres=0.5, window=4)
    _play(t, [look(s) for s in [0.9, 0.9] + [None] * 5])
    assert _play(t, [look(0.9)])[0]["scores"].tolist() == pytest.approx([0.9])
    assert t.inventory()[0]["score"] == pytest.approx(2.7 / 4)
    # and the threshold can change
    t.conf_thres = 0.95
    assert _play(t, [look(0.9)] * 2)[-1]["num_detections"] == 1 and _play(t, [look(0.6)] * 4)[-1]["num_detections"] == 0


@pytest.mark.parametrize("family", FAMILIES)
def test_a_miss_stays_where_the_picture_took_it(family):
    """Seen four times and then never again, in a picture that moves: on for two more looks, where it is; and off with ``steady=False``."""
    looks = [[_find((20, 30, 60, 60))]] * 4 + [[]] * 3
    t = Tracker(_model(family), conf_thres=0.5, window=4)
    for _ in range(2):  # and the same after a reset
        t.reset()
        out = _play(t, looks, 4)
        assert [r["num_detections"] for r in out] == [1, 1, 1, 1, 1, 1, 0] and [r["carried"].tolist() for r in out[3:6]] == [[False], [True], [True]]
        assert all((r["boxes"] - torch.tensor([[20.0 + 4 * k, 30, 60 + 4 * k, 60]])).abs().max() <= 1.5 for k, r in enumerate(out[:6]))
    assert [r["best"].tolist() for r in out[:5]] == [[True]] * 4 + [[False]] and [r["looked"] for r in out] == [r["frame"] for r in out] == list(range(7))
    still = Tracker(_model(family), conf_thres=0.5, window=4, steady=False)
    assert [r["num_detections"] for r in _play(still, looks, 4)] == [1, 1, 1, 1, 0, 0, 0]
    # two looks and what is between them
    t.reset()
    out = [t(_scene(2 * k), look=k % 2 == 0, finds=_finds(t.model, [_find((20 + 2 * k, 30, 60 + 2 * k, 60))]) if k % 2 == 0 else None) for k in range(6)]
    assert [r["carried"].tolist() for r in out] == [[False]] * 6 and [r["looked"] for r in out] == [0, 0, 2, 2, 4, 4] and t.looks == 3
    assert abs(float(out[5]["boxes"][0, 0]) - 30) <= 1.5 and out[5]["best"].tolist() == [False]


def test_a_mask_is_mixed_with_the_one_it_had_and_a_box_far_from_it_waits():
    """What only one look sees does not show, what only one misses stays, and a box elsewhere has to be said twice."""
    small_, large, far = (40, 30, 80, 60), (40, 30, 100, 90), (110, 80, 150, 110)
    boxes = lambda t, *places: [r["boxes"][0].round().tolist() for r in _play(t, [[_find(p)] for p in places])]  # noqa: E731
    t = Tracker(_model(), conf_thres=0.5)
    assert boxes(t, small_, large, small_) == [list(small_)] * 3
    assert boxes(t, large, large, large, large)[-1] == list(large)
    t = Tracker(_model("detect"), conf_thres=0.5)
    assert boxes(t, small_, far, small_, far) == [list(small_)] * 4 and boxes(t, far) == [list(far)]
    raw = Tracker(_model(), conf_thres=0.5, steady=False)  # each look its own
    r, = _play(raw, [[_find(small_), _find(far, 1)]])
    assert r["masks"].shape == (2, *HW) and r["masks"][0, 30:60, 40:80].all() and r["masks"][0].sum() == 1200 and boxes(raw, large) == [list(large)]


@pytest.mark.parametrize("family", FAMILIES)
def test_another_picture_takes_the_places_and_not_who_is_who(family):
    at = (40, 30, 80, 60)
    t = Tracker(_model(family), conf_thres=0.5, by_place=["class"])
    _play(t, [[_find(at)]] * 3)
    assert t(_scene(seed=5), look=False)["num_detections"] == 0  # a cut
    assert t(_scene(seed=5), finds=_finds(t.model, [_find((10, 10, 40, 40))]))["track_ids"].tolist() == [0]
    assert t(_scene(seed=5)[:, :100], look=False)["num_detections"] == 0  # a frame of another shape
    with pytest.raises(ValueError, match="a frame is"):
        t(np.zeros((120, 160), np.uint8))


@pytest.mark.parametrize("family", FAMILIES)
def test_what_is_seen_and_not_believed_is_a_doubt(family):
    """A find of 0.3 look after look (at 0.5) is a doubt at the fourth, in a place where nothing is shown; believed in the end, it keeps its number."""
    sure, doubt = _find((10, 10, 50, 50), 0), _find((90, 60, 130, 100), 1, score=0.3)
    within = _find((12, 12, 30, 48), 2, kind=1, score=0.3)  # in what is shown: it says nothing new
    t = Tracker(_model(family), conf_thres=0.5, doubts=True)
    out = _play(t, [[sure, doubt, within]] * 6)
    assert _ids(out) == [[0]] * 6 and [r["doubts"]["track_ids"].tolist() for r in out] == [[]] * 3 + [[1]] * 3
    assert (out[5]["doubts"]["boxes"] - torch.tensor([[90, 60, 130, 100]])).abs().max() <= 1.5
    assert [(row["track_id"], row["doubted"], row["shown"]) for row in t.inventory(doubts=True)] == [(1, 3, 0)]
    assert [row["track_id"] for row in t.inventory()] == [0] and t.inventory(doubts=True, least=4) == []
    assert t.where()["track_ids"].tolist() == [0, 1]
    last = _play(t, [[sure, SimpleNamespace(**{**vars(doubt), "score": 0.9})]] * 4)[-1]
    assert last["track_ids"].tolist() == [0, 1] and not len(last["doubts"]["track_ids"]) and not t.inventory(doubts=True)
    assert "doubts" not in _play(Tracker(_model(family), conf_thres=0.5), [[doubt]])[0]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_inventory_of_a_video(family):
    """What is listed, and one line for all that say the same."""
    a, b, c = _find((5, 5, 40, 40), 0), _find((60, 5, 100, 40), 1, score=0.95), _find((60, 60, 100, 100), 2, kind=2, side=0.1)
    t = Tracker(_model(family), conf_thres=0.5)
    assert t.inventory() == [] and t.where()["num_detections"] == 0
    _play(t, [[a, b, c]] + [[a, b]] * 4)
    rows = t.inventory()
    assert sorted((r["class_name"], r["attributes"]["side"], r["last"], r["shown"]) for r in rows) == [("a", "l", 4, 5), ("a", "l", 4, 5), ("c", "r", 0, 1)]
    lines = t.inventory(by=["class", "side"])
    assert [(r["class_name"], sorted(r["track_ids"]), r["first"]) for r in lines] == [("a", [0, 1], 0), ("c", [2], 0)]
    assert lines[0]["score"] == max(r["score"] for r in rows) and lines[0]["shown"] == 10
    assert [(r["class_name"], len(r["track_ids"])) for r in t.inventory(by=lambda row: row["attributes"]["kind"])] == [("a", 3)]
    assert [r["class_name"] for r in t.inventory(least=5)] == ["a", "a"]
    assert len(rows[0]["probs"]["class"]) == 4 and sum(rows[0]["probs"]["side"]) == pytest.approx(1)


# ------------------------------------------------------------------------------------------------ what is said of a place
@pytest.mark.parametrize("family", FAMILIES)
def test_what_was_said_of_a_place_stays_there(family):
    """Seen from afar, and then, twice as near, another find of that place, which says another class and another side."""
    far = _scene()
    near = cv2.warpAffine(far, np.float32([[0.5, 0, 40], [0, 0.5, 30]]), HW[::-1], flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC)
    half = cv2.warpAffine(far, np.float32([[0.75, 0, 20], [0, 0.75, 15]]), HW[::-1], flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC)
    finds = [[_find((70, 50, 90, 70), 0, kind=1, score=0.6, side=0.9)], [], [_find((60, 40, 100, 80), 1, kind=0, side=0.1), _find((0, 0, 20, 20), 2, kind=0, side=0.1)]]

    def play(**kw):
        t = Tracker(_model(family), conf_thres=0.5, one_place=False, **kw)
        return t, [t(f, finds=_finds(t.model, x)) for f, x in zip((far, half, near), finds)][-1]

    plain, place, side = (play(**kw)[1] for kw in ({}, dict(by_place=["class", "side"]), dict(by_place=["side"])))
    assert len({tuple(r["track_ids"].tolist()) for r in (plain, place, side)}) == 1 and torch.equal(plain["boxes"], place["boxes"])
    assert plain["classes"].tolist() == [0, 0] and place["classes"].tolist() == [1, 0] and side["classes"].tolist() == [0, 0]
    assert [r["aux"]["side"]["ids"].tolist() for r in (plain, place, side)] == [[1, 1], [0, 1], [0, 1]]
    assert place["aux"]["kind"]["ids"].tolist() == [0, 0]  # not of the place: its own
    assert 0.6 < place["class_probs"][0, 1] < 0.6 * 4 / (0.6 * 4 + 0.9) + 0.05  # by the score over the size, less where the motion is not sure
    t, _ = play(by_place=["class"])
    t(_scene(seed=5), look=False)
    assert t._map.cells is None  # another picture


# ------------------------------------------------------------------------------------------------ a video that is over
@pytest.mark.parametrize("family", FAMILIES)
def test_a_video_that_is_over_shows_what_it_had_in_all_its_frames(family, monkeypatch):
    """One seen at first hardly, then not for two looks, and sure otherwise, and a reflection that one look was sure of."""
    at, flash = (20, 30, 50, 60), (90, 70, 120, 100)
    scores = [0.3, 0.9, None, None, 0.9, 0.9, 0.9]
    looks = [[] if s is None else [_find(at, score=s, side=0.9 if k < 5 else 0.3)] for k, s in enumerate(scores)]
    looks[3] = [_find(flash, 1, score=0.8)]
    now = _play(Tracker(_model(family), conf_thres=0.5, window=4), looks, 3)
    given = iter(looks)
    monkeypatch.setattr(Tracker, "see", lambda self, frame: _finds(self.model, [
        SimpleNamespace(**{**vars(f), "place": tuple(v + 3 * self.looks * (i % 2 == 0) for i, v in enumerate(f.place))}) for f in next(given)]))
    t = Tracker(_model(family), conf_thres=0.5, window=4)
    out = list(t.whole(_scene(3 * k) for k in range(7)))
    assert _ids(now) != _ids(out) == [[]] + [[0]] * 6  # from the first look that was sure of it
    assert [r["carried"].tolist() for r in out[1:]] == [[False], [True], [True], [False], [False], [False]]
    for k, r in enumerate(out[1:], 1):
        assert torch.equal(r["scores"], out[1]["scores"]) and torch.equal(r["aux"]["side"]["probs"], out[1]["aux"]["side"]["probs"])
        assert (r["boxes"] - torch.tensor([[20.0 + 3 * k, 30, 50 + 3 * k, 60]])).abs().max() <= 1.5 and r["frame"] == k == r["looked"]
    row, = t.inventory()
    assert (row["track_ids"], row["shown"], row["score"]) == ([0], 6, pytest.approx(out[1]["scores"].item()))
    for wrong in (dict(steady=False), dict(live=8)):
        with pytest.raises(ValueError, match="whole"):
            next(Tracker(_model(family), **wrong).whole([_scene()]))


# ------------------------------------------------------------------------------------------------ the model and the tracker
@pytest.mark.parametrize("family", FAMILIES)
def test_a_look_gives_what_predict_gives(family):
    """The boxes, the scores and the embeddings of ``predict``, and its masks on the grid; the same result by ``finds``."""
    m, frame = _model(family), _scene()
    t, kw = Tracker(m, conf_thres=0.05, max_det=6, amp=False, same_iou=1), dict(device="cpu", imgsz=112, max_det=6, amp=False, embed=True)
    a, b = t.see(frame), predict_batch(m, [frame], conf_thres=t.least, **kw)[0]
    assert len(a["scores"]) == 6 and torch.equal(a["classes"], b["classes"]) and torch.allclose(a["scores"], b["scores"], atol=1e-4)
    assert torch.allclose(a["boxes"], b["boxes"], atol=1.5) and torch.allclose(a["embed"], b["embed"], atol=1e-4)
    if family == "instance":
        assert a["masks"].shape == (6, *HW) and a["masks"].dtype == torch.uint8 and ((a["masks"] > 127) == b["masks"]).float().mean() > 0.97
    plain = Tracker(m, conf_thres=0.05, max_det=6, amp=False, same_iou=1)
    for k in range(3):
        x, y = t(_scene(k)), plain(_scene(k), finds=predict_batch(m, [_scene(k)], conf_thres=t.least, **kw)[0])
        assert x["num_detections"] and torch.equal(x["track_ids"], y["track_ids"]) and torch.allclose(x["scores"], y["scores"], atol=1e-4)
    raw = Tracker(m, conf_thres=0.05, max_det=6, amp=False, steady=False, same_iou=1, window=1)(frame)  # and with its own masks
    key = "boxes" if family == "detect" else "masks"
    assert raw["num_detections"] == 6 and all((raw[key][k] == b[key]).flatten(1).all(1).any() for k in range(6))


@pytest.mark.parametrize("family", FAMILIES)
def test_outlines_in_place_of_masks(family):
    for steady in (True, False):
        t = Tracker(_model(family), conf_thres=0.5, polygons=True, steady=steady)
        r, = _play(t, [[_find((40, 30, 80, 60)), _find((100, 70, 140, 100), 1)]])
        assert "masks" not in r and r["boxes"].shape == (2, 4)
        if family == "instance":
            lines = r["polygons"]
            assert [len(x) for x in lines] == [1, 1] and np.abs(np.r_[lines[0][0].min(0), lines[0][0].max(0)] - [40, 30, 80, 60]).max() <= 1
        else:
            assert "polygons" not in r


@pytest.mark.parametrize("family", FAMILIES)
def test_live_no_frame_waits_for_the_model(family):
    """A look that lasts for three frames: each frame comes back at once with what the last one that ended said, where it is now, and one that
    came to an error says so at the next frame."""
    go, said = threading.Semaphore(0), []

    class Slow(Tracker):
        def see(self, frame):
            at = next(k for k in range(9) if (frame == _scene(4 * k)).all())  # none is half another
            if at:
                assert go.acquire(timeout=20)
            if at == 7:
                raise RuntimeError("no more")
            said.append(at)
            return _finds(self.model, [_find((20 + 4 * at, 30, 60 + 4 * at, 60))])

    t = Slow(_model(family), conf_thres=0.5, live=1e6)
    camera, out = np.empty((*HW, 3), np.uint8), []
    for k in range(8):
        camera[:] = _scene(4 * k)  # a camera that writes over its last frame
        if k in (4, 7):  # the look at the frame 1 ends now, and that at the frame 4
            go.release()
            t._job[0].result()
        out.append(t(camera))
    assert said == [0, 1, 4] and [r["looked"] for r in out] == [0, 0, 0, 0, 1, 1, 1, 4] and [r["frame"] for r in out] == list(range(8))
    for k, r in enumerate(out):
        assert (r["boxes"] - torch.tensor([[20.0 + 4 * k, 30, 60 + 4 * k, 60]])).abs().max() <= 2 and r["track_ids"].tolist() == [0], k
    go.release()
    with pytest.raises(RuntimeError, match="no more"):
        t._job[0].exception()
        t(camera)
    t.reset()
    assert t(_scene())["looked"] == 0 and t.inventory()[0]["shown"] == 1
    assert t(_scene(), look=False)["looked"] == 0 and t._job is None  # not this one
    for bad in (0, True):
        with pytest.raises(ValueError, match=f"live={bad}"):
            Tracker(_model(family), live=bad)


def test_live_looks_no_more_than_so_many_times_a_second(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter))
    monkeypatch.setattr(Tracker, "see", lambda self, frame: _finds(self.model, []))
    t = Tracker(_model(), live=8)
    for _ in range(60):  # two seconds at 30 a second
        t(_scene())
        if t._job is not None:
            t._job[0].result()
        clock[0] += 1 / 30
    assert 15 <= t.looks <= 17


def test_a_look_can_be_another():
    """``see`` overridden: the finds scored by other means, and a look that could not be: what is on goes on."""
    class Mine(Tracker):
        busy = False

        def see(self, frame):
            if self.busy:
                return None
            finds = super().see(frame, conf_thres=0.0, score="class")
            finds["scores"] = torch.where(finds["query_idx"] == finds["query_idx"][0], 0.9, 0.0)
            return finds

    t = Mine(_model(), conf_thres=0.5, amp=False)
    assert t(_scene())["scores"].tolist() == pytest.approx([0.6])
    t.busy = True
    r = t(_scene(2))
    assert r["num_detections"] == 1 and (r["looked"], r["frame"], t.looks) == (0, 1, 1)


# ------------------------------------------------------------------------------------------------ the photo from before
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
        now = small(frame)
        v.move(None if before is None else Motion(before, now))
        beside, new = v.next(now.shape)
        chosen.append(None if beside is None else beside.said)
        if new is not None:
            new.said = name
        before = now

    path = [1.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0]
    for k, times in enumerate(path):
        look(_near(times), k)
    assert chosen[:4] == [None] * 4 and chosen[5:] == [0] * 4  # the first one, as soon as it is wide enough
    whole, last = v._kept[0], v._kept[-1]
    assert abs(whole.wider - 2.0) < 0.05 and whole.holds() > 0.99 and [w.said for w in v._kept] == [0, 2, 4, 6, 8]
    assert abs(whole.to @ [160, 120, 1] - [160, 120, 1]).max() < 4 and last.wider == 1  # the middle is where it was
    for k in range(1, 9):  # away to a side of it, as near: what is there was not in that photo's middle, but it was in it
        look(_near(2.0, at=(0.5 + 0.05 * k, 0.5)), 100 + k)
    assert chosen[-1] == 0 and len(v._kept) == views._MOST and v._kept[0].said == 0  # of the narrow ones, some went
    v.move(Motion(before, small(_scene(seed=2))))
    assert not v._kept  # another picture: forgotten
    monkeypatch.setattr(views, "_OLD", 3)
    for k in range(8):
        look(_near(1.0, seed=2), 300 + k)
    assert all(w.age <= 3 for w in v._kept)
    assert abs(Motion(*[small(_near(1.0))] * 2).whole - np.eye(3)).max() < 1e-3  # still


@pytest.mark.parametrize("family", FAMILIES)
def test_a_wide_tracker_sees_a_close_up_with_the_photo_from_before(family, monkeypatch):
    model = _build(family, xview={"max_views": 2})
    model.init_xview()
    for sub in model.eomt.xview:
        torch.nn.init.normal_(sub.gate.bias)
        torch.nn.init.normal_(sub.patch_gate.bias)
    frames, seen, run = [_near(times) for times in (1.0, 1.2, 1.5, 1.8)], [], type(model).forward

    def forward(self, x, **more):
        seen.append((x, more, run(self, x, **more)))
        return seen[-1][-1]

    monkeypatch.setattr(type(model), "forward", forward)
    for live in (None, 1e6):
        seen.clear()
        t = Tracker(model, conf_thres=0.0, amp=False, wide=True, live=live)
        for f in frames:
            t(f)
            if t._job is not None:
                t._job[0].result()
        assert [len(more.get("beside", ())) for _, more, _ in seen] == [0, 0, 1, 1]  # with the first, once it is much wider
        assert ["keep" in more for _, more, _ in seen] == [True, False, False, False]
        with torch.no_grad():  # it is the model given that photo
            pair = run(model, seen[3][0], beside=[run(model, seen[0][0], keep=True)["kept"]])
            alone = run(model, seen[3][0])
        assert torch.allclose(pair["class_queries_logits"], seen[3][-1]["class_queries_logits"], atol=1e-5)
        assert not torch.allclose(alone["class_queries_logits"], pair["class_queries_logits"], atol=1e-4)
    t.reset()
    t(frames[3])
    assert "beside" not in seen[-1][1]  # it forgot
    with pytest.raises(ValueError, match="one photo at a time"):
        Tracker(_model(family), wide=True)


# ------------------------------------------------------------------------------------------------ a source of frames
@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "m.pt"
    save_checkpoint(wrap_checkpoint(_build().state_dict(), size="s", nc=4, imgsz=112, names=list("abcd")), path)
    return str(path)


def test_track_takes_a_file_a_folder_a_list_and_any_frames(checkpoint, tmp_path):
    m, kw = EoMT(checkpoint, device="cpu"), dict(conf_thres=0.05, max_det=3, verbose=False)
    frames = [_scene(3 * k) for k in range(6)]
    (tmp_path / "photos").mkdir()
    film = cv2.VideoWriter(str(tmp_path / "film.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 12, HW[::-1])
    for k, f in enumerate(frames):
        Image.fromarray(f).save(tmp_path / "photos" / f"{k}.png")
        film.write(f[..., ::-1])
    film.release()
    want = list(m.track(frames, **kw))
    assert [r["frame"] for r in want] == list(range(6)) and want[-1]["num_detections"]
    for source in (tmp_path / "photos", str(tmp_path / "photos"), [str(p) for p in sorted((tmp_path / "photos").iterdir())], iter(frames), (f for f in frames)):
        got = list(m.track(source, **kw))
        assert _ids(got) == _ids(want) and all(torch.equal(a["masks"], b["masks"]) for a, b in zip(got, want))
    video = m.track(tmp_path / "film.avi", plot=True, save=tmp_path / "drawn", every=2, **kw)
    assert video.inventory() == []
    out = list(video)
    assert len(out) == 6 and [r["looked"] for r in out] == [0, 0, 2, 2, 4, 4] and len(video.inventory()) == len(video.tracker.inventory()) > 0
    drawn = cv2.VideoCapture(out[0]["plot_path"])
    assert (drawn.get(cv2.CAP_PROP_FPS), drawn.get(cv2.CAP_PROP_FRAME_COUNT), drawn.get(cv2.CAP_PROP_FRAME_WIDTH)) == (12, 6, 160)
    assert Path(out[0]["plot_path"]) == tmp_path / "drawn" / "film.mp4"
    with pytest.raises(FileNotFoundError, match="no video"):
        next(m.track(tmp_path / "none.mp4", **kw))


def test_track_sees_a_video_to_its_end_first(checkpoint, tmp_path):
    m, kw = EoMT(checkpoint, device="cpu"), dict(conf_thres=0.05, max_det=3, verbose=False, save=tmp_path)
    frames = [_scene(3 * k) for k in range(4)]
    video = m.track(frames, whole=True, plot=True, **kw)
    out = list(video)
    assert len(out) == 4 and {tuple(r["track_ids"].tolist()) for r in out} == {tuple(row["track_id"] for row in video.inventory() if row["shown"])}
    assert Path(out[0]["plot_path"]).stat().st_size
    assert m.track(frames, whole=True, every=2, **kw).run().inventory()
    for bad, error in ((dict(every=0), "every=0"), (dict(every=2, steady=False), "every=2"), (dict(whole=True, live=8), "whole")):
        with pytest.raises(ValueError, match=error):
            m.track(frames, **{**kw, **bad}).run()
    with pytest.raises(ValueError, match="twice"):
        m.track(iter(frames), whole=True, plot=True, **kw)
    stopped = m.track(frames, plot=True, **{**kw, "save": tmp_path / "part"})
    next(stopped)
    stopped.close()
    assert (tmp_path / "part" / "video.mp4").stat().st_size and not list(stopped)


def test_a_tracker_of_ones_own(checkpoint):
    """``eomt.Tracker``, over a source too, and what it says no to."""
    m = EoMT(checkpoint, device="cpu")
    assert eomt.Tracker is Tracker and isinstance(m.tracker(window=4), Tracker) and m.tracker(window=4).window == 4

    class Mine(eomt.Tracker):
        def see(self, frame):
            return _finds(self.model, [_find((40, 30, 80, 60))])

    assert _ids(track(Mine(m, conf_thres=0.5), [_scene()] * 2, verbose=False)) == [[0], [0]]
    full = _model()
    for wrong, error in ((dict(window=0), "window=0"), (dict(max_gap=0), "max_gap=0"), (dict(same_iou=0), "same_iou"), (dict(by_place="class"), "by_place"),
                         (dict(by_place=["color"]), "by_place"), (dict(one_place="color"), "one_place"), (dict(states=["color"]), "states"),
                         (dict(live=8, steady=False), "steady=False"), (dict(score="best"), "score")):
        with pytest.raises(ValueError, match=error):
            Tracker(full, **wrong)
    with pytest.raises(ValueError, match="embed"):
        Tracker(full)(_scene(), finds=predict_batch(full, [_scene()], device="cpu", imgsz=112)[0])


def test_a_frame_drawn(checkpoint):
    t = Tracker(_model(), conf_thres=0.5)
    r, = _play(t, [[_find((40, 30, 80, 60))]])
    drawn = np.asarray(t.draw(_scene(), r, draw_boxes=False))
    assert (drawn != _scene()).any(-1).sum() == r["masks"].sum() and t.draw(Image.fromarray(_scene()), r, show_scores=False).size == (160, 120)
