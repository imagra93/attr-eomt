"""Video: clips made of photos, the memory of the frame before, identities through a clip, the tracker. CPU, no network."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from eomt import EoMT
from eomt.box_loss import box_cxcywh_to_xyxy
from eomt.data.clips import CocoClips, VideoConfig, collate_clips
from eomt.engine.predict import predict_image
from eomt.engine.video import ClipScores, Tracker, clip_metric_keys, evaluate_clips, track
from eomt.loss import match_clips
from eomt.model import build_model
from eomt.serialization import save_checkpoint, wrap_checkpoint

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


@pytest.mark.parametrize("family", FAMILIES)
def test_a_clip_is_its_frames_one_after_another(family):
    m = _remember(_model(family)).eval()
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


def test_clips_with_a_seed_are_the_same_each_time(data):
    ds = CocoClips(*data, imgsz=112, seed=0, limit=2, video={"paste_prob": 1.0, "occlude_prob": 1.0})
    assert len(ds) == 2
    a, b = ds[1], ds[1]
    assert all(torch.equal(p[0], q[0]) and torch.equal(p[1], q[1]) for p, q in zip(a, b))
    assert max(int(f[5].max()) for i in range(2) for f in ds[i] if len(f[5])) > 1  # what was pasted has an identity too
    with pytest.raises((ValueError, TypeError)):
        VideoConfig(frames=0)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_checkpoint_keeps_the_memory(family, tmp_path):
    m = _remember(_model(family))
    save_checkpoint(wrap_checkpoint(m.state_dict(), size="s", nc=2, imgsz=112, names=["a", "b"], propagate=True,
                                    family="detect" if family == "detect" else "eomt", box_maps=family == "detect" or None), tmp_path / "v.pt")
    EoMT(str(tmp_path / "v.pt"), device="cpu").save(tmp_path / "again.pt")
    again = EoMT(str(tmp_path / "again.pt"), device="cpu").model
    assert again.propagate and torch.equal(again.eomt.propagate.weight, m.eomt.propagate.weight)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_tracker_gives_a_frame_what_predict_gives_a_photo(family, data):
    frames = [Image.open(p).convert("RGB") for p in sorted(data[0].iterdir())]
    m = _model(family).eval()  # a memory at 0
    kw = {"conf_thres": 0.0, "max_det": 5}
    results = list(track(m, frames, verbose=False, **kw))
    for t, (r, f) in enumerate(zip(results, frames)):
        p = predict_image(m, f, device="cpu", imgsz=112, **kw)
        assert r["frame"] == t and torch.equal(r["classes"], p["classes"]) and torch.allclose(r["scores"], p["scores"], atol=1e-4)
        assert len(r["track_ids"]) == len(r["classes"]) == len(set(r["track_ids"].tolist()))
    who = {}  # one identity per query
    for r in results:
        for q, i in zip(r["query_idx"].tolist(), r["track_ids"].tolist()):
            assert who.setdefault(q, i) == i
    with pytest.raises(ValueError, match="mode='video'"):
        Tracker(_model(family, propagate=False))


def test_an_identity_ends_after_a_gap_and_a_reset_forgets():
    t = Tracker(_model(), max_gap=2)
    seen = []
    for frame, queries in ((0, [4, 9]), (2, [4]), (3, [9]), (4, [4])):
        t.frame = frame
        seen.append([t._id(q) for q in queries])
    assert seen == [[0, 1], [0], [2], [0]]  # 9 was away for 3 frames
    x = Image.new("RGB", (80, 60))
    m = _remember(t.model)
    t = Tracker(m, conf_thres=0.0, max_det=5)
    first, second = t(x), t(x)
    assert not torch.allclose(first["scores"], second["scores"])
    t.reset()
    assert torch.equal(first["scores"], t(x)["scores"])


def test_clip_scores_by_hand():
    s = ClipScores()
    hit = np.eye(2)
    s.add([5, 6], [0, 1], hit)
    s.add([6, 5], [0, 1], hit)  # both found, each at the other's query
    s.add([6], [0, 1, 2], np.array([[1.0, 0, 0]]))  # one comes in and is not found
    s.close()
    m = s.metrics(s.n)
    assert s.n["tp"] == 5 and m["f1"] == pytest.approx(10 / 12) and m["kept"] == pytest.approx(1 / 3) and m["new"] == 0
    assert m["idf1"] == pytest.approx(2 * 3 / 12)  # 0 with 6 (twice), 1 with 5 (once)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_score_of_clips(family, data):
    ds = CocoClips(*data, imgsz=112, boxes=family == "detect", seed=0, augment=False, video={"frames": 3})
    out = evaluate_clips(_model(family), ds, device="cpu", num_workers=0, conf_thres=0.0, max_det=20, verbose=False)
    assert list(out) == clip_metric_keys()
    for k in ("idf1", "f1", "kept", "new"):  # a memory at 0: a clip is its photos
        assert out[f"clips/{k}"] == pytest.approx(out[f"clips/{k}_alone"], nan_ok=True)
    with pytest.raises(ValueError, match="CocoClips"):
        evaluate_clips(_model(family), CocoClips(*data, imgsz=112, boxes=family != "detect"), device="cpu")
