"""The score a detection is kept and ranked by (``inference.score``). CPU, no network."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from eomt import EoMT
from eomt.config import INFERENCE_DEFAULTS, SCORES
from eomt.postprocess import postprocess_instance, query_scores
from eomt.serialization import load_raw

from test_augment import _mini_coco  # noqa: E402  (tests/ is on sys.path)

IMGSZ = 140  # 14 * 10 -> a tiny patch grid keeps the tests fast
NC = 3


def _logits(q=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(q, NC + 1, generator=g), torch.randn(q, 10, 10, generator=g), torch.randn(q, generator=g)


def test_the_default_score_is_what_it_was():
    cl, ml, ql = _logits()
    p = cl.softmax(-1)[:, :-1].max(-1).values
    assert INFERENCE_DEFAULTS["score"] == "quality" == SCORES[0]
    scores, classes = query_scores(cl, ml, ql)
    assert torch.equal(scores, p * ql.sigmoid()) and torch.equal(classes, cl[:, :-1].argmax(-1))
    assert torch.equal(scores, query_scores(cl, ml, ql, score="quality", iou_aware=True)[0])
    prob = ml.sigmoid()  # without a quality head: the mask's mean probability inside itself
    inside = prob > 0.5
    mean_inside = (prob * inside).flatten(1).sum(1) / (inside.flatten(1).sum(1) + 1e-6)
    assert torch.equal(query_scores(cl, ml, None)[0], p * mean_inside)


def test_class_and_presence_scores():
    cl, ml, ql = _logits()
    p = cl.softmax(-1)[:, :-1].max(-1).values
    q = ql.sigmoid()
    for quality in (ql, None):
        assert torch.equal(query_scores(cl, ml, quality, score="class")[0], p)
        assert torch.equal(query_scores(cl, ml, quality, score="class", iou_aware=True)[0], p)
        assert torch.equal(query_scores(cl, ml, quality, score="presence")[0], p)  # a class target of 1: p is the presence
    presence = query_scores(cl, ml, ql, score="presence", iou_aware=True)[0]
    assert torch.allclose(presence, (2 * p / (1 + q)).clamp(max=1))
    assert bool((presence >= p).all()) and float(presence.max()) <= 1.0
    assert torch.equal(query_scores(cl, ml, None, score="presence", iou_aware=True)[0], p)  # no predicted IoU to take out
    # the class head sure of a query whose mask is predicted poor: p above (1 + q) / 2, capped at 1
    sure = torch.tensor([[9.0, 0.0, 0.0, -9.0]])
    assert float(query_scores(sure, ml[:1], torch.tensor([-6.0]), score="presence", iou_aware=True)[0]) == 1.0
    with pytest.raises(ValueError, match="score"):
        query_scores(cl, ml, ql, score="objectness")


def test_which_models_have_the_iou_in_their_class_target():
    from types import SimpleNamespace

    from eomt.postprocess import is_iou_aware

    assert is_iou_aware(SimpleNamespace(loss_weights={"iou_aware_cls": True, "mal_gamma": 0.0}))
    assert not is_iou_aware(SimpleNamespace(loss_weights={"iou_aware_cls": False}))
    assert not is_iou_aware(SimpleNamespace(loss_weights={"iou_aware_cls": True, "mal_gamma": 1.5}))  # IoU ** gamma
    assert not is_iou_aware(SimpleNamespace()) and not is_iou_aware(SimpleNamespace(loss_weights=None))  # a wrapper


def test_postprocess_keeps_and_ranks_by_the_score():
    cl, ml, ql = _logits(q=12, seed=3)
    out = {"class_queries_logits": cl[None], "masks_queries_logits": ml[None], "quality_logits": ql[None]}
    p = cl.softmax(-1)[:, :-1].max(-1).values
    base = postprocess_instance(out, 0.0, (20, 20), max_det=12)
    by_class = postprocess_instance(out, 0.0, (20, 20), max_det=12, score="class")
    assert torch.equal(base["scores"], (p * ql.sigmoid())[base["query_idx"]])
    assert torch.equal(by_class["scores"], p[by_class["query_idx"]])
    assert bool((by_class["scores"][:-1] >= by_class["scores"][1:]).all())  # highest first, by the score asked for
    assert sorted(base["query_idx"].tolist()) == sorted(by_class["query_idx"].tolist())  # the same queries, reordered
    assert not torch.equal(base["query_idx"], by_class["query_idx"])
    # the threshold cuts the score asked for
    thr = float(p.sort().values[6])
    kept = postprocess_instance(out, thr, (20, 20), max_det=12, score="class")
    assert kept["num_detections"] == int((p >= thr).sum()) > postprocess_instance(out, thr, (20, 20), max_det=12)["num_detections"]


@pytest.fixture(scope="module")
def photo():
    return np.random.default_rng(0).integers(0, 255, (90, 120, 3), dtype=np.uint8)


def _queries(model, photo):
    """The class probability and the predicted mask IoU of every query of ``photo``."""
    from eomt.preprocess import preprocess_numpy

    chw, _ = preprocess_numpy(photo, IMGSZ, letterbox=bool(getattr(model, "preprocess_letterbox", True)),
                              mean=getattr(model, "pixel_mean", None), std=getattr(model, "pixel_std", None))
    with torch.no_grad():
        out = model(torch.as_tensor(chw)[None])
    return out["class_queries_logits"][0].float().softmax(-1)[:, :-1].max(-1).values, out["quality_logits"][0].float().sigmoid()


@pytest.mark.parametrize("aware", [True, False])
def test_predict_scores_by_name(photo, aware):
    torch.manual_seed(0)
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ, loss_weights={"iou_aware_cls": aware})
    assert m.model.loss_weights["iou_aware_cls"] is aware
    p, q = _queries(m.model, photo)
    res = {s: m.predict(photo, conf_thres=0.0, max_det=500, score=s, amp=False)[0] for s in SCORES}
    default = m.predict(photo, conf_thres=0.0, max_det=500, amp=False)[0]
    assert torch.equal(default["scores"], res["quality"]["scores"]) and torch.equal(default["query_idx"], res["quality"]["query_idx"])
    for name, expected in (("quality", p * q), ("class", p), ("presence", (2 * p / (1 + q)).clamp(max=1) if aware else p)):
        r = res[name]
        assert torch.allclose(r["scores"], expected[r["query_idx"]], atol=1e-5), name
        assert bool((r["scores"][:-1] >= r["scores"][1:]).all()), name
    with pytest.raises(ValueError, match="score"):
        m.predict(photo, score="objectness")


def test_the_checkpoint_saves_the_score_and_a_call_overrides_it(tmp_path, photo):
    from eomt.serialization import save_checkpoint, wrap_checkpoint

    torch.manual_seed(0)
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ)
    src = tmp_path / "m.pt"
    save_checkpoint(wrap_checkpoint(m.model.state_dict(), size="s", nc=NC, imgsz=IMGSZ, letterbox=True,
                                    loss_weights=dict(m.model.loss_weights),
                                    inference={"conf_thres": 0.0, "max_det": 500, "score": "class"}), src)
    loaded = EoMT(src, device="cpu")
    assert load_raw(src)["inference"]["score"] == "class" and loaded.model.inference["score"] == "class"
    p, q = _queries(loaded.model, photo)
    saved = loaded.predict(photo, amp=False)[0]  # the checkpoint's score, threshold and cap
    assert torch.allclose(saved["scores"], p[saved["query_idx"]], atol=1e-5)
    asked = loaded.predict(photo, score="quality", amp=False)[0]
    assert torch.allclose(asked["scores"], (p * q)[asked["query_idx"]], atol=1e-5)
    again = tmp_path / "again.pt"
    loaded.save(again)  # carried on by save()
    assert load_raw(again)["inference"] == {"conf_thres": 0.0, "max_det": 500, "score": "class"}


def test_tta_and_sets_take_the_score(photo):
    from eomt.engine.predict import predict_image, predict_set

    torch.manual_seed(0)
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ, loss_weights={"iou_aware_cls": True}).model
    image = Image.fromarray(photo)
    kw = dict(device=torch.device("cpu"), imgsz=IMGSZ, conf_thres=0.0, max_det=500, amp=False)
    p, q = _queries(m, photo)
    for name, expected in (("quality", p * q), ("class", p), ("presence", (2 * p / (1 + q)).clamp(max=1))):
        one = predict_set(m, [image], score=name, **kw)[0]
        assert torch.allclose(one["scores"], expected[one["query_idx"]], atol=1e-5), name
    # merged over the views of a TTA, the scores are still the score asked for: the class probability is never
    # below the class probability times a mask score
    tta = {s: predict_image(m, image, augment=True, score=s, **kw) for s in ("quality", "class")}
    assert tta["class"]["num_detections"] and float(tta["class"]["scores"].max()) > float(tta["quality"]["scores"].max())


def test_val_ranks_by_the_score_asked_for(tmp_path):
    import yaml

    img_dir, jf = _mini_coco(tmp_path)
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp_path), "train_images": img_dir.name, "train_json": jf.name,
                                    "val_images": img_dir.name, "val_json": jf.name}))
    torch.manual_seed(0)
    m = EoMT("s", device="cpu", pretrained=False, nc=1, imgsz=112, loss_weights={"iou_aware_cls": True})  # the data's one class
    seen = []
    import eomt.engine.validate as V

    real = V.postprocess_instance

    def spy(*a, **kw):
        seen.append((kw.get("score"), kw.get("iou_aware")))
        return real(*a, **kw)

    V.postprocess_instance = spy
    try:
        base = m.val(str(data), batch=2, workers=0, attributes=False)
        named = m.val(str(data), batch=2, workers=0, attributes=False, score="presence")
    finally:
        V.postprocess_instance = real
    assert set(seen[: len(seen) // 2]) == {("quality", True)} and set(seen[len(seen) // 2 :]) == {("presence", True)}
    assert set(base) == set(named) and "segm/mAP" in named
    with pytest.raises(ValueError, match="score"):
        m.val(str(data), score="objectness")
    with pytest.raises(ValueError, match="one by one"):
        m.val(str(data), score="class", multiview=True)


def test_what_a_photo_has_is_counted_by_its_labels():
    from eomt.config import AuxHeadSpec
    from eomt.engine.validate import _found_labels, _instance_labels, _label_hits, _photo_metrics

    side, wear = AuxHeadSpec("side", 3), AuxHeadSpec("wear", 5, applies_to={1})
    labels = _instance_labels([0, 1, 1], {"side": [2, 0, -100], "wear": [4, 3, -100]}, [side, wear])
    assert labels == [(0, 2, -1), (1, 0, 3), (1, -100, -100)]  # a head outside its classes says nothing of them
    assert _found_labels([(0, 1), (0, 2), (0, 1)], [0.2, 0.5, 0.9]) == {(0, 1): 0.9, (0, 2): 0.5}
    # two instances of one label are one thing to find
    assert _label_hits({(0, 1): 0.9, (0, 2): 0.8, (1, 1): 0.3}, [(0, 1), (0, 1), (1, 1)]) == ([(0.9, True), (0.8, False), (0.3, True)], 2)
    # an attribute nobody annotated: any value is right, once; another one is neither right nor wrong
    assert _label_hits({(0, 1): 0.9, (0, 2): 0.8, (1, 1): 0.3}, [(0, -100)]) == ([(0.9, True), (0.3, False)], 1)
    # it may be what another instance of the photo already is: nothing more to find
    assert _label_hits({(0, 1): 0.9, (0, 2): 0.8}, [(0, -100), (0, 1)]) == ([(0.9, True)], 1)
    assert _label_hits({(0, 2): 0.8}, [(0, -100), (0, 1)]) == ([], 1)
    # what a crowd region explains takes no part
    assert _label_hits({(0, 1): 0.9, (1, 1): 0.4}, [], [(0, 1)]) == ([(0.4, False)], 0)
    # over the photos, at the score of the best F1
    m = _photo_metrics([([(0.9, True), (0.2, False)], 1), ([(0.7, True), (0.6, False), (0.5, True)], 3)])
    assert m == {"f1": pytest.approx(0.75), "precision": 0.75, "recall": 0.75, "conf": pytest.approx(0.35)}
    assert _photo_metrics([([], 0)])["f1"] == 0.0


def test_what_a_subject_has_is_what_its_photos_have_between_them():
    from eomt.engine.validate import _subject_counts

    photos = [("a", {(0, 1): 0.4, (1, 1): 0.6}, [(0, 1)], []), ("b", {(0, 1): 0.7}, [], []),
              ("a", {(0, 1): 0.9}, [(0, 1), (2, 1)], []), ("a", {}, [(1, -100)], [])]
    a, b = _subject_counts(photos)
    assert a == ([(0.9, True), (0.6, True)], 3)  # once each, at the photo that shows it best; (2, 1) is not found
    assert b == ([(0.7, False)], 0)  # of another subject: not there


def test_the_training_of_the_links_takes_the_detections_inference_keeps():
    import importlib

    trainer = importlib.import_module("eomt.engine.train")  # eomt.engine.train is also the function's name
    torch.manual_seed(0)
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ, loss_weights={"iou_aware_cls": True}).model
    cl, ml, ql = _logits()
    out = {"class_queries_logits": cl[None], "masks_queries_logits": ml[None], "quality_logits": ql[None]}
    matched = [(torch.tensor([2]), torch.tensor([0]))]
    quality, presence = (query_scores(cl, ml, ql, score=s, iou_aware=True)[0] for s in ("quality", "presence"))
    conf = float((quality.max() + presence.max()) / 2)  # no detection reaches it by one score, some do by the other
    assert not trainer._extra_negatives(m, out, matched, None, conf).any()
    kept = trainer._extra_negatives(m, out, matched, None, conf, "presence")[0]
    expected = presence >= conf
    expected[2] = False
    assert kept.any() and torch.equal(kept, expected)


def test_a_run_config_checks_the_score(tmp_path):
    from eomt.engine.train import train

    with pytest.raises(ValueError, match="score"):
        train(train_images=str(tmp_path), train_json=str(tmp_path / "none.json"), size="s", device="cpu",
              pretrained=False, inference={"score": "objectness"})
