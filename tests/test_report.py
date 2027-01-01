"""What a validation measures beyond the COCO metrics (the attributes inside the mAP, what a set of photos gains) and the
report it is drawn in, on cases small enough to count by hand."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import eomt.engine.validate as v
from eomt.plotting import best_row, compared, findings, plot_metrics_csv, write_report

KIND = SimpleNamespace(name="kind", regression=False, applies_to=None)
SIDE = SimpleNamespace(name="side", regression=False, applies_to={0})


def test_the_map_with_the_attributes_right():
    """Four instances, all found with the right box: what is wrong in an attribute is a miss and a false positive, one not
    annotated is right with any value, and a crowd region takes what lies in it."""
    boxes = [[0, 0, 20, 20], [30, 0, 20, 20], [60, 0, 20, 20], [0, 50, 20, 20]]
    images = [{"id": 1, "width": 100, "height": 100}]
    names = {0: "a"}
    want = [(0, 1, 0), (0, 1, 1), (0, -100, 0), (0, 1, 1)]
    said = [(0, 1, 0), (0, 0, 1), (0, 5, 0), (0, 1, 0)]  # kind: wrong in the second; side: in the last
    anns = [{"image_id": 1, "category_id": 1, "bbox": b, "area": 400, "attrs": w} for b, w in zip(boxes, want)]
    dets = [{"image_id": 1, "category_id": 1, "bbox": b, "score": 0.9 - i / 10, "attrs": s}
            for i, (b, s) in enumerate(zip(boxes, said))]
    variants = v._attr_variants([KIND, SIDE])
    assert variants == {"attrs": (1, 2), "attrs=kind": (1,), "attrs=side": (2,)} and not v._attr_variants([])
    assert v._attr_variants([KIND]) == {"attrs": (1,)}  # one head: every attribute is that one

    def score(ignore=None):
        classes = []
        coco = v._coco_gt(images, anns, names, ignore=ignore)
        labels = {i + 1: a["attrs"] for i, a in enumerate(anns)}
        return v._cocoeval(coco, [dict(d) for d in dets], [1], "bbox", False, labels=labels, variants=variants,
                           classes=classes), classes

    got, classes = score()
    assert got["bbox/mAP"] == pytest.approx(1) and classes[0]["instances"] == 4
    # precision 1, then 2/3, over recalls up to 1/4 and 2/4: 26 and 25 of COCO's 101 points
    assert got["attrs/bbox/mAP"] == pytest.approx((26 + 25 * 2 / 3) / 101) == classes[0]["AP_attrs"]
    assert got["attrs=kind/bbox/mAP"] == pytest.approx((26 + 50 * 3 / 4) / 101)
    assert got["attrs=side/bbox/mAP"] == pytest.approx(76 / 101)
    crowd, _ = score(ignore=lambda a: a["bbox"][0] == 30)  # the second, wrong: now it counts neither way
    assert crowd["attrs=kind/bbox/mAP"] == pytest.approx(1)


def test_a_rare_category_always_mistaken_shows_in_the_f1():
    got = v.confusion_metrics("kind", [[98, 0, 0], [2, 0, 0], [0, 0, 0]])  # the third is not in the data
    assert got["aux_acc/kind"] == 0.98 and got["aux_f1/kind"] == pytest.approx((196 / 198 + 0) / 2)
    assert all(math.isnan(x) for x in v.confusion_metrics("kind", np.zeros((2, 2))).values())


def test_the_interval_of_a_gain_is_over_the_subjects():
    before, after = [(5, 10)] * 50, [(6, 10)] * 50
    assert v.paired_gain(before, after) == pytest.approx((0.1, 0.1, 0.1))  # the same gain in every subject: no doubt of it
    gain, low, high = v.paired_gain([(5, 10)] * 50, [(10, 10), (2, 10)] * 25)
    assert gain == pytest.approx(0.1) and low < 0.05 and high > 0.15
    assert all(math.isnan(x) for x in v.paired_gain([], []))
    # the terms add up to the F1 of the labels found
    counts = [("s", [(0.9, True), (0.4, False)], 2), ("t", [(0.8, True)], 1)]
    best = v._photo_metrics([c[1:] for c in counts])
    terms = v._f1_terms(counts, best["conf"], ["s", "t"]).sum(0)
    assert terms[0] / terms[1] == pytest.approx(best["f1"])
    curve = v._score_curve([c[1:] for c in counts])
    assert curve["f1"][50] == pytest.approx(best["f1"]) and curve["recall"][0] == pytest.approx(2 / 3) and curve["f1"][100] == 0


def test_each_instance_followed_from_its_photo_to_its_set():
    """One instance in two photos and another in a single one: found, right and the same attributes, alone and with the set."""
    def case(i, others, alone, both):
        made = {"subject": "s", "item": 0, "id": i, "others": others}
        return {**made, **{m: x for m, x in (("alone", alone), ("set", both)) if x}}

    right, wrong = (0.9, (0, 1), (True,)), (0.9, (0, 2), (False,))
    low = (0.1, (0, 1), (True,))  # under the score it is listed from: not found
    cases = [case(7, 1, wrong, right), case(7, 1, right, right), case(-1, 0, low, right), case(8, 1, None, wrong)]
    details = {}
    got = v._score_cases(cases, {"alone": 0.5, "set": 0.5}, [KIND], "sets", details)
    get = lambda k: got[f"sets/instances/{k}"]  # noqa: E731
    assert get("found_linked_alone") == pytest.approx(2 / 3) and get("found_linked_set") == 1
    assert get("right_linked_alone") == pytest.approx(1 / 3) and get("right_linked_set") == pytest.approx(2 / 3)
    assert get("found_unlinked_alone") == 0 and get("right_unlinked_set") == 1
    assert get("fixed_linked") == pytest.approx(1 / 3) and get("broken_linked") == 0
    assert get("agree_alone") == 0 and get("agree_set") == 1
    assert got["sets/gain/right_linked"] == pytest.approx(1 / 3)
    assert details["by_head"]["kind"] == {"instances": 2, "alone": 1, "set": 2, "fixed": 1, "broken": 0}
    assert details["linked"] == {"both": 1, "fixed": 1, "broken": 0, "neither": 1} and set(details["by_photos"]) == {"0", "1"}
    none = v._score_cases(cases, {"alone": math.nan, "set": math.nan}, [KIND], "sets", {})  # nothing found at any score
    assert none["sets/instances/found_linked_set"] == 0


def test_a_low_detection_does_not_take_an_instance_from_a_high_one():
    iou = np.array([[0.9, 0.0], [0.6, 0.0], [0.0, 0.4]])
    assert v._ranked_pairs(iou, [0.1, 0.8, 0.7], 0.5) == [(1, 0)]
    assert v._ranked_pairs(np.zeros((2, 0)), [0.1, 0.8], 0.5) == []


def test_an_identity_votes_its_attributes():
    """One object read as 1 in two photos and as 0 in the third: three photos list two labels, its identity one."""
    def photo(label, probs, there):
        return {"labels": [label], "presence": [0.9], "unsure": [False], "probs": [np.array([probs]), np.array([[1.0, 0.0]])],
                "there": there}

    there = [(0, 1, 0)]
    recs = [photo((0, 1, 0), (0.1, 0.9), there), photo((0, 1, 0), (0.3, 0.7), there), photo((0, 0, 0), (0.6, 0.4), None)]
    recs[2]["there"] = there
    one = np.zeros(3, dtype=int)
    union, voted = v._whole_hits(recs, [KIND, SIDE]), v._whole_hits(recs, [KIND, SIDE], one)
    assert sorted(ok for _, ok in union[0]) == [False, True] and union[1] == 1
    assert voted == ([(0.9, True)], 1)
    assert v._whole_hits([{**r, "there": None} for r in recs], [KIND, SIDE]) is None  # no fully annotated photo
    recs[0]["labels"] = [(1, 1, -1)]  # side is of class 0 alone, and the object is of class 1 to most of its photos
    recs[1]["labels"] = [(1, 1, -1)]
    assert v._whole_hits([{**r, "there": [(1, 1, -1)]} for r in recs], [KIND, SIDE], one) == ([(0.9, True)], 1)


SETS = {"sets/segm/mAP_alone": 0.40, "sets/segm/mAP_set": 0.42, "sets/instances/agree_alone": 0.8,
        "sets/instances/agree_set": 0.9, "sets/match/f1": 0.7, "sets/gain/right_linked": 0.05,
        "sets/gain/right_linked_low": 0.02, "sets/gain/right_linked_high": 0.08}
METRICS = {"segm/mAP": 0.5, "attrs/segm/mAP": 0.4, "attrs=kind/segm/mAP": 0.42, "attrs=side/segm/mAP": 0.49, "photo/f1": 0.6,
           "photo/conf": 0.5, "aux_f1/kind": 0.7, "where=in/segm/mAP": 0.3, **SETS}
DETAILS = {"classes": [{"name": "a<b", "instances": 30, "AP": 0.5, "AP50": 0.6, "AP_attrs": 0.4},
                       {"name": "never seen", "instances": 0, "AP": math.nan, "AP50": math.nan, "AP_attrs": math.nan}],
           "confusion": {"kind": [[8, 2], [0, 20]]}, "categories": {"kind": ["low", "high"]},
           "per_class": {"kind": {0: (28, 30)}}, "regression": {"cost": {"predicted": [1.0, 900.0], "annotated": [2.0, 800.0]}},
           "photo": {"conf": [0, 1], "precision": [0.5, 1], "recall": [1, 0], "f1": [0.6, 0]},
           "sets": {"subjects": 9, "linked": {"both": 5, "fixed": 2, "broken": 1, "neither": 2},
                    "by_photos": {"1": {"instances": 10, "found_alone": 8, "found_set": 9, "right_alone": 6, "right_set": 7}},
                    "by_head": {"kind": {"instances": 8, "alone": 6, "set": 7, "fixed": 2, "broken": 1}}}}
FIGURES = {"attributes.png", "classes.png", "multiview.png"}


def test_the_report_of_a_validation(tmp_path):
    page = write_report(tmp_path, METRICS, DETAILS, epoch=3, best_key="segm/mAP")
    assert {p.name for p in tmp_path.iterdir()} == FIGURES | {"report.html", "validation.json"}
    text = open(page).read()
    assert "where=in" in text and text.count("data:image/png") == 3 and "src='http" not in text
    said = " ".join(findings(METRICS, DETAILS))
    assert "costs most is kind" in said and "kind low read as high, 2 of 10" in said and "+5.0 points (+2.0 to +8.0), a gain" in said
    assert json.loads((tmp_path / "validation.json").read_text())["epoch"] == 3
    write_report(tmp_path)  # from what the folder holds: an epoch that was not the best
    assert open(page).read() == text
    write_report(tmp_path, {"bbox/mAP": 0.5}, {})  # nothing to draw: the figures of before would be of another validation
    assert {p.name for p in tmp_path.iterdir()} == {"report.html", "validation.json"}


def test_the_report_of_a_run_that_only_has_its_csv(tmp_path):
    """A run of an older version, and one whose first epochs validated nothing."""
    keys = ["segm/mAP", "aux_acc/kind", *SETS]
    rows = [["0", "3.0", *["nan"] * len(keys)], ["1", "2.0", "0.5", "0.9", *map(str, SETS.values())],
            ["2", "1.0", "0.6", "0.9", "0.40", "0.41", *map(str, list(SETS.values())[2:])]]
    (tmp_path / "metrics.csv").write_text("\n".join(",".join(r) for r in [["epoch", "train/loss", *(f"val/{k}" for k in keys)], *rows]))
    text = open(write_report(tmp_path)).read()
    assert (tmp_path / "metrics.png").stat().st_size > 0 and (tmp_path / "multiview.png").is_file()
    assert "Epoch 1" in text and not (tmp_path / "validation.json").exists()  # a multi-view run: by its sets
    assert compared({k[5:]: x for k, x in SETS.items()})[0] == ("mAP", 0.40, 0.42)
    assert best_row({"epoch": [0, 1], "val/segm/mAP": [0.2, 0.3]}) == 1 and best_row({"epoch": [0]}) is None
    plot_metrics_csv(tmp_path / "metrics.csv", tmp_path / "one.png", best_key="segm/mAP")
    assert (tmp_path / "one.png").is_file()
