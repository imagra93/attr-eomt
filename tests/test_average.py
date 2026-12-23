"""The average of several checkpoints' weights (``average_checkpoints``, ``scripts/average.py``)."""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import pytest
import torch

from eomt import EoMT
from eomt.api import _public_meta
from eomt.config import AuxHeadSpec
from eomt.model import build_model
from eomt.serialization import (average_checkpoints, format_summary, load_model, load_raw, save_checkpoint,
                                summarize_checkpoint, wrap_checkpoint)


def _checkpoint(path, seed, imgsz=112, nc=2, **meta):
    torch.manual_seed(seed)
    model = build_model("s", nc=nc, imgsz=imgsz)
    save_checkpoint(wrap_checkpoint(model.state_dict(), size="s", nc=nc, imgsz=imgsz, loss_weights=model.loss_weights,
                                    epoch=seed, metrics={"val/segm/mAP": 0.1 * seed}, inference={"conf_thres": 0.1 * seed},
                                    **meta), path)
    return model.state_dict()


def test_the_average_of_two_checkpoints_is_the_last_one_with_the_mean_of_their_weights(tmp_path):
    a, b = _checkpoint(tmp_path / "a.pt", 1), _checkpoint(tmp_path / "b.pt", 2)
    ck = average_checkpoints([tmp_path / "a.pt", tmp_path / "b.pt"], [0.25, 0.75])
    assert ck["model"].keys() == b.keys()
    for name, v in ck["model"].items():
        expected = 0.25 * a[name] + 0.75 * b[name] if v.is_floating_point() else b[name]
        assert v.dtype == b[name].dtype and torch.allclose(v, expected, atol=1e-6), name
    # what it records is the last one's, but not the metrics: they are not of these weights
    assert ck["inference"] == load_raw(tmp_path / "b.pt")["inference"]
    assert not {"metrics", "epoch", "best_metric"} & ck.keys()

    save_checkpoint(ck, tmp_path / "mean.pt")
    summary = summarize_checkpoint(tmp_path / "mean.pt")
    assert summary["averaged"] == [[str(tmp_path / "a.pt"), 0.25], [str(tmp_path / "b.pt"), 0.75]]
    assert f"0.25 x {tmp_path / 'a.pt'}, 0.75 x {tmp_path / 'b.pt'}" in format_summary(summary)
    model = EoMT(tmp_path / "mean.pt", device="cpu")
    model.save(tmp_path / "again.pt")                     # a re-save keeps whose average it is, a published one does not
    assert summarize_checkpoint(tmp_path / "again.pt")["averaged"] == summary["averaged"]
    assert "averaged" in model.model.meta and "averaged" not in _public_meta(model.model.meta)


def test_without_shares_all_weigh_the_same_and_one_with_itself_changes_nothing(tmp_path):
    a = _checkpoint(tmp_path / "a.pt", 1)
    ck = average_checkpoints([tmp_path / "a.pt"] * 3)
    assert [x for _, x in ck["averaged"]] == [1 / 3] * 3
    assert all(torch.allclose(v, a[name], atol=1e-6) for name, v in ck["model"].items())


def test_a_post_training_averages_with_its_start_and_keeps_what_only_it_has(tmp_path):
    start = _checkpoint(tmp_path / "start.pt", 1)
    torch.manual_seed(2)
    post = build_model("s", nc=2, imgsz=112, xview={}, matcher={})
    sd = post.state_dict()
    save_checkpoint(wrap_checkpoint(sd, size="s", nc=2, imgsz=112, loss_weights=post.loss_weights, xview=post.xview_cfg,
                                    matcher=post.matcher_cfg, match_thres=0.7), tmp_path / "post.pt")
    ck = average_checkpoints([tmp_path / "start.pt", tmp_path / "post.pt"])
    only = sd.keys() - start.keys()
    assert only and all(torch.equal(ck["model"][name], sd[name]) for name in only)
    shared = next(name for name in start if name.endswith("query.weight"))
    assert torch.allclose(ck["model"][shared], (start[shared] + sd[shared]) / 2, atol=1e-6)
    save_checkpoint(ck, tmp_path / "mean.pt")
    model = load_model(tmp_path / "mean.pt")
    assert model.xview_cfg == post.xview_cfg and model.matcher is not None and model.match_thres == 0.7
    with pytest.raises(ValueError, match="goes last"):    # the start has not what the post-training added
        average_checkpoints([tmp_path / "post.pt", tmp_path / "start.pt"])


def test_models_of_one_start_that_have_grown_apart(tmp_path):
    """A multi-view model, and one with a head it lacks: their average, for photos predicted alone."""
    torch.manual_seed(1)
    side, grade = AuxHeadSpec("side", 2, {0: "left", 1: "right"}), AuxHeadSpec("grade", 3)
    post = build_model("s", nc=2, imgsz=112, aux_heads=[side], xview={"trunk": [6, 7]}, matcher={})
    new = build_model("s", nc=2, imgsz=112, aux_heads=[side, grade])
    for name, m, more in (("post", post, dict(xview=post.xview_cfg, matcher=post.matcher_cfg, match_thres=0.7)),
                          ("new", new, {})):
        save_checkpoint(wrap_checkpoint(m.state_dict(), size="s", nc=2, imgsz=112, loss_weights=m.loss_weights, **more,
                                        aux_heads=m.aux_specs, aux_head_arch=m.aux_head_arch), tmp_path / f"{name}.pt")
    paths, a, b = [tmp_path / "post.pt", tmp_path / "new.pt"], post.state_dict(), new.state_dict()
    with pytest.raises(ValueError, match="alone=True"):
        average_checkpoints(paths, [0.25, 0.75])
    with pytest.raises(ValueError, match=r"attribute heads \['grade'\]"):
        average_checkpoints(paths[::-1], alone=True)
    ck = average_checkpoints(paths, [0.25, 0.75], alone=True)
    assert ck["model"].keys() == b.keys() and not {"xview", "matcher", "match_thres"} & ck.keys()
    for name, v in ck["model"].items():
        lacks = 1
        assert torch.allclose(v, 0.25 * a[name] + 0.75 * b[name] if name in a else lacks * b[name], atol=1e-6), name
    save_checkpoint(ck, tmp_path / "mean.pt")
    mean = load_model(tmp_path / "mean.pt", device="cpu")
    assert [s.name for s in mean.aux_specs] == ["side", "grade"] and mean.matcher is None


def test_models_that_run_in_another_way_average_with_a_warning(tmp_path):
    a, rect, apart = tmp_path / "a.pt", tmp_path / "rect.pt", tmp_path / "apart.pt"
    _checkpoint(a, 1)
    _checkpoint(rect, 2, rect=True)
    ck = load_raw(a)
    with pytest.warns(UserWarning, match=r"a.pt was trained with \{'rect': False\}, unlike .*rect.pt"):
        assert average_checkpoints([a, rect])["rect"] is True  # the last one's
    save_checkpoint({**ck, "loss_weights": {**ck["loss_weights"], "iou_aware_cls": False}}, a)
    save_checkpoint({**ck, "loss_weights": {**ck["loss_weights"], "iou_aware_cls": True}}, apart)
    with pytest.warns(UserWarning, match=r"a.pt was trained with \{'iou_aware_cls': False\}, unlike .*apart.pt"):
        average_checkpoints([a, apart])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        average_checkpoints([a, a])


def test_checkpoints_with_nothing_to_average_are_refused(tmp_path):
    _checkpoint(tmp_path / "a.pt", 1)
    _checkpoint(tmp_path / "larger.pt", 1, imgsz=140)
    _checkpoint(tmp_path / "classes.pt", 1, nc=3)
    save_checkpoint({**load_raw(tmp_path / "a.pt"), "optimizer": {}}, tmp_path / "trainer.pt")
    a = tmp_path / "a.pt"
    for paths, shares, message in [([a], None, "two checkpoints"), ([a, a], [0.5, 0.6], "sum to 1"),
                                   ([a, a], [1.0], "sum to 1"), ([a, tmp_path / "larger.pt"], None, "differ in imgsz"),
                                   ([a, tmp_path / "classes.pt"], None, "differ in names"),
                                   ([a, tmp_path / "trainer.pt"], None, "trainer state")]:
        with pytest.raises(ValueError, match=message):
            average_checkpoints(paths, shares)


def test_the_script_reads_the_shares_and_writes_the_average(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("average", Path(__file__).parents[1] / "scripts" / "average.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.share_of("runs/a:0.3") == ("runs/a", 0.3) and script.share_of("runs/a") == ("runs/a", None)
    assert script.share_of(r"C:\runs\a") == (r"C:\runs\a", None)
    _checkpoint(tmp_path / "a.pt", 1), _checkpoint(tmp_path / "b.pt", 2)
    script.main([str(tmp_path / "mean.pt"), f"{tmp_path / 'a.pt'}:0.3", f"{tmp_path / 'b.pt'}:0.7"])
    assert "0.3 x" in capsys.readouterr().out
    assert [x for _, x in summarize_checkpoint(tmp_path / "mean.pt")["averaged"]] == [0.3, 0.7]
    with pytest.raises(SystemExit, match="a share to every checkpoint"):
        script.main([str(tmp_path / "x.pt"), f"{tmp_path / 'a.pt'}:0.3", str(tmp_path / "b.pt")])
