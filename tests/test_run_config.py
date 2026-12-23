"""The run config: one YAML holds the data paths and how a model is trained on them and run (eomt.data.config); the
dataset holds only the data."""

from __future__ import annotations

import json

import pytest
import torch
import yaml

from eomt import EoMT
from eomt.data import CocoInstanceSeg, load_data_config

from test_augment import _mini_coco  # noqa: E402  (tests/ is on sys.path)


def test_a_run_config_resolves_its_sections_and_paths_against_its_folder(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "run.yaml").write_text(yaml.safe_dump({
        "path": "../data", "train_images": "images", "train_json": "train.json",
        "attributes": {"side": {"flip_aware": {"left": "right"}}, "size": {"log": True, "crop": "scale"}},
        "aug": {"rotate_prob": 0.3},
        "optim": {"lr0": 5e-5},
        "multiview": {"val_sets": "sets.json"},
        "train": {"epochs": 24, "init_weights": "../weights/best.pt", "project": "../runs", "seed": 0},
        "inference": {"conf_thres": 0.25},
    }))
    cfg = load_data_config(tmp_path / "configs" / "run.yaml", autodownload=False)
    assert cfg["train_json"] == str(tmp_path / "data" / "train.json")
    assert cfg["train"] == {"epochs": 24, "init_weights": str(tmp_path / "weights" / "best.pt"),
                            "project": str(tmp_path / "runs"), "seed": 0}
    assert cfg["attributes"] == {"side": {"flip_aware": {"left": "right"}}, "size": {"log": True, "crop": "scale"}}
    assert cfg["aug"] == {"rotate_prob": 0.3} and cfg["inference"] == {"conf_thres": 0.25}
    assert cfg["optim"] == {"lr0": 5e-5} and cfg["multiview"] == {"val_sets": str(tmp_path / "configs" / "sets.json")}
    assert cfg["model"] is None and cfg["val"] is None

    (tmp_path / "old.yaml").write_text(yaml.safe_dump({"train_aug": {"blur_prob": 0.1}}))
    with pytest.warns(UserWarning, match="unknown keys"):          # the pre-3.0 name of `aug` is not read
        load_data_config(tmp_path / "old.yaml", autodownload=False)
    (tmp_path / "paths.yaml").write_text(yaml.safe_dump({"train": {"train_json": "x.json", "size": "s"}}))
    with pytest.raises(ValueError, match="cannot set"):
        load_data_config(tmp_path / "paths.yaml", autodownload=False)


def test_the_shipped_template_builds_the_sample_dataset_heads():
    from pathlib import Path

    run = Path(__file__).resolve().parents[1] / "sample_data" / "run.yaml"
    cfg = load_data_config(run, autodownload=False)
    ds = CocoInstanceSeg(cfg["train_images"], cfg["train_json"], imgsz=112, attributes=cfg["attributes"])
    assert [s.name for s in ds.aux_specs] == ["scale", "viewpoint"]
    assert set(cfg["train"]) >= {"epochs", "imgsz", "batch"} and set(cfg["inference"]) == {"conf_thres", "mask_thresh", "max_det", "score"}


def test_the_run_config_picks_the_attributes_that_train_and_how(tmp_path):
    img_dir, jf = _mini_coco(tmp_path)  # the data's attribute "kind" (blob / line)
    coco = json.loads(jf.read_text())
    coco["attributes"] += [{"name": "side", "categories": [{"id": 0, "name": "left"}, {"id": 1, "name": "right"}]},
                           {"name": "size", "type": "regression", "unit": "cm2"}]
    for i, a in enumerate(coco["annotations"]):
        a["attributes"].update(side=i % 2, size=10.0 * (i + 1))
    jf.write_text(json.dumps(coco))

    ds = CocoInstanceSeg(img_dir, jf, imgsz=112, attributes={"side": {"flip_aware": {"left": "right"}},
                                                             "size": {"log": True, "crop": "scale"}})
    specs = {s.name: s for s in ds.aux_specs}
    assert set(specs) == {"side", "size"}  # "kind" is in the data but not in the config: no head
    assert specs["side"].flip_aware == {0: 1, 1: 0} and specs["size"].log and specs["size"].crop == "scale"
    assert not CocoInstanceSeg(img_dir, jf, imgsz=112).aux_specs[1].flip_aware  # the data alone: no behavior
    with pytest.raises(ValueError, match="not defined in the data"):
        CocoInstanceSeg(img_dir, jf, imgsz=112, attributes={"color": None})
    with pytest.raises(ValueError, match="unknown keys"):
        CocoInstanceSeg(img_dir, jf, imgsz=112, attributes={"side": {"flipaware": {"left": "right"}}})


def test_conf_thres_auto_is_fitted_on_the_validation_photos(tmp_path):
    from eomt.engine.train import check_train, train
    from eomt.serialization import load_raw

    img_dir, jf = _mini_coco(tmp_path)
    kw = {"train_images": str(img_dir), "train_json": str(jf), "val_images": str(img_dir), "val_json": str(jf), "size": "s",
          "epochs": 2, "imgsz": 112, "batch": 1, "nominal_batch": 1, "workers": 0, "amp": False, "pretrained": False,
          "seed": 0, "device": "cpu", "optim": {"ema": False, "warmup_steps": [1, 1], "mask_anneal": False},
          "project": str(tmp_path / "runs"), "name": "a"}
    auto = {"score": "presence", "conf_thres": "auto"}

    def fitted(path):
        ck = load_raw(path)
        assert ck["run_config"]["inference"] == auto
        assert ck["inference"] == {"score": "presence", "conf_thres": round(ck["metrics"]["val/photo/conf"], 4)}
        return ck["inference"]["conf_thres"]

    cut = train(**kw, inference=auto, stop_after_epochs=1)
    fitted(cut["best"])
    assert "conf_thres" not in load_raw(cut["last"])["inference"]  # written before the first validation: predict's own
    res = train(**kw, resume=cut["last"])  # it keeps its run's settings
    assert 0 < fitted(res["final"]) <= 1
    assert EoMT(res["final"], device="cpu").model.inference["conf_thres"] == fitted(res["final"])

    from scripts.average import main as average  # the mean of two models has a threshold of its own

    out = str(tmp_path / "mean.pt")
    average([out, cut["best"], res["final"], "--calibrate", "--device", "cpu", "--workers", "0"])
    mean = EoMT(out, device="cpu")
    assert mean.model.inference == {"score": "presence", "conf_thres": round(mean.val(workers=0)["photo/conf"], 4)}

    check_train(**kw, inference=auto)
    for bad in ({"inference": {"conf_thres": "auto"}}, {"inference": auto, "family": "detect"},
                {"inference": auto, "val_json": None}):
        with pytest.raises(ValueError, match="conf_thres: auto"):
            check_train(**{**kw, **bad})
    for bad in ("high", 1.5, True):
        with pytest.raises(ValueError, match="a number from 0 to 1, or auto"):
            check_train(**kw, inference={"conf_thres": bad})


def test_a_run_from_its_yaml_records_it_and_predicts_with_its_inference_settings(tmp_path, monkeypatch):
    from eomt.engine.train import train

    with pytest.raises(ValueError, match="inference"):
        train(train_images="x", train_json="x", inference={"conf": 0.5})

    img_dir, jf = _mini_coco(tmp_path)
    run = tmp_path / "run.yaml"
    run.write_text(yaml.safe_dump({
        "path": str(tmp_path), "train_images": "images", "train_json": jf.name, "val_images": "images", "val_json": jf.name,
        "attributes": {"kind": None},
        "optim": {"ema": False, "warmup_steps": [1, 1]},
        "train": {"epochs": 1, "imgsz": 112, "batch": 1, "nominal_batch": 1, "workers": 0, "amp": False,
                  "pretrained": False, "seed": 0, "project": "runs", "name": "r"},
        "inference": {"conf_thres": 0.9, "max_det": 7},
    }))
    model = EoMT("s", device="cpu", pretrained=False)
    res = model.train(data=str(run))

    args = yaml.safe_load((tmp_path / "runs" / "r" / "args.yaml").read_text())  # `project` relative to the YAML
    assert args["attributes"] == {"kind": {"type": "categorical", "categories": ["blob", "line"]}}
    assert args["inference"] == {"conf_thres": 0.9, "max_det": 7} and args["epochs"] == 1
    ck = torch.load(res["best"], weights_only=True)
    assert ck["inference"] == {"conf_thres": 0.9, "max_det": 7} and ck["run_config"]["attributes"] == args["attributes"]

    seen = {}
    import sys

    monkeypatch.setattr(sys.modules["eomt.engine.predict"], "predict", lambda model, source, **kw: seen.update(kw) or [])
    model.predict(str(img_dir))
    assert (seen["conf_thres"], seen["max_det"], seen["mask_thresh"]) == (0.9, 7, 0.5)  # saved, saved, default
    model.predict(str(img_dir), conf_thres=0.1)
    assert seen["conf_thres"] == 0.1  # the call wins
