"""What a run says is wrong with it before it trains, and with ``check_train`` before it loads anything (CPU, no
network)."""

from __future__ import annotations

import json

import pytest
import yaml

from eomt import EoMT, check_train
from eomt.data import load_data_config
from eomt.engine.train import ModelConfig, train

from test_augment import _mini_coco  # noqa: E402  (tests/ is on sys.path)


@pytest.fixture
def run(tmp_path):
    """The keywords of a short run on four photos."""
    img_dir, jf = _mini_coco(tmp_path)
    return dict(train_images=str(img_dir), train_json=str(jf), val_images=str(img_dir), val_json=str(jf), size="s",
                imgsz=112, epochs=1, batch=2, nominal_batch=2, workers=0, device="cpu", amp=False, pretrained=False,
                seed=0, optim={"warmup_steps": [1, 1], "ema": False}, project=str(tmp_path / "runs"), name="r")


def _with(run, **sections):
    """``run`` with keys of its sections replaced."""
    return {**run, **{k: {**run.get(k, {}), **v} if isinstance(v, dict) and k in ("optim",) else v for k, v in sections.items()}}


@pytest.mark.parametrize("wrong, says", [
    ({"imgsz_mix": 0.5}, "imgsz_mix=0.5: a mapping"),
    ({"imgsz_mix": [112, 140]}, "imgsz_mix=.*: a mapping"),
    ({"imgsz_mix": {"140": 0.3}}, "imgsz_mix=.*: a mapping"),
    ({"balance": "a"}, "balance='a': a share of the photos"),
    ({"balance": True}, "balance=True: a share of the photos"),
    ({"model": {"mal_gamma": -1}}, "model.mal_gamma=-1"),
    ({"model": {"mal_gamma": 1.5, "iou_aware_cls": False}}, "model.mal_gamma=1.5 needs model.iou_aware_cls: true"),
    ({"rect": "no"}, "rect='no': true or false"),
    ({"compile": "no"}, "compile='no': true or false"),
    ({"recompute_masks": "off"}, "recompute_masks='off': true or false"),
    ({"keep_empty": "false"}, "keep_empty='false': true or false"),
    ({"amp": "bf16"}, "amp='bf16': true or false"),
    ({"aux": {"per_head": {"kind": "a lot"}}}, "aux.per_head.kind='a lot': a weight"),
    ({"aux": {"per_head": {"kind": {"w": 1}}}}, "aux.per_head.kind=.*: a weight"),
    ({"aux": {"per_head": {"kind": -1}}}, "aux.per_head.kind=-1: a weight"),
    ({"attributes": {"kind": {"flipaware": {"blob": "line"}}}}, "attribute 'kind': unknown keys"),
    ({"attributes": {"kind": "blob"}}, "attribute 'kind': 'blob', where it takes a mapping"),
    ({"attributes": {"kind.fine": {}}}, "attribute 'kind.fine': a name, without a dot"),
    ({"attributes": ["kind", "kind.fine"]}, "attribute 'kind.fine': a name, without a dot"),
    ({"optim": {"freeze_blocks": 9}}, "optim.freeze_blocks=9: 1 to 8"),  # S has 12 blocks, the queries in the last 4
    ({"optim": {"freeze_blocks": -1}}, "optim.freeze_blocks=-1"),
    ({"val": {"group_by": "camera"}}, "val.group_by: no validation photo has the field"),
])
def test_a_wrong_setting_is_named_before_anything_is_loaded(run, wrong, says, monkeypatch):
    import sys

    kw = _with(run, **wrong)
    with pytest.raises(ValueError, match=says):
        check_train_kw(kw)
    # the training too, before it builds the model
    monkeypatch.setattr(sys.modules["eomt.engine.train"], "build_model", lambda *a, **k: pytest.fail("built the model"))
    with pytest.raises(ValueError, match=says):
        train(**kw)


def check_train_kw(kw):
    """:func:`eomt.engine.train.check_train` of the engine's keywords."""
    from eomt.engine.train import check_train as check

    return check(**kw)


def test_right_settings_pass_the_checks(run):
    kw = _with(run, imgsz_mix={140: 0.3}, balance=0.2, rect=False, compile=False, recompute_masks=True, amp=1,
               model={"mal_gamma": 1.5, "iou_aware_cls": True}, aux={"per_head": {"kind": 0}},
               attributes={"kind": None}, optim={"freeze_blocks": 8}, val={"group_by": "file_name"})
    got = check_train_kw(kw)
    assert got["model"]["mal_gamma"] == 1.5 and got["aux"]["per_head"] == {"kind": 0}
    assert check_train_kw({**run, "attributes": ["kind"]})  # a list of names, from code
    assert ModelConfig((4.0, 2.0, 1.0)).fpn_scales == (4.0, 2.0, 1.0)  # the first setting of 3.2.0 is still the first


def test_the_blocks_to_freeze_are_those_of_the_start_checkpoint(run, tmp_path):
    start = train(**run)["last"]
    ok = {**run, "size": "l", "init_weights": start}  # `size` is not read: the checkpoint is an S
    assert check_train_kw(_with(ok, optim={"freeze_blocks": 8}))
    with pytest.raises(ValueError, match="optim.freeze_blocks=12: 1 to 8"):
        check_train_kw(_with(ok, optim={"freeze_blocks": 12}))


def test_data_without_annotations_is_said(run, tmp_path):
    coco = json.loads((tmp_path / "instances_train.json").read_text())
    (tmp_path / "empty.json").write_text(json.dumps({**coco, "annotations": []}))
    with pytest.raises(ValueError, match="no training data: .*empty.json has no photo with annotations"):
        train(**{**run, "train_json": str(tmp_path / "empty.json")})


def test_a_resume_asks_for_its_run_config(run, monkeypatch):
    """It would take COCO for the data of the run."""
    from eomt.data import config

    from scripts.train import main

    last = train(**run)["last"]
    monkeypatch.setattr(config, "ensure_coco", lambda *a, **k: pytest.fail("downloads COCO"))
    with pytest.raises(ValueError, match="a resume takes the run config"):
        EoMT(last, device="cpu").train(resume=True)
    with pytest.raises(ValueError, match="a resume takes the run config"):
        check_train(start=last, resume=True)
    for argv in (["--resume", last, "--check"], ["--resume", last, "--device", "cpu"]):
        with pytest.raises((SystemExit, ValueError), match="a resume takes the run config"):
            main(argv)
    with pytest.raises(FileNotFoundError, match="coco"):  # a new run without data is on COCO, as before
        check_train(start="s")


def test_an_attribute_may_be_named_as_a_method_of_a_module(run, tmp_path):
    coco = json.loads((tmp_path / "instances_train.json").read_text())
    names = ("type", "half")
    coco["attributes"] = [{**coco["attributes"][0], "name": n} for n in names]
    for a in coco["annotations"]:
        a["attributes"] = dict.fromkeys(names, a["attributes"]["kind"])
    data = tmp_path / "instances_train.json"
    data.write_text(json.dumps(coco))
    res = train(**{**run, "epochs": 2, "optim": {"warmup_steps": [1, 1], "ema": True}, "aux": {"per_head": {"type": 2.0}}})
    model = EoMT(res["best"], device="cpu")
    assert [s.name for s in model.model.aux_specs] == list(names)
    assert {k.split(".")[1] for k in model.model.state_dict() if k.startswith("aux_heads.")} == set(names)
    assert {"aux_acc/type", "aux_acc/half"} <= model.val(workers=0).keys()
    found = model.predict(str(tmp_path / "images"), conf_thres=0.0)[0]
    assert set(found["aux"]) == set(names)

    coco["attributes"][0]["name"] = "kind.fine"
    data.write_text(json.dumps(coco))
    with pytest.raises(ValueError, match="attribute 'kind.fine': a name, without a dot"):
        train(**run)


def test_a_misspelt_section_of_the_yaml_stops_the_run(tmp_path):
    path = tmp_path / "run.yaml"
    for key, meant in (("agu", "aug"), ("optmi", "optim"), ("attribute", "attributes"), ("inferense", "inference"),
                       ("multi_view", "multiview"), ("train_image", "train_images")):
        path.write_text(yaml.safe_dump({"train_json": "a.json", key: {}}))
        with pytest.raises(ValueError, match=f"unknown key '{key}'; near it: .*{meant}"):
            load_data_config(path, autodownload=False)
    for key in ("names", "nc", "test_images", "description", "train_aug", 3):  # of other programs, or of older versions
        path.write_text(yaml.safe_dump({"train_json": "a.json", key: {}}))
        with pytest.warns(UserWarning, match="unknown keys"):
            load_data_config(path, autodownload=False)


def test_a_folder_to_start_from_is_of_the_yaml(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "coco").mkdir()
    (tmp_path / "org" / "eomt").mkdir(parents=True)
    path = tmp_path / "configs" / "run.yaml"
    monkeypatch.chdir(tmp_path)
    for given, want in (("../org/eomt", str(tmp_path / "org" / "eomt")), ("org/eomt", "org/eomt"), ("coco", "coco"),
                        (True, True)):
        path.write_text(yaml.safe_dump({"train": {"pretrained": given}}))
        assert load_data_config(path, autodownload=False)["train"]["pretrained"] == want
