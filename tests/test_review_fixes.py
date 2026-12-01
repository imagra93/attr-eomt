"""Checks of the review fixes: predict()'s sources, order and device, EXIF orientation, the exact link threshold,
annotation sanitizing, the class-vocabulary check, re-saving a bf16 checkpoint and what a Hub push leaves out."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from eomt import EoMT
from eomt.api import _public_meta
from eomt.data.coco import _sanitize_annotations, _split_name
from eomt.engine.validate import _check_class_vocab, _link_f1
from eomt.preprocess import open_image
from eomt.serialization import load_raw

IMGSZ, NC = 140, 3


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ)


def _photo(h=60, w=80, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_predict_takes_any_source_and_returns_sorted_cpu_results(model, tmp_path):
    a, b = _photo(seed=1), _photo(seed=2)
    Image.fromarray(a).save(tmp_path / "a.png")
    for source in (Image.fromarray(a), a, [tmp_path / "a.png", b], [str(tmp_path)]):
        res = model.predict(source, conf_thres=0.0, max_det=100)
        r = res[0]
        assert r["masks"].shape[1:] == (60, 80) and r["masks"].device.type == "cpu"
        s = r["scores"]
        assert bool((s[:-1] >= s[1:]).all())  # highest score first, also below max_det
    assert res[0]["path"] == str(tmp_path / "a.png")
    assert model.predict(Image.fromarray(a), conf_thres=0.0)[0]["path"] is None


def test_exif_orientation(model, tmp_path):
    upright = Image.fromarray(_photo(60, 80))  # what a viewer shows: 80 x 60
    stored = upright.transpose(Image.Transpose.ROTATE_90)  # what the camera wrote: 60 x 80, orientation 6
    exif = stored.getexif()
    exif[0x0112] = 6
    p = tmp_path / "phone.jpg"
    stored.save(p, exif=exif)
    assert open_image(p).size == (80, 60)  # inference: upright
    assert open_image(p, (60, 80)).size == (60, 80)  # annotated on the stored pixels: kept
    assert open_image(p, (800, 600)).size == (80, 60)  # annotated upright (any scale): turned
    assert model.predict(p, conf_thres=0.0)[0]["masks"].shape[1:] == (60, 80)  # (H, W) of the upright photo


def test_link_threshold_is_exact():
    pairs = [(0.018, True), (0.013, True), (0.012, True), (0.0115, False)]
    best = _link_f1(pairs, n_true=3)
    assert best["f1"] == 1.0 and 0.0115 < best["thres"] <= 0.012  # the 0.01 grid gave F1 0.909 at 0.01
    assert _link_f1([(0.9, True), (0.9, False)], 1)["thres"] == 0.9  # ties are kept or dropped together


def test_sanitize_annotations_and_split_name(tmp_path):
    from pycocotools.coco import COCO

    data = {"images": [{"id": 1, "file_name": "x.png", "width": 10, "height": 10}],
            "categories": [{"id": 1, "name": "a"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "area": 25,
                             "segmentation": [[0, 0, 5, 0, 5, 5]]},
                            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5], "area": 25,
                             "segmentation": [[0, 0, 5, 5]]}]}
    f = tmp_path / "instances_train.json"
    f.write_text(json.dumps(data))
    coco = COCO(str(f))
    with pytest.warns(UserWarning, match="1 annotation"):
        _sanitize_annotations(coco, f, masks=True)
    assert coco.getAnnIds(imgIds=1, iscrowd=False) == [1]  # iscrowd defaulted; the 2-point polygon left out
    assert [_split_name(Path(n)) for n in ("instances_val2017.json", "val_retrain.json", "mytrainset.json")] == \
        ["val", "val", "train"]


def test_val_categories_must_be_the_models(model):
    class Val:
        names = {0: "c1", 1: "c0", 2: "c2"}

    model.model.names = {0: "c0", 1: "c1", 2: "c2"}
    with pytest.raises(ValueError, match="differ from the model"):
        _check_class_vocab(model.model, Val())
    Val.names = dict(model.model.names)
    _check_class_vocab(model.model, Val())


def test_bf16_checkpoint_resaves_as_bf16(model, tmp_path):
    model.save(tmp_path / "half.pt", dtype="bf16")
    again = EoMT(tmp_path / "half.pt", device="cpu")
    again.save(tmp_path / "again.pt")
    assert load_raw(tmp_path / "again.pt")["dtype"] == "bf16"
    again.save(tmp_path / "full.pt", dtype="fp32")
    assert load_raw(tmp_path / "full.pt").get("dtype") is None


def test_hub_push_leaves_out_local_paths():
    meta = {"run_config": {"train_json": "/data/x.json", "provenance": {"a": 1}, "epochs": 3,
                           "multiview": {"val_sets": "/data/s.json", "matching": True}},
            "metrics": {"segm/mAP": 0.5, "view_type=front/segm/mAP": 0.4}}
    pub = _public_meta(meta)
    assert pub["run_config"] == {"epochs": 3, "multiview": {"matching": True}}
    assert pub["metrics"] == {"segm/mAP": 0.5} and meta["run_config"]["train_json"] == "/data/x.json"


def test_resume_continues_in_the_resumed_runs_folder(tmp_path):
    from test_recipe import _mini_coco

    from eomt.engine.train import train

    img_dir, jf = _mini_coco(tmp_path)
    kw = dict(train_images=str(img_dir), train_json=str(jf), val_images=None, val_json=None, size="s", imgsz=112,
              epochs=2, batch=1, nominal_batch=1, workers=0, device="cpu", amp=False, pretrained=False,
              optim={"warmup_steps": (1, 1)}, seed=0)
    first = train(stop_after_epochs=1, project=str(tmp_path / "runs"), name="mine", **kw)
    again = train(resume=first["last"], project=str(tmp_path / "elsewhere"), **kw)  # no name: the run's own folder
    assert again["last"] == first["last"] and load_raw(again["last"])["epoch"] == 1
    assert not (tmp_path / "elsewhere").exists()
