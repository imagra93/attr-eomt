"""A run cut short goes on as if it had never stopped: from the middle of an epoch, and from a validation it did not
finish (CPU, no network)."""

from __future__ import annotations

import csv
import importlib
import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from eomt.data import CocoInstanceSeg, collate_train
from eomt.engine.batches import Batches, Seeded

T = importlib.import_module("eomt.engine.train")  # eomt.engine.train is also the function's name


class Cut(Exception):
    """The machine reboots."""


@pytest.fixture
def data(tmp_path):
    """Six photos of two shapes, each with two instances and an attribute."""
    (tmp_path / "images").mkdir()
    images, anns, rng = [], [], np.random.default_rng(0)
    for i in range(6):
        w, h = (80, 60) if i % 3 else (60, 80)
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(tmp_path / "images" / f"{i}.png")
        images.append({"id": i, "file_name": f"{i}.png", "width": w, "height": h})
        for k, (x, y) in enumerate(((5, 5), (30, 28))):
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1 + k, "iscrowd": 0, "area": 500,
                         "bbox": [x, y, 25, 20], "attributes": {"kind": k},
                         "segmentation": [[x, y, x + 25, y, x + 25, y + 20, x, y + 20]]})
    (tmp_path / "a.json").write_text(json.dumps({
        "images": images, "annotations": anns, "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
        "attributes": [{"name": "kind", "categories": [{"id": 0, "name": "x"}, {"id": 1, "name": "y"}]}]}))
    return tmp_path / "images", tmp_path / "a.json"


@pytest.fixture
def one_thread():
    """Bit for bit takes one thread: the sums that the CPU shares over several round differently from run to run."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture
def kw(data, tmp_path):
    img, js = (str(p) for p in data)
    return dict(train_images=img, train_json=js, val_images=img, val_json=js, size="s", imgsz=112, batch=1,
                nominal_batch=2, epochs=2, device="cpu", amp=False, pretrained=False, project=str(tmp_path / "runs"),
                optim={"warmup_steps": (1, 1)}, save_minutes=1e-9)  # the state at every optimizer step


def _rows(run):
    with (run / "metrics.csv").open() as f:
        return [{k: v for k, v in r.items() if k.startswith("val/")} for r in csv.DictReader(f)]


@pytest.mark.parametrize("how", [{"workers": 2, "seed": 3}, {"workers": 0, "seed": 0, "rect": True}])
def test_a_run_cut_in_the_middle_of_an_epoch_ends_as_one_that_was_not(kw, tmp_path, monkeypatch, one_thread, how):
    whole = T.train(**{**kw, "save_minutes": None}, **how, name="whole")
    save = T.save_checkpoint

    def cut(checkpoint, path):
        save(checkpoint, path)
        if checkpoint.get("step") == [4, 6] and checkpoint["epoch"] == 0:  # 4 of the second epoch's 6 batches
            raise Cut

    monkeypatch.setattr(T, "save_checkpoint", cut)
    with pytest.raises(Cut):
        T.train(**kw, **how, name="cut")
    monkeypatch.setattr(T, "save_checkpoint", save)
    steps, forward = [], T._Forward.forward
    monkeypatch.setattr(T._Forward, "forward", lambda self, *a: steps.append(1) or forward(self, *a))
    last = tmp_path / "runs" / "cut" / "weights" / "last.pt"
    ended = T.train(**kw, **{**how, "seed": None}, resume=str(last))  # the run's own seed
    assert len(steps) == 2
    a, b = (torch.load(r["last"], weights_only=True) for r in (whole, ended))
    assert (a["epoch"], a["step"]) == (b["epoch"], b["step"]) == (1, [0, 6]) and a["data_seed"] == how["seed"]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    assert all(torch.equal(v, b["ema"]["module"][k]) for k, v in a["ema"]["module"].items())
    assert torch.equal(a["rng"]["cpu"], b["rng"]["cpu"])
    assert _rows(tmp_path / "runs" / "whole") == _rows(tmp_path / "runs" / "cut") and ended["final"]


def test_an_epoch_nearly_over_goes_to_its_validation_with_a_larger_batch(kw, tmp_path, monkeypatch, capsys):
    """5 of 6 photos seen, then batches of 2 and an optimizer step every 4 of them: the nearest step is the epoch's end."""
    kw = {**kw, "workers": 0, "seed": 0, "epochs": 1, "nominal_batch": 1}
    save = T.save_checkpoint

    def cut(checkpoint, path):
        save(checkpoint, path)
        if checkpoint.get("step") == [5, 6]:
            raise Cut

    monkeypatch.setattr(T, "save_checkpoint", cut)
    with pytest.raises(Cut):
        T.train(**kw, name="r")
    monkeypatch.setattr(T, "save_checkpoint", save)
    monkeypatch.setattr(T._Forward, "forward", lambda self, *a: pytest.fail("past the end of the epoch"))
    res = T.train(**{**kw, "batch": 2, "nominal_batch": 8}, resume=str(tmp_path / "runs" / "r" / "weights" / "last.pt"))
    assert "[resume] at the validation of epoch 0" in capsys.readouterr().out
    with (tmp_path / "runs" / "r" / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert res["final"] and len(rows) == 1 and rows[0]["train/loss"] == "nan" and float(rows[0]["val/segm/mAP"]) >= 0


def test_a_validation_cut_short_comes_first_on_resume(kw, tmp_path, monkeypatch):
    """The last one too: without it the run would have no final.pt."""
    kw = {**kw, "workers": 0, "seed": 0, "save_minutes": None}
    validate = T.validate_parts
    monkeypatch.setattr(T, "validate_parts", lambda *a, **k: (_ for _ in ()).throw(Cut()))
    with pytest.raises(Cut):
        T.train(**{**kw, "epochs": 1}, name="r")
    monkeypatch.setattr(T, "validate_parts", validate)
    monkeypatch.setattr(T._Forward, "forward", lambda self, *a: pytest.fail("nothing left to train on"))
    last = tmp_path / "runs" / "r" / "weights" / "last.pt"
    res = T.train(**{**kw, "epochs": 1}, resume=str(last))
    with (tmp_path / "runs" / "r" / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert res["final"] and len(rows) == 1 and rows[0]["epoch"] == "0"
    assert float(rows[0]["val/segm/mAP"]) >= 0 and float(rows[0]["train/loss"]) > 0  # the epoch's, from last.pt
    before = last.stat().st_mtime_ns
    T.train(**{**kw, "epochs": 1}, resume=str(last))  # a run that ended: nothing to do
    assert last.stat().st_mtime_ns == before


def test_a_photo_has_the_same_augmentation_with_any_number_of_workers(data):
    ds = CocoInstanceSeg(*data, imgsz=112, aug={"mosaic_prob": 0.3, "rotate_prob": 0.5})

    def photos(workers, seed=0, epoch=0):
        batches = Batches(len(ds), 2, seed=seed, drop_last=False)
        batches.epoch = epoch
        loader = DataLoader(Seeded(ds, seed), batch_sampler=batches, num_workers=workers, collate_fn=collate_train,
                            generator=torch.Generator())
        return torch.cat([x for x, *_ in loader])

    state = torch.get_rng_state()
    first = photos(0)
    assert torch.equal(torch.get_rng_state(), state)  # the model's random numbers stay apart
    assert torch.equal(first, photos(1)) and torch.equal(first, photos(3))
    assert not torch.equal(first, photos(0, seed=1)) and not torch.equal(first, photos(0, epoch=1))
