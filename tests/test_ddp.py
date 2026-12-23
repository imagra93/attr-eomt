"""Multi-GPU training, one process per GPU: with two CUDA GPUs, and its processes on the CPU without them."""

from __future__ import annotations

import csv
import json
import socket

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from PIL import Image

two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 CUDA GPUs")

IMGSZ = 140


def _shard_and_gather(device):
    """In each process: its shard of a 5-item dataset (gathered) and per-process counts (summed)."""
    from eomt.engine.distributed import gather, rank, shard, sum_over_processes

    items = gather(list(shard(list(range(5)))))
    counts = sum_over_processes(({"seen": 1}, {"head": {rank(): [rank(), 1]}}))
    return items, counts


@two_gpus
def test_shard_gather_cover_every_item_once():
    """Evaluation shards are disjoint and unpadded (an odd count is not topped up); counts sum over the processes."""
    from eomt.engine.distributed import launch

    items, counts = launch(_shard_and_gather, [0, 1], {"device": None})
    assert items == [[0, 2, 4], [1, 3]]
    assert counts == ({"seen": 2}, {"head": {0: [0, 1], 1: [1, 1]}})


def _write_dataset(root):
    """A few images with one or two rectangles (one attribute head) and an empty negative image."""
    rng = np.random.default_rng(0)
    for split, n in (("train", 8), ("val", 3)):
        (root / split).mkdir(parents=True)
        images, anns = [], []
        for i in range(n):
            Image.fromarray(rng.integers(0, 255, (IMGSZ, IMGSZ, 3), dtype=np.uint8)).save(root / split / f"{i}.png")
            images.append({"id": i + 1, "file_name": f"{i}.png", "width": IMGSZ, "height": IMGSZ})
            for k in range(i % 3):  # 0, 1 or 2 instances: some images are negatives
                x, y = 10 + 60 * k, 20
                anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": 1 + k, "iscrowd": 0,
                             "bbox": [x, y, 50, 60], "area": 3000, "segmentation": [[x, y, x + 50, y, x + 50, y + 60, x, y + 60]],
                             "attributes": {"tone": k}})
        coco = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
                "attributes": [{"name": "tone", "categories": [{"id": 0, "name": "dark"}, {"id": 1, "name": "light"}]}]}
        (root / f"{split}.json").write_text(json.dumps(coco))
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(root), "train_images": "train", "train_json": "train.json",
                                    "val_images": "val", "val_json": "val.json"}))
    return data


@two_gpus
def test_train_on_two_gpus(tmp_path):
    """``device="0,1"`` trains end to end: same effective batch, one metrics row with val metrics, weights, result."""
    from eomt import EoMT

    data = _write_dataset(tmp_path / "data")
    result = EoMT("s", device="0,1", pretrained=False).train(
        data=str(data), epochs=1, batch=1, nominal_batch=4, imgsz=IMGSZ, workers=1, keep_empty=True,
        pretrained=False, project=str(tmp_path / "runs"), name="ddp", seed=0,
    )
    run = tmp_path / "runs" / "ddp"
    args = yaml.safe_load(open(run / "args.yaml"))
    rows = list(csv.DictReader(open(run / "metrics.csv")))
    assert (args["gpus"], args["accum"], args["effective_batch"]) == (2, 2, 4)
    assert len(rows) == 1 and rows[0]["val/segm/mAP"] != "nan"  # the main process got the gathered val metrics
    assert result["last"] == str(run / "weights" / "last.pt") and (run / "weights" / "last.pt").is_file()


@two_gpus
def test_rectangular_inputs_and_a_resume_within_an_epoch_on_two_gpus(tmp_path):
    from test_rect import _data

    from eomt.engine.train import train

    images, ann = (str(p) for p in _data(tmp_path / "data"))
    kw = dict(train_images=images, train_json=ann, val_images=images, val_json=ann, device="0,1", size="s", imgsz=112,
              batch=1, nominal_batch=4, epochs=2, workers=1, pretrained=False, rect=True, seed=0, compile=False,
              optim={"warmup_steps": (1, 1)}, project=str(tmp_path / "runs"))
    first = train(**kw, stop_after_epochs=1, name="a")
    state = torch.load(first["last"], weights_only=True)
    assert state["step"] == [0, 6] and state["rect"]  # 13 photos, 2 at each step
    torch.save({**state, "epoch": -1, "step": [4, 6]}, tmp_path / "last.pt")  # as one saved within the first epoch
    train(**{**kw, "seed": None}, resume=str(tmp_path / "last.pt"), name="b")
    with (tmp_path / "runs" / "b" / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["epoch"] for r in rows] == ["0", "1"] and all(float(r["train/loss"]) > 0 for r in rows)


def _on_the_cpu(index, port, kwargs):
    """One of the two processes of a training without GPUs."""
    from eomt.engine.train import train

    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=index, world_size=2)
    try:
        train(**kwargs)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("kind", ["photos", "sets", "video"])
def test_two_processes_measure_and_save_what_one_does(tmp_path, kind):
    """At a learning rate of 0 the weights stay the first ones: two processes, with half of the validation each, give the
    metrics of one, choose its epoch and save its threshold."""
    from test_multiview import _init_checkpoint, _subject_coco

    from eomt.engine.train import train
    from eomt.serialization import load_raw

    images, ann = _subject_coco(tmp_path, n_s2=4, heights=(120, 90, 160))
    kw = dict(train_images=str(images), train_json=str(ann), val_images=str(images), val_json=str(ann), device="cpu", size="s",
              imgsz=112, rect=True, epochs=1, batch=1, nominal_batch=2, workers=0, seed=0, pretrained=False,
              project=str(tmp_path / "runs"), optim={"lr0": 0.0}, val={"best_key": "subject/f1", "group_by": "subject_id"},
              inference={"score": "presence", "conf_thres": "auto"})
    if kind != "photos":
        kw.update(init_weights=str(_init_checkpoint(tmp_path, images, ann)[1]),
                  **({"multiview": {"sets": {"max_views": 3}}} if kind == "sets" else
                     {"mode": "video", "video": {"frames": 2, "val_clips": 5}}))
    train(**kw, name="one")
    with socket.socket() as s:  # a free port
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_on_the_cpu, args=(port, {**kw, "name": "two"}), nprocs=2)
    rows, cks = [], []
    for name in ("one", "two"):
        with (tmp_path / "runs" / name / "metrics.csv").open() as f:
            (row,) = csv.DictReader(f)
        rows.append({k: float(v) for k, v in row.items() if k.startswith("val/")})
        cks.append(load_raw(tmp_path / "runs" / name / "weights" / "best.pt"))
    assert rows[1] == pytest.approx(rows[0], abs=1e-3, nan_ok=True)
    assert {"val/subject/f1", "val/segm/mAP", *{"photos": (), "sets": ("val/sets/subject/f1_set", "val/sets/match/f1"),
              "video": ("val/clips/idf1", "val/clips/flicker_alone")}[kind]} <= set(rows[0])
    assert cks[1]["best_metric"] == pytest.approx(cks[0]["best_metric"], abs=1e-3)
    assert cks[1]["inference"]["conf_thres"] == pytest.approx(cks[0]["inference"]["conf_thres"], abs=1e-3)
