"""Dataset config (YAML) resolution for COCO-format datasets.

A dataset YAML describes where the COCO images and annotation JSONs live and
whether to auto-download COCO 2017 if missing::

    path: datasets/coco
    train_images: train2017
    train_json: annotations/instances_train2017.json
    val_images: val2017
    val_json: annotations/instances_val2017.json
    download: true            # fetch COCO 2017 from cocodataset.org if absent

The same YAML is the **run config**: everything a training run needs besides the data, written out in one file, so that
the dataset holds only images, annotations and its attributes' names, types and categories, and the YAML says how a
model is trained on it and how it is to be run (``sample_data/run.yaml`` is a commented template). Every section is
optional; each is one settings section of :func:`eomt.engine.train.train`::

    attributes:                    # the per-instance heads to train (an attribute of the data left out is not) and how
      side: {flip_aware: {left: right}}             # each one learns (eomt.data.coco.BEHAVIOR_KEYS); without the
      area: {log: true, range: [0, 50000], crop: scale}   # section, every attribute as the data declares it
      pose:
    aug: {min_scale: 0.6}          # AugConfig
    model: {quality_weight: 0}     # ModelConfig: architecture and loss weights of a new model
    optim: {lr0: 5.0e-5}           # OptimConfig: optimizer, schedule, EMA, masked attention
    aux: {class_weights: true}     # AuxConfig: how the attribute heads train
    val: {interval: 1}             # ValConfig: validation and best.pt
    multiview: {trainable: new}    # MultiviewConfig: a post-training on sets of photos of one subject
    video: {frames: 5}             # VideoConfig: a training on clips made of the photos, with `mode: video` in `train`
    train:                         # train() keywords: epochs, batch, imgsz, init_weights, project, name, ...
      epochs: 20
      init_weights: ../runs/base/weights/best.pt
    inference:                     # saved in every checkpoint; the defaults of predict() with that model
      conf_thres: 0.25

Explicit arguments (code, command line) beat the YAML, which beats ``train()``'s defaults. Relative paths (``path``,
``train.init_weights``, ``train.project``, ``train.pretrained`` when it is a folder, ``multiview.val_sets``) are relative
to the YAML. The model size and the device are not part of it (``EoMT("l")`` / ``--size``, ``--device``): a warm start
takes the size from its checkpoint.
"""

from __future__ import annotations

import difflib
import warnings
from pathlib import Path
from typing import Any

import yaml

from ..config import read_numbers
from .download import ensure_coco

#: Path-valued keys of the ``train`` section, resolved against the YAML.
_TRAIN_PATH_KEYS = ("init_weights", "project")
#: train() keywords the ``train`` section cannot set: the data paths are the YAML's top level, the size and the device
#: are chosen when the model is built.
_TRAIN_RESERVED = ("train_images", "train_json", "val_images", "val_json", "size", "device")
#: The settings sections (the keyword of train() each one is passed as).
_SECTIONS = ("attributes", "aug", "model", "optim", "aux", "val", "multiview", "video", "train", "inference")
_KEYS = {"path", "train_images", "train_json", "val_images", "val_json", "download", *_SECTIONS}


def _read_config(yaml_path: Path) -> dict:
    """The YAML with its sections checked and its relative paths made absolute against its folder."""
    with open(yaml_path) as f:
        cfg = read_numbers(yaml.safe_load(f) or {})
    here = yaml_path.parent
    for key in _SECTIONS:
        if cfg.get(key) is not None and not isinstance(cfg[key], dict):
            raise ValueError(f"`{key}` in {yaml_path} must be a mapping, got {type(cfg[key]).__name__}")
    unknown = sorted(map(str, set(cfg) - _KEYS))
    for key in unknown:
        near = {*difflib.get_close_matches(key, _SECTIONS, 3, 0.6), *difflib.get_close_matches(key, _KEYS, 1, 0.8)}
        near = sorted(k for k in near if abs(len(k) - len(key)) < 2)
        if near:  # a misspelt one; another program's key only warns
            raise ValueError(f"{yaml_path}: unknown key {key!r}; near it: {', '.join(near)}")
    if unknown:
        warnings.warn(f"{yaml_path}: unknown keys {unknown} ignored", stacklevel=3)
    reserved = set(cfg.get("train") or {}) & set(_TRAIN_RESERVED)
    if reserved:
        raise ValueError(f"{yaml_path}: `train` cannot set {sorted(reserved)} (the data paths go at the top level; the size "
                         "and device when the model is built: EoMT(size) / --size, --device)")
    if cfg.get("path") is not None:
        cfg["path"] = str((here / cfg["path"]).resolve())
    for key in _TRAIN_PATH_KEYS:
        if isinstance((cfg.get("train") or {}).get(key), str):
            cfg["train"][key] = str((here / cfg["train"][key]).resolve())
    start = (cfg.get("train") or {}).get("pretrained")
    if isinstance(start, str) and start not in ("dinov2", "coco") and (here / start).is_dir():  # else a Hub repository
        cfg["train"]["pretrained"] = str((here / start).resolve())
    if isinstance((cfg.get("multiview") or {}).get("val_sets"), str):
        cfg["multiview"]["val_sets"] = str((here / cfg["multiview"]["val_sets"]).resolve())
    return cfg


def _resolve(root: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    p = Path(value)
    return p if p.is_absolute() else root / p


def load_data_config(yaml_path: str | Path, *, autodownload: bool = True, root: str | Path | None = None) -> dict[str, Any]:
    """Resolve a dataset YAML into absolute train/val image and JSON paths.

    If ``download: true`` (and ``autodownload``) and the expected files are
    missing, COCO 2017 is downloaded into ``path``. ``root`` replaces the YAML's ``path`` (the folder the data paths
    are relative to), e.g. for a YAML bundled with the package whose data lives elsewhere.
    """
    yaml_path = Path(yaml_path).resolve()
    cfg = _read_config(yaml_path)
    root = Path(root).resolve() if root is not None else Path(cfg.get("path") or yaml_path.parent)

    train_images = _resolve(root, cfg.get("train_images"))
    train_json = _resolve(root, cfg.get("train_json"))
    val_images = _resolve(root, cfg.get("val_images"))
    val_json = _resolve(root, cfg.get("val_json"))

    want_train = train_json is not None
    want_val = val_json is not None
    missing = any(
        p is not None and not p.exists()
        for p in (train_images, train_json, val_images, val_json)
    )

    if cfg.get("download") and autodownload and missing:
        paths = ensure_coco(root, train=want_train, val=want_val)
        train_images = train_images or paths["train_images"]
        train_json = train_json or paths["train_json"]
        val_images = val_images or paths["val_images"]
        val_json = val_json or paths["val_json"]

    return {
        **{key: cfg.get(key) for key in _SECTIONS if key != "train"},
        "train": cfg.get("train") or {},
        "path": str(root),
        "train_images": str(train_images) if train_images else None,
        "train_json": str(train_json) if train_json else None,
        "val_images": str(val_images) if val_images else None,
        "val_json": str(val_json) if val_json else None,
    }
