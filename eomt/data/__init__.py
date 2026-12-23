"""COCO-format data loading, augmentation and autodownload for EoMT."""

from .clips import CocoClips, VideoConfig, collate_clips
from .coco import (
    CocoDetection,
    CocoInstanceSeg,
    CocoValImages,
    collate_train,
    collate_val,
    init_worker,
)
from .config import load_data_config
from .download import ensure_coco
from .subjects import CocoSubjectSets, SubjectSetConfig, collate_sets, subjects_from_file_names
from .transforms import AugConfig, TrainAugment, build_train_transform, build_val_transform

__all__ = [
    "AugConfig",
    "TrainAugment",
    "CocoDetection",
    "CocoInstanceSeg",
    "CocoValImages",
    "CocoSubjectSets",
    "CocoClips",
    "VideoConfig",
    "collate_clips",
    "SubjectSetConfig",
    "subjects_from_file_names",
    "collate_sets",
    "collate_train",
    "collate_val",
    "init_worker",
    "load_data_config",
    "ensure_coco",
    "build_train_transform",
    "build_val_transform",
]
