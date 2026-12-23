"""Training, validation and inference engines for EoMT."""

from .match import match
from .predict import (group_owners, photo_similarity, predict, predict_batch, predict_image, predict_set,
                      predict_subject, similar_groups, subject_groups)
from .train import AuxConfig, ModelConfig, MultiviewConfig, OptimConfig, ValConfig, check_train, train
from .validate import evaluate, evaluate_detection, evaluate_sets, sweep
from .video import Tracker, evaluate_clips, track

__all__ = [
    "train", "check_train", "ModelConfig", "OptimConfig", "AuxConfig", "ValConfig", "MultiviewConfig",
    "evaluate", "evaluate_detection", "evaluate_sets", "sweep",
    "predict", "predict_batch", "predict_image", "predict_set", "predict_subject", "match",
    "track", "Tracker", "evaluate_clips",
    "subject_groups", "similar_groups", "photo_similarity", "group_owners",
]
