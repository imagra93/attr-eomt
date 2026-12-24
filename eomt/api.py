"""The high-level :class:`EoMT` interface: build or load a model, then ``train`` / ``val`` / ``predict`` / ``match``.

    from eomt import EoMT

    model = EoMT("l")                               # a new large model (from EoMT trained on COCO)
    model.train(data="run.yaml")                    # the run config: data, attribute heads, settings
    model = EoMT("runs/train/eomt-l")               # a trained run (everything read from its checkpoint)
    model.val()                                     # on its own validation data
    results = model.predict("images/", plot=True)
    linked = model.match("photos/subject_42/")      # one identity per physical instance across the photos

The class is a thin layer over the engine functions (:mod:`eomt.engine`); the network itself is
:class:`~eomt.model.EoMTModel`, ``model.model``.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Collection
from pathlib import Path

from ._log import LOG
from .config import AUTO, INFERENCE_DEFAULTS, SIZES, check_score
from .data import CocoValImages, load_data_config
from .device import compile_error, resolve_device
from .model import build_model, check_pretrained, load_pretrained
from .serialization import (
    download_from_hub,
    format_summary,
    is_hf_ref,
    load_model,
    load_raw,
    resolve_checkpoint,
    save_checkpoint,
    summarize_checkpoint,
    wrap_checkpoint,
)

#: Named dataset aliases: a YAML config bundled with the package, and the dataset folder its data lives in.
_DATASET_ALIASES = {"coco": str(Path(__file__).resolve().parent / "configs" / "coco.yaml")}


def _datasets_dir() -> Path:
    """Where the bundled datasets live (``data="coco"`` downloads COCO 2017 there): ``$EOMT_DATASETS``, else
    ``./datasets`` under the current directory."""
    return Path(os.environ.get("EOMT_DATASETS") or "datasets").expanduser().resolve()
#: The settings sections of a run (``train()`` keywords and run config sections), merged key by key.
_SECTIONS = ("attributes", "aug", "model", "optim", "aux", "val", "multiview", "video", "inference")


#: What :meth:`EoMT.push_to_hub` leaves out of the record of the run: where its data lies on the machine that trained it.
_PRIVATE_RUN_KEYS = ("train_images", "train_json", "val_images", "val_json", "provenance")


def _public_meta(meta: dict | None) -> dict:
    """``model.meta`` without the run's local paths and provenance (nor those of an average's checkpoints), and without the
    metrics per value of an image field (their names hold the field's values): what a checkpoint published on the Hub
    carries."""
    meta = {k: v for k, v in (meta or {}).items() if k != "averaged"}
    rc = meta.get("run_config")
    if isinstance(rc, dict):
        rc = {k: v for k, v in rc.items() if k not in _PRIVATE_RUN_KEYS}
        start = rc.get("pretrained")
        if isinstance(start, str) and start not in ("dinov2", "coco") and not re.fullmatch(r"[\w.-]+/[\w.-]+", start):
            del rc["pretrained"]  # a folder, not a Hub repository
        if isinstance(rc.get("multiview"), dict):
            rc["multiview"] = {k: v for k, v in rc["multiview"].items() if k != "val_sets"}
        meta["run_config"] = rc
    if isinstance(meta.get("metrics"), dict):
        meta["metrics"] = {k: v for k, v in meta["metrics"].items() if "=" not in k}
    return meta


def _looks_like_checkpoint(spec: str | Path) -> bool:
    """True if ``spec`` points at a checkpoint file, a run/weights folder, or a Hub ref."""
    if is_hf_ref(spec):
        return True
    p = Path(spec)
    if p.suffix == ".pt" or p.is_file():
        return True
    return p.is_dir() and any((p / sub).is_file() for sub in ("best.pt", "last.pt", "weights/best.pt", "weights/last.pt"))


def _inference_kw(model, **given) -> dict:
    """Each setting as the call gives it, else as the checkpoint saved it, else :data:`INFERENCE_DEFAULTS`."""
    saved = getattr(model, "inference", None) or {}
    kw = {k: given[k] if given.get(k) is not None else saved.get(k, d) for k, d in INFERENCE_DEFAULTS.items()}
    check_score(kw["score"])
    return kw


def _resolve_imgsz(imgsz: int | None, model) -> int:
    """An inference input size: the model's trained one by default; a size that is no multiple of the patch (14) is
    rounded down to one, with a warning (``imgsz=900`` becomes 896)."""
    if imgsz is None:
        return int(model.image_size)
    ps = int(getattr(model, "patch_size", 14))
    snapped = max(ps, (int(imgsz) // ps) * ps)
    if snapped != int(imgsz):
        warnings.warn(f"imgsz={imgsz} is not a multiple of patch size {ps}; using {snapped} instead.", stacklevel=3)
    return snapped


def _resolve_data(data: str | Path, *, autodownload: bool = True) -> dict:
    """A dataset spec (an alias like ``"coco"`` or a YAML path) as absolute paths and run config sections."""
    yaml_path = _DATASET_ALIASES.get(str(data), str(data))
    if not Path(yaml_path).is_file():
        raise FileNotFoundError(f"dataset config not found: {yaml_path!r}. Pass a dataset YAML path or one of "
                                f"{sorted(_DATASET_ALIASES)}.")
    if str(data) in _DATASET_ALIASES:
        return load_data_config(yaml_path, root=_datasets_dir() / str(data), autodownload=autodownload)
    return load_data_config(yaml_path, autodownload=autodownload)


def _train_kwargs(data: str | Path | None, kw: dict, *, ckpt: str | None, resume: bool, size: str, device: str,
                  pretrained: bool | str, autodownload: bool = True) -> dict:
    """The keywords of :func:`eomt.engine.train.train` for ``EoMT(...).train(data, resume=resume, **kw)``: the run
    config's, beaten by ``kw`` (a section given as a mapping merged over the YAML's key by key), and the model's
    checkpoint as the start of the run."""
    if data is None and resume:
        raise ValueError("a resume takes the run config its run was trained with (the data and the settings are read from "
                         "it, not from the checkpoint): train('run.yaml', resume=True), --data run.yaml")
    data = "coco" if data is None else data
    cfg = _resolve_data(data, autodownload=autodownload)
    if not (cfg["train_images"] and cfg["train_json"]):
        raise ValueError(f"dataset {data!r} has no train split (train_images / train_json).")
    hp = dict(cfg["train"])
    yaml_init = hp.pop("init_weights", None)
    hp.update({k: v for k, v in kw.items() if k not in _SECTIONS})
    for key in _SECTIONS:
        yaml_v, code_v = cfg.get(key), kw.get(key)
        if isinstance(yaml_v, dict) and isinstance(code_v, dict):
            hp[key] = {**yaml_v, **code_v}
        elif code_v is not None or yaml_v is not None:
            hp[key] = code_v if code_v is not None else yaml_v
    if ckpt is not None:
        hp["resume" if resume else "init_weights"] = ckpt
    elif yaml_init and "init_weights" not in kw:
        hp["init_weights"] = yaml_init
    hp.setdefault("pretrained", pretrained)
    return {"train_images": cfg["train_images"], "train_json": cfg["train_json"], "val_images": cfg["val_images"],
            "val_json": cfg["val_json"], "size": size, "device": device, **hp}


def check_train(data: str | Path | None = None, start: str | Path = "l", *, resume: bool = False, **kw) -> dict:
    """Check a training run as ``EoMT(start).train(data, resume=resume, **kw)`` would start it, without training,
    without a GPU and without loading the model: the run config (its sections, their keys and values), the keywords,
    and the files the run reads (the data, the checkpoint it starts from, the fixed validation sets). Nothing is
    downloaded. Raises on the first problem, else returns the run's settings
    (:func:`eomt.engine.train.check_train`). ``model="s"`` (a size or a checkpoint) says the start too; ``model`` as a
    mapping is the settings section of that name, as in ``train``."""
    from .engine.train import check_train as _check

    if isinstance(kw.get("model"), (str, Path)):
        start = kw.pop("model")
    ckpt = str(start) if _looks_like_checkpoint(start) else None
    if ckpt is None and str(start) not in SIZES:
        raise ValueError(f"{start!r} is neither a known size {tuple(SIZES)} nor an existing checkpoint.")
    if resume and ckpt is None:
        raise ValueError("resume=True continues the run of a checkpoint: check_train(data, '<run>/weights/last.pt')")
    kwargs = _train_kwargs(data, kw, ckpt=ckpt, resume=resume, size="l" if ckpt else str(start), device="cpu",
                           pretrained="coco", autodownload=False)
    kwargs.pop("device")
    if ckpt is not None:
        kwargs.pop("size")  # the run takes it from the checkpoint
    return _check(**kwargs)


class EoMT:
    """An EoMT model with ``train`` / ``val`` / ``predict`` / ``match``.

    Construct from a model size (``"s"`` / ``"b"`` / ``"l"``: a new model that starts from EoMT trained on COCO, all but
    its classes, or with ``pretrained=True`` from the DINOv2 backbone alone: :func:`eomt.model.load_pretrained`) or a
    checkpoint (a ``.pt`` file, a run / weights folder or a ``hf://`` reference: the size, classes, input size,
    attribute heads and settings are read from it). ``ema=True`` loads a trainer state's
    (``last.pt``) EMA weights instead of its raw ones.

    ``tensorrt`` compiles a checkpoint's model as it loads (:meth:`compile`), in any form a service keeps the setting
    (:func:`eomt.engine.tensorrt.setting`: on / off, a mapping, ``"batch=1,tiles=on"``); left out, ``$EOMT_TENSORRT``
    says the same, so a service turns TensorRT on from its environment alone. ``tensorrt=False`` keeps PyTorch.
    """

    def __init__(self, model: str | Path = "l", *, device: str = "auto", pretrained: bool | str = "coco",
                 ema: bool = False, tensorrt=None, **build_kwargs):
        check_pretrained(pretrained)
        self.device = device
        self._ckpt: str | None = None
        self._pretrained = pretrained
        self._build_kwargs = build_kwargs
        if isinstance(model, (str, Path)) and _looks_like_checkpoint(model):
            self._model = load_model(model, device=device, ema=ema)
            self._ckpt = str(model)
            self.size = self._model.size
            self._compile_at_load(tensorrt)
        elif ema:
            raise ValueError("ema=True loads a trainer state's EMA weights: give a checkpoint, not a size")
        elif str(model) in SIZES:
            self.size = str(model)
            self._model = None  # built lazily (no wasted load of its start before train())
        else:
            raise ValueError(f"{model!r} is neither a known size {tuple(SIZES)} nor an existing checkpoint.")

    # ----------------------------------------------------------- huggingface
    @classmethod
    def from_pretrained(cls, repo_id: str, *, filename: str = "model.pt", revision: str | None = None,
                        device: str = "auto", tensorrt=None) -> EoMT:
        """Load a model from a Hugging Face Hub repo (downloaded once, then cached): ``EoMT.from_pretrained(
        "owner/eomt-l-coco")``. ``revision`` pins a branch, tag or commit; ``filename`` selects the checkpoint;
        ``tensorrt`` as in the constructor."""
        self = cls.__new__(cls)
        self.device, self._pretrained, self._build_kwargs = device, "coco", {}
        self._model = load_model(download_from_hub(f"hf://{repo_id}/{filename}", revision=revision), device=device)
        self._ckpt = f"hf://{repo_id}/{filename}"
        self.size = self._model.size
        self._compile_at_load(tensorrt)
        return self

    def _compile_at_load(self, value) -> None:
        """:meth:`compile` with the setting ``value``, else ``$EOMT_TENSORRT``'s, when it is on."""
        from .engine.tensorrt import ENV, setting

        spec = setting(os.environ.get(ENV) if value is None else value)
        if spec is not None:
            self.compile(**spec)

    def push_to_hub(self, repo_id: str, *, filename: str = "model.pt", private: bool = True,
                    commit_message: str = "Upload EoMT checkpoint") -> str:
        """Upload this model (a :meth:`save` checkpoint) to a Hugging Face Hub repo, created if absent and **private** by
        default (an existing repo of the other visibility is refused). The checkpoint leaves out where the run's data
        lies (its local paths and provenance) and the metrics per value of an image field. Needs a Hub token
        (``huggingface-cli login`` or ``HF_TOKEN``). Returns the repo URL."""
        import tempfile

        from huggingface_hub import HfApi

        if Path(filename).name != filename or filename in ("", ".", ".."):
            raise ValueError(f"filename {filename!r}: a plain file name, without folders")
        api = HfApi()
        api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
        if bool(api.repo_info(repo_id, repo_type="model").private) != bool(private):
            raise ValueError(f"{repo_id} already exists and is {'public' if private else 'private'}; asked for "
                             f"{'private' if private else 'public'}: change its visibility on the Hub first")
        m = self.model
        meta = getattr(m, "meta", None)
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / filename
            m.meta = _public_meta(meta)
            try:
                self.save(local)
            finally:
                m.meta = meta
            api.upload_file(path_or_fileobj=str(local), path_in_repo=filename, repo_id=repo_id, repo_type="model",
                            commit_message=commit_message)
        return f"https://huggingface.co/{repo_id}"

    # ------------------------------------------------------------------ model
    @property
    def model(self):
        """The underlying :class:`~eomt.model.EoMTModel` (built on demand)."""
        if self._model is None and self._ckpt is not None:  # released by train(): reload it
            self._model = load_model(self._ckpt, device=self.device)
        if self._model is None:
            self._model = build_model(self.size, **self._build_kwargs)
            if self._pretrained:
                load_pretrained(self._model, self._pretrained)
            self._model = self._model.to(resolve_device(self.device)).eval()
        return self._model

    # ------------------------------------------------------------------ train
    def train(self, data: str | Path | None = None, *, resume: bool = False, **kw) -> dict:
        """Train on a COCO-format dataset (:func:`eomt.engine.train.train`).

        ``data`` is a run config YAML (or ``"coco"``, a new run's default: COCO 2017, downloaded on first use into
        ``$EOMT_DATASETS/coco``, else ``./datasets/coco``): the data paths and the settings sections. Keywords beat it: a
        top-level keyword (``epochs``, ``batch``, ...) replaces the YAML's ``train`` value, and a section given as a mapping
        (``optim={"lr0": 5e-5}``) is merged over the YAML's section key by key. A model loaded from a checkpoint is
        warm-started from it (weights only, a new run), or with ``resume=True`` continues that run (its ``last.pt``), with
        the ``data`` it was trained with. ``mode="video"`` trains it to follow objects through a video, on clips made of the
        photos (then :meth:`track`). Returns the engine's result dict and loads the best weights into this object.
        :func:`check_train` checks the same run without training it.
        """
        from .engine.train import train as _train

        if resume and self._ckpt is None:
            raise ValueError("resume=True continues the run this model was loaded from: EoMT('<run>/weights/last.pt')")
        kwargs = _train_kwargs(data, kw, ckpt=self._ckpt, resume=resume, size=self.size, device=self.device,
                               pretrained=self._pretrained)
        self._model = None  # the training loads the checkpoint itself; this copy would only hold GPU memory
        result = _train(**kwargs)
        best = result.get("best") or result.get("last")
        if best:
            self._model = load_model(best, device=self.device)
            self._ckpt = best
        return result

    # -------------------------------------------------------------------- val
    def _run_config(self, run) -> dict:
        """The recorded run: ``run`` (a run folder, its ``args.yaml`` or one of its checkpoints), else this model's."""
        if run is None:
            return dict((getattr(self.model, "meta", None) or {}).get("run_config") or {})
        import yaml

        p = Path(run)
        if p.is_dir() and (p / "args.yaml").is_file():
            p = p / "args.yaml"
        rc = yaml.safe_load(p.read_text()) if p.suffix in (".yaml", ".yml") else load_raw(resolve_checkpoint(p)).get("run_config")
        return dict(rc or {})

    def val(self, data: str | Path | None = None, *, batch: int = 4, workers: int = 4, conf_thres: float = 0.0,
            max_det: int = 100, imgsz: int | None = None, augment: bool | dict = False, tiles: bool | int | dict = False,
            attributes: bool = True, multiview: bool | dict = False, run: str | Path | None = None,
            sets_file: str | Path | None = None, group_by: str | list[str] | None = None,
            score: str = "quality") -> dict:
        """Evaluate on a validation split, returning COCO metrics (``segm/*`` and ``bbox/*``; ``bbox/*`` only for the
        detect family) and, for a model with attribute heads, ``aux_acc/<head>`` (accuracy) and ``aux_mae/<head>``
        (regression heads, real units), scored on the same predictions as the mAP: over the instances that a detection of
        their class finds. The columns of these names in ``metrics.csv`` are close, not equal: a training scores the
        queries it matches to the instances.

        ``data``: a run config YAML (or ``"coco"``); by default the validation data of the run that trained this model
        (or of ``run``). ``imgsz`` overrides the input size (any multiple of 14). ``augment`` / ``tiles`` evaluate
        with test-time augmentation / tiled inference (see :mod:`eomt.tta`). ``group_by`` (an image
        field) adds the mAP per value of the field. ``score``: what the detections are ranked by
        (:data:`~eomt.config.SCORES`); ``"quality"`` whatever the checkpoint's ``inference`` says, as a
        training run validates, so that the numbers compare with its ``metrics.csv``.

        ``multiview=True`` runs the validation of a multi-view post-training as the trainer runs it, with the same keys
        as its ``metrics.csv`` (without ``val/``): the photos one by one and the sets of photos of each subject, from
        the run's ``multiview`` settings (a mapping replaces them). ``run`` (a run folder, its ``args.yaml`` or one of
        its checkpoints) scores this model as that run validated its own; ``sets_file`` (a run's ``val_sets.json``)
        fixes the sets, so that two models, or two versions of a dataset, are scored on the same sets.
        """
        from .engine.validate import evaluate

        model = self.model
        rc = self._run_config(run)
        if data is not None:
            cfg = _resolve_data(data)
            val_images, val_json = cfg["val_images"], cfg["val_json"]
        else:
            val_images, val_json = rc.get("val_images"), rc.get("val_json")
        if not (val_images and val_json):
            raise ValueError("no validation data: pass data=<run config YAML> (the checkpoint records none)")
        if check_score(score) != "quality" and multiview:
            raise ValueError("val(score=...): the photos one by one (the sets of a multi-view "
                             "validation are scored as the trainer scores them)")
        if multiview:
            return self._val_sets(rc, multiview, val_images, val_json, batch=batch, workers=workers,
                                  conf_thres=conf_thres, max_det=max_det, imgsz=imgsz, sets_file=sets_file,
                                  group_by=group_by)
        lb = bool(getattr(model, "preprocess_letterbox", True))
        val_ds = CocoValImages(val_images, val_json, imgsz=_resolve_imgsz(imgsz, model), letterbox=lb,
                               mean=model.pixel_mean, std=model.pixel_std, attributes=attributes)
        dev = next(model.parameters()).device
        return evaluate(model, val_ds, device=dev, batch_size=batch, num_workers=workers, conf_thres=conf_thres,
                        max_det=max_det, amp=True, augment=augment, tiles=tiles, group_by=group_by,
                        attributes=attributes, score=score)

    def _val_sets(self, rc: dict, multiview, val_images, val_json, *, batch, workers, conf_thres, max_det, imgsz,
                  sets_file, group_by) -> dict:
        """:meth:`val` with ``multiview``: the trainer's validation of a multi-view post-training, standalone."""
        from .data import AugConfig, CocoSubjectSets
        from .engine.train import MultiviewConfig, _section, build_val_parts, validate_parts
        from .reid import validate_group_by

        model = self.model
        rec = rc.get("multiview") if multiview is True else dict(multiview)
        if not rec or "sets" not in rec:
            raise ValueError("the run records no multi-view post-training of this version: pass run=<such a run> or "
                             "multiview=<MultiviewConfig settings>")
        mv = _section(MultiviewConfig, rec, "multiview")
        # the attribute labels: the model's heads over the val JSON's ids, checked against the model's categories
        probe = CocoValImages(val_images, val_json, imgsz=int(model.image_size), attributes=[s.name for s in model.aux_specs])
        mine = {s.name: s for s in model.aux_specs}
        for s in probe.aux_specs:
            if not s.regression and s.names != mine[s.name].names:
                raise ValueError(f"attribute {s.name!r}: the data's categories {s.names} differ from the model's "
                                 f"{mine[s.name].names}")
        fixed = sets_file or mv.val_sets
        parts = build_val_parts(val_images=val_images, val_json=val_json,
                                imgsz=imgsz or (rc.get("val") or {}).get("imgsz") or int(model.image_size),
                                aug_cfg=AugConfig.resolve(rc.get("aug") if isinstance(rc.get("aug"), dict) else None),
                                aux=(model.aux_specs, probe._attr_id_maps), sets=mv.sets, is_detect=model.family == "detect",
                                fixed=CocoSubjectSets.read_sets(fixed) if fixed else None,
                                rect=model.rect, patch_size=model.patch_size)
        aux = rc.get("aux") or {}
        link = {**_inference_kw(model),
                **{k: v for k, v in (rc.get("inference") or {}).items() if v not in (None, AUTO)}}
        metrics, _ = validate_parts(
            model, parts, device=next(model.parameters()).device, batch=batch, workers=workers, conf_thres=conf_thres,
            is_detect=model.family == "detect",
            max_det=max_det, amp=True, aux_iou_gate=float(aux.get("iou_gate", 0.5)),
            aux_class_gate=bool(aux.get("class_gate", True)),
            link_group_by=list(validate_group_by(mv.gate, model.aux_specs)) or None,
            link_conf=float(link["conf_thres"]), link_score=link["score"],
            thres=model.match_thres, group_by=group_by if group_by is not None else (rc.get("val") or {}).get("group_by"),
        )
        return metrics

    # ---------------------------------------------------------------- predict
    def predict(self, source, *, plot: bool = False, save: str | None = "runs/predict",
                conf_thres: float | None = None, max_det: int | None = None, mask_thresh: float | None = None,
                score: str | None = None, imgsz: int | None = None, batch: int = 8, stream: bool = False,
                amp: bool | str = "auto", augment: bool | dict = False, tiles: bool | int | dict = False,
                subject: bool = False, fill: bool = False, **draw):
        """Run inference on ``source``: an image file, a folder, a list of files, a PIL image, an RGB ``(H, W, 3)`` uint8
        array or a list of them (:func:`eomt.engine.predict.predict`): one result dict per image, on the CPU
        (``boxes`` / ``scores`` / ``classes`` / ``masks`` and, with attribute heads, ``aux`` / ``aux_values``), or a
        generator of them with ``stream=True``. ``batch`` photos per forward pass, in bf16 where the GPU has it.
        ``conf_thres`` / ``max_det`` / ``mask_thresh`` / ``score`` left out are the checkpoint's (its run config's
        ``inference``), else :data:`~eomt.config.INFERENCE_DEFAULTS`; ``imgsz`` the trained size. ``score`` is what
        ``conf_thres`` cuts and the detections are ranked by (:data:`~eomt.config.SCORES`): ``"quality"``, the class
        probability times the mask score; ``"class"``, the class probability alone; ``"presence"``, how likely the object
        is there whatever its mask (a detect model's is the class probability). ``plot=True`` renders every image
        under ``save``; ``augment`` / ``tiles`` add test-time augmentation / tiled inference; ``subject=True`` predicts
        the photos of each subject together (a model post-trained with ``multiview``): ``source`` holds one subject's
        photos, or a subfolder per subject; ``fill`` tops a subject's last group up with the photos before it (5 photos
        at 4 a time: two groups of 4). ``draw`` options: ``alpha``, ``draw_boxes``, ``show_scores``, ``color_by``.
        """
        from .engine.predict import predict as _predict

        return _predict(self.model, source, plot=plot, save=save,
                        **_inference_kw(self.model, conf_thres=conf_thres, max_det=max_det, mask_thresh=mask_thresh,
                                        score=score),
                        imgsz=_resolve_imgsz(imgsz, self.model), batch=batch, stream=stream, amp=amp, augment=augment,
                        tiles=tiles, subject=subject, fill=fill, **draw)

    # ------------------------------------------------------------------ track
    def track(self, source, *, plot: bool = False, save: str = "runs/track", conf_thres: float | None = None,
              max_det: int | None = None, mask_thresh: float | None = None, score: str | None = None,
              imgsz: int | None = None, amp: bool | str = "auto", max_gap: int | None = None, same_iou: float | None = None,
              average: bool = True, window: int = 8, memory: bool | None = None, whole: bool = False,
              on: EoMT | None = None, steady: bool = False, every: int = 1, fps: float | None = None,
              one_place: bool | None = None, context: bool = False, by_place: Collection[str] = (), wide: bool = False, **draw):
        """Follow the objects of a video: one result a frame as they are asked for, as :meth:`predict`'s and with
        ``track_ids``, who each object is: the same number in every frame that shows it, also after something hid it
        (:func:`eomt.engine.video.track`). In the end, ``.inventory()`` of what this returns: the objects of the video, one row
        for each. With any checkpoint.

        ``source``: a video file (it needs the ``track`` extra), a folder of images or a list of them, or any iterable of
        frames. ``plot=True`` also writes ``<save>/<name>.mp4`` as the results are read. ``max_gap``: the frames an object can
        be away and still be the same one (None: the whole video). ``one_place``: finds in the same place are one object, also
        when they say different classes, and its class is what its frames say together (None: with masks yes, with boxes no); with
        OpenCV, also those that keep to one place of the picture while it moves. ``same_iou``: the
        IoU from which two finds are one (None: 0.5, or 0.7 for those of a class without ``one_place``; 1: all stay). ``window``: an object is shown while the mean of its scores in its last
        ``window`` frames reaches ``conf_thres`` (1: by each frame's own), so that a dip does not hide it and what a frame
        hardly saw and the next ones did not is not shown. ``memory``: a model trained on video (``train(mode="video")``)
        starts each frame from the one before, and flickers less; None: only with ``window=1``, because the mean of frames that
        looked on their own says more. ``whole=True``, for a video that is over: it is seen to its end before
        the first result, and each frame shows what the video has, by the score of all its frames. ``average``: the attributes
        (``aux``) are the object's, by all the frames it was seen in so far (False: the frame's own). ``on``: another model,
        whose objects these lie on (marks on the parts of a thing): it follows them in the same frames, with its own inference
        settings, and each result says in ``on`` what each object lies on, ``{track_id, class, name, aux}`` or None, by all the
        frames so far; :meth:`tracker` with settings of its own also goes. ``steady``: what is shown goes with the picture (its
        optical flow): a contour does not dance, and what a frame misses stays on while its scores say so; with it, ``every=N``:
        the model looks at one frame out of N, and the others show what it said, where it is there. ``context``: the model sees
        each frame with the features of the last ones, carried by the same motion, and changes its mind less. ``by_place``: the attributes
        (and ``"class"``) that are of the place an object is in, such as its side: they are what all the frames have said of that
        place, so that a close-up keeps what showed from afar. ``wide``, for a model that takes several photos of one thing
        (``xview``): each frame goes with one seen before, taken from farther, that shows its place. ``conf_thres`` /
        ``max_det`` / ``mask_thresh`` / ``score`` / ``imgsz`` as in :meth:`predict`; ``draw`` options: ``alpha``,
        ``show_scores``."""
        from .engine.video import track as _track

        return _track(self.model, source, plot=plot, save=save, fps=fps, imgsz=_resolve_imgsz(imgsz, self.model), amp=amp,
                      max_gap=max_gap, same_iou=same_iou, average=average, window=window, memory=memory, whole=whole,
                      on=on.tracker() if isinstance(on, EoMT) else on, steady=steady, every=every, one_place=one_place,
                      context=context, by_place=by_place, wide=wide,
                      **_inference_kw(self.model, conf_thres=conf_thres, max_det=max_det, mask_thresh=mask_thresh, score=score),
                      **draw)

    def tracker(self, *, conf_thres: float | None = None, max_det: int | None = None, mask_thresh: float | None = None,
                score: str | None = None, imgsz: int | None = None, amp: bool | str = "auto", max_gap: int | None = None,
                same_iou: float | None = None, average: bool = True, window: int = 8, memory: bool | None = None,
                on: EoMT | None = None, steady: bool = False, live: float | None = None, one_place: bool | None = None,
                context: bool = False, by_place: Collection[str] = (), wide: bool = False):
        """:meth:`track` a frame at a time, for a camera: ``t = model.tracker(); result = t(frame)``, and ``t.reset()``
        before another video; ``t.inventory()``: the objects so far (:class:`eomt.engine.video.Tracker`). One for each video that
        runs at once. With ``steady``, ``t(frame, look=False)`` gives a frame without the model, in a few ms: what the last one
        showed, where it is now. For a screen that shows more frames than the model looks at. ``live=8``: the same without a
        wait: the model looks 8 times a second in a thread of its own, and every ``t(frame)`` comes back in a few ms."""
        from .engine.video import Tracker

        return Tracker(self.model, imgsz=_resolve_imgsz(imgsz, self.model), amp=amp, max_gap=max_gap, same_iou=same_iou,
                       average=average, window=window, memory=memory, on=on.tracker() if isinstance(on, EoMT) else on,
                       steady=steady, live=live, one_place=one_place, context=context, by_place=by_place, wide=wide,
                       **_inference_kw(self.model, conf_thres=conf_thres, max_det=max_det, mask_thresh=mask_thresh, score=score))

    # ------------------------------------------------------------------ match
    def match(self, source: str | Path, *, plot: bool = True, save: str | None = "runs/match",
              conf_thres: float | None = None, max_det: int | None = None, mask_thresh: float | None = None,
              score: str | None = None, imgsz: int | None = None, amp: bool | str = "auto",
              groups: list[list[int]] | None = None, group_by: tuple[str, ...] | str | None = "auto",
              sim_thres: float | None = None, fill: bool = False, **draw) -> dict:
        """Which detections across the photos of one subject (a folder) are the same physical instance
        (:func:`eomt.engine.match.match`): one identity per instance, with its members, fused attributes and values.

        The photos are linked by the model's set matcher when it has one (``multiview`` with ``matching``), else by the
        cosine of the per-query embedding the detector computes anyway (re-identification), at the threshold and within
        the gate
        (``group_by``: ``"class"`` and categorical attribute heads) its validation calibrated; ``sim_thres`` and
        ``group_by`` override them. A cross-view model predicts the photos together, its ``max_views`` at a time
        (``groups`` chooses them, and may repeat a photo as context, e.g. :func:`eomt.engine.predict.similar_groups`;
        ``fill`` tops the default last group up instead of leaving it short). With ``plot``, a grid of the photos
        colored by identity and a JSON summary are written under ``save``. ``conf_thres`` / ``max_det`` /
        ``mask_thresh`` / ``score`` as in :meth:`predict`.
        """
        from .engine.match import match as _match

        return _match(self.model, str(source), plot=plot, save=save,
                      **_inference_kw(self.model, conf_thres=conf_thres, max_det=max_det, mask_thresh=mask_thresh,
                                      score=score),
                      imgsz=_resolve_imgsz(imgsz, self.model), amp=amp, groups=groups, group_by=group_by,
                      sim_thres=sim_thres, fill=fill, **draw)

    # ------------------------------------------------------------------- save
    def save(self, path: str | Path, *, dtype: str | None = None) -> None:
        """Write a self-describing checkpoint (reloadable with ``EoMT(path)``), with everything the loaded checkpoint
        recorded (inference settings, link calibration, the run, the epoch and metrics it was saved at).

        ``dtype="bf16"`` (or ``"fp16"``) stores the weights and biases of the Linear and Conv layers in that precision,
        about half the file; ``EoMT(path)`` loads them back into an fp32 model (the rounded values). By default a model
        loaded from such a checkpoint is saved in its precision again; ``dtype="fp32"`` writes full precision."""
        import torch
        from torch import nn

        m = self.model
        state = m.state_dict()
        meta = dict(getattr(m, "meta", None) or {})
        saved_dtype = meta.pop("dtype", None)
        dtype = saved_dtype if dtype is None else (None if dtype == "fp32" else dtype)
        if dtype is not None:
            casts = {"bf16": torch.bfloat16, "fp16": torch.float16}
            if dtype not in casts:
                raise ValueError(f"dtype {dtype!r}: 'bf16', 'fp16' or 'fp32'")
            layers = {f"{name}.{p}" for name, mod in m.named_modules()
                      if isinstance(mod, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d))
                      for p in ("weight", "bias") if getattr(mod, p, None) is not None}
            state = {k: v.to(casts[dtype]) if k in layers and v.is_floating_point() else v for k, v in state.items()}
        ckpt = wrap_checkpoint(
            state, size=m.size, nc=m.nc, imgsz=m.image_size, names=m.names, task=m.family, aux_heads=m.aux_specs,
            aux_head_arch=m.aux_head_arch, letterbox=bool(getattr(m, "preprocess_letterbox", True)),
            loss_weights=m.loss_weights, num_upscale_blocks=m.num_upscale_blocks, fpn_scales=m.fpn_scales,
            norm_mean=m.pixel_mean, norm_std=m.pixel_std, patch_size=m.patch_size, rect=m.rect or None, xview=m.xview_cfg,
            matcher=m.matcher_cfg, match_thres=m.match_thres, detail_branch=getattr(m, "detail_cfg", None),
            box_maps=getattr(m, "box_maps", False) or None, propagate=getattr(m, "propagate", False) or None,
            link_group_by=list(m.link_group_by) if m.link_group_by else None,
            inference=getattr(m, "inference", None) or None, dtype=dtype, **meta,
        )
        save_checkpoint(ckpt, path)

    # ---------------------------------------------------------------- compile
    def compile(self, backend: str = "tensorrt", *, imgsz: int | None = None, batch: int = 8,
                augment: bool | dict = False, tiles: bool | int | dict = False, max_image_side: int | None = None,
                sets: bool | tuple[int, ...] = False, cache_dir: str | Path | None = None,
                max_gap: float | None = None, max_mask_gap: float | None = None) -> dict:
        """Run this model's passes through TensorRT engines (float16) for this GPU: one photo at ``imgsz`` (the
        checkpoint's by default), 2 to ``batch`` photos (8: :meth:`predict`'s default; 1 = the one-photo engine only),
        the TTA passes ``augment`` / ``tiles`` make on images up to ``max_image_side``, and with ``sets`` multiview sets
        (True: 2 to max_views photos; a tuple: those sizes), through one trunk engine and a head engine per set size.
        Each engine is checked against PyTorch first, its class logits within ``max_gap`` of their largest magnitude
        and its masks within ``max_mask_gap`` of their mean one (:data:`eomt.engine.tensorrt.MAX_GAP` and
        ``MAX_MASK_GAP`` by default); one that strays is not used. Anything no engine takes runs in PyTorch as before,
        with a warning the first time. Engines are kept on disk (``cache_dir``, default ``$EOMT_TENSORRT_CACHE`` or
        ``~/.cache/attr-eomt/tensorrt``, about the float16 weights' size each): compiling the same model again loads
        them in seconds. Needs a CUDA device and ``pip install "attr-eomt[tensorrt]"`` (torch-tensorrt matching your
        torch). Returns the report of :func:`eomt.engine.tensorrt.install`.

        A service gives the same arguments from its config or environment instead: ``EoMT(path, tensorrt=...)`` or
        ``$EOMT_TENSORRT`` (:func:`eomt.engine.tensorrt.setting`); ``sets`` is ignored by a single-photo model.

        ``backend="torch"`` puts the model's blocks through ``torch.compile`` instead
        (:meth:`~eomt.model.EoMTModel.compile_blocks`): nothing to install, a smaller gain, the precision of before.
        It runs those passes once, so the compilation (seconds for each kind) is done here and not at the first photos;
        any other pass compiles when it comes. Returns the passes run and the seconds they took."""
        if backend not in ("tensorrt", "torch"):
            raise ValueError(f"backend {backend!r}: 'tensorrt' or 'torch'")
        from .engine.predict import max_views, warm_up
        from .engine.tensorrt import MAX_GAP, MAX_MASK_GAP, EngineShape, install, plan
        from .tta import TTAConfig

        m = self.model
        size = _resolve_imgsz(imgsz, m)
        cfg = TTAConfig.resolve(augment, tiles)
        set_sizes = tuple(range(2, max_views(m) + 1)) if sets is True else tuple(sets or ())
        if not getattr(m, "xview_cfg", None):  # a single-photo model: no sets to build for
            set_sizes = ()
        if backend == "torch":
            self.uncompile()
            error = compile_error(next(m.parameters()).device)
            if error is not None:
                LOG.warning(f"[compile] torch.compile does not work here ({error}): the model runs as before")
                return {"passes": [], "build_s": 0.0}
            m.compile_blocks()
            return warm_up(m, [*plan(m, size, batch=batch, tta=cfg, max_image_side=max_image_side),
                               *(EngineShape(size // m.patch_size * m.patch_size, set_size=k) for k in set_sizes)])
        return install(m, plan(m, size, batch=batch, tta=cfg, max_image_side=max_image_side, set_sizes=set_sizes),
                       cache_dir=cache_dir, max_gap=MAX_GAP if max_gap is None else max_gap,
                       max_mask_gap=MAX_MASK_GAP if max_mask_gap is None else max_mask_gap)

    def uncompile(self) -> None:
        """Back to plain PyTorch for every pass (the engines are released)."""
        from .engine.tensorrt import uninstall

        if self._model is not None:
            uninstall(self._model)
            self._model.uncompile_blocks()

    # ------------------------------------------------------------------- info
    def info(self, *, verbose: bool = True) -> dict:
        """Summarize this model's checkpoint metadata (a model loaded from a checkpoint; :meth:`save` one first)."""
        if self._ckpt is None:
            raise ValueError("info() needs a checkpoint-backed model; save() one first.")
        summary = summarize_checkpoint(self._ckpt)
        if verbose:
            LOG.info(format_summary(summary))
        return summary

    def __repr__(self) -> str:
        return f"EoMT({f'ckpt={self._ckpt!r}' if self._ckpt else f'size={self.size!r}'})"
