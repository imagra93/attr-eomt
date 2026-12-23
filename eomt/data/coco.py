"""COCO-format datasets for EoMT instance segmentation.

``CocoInstanceSeg`` yields augmented ``(pixel_values, instance_masks,
class_labels)`` for training. ``CocoValImages`` yields preprocessed images plus
their ``image_id`` / original size for COCO-mAP evaluation (ground truth comes
straight from the annotation JSON via :mod:`pycocotools`).

COCO category ids are non-contiguous (up to 90); both datasets remap them to a
contiguous ``0..nc-1`` range (sorted by category id), and expose ``contig2cat``
to convert predictions back to original ids for ``COCOeval``.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import io
import math
import multiprocessing
import pickle
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image
from torch.utils.data import Dataset

from ..config import PATCH_SIZE, AuxHeadSpec, check_name
from ..preprocess import open_image, preprocess_numpy, rect_canvas
from .transforms import AugConfig, TrainAugment, build_val_transform, letterbox_target


def _build_category_maps(coco):
    """Return ``(cat2contig, contig2cat, names, num_classes)`` from a COCO handle."""
    cat_ids = sorted(coco.getCatIds())
    cat2contig = {c: i for i, c in enumerate(cat_ids)}
    contig2cat = {i: c for c, i in cat2contig.items()}
    cats = coco.loadCats(cat_ids)
    names = {cat2contig[c["id"]]: c["name"] for c in cats}
    return cat2contig, contig2cat, names, len(cat_ids)


def _resolve_applies_to(raw, cat2contig, contig_names, attr_name):
    """Resolve a definition's ``applies_to`` to a frozenset of contiguous primary ids.

    Entries may be category **names** (matched against ``contig_names``) or raw COCO
    category **ids** (mapped through ``cat2contig``). ``None`` ⇒ head applies to every
    primary class (returns ``None``). Unresolvable entries are warned about and dropped.
    """
    if raw is None:
        return None
    name2contig = {v: k for k, v in contig_names.items()}
    out: set[int] = set()
    for entry in raw:
        if isinstance(entry, str) and entry in name2contig:
            out.add(name2contig[entry])
        elif isinstance(entry, int) and entry in cat2contig:
            out.add(cat2contig[entry])
        else:
            warnings.warn(
                f"attribute {attr_name!r} 'applies_to' entry {entry!r} matches no "
                "category (by name or raw id); ignoring it.",
                stacklevel=2,
            )
    return frozenset(out)


def _find_dataset_root(json_file: Path) -> Path:
    """Dataset root that holds optional sidecar attribute files.

    The JSON's directory, or its parent when the JSON sits in an ``annotations/``
    subfolder (the COCO convention: ``<root>/annotations/instances_train.json``).
    """
    p = json_file.parent
    return p.parent if p.name == "annotations" else p


def _split_name(json_file: Path) -> str:
    """Infer the split name from a COCO json filename (``train`` / ``val`` / stem), by its words: ``instances_val2017``
    is ``val``, ``val_retrain`` too (not ``train``)."""
    import re

    stem = json_file.stem.lower()
    for word in re.split(r"[^a-z]+", stem):
        if word in ("train", "val"):
            return word
    for split in ("train", "val"):  # no such word: a name that contains one (``mytrainset``)
        if split in stem:
            return split
    return stem


def _load_attr_schema(root: Path):
    """Read ``<root>/attributes.yaml`` into a normalized top-level ``attributes`` list.

    Each head is ``{name, categories:[{id,name}], applies_to?}``. ``categories`` may be
    written as bare labels (auto-id 0..n-1) or explicit ``{id,name}`` dicts. A regression head is
    ``{name, type: regression, log?, range?, crop?, min_visible?, applies_to?}`` (no categories). Returns
    ``None`` when the schema file is absent.
    """
    import yaml

    schema_path = root / "attributes.yaml"
    if not schema_path.exists():
        return None
    doc = yaml.safe_load(schema_path.read_text()) or {}
    norm = []
    for d in doc.get("attributes") or []:
        cats = []
        for i, c in enumerate(d.get("categories") or []):
            if isinstance(c, dict):
                cats.append({"id": int(c["id"]), "name": str(c.get("name", c["id"]))})
            else:  # bare label -> auto id by position
                cats.append({"id": i, "name": str(c)})
        entry = {"name": d["name"], "categories": cats}
        for key in ("applies_to", "type", "log", "range", "crop", "min_visible", "flip_aware", "bins"):
            if d.get(key) is not None:
                entry[key] = d[key]
        norm.append(entry)
    return norm


def _load_attr_values(root: Path, json_file: Path):
    """Per-annotation attribute values keyed by **annotation id** (order-independent).

    Reads ``<root>/attributes/<split>.json`` (``{ann_id: {head: value}}``); values may
    be category labels or raw ids. Returns ``{int ann_id: {head: value}}`` or ``None``.
    """
    import json

    cand = root / "attributes" / f"{_split_name(json_file)}.json"
    if not cand.exists():
        return None
    raw = json.loads(cand.read_text())
    return {int(k): v for k, v in raw.items()}


def _sanitize_annotations(coco, json_file, *, masks: bool) -> None:
    """Make a COCO index safe to load from, once, instead of failing in a data worker mid-epoch: a missing ``iscrowd``
    is 0 (as COCOeval reads it), polygons of fewer than 3 points are dropped and, for a dataset of masks, so is an
    annotation left with no polygon (counted in one warning)."""
    dropped = 0
    kept = []
    for ann in coco.dataset.get("annotations", []):
        ann.setdefault("iscrowd", 0)
        seg = ann.get("segmentation")
        if isinstance(seg, list):
            ann["segmentation"] = seg = [p for p in seg if isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0]
            if masks and not seg:
                dropped += 1
                continue
        kept.append(ann)
    if dropped:
        warnings.warn(f"{json_file}: {dropped} annotation(s) without a valid polygon (fewer than 3 points) left out")
        coco.dataset["annotations"] = kept
        with contextlib.redirect_stdout(io.StringIO()):
            coco.createIndex()


def _merge_attribute_sidecar(coco, json_file) -> None:
    """Merge an optional on-disk attribute sidecar into the in-memory COCO handle.

    No-op unless ``<root>/attributes.yaml`` exists **and** the JSON has no embedded
    ``attributes`` (embedded definitions win — one source of truth). When it applies,
    the schema becomes the top-level ``attributes`` list and per-annotation values
    (keyed by annotation id) are written into each ``ann["attributes"]`` as raw
    category ids, after which discovery/loading is identical to the embedded case.
    So a plain COCO dataset always works; drop in the sidecar and it is picked up.
    """
    dataset = getattr(coco, "dataset", {}) or {}
    if dataset.get("attributes"):  # embedded schema present -> ignore sidecar
        return
    schema = _load_attr_schema(_find_dataset_root(Path(json_file)))
    if not schema:
        return
    dataset["attributes"] = schema
    name2id = {d["name"]: {c["name"]: c["id"] for c in d["categories"]} for d in schema}
    valid_ids = {d["name"]: {c["id"] for c in d["categories"]} for d in schema}
    regression = {d["name"] for d in schema if d.get("type") == "regression"}
    values = _load_attr_values(_find_dataset_root(Path(json_file)), Path(json_file)) or {}
    for ann in dataset.get("annotations", []) or []:
        vals = values.get(ann["id"])
        if not vals:
            continue
        merged = {}
        for head, v in vals.items():
            if head not in name2id:
                continue
            if head in regression:  # a number, validated by _attr_label
                merged[head] = v
                continue
            rid = name2id[head].get(v, name2id[head].get(str(v), v))  # a label (also a bare number's) or a raw id
            if isinstance(rid, int) and rid in valid_ids[head]:
                merged[head] = rid
        if merged:
            ann["attributes"] = {**ann.get("attributes", {}), **merged}


def _attr_label(spec: AuxHeadSpec, id_maps: dict, ann_attrs: dict, primary_cls: int) -> int | float:
    """Contiguous attribute id for one instance, or ``-100`` (ignored by the aux CE); for a regression head its
    value, or NaN (ignored).

    Ignored when the attribute is missing / out-of-vocab / not a valid number (never silently
    trained as class 0), **or** when the head is class-scoped (``applies_to``) and this instance's
    primary class is out of scope — the hard-routing choke point, so the loss /
    accuracy paths need no change (they already skip ignored labels).
    """
    ignored = math.nan if spec.regression else -100
    if spec.applies_to is not None and primary_cls not in spec.applies_to:
        return ignored
    if spec.regression:
        return _reg_value(spec, ann_attrs.get(spec.name))
    return id_maps[spec.name].get(ann_attrs.get(spec.name), -100)


def _reg_value(spec: AuxHeadSpec, v) -> float:
    """A regression value as a float, or NaN when it is missing, not a finite number, outside ``value_range`` or (with
    ``log``) not above -1."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return math.nan
    lo, hi = spec.value_range or (-math.inf, math.inf)
    if not lo <= v <= hi or (spec.log and v <= -1):
        return math.nan
    return float(v)


def _attr_tensor(spec: AuxHeadSpec, values) -> torch.Tensor:
    """One head's per-instance labels: ids (long, -100 = ignored) or regression values (float, NaN = ignored)."""
    return torch.tensor(values, dtype=torch.float32 if spec.regression else torch.long)


def _attr_ignored(spec: AuxHeadSpec, n: int) -> torch.Tensor:
    """``n`` ignored labels of one head."""
    return _attr_tensor(spec, [math.nan if spec.regression else -100] * n)


def _follow_aug(specs: list[AuxHeadSpec], attr_t: dict, info: dict) -> dict:
    """The attribute values after the augmentation, given what it measured per instance (``TrainAugment.last_info``):
    a ``crop="scale"`` value is multiplied by the fraction of the instance kept in view, a ``crop="ignore"`` one is
    dropped (NaN) when less than ``min_visible`` is kept, and a ``flip_aware`` category is swapped where the instance
    was flipped horizontally."""
    out = dict(attr_t)
    for s in specs:
        a = attr_t[s.name]
        if s.crop == "scale":
            out[s.name] = a * info["visible"]
        elif s.crop == "ignore":
            out[s.name] = a.masked_fill(info["visible"] < s.min_visible, math.nan)
        elif s.flip_aware:
            swap = torch.arange(s.num_classes)
            swap[list(s.flip_aware)] = torch.tensor(list(s.flip_aware.values()))
            out[s.name] = torch.where(info["flipped"] & (a >= 0), swap[a.clamp(min=0)], a)
    return out


def _resolve_flip_aware(raw, names: dict, attr_name: str) -> dict[int, int] | None:
    """A definition's ``flip_aware`` (``{category: category}`` by name) as contiguous ids; each pair swaps both ways, so
    ``{left: right}`` is enough."""
    if not raw:
        return None
    name2contig = {v: k for k, v in names.items()}
    out: dict[int, int] = {}
    for a, b in raw.items():
        if a not in name2contig or b not in name2contig:
            raise ValueError(f"attribute {attr_name!r}: flip_aware {a!r} -> {b!r} names a category it does not have "
                             f"({sorted(name2contig)})")
        a, b = name2contig[a], name2contig[b]
        if out.get(a, b) != b or out.get(b, a) != a:
            raise ValueError(f"attribute {attr_name!r}: flip_aware pairs a category with two others")
        out[a], out[b] = b, a
    return out


def _regression_spec(d: dict, anns: list, cat2contig: dict, applies_to) -> AuxHeadSpec:
    """A regression head from its definition, standardized by the statistics of this split's valid, in-scope values."""
    rng = d.get("range")
    crop = d.get("crop")
    min_visible = float(d.get("min_visible", 0.9))
    if crop not in (None, "scale", "ignore") or not 0.0 <= min_visible <= 1.0:
        raise ValueError(f"attribute {d['name']!r}: crop={crop!r} ('scale' or 'ignore'), min_visible={min_visible} (in [0, 1])")
    bins = tuple(float(b) for b in d["bins"]) if d.get("bins") else None
    if bins and list(bins) != sorted(set(bins)):
        raise ValueError(f"attribute {d['name']!r}: bins {list(bins)} must increase")
    spec = AuxHeadSpec(
        name=d["name"], num_classes=1, applies_to=applies_to, regression=True, log=bool(d.get("log", False)),
        value_range=(float(rng[0]), float(rng[1])) if rng is not None else None, crop=crop, min_visible=min_visible,
        bins=bins,
    )
    vals = [
        _attr_label(spec, {}, a.get("attributes", {}), cat2contig.get(a.get("category_id")))
        for a in anns
    ]
    t = torch.tensor([v for v in vals if not math.isnan(v)], dtype=torch.float64)
    if t.numel() == 0:
        warnings.warn(f"regression attribute {spec.name!r} has no valid value in this split", stacklevel=3)
    t = t.log1p() if spec.log else t
    spec.mean = float(t.mean()) if t.numel() else 0.0
    std = float(t.std()) if t.numel() > 1 else 1.0
    spec.std = std if std > 0 else 1.0
    return spec


#: How a head trains on an attribute (and, ``bins``, how its errors are reported): set by the run config
#: (``attributes:`` of the training YAML), not the data.
BEHAVIOR_KEYS = ("flip_aware", "crop", "min_visible", "log", "range", "applies_to", "bins")


def check_behaviors(attributes: dict) -> None:
    """Raise unless each attribute of a run config's ``attributes`` section has a name that can be one
    (:func:`eomt.config.check_name`) and sets keys of :data:`BEHAVIOR_KEYS` only."""
    for name, behavior in attributes.items():
        check_name(name)
        if not isinstance(behavior or {}, dict):
            raise ValueError(f"attribute {name!r}: {behavior!r}, where it takes a mapping of {', '.join(BEHAVIOR_KEYS)}")
        unknown = set(behavior or {}) - set(BEHAVIOR_KEYS)
        if unknown:
            raise ValueError(f"attribute {name!r}: unknown keys {sorted(unknown)} (allowed: {', '.join(BEHAVIOR_KEYS)})")


def _build_attribute_maps(coco, only: list[str] | dict | None = None, *, cat2contig=None, contig_names=None):
    """Discover secondary attributes from a COCO handle.

    ``only`` restricts the heads to those attributes; as a mapping ``{name: behavior}`` (the ``attributes`` section
    of a run config) it also sets how each one trains (:data:`BEHAVIOR_KEYS`), over whatever the data declares: the
    data holds the attributes' names, types and categories, the run config how they are learned.

    Reads the (non-standard but valid) top-level ``attributes`` list::

        "attributes": [
          {"name": "color", "categories": [{"id": 0, "name": "red"}, ...]},
          {"name": "posture", "categories": [...], "applies_to": ["cat", 7]},
        ]

    and the per-annotation ``"attributes": {"color": 0, "posture": 2}`` field.
    ``{"name": "cost", "type": "regression", "log": true, "range": [0, 20000]}`` defines a head that
    regresses a real number instead (``"attributes": {"cost": 812.5}``; ``log`` and ``range`` optional;
    ``"crop": "scale" | "ignore"`` and ``min_visible`` tie it to the augmentation, see :func:`_follow_aug`).
    ``"flip_aware": {"left": "right"}`` swaps those categories of an instance the augmentation flips horizontally.
    Falls back to inferring each attribute's id set from the annotations when a
    definition omits ``categories``. The optional ``applies_to`` scopes a head to a
    subset of primary classes (category names or raw ids); it is resolved against
    ``cat2contig`` / ``contig_names`` (pass them from ``_build_category_maps``).
    Returns ``(specs, id_maps)`` where ``id_maps`` is ``{attr_name: {raw_id:
    contiguous_id}}``.
    """
    dataset = getattr(coco, "dataset", {}) or {}
    defs = dataset.get("attributes") or []
    if only is not None:
        defs = [d for d in defs if d.get("name") in only]
    if isinstance(only, dict):
        missing = set(only) - {d.get("name") for d in defs}
        if missing:
            raise ValueError(f"attributes {sorted(missing)} are configured but not defined in the data")
        check_behaviors(only)
        defs = [{**d, **(only[d["name"]] or {})} for d in defs]
    if not defs:
        return [], {}

    cat2contig = cat2contig or {}
    contig_names = contig_names or {}
    anns = dataset.get("annotations") or []
    specs: list[AuxHeadSpec] = []
    id_maps: dict[str, dict] = {}
    for d in defs:
        name = d["name"]
        kind = d.get("type", "categorical")
        if kind not in ("categorical", "regression"):
            raise ValueError(f"attribute {name!r}: unknown type {kind!r} (categorical or regression)")
        if kind != "regression" and (d.get("crop") is not None or d.get("bins")):
            raise ValueError(f"attribute {name!r}: 'crop' and 'bins' apply to regression attributes only")
        if kind == "regression" and d.get("flip_aware"):
            raise ValueError(f"attribute {name!r}: 'flip_aware' applies to categorical attributes only")
        if kind == "regression":
            applies_to = _resolve_applies_to(d.get("applies_to"), cat2contig, contig_names, name)
            specs.append(_regression_spec(d, anns, cat2contig, applies_to))
            id_maps[name] = {}
            continue
        cats = d.get("categories")
        if cats:
            raw_ids = sorted({c["id"] for c in cats})
            raw2contig = {r: i for i, r in enumerate(raw_ids)}
            disp = {c["id"]: c.get("name", str(c["id"])) for c in cats}
        else:  # infer the id set straight from the annotations
            warnings.warn(
                f"attribute {name!r} has no explicit 'categories'; inferring its id "
                "set from this split's annotations. This map is NOT portable across "
                "splits — define 'categories' (or share train's id map) so train and "
                "val use the same contiguous ids.",
                stacklevel=2,
            )
            raw_ids = sorted(
                {a["attributes"][name] for a in anns if name in a.get("attributes", {})}
            )
            raw2contig = {r: i for i, r in enumerate(raw_ids)}
            disp = {r: str(r) for r in raw_ids}
        names = {raw2contig[r]: disp.get(r, str(r)) for r in raw_ids}
        applies_to = _resolve_applies_to(d.get("applies_to"), cat2contig, contig_names, name)
        specs.append(AuxHeadSpec(
            name=name, num_classes=len(raw2contig), names=names, applies_to=applies_to,
            flip_aware=_resolve_flip_aware(d.get("flip_aware"), names, name),
        ))
        id_maps[name] = raw2contig
    return specs, id_maps


class PhotoRecords:
    """One record per photo, pickled one after the other into one byte array: what the data workers read.

    A forked worker shares its parent's memory until either writes to it, and reading a Python object writes to it (its
    reference count). So an index of Python objects, as pycocotools' is, ends up copied into every worker, page by page,
    as the photos go by: gigabytes each with a large annotation file. An array has one reference count for all its bytes:
    they stay shared, and a worker unpickles the photo it needs (some 0.1 ms)."""

    def __init__(self, records):
        buf, ends = bytearray(), [0]
        for record in records:
            buf += pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
            ends.append(len(buf))
        self._bytes, self._ends = np.frombuffer(buf, np.uint8), np.array(ends)

    def __len__(self) -> int:
        return len(self._ends) - 1

    def __getitem__(self, i: int):
        i = range(len(self))[i]  # a negative index too; IndexError past the end
        return pickle.loads(self._bytes[self._ends[i]:self._ends[i + 1]])


def init_worker(_worker_id: int = 0) -> None:
    """``worker_init_fn`` of every data loader here: the objects a forked worker inherits stay out of its garbage
    collections. One full collection visits, and so copies, all of them (see :class:`PhotoRecords`)."""
    gc.freeze()


class _FromRecords:
    """A dataset whose items are read from :class:`PhotoRecords` (``self._records``: per photo, its image entry and its
    annotations) and not from its COCO index (``self.coco``), which only the main process uses: a worker that is started
    afresh (macOS, Windows, Python 3.14) gets the dataset without it."""

    def _pack(self, annotations: bool = True) -> None:
        self._records = PhotoRecords((self.coco.imgs[i], self.coco.imgToAnns.get(i, []) if annotations else [])
                                     for i in self.ids)

    def __getstate__(self) -> dict:
        starting_a_process = multiprocessing.context.get_spawning_popen() is not None  # and not a copy, or a file
        return {**self.__dict__, "coco": None} if starting_a_process else self.__dict__


def _ann_rle(ann: dict, info: dict) -> dict:
    """The RLE of an annotation of the photo ``info`` (pycocotools' ``annToRLE``, without its index)."""
    from pycocotools import mask as mask_utils

    seg = ann["segmentation"]
    if isinstance(seg, list):  # polygons: the parts of one instance
        return mask_utils.merge(mask_utils.frPyObjects(seg, info["height"], info["width"]))
    if isinstance(seg["counts"], list):  # an uncompressed RLE
        return mask_utils.frPyObjects(seg, info["height"], info["width"])
    return seg


def _nonempty_rles(anns: list, info: dict) -> tuple[list, list]:
    """The annotations of the photo ``info`` whose mask has a pixel, and their RLEs (the pixel count is read from the
    RLE: nothing decoded)."""
    from pycocotools import mask as mask_utils

    rles = [_ann_rle(a, info) for a in anns]
    area = mask_utils.area(rles) if rles else []
    keep = [i for i, a in enumerate(area) if a > 0]
    return [anns[i] for i in keep], [rles[i] for i in keep]


def _decode_into(rles: list, hw: tuple[int, int], extra: int = 0) -> torch.Tensor:
    """``(len(rles) + extra, *hw)`` uint8: the RLEs decoded into one buffer (no per-mask copies to stack), the ``extra``
    planes zero. Each plane keeps the column-major order pycocotools decodes to (the tensor is a transposed view, as
    ``annToMask``'s arrays are): a transposing copy of every full-resolution mask would cost more than the rest of the
    augmentation (:class:`~eomt.data.transforms.TrainAugment` reads any layout and gives the same values)."""
    from pycocotools import mask as mask_utils

    h, w = hw
    buf = np.zeros((len(rles) + extra, w, h), np.uint8) if extra else np.empty((len(rles), w, h), np.uint8)
    for k, rle in enumerate(rles):
        buf[k] = mask_utils.decode(rle).T  # (w, h) C-ordered: a plain copy
    return torch.from_numpy(buf).transpose(1, 2)


class _InstanceWeights:
    """Per-instance sampling weights for the instance-aware crop: ``freq(key) ** -power``.

    ``key`` is the instance's primary class, or its value of the attribute named by
    ``aug.instance_crop_rarity_attr`` (e.g. ``"material"``), so rare kinds are chosen as the crop's focus more often.
    Only built when the instance-aware crop is enabled (``instance_crop_prob`` / ``instance_crop_empty_prob`` > 0).
    """

    def _init_weights(self) -> None:
        c = self.aug
        self._rarity = None
        if c.instance_crop_prob <= 0 and c.instance_crop_empty_prob <= 0:
            return
        spec = None
        if c.instance_crop_rarity_attr:
            spec = next((s for s in self.aux_specs if s.name == c.instance_crop_rarity_attr and not s.regression), None)
            if spec is None:
                warnings.warn(
                    f"instance_crop_rarity_attr={c.instance_crop_rarity_attr!r} is not an attribute of this dataset, or not a categorical one "
                    f"({[s.name for s in self.aux_specs]}); weighting by primary class instead.",
                    stacklevel=3,
                )
        counts: Counter = Counter()
        for img_id in self.ids:
            for ann in self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id, iscrowd=False)):
                counts[self._rarity_key(ann, spec)] += 1
        total = sum(counts.values()) or 1
        self._rarity = (spec, {k: v / total for k, v in counts.items()})

    def _rarity_key(self, ann: dict, spec) -> int:
        cls = self.cat2contig[ann["category_id"]]
        if spec is None:
            return cls
        return _attr_label(spec, self._attr_id_maps, ann.get("attributes", {}), cls)

    def _instance_weights(self, keys: list[int]) -> np.ndarray | None:
        if self._rarity is None or not keys:
            return None
        _, freq = self._rarity
        common = max(freq.values())
        power = self.aug.instance_crop_rarity_power
        return np.array([freq.get(k, common) ** (-power) for k in keys], dtype=np.float64)


class _Sized:
    """A training dataset with the built-in augmentation, at its input size and at others."""

    def _canvases(self, imgsz: int) -> np.ndarray:
        """Each photo's input shape at ``imgsz`` (:func:`rect_canvases`)."""
        return rect_canvases(self.coco, self.ids, imgsz, self.patch_size)

    def at_imgsz(self, imgsz: int, aug: AugConfig | None = None) -> _Sized:
        """This dataset at another input size: the same images and annotations, sharing the loaded COCO index (a large
        train JSON is not read again), with the same augmentation settings or ``aug`` (the instance weights stay those of
        this dataset's) and the same training progress. Built-in augmentation only: a custom ``transform`` cannot be
        resized."""
        if not getattr(self.transform, "is_train_augment", False):
            raise ValueError("at_imgsz needs the built-in augmentation: a custom transform cannot be resized")
        view = copy.copy(self)
        view.imgsz = imgsz
        view.canvas = self._canvases(imgsz) if self.canvas is not None else None
        view.aug = aug or self.aug
        view.transform = TrainAugment(imgsz, view.aug)
        view.transform.progress = self.transform.progress
        view._fallback_transform = build_val_transform(imgsz)
        return view


class CocoInstanceSeg(_FromRecords, _InstanceWeights, _Sized, Dataset):
    """COCO instance segmentation -> ``(pixel_values, masks, class_labels)``.

    Each item is an augmented, ImageNet-normalized square tensor plus a stack of
    instance masks ``(num_inst, imgsz, imgsz)`` (float; soft, area-averaged values in
    [0, 1] by default, see :class:`~eomt.data.transforms.AugConfig` ``mask_resize``) and
    their contiguous class ids. Images with no instances are filtered out at construction.

    Augmentation: ``aug`` (an :class:`~eomt.data.transforms.AugConfig` or a mapping) holds every knob;
    ``flip_prob`` / ``min_scale`` / ``max_scale`` override it when given; ``transform`` replaces the built-in
    pipeline altogether.

    ``iscrowd`` annotations are regions to leave out, as COCO's evaluation leaves them out: neither instances nor
    background. When the data has any, or ``aug.ignore_px`` leaves the tiny instances out alike, every item has a fifth
    element, the photo's region map ``(imgsz, imgsz)`` (1 = left out) or ``None``, and a query predicted there is not
    taught to be "no object" (``ignore_masks`` of :mod:`eomt.loss`).

    ``keep_empty=True`` keeps the images with no annotations as **negatives**: they yield zero targets (``masks``
    ``(0, imgsz, imgsz)``, empty ``class_t`` / attribute tensors), so every query is trained as "no object". The default
    (``False``) drops them, as before.

    ``rect=True`` gives each photo in its own shape, without most of its padding (``(3, h, w)`` and ``(num_inst, h, w)``;
    :attr:`canvas`, :func:`eomt.preprocess.rect_canvas`; ``patch_size``: the model's), instead of the square: with the
    built-in augmentation or the validation letterbox (:func:`~eomt.data.transforms.build_val_transform`).
    :func:`collate_train` pads the photos of a batch to one shape, so a batch should take photos of one.
    """

    def __init__(
        self,
        img_dir: str | Path,
        json_file: str | Path,
        imgsz: int = 644,
        *,
        transform=None,
        flip_prob: float | None = None,
        min_scale: float | None = None,
        max_scale: float | None = None,
        aug: AugConfig | dict | None = None,
        keep_empty: bool = False,
        attributes: list[str] | dict | bool = True,
        shared_aux: tuple[list[AuxHeadSpec], dict] | None = None,
        rect: bool = False,
        patch_size: int = PATCH_SIZE,
    ):
        from pycocotools.coco import COCO

        self.img_dir = Path(img_dir)
        self.imgsz = imgsz
        self.patch_size = patch_size
        self.keep_empty = keep_empty
        # One source of truth for the augmentation defaults (:class:`AugConfig`); the explicit keywords
        # (``flip_prob`` / ``min_scale`` / ``max_scale``) override ``aug`` when given.
        self.aug = AugConfig.resolve(aug, flip_prob=flip_prob, min_scale=min_scale, max_scale=max_scale)
        self.coco = COCO(str(json_file))
        _sanitize_annotations(self.coco, json_file, masks=True)
        _merge_attribute_sidecar(self.coco, json_file)
        self.cat2contig, self.contig2cat, self.names, self.num_classes = (
            _build_category_maps(self.coco)
        )
        # Secondary attribute heads. ``shared_aux`` ⇒ reuse another dataset's
        # ``(specs, id_maps)`` (e.g. train's, so val stays in the same contiguous
        # id space). Otherwise discover from this JSON: ``attributes=True`` ⇒ all
        # defined; a list ⇒ only those; ``False`` ⇒ ignore (detection-only).
        if shared_aux is not None:
            self.aux_specs, self._attr_id_maps = shared_aux
        else:
            only = None if attributes is True else ([] if attributes is False else attributes)
            self.aux_specs, self._attr_id_maps = (
                ([], {}) if only == [] else _build_attribute_maps(
                    self.coco, only=only, cat2contig=self.cat2contig, contig_names=self.names
                )
            )
        self.ids = [
            i
            for i in self.coco.getImgIds()
            if keep_empty or len(self.coco.getAnnIds(imgIds=i, iscrowd=False)) > 0
        ]
        self._crowds = any(a["iscrowd"] for i in self.ids for a in self.coco.imgToAnns.get(i, []))
        #: Each photo's input ``(height, width)`` with ``rect``, else None (the square).
        self.canvas = self._canvases(imgsz) if rect else None
        self._pack()
        self._init_weights()
        # ``transform`` replaces the built-in pipeline (any ``(image, masks) -> (image, masks)`` callable, e.g. a
        # torchvision v2 ``Compose``); by default :class:`TrainAugment` built from ``self.aug``.
        self.transform = transform or TrainAugment(imgsz, self.aug)
        # No-crop resize used as a fallback when augmentation crops every
        # instance away, so a sample is never forced to a fabricated empty mask.
        self._fallback_transform = build_val_transform(imgsz)

    def __len__(self) -> int:
        return len(self.ids)

    def _load_raw(self, idx: int):
        """Decode one sample *before* augmentation: ``(image_tv, masks_tv, class_t, attr_t, rarity_keys)``. Its crowd
        annotations are one more mask, the last, of class -1 (the augmentation's region to leave out)."""
        from pycocotools import mask as mask_utils
        from torchvision import tv_tensors

        info, anns = self._records[idx]
        img = open_image(self.img_dir / info["file_name"], (info.get("width", 0), info.get("height", 0)))

        crowd = _nonempty_rles([a for a in anns if a["iscrowd"] and a.get("segmentation")], info)[1]
        anns, rles = _nonempty_rles([a for a in anns if not a["iscrowd"]], info)
        classes = [self.cat2contig[a["category_id"]] for a in anns]
        attrs = {s.name: [_attr_label(s, self._attr_id_maps, a.get("attributes") or {}, c) for a, c in zip(anns, classes)]
                 for s in self.aux_specs}
        keys = [] if self._rarity is None else [self._rarity_key(a, self._rarity[0]) for a in anns]
        if crowd:
            rles, classes = [*rles, mask_utils.merge(crowd, intersect=False)], [*classes, -1]
            attrs = {s.name: [*attrs[s.name], math.nan if s.regression else -100] for s in self.aux_specs}
            keys = [*keys, None] if keys else keys

        image_tv = tv_tensors.Image(
            torch.from_numpy(np.array(img)).permute(2, 0, 1)  # (3, H, W) uint8
        )
        # (N, H, W) uint8 at original resolution; without annotations, genuinely zero targets
        masks = _decode_into(rles, rles[0]["size"]) if rles else torch.zeros((0, *image_tv.shape[1:]), dtype=torch.uint8)
        masks_tv, class_t = tv_tensors.Mask(masks), torch.tensor(classes, dtype=torch.long)
        attr_t = {s.name: _attr_tensor(s, attrs[s.name]) for s in self.aux_specs}
        return image_tv, masks_tv, class_t, attr_t, keys

    def _sample_other(self) -> dict:
        """A random raw sample, for the multi-image augmentations (mosaic / mixup / copy-paste)."""
        j = int(torch.randint(0, len(self.ids), (1,)))
        image_tv, masks_tv, class_t, attr_t, keys = self._load_raw(j)
        return {"image": image_tv, "target": masks_tv, "labels": class_t, "attrs": attr_t, "weights": self._instance_weights(keys)}

    def __getitem__(self, idx: int):
        out_hw = tuple(self.canvas[idx].tolist()) if self.canvas is not None else None
        image_t, masks_t, class_t, attr_t, crowd = self._augmented(idx, out_hw)
        if out_hw is not None:  # a letterboxed square (no augmentation) without the rest of its padding
            h, w = out_hw
            image_t, masks_t = image_t[..., :h, :w], masks_t[..., :h, :w]
            crowd = None if crowd is None else crowd[:h, :w]
        with_regions = self._crowds or self.aug.ignore_px > 0
        return (image_t, masks_t, class_t, attr_t, crowd) if with_regions else (image_t, masks_t, class_t, attr_t)

    @staticmethod
    def _targets(masks: torch.Tensor, classes: torch.Tensor, least: float | None = None, ignore_px: float = 0.0):
        """What an augmented photo teaches, ``(keep, region map or None)``: which of its ``masks`` are instances (those
        with ``least`` pixels or more left; None: any), and the regions to leave out of the loss: the crowds (class -1)
        and, with 2 px around them, the instances under ``ignore_px`` (:class:`~eomt.data.transforms.AugConfig`)."""
        masks = torch.as_tensor(masks)
        mass, crowd = masks.flatten(1).sum(1), classes < 0
        small = ~crowd & (mass > 0) & (mass < ignore_px ** 2)
        region = masks.new_zeros(masks.shape[-2:], dtype=torch.float32)
        if bool(small.any()):
            region = F.max_pool2d((masks[small].amax(0) > 0).float()[None], 5, stride=1, padding=2)[0]
        if bool(crowd.any()):
            region = region.maximum((masks[crowd].amax(0) > 0.5).float())
        left = mass > 0 if least is None else mass >= least
        return left & ~crowd & ~small, region if bool(region.any()) else None

    def _augmented(self, idx: int, out_hw: tuple[int, int] | None):
        """One augmented photo: ``(image, masks, class ids, attributes, region map or None)``."""
        image_tv, masks_tv, class_t, attr_t, keys = self._load_raw(idx)

        if self.keep_empty and not bool((class_t >= 0).any()):  # negative: augment once, keep the empty target
            if getattr(self.transform, "is_train_augment", False):
                c = self.transform.cfg
                multi = c.mosaic_prob > 0 or c.mixup_prob > 0 or c.copy_paste_prob > 0
                image_t, masks_t, class_t, attr_t = self.transform(
                    image_tv, masks_tv, class_t, attr_t, sampler=self._sample_other if multi else None, out_hw=out_hw
                )
                attr_t = _follow_aug(self.aux_specs, attr_t, self.transform.last_info)  # instances pasted in
                keep, crowd = self._targets(masks_t, class_t, c.min_mask_mass, c.ignore_px)  # nor one cropped away
            else:
                image_t, masks_t = self.transform(image_tv, masks_tv)
                keep, crowd = self._targets(masks_t, class_t)
            return image_t, masks_t[keep].float(), class_t[keep], {k: v[keep] for k, v in attr_t.items()}, crowd

        # Apply augmentation; if a random crop removes every instance, retry a few
        # times, then fall back to a plain resize (no crop) that always preserves
        # them — only as a last resort emit a single empty placeholder instance.
        image_t = masks_t = keep = None
        if getattr(self.transform, "is_train_augment", False):
            tf = self.transform
            c = tf.cfg
            weights = self._instance_weights(keys)
            multi = c.mosaic_prob > 0 or c.mixup_prob > 0 or c.copy_paste_prob > 0
            class_o, attr_o = class_t, attr_t
            for _ in range(3):
                image_t, masks_t, class_o, attr_o = tf(
                    image_tv, masks_tv, class_t, attr_t, weights=weights, sampler=self._sample_other if multi else None,
                    out_hw=out_hw,
                )
                keep, crowd = self._targets(masks_t, class_o, c.min_mask_mass, c.ignore_px)
                if keep.any():
                    attr_o = _follow_aug(self.aux_specs, attr_o, tf.last_info)
                    break
            else:
                image_t, masks_t = self._fallback_transform(image_tv, masks_tv)
                class_o, attr_o = class_t, attr_t
                keep, crowd = self._targets(masks_t, class_o)
            class_t, attr_t = class_o, attr_o
        else:  # a user-supplied ``(image, masks) -> (image, masks)`` transform
            from torchvision import tv_tensors

            masks_tv = tv_tensors.Mask(masks_tv.contiguous())  # any code may view it: the usual row-major masks
            for _ in range(3):
                image_t, masks_t = self.transform(image_tv, masks_tv)
                keep, crowd = self._targets(masks_t, class_t)
                if keep.any():
                    break
            else:
                image_t, masks_t = self._fallback_transform(image_tv, masks_tv)
                keep, crowd = self._targets(masks_t, class_t)

        masks_t, class_t = masks_t[keep], class_t[keep]
        attr_t = {k: v[keep] for k, v in attr_t.items()}
        if masks_t.shape[0] == 0:  # every instance too small to survive: no target (not an invented class-0 one)
            masks_t = torch.zeros((0, *image_t.shape[-2:]))
            class_t = torch.zeros((0,), dtype=torch.long)
            attr_t = {s.name: _attr_ignored(s, 0) for s in self.aux_specs}

        return image_t, masks_t.float(), class_t, attr_t, crowd


def rect_canvases(coco, ids: list, imgsz: int, patch_size: int) -> np.ndarray:
    """:func:`~eomt.preprocess.rect_canvas` of every photo, ``(photos, 2)`` (the square where its size is unknown)."""
    shapes = [(i.get("height") or 1, i.get("width") or 1) for i in coco.loadImgs(ids)]
    return np.array([rect_canvas(h, w, imgsz, patch_size) for h, w in shapes], dtype=np.int32).reshape(-1, 2)


def _norm_cxcywh(boxes_xyxy: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """``xyxy`` pixel boxes of an input of ``hw`` px -> normalized ``cxcywh`` in ``[0, 1]``, clamped to it."""
    whwh = boxes_xyxy.new_tensor([hw[1], hw[0], hw[1], hw[0]])
    b = boxes_xyxy.clamp(min=0).minimum(whwh)
    w = (b[:, 2] - b[:, 0]).clamp(min=0)
    h = (b[:, 3] - b[:, 1]).clamp(min=0)
    cx = b[:, 0] + 0.5 * w
    cy = b[:, 1] + 0.5 * h
    return torch.stack([cx, cy, w, h], dim=1) / whwh


class CocoDetection(_FromRecords, _InstanceWeights, _Sized, Dataset):
    """COCO object detection -> ``(pixel_values, boxes, class_labels, attrs)``.

    The detection counterpart to :class:`CocoInstanceSeg` for ``family="detect"``.
    Each item is an augmented, ImageNet-normalized tensor plus per-instance
    **normalized ``cxcywh`` boxes** ``(num_inst, 4)`` in ``[0, 1]`` (relative to the
    input) and their contiguous class ids. Boxes ride the **same** transforms
    as masks via ``tv_tensors.BoundingBoxes``, so LSJ/flip/crop apply identically.
    ``keep_empty`` keeps the images without annotations, as negatives, and ``rect`` gives each photo in its own shape,
    both as in :class:`CocoInstanceSeg`.
    """

    def __init__(
        self,
        img_dir: str | Path,
        json_file: str | Path,
        imgsz: int = 644,
        *,
        transform=None,
        flip_prob: float | None = None,
        min_scale: float | None = None,
        max_scale: float | None = None,
        aug: AugConfig | dict | None = None,
        attributes: list[str] | dict | bool = True,
        shared_aux: tuple[list[AuxHeadSpec], dict] | None = None,
        keep_empty: bool = False,
        rect: bool = False,
        patch_size: int = PATCH_SIZE,
    ):
        from pycocotools.coco import COCO

        self.img_dir = Path(img_dir)
        self.imgsz = imgsz
        self.keep_empty = keep_empty
        self.aug = AugConfig.resolve(aug, flip_prob=flip_prob, min_scale=min_scale, max_scale=max_scale)
        self.coco = COCO(str(json_file))
        _sanitize_annotations(self.coco, json_file, masks=False)
        _merge_attribute_sidecar(self.coco, json_file)
        self.cat2contig, self.contig2cat, self.names, self.num_classes = (
            _build_category_maps(self.coco)
        )
        if shared_aux is not None:
            self.aux_specs, self._attr_id_maps = shared_aux
        else:
            only = None if attributes is True else ([] if attributes is False else attributes)
            self.aux_specs, self._attr_id_maps = (
                ([], {}) if only == [] else _build_attribute_maps(
                    self.coco, only=only, cat2contig=self.cat2contig, contig_names=self.names
                )
            )
        self.ids = [
            i
            for i in self.coco.getImgIds()
            if keep_empty or len(self.coco.getAnnIds(imgIds=i, iscrowd=False)) > 0
        ]
        #: Each photo's input ``(height, width)`` with ``rect``, else None (the square).
        self.patch_size = patch_size
        self.canvas = self._canvases(imgsz) if rect else None
        self._pack()
        self._init_weights()
        self.transform = transform or TrainAugment(imgsz, self.aug)
        self._fallback_transform = build_val_transform(imgsz)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        from torchvision import tv_tensors

        out_hw = tuple(self.canvas[idx].tolist()) if self.canvas is not None else None

        info, anns = self._records[idx]
        anns = [a for a in anns if not a["iscrowd"]]
        img = open_image(self.img_dir / info["file_name"], (info.get("width", 0), info.get("height", 0)))

        boxes, classes, keys = [], [], []
        attrs: dict[str, list] = {s.name: [] for s in self.aux_specs}
        rarity_spec = self._rarity[0] if self._rarity is not None else None
        for ann in anns:
            x, y, w, h = ann["bbox"]  # COCO xywh, absolute pixels
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])  # xyxy
            cls = self.cat2contig[ann["category_id"]]
            classes.append(cls)
            if self._rarity is not None:
                keys.append(self._rarity_key(ann, rarity_spec))
            ann_attrs = ann.get("attributes", {})
            for spec in self.aux_specs:
                attrs[spec.name].append(_attr_label(spec, self._attr_id_maps, ann_attrs, cls))

        H, W = img.height, img.width
        image_tv = tv_tensors.Image(
            torch.from_numpy(np.array(img)).permute(2, 0, 1)  # (3, H, W) uint8
        )
        if boxes:
            boxes_tv = tv_tensors.BoundingBoxes(
                torch.tensor(boxes, dtype=torch.float32),
                format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=(H, W),
            )
            class_t = torch.tensor(classes, dtype=torch.long)
            attr_t = {s.name: _attr_tensor(s, attrs[s.name]) for s in self.aux_specs}
        else:  # a negative (keep_empty), or only boxes without an area: no target, never an invented one
            boxes_tv = tv_tensors.BoundingBoxes(
                torch.zeros((0, 4), dtype=torch.float32),
                format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=(H, W),
            )
            class_t = torch.zeros((0,), dtype=torch.long)
            attr_t = {s.name: _attr_ignored(s, 0) for s in self.aux_specs}

        # Apply augmentation; if a crop removes every box, retry, then fall back to a
        # plain resize that preserves them (mirrors CocoInstanceSeg).
        image_t = boxes_t = keep = None
        built_in = getattr(self.transform, "is_train_augment", False)
        weights = self._instance_weights(keys) if built_in else None
        for _ in range(3):
            if built_in:
                image_t, boxes_t, class_o, attr_o = self.transform(image_tv, boxes_tv, class_t, attr_t, weights=weights,
                                                                   out_hw=out_hw)
            else:
                image_t, boxes_t = self.transform(image_tv, boxes_tv)
            boxes_t = torch.as_tensor(boxes_t)
            keep = ((boxes_t[:, 2] - boxes_t[:, 0]) > 1) & ((boxes_t[:, 3] - boxes_t[:, 1]) > 1)
            if keep.any() or not boxes:  # a negative: augmented once
                if built_in:
                    class_t, attr_t = class_o, _follow_aug(self.aux_specs, attr_o, self.transform.last_info)
                break
        else:
            image_t, boxes_t = self._fallback_transform(image_tv, boxes_tv)
            boxes_t = torch.as_tensor(boxes_t)
            keep = ((boxes_t[:, 2] - boxes_t[:, 0]) > 1) & ((boxes_t[:, 3] - boxes_t[:, 1]) > 1)

        boxes_t, class_t = boxes_t[keep], class_t[keep]
        attr_t = {k: v[keep] for k, v in attr_t.items()}
        if boxes_t.shape[0] == 0:  # every box too thin to survive: no target (not an invented full-image one)
            boxes_t = torch.zeros((0, 4))
            class_t = torch.zeros((0,), dtype=torch.long)
            attr_t = {s.name: _attr_ignored(s, 0) for s in self.aux_specs}

        if out_hw is not None:  # a letterboxed square (no augmentation) without the rest of its padding
            image_t = image_t[..., :out_hw[0], :out_hw[1]]
        return image_t, _norm_cxcywh(boxes_t, image_t.shape[-2:]), class_t, attr_t


class CocoValImages(_FromRecords, Dataset):
    """COCO images for evaluation -> ``(pixel_values, image_id, orig_w, orig_h, meta)``.

    Ground-truth annotations are read from the JSON by ``COCOeval`` directly, so
    this dataset only needs to deliver preprocessed pixels and identity/size. With
    ``raw=True`` it delivers the decoded RGB image ``(H, W, 3)`` uint8 instead (and
    ``meta=None``), for test-time augmentation, which preprocesses each view itself.

    ``targets`` (``"masks"`` or ``"boxes"``) adds a sixth element, the photo's annotations as training sees them at this
    input: ``(masks (N, imgsz, imgsz) uint8 or normalized cxcywh boxes (N, 4), class ids, {attribute: labels})``, for
    the metrics of the matched queries (:class:`eomt.engine.validate.MatchedAttributes`).
    """

    def __init__(
        self,
        img_dir: str | Path,
        json_file: str | Path,
        imgsz: int = 644,
        *,
        letterbox: bool = True,
        mean=None,
        std=None,
        attributes: list[str] | dict | bool = True,
        shared_aux: tuple[list[AuxHeadSpec], dict] | None = None,
        raw: bool = False,
        targets: str | None = None,
    ):
        from pycocotools.coco import COCO

        if targets not in (None, "masks", "boxes"):
            raise ValueError(f"targets={targets!r}: 'masks', 'boxes' or None")
        if targets and not letterbox:
            raise ValueError("targets are the letterboxed input's: letterbox must be True")

        self.img_dir = Path(img_dir)
        self.imgsz = imgsz
        self.letterbox = letterbox
        self.raw = raw
        self.targets = targets
        self.mean = mean
        self.std = std
        self.coco = COCO(str(json_file))
        _sanitize_annotations(self.coco, json_file, masks=False)
        _merge_attribute_sidecar(self.coco, json_file)
        self.cat2contig, self.contig2cat, self.names, self.num_classes = (
            _build_category_maps(self.coco)
        )
        if shared_aux is not None:
            self.aux_specs, self._attr_id_maps = shared_aux
        else:
            only = None if attributes is True else ([] if attributes is False else attributes)
            self.aux_specs, self._attr_id_maps = (
                ([], {}) if only == [] else _build_attribute_maps(
                    self.coco, only=only, cat2contig=self.cat2contig, contig_names=self.names
                )
            )
        self.ids = sorted(self.coco.getImgIds())
        self._pack(annotations=targets is not None)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        img_id, (info, anns) = self.ids[idx], self._records[idx]
        img = open_image(self.img_dir / info["file_name"], (info.get("width", 0), info.get("height", 0)))
        orig_w, orig_h = img.size
        if self.raw:
            return np.array(img), int(img_id), orig_w, orig_h, None
        chw, meta = preprocess_numpy(
            np.array(img), self.imgsz, letterbox=self.letterbox, mean=self.mean, std=self.std,
        )
        item = (torch.from_numpy(chw), int(img_id), orig_w, orig_h, meta)
        return item if self.targets is None else (*item, self._targets(anns, info, (orig_h, orig_w)))

    def _targets(self, anns: list, info: dict, hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """The annotations of one photo of ``hw`` px in its letterboxed input; one that leaves no pixel there (a box:
        under 1 px) is no target, as in training."""
        from torchvision import tv_tensors

        anns = [a for a in anns if not a["iscrowd"]]
        if self.targets == "masks":
            anns, rles = _nonempty_rles([a for a in anns if a.get("segmentation")], info)
            masks = _decode_into(rles, rles[0]["size"]) if rles else torch.zeros((0, *hw), dtype=torch.uint8)
            geometry = torch.as_tensor(letterbox_target(tv_tensors.Mask(masks), masks.shape[-2:], self.imgsz))
            keep = geometry.flatten(1).amax(1) > 0
        else:
            xyxy = [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)]
            boxes = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
            fmt = tv_tensors.BoundingBoxFormat.XYXY
            b = torch.as_tensor(letterbox_target(tv_tensors.BoundingBoxes(boxes, format=fmt, canvas_size=hw), hw, self.imgsz))
            keep = ((b[:, 2] - b[:, 0]) > 1) & ((b[:, 3] - b[:, 1]) > 1)
            geometry = _norm_cxcywh(b, (self.imgsz, self.imgsz))
        classes = [self.cat2contig[a["category_id"]] for a in anns]
        attrs = {s.name: _attr_tensor(s, [_attr_label(s, self._attr_id_maps, a.get("attributes") or {}, c)
                                          for a, c in zip(anns, classes)])[keep] for s in self.aux_specs}
        return geometry[keep], torch.tensor(classes, dtype=torch.long)[keep], attrs


def collate_train(batch):
    """Stack pixel values; keep masks/classes/attrs as per-image lists (variable N). Photos of several shapes (a dataset
    with ``rect``) are padded to the largest height and width, and their boxes with them.

    Returns ``(pixel_values, mask_labels, class_labels, aux_labels)`` where
    ``aux_labels`` is ``{attr_name: [per-image LongTensor]}`` (FloatTensor for a regression head; empty dict when the
    dataset has no attributes). With a crowd region in some photo, also ``{"ignore": [region map or None per photo],
    "neg_weight": None}`` (as :func:`~eomt.data.subjects.collate_sets`).
    """
    crowds = [b[4] if len(b) > 4 else None for b in batch]
    h, w = (max(b[0].shape[d] for b in batch) for d in (-2, -1))
    if any(b[0].shape[-2:] != (h, w) for b in batch):  # with zeros: the normalised mean colour, and no mask
        def pad(x):
            return None if x is None else F.pad(x, (0, w - x.shape[-1], 0, h - x.shape[-2]))

        def pad_target(t, image):  # boxes are in shares of their input: of the padded one
            hi, wi = image.shape[-2:]
            return t * t.new_tensor([wi / w, hi / h] * 2) if t.dim() == 2 else pad(t)

        batch, crowds = [(pad(b[0]), pad_target(b[1], b[0]), *b[2:]) for b in batch], [pad(c) for c in crowds]
    pixel_values = torch.stack([b[0] for b in batch])
    mask_labels = [b[1] for b in batch]
    class_labels = [b[2] for b in batch]
    names = list(batch[0][3].keys())
    aux_labels = {name: [b[3][name] for b in batch] for name in names}
    extras = () if all(c is None for c in crowds) else ({"ignore": crowds, "neg_weight": None},)
    return pixel_values, mask_labels, class_labels, aux_labels, *extras


def collate_val(batch):
    """``(pixel_values, image_ids, sizes, metas)`` of :class:`CocoValImages` items, and with ``targets`` the list of
    them."""
    # raw images (``CocoValImages(raw=True)``) differ in size: kept as a list
    pixel_values = torch.stack([b[0] for b in batch]) if isinstance(batch[0][0], torch.Tensor) else [b[0] for b in batch]
    image_ids = [b[1] for b in batch]
    sizes = [(b[2], b[3]) for b in batch]
    metas = [b[4] for b in batch]
    targets = ([b[5] for b in batch],) if len(batch[0]) > 5 else ()
    return pixel_values, image_ids, sizes, metas, *targets
