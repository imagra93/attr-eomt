<div align="center">

<a href="https://imagra93.github.io/attr-eomt"><img src="https://raw.githubusercontent.com/imagra93/attr-eomt/main/site/assets/hero.webp" alt="attr-eomt. Segment every object. Read its attributes. Link it across photos. Four synthetic X-rays of one exam: six detections that are three findings, each with its class, its attributes and its size in millimetres." width="100%"></a>

<p>
  <a href="https://pypi.org/project/attr-eomt/"><img src="https://img.shields.io/pypi/v/attr-eomt.svg?color=10b394" alt="PyPI version"></a>
  <a href="https://pypi.org/project/attr-eomt/"><img src="https://img.shields.io/badge/python-3.10%2B-2370cd.svg" alt="Python 3.10 or later"></a>
  <a href="https://github.com/imagra93/attr-eomt/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2370cd.svg" alt="License: Apache 2.0"></a>
  <a href="https://imagra93.github.io/attr-eomt"><img src="https://img.shields.io/badge/how%20it%20works-the%20illustrated%20page-d9560b.svg" alt="How it works: the illustrated page"></a>
</p>

</div>

**attr-eomt is for photos where knowing the class of an object is not enough.** A defect also has a severity and a length, a
product faces one way or another, a lesion has a shape, a margin and a size. One model finds every object, reads all of that
from it, and tells which objects are the same in the other photos of the same subject. You train it on your own labels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/imagra93/attr-eomt/main/site/assets/what-dark.webp">
  <img src="https://raw.githubusercontent.com/imagra93/attr-eomt/main/site/assets/what.webp" alt="Segment: a mask and a class for every object, from masks or boxes and classes. Read attributes: any number per object, categories or real numbers, from the attributes of the objects that have them. Link across photos: photos of one subject are read together and each object keeps one identity, from subject_id and instance_id." width="100%">
</picture>

It is [EoMT](https://arxiv.org/abs/2503.19108) (CVPR 2025) on a DINOv2 backbone, under Apache-2.0: the weights you train are
yours to release.

## Quick start

```bash
pip install attr-eomt
```

```python
from eomt import EoMT

model = EoMT("l")                            # a new model, pretrained on COCO ("s", "b": smaller)
model.train(data="run.yaml")                 # your photos, your labels and the settings

for photo in model.predict("photos/"):       # every object: its mask, class and attributes
    photo["masks"], photo["classes"], photo["aux"], photo["aux_values"]

subject = model.match("photos/subject_42/")  # the same objects across a subject's photos
video = model.track("video.mp4", plot=True)  # and through a video
```

Python 3.10+ and PyTorch 2.6+. Extras: `attr-eomt[track]` for [video](#video) (OpenCV), `attr-eomt[tensorrt]` for the
[TensorRT engines](#faster-inference), `attr-eomt[onnx]` to export.

## An example: a breast screening exam

An exam is four X-rays, two views of each breast. For each finding there are three questions: where it is, what it is like,
and whether it is also in the other view. The picture at the top is this example.

> The images are synthetic and the values are invented, to explain the library. No model was trained on medical data for
> this, and attr-eomt is not a medical device.

**1. Label it.** A COCO file with three additions: `attributes`, `subject_id` and `instance_id`.

```jsonc
"attributes": [                       // each one becomes a head of the model
  {"name": "shape", "categories": [{"id": 1, "name": "oval"}, {"id": 2, "name": "round"}, ...]},
  {"name": "size_mm", "type": "regression", "unit": "mm"},
  ...
],
"images": [
  {"id": 3, "file_name": "exam_07/3_LCC.png", "width": 2560, "height": 3328,
   "subject_id": "exam_07"}           // the photos that go together
],
"annotations": [
  {"id": 5, "image_id": 3, "category_id": 1, "segmentation": [...], "bbox": [...],
   "instance_id": "mass_a",           // the same finding, in every photo that shows it
   "attributes": {"shape": 4, "margin": 4, "density": 4, "suspicion": 4, "size_mm": 16.2}}
]
```

A value you do not have is left out of the training, so a dataset labelled only in part works.

**2. Say what to learn.** Each attribute applies to every class, or only to the ones it makes sense for.

```yaml
# exams.yaml
path: datasets/mammography
train_images: images/train
train_json: annotations/train.json
val_images: images/val
val_json: annotations/val.json

attributes:
  shape:        {applies_to: [mass]}
  margin:       {applies_to: [mass]}
  density:      {applies_to: [mass]}
  morphology:   {applies_to: [calcifications]}
  distribution: {applies_to: [calcifications]}
  suspicion:
  size_mm:      {log: true}
```

**3. Train it**, first photo by photo and then, if you have several photos of each subject, on them together.

```python
model = EoMT("l")
model.train(data="exams.yaml")
model.train(data="exams.yaml", epochs=4, batch=1, multiview={"xview": True, "matching": True})
```

**4. Read an exam.** Six detections in four photos are three findings, each with its attributes agreed between its views.

```python
exam = model.match("exam/")
exam["identities"][1]
# {'identity_id': 1, 'class_name': 'mass', 'num_photos': 2, 'values': {'size_mm': 16.2},
#  'attributes': {'shape': 'irregular', 'margin': 'spiculated', 'density': 'high',
#                 'suspicion': 'high'}, ...}
```

## Why attributes and not more classes

A detector has one list of classes. To say that a mass is irregular, spiculated, dense and suspicious, it needs a class for
that combination and for every other one. Attributes add up instead of multiplying:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/imagra93/attr-eomt/main/site/assets/why-dark.webp">
  <img src="https://raw.githubusercontent.com/imagra93/attr-eomt/main/site/assets/why.webp" alt="One class per combination: 344 classes to learn, so 1,000 labelled findings leave about 3 for each. A class and independent attributes: 29 outputs and the size, so the same 1,000 findings leave about 160 for each." width="100%">
</picture>

The other usual way is a detector and then a classifier on the crop of each object:

| | One class per combination | Detector + classifier on crops | attr-eomt |
|---|---|---|---|
| Models to train and run | 1 | 2 | **1** |
| Outputs to learn, in the example | 344 | 29 | **29** |
| Work per photo | 1 pass | 1 pass, and 1 per object | **1 pass** |
| An attribute is read from | the class | the crop of the object | **the object, within its photo** |
| A measure, such as a size in mm | only by ranges | yes | **yes** |
| A combination without examples | cannot be predicted | can be predicted | **can be predicted** |
| The same object in another photo | no | one more model | **`match()`** |

## Several photos of one subject

What is hidden in one photo is often clear in another. A model that takes photos one by one cannot use that; this one can
read the photos of a subject together, and `match()` returns each object once.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/imagra93/attr-eomt/main/site/assets/views-dark.webp">
  <img src="https://raw.githubusercontent.com/imagra93/attr-eomt/main/site/assets/views.webp" alt="One photo at a time, a small mass hidden in dense tissue scores 0.21 and is lost. With the two photos together, its query also reads the other view, where the mass is clear, and it is found in both." width="100%">
</picture>

- **It is optional, and it is trained afterwards**, on top of a model that already works photo by photo. By
  default, a photo on its own is still predicted exactly as before.
- **Without that training, `match()` still links the objects**, by the vector the model has of each one.
- **You see what it gives you before you use it.** Validation scores every photo alone and with the others of its subject
  (`sets/segm/mAP_alone` and `sets/segm/mAP_set`), and the links between them.

How to train it: [Training on several photos](#training-on-several-photos).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/imagra93/attr-eomt/main/site/assets/how-dark.webp">
  <img src="https://raw.githubusercontent.com/imagra93/attr-eomt/main/site/assets/how.webp" alt="Each photo goes through the 20 blocks of a DINOv2 ViT and 4 more with learned queries; after each of these the photos read each other. Each object comes out as one vector, from which small heads read its class, mask, shape, margin and size. A set matcher compares the vectors of two photos and says whether they are the same finding." width="100%">
</picture>

EoMT is a plain ViT whose last four blocks also process a set of learned queries. Each query settles on one object and comes
out as one vector. The class and the mask are read from that vector, and so is every attribute, by a small network of its
own that learns from the same objects the detector learns from. There is no decoder and no NMS, so two objects that overlap
stay two objects, each with its attributes.

| size | backbone | width | blocks | queries | parameters | each attribute | several photos |
|---|---|---|---|---|---|---|---|
| `s` | DINOv2-small | 384 | 12 | 100 | 29 M | +0.15 M | +5.0 M |
| `b` | DINOv2-base | 768 | 12 | 200 | 111 M | +0.6 M | +12.2 M |
| `l` | DINOv2-large | 1024 | 24 | 200 | 346 M | +1.1 M | +19.7 M |

The input is 644 px by default. Two families, both complete: `instance` (masks, the default) and `detect` (object detection,
for data with boxes and no masks: [below](#boxes-only)). Both read attributes and train on several photos.

<details>
<summary><b>What differs from the reference EoMT</b></summary>

All on by default, and measured on real data:

- **Small objects stay visible.** Masked attention max-pools the mask logits onto the patch grid (a query whose mask
  touches no patch attends to all of them, as in Mask2Former), matching scores every query on every cell of the mask
  grid, and dice is computed on every GT pixel — so instances of a few pixels are matched and supervised.
- **A multi-scale pyramid** (ViTDet-style FPN) that the queries cross-attend to.
- **Scores that rank masks by quality**: a mask-quality head (Mask Scoring R-CNN) and, as an option, IoU-aware class targets.
- **A pixel-detail branch** (3.2.0): a small CNN on the pixels, at stride 2 and 4, that every mask prediction reads
  and that also feeds the pyramid's fine level; a last mask step at 8x the patch grid (368 px masks at 644 px input);
  and in every query block a deformable cross-attention (Deformable DETR) into its features, around where the query
  looks. It is for small and thin objects. New trainings get it (`model.detail_width: 0` leaves it out); a warm start
  from a checkpoint without it adds it at zero output, and checkpoints from before it load without it.

</details>

## Other data, the same three questions

| Photos of | Class | Attributes | Linked across |
|---|---|---|---|
| a shop shelf | product | facing, price label, units left | consecutive photos of the shelf |
| a part on a production line | defect | severity, length in mm | the cameras around the part |
| a building | element | material, condition | façades and visits |
| a microscope slide | cell | health, diameter | neighbouring fields |

---

# Reference

[Data](#data) · [The run config](#the-run-config) · [Attribute options](#attribute-options) · [Training on several photos](#training-on-several-photos) · [Training recipe](#training-recipe) · [Boxes only](#boxes-only) · [Inference](#inference) · [Video](#video) · [Faster inference](#faster-inference) · [Checkpoints](#checkpoints) · [Command line](#command-line)

## Data

A COCO instance-segmentation (or detection) JSON. Everything the model needs is read from it: the classes from
`categories`, the attribute heads from two additions.

**1. A top-level `attributes` list**, one entry per attribute, with its categories, or `"type": "regression"`:

```jsonc
"attributes": [
  {"name": "suspicion", "categories": [{"id": 1, "name": "low"}, {"id": 2, "name": "moderate"},
                                       {"id": 3, "name": "high"}]},
  {"name": "size_mm", "type": "regression", "unit": "mm"}
]
```

**2. A per-annotation `attributes` map**, `{attribute: value}`:

```jsonc
{"id": 1, "image_id": 42, "category_id": 1, "segmentation": [...], "bbox": [...],
 "attributes": {"suspicion": 3, "size_mm": 16.2}}
```

Raw ids are remapped to `0..n-1` per attribute, and a name may have any character but a dot. A **missing or unknown value
is ignored** by that attribute's loss, never trained as class 0, so a partly tagged dataset is fine; a JSON without
`attributes` is plain instance segmentation.
The attributes can also live beside a plain COCO file: an `attributes.yaml` schema in the dataset root plus
`attributes/<split>.json` values keyed by annotation id. [`sample_data/`](https://github.com/imagra93/attr-eomt/tree/main/sample_data) holds a tiny example.

**Photos of one subject** (for `multiview`) add to the same file:

| key | meaning |
|-----|---------|
| image `subject_id` | photos with the same id show the same subject; photos without one take no part in the sets |
| annotation `instance_id` | the same physical instance in every photo of the subject that shows it (a number or a string); the set matcher learns these links |
| image `supervision` | `full` (default): every instance is annotated. `positives`: only some are, so nothing unannotated is taught as background. `none`: the photo is only input for the others |
| annotation `iscrowd: 1` | a region left out of the loss: detections there are neither right nor wrong |

`eomt.data.subjects_from_file_names` sets `subject_id` from file names that start with the subject (`<subject>_...`).

## The run config

**The dataset holds the data; one YAML holds the run.** Its sections are the settings of `train()`, each with the
reference recipe as its default, so a run config only says what differs. Start from the commented template
[`sample_data/run.yaml`](https://github.com/imagra93/attr-eomt/blob/main/sample_data/run.yaml):

```yaml
path: datasets/mammography               # data: paths relative to this file
train_images: images/train
train_json: annotations/train.json
val_images: images/val
val_json: annotations/val.json

attributes:                              # which attributes get a head, and how each learns
  suspicion:
  side: {flip_aware: {left: right}}      # swapped when the augmentation mirrors the photo
  size_mm: {log: true, range: [0, 150], applies_to: [mass]}

train: {epochs: 12, batch: 4, imgsz: 644}
aug: {min_scale: 0.4, max_scale: 1.6}
inference: {conf_thres: 0.3}             # saved with the model: defaults of predict(), match()
                                         # (also `score`, and `conf_thres: auto`: see Inference)
```

<details>
<summary><b>Every section, and what it holds</b></summary>

| section | what it holds (`eomt.engine.train`) |
|---------|--------------------------------------|
| `train` | the keywords of `train()`: `epochs`, `batch` (per GPU), `nominal_batch` (16: the rest is accumulated), `imgsz`, `imgsz_mix` (`{966: 0.33}`: a third of the batches at that size), `rect` (the photo's own shape or a padded square, [below](#training-recipe)), `workers`, `seed`, `pretrained` (what a new model starts from: `coco`, the default, EoMT trained on COCO, or `true`, DINOv2 alone; [below](#training-recipe)), `init_weights`, `balance` (`0.2`: more often the photos with a class that fewer than 20 % of them show), `compile` (`torch.compile` on a GPU, on), `recompute_masks` (less memory, about 10 % slower), `project` / `name`, `stop_after_epochs`, `save_epochs` (also keep these epochs' weights, `weights/epoch<N>.pt`), `save_minutes` (30: `last.pt` is written within an epoch too) |
| `model` | the architecture and loss weights of a new model (`ModelConfig`): `fpn_scales`, `num_upscale_blocks`, the pixel-detail branch (`detail_width`, 128; `0` = off; `detail_fine`, `detail_upscale`, `detail_deform`), `patch_size` (the pixels of a ViT token, 14: with 21 at `imgsz` 966 that branch sees a finer photo at the cost of 644 px), `iou_aware_cls` (`true`: the class target is `(1 + mask IoU) / 2` and not 1; off), `quality_weight`, `class_scale` (a heavier class loss: 4 helped with 1-2 instances per photo), `mal_gamma` (DEIM's MAL as the class loss, with `iou_aware_cls: true`), `near_points` (the share of the mask loss's points drawn around the objects, for small ones), the attribute heads' shape; of the `detect` family, `box_maps`, `l1_weight`, `giou_weight`, `map_weight` |
| `optim` | `OptimConfig`: `lr0`, `llrd`, `warmup_steps`, `poly_power`, `clip_norm`, `ema_decay`, `mask_anneal`, `mask_anneal_span`, `freeze_blocks` |
| `aux` | how the attribute heads train (`AuxConfig`): `w`, `per_head`, `class_weights`, `iou_gate`, `class_gate` |
| `aug` | the augmentation (`AugConfig`); for small objects, close-ups centred on them: `zoom_prob: 0.3`, `zoom_scale: [2.0, 3.5]`, `zoom_small_px: 32` (off by default); `ignore_px` leaves out of the loss the instances that come out of a crop under that many px; `multi_until` (0.5) is the share of the epochs with mosaic, copy-paste and mixup, when they are on |
| `val` | `ValConfig`: `interval` (1: every epoch), `imgsz`, `group_by` (metrics per value of an image field), `best_key` (what `best.pt` is the best of: `segm/mAP`, `attrs/segm/mAP`, `photo/f1`, `subject/f1`, ...) |
| `multiview` | a post-training on photos of one subject (`MultiviewConfig`, [below](#training-on-several-photos)); also `trunk` (cross-view attention in the ViT blocks before the queries too), `match_rel_pos` (relative positions in the set matcher, on) and `match_deep` (its loss on every layer) |
| `attributes`, `inference` | the heads and how each learns; the predict defaults saved in the checkpoint |

</details>

Arguments beat the file: a keyword of `EoMT.train()` replaces a `train` value, and a section given as a mapping is merged
over the YAML's key by key (`model.train(data="run.yaml", optim={"lr0": 5e-5})`). A misspelt section and an unknown key of
one stop the run before it starts, and `check_train(data, model=...)` (`--check`) checks a run in seconds without training
it: the config, the keywords and the files it reads. The resolved run is written to `args.yaml` in the run folder and into
every checkpoint.

```bash
# the run as its YAML says, on two GPUs
python scripts/train.py --data run.yaml --size l --device 0,1
# any setting: --set SECTION.KEY=VALUE
python scripts/train.py --data run.yaml --epochs 1 --set optim.lr0=5e-5
# a warm start
python scripts/train.py --data run.yaml --weights best.pt --set optim.mask_anneal=false
# continue a run exactly: it takes its run config too
python scripts/train.py --data run.yaml --resume runs/train/my-run
# check the run, without training it
python scripts/train.py --data run.yaml --weights best.pt --check
```

## Attribute options

- **Categorical** heads train with cross-entropy, **regression** heads with a Huber loss on the standardized value
  (`log1p` first with `log: true`, for heavy-tailed positives); predictions come back in real units (`aux_values`),
  clipped to `range`.
- **`applies_to`** (class names) scopes a head to some classes: it trains only on them and reports `ids = -1` ("not
  applicable") for the others. Different attributes can attach to different classes in one model.
- **`flip_aware`** (`{left: right}`) swaps an attribute that encodes a side when the augmentation mirrors the photo,
  and test-time augmentation swaps it back. Keep `vflip_prob` / `rot90_prob` off for such an attribute.
- **`crop`** (regression): `scale` makes the value follow the share of the instance the augmentation keeps in view (an
  extensive quantity such as a surface), `ignore` drops it below `min_visible` (a property of the whole instance).
- **`bins`** (regression) reports the errors per GT-value bucket too.

### What the validation says of them

Every validation, in a training or by `val()`, asks three questions of the attributes:

- **What do they cost?** `attrs/segm/mAP`: the mAP when a detection is right only with its class and **every** annotated
  attribute, so a perfect mask read wrong is a false positive. `attrs=<head>/segm/mAP` asks for that head alone: what it
  loses against `segm/mAP` is what that head costs. `photo/f1_class` beside `photo/f1`: the same in what
  [each photo has](#inference).
- **How well is each read, once its instance is found?** `aux_acc/<head>` (accuracy) and `aux_f1/<head>` (the mean F1 of its
  categories, each weighing the same: a rare one that is always mistaken does not show in the accuracy). For a regression
  head, `aux_mae/<head>` (mean absolute error in real units; a `log` head also `aux_logmae` and `aux_ratio`, the median of
  prediction / GT). `val()` scores them on the detections, and the `metrics.csv` of a training on the queries matched to the
  instances: close, not equal.
- **What is taken for what, and in which classes?** The figures of the report.

`val: {best_key: attrs/segm/mAP}` keeps the best epoch by masks and attributes together (the default looks at the masks
alone).

**The report.** A run folder holds `report.html`, one file to open or send: the numbers that matter, what stands out in
words, the figures, and every epoch. Its figures are beside it: `metrics.png` (every epoch), `attributes.png` (what each
attribute costs, and its confusion), `classes.png` (each class, with and without its attributes) and, for
[several photos](#training-on-several-photos), `multiview.png`; `validation.json` holds the numbers behind them. All but the
first are of the best epoch. They show the names of your classes and attributes, never a photo.

```python
EoMT("best.pt").val("run.yaml", save="report")       # the same report of any model, on any data

from eomt.plotting import write_report
write_report("runs/train/old")                       # of a run of an older version: what its metrics.csv holds
```

## Training on several photos

A **multi-view post-training** adds to a trained single-photo model what you have labelled:

- **`xview`** — cross-view attention after each query block: the queries of each photo of a set, and its patch tokens
  pooled 2x2, attend to the tokens of the other photos. Each row's update is gated per head by `tanh` of a learned
  function of the row, starting at 0: the sublayer starts as the identity, a photo alone is predicted exactly as
  before, and each query learns when to use the other photos. `attn_w > 0` adds a loss pointing a query's cross-view
  attention at the same instance in the other photos (its mask and its query there).
- **`matching`** — a set matcher (SuperGlue / LightGlue style): the detected instances of the photos (their per-query
  embedding and mask box) attend to each other within a photo and across photos, and every two instances of two
  photos get a probability of being the same (a dual softmax, with a "no partner in that photo" bin), trained on the
  `instance_id` links. One threshold on that probability links them. It trains with or without `xview`.
- **`lora`** — `{rank, blocks}`: LoRA on the attention of the frozen ViT blocks below the query blocks, so the features
  can adapt to the sets; merged into the exported weights (no cost at inference).

```yaml
train:
  init_weights: runs/train/my-run/weights/best.pt
  epochs: 4
  batch: 1                 # sets of photos
val: {interval: 1}
multiview:
  xview: true
  matching: true
  gate: [class]            # links only within the same class (and the same listed attributes)
  trainable: new           # only the added modules; "query_blocks": also the query blocks, slower
  sets: {max_views: 4, sizes: {2: 0.2, 3: 0.2, 4: 0.6},
         p_single: 0.3, p_shared: 0.5, p_hard: 0.25}
```

<details>
<summary><b>How the sets are drawn, what trains and with which loss</b></summary>

Every photo of a subject is the anchor of one set per epoch, with companions from the same subject (`p_shared` of the
sets first take those that show one of its linked instances). The horizontal flip is drawn once per set, so left and
right never mix within a subject. `p_hard` makes the anchor hard to read alone (shrunk, degraded, a close-up or
occluded) while its companions stay as they are, so the evidence has to come from them. `trainable` also takes
`{group or parameter-name prefix: LR multiplier}` (groups `xview`, `matcher`, `lora`, `query_blocks`, `heads`; e.g.
`{xview: 1.0, aux_heads.size_mm: 0.0}`). The detail branch's deformable attention trains with `query_blocks` and its
readouts of the mask with `heads`; its CNN stays frozen, like the FPN.

A post-training trains with the loss weights of its checkpoint: the `model` section is a new model's and is not read
(the log says so when the two differ). `multiview.loss_weights` replaces the keys it gives in a new post-training,
e.g. `loss_weights: {iou_aware_cls: false}` for a class target without the mask overlap. They act on what `trainable`
trains (with `new` the heads are frozen), and `quality_weight` cannot go to or from 0: the quality head is the
checkpoint's.

When your application predicts fixed groups of photos (decided before the model sees them), train on those groups:
`sets: {groups: <image field>, p_random: 0.25}` makes the photos of a subject sharing that field's value one set (split
into sets of `max_views`), each once per epoch, plus a `p_random` share of sets drawn at random as above, as
augmentation. The model is told nothing about the photos of a set: which photos go together is the data's decision.
Validation then scores the groups.

</details>

<details>
<summary><b>What the validation reports</b></summary>

**Validation** scores fixed sets of the validation photos of each subject, unaugmented and placed exactly as inference
places them: `sets/segm/mAP_{alone,set}` (`sets/bbox/*` for a `detect` model; each photo predicted alone and with its set;
`_linked_` restricted to the instances another photo shows, where the others can help; `sets/attrs/...` with every attribute
right too), the attributes alone and with the set, what each photo and each whole set has (`sets/{photo,subject}/{f1,precision,recall,conf}_{alone,set}`: `photo/f1`,
below), and the links:
`sets/match/{f1,precision,recall,thres}` (what inference links with: the set matcher, else the embedding),
`sets/reid/*` (the baseline: re-identification of the photos predicted alone), `_gated` within the gate,
`*_oracle/*` (the same links between the annotated instances themselves: linking with perfect detection),
`match/f1_stored` at the threshold stored before the validation, and `*/cluster_f1` (B-cubed F1 of the identities over
each whole subject). The best threshold is stored in the checkpoint: inference links with it. `val.final_epochs`
validates every epoch at the end of a run validated every `interval` epochs.

**What the set gains** is best read in the instances, not in the mAP nor in `aux_acc`, which counts only what was found: a
set that finds more of the difficult ones can lower it. `sets/instances/*` follows every annotated instance from its photo
alone to its set, so that a missed one counts both times:

| `sets/` | what it says |
|---|---|
| `instances/right_linked_{alone,set}` | of the instances that several photos show, the share found with its class and every attribute right |
| `instances/{fixed,broken}_linked` | the share that the set puts right, and that it spoils; their difference is the gain |
| `instances/agree_{alone,set}` | how often two photos of one instance give it the same attributes |
| `whole/f1_{alone,set,voted}` | what each whole subject has: its photos alone, with their sets, and with the attributes of each identity voted over its photos, as `match` gives them |
| `gain/{right_linked,photo_f1,subject_f1,whole_f1}` | each gain, with its 95 % interval over the subjects (`_low`, `_high`) |

An interval that holds 0 is no gain that these subjects can show. It says nothing of the seed: to compare two trainings, train
more than one of each. `multiview.png` draws all of it, by attribute and by how many photos show the instance.

```python
# the run's own validation, standalone
EoMT("runs/train/mv").val(multiview=True)
# another model, scored as that run did, on the same fixed sets
EoMT("other.pt").val(multiview=True, run="runs/train/mv", sets_file="runs/train/mv/val_sets.json")
```

</details>

**Inference.** `predict(source, subject=True)` predicts the photos of each subject together (`source` holds one
subject's photos, or a subfolder per subject), `max_views` at a time. `match(folder)` links the detections of every
photo of a subject — any number of photos — into identities, with the stored threshold and gate:

```python
model = EoMT("runs/train/mv")
out = model.match("photos/subject_42/", groups=[[0, 3, 4], [1, 2]])   # groups: optional
out["images"][0]["identity_ids"]       # an identity per detection of photo 0
out["identities"][0]["attributes"]     # the identity's attributes, voted over its photos
out["identities"][0]["values"]         # its regression values, fused over its photos
```

The set matcher matches the photos predicted together as one set, and any other two photos as a pair. A model
without one links by the per-query embedding (re-identification, nothing trained for it), at 0.7 within the same class
unless it was calibrated.

<details>
<summary><b>Which photos are predicted together</b></summary>

Groups may share photos: a photo in several groups is predicted in the first and shown to the others in the rest.
`fill=True` tops the default last group up with the photos before it (5 photos at 4 a time: two groups of 4, not
4 + 1), and `similar_groups` groups the photos by what they show, so that metadata saying where a photo was taken is
not needed. It compares one or several descriptions of each photo, averaged with weights: e.g. how much of each class
a first model finds in it, and its appearance, the mean final patch token over the photo (the letterbox padding left
out) that every forward returns (`photo_embed`). Two close-ups of one object stay together even when the first model
takes one of them for something else:

```python
import torch
from eomt import EoMT
from eomt.config import INFERENCE_DEFAULTS
from eomt.engine import predict_batch, predict_subject, similar_groups

model = EoMT("runs/train/mv").model
# the checkpoint's thresholds, as EoMT.predict / match use them
kw = {k: model.inference.get(k, d) for k, d in INFERENCE_DEFAULTS.items()}
kw.update(device="cuda", imgsz=model.image_size)
looks = torch.stack([r["photo_embed"]
                     for r in predict_batch(model, photos, photo_embed=True, **kw)])
# class_areas (n_photos, n_classes): e.g. how much of each class a first model finds in each photo
groups = similar_groups([class_areas, looks], max_views=4,   # every group full
                        weights=[1, 1], center=[False, True])
out = predict_subject(model, photos, groups=groups, identities=True, **kw)
```

`predict_set` / `predict_subject` / `predict_batch` also take photos already preprocessed (`prepared`: one
`(chw, meta)` per photo from `preprocess_numpy` or `preprocess_torch`, e.g. on the GPU) and return the masks at a
given size per photo (`sizes`). The model may be a wrapper of the network that passes `set_ids` on.

</details>

## Training recipe

`train()` follows the reference EoMT recipe, checked numerically against the official code: AdamW at `lr0=1e-4` with
layer-wise LR decay `0.8` (the top ViT block at the full LR: the last blocks process the queries), a two-stage warmup
(the head first, the ViT held at 0) and polynomial decay to 0, masked attention annealed block by block so the last
sixth of training is mask-free, and an EMA of the weights. `epochs=12` is the official COCO instance recipe.

<details>
<summary><b>What a new model starts from</b></summary>

`train.pretrained`, or `EoMT("l", pretrained=...)`. The weights are downloaded on first use and cached:

| `pretrained` | what starts trained | the weights |
|---|---|---|
| `coco` (default) | the ViT, the queries and the mask head | EoMT trained on COCO by its authors, MIT: [`s`](https://huggingface.co/tue-mps/coco_panoptic_eomt_small_640_2x) (96 MB), [`b`](https://huggingface.co/tue-mps/coco_panoptic_eomt_base_640_2x) (375 MB), [`l`](https://huggingface.co/tue-mps/coco_instance_eomt_large_640) (1.3 GB) |
| `true` or `dinov2` | the ViT | DINOv2 with registers, Apache-2.0 |
| a Hub repository or a folder | as `coco` | an EoMT of that size in Hugging Face's format |
| `false` | nothing | |

The classes, the attribute heads, the pyramid and the pixel-detail branch always start fresh. DINOv2 needs a much longer
training: at size S, with 16,000 photos and 8 epochs, mask mAP 0.43 from `coco` and 0.18 from DINOv2. To start from a
model of yours, give its checkpoint (`EoMT("best.pt")`, `--weights`, `train.init_weights`).

</details>

<details>
<summary><b>Checkpoints, and how to resume</b></summary>

Validation runs in the regime the model is trained in (masked attention at the epoch's annealing), so `best.pt` — the
EMA weights, mask-free — is only chosen once the annealing is over. When the schedule is complete, `final.pt` holds the
last epoch's EMA weights (mask-free, LoRA merged): the checkpoint to deploy when the rule is the last epoch, not the
best validation. `last.pt` (the trainer state) is written every `save_minutes` (30) within an epoch and before each
validation: `resume` goes on from there as if the run had never stopped, with the photos and augmentations it would have
seen, and a validation cut short is done first. `EoMT("last.pt", ema=True)` (or `scripts/export.py --ema`) takes its EMA
weights instead of the raw ones.
Every checkpoint records its epoch, metrics row and the resolved run, with the warm-start weights and the data files
and their SHA-256, how its weights were chosen (`selection`: `best`, `last`, `epoch`), what they are (`weights`: `ema`
or `raw`) and the EMA's memory then (`ema_memory`, in optimizer steps).

</details>

<details>
<summary><b>The memory of the EMA</b></summary>

The EMA's memory grows with the run (`ema_decay` is ramped over `ema_tau` steps), so the log states what it averages at
the end, and how much of it the masked-attention steps weigh: with the defaults, about `exp(-T / 60,000)` for a run of
`T` optimizer steps, over half below ~40,000. When that share is large, `optim.mask_anneal_span` (default `[1/6, 5/6]` of training, split evenly between the query blocks) can end
the annealing earlier, e.g. `[0.1667, 0.6667]`, or a lower `ema_decay` can shorten the memory.

</details>

<details>
<summary><b>Input shape: the photo's own, or a square</b></summary>

**Input shape** (`rect`): a new instance model takes each photo in its own shape, `imgsz` along its long side and 9/16, 3/4
or 1 of it along the other, not in a padded square: 30 % fewer patches with 4:3 and 16:9 photos, 30 % less time per step,
and the same mAP or slightly better in our runs. The checkpoint keeps it, so its model is validated and predicts so too. A
checkpoint trained on squares (every one before 3.3) keeps them, and a training that starts from it as well, unless
`rect: true`. A multi-view post-training takes its checkpoint's shapes too: each photo of a set goes through the network
in its own, and reads the others in the cross-view attention.

</details>

<details>
<summary><b>Fine-tuning, and averaging a fine-tune with its start</b></summary>

A **short fine-tune** wants its own recipe: a lower `optim.lr0`, a shorter `optim.warmup_steps`, a lower
`optim.ema_decay`, and `optim.mask_anneal: false` for a model deployed mask-free.

**The average of a fine-tune and its start**: a model fine-tuned on other data, or on sets of photos, forgets some of what
its start knew. The average of the two models' weights can keep most of both, at the cost of running one
([WiSE-FT](https://arxiv.org/abs/2109.01903)); several trainings from one start average as well
([model soups](https://arxiv.org/abs/2203.05482)). Compare a few shares on validation data of each kind:

```bash
# --calibrate: fit its thresholds again
python scripts/average.py mixed.pt runs/fine:0.5 runs/post:0.5 --calibrate
# --alone: for photos predicted one by one
python scripts/average.py mixed.pt runs/post:0.5 runs/new:0.5 --alone
```

In Python it is `eomt.average_checkpoints`. What only the last model has stays in the average: attribute heads, the
multi-view parts of a post-training. `--alone` leaves the multi-view parts out: a post-training on sets then averages with
any model of its start, in any order.

</details>

<details>
<summary><b>Frozen blocks, and several GPUs</b></summary>

**Frozen blocks**: on a ViT-L, the patch embedding and the first 8 ViT blocks stay frozen by default
(`optim.freeze_blocks`, `0` trains them all): +9-18 % steps/s and 2.8 GiB less, with the same or a slightly better mAP
in our runs. 12 blocks lost 0.007 mAP on one dataset. S / B models train every block (not measured there). A resumed run
keeps what it started with.

**Several GPUs**: `device="0,1"` trains with one process per GPU; `batch` is per GPU and `nominal_batch` stays the global
batch, so the optimizer steps are those of one GPU. Write the training call under `if __name__ == "__main__":` (the
processes are spawned).

</details>

## Boxes only

Object detection, for data with boxes and no masks (`segmentation` is not read): the `detect` family. It is trained,
validated and used as the other one, from the first training to the one on several photos:

```bash
python scripts/train.py --data run.yaml --size s --task detect                        # a new model
python scripts/train.py --data run.yaml --task detect --weights runs/train/masks      # from a model trained with masks
python scripts/train.py --data sets.yaml --weights runs/train/boxes                   # several photos (a multiview section)
python scripts/val.py runs/train/boxes --data run.yaml                                # box mAP, what each photo has, attributes
```

Each query marks its object on a map of the photo, as the masks are made but learned from the boxes alone: the map's
rows and columns must be on where the box spans them and off elsewhere. The box is the one around what the map marks,
its errors correct the map, and the query then samples the pixel detail inside it. So a detector starts from the mask head
of `pretrained: coco` (the default), or of a model of yours with masks, and learns where things are much sooner than one
that regresses boxes out of nothing.

Finding that box takes a map of every query in each query block: a third of an L's time in TensorRT, 44 % of an S's. `slim` takes
that sampling out of a trained detector: an L lost nothing with it, an S 0.003 of box mAP. A new one can be trained without it
(`model: {detail_deform: false}`): in short trainings, an L was as good (one seed) and an S lost 0.003 (four seeds).

| | `detect` |
|---|---|
| Training | attribute heads, rectangular inputs, `keep_empty`, crowds left out of the loss, `imgsz_mix`, every option of `aug` |
| Several photos | `multiview`: cross-view attention, the set matcher, LoRA, partial labels; `model.match()`, `predict(subject=True)` |
| Validation | `bbox/mAP`, `photo/f1`, `subject/f1`, `sets/bbox/mAP_{alone,set}`, the links; `conf_thres: auto`, threshold sweeps |
| Inference | `augment`, `tiles`, `score: quality` / `class`, `compile()`, `slim()`, `export("onnx")` |

What is different without masks:

- **Sizes are the box's**: `aug.zoom_small_px` and `aug.ignore_px` compare the side of a square of the box's area, and an
  object fills only part of its box. For the same objects, take a larger value than with masks.
- **Copy-paste pastes the whole box**, with the background in it, and a box partly covered shrinks to what is in view.
- **A turned box is an estimate** of the object's own (rotation, shear). Flips, quarter turns and crops are exact.
- With masks at hand, train with them: in our runs the `instance` family gave somewhat better boxes from the same photos.

## Inference

```python
m = EoMT("runs/train/my-run")
for r in m.predict("folder/", batch=16, stream=True):   # a generator, for any number of photos
    r["boxes"], r["scores"], r["classes"], r["masks"], r.get("aux"), r.get("aux_values")
m.predict("big_photo.jpg", tiles=True)                  # full-resolution tiles + the whole photo
m.predict("photo.jpg", augment={"flip": True})          # test-time augmentation
m.save("best_bf16.pt", dtype="bf16")                    # half the file, the same scores
```

`conf_thres`, `max_det`, `mask_thresh` and `score` default to the checkpoint's `inference` settings. Masks come back
at the photo's resolution; the network runs in bf16 on a GPU (`amp=False`: fp32). What the library reports goes to the
standard `eomt` logger (stdout): `logging.getLogger("eomt").setLevel(logging.WARNING)` silences it.

<details>
<summary><b>Which score to use, and its threshold</b></summary>

`score` names the number `conf_thres` cuts and the detections are ranked by:

| `score` | what it is |
|---|---|
| `quality` (default) | the class probability times the mask score (the predicted mask IoU; without the quality head, the mask's mean probability): the better masks first, which is what COCO mAP rewards |
| `class` | the class probability alone |
| `presence` | how likely the object is there, however good its mask: for a model trained with the mask IoU in its class target (`iou_aware_cls: true`, the default until 3.2) the class probability with the predicted IoU taken back out, `2p / (1 + q)`; for a model trained without it (or with `mal_gamma`, or without the quality head), the class probability |

```python
m.predict("photo.jpg", score="presence", conf_thres=0.5)   # is it there? (its own threshold)
```

`presence` suits a yes / no decision (does the photo show one at all?), where a true object with a rough mask should
not lose to a false one with a neat mask. A threshold tuned for one score does not carry over to another. A run config
saves it with the model (`inference: {score: presence, conf_thres: 0.5}`), and a multi-view post-training trains and
calibrates its links on the detections those settings keep. The mAP ranks by `quality` (`val(score=...)`: by another).

Every validation counts that decision too: `photo/{f1,precision,recall}` is how well the different labels of each photo
(the class and the categorical attributes of its instances) are found, whatever their masks, at the `presence` threshold
of the best F1, `photo/conf`. `val: {best_key: photo/f1}` keeps the best epoch by it, and
`inference: {score: presence, conf_thres: auto}` saves that threshold with the weights of each epoch, so that `predict()`
uses it (`subject/conf` when `best_key` is `subject/f1`): the best one depends on the model and its loss, and can differ by
0.2 between two models of the same objects.
When the validation photos say their subject (`subject_id`), `subject/{f1,precision,recall,conf}` is the same of each
subject with its photos predicted one by one: every label once, at the score of the photo that shows it best. It is the
number for an application that lists what a subject has (`best_key: subject/f1`).

</details>

## Video

Any checkpoint follows its objects through a video, masks or boxes, with nothing to train for it (`pip install "attr-eomt[track]"`):

```python
m = EoMT("runs/train/my-run")
video = m.track("video.mp4", plot=True)        # a file, a camera, a folder or any frames in order
for r in video:                                # the result of each frame: predict's, and the number of each object
    r["track_ids"], r["boxes"], r["masks"], r["classes"], r["scores"], r.get("aux")
video.inventory()                              # what the video had: a row per object, with its attributes, score and frames

tracker = m.tracker()                          # the same, a frame at a time; tracker.reset() before another video
result = tracker(frame)
```

- **Who is who** comes from the model itself. The embedding that its class and attribute heads read tells an object from
  another, and so do its attributes and where it should be, by how the picture moved. One that something hid, or that left the
  picture, has its number again when it is back.
- **What is shown** is what the last looks say together (`window=8`). A dip does not hide an object, and what one look takes for
  one and the next ones do not, such as a reflection, does not show. Its class and its attributes are said by all its looks.
- **Where it is** goes with the picture, by its optical flow: its contour does not shake, and one that a look misses stays in
  its place. So the model does not have to look at every frame: `m.track(..., every=4)`, or `tracker(frame, look=False)`. The
  window counts looks; all that is measured below is with 8 a second.

With a camera, no frame has to wait for the model:

```python
tracker = m.tracker(live=8)                    # it looks 8 times a second, in a thread of its own
for frame in camera:
    show(tracker.draw(frame, tracker(frame)))  # in a few ms: what it has said, where that is now
```

| Option | What it is for |
|---|---|
| `whole=True` (`track`) | a video that is over. It is seen to its end first, and each frame shows what the video has, with one number, class and attributes from the first frame to the last |
| `one_place` | one object in a place: a model that doubts between two classes, or between an object and its parts, gives several masks of it. `True`, the default with masks: those that lie on each other are one. If two objects can share a place, name what tells them apart: `"class"`, or an attribute. `False`, the default with boxes: only two of one class are one |
| `by_place=["side"]` | what is of the place more than of the object, such as the part it is on, or its side (`"class"` too). What was seen from afar stays there, and counts most in a close-up |
| `states=["open"]` | the attributes that can change in the video: told by its last looks |
| `doubts=True` | also what is seen look after look and is never sure: what to get closer to |
| `max_gap` | for how many frames an object can be away and be the same. By default, the whole video |
| `wide=True` | a model of several photos: each look reads also a frame from before, taken from farther, for 5 % more time (in PyTorch) |
| `polygons=True` | the outlines of the masks in place of the masks: with large frames, less time |

`tracker(frame, finds=r)` takes what was already found in a frame, a result of `predict_batch(..., conf_thres=tracker.least, embed=True)`:
for several cameras in one batch, or a model that runs elsewhere. A subclass of `eomt.Tracker` can change what a look is
(`see`): a lock around the GPU, another score. The rest is in `help(eomt.Tracker)`.

<details>
<summary><b>What it gains, and what it takes</b></summary>

With clips whose truth is known, made of photos that the models did not train on (a camera that goes up to one object, stays,
goes to another and comes back, 8 looks a second), and with ten videos of a phone, which have none. Each look by itself ->
`tracker()`:

| | in view and shown | with its class and attributes right | goes out at the next look | says something else at the next look | looks that show two in one place |
|---|---|---|---|---|---|
| The public EoMT-L of COCO, 40 clips of its photos | 83.7 -> 82.4 % | 79.2 -> 77.8 % | 2.8 -> 1.8 % | 1.6 -> 0.2 % | 2.6 -> 0.1 % |
| An L of small marks with attributes, 93 clips | 76.2 -> 75.9 % | 51.1 -> 58.2 % | 3.1 -> 1.6 % | 11.7 -> 1.2 % | 17.6 -> 3.4 % |
| The same L, ten videos of a phone | | | 10.6 -> 3.2 % | 6.8 -> 1.1 % | 8.6 -> 0.0 % |

- With attributes, it is right more often: several looks know more than one. `by_place`, with the part that a mark is on and its
  side, takes those 58.2 % to 60.4, and `wide` adds nothing sure to that (60.5). With another L of the same marks, 59.6 % to 61.4, and
  63.2 with `wide`.
- With COCO's classes it is right about as often, and steadier. Most of what it does not show there is one of two objects of
  different class in one place, such as a table and what is on it: with `one_place=False` it shows 83.3 %, but lists 32 repeats for
  each 100 objects, not 12.
- Who is who depends on how alike the things are. Back in the picture after a while, a mark had its number again 91 times of
  100, and an object of COCO, often one of a crowd or of a row of them, 57.
- Things that move by themselves and hide each other (32 clips of cut-outs of COCO): the same steadiness, 71 % right, and more
  repeats in the list (28 for each 100).

It works on the CPU while the model does on the GPU, on one core: 4 to 8 ms for a frame that the model looks at and 3 to 6 for one
that it does not, with 2 to 16 finds in a frame. With an L of 644 px and a frame of 720 x 1280, a call takes 5 ms more than the model alone.
OpenCV starts as many threads as the machine has cores, and on pictures this small they get in each other's way:
`cv2.setNumThreads(1)` takes a fifth off where there are many.

</details>

## Faster inference

Three things that add up: the same model run better (`compile`), a smaller model made out of it (`slim`), and the network
without PyTorch (`export`).

**`compile("torch")`** needs nothing else installed.

```python
m.compile("torch")     # a float16 copy of the model through torch.compile; one photo and batches of 2-8 warmed up
```

27 % less time per photo for EoMT-L, 30 % for B and 31 % for S (23, 29 and 37 % in batches of 8; 644 px, RTX 3090), with
outputs as close to float32's as those of bf16, which is what runs without it. The compilation takes from 20 seconds to a
minute, at the call and again in each process, so it is for a service or a large folder. The copy sits on the GPU beside the
model (EoMT-L: 2.2 GB against 1.4). TensorRT, next, gains more.

**TensorRT** is the fastest, with `pip install "attr-eomt[tensorrt]"` (its 2.N goes with torch 2.N).

```python
m = EoMT("best.pt")
m.compile()                                  # one photo and batches of 2-8, at the trained size
m.predict("folder/")                         # the same calls; the network passes run in TensorRT
m.compile(tiles=True, max_image_side=2048)   # + tiled inference, on photos up to that side
m.compile(sets=True)                         # + sets of 2 to max_views photos (multi-view)
m.uncompile()                                # back to PyTorch
```

**In INT8 too**: the linear layers of the ViT, where the checkpoint has the ranges of their inputs. For EoMT-L that is 9 to 15 %
less time than float16, for EoMT-B 7 to 9 % (RTX 3090). On the validation photos of three datasets, 2,000 or more each, the engines
moved the mask mAP by -0.003, -0.001 and -0.003, the photo F1 by 0.000, +0.002 and -0.002, and no attribute by more than 0.003. An
EoMT-S gains 3 %, so it stays in float16 unless you say `int8=True`. `slim`, next, leaves the ranges in every model that it makes; for
this one as it is, it only has to measure them, on some photos without labels:

```python
m.slim("photos/", faster=0, save="best_int8.pt").compile()   # a minute; compile(int8=False): float16
```

<details>
<summary><b>How the engines are built, checked, cached and configured</b></summary>

`compile` builds float16 engines for the passes a use makes (a 2.0x faster forward for EoMT-L at 644 px on an
RTX 5090, 1.5x for a set of 4 photos), checks each against PyTorch on a seeded probe and refuses one whose class
logits, masks (or boxes) or other outputs (attribute heads, quality, embeddings) stray or are not finite (the masks too:
the pixel-detail branch only feeds them; limits `max_gap` / `max_mask_gap`), and swaps the model's forward for a
dispatcher: a pass an engine takes runs there, any other runs in PyTorch as before,
with a warning the first time. Every module of the model goes in one engine, the pixel-detail branch and the
cross-view sublayers included; sets take a trunk and a head engine (with rectangular inputs, a trunk engine per shape, and
the rest of the pass runs in PyTorch). Engines are kept on disk, one file per engine about the size of the float16 weights
(under `cache_dir`, `$EOMT_TENSORRT_CACHE` or `~/.cache/attr-eomt/tensorrt`, a folder per GPU model and TensorRT
version, so machines sharing it never load each other's): compiling the same model again loads them in seconds instead
of a minute or so per engine. On the GPU each engine holds its own
float16 weights beside the PyTorch model's and takes its working memory from PyTorch's allocator at each call, so the
engines share it: EoMT-L at 644 px with the one-photo and batch engines takes about 2.9 GB on an RTX 5090, against 1.5
GB in PyTorch alone (a multiview model with its set engines too, about 3.8 GB). A model of rectangular inputs has an engine per
shape, for a photo and for batches: about 0.85 GB each for an L in float16, 0.5 in INT8. A service that takes photos one by one
needs half of them: `compile(batch=1)`.

In INT8, each engine is built in float16 first, which has to pass those checks: the first build takes twice as long. The INT8 one
is then checked against a PyTorch copy with the same rounding, and it may stray from it up to twice as much as that copy does from
the model: the smallest difference can round to another step. Where it strays more, or the rounding alone takes the answers too far,
the float16 one runs, and the next starts know it; so it does where the INT8 one cannot be built. The ranges are those of each
channel over 240 photos: what is far from them (another kind of image) is cut off, so measure them on photos like those it will see.
Checked with TensorRT 10.15.

float16 engines are not bit-identical to PyTorch, whose own bfloat16 (predict's default) is not to float32 either:
against float32, TensorRT's detections move about as much as bfloat16's or less. They are bit-identical from run to
run and between the engines built and the same engines loaded from disk, so every process of a machine gives the same
outputs. `scripts/tensorrt_check.py best.pt photos/ --tensorrt "<setting>"` checks it on your photos, in every use the
setting covers: the detections against float32's beside bfloat16's, the passes that ran in PyTorch (any: a use the
setting misses), reruns and engines from disk bit-identical, the time of each and the GPU memory the engines take.

A service sets the same arguments from its config or its environment, with no TensorRT code of its own:

```bash
# every checkpoint EoMT(...) loads, with compile()'s defaults
EOMT_TENSORRT=1
# compile()'s arguments, as key=value pairs (or JSON)
EOMT_TENSORRT="batch=1,tiles=on,max_image_side=2048"
# multi-view sets too (a single-photo model ignores it)
EOMT_TENSORRT="sets=on"
```

```python
from eomt.engine.tensorrt import report

# from a service's YAML: it wins over $EOMT_TENSORRT
m = EoMT("best.pt", tensorrt={"batch": 1, "tiles": True})
# PyTorch, whatever the environment says
m = EoMT("best.pt", tensorrt=False)
# the engines in use (None: PyTorch), for the log
report(m.model)
```

Off, on, a mapping, `key=value` pairs and JSON are read alike (`eomt.engine.tensorrt.setting`); an unknown key stops
the load rather than leaving the service in PyTorch without a word. Without a CUDA device or torch-tensorrt the model
loads in PyTorch with a warning saying why, and TensorRT never stops a load: an engine whose build fails (e.g. out of
GPU memory) is left out with a warning (`report(...)["failed"]`) and its passes run in PyTorch; a cache folder that
cannot be written keeps the engines in memory.

Checked on an RTX 5090 with torch 2.11, 2.12 and 2.14, each with its torch-tensorrt (TensorRT 10.15, 10.16 and 11.1), and
torch 2.15 + torch-tensorrt 2.15 with TensorRT 11.5.
torch-tensorrt 2.15 installs TensorRT 11.4, which can build wrong engines of a model with the pixel-detail branch, so
`compile` does not use it: the model runs in PyTorch, with a warning saying so. Put TensorRT 11.5 in its place:
`pip install "tensorrt-cu13==11.5.0.63"` (pip warns that torch-tensorrt 2.15 asks for 11.4; the engines are right and
as fast), or in a uv project `[tool.uv] override-dependencies = ["tensorrt-cu13==11.5.0.63",
"tensorrt-cu13-bindings==11.5.0.63", "tensorrt-cu13-libs==11.5.0.63"]`. attr-eomt cannot pin it for you: each
torch-tensorrt pins its own TensorRT, and a requirement outside that range makes pip fail or go back to an old torch.
Pin torch-tensorrt to your torch's minor version (`"torch-tensorrt==2.14.*"` with torch 2.14), or pip may move torch to
reach the newest.

</details>

**A smaller model out of a trained one**, which is its own teacher: it takes photos and no labels.

```python
fast = m.slim("photos/")                    # without what this model hardly misses; 500 photos like yours are enough
fast = m.slim("photos/", faster=0.3)        # or until the network takes 30 % less time a photo
fast.val("data.yaml")                       # what it costs, on labels: compare with m.val("data.yaml")
fast.compile("torch")                       # and it compiles, exports and trains like any other
```

Left out, the photos are those the model was trained on. The faster model is written to `save` (`runs/slim/fast.pt`), and the log
ends with how alike the two see on photos that the healing did not see: the share of the objects found by both, and of the same
attributes.

| One EoMT-L of masks | PyTorch | `compile("torch")` | `compile()`, float16 | `compile()`, INT8 | mask mAP | photo F1 |
|---|---|---|---|---|---|---|
| The whole model | 44.1 ms | 33.4 ms | 22.9 ms | 20.0 ms | 0.600 | 0.937 |
| `slim("photos/")` | 36.3 ms | 28.4 ms | 19.0 ms | 16.1 ms | 0.598 | 0.937 |
| ... and a quarter of the neurons (`mlp=0.75`) | 33.6 ms | 25.5 ms | 17.6 ms | 15.2 ms | 0.592 | 0.936 |
| ... and half of them (`mlp=0.5`) | 32.9 ms | 23.8 ms | 16.6 ms | 14.6 ms | 0.586 | 0.936 |

The time is the network's for a 4:3 photo at 644 px (RTX 3090); the mAP and the F1, on 2,000 validation photos, in INT8 but for the
whole model, and after the healing (about half an hour; 50 minutes where neurons go). No attribute moved by more than 0.001 in the
second row. On another L, of smaller objects, `slim("photos/")` gave the same mAP and -0.001 of F1. An EoMT-B and an S of a short
training lost 0.001 of mAP at most, with the same F1 and attributes. In INT8 the neurons are cheap already, so taking them out gives
less.

A photo of 1024 x 768 px takes 4 ms more than its network, from its RGB array to the masks at its size on the CPU: 49 ms in all with
the whole model in PyTorch, 26 in float16 engines, 19 slimmed and in INT8 (16 objects). A vertical frame of a phone's video, 720 x
1280, takes 38, 19 and 15 ms. A photo of 12 megapixels takes 20 to 30 ms more than the first, most of them for masks of 12 megapixels
each: `predict_batch` gives them at another size (`sizes`).

<details>
<summary><b>What goes, how the rest is fitted, and how to choose it yourself</b></summary>

1. **The scan** takes out, one at a time, what a trained model can do without: parts of the pixel-detail branch, the query blocks
   that read the multi-scale bank, the finest level of that bank, neurons of the ViT's MLPs, ViT blocks. For each, the time it
   saves on this machine and how far the answers move from the whole model's (classes, masks or boxes, scores and attributes,
   these as much as the masks). What goes is the cheapest for each ms: only what is nearly free, or with `faster` until it is
   reached.
2. **The cut** fits what is left, block by block, to what the whole model gives: a linear map (a bridge) in place of the blocks
   that go, the neurons that explain most, and the last layer of each MLP again. Least squares on about a hundred photos: seconds.
3. **The healing** trains it (`steps=6000` of `batch=4`) to answer what the whole model answers, each query from its own: the
   model is its own teacher, so nothing has to be matched nor labelled. What comes before the first block cut is left alone and
   runs once for both: with every ViT block whole, it takes a quarter of the time and memory. `steps=1500` gives most of it.
4. **The scores** are put on the whole model's scale by one factor, on photos that the healing did not see: a threshold that was
   right for the whole model goes on being so.

```python
m.slim("photos/", mlp=0.5, fpn_blocks=[0, 3], save="fast.pt")     # what goes, said by hand
m.slim("photos/", blocks=4, steps=0)                              # the four consecutive ViT blocks it misses least; no training

from eomt.engine.slim import choose, scan
found = scan(m.model, "photos/")                                  # what each part saves and costs, to choose from
```

What a model can do without depends on what it learned: scan yours, and validate the result, attributes too. Smaller objects miss
the pixel-detail branch more. A slimmed checkpoint says what it lacks (`scripts/info.py`), loads like any other and needs 3.4.0. It
can be trained on, and slimmed again. A multi-view model is healed on photos one by one and in sets of unrelated ones: validate it
with its sets too.

</details>

**ONNX**, for what runs without PyTorch (a browser, a phone, a CPU, a service in another language), with
`pip install "attr-eomt[onnx]"`:

```python
m.export("onnx", "deploy/")                 # a graph per input shape (644x504.onnx, ...) and weights.bin, which they share
m.export("onnx", "deploy_504/", imgsz=504, dtype="fp16")   # a smaller input, float16 weights (for a GPU): a folder per export
```

<details>
<summary><b>What the graphs take and give</b></summary>

One photo, prepared as `eomt.preprocess` does, and the `max_det` best queries, with their masks already made:

```python
import json
import numpy as np
import onnxruntime as ort
from eomt.preprocess import open_image, preprocess_numpy

s = ort.InferenceSession("deploy/644x504.onnx")
meta = json.loads(s.get_modelmeta().custom_metadata_map["eomt"])      # classes, attributes, size, mean and std, thresholds
x, _ = preprocess_numpy(open_image("photo.jpg"), meta["imgsz"], mean=meta["mean"], std=meta["std"])
out = dict(zip([o.name for o in s.get_outputs()], s.run(None, {"image": x[None, :, :meta["height"], :meta["width"]]})))
keep = out["scores"].max(1) > meta["conf_thres"]
labels, masks = out["scores"].argmax(1)[keep], out["masks"][keep] > 0  # masks over the input, at a smaller scale
# out["attr_<name>"]: the probabilities of each category, or the value of a numeric attribute
```

The photo goes at the top left of the input, so a box or a mask goes back to the photo with the scale alone. The graphs use standard
operators (opset 18), and each is run by ONNX Runtime and compared with PyTorch before it is kept. On an NVIDIA GPU, PyTorch and
TensorRT are faster than ONNX Runtime.

In a browser, every operation of a graph runs on the GPU (WebGPU; ONNX Runtime Web 1.31). In float32 the answers are PyTorch's. In
float16, half the download, its shaders also add up in float16: on 40 photos, 1 object in 100 came out elsewhere or with another
value of an attribute. On a phone, take a small model and a small input: in the browser of an iPhone 17 Pro, a slimmed EoMT-S in
float16 takes 142 ms for a 252 x 448 input and 487 for a 364 x 644 one.

</details>

## Checkpoints

A checkpoint is a self-describing `torch.save` dict: the weights plus everything needed to rebuild and run the model
(size, classes, attribute heads, input size and preprocessing, link calibration, inference settings, the run). It loads
with `weights_only=True`, so loading one never runs code. Checkpoints of earlier versions are upgraded on load
(`eomt.migrate_checkpoint`). The other way round it does not work: 3.2.0 and earlier stop at a checkpoint of 3.3.0
(`unknown loss_weights keys`), and 3.3.0 at a slimmed one of 3.4.0, so upgrade first where the model is served. `scripts/info.py <ckpt>` prints one.

## Command line

| script | does |
|--------|------|
| `scripts/train.py` | train from a run config (`--set SECTION.KEY=VALUE` for any setting) |
| `scripts/val.py` | validate (`--augment`, `--tiles`, `--flip`, `--score`, `--multiview`, `--run`, `--sets-file`; `--save`: the report) |
| `scripts/predict.py` | predict and render images (`--subject`, `--tiles`, `--batch`, `--score`) |
| `scripts/match.py` | link the instances of a subject's photos (`--each-subdir`, `--score`) |
| `scripts/track.py` | follow the objects of a video: it drawn, and the list of what it had (`--every`, `--whole`, `--by-place`) |
| `scripts/export.py` | a bf16 copy of a checkpoint, or its ONNX graphs (`--onnx`, `--imgsz`, `--dtype fp16`) |
| `scripts/slim.py` | a faster model out of a trained one, on photos without labels (`--faster`, or what goes: `--mlp`, `--blocks`...) |
| `scripts/average.py` | the average of several checkpoints' weights (`WEIGHTS:SHARE`, `--calibrate`, `--alone`) |
| `scripts/info.py` | a checkpoint's metadata |
| `scripts/bench.py` | time and GPU memory of training and inference by photos per batch or set (`step`, `infer`, `views`) |
| `scripts/tensorrt_check.py` | a checkpoint's TensorRT engines on your photos: the same outputs as PyTorch, and how much faster |
| `scripts/push_to_hub.py` | upload a checkpoint to the Hugging Face Hub, for `EoMT.from_pretrained` |

---

## Roadmap

- Pretrained COCO weights on the Hugging Face Hub (`EoMT.from_pretrained` is in place), a runnable sample dataset, and a
  public multi-photo dataset for `multiview` and matching.

## License

Apache-2.0. It builds on [EoMT](https://github.com/tue-mps/eomt) (MIT), on Hugging Face's implementation of it and on
DINOv2 with registers (both Apache-2.0), credited in [NOTICE](https://github.com/imagra93/attr-eomt/blob/main/NOTICE). The
COCO weights that a new model starts from are EoMT's (MIT).
