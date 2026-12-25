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
```

Python 3.10+ and PyTorch 2.6+. Extras: `attr-eomt[tensorrt]` for the [TensorRT engines](#faster-inference),
`attr-eomt[track]` for [`examples/track.py`](https://github.com/imagra93/attr-eomt/blob/main/examples/track.py).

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

[Data](#data) · [The run config](#the-run-config) · [Attribute options](#attribute-options) · [Training on several photos](#training-on-several-photos) · [Training recipe](#training-recipe) · [Boxes only](#boxes-only) · [Inference](#inference) · [Faster inference](#faster-inference) · [Checkpoints](#checkpoints) · [Command line](#command-line)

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
| `val` | `ValConfig`: `interval` (1: every epoch), `imgsz`, `group_by` (metrics per value of an image field), `best_key` (what `best.pt` is the best of: `segm/mAP`, `photo/f1`, `subject/f1`, ...) |
| `multiview` | a post-training on photos of one subject (`MultiviewConfig`, [below](#training-on-several-photos)); also `trunk` (cross-view attention in the ViT blocks before the queries too), `match_rel_pos` (relative positions in the set matcher, on) and `match_deep` (its loss on every layer) |
| `video` | with `train: {mode: video}`, a training on clips made of the photos (`VideoConfig`, [below](#video)) |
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

Validation reports `aux_acc/<head>` (accuracy) and `aux_mae/<head>` (mean absolute error in real units; a `log` head
also `aux_logmae` and `aux_ratio`, the median of prediction / GT). `val()` scores them on the detections, and the
`metrics.csv` of a training on the queries matched to the instances: close, not equal.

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
`_linked_` restricted to the instances another photo shows, where the others can help), the attributes alone and with the
set, what each photo and each whole set has (`sets/{photo,subject}/{f1,precision,recall,conf}_{alone,set}`: `photo/f1`,
below), and the links:
`sets/match/{f1,precision,recall,thres}` (what inference links with: the set matcher, else the embedding),
`sets/reid/*` (the baseline: re-identification of the photos predicted alone), `_gated` within the gate,
`*_oracle/*` (the same links between the annotated instances themselves: linking with perfect detection),
`match/f1_stored` at the threshold stored before the validation, and `*/cluster_f1` (B-cubed F1 of the identities over
each whole subject). The best threshold is stored in the checkpoint: inference links with it. `val.final_epochs`
validates every epoch at the end of a run validated every `interval` epochs.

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

A model trained on squares can be tried without their padding: `model.model.rect = True`, and `model.val()` says what it
loses. How much differs from one model to another. A multi-view L of small marks, trained on squares of 644 px, loses next to
nothing on 2,048 photos (mask mAP 18.8 -> 18.5, box mAP and attributes the same, F1 67.2 and 67.0), and on a phone's 16:9
frames it takes 33 ms instead of 55 (RTX 3090). Its scores are a little lower: in clips of that shape, followed by a tracker, it
shows 75 of 100 marks in view at the same threshold, not 77, and with a threshold 0.05 lower as many as before (62 of 100 with
all their attributes right, and 61), with as many marks on nothing.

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

| | `detect` |
|---|---|
| Training | attribute heads, rectangular inputs, `keep_empty`, crowds left out of the loss, `imgsz_mix`, every option of `aug` |
| Several photos | `multiview`: cross-view attention, the set matcher, LoRA, partial labels; `model.match()`, `predict(subject=True)` |
| Validation | `bbox/mAP`, `photo/f1`, `subject/f1`, `sets/bbox/mAP_{alone,set}`, the links; `conf_thres: auto`, threshold sweeps |
| Inference | `augment`, `tiles`, `score: quality` / `class`, `compile()` |

What is different without masks:

- **Sizes are the box's**: `aug.zoom_small_px` and `aug.ignore_px` compare the side of a square of the box's area, and an
  object fills only part of its box. For the same objects, take a larger value than with masks.
- **Copy-paste pastes the whole box**, with the background in it, and a box partly covered shrinks to what is in view.
- **A turned box is an estimate** of the object's own (rotation, shear). Flips, quarter turns and crops are exact.
- With masks at hand, train with them: in our runs the `instance` family gave somewhat better boxes from the same photos.

## Video

Any checkpoint follows what it finds through a video, masks or boxes:

```python
model = EoMT("runs/train/photos")
video = model.track("video.mp4", plot=True)             # a file (pip install "attr-eomt[track]"), a folder or any frames
for r in video:
    r["track_ids"], r["boxes"], r["classes"], r["scores"], r["masks"], r.get("aux")
model.track("video.mp4", whole=True)                    # a video that is over: seen to its end before the first result
video.inventory()                                       # what the video has, one row an object: name, score, attributes, frames
tracker = model.tracker()                               # or live, a frame at a time
result = tracker(frame)                                 # tracker.reset() before another video
```

**Who is who** comes from the model itself. What an object's query ends a frame as, the embedding that the class and
attribute heads read, is the object's mark: each find goes to the object that is most like it, in its embedding, its class and
its attributes, and that lies where it was a moment ago. So an object that something hid, or that left the frame, is the
same one when it comes back (`max_gap`: for how many frames; by default, the whole video).

**One object in a place** (`one_place`). A model that doubts between two classes gives two masks of one thing, or one class now
and another later, and the video would have it twice. So the masks that overlap by half (`same_iou`) are one object whatever
their classes, one inside another of its class and attributes is a part of it, a find goes on with the object that lay there,
and the class of an object is what all its frames say. And with OpenCV (the `track` extra), each object keeps its place in the
picture, carried by the optical flow while it is in it, found or not: two that lie on each other look after look (after 4
frames, by half on the mean; or by 0.3, or one inside the other, if they say the same) are one from then on, with the first
number of the two. `inventory()` says the other in `joined`, for who had already written it down.
In 27 s of a camera that goes up to one thing, stays, goes to another and comes back to the first (clips made of held-out photos,
8 looks a second, `conf_thres: 0.5`, with the `steady` below):

| `one_place=False` -> without the places that move -> as it is | repeated in the list, for each 100 found | F1 of the list | F1 by frame |
|---|---|---|---|
| Small marks, 93 clips | 107 -> 59 -> 16 | 45.2 -> 53.0 -> 62.8 | 67.7 -> 71.5 -> 72.4 |
| Large objects, 27 clips | 23 -> 11 -> 8 | 83.5 -> 87.4 -> 88.3 | 89.1 -> 90.8 -> 90.6 |

In ten videos taken with a phone, the looks that show two marks in one place went from 7.6 to 0.2 %, and the marks listed again
from 13 to 10 with the places that move, for the same 35 things found (by eye, without knowing which was which). It is on with masks
(`one_place=False`: two classes in a place are two objects). With boxes it is off, because two things side by side can share most
of their boxes: with the boxes of those large objects it lost 5 points of recall by frame. `one_place=True` turns it on, and
for small marks it gave as much as with masks.

Turn it off where one thing lies on another and the labels give the place to both, as COCO does with a table and the food on it: only
one of the two stays. With the public EoMT-L of COCO, on 40 clips of that kind made of photos of its validation, of 100 objects in
view 84 are shown by each look alone, 84 with `one_place=False` and 82 with it on [-3.8, -0.8], tables more than anything else; and of 100
that go on, 3.2, 2.4 and 0.4 change their class from a look to the next. The same with things that cross and hide each other: of the arms
and legs of people, 75 of 100 are shown by each look alone, 75 with `one_place=False` and 70 with it on.

**What is shown** is what the frames say together. The score of an object is the mean of its last 8 (`window`), a frame that
missed it counts as 0 (unless it had left, for half a window or more), and it is shown while that reaches `conf_thres`. A dip
no longer hides an object, and a mark that one frame hardly sees and the next ones do not, such as a reflection that slides
over a surface, never shows. On two real models, not trained on video, and one real video of 230 frames at `conf_thres: 0.5`:
with one of large objects, those that went and came back within 10 frames were 24 -> 10; with one of small marks, on a thing
that has none, 6 false objects were 1, and none in `inventory()`, whose score is by all the frames of the object.

A video that is over can be judged by all of it: `track("video.mp4", whole=True)` sees it to its end first, and then each frame
shows what the video has. An object shows from its first frame, with the same number, score and attributes in all of them, and
also where it was hardly found between two frames that are sure of it; what the end of the video says it was not shows in
none (the false objects of that video: 0). On made-up clips with known objects:

| | F1 by frame, each by its own | `window=8` | `whole=True` | flicker, in the same order |
|---|---|---|---|---|
| Small marks, a slow camera | 37.7 | 38.7 | **39.2** | 6.9 / 5.6 / 5.1 |
| Small marks, in to one and to another, 60 frames | 41.5 | 42.4 | **43.3** | 7.6 / 6.6 / 6.2 |
| Small marks, the same in 16 frames | 40.4 | 40.9 | **41.9** | 14.4 / 11.7 / 11.1 |
| Large objects, a slow camera | 83.6 | 82.6 | 83.6 | 2.8 / 2.7 / 1.3 |
| Large objects, in to one and to another, 16 frames | 86.4 | 84.2 | 85.4 | 7.5 / 8.2 / 5.0 |

The F1 of `inventory()`, against listing whatever a frame showed, went from 28-33 to 38-39 % with the small marks and from
79-82 to 83-85 % with the large objects: it lists fewer that are not there (with the small marks, 34-42 % of its rows are
right, for 19-28 %). The price of the window: an object that the model is not sure of is shown some frames late, and with a few
frames a second that is much of what they last (the last row): there, `window=4`, or 1: each frame by its own score.

An attribute is of the object and not of the frame, so `aux` is what all the frames so far say of it (`average=False`: this
frame's alone). Which side of its subject a part is on shows from afar and not in a close-up: past 4x of zoom, 27 % of those
answers of an S were wrong frame by frame, and 7 % this way.

**What an object lies on.** A small mark up close says little of where it is; the large thing it is on was seen from afar. With
a model of each, `on` follows both through the same frames:

```python
for r in marks.track("video.mp4", on=parts, whole=True):    # or marks.tracker(on=parts), live
    r["on"]           # for each object, {"track_id", "class", "name", "aux"} of the part that covers it, or None
```

It is the part that covered the object most, by all the frames so far, with the attributes that the part has by all of its
own; `inventory()` says it too. With a model of small marks and one of the parts they are on, both trained on photos, which
side a mark is on was wrong 9.2 -> 5.3 % of the times in clips that go in to one and to another in 16 frames, and 13.9 ->
6.7 % in the same with 60 frames (as the frames come, without `whole`: 8.6 -> 6.4 and 12.9 -> 7.0). The two models run one
after the other: a frame takes the sum of their times.

**On a screen, live.** A model looks 8 times a second and the picture moves 30: the marks stay behind the thing they are on,
their contours dance, and one that a look misses goes out for a moment. With `steady=True` what is shown goes with the
picture, by its optical flow (OpenCV, on the CPU):

```python
tracker = model.tracker(steady=True)
result = tracker(frame)                                     # the model looks at this frame
result = tracker(frame, look=False)                         # not at this one: what was shown, where it is now
model.track("video.mp4", steady=True, every=4, plot=True)   # the same over a file: one look every 4 frames
```

And with `live=`, no frame waits for the model: it looks so many times a second in a thread of its own, at the frame that is
there then, and every call comes back in a few ms (`result["looked"]`: the frame that the model saw):

```python
tracker = model.tracker(live=8)
for frame in camera:                                        # as many a second as it gives
    show(frame, tracker(frame))
```

The mask (or the box) of an object is mixed with the one it had, carried to this frame, so that a part that only one look
sees does not show, and one that only one look misses stays; a box far from the one it had waits for a second look that says
it too. One that a look misses stays on where it is (`result["carried"]`: the rows that are no find of this frame), unless
the flow is not sure of the way. An object goes on sooner than by the mean of 8 looks, when that of its last 3 is clearly
over `conf_thres` (1.2 of it), and off later, when that of 8 is under 0.8 of it.

Ten videos taken with a phone, a model of small marks (trained on photos) and 8 looks a second; of the marks that are on from
one look to the next, with their place still in the picture:

| | go off | come on | change an attribute | their contour (IoU, carried by the flow) | flashes of 1 or 2 looks |
|---|---|---|---|---|---|
| each look alone | 14.0 % | 13.6 % | 2.0 % | 72.8 % | 31 |
| `tracker()` | 4.6 % | 5.1 % | 0.0 % | 73.6 % | 8 |
| `tracker(steady=True)` | 3.4 % | 4.2 % | 0.2 % | 75.6 % | 3 |

How a mark is mixed matters for what the eye sees. A model that says a small scratch, then the whole dent, then the scratch makes
the mark pulse, though it never goes off. On the same videos with another model of small marks, those whose size changes by 2.5
times or more from a look to the next are 7.0 % when each look stands alone, 5.8 % if a new mask that is not like the old one
stands alone, and 3.4 % mixing them always, as it does; those that go off, 11.3, 5.0 and 3.6 %. In the clips with their truth it
costs 0.2 points of the marks found, and nothing with boxes.

`tracker()` alone shows 17 % fewer marks than the looks do (it waits to be sure), and with `steady` 2 % fewer. It is about what
an eye sees: in clips with their truth, the F1 of the marks is the same, and a mask that comes from several frames overlaps it
0.3 to 2 points less.

With `live=8`, some of those videos played at their own 30 frames a second in 720p, on an RTX 3090 that was also training
another model: a call takes 5 ms (95 % of them under 11, and 16 at most) with the model of small marks, and 12 ms (95 % under
25) with one that shows 12 to 15 large objects. It is the CPU's work: with other programs on 12 of its 32 cores, twice that. The
marks blink no more than with a tracker that waits. A thing that comes into the picture is marked when a look has seen it and
ended, not before.

**What it saw before, as context.** A model of photos looks at each frame anew, and a noise that no eye sees is enough for it
to change its mind. With `context=True` (in `track()` and `tracker()`, with masks or boxes, any checkpoint) the model sees a
frame with the features of the last ones: between its ViT and its queries, the vector of each patch is averaged with the one
that its place had, carried by the optical flow, and one that is no longer alike does not count. Nothing is trained, the model
looks no more times, and it takes 4 ms a frame, or less than 1 where the tracker already follows the picture. On the same ten
videos, at the same number of marks on the screen: from one look to the next, those that go off or come on, 30.8 -> 25.8 % for
the looks alone (a model of large objects, 2.8 -> 2.2 %) and 10.0 -> 8.9 % with `steady=True`, where the second is within the
noise of ten videos; their contour, 69.6 -> 71.3 %. It steadies, it does not find more: in clips with their truth the F1 is
about the same (70.0 and 69.1 %), and the scores come out a bit lower, so that at the same `conf_thres` it shows fewer marks.
It is off by default. With it the model runs in PyTorch.

The same holds away from those models. With the public EoMT-L of COCO, untouched, on 160 clips of 16 frames made of photos of COCO
val2017 (a camera moves over each, and each frame has a noise and a JPEG of its own), at the number of marks that the model alone
shows at 0.3, without -> with the context, and the 95 % interval of the difference:

| the camera moves, a frame | found in only one of two frames in a row | mask AP | contour, frame to frame |
|---|---|---|---|
| 0.5 % of its view | 4.2 -> **2.9 %** [-1.9, -0.9] | 52.0 -> 51.7 | 95.3 -> 95.9 % |
| 2 % | 6.1 -> **5.1 %** [-1.4, -0.6] | 48.9 -> 48.8 | 94.1 -> 94.3 % |
| 5 % | 7.8 -> **7.1 %** [-1.2, -0.2] | 47.0 -> 47.1 | 93.8 -> 94.1 % |

A memory that does not follow the picture costs 1.9 of AP in the first row and steadies nothing in the last. **A tracker does as much
or more**: the mean score of each object over its frames gives 2.8, 3.8 and 5.9 % there, and with the context as well 2.3, 3.7 and
5.5 %, a sure gain in the first row only [-1.0, -0.2]. What the context always adds to it is a steadier contour (+0.3 to +0.6). These
are flat photos: no real video with its truth has been measured.

**What was said of a place stays there.** Close to a thing, a mark fills the frame and nothing around it tells which part it is on,
or which side; from afar it showed. An object already has its class and its attributes by all its frames, but one that is first
found in a close-up has no other. `by_place` names what is of the place more than of the object:

```python
tracker = model.tracker(live=8, by_place=["class", "side"])   # here the class of a mark is the part it lies on
```

Every find writes what it says of them on its place in the picture, by its score and the more the smaller it is there, and that
goes with the picture, by its optical flow. An object is what has been said of its place, whatever object it was said of. In 93
clips of 27 s, each made of a photo (up to a mark, 6 s there, on to another, back), with a model of small marks looking 8 times
a second, of the marks listed in the end:

| wrong | part | side | front or rear | any of them | first found in a close-up |
|---|---|---|---|---|---|
| `tracker()` | 14.4 % | 10.7 % | 8.4 % | 21.9 % | 36.1 % |
| `by_place` | 8.8 % | 8.8 % | 7.4 % | **17.2 %** [-8.4, -1.4] | 32.8 % |

With boxes, 21.9 -> 17.1 %. What is found, shown and numbered is the same, and so is what it does not name: a kind of mark is of
the mark, and its neighbours would only mislead it (named too, it was wrong more often). It takes 0.5 ms a frame. In a clip made of
one photo the picture moves as a flat one does: around a real thing the flow is sure of less, and what it is not sure of counts half
at each frame.

**A close-up, with the photo from before that shows where it is.** A model with cross-view layers (`xview`) reads several photos of one
thing together. With `wide=True` a video gives it that: each frame goes with one from before, taken from farther, that shows this place
and what is around it. The optical flow says which: from a look to the next the picture shifts, turns and zooms, and so where in each
photo kept the present one lies. That photo does not run again: what it left for the others (the keys and values of its cross-view
layers) was kept when it was seen.

```python
tracker = model.tracker(live=8, wide=True, by_place=["class", "side"])
```

The same 93 clips, with a model of small marks that takes several photos. Of 100 marks in view, a look at a time, at 0.5:

| | shown | shown with everything right (place, part, side, end, kind) | near: the same | go off by the next look | change what they say |
|---|---|---|---|---|---|
| each look alone | 76.5 | 51.4 | 47.6 | 3.1 | 11.6 |
| `tracker(steady=True)` | 76.0 | 57.7 | 57.5 | 1.7 | 1.6 |
| and `by_place` | 76.0 | 60.6 | 61.2 | 1.7 | 1.0 |
| and `wide` | 77.5 | **63.2** [+8.5, +15.1] | **64.0** [+11.6, +20.7] | 1.7 [-2.0, -0.9] | **0.8** [-12.6, -9.0] |

(In brackets, the 95 % interval of the difference with the first row.) The marks on nothing stay at 0.3 a look. So it says better what
it finds, and hardly finds more. On an RTX 3090 a look takes 51 ms instead of 50 (both photos anew: 96), and each photo kept 38 MB
of the GPU at 644 px, up to 6 of them for each tracker. It runs in PyTorch, not by the TensorRT engines.

The same with public data, where near is also where it is hard to tell: arms and legs, left or right, made of the keypoints and the
masks of COCO's people. An S trained on 24,000 photos and then, for two epochs, on close-ups (2 to 6 times nearer) with their photo beside;
2,996 close-ups of COCO's validation, at 0.3:

| of 100 limbs | alone | with the photo it comes from | with a photo of something else |
|---|---|---|---|
| found with the right side, of those found | 84.2 | **88.7** [+3.7, +5.4] | 76.9 [-8.6, -6.0] |
| the same, 4.5 to 6 times nearer | 77.8 | **85.4** [+5.7, +9.7] | 66.6 [-14.1, -8.1] |
| found, and limb and side right, of all | 64.6 | **69.3** [+3.9, +5.4] | 58.1 [-7.5, -5.5] |

So it has to be the right photo. In 60 clips of a camera that goes up to a limb (`steady`, `one_place=False`, at 0.5), of 100 limbs in view
those shown with everything right are 62.7 for each look alone, 63.3 for the tracker and **65.1** [+0.8, +4.1] with `wide`; near, 55.2, 57.4
and **60.7** [+3.0, +8.1]. `by_place` did not add to it there: limbs lie side by side and
cross, and what was said of one is close to what was said of the other.

**How fast**: with an L at 644 px, on 720p video and an RTX 3090, 39 ms a frame with a model that finds little and 63 ms with
one of 14 objects a frame, everything included (reading the file apart). `model.compile()` ([TensorRT](#faster-inference))
takes that to 26 and 34 ms: 39 and 29 frames a second. A model that uses its memory (below) runs in PyTorch.

On 57 clips made of held-out photos of one dataset (a camera goes in to one part, on to another and back out, so that nearly
everything leaves the frame and returns; masks, one seed each), of the objects that came back, those with the identity they
had:

| | by overlap with where it was | by the query that finds it | `track()` |
|---|---|---|---|
| L, trained on photos | 9 % | 86 % | **94 %** |
| S, trained on photos | 10 % | 51 % | **81 %** |
| S, trained on video | 10 % | 44 % | **90 %** |

**From another side**, in real photos: with an L trained on photos, over several photos of a subject as if they were the frames
of a video (small marks), of the objects seen again in another photo 95 % were known as the same one, and 1 % of the new ones
were taken for one already seen (against an approximate reference). Not measured: telling apart two marks of a kind on the
same part.

[`examples/track.py`](https://github.com/imagra93/attr-eomt/blob/main/examples/track.py)
is a tracker from outside (ByteTrack) on the same results.

### Training on video

```python
model.train("run.yaml", mode="video", epochs=4, batch=2, video={"frames": 5})   # the same photos; batch counts clips
```

**New: it flickers less, and the gain depends on the model.** A model of photos predicts each frame on its own, so an object
near the threshold comes and goes. A model for video starts each query from what it was at the end of the frame before
(`propagate`, as [VidEoMT](https://github.com/tue-mps/videomt)). On clips that move as a video of 30 frames a second does, the
objects found in one of two frames in a row and not in the other went from 5.8 to 3.7 % with S; with L, which flickers half as
much to begin with, from 2.7 to 2.4 %, with the same F1 (one short training each; the L with `memory: all`).

**`track()` uses that memory only with `window=1`**, where each frame is shown by its own score. A frame that remembers says
again what the one before said, so their mean says less than the mean of frames that looked on their own. The same L without
its memory, in clips of 60 frames: F1 84.1 -> 85.2 % with `window=8` and 85.3 -> 86.7 with `whole=True`; a model of small marks,
58.8 -> 61.5 and 61.8 -> 64.4 (right at an IoU of 0.2). With S there was no difference (69.5 and 69.5, 70.9 and 71.2).
`memory=True` or `False` says it outright. Without it the video also runs by the TensorRT engines.

Only the queries that held an object remember it (`memory: found`): the others look at the frame as at a photo, and find what
comes in. When every query remembers (`memory: all`, as VidEoMT), of the objects that enter a clip S found half as many in
their first frame (11 against 21 %), and was no better at anything else.

That memory is one linear layer which starts at 0, so a model trained on photos predicts the same until it learns to use it.
The training keeps the checkpoint's architecture, loss weights, attribute heads and `inference` settings, and the first frame
of each clip is a photo as before, so that the model goes on predicting photos. In a run config: `train: {mode: video,
init_weights: ...}` and, for the clips, a `video` section.

**Only the memory** (`trainable: memory`) trains that layer, 1 million weights of an L's 348, and leaves the rest of the
checkpoint as it was: a photo alone gives its result, to the bit. For a model that serves photos too. With S (4 epochs, half
the time) the flicker went 5.3 -> 3.3 % with a slow camera, as with the whole model (3.7), and F1 68.7 -> 69.3 % (69.9); in
clips of 60 frames, 8.3 -> 6.0 % and F1 70.9 -> 69.8. With a model of small marks it was worse than no memory: it also
carried on what was not there, and F1 fell by 2 to 6 points. `trainable` also takes groups or prefixes of parameters with a
multiplier of `lr0`, as `multiview` does.

A clip takes the memory of as many photos as it has frames: for L at 644 px, one of 5 frames does not fit in 24 GB, and with
`recompute_masks: true` it takes 14 GB. Longer clips fit in parts: `frames: 20, chunk: 5` trains 5 frames at a time, and the
memory and the query of each object go on from one part to the next (the gradient does not). Give them slower paces (`pan`,
`zoom`, `rotate`: they are per frame). With S, on the same number of frames, 20 were no better than 5 (F1 68.7 and 69.9 %
with a slow camera, 70.1 and 71.1 in clips of 60 frames).

### Video out of photos

Annotated video is scarce, so the clips to train on are made of annotated photos (`eomt.data.clips`): each is one photo seen
by a camera that moves. The masks, boxes and identities of every frame are exact, because the motion is ours.

| `video` | default | what it teaches | seen in |
|---|---|---|---|
| `frames` | 5 | the frames of a clip | [MOTR](https://arxiv.org/abs/2105.03247) |
| `pan`, `zoom`, `rotate` | 0.15, 1.15, 5° | the same object elsewhere; objects that enter, leave and are cut | [CenterTrack](https://arxiv.org/abs/2004.01177), [CTVIS](https://arxiv.org/abs/2307.12616), [MASA](https://arxiv.org/abs/2406.04221) |
| `paste_prob`, `paste_max` | 0.3, 2 | objects of another photo that move their own way and cross | [CTVIS](https://arxiv.org/abs/2307.12616) |
| `occlude_prob` | 0.3 | an object hidden for a moment is the same one after | |
| `light`, `motion_blur_prob` | 0.08, 0.2 | changes of light, a fast camera | [MASA](https://arxiv.org/abs/2406.04221) |
| `closeup_prob`, `closeup_zoom` | 0, 8 | instead of all that, a camera that inspects: from the whole photo in to one object, on to another and back | |
| `query_drop` | 0.1 | to keep looking for new objects: some queries forget the frame before | [MOTR](https://arxiv.org/abs/2105.03247) |

The photo's own augmentation (`aug`: scale, crop, flips, colours) is drawn once for the clip, the same in all its frames.
What a photo cannot show is an object that turns, bends or changes: that takes real video.

**If your videos go up to things, try `closeup_prob: 0.4`.** With S, in 150 zooms from a whole held-out photo in to one part,
the parts found were 34 -> 44 % at 10x and 62 -> 66 % at 6x, and the attribute that says front or back was wrong 20 -> 11 %
at 10x; which side a part is on did not clearly change, nor did the mAP of the photos (32.9 -> 33.1). It is off by default
because the rest did not gain: the objects that flicker in the ordinary clips, 3.7 -> 3.9 % (one training each).

Each validation scores the model on fixed clips of `val_clips` (200) of the validation photos, with the memory and
(`..._alone`) with each frame on its own, who is who by the query: `clips/idf1` (objects found, with the right identity: what `best.pt` is the best
of), `clips/f1`, `clips/kept` (identities kept), `clips/new` (objects found in the frame they enter) and `clips/flicker`
(objects found in one of two frames in a row and not in the other, the lower the better). The mAP of the photos is there
too. They are made-up clips: a guide between models, not the result on real video.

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

## Faster inference

**`torch.compile`** needs nothing else installed.

```python
m.compile("torch")     # the blocks through torch.compile; one photo and batches of 2-8 warmed up
```

About 15 % less time per photo for EoMT-L and 25 % for EoMT-S (batches of 8 at 644 px, bf16, RTX 3090), in the precision
of before and with nothing to install. The compilation takes from 10 seconds to a minute, at the call and again in each
process, so it is for a service or a large folder. TensorRT, next, gains more.

**TensorRT** is the fastest, with `pip install "attr-eomt[tensorrt]"` (its 2.N goes with torch 2.N).

```python
m = EoMT("best.pt")
m.compile()                                  # one photo and batches of 2-8, at the trained size
m.predict("folder/")                         # the same calls; the network passes run in TensorRT
m.compile(tiles=True, max_image_side=2048)   # + tiled inference, on photos up to that side
m.compile(sets=True)                         # + sets of 2 to max_views photos (multi-view)
m.uncompile()                                # back to PyTorch
```

<details>
<summary><b>How the engines are built, checked, cached and configured</b></summary>

`compile` builds float16 engines for the passes a use makes (a 2.0x faster forward for EoMT-L at 644 px on an
RTX 5090, 1.5x for a set of 4 photos), checks each against PyTorch on a seeded probe and refuses one whose class
logits, masks or other outputs (attribute heads, quality, embeddings) stray or are not finite (the masks too: the
pixel-detail branch only feeds them; limits `max_gap` / `max_mask_gap`), and swaps the model's forward for a
dispatcher: a pass an engine takes runs there, any other runs in PyTorch as before,
with a warning the first time. Every module of the model goes in one engine, the pixel-detail branch and the
cross-view sublayers included; sets take a trunk and a head engine (with rectangular inputs, a trunk engine per shape, and
the rest of the pass runs in PyTorch). Engines are kept on disk, one file per engine about the size of the float16 weights
(under `cache_dir`, `$EOMT_TENSORRT_CACHE` or `~/.cache/attr-eomt/tensorrt`, a folder per GPU model and TensorRT
version, so machines sharing it never load each other's): compiling the same model again loads them in seconds instead
of a minute or so per engine. On the GPU each engine holds its own
float16 weights beside the PyTorch model's and takes its working memory from PyTorch's allocator at each call, so the
engines share it: EoMT-L at 644 px with the one-photo and batch engines takes about 2.9 GB on an RTX 5090, against 1.5
GB in PyTorch alone (a multiview model with its set engines too, about 3.8 GB).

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

Checked on an RTX 5090 with torch 2.11, 2.12 and 2.14, each with its torch-tensorrt (TensorRT 10.15, 10.16 and 11.1;
with 2.11 the engines take about twice the GPU memory), and torch 2.15 + torch-tensorrt 2.15 with TensorRT 11.5.
torch-tensorrt 2.15 installs TensorRT 11.4, which can build wrong engines of a model with the pixel-detail branch, so
`compile` does not use it: the model runs in PyTorch, with a warning saying so. Put TensorRT 11.5 in its place:
`pip install "tensorrt-cu13==11.5.0.63"` (pip warns that torch-tensorrt 2.15 asks for 11.4; the engines are right and
as fast), or in a uv project `[tool.uv] override-dependencies = ["tensorrt-cu13==11.5.0.63",
"tensorrt-cu13-bindings==11.5.0.63", "tensorrt-cu13-libs==11.5.0.63"]`. attr-eomt cannot pin it for you: each
torch-tensorrt pins its own TensorRT, and a requirement outside that range makes pip fail or go back to an old torch.
Pin torch-tensorrt to your torch's minor version (`"torch-tensorrt==2.14.*"` with torch 2.14), or pip may move torch to
reach the newest.

</details>

## Checkpoints

A checkpoint is a self-describing `torch.save` dict: the weights plus everything needed to rebuild and run the model
(size, classes, attribute heads, input size and preprocessing, link calibration, inference settings, the run). It loads
with `weights_only=True`, so loading one never runs code. Checkpoints of earlier versions are upgraded on load
(`eomt.migrate_checkpoint`). The other way round it does not work: 3.2.0 and earlier stop at a checkpoint of 3.3.0
(`unknown loss_weights keys`), so upgrade first where the model is served. `scripts/info.py <ckpt>` prints one.

## Command line

| script | does |
|--------|------|
| `scripts/train.py` | train from a run config (`--set SECTION.KEY=VALUE` for any setting) |
| `scripts/val.py` | validate (`--augment`, `--tiles`, `--flip`, `--score`, `--multiview`, `--run`, `--sets-file`) |
| `scripts/predict.py` | predict and render images (`--subject`, `--tiles`, `--batch`, `--score`) |
| `scripts/match.py` | link the instances of a subject's photos (`--each-subdir`, `--score`) |
| `scripts/export.py` | a bf16 copy of a checkpoint |
| `scripts/average.py` | the average of several checkpoints' weights (`WEIGHTS:SHARE`, `--calibrate`, `--alone`) |
| `scripts/info.py` | a checkpoint's metadata |
| `scripts/bench.py` | time and GPU memory of training and inference by photos per batch or set (`step`, `infer`, `views`) |
| `scripts/tensorrt_check.py` | a checkpoint's TensorRT engines on your photos: the same outputs as PyTorch, and how much faster |
| `scripts/push_to_hub.py` | upload a checkpoint to the Hugging Face Hub, for `EoMT.from_pretrained` |

---

## Roadmap

- Pretrained COCO weights on the Hugging Face Hub (`EoMT.from_pretrained` is in place), a runnable sample dataset, and a
  public multi-photo dataset for `multiview` and matching.
- ONNX export.

## License

Apache-2.0. It builds on [EoMT](https://github.com/tue-mps/eomt) (MIT), on Hugging Face's implementation of it and on
DINOv2 with registers (both Apache-2.0), credited in [NOTICE](https://github.com/imagra93/attr-eomt/blob/main/NOTICE). The
COCO weights that a new model starts from are EoMT's (MIT).
