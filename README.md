<div align="center">

<img src="https://raw.githubusercontent.com/imagra93/attr-eomt/main/docs/assets/00-hero-banner.png" alt="attr-eomt — one DINOv2 encoder predicts instances plus independent per-instance attribute heads in a single pass, contrasted with flat combinatorial labels and a detector-plus-second-model pipeline" width="100%">

<p>
  <a href="https://pypi.org/project/attr-eomt/"><img src="https://img.shields.io/pypi/v/attr-eomt.svg?color=4ec9b0" alt="PyPI version"></a>
  <a href="https://pypi.org/project/attr-eomt/"><img src="https://img.shields.io/pypi/pyversions/attr-eomt.svg" alt="Python versions"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License"></a>
  <a href="https://imagra93.github.io/attr-eomt"><img src="https://img.shields.io/badge/docs-annotated%20explainer-e2b341.svg" alt="Annotated explainer"></a>
</p>

**One query embedding, many independent labels.**

📖 **[Read the annotated explainer →](https://imagra93.github.io/attr-eomt)**

</div>

---

## What it is

**attr-eomt** is a standalone **EoMT** (Encoder-only Mask Transformer, CVPR 2025) for instance segmentation and
object detection on a DINOv2 backbone, built around three things:

1. **Instances with attributes.** Every detected instance gets its class and any number of **independent attributes** —
   categorical (classify) or real-valued (regress) — read off the same per-query embedding the detector computes. No
   second model, no crops, no combinatorial label space.
2. **Several photos of one subject, predicted together** (if you have them labelled): cross-view attention lets each
   photo's queries and features take what the other photos show, so an instance that is tiny or ambiguous in one photo
   is found and classified with the help of another.
3. **Instance matching across photos** (if you have it labelled): a set matcher decides, in the context of all the
   instances of the photos, which ones are the same; `match()` turns a folder of photos into one identity per
   instance.

It is a clean-room, Apache-2.0 reimplementation: the weights you train are yours to release.

```python
from eomt import EoMT

model = EoMT("l")                                  # a new large model (DINOv2 backbone)
model.train(data="run.yaml")                       # the run config: data, attribute heads, settings
model = EoMT("runs/train/my-run")                  # a trained run: everything is read from its checkpoint
model.val()                                        # on its own validation data
results = model.predict("images/", plot=True)      # masks, boxes, classes and attributes per instance
identities = model.match("photos/subject_42/")     # one identity per physical instance across the photos
```

---

## Install

```bash
pip install attr-eomt                  # from PyPI
pip install -e ".[dev]"                # from source (editable; [dev] adds pytest)
pip install "attr-eomt[track]"         # + OpenCV and supervision, for examples/track.py
pip install "attr-eomt[tensorrt]"      # + torch-tensorrt, for EoMT.compile (its 2.N goes with torch 2.N)
```

Python 3.10+, PyTorch 2.6+. Training and inference run in bf16 on GPUs that support it.

---

## Architecture

EoMT is a **DINOv2-with-registers ViT** whose last four transformer blocks also process a fixed set of **learnable
queries** (the Mask2Former idea): each query latches onto one object instance, and after the encoder every query emits
one vector, the **per-query embedding** `[B, Q, hidden]`. A class head and a mask head (or a box head for the
`detect` family) turn it into predictions. It is **NMS-free**, so two overlapping objects stay two queries — which is
what keeps attributes attached to the right instance.

The attribute heads tap the **same embedding**: each is a small MLP, trained on the queries the detector's Hungarian
matcher assigned to an instance. The optional set matcher reads it too, and the optional cross-view sublayers let the
queries and features of several photos of one subject attend to each other's tokens.

| size | backbone        | hidden | layers | queries | params |
|------|-----------------|--------|--------|---------|--------|
| `s`  | DINOv2-small    | 384    | 12     | 100     | 24 M   |
| `b`  | DINOv2-base     | 768    | 12     | 200     | 94 M   |
| `l`  | DINOv2-large    | 1024   | 24     | 200     | 317 M  |

The default input is 644 px (patch-14 aligned, so DINOv2's weights load 1:1). Two families: `instance` (masks, the
default) and `detect` (boxes only, a DETR-style box head).

What differs from the reference EoMT, all on by default and measured on real data:

- **Small objects stay visible.** Masked attention max-pools the mask logits onto the patch grid (a query whose mask
  touches no patch attends to all of them, as in Mask2Former), matching scores every query on every cell of the mask
  grid, and dice is computed on every GT pixel — so instances of a few pixels are matched and supervised.
- **A multi-scale pyramid** (ViTDet-style FPN) that the queries cross-attend to.
- **Scores that rank masks by quality**: IoU-aware class targets and a mask-quality head (Mask Scoring R-CNN).
- **A pixel-detail branch** (3.2.0): a small CNN on the pixels, at stride 2 and 4, that every mask prediction reads
  and that also feeds the pyramid's fine level; a last mask step at 8x the patch grid (368 px masks at 644 px input);
  and in every query block a deformable cross-attention (Deformable DETR) into its features, around where the query
  looks. It is for small and thin objects. New trainings get it (`model.detail_width: 0` leaves it out); a warm start
  from a checkpoint without it adds it at zero output, and checkpoints from before it load without it.

---
## Factorizing the label space

This is the contribution. Conventional detectors fold every distinction into one flat
label space: an object's `type × viewpoint × occlusion × …` becomes a Cartesian product of
leaf classes that explodes combinatorially, starves each leaf of examples, and multiplies
the Hungarian matcher's targets. **attr-eomt factorizes instead** — a small, general primary
head plus independent attribute heads that **add, not multiply**.

Because the heads are independent, the primary taxonomy stays compact and every class keeps
its full sample count; attributes ride along for near-zero compute; and the model composes
`attribute × class` combinations that **never appear in the training data** — combinations a
flat label space cannot even represent.

### Example: clothing with per-instance attributes

One model segments each garment (primary classes like `vest_dress` / `short_sleeve_top`
/ `long_sleeve_dress` / `skirt` / `trousers` …) and, for **every** detection, reads off
four **independent** attribute heads — `scale` (`small` / `modest` / `large`),
`occlusion` (`no` / `slight` / `medium`), `zoom_in` (`no` / `medium` / `large`) and
`viewpoint` (`frontal` / `side` / `back`). The renderer prints the primary class + score
on the first row and each attribute + its confidence on the rows beneath it.

![Two people in dresses; each instance labelled with its garment class plus scale, occlusion, zoom and viewpoint attributes](https://raw.githubusercontent.com/imagra93/attr-eomt/main/docs/examples/sample.jpg)

The four attributes are *orthogonal* to the garment class — they vary independently —
which is exactly the case that's awkward to fold into the primary class space. The same
pattern fits any "class **plus** per-instance sub-labels" task: **retail shelves →
product + facing**, **documents → element + role**, **cells → type + health**.

> Trained on the public **[DeepFashion2](https://github.com/switchablenorms/DeepFashion2)**
> dataset (13 garment classes + 4 attribute heads) and rendered with the package's own
> renderer ([`eomt.visualize.draw_instances`](eomt/visualize.py)).

---

## Data

A COCO instance-segmentation (or detection) JSON. Everything the model needs is read from it: the classes from
`categories`, the attribute heads from two additions.

**1. A top-level `attributes` list**, one entry per attribute, with its categories, or `"type": "regression"`:

```jsonc
"attributes": [
  {"name": "scale", "categories": [{"id": 1, "name": "small"}, {"id": 2, "name": "modest"}, {"id": 3, "name": "large"}]},
  {"name": "price", "type": "regression", "unit": "EUR"}
]
```

**2. A per-annotation `attributes` map**, `{attribute: value}`:

```jsonc
{"id": 1, "image_id": 42, "category_id": 1, "segmentation": [...], "bbox": [...], "attributes": {"scale": 3, "price": 812.5}}
```

Raw ids are remapped to `0..n-1` per attribute. A **missing or unknown value is ignored** by that attribute's loss, never
trained as class 0, so a partly tagged dataset is fine; a JSON without `attributes` is plain instance segmentation.
The attributes can also live beside a plain COCO file: an `attributes.yaml` schema in the dataset root plus
`attributes/<split>.json` values keyed by annotation id. [`sample_data/`](sample_data/) holds a tiny example.

**Photos of one subject** (for `multiview`) add to the same file:

| key | meaning |
|-----|---------|
| image `subject_id` | photos with the same id show the same subject; photos without one take no part in the sets |
| annotation `instance_id` | the same physical instance in every photo of the subject that shows it (a number or a string); the set matcher learns these links |
| image `supervision` | `full` (default): every instance is annotated. `positives`: only some are, so nothing unannotated is taught as background. `none`: the photo is only input for the others |
| annotation `iscrowd: 1` | a region left out of the loss: detections there are neither right nor wrong |

`eomt.data.subjects_from_file_names` sets `subject_id` from file names that start with the subject (`<subject>_...`).

---

## The run config

**The dataset holds the data; one YAML holds the run.** Its sections are the settings of `train()`, each with the
reference recipe as its default, so a run config only says what differs. Start from the commented template
[`sample_data/run.yaml`](sample_data/run.yaml):

```yaml
path: datasets/garments                  # data: paths relative to this file
train_images: images/train
train_json: annotations/train.json
val_images: images/val
val_json: annotations/val.json

attributes:                              # which attributes get a head, and how each learns
  scale:
  side: {flip_aware: {left: right}}      # swapped when the augmentation mirrors the photo
  price: {log: true, range: [0, 20000], applies_to: [sofa]}

train: {epochs: 12, batch: 4, imgsz: 644}
aug: {min_scale: 0.4, max_scale: 1.6}
inference: {conf_thres: 0.3}             # saved with the model: the defaults of predict() / match() (also `score`; `auto`: below)
```

| section | what it holds (`eomt.engine.train`) |
|---------|--------------------------------------|
| `train` | the keywords of `train()`: `epochs`, `batch` (per GPU), `nominal_batch` (16: the rest is accumulated), `imgsz`, `rect` (the photo's own shape or a padded square, [below](#training-recipe)), `workers`, `seed`, `init_weights`, `project` / `name`, `stop_after_epochs`, `save_epochs` (also keep these epochs' weights, `weights/epoch<N>.pt`) |
| `model` | the architecture and loss weights of a new model (`ModelConfig`): `fpn_scales`, `num_upscale_blocks`, the pixel-detail branch (`detail_width`, 128; `0` = off; `detail_fine`, `detail_upscale`, `detail_deform`), `iou_aware_cls`, `quality_weight`, `class_scale` (a heavier class loss: 4 helped with 1-2 instances per photo), the attribute heads' shape |
| `optim` | `OptimConfig`: `lr0`, `llrd`, `warmup_steps`, `poly_power`, `clip_norm`, `ema_decay`, `mask_anneal`, `mask_anneal_span`, `freeze_blocks` |
| `aux` | how the attribute heads train (`AuxConfig`): `w`, `per_head`, `class_weights`, `iou_gate`, `class_gate` |
| `aug` | the augmentation (`AugConfig`); for small objects, close-ups centred on them: `zoom_prob: 0.3`, `zoom_scale: [2.0, 3.5]`, `zoom_small_px: 32` (off by default) |
| `val` | `ValConfig`: `interval` (1: every epoch), `imgsz`, `group_by` (metrics per value of an image field), `best_key` (what `best.pt` is the best of: `segm/mAP`, `photo/f1`, `subject/f1`, ...) |
| `multiview` | a post-training on photos of one subject (`MultiviewConfig`, below) |
| `attributes`, `inference` | the heads and how each learns; the predict defaults saved in the checkpoint |

Arguments beat the file: a keyword of `EoMT.train()` replaces a `train` value, and a section given as a mapping is merged
over the YAML's key by key (`model.train(data="run.yaml", optim={"lr0": 5e-5})`). An unknown key stops the run before it
starts, and `check_train(data, model=...)` (`--check`) checks a run in seconds without training it: the config, the
keywords and the files it reads. The resolved run is written to `args.yaml` in the run folder and into every checkpoint.

```bash
python scripts/train.py --data run.yaml --size l --device 0,1                    # the run as its YAML says, two GPUs
python scripts/train.py --data run.yaml --epochs 1 --set optim.lr0=5e-5          # any setting: --set SECTION.KEY=VALUE
python scripts/train.py --data run.yaml --weights best.pt --set optim.mask_anneal=false   # warm start
python scripts/train.py --data run.yaml --resume runs/train/my-run                # continue a run exactly
python scripts/train.py --data run.yaml --weights best.pt --check                 # check the run, no training
```

---

## Attributes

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
also `aux_logmae` and `aux_ratio`, the median of prediction / GT).

---

## Several photos of one subject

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
train: {init_weights: runs/train/my-run/weights/best.pt, epochs: 4, batch: 1}   # batch counts sets of photos
val: {interval: 1}
multiview:
  xview: true
  matching: true
  gate: [class]                       # links only between instances of the same class (and listed attributes)
  trainable: new                      # only the added modules; "query_blocks" also trains the query blocks, slower
  sets: {max_views: 4, sizes: {2: 0.2, 3: 0.2, 4: 0.6}, p_single: 0.3, p_shared: 0.5, p_hard: 0.25}
```

Every photo of a subject is the anchor of one set per epoch, with companions from the same subject (`p_shared` of the
sets first take those that show one of its linked instances). The horizontal flip is drawn once per set, so left and
right never mix within a subject. `p_hard` makes the anchor hard to read alone (shrunk, degraded, a close-up or
occluded) while its companions stay as they are, so the evidence has to come from them. `trainable` also takes
`{group or parameter-name prefix: LR multiplier}` (groups `xview`, `matcher`, `lora`, `query_blocks`, `heads`; e.g.
`{xview: 1.0, aux_heads.price: 0.0}`). The detail branch's deformable attention trains with `query_blocks` and its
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

**Validation** scores fixed sets of the validation photos of each subject, unaugmented and placed exactly as inference
places them: `sets/segm/mAP_{alone,set}` (each photo predicted alone and with its set; `_linked_` restricted to the
instances another photo shows, where the others can help), the attributes alone and with the set, what each photo and
each whole set has (`sets/{photo,subject}/{f1,precision,recall,conf}_{alone,set}`: `photo/f1`, below), and the links:
`sets/match/{f1,precision,recall,thres}` (what inference links with: the set matcher, else the embedding),
`sets/reid/*` (the baseline: re-identification of the photos predicted alone), `_gated` within the gate,
`*_oracle/*` (the same links between the annotated instances themselves: linking with perfect detection),
`match/f1_stored` at the threshold stored before the validation, and `*/cluster_f1` (B-cubed F1 of the identities over
each whole subject). The best threshold is stored in the checkpoint: inference links with it. `val.final_epochs`
validates every epoch at the end of a run validated every `interval` epochs.

```python
EoMT("runs/train/mv").val(multiview=True)                                  # the run's own validation, standalone
EoMT("other.pt").val(multiview=True, run="runs/train/mv",                  # another model, scored as that run did,
                     sets_file="runs/train/mv/val_sets.json")              # on the same fixed sets
```

**Inference.** `predict(source, subject=True)` predicts the photos of each subject together (`source` holds one
subject's photos, or a subfolder per subject), `max_views` at a time. `match(folder)` links the detections of every
photo of a subject — any number of photos — into identities, with the stored threshold and gate:

```python
out = EoMT("runs/train/mv").match("photos/subject_42/", groups=[[0, 3, 4], [1, 2]])   # groups: optional
out["images"][0]["identity_ids"]         # an identity per detection of photo 0
out["identities"][0]["attributes"]       # the identity's attributes, voted over its photos (regression: fused)
```

The set matcher matches the photos predicted together as one set, and any other two photos as a pair. A model
without one links by the per-query embedding (re-identification, nothing trained for it), at 0.7 within the same class
unless it was calibrated.

Groups may share photos: a photo in several groups is predicted in the first and shown to the others in the rest.
`fill=True` tops the default last group up with the photos before it (5 photos at 4 a time: two groups of 4, not
4 + 1), and `similar_groups` groups the photos by what they show, so that metadata saying where a photo was taken is
not needed. It compares one or several descriptions of each photo, averaged with weights: e.g. how much of each class
a first model finds in it, and its appearance, the mean final patch token over the photo (the letterbox padding left
out) that every forward returns (`photo_embed`). Two close-ups of one part stay together even when the first model
reads one of them on the wrong side:

```python
import torch
from eomt import EoMT
from eomt.config import INFERENCE_DEFAULTS
from eomt.engine import predict_batch, predict_subject, similar_groups

model = EoMT("runs/train/mv").model
kw = {k: model.inference.get(k, d) for k, d in INFERENCE_DEFAULTS.items()}   # the checkpoint's thresholds, as
kw.update(device="cuda", imgsz=model.image_size)                             # EoMT.predict / match use them
looks = torch.stack([r["photo_embed"] for r in predict_batch(model, photos, photo_embed=True, **kw)])
# class_areas: (n_photos, n_classes), e.g. how much of each class a first model finds in each photo
groups = similar_groups([class_areas, looks], max_views=4, weights=[1, 1], center=[False, True])  # every group full
out = predict_subject(model, photos, groups=groups, identities=True, **kw)
```

`predict_set` / `predict_subject` / `predict_batch` also take photos already preprocessed (`prepared`: one
`(chw, meta)` per photo from `preprocess_numpy` or `preprocess_torch`, e.g. on the GPU) and return the masks at a
given size per photo (`sizes`). The model may be a wrapper of the network that passes `set_ids` on.

---

## Training recipe

`train()` follows the reference EoMT recipe, checked numerically against the official code: AdamW at `lr0=1e-4` with
layer-wise LR decay `0.8` (the top ViT block at the full LR: the last blocks process the queries), a two-stage warmup
(the head first, the ViT held at 0) and polynomial decay to 0, masked attention annealed block by block so the last
sixth of training is mask-free, and an EMA of the weights. `epochs=12` is the official COCO instance recipe.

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

The EMA's memory grows with the run (`ema_decay` is ramped over `ema_tau` steps), so the log states what it averages at
the end, and how much of it the masked-attention steps weigh: with the defaults, about `exp(-T / 60,000)` for a run of
`T` optimizer steps, over half below ~40,000. When that share is large, `optim.mask_anneal_span` (default `[1/6, 5/6]` of training, split evenly between the query blocks) can end
the annealing earlier, e.g. `[0.1667, 0.6667]`, or a lower `ema_decay` can shorten the memory.

**Input shape** (`rect`): a new instance model takes each photo in its own shape, `imgsz` along its long side and 9/16, 3/4
or 1 of it along the other, not in a padded square: 30 % fewer patches with 4:3 and 16:9 photos, 30 % less time per step,
and the same mAP or slightly better in our runs. The checkpoint keeps it, so its model is validated and predicts so too. A
checkpoint trained on squares (every one before 3.3) keeps them, and a training that starts from it as well, unless
`rect: true`. A multi-view post-training takes its checkpoint's shapes too: each photo of a set goes through the network
in its own, and reads the others in the cross-view attention.

A **short fine-tune** wants its own recipe: a lower `optim.lr0`, a shorter `optim.warmup_steps`, a lower
`optim.ema_decay`, and `optim.mask_anneal: false` for a model deployed mask-free.

**The average of a fine-tune and its start**: a model fine-tuned on other data, or on sets of photos, forgets some of what
its start knew. The average of the two models' weights can keep most of both, at the cost of running one
([WiSE-FT](https://arxiv.org/abs/2109.01903)); several trainings from one start average as well
([model soups](https://arxiv.org/abs/2203.05482)). Compare a few shares on validation data of each kind:

```bash
python scripts/average.py mixed.pt runs/fine:0.5 runs/post:0.5 --calibrate   # --calibrate: fit its thresholds again
python scripts/average.py mixed.pt runs/post:0.5 runs/new:0.5 --alone        # for photos predicted one by one
```

What only the last model has stays in the average: attribute heads, the multi-view parts of a
post-training. `--alone` leaves the multi-view parts out: a post-training on sets then averages with any model of its
start, in any order.

**Frozen blocks**: on a ViT-L, the patch embedding and the first 8 ViT blocks stay frozen by default
(`optim.freeze_blocks`, `0` trains them all): +9-18 % steps/s and 2.8 GiB less, with the same or a slightly better mAP
in our runs. 12 blocks lost 0.007 mAP on one dataset. S / B models train every block (not measured there). A resumed run
keeps what it started with.

**Several GPUs**: `device="0,1"` trains with one process per GPU; `batch` is per GPU and `nominal_batch` stays the global
batch, so the optimizer steps are those of one GPU. Write the training call under `if __name__ == "__main__":` (the
processes are spawned).

---

## Inference

```python
m = EoMT("runs/train/my-run")
for r in m.predict("folder/", batch=16, stream=True):     # a generator: a large folder is never held in memory
    r["boxes"], r["scores"], r["classes"], r["masks"], r.get("aux"), r.get("aux_values")
m.predict("big_photo.jpg", tiles=True)                     # native-resolution tiles + the whole image, merged
m.predict("photo.jpg", augment={"flip": True})             # test-time augmentation (flip-aware heads swapped back)
m.save("best_bf16.pt", dtype="bf16")                       # half the file, the same scores
```

`conf_thres`, `max_det`, `mask_thresh` and `score` default to the checkpoint's `inference` settings. Masks come back
at the photo's resolution; the network runs in bf16 on a GPU (`amp=False`: fp32). What the library reports goes to the
standard `eomt` logger (stdout): `logging.getLogger("eomt").setLevel(logging.WARNING)` silences it.

`score` names the number `conf_thres` cuts and the detections are ranked by:

| `score` | what it is |
|---|---|
| `quality` (default) | the class probability times the mask score (the predicted mask IoU; without the quality head, the mask's mean probability): the better masks first, which is what COCO mAP rewards |
| `class` | the class probability alone |
| `presence` | how likely the object is there, however good its mask: for a model trained with the mask IoU in its class target (`iou_aware_cls`, the default) the class probability with the predicted IoU taken back out, `2p / (1 + q)`; for a model trained without it (or with `mal_gamma`, or without the quality head), the class probability |

```python
m.predict("photo.jpg", score="presence", conf_thres=0.5)   # is the object there? (a threshold of its own)
```

`presence` suits a yes / no decision (does the photo show one at all?), where a true object with a rough mask should
not lose to a false one with a neat mask. A threshold tuned for one score does not carry over to another. A run config
saves it with the model (`inference: {score: presence, conf_thres: 0.5}`), and a multi-view post-training trains and
calibrates its links on the detections those settings keep. The mAP ranks by `quality` (`val(score=...)`: by another).

Every validation counts that decision too: `photo/{f1,precision,recall}` is how well the different labels of each photo
(the class and the categorical attributes of its instances) are found, whatever their masks, at the `presence` threshold
of the best F1, `photo/conf`. `val: {best_key: photo/f1}` keeps the best epoch by it, and
`inference: {score: presence, conf_thres: auto}` saves that threshold with the weights of each epoch, so that `predict()`
uses it (`subject/conf` when `best_key` is `subject/f1`): the best one depends on the model and its loss, from 0.65 to 0.86
for five models of the same objects.
When the validation photos say their subject (`subject_id`), `subject/{f1,precision,recall,conf}` is the same of each
subject with its photos predicted one by one: every label once, at the score of the photo that shows it best. It is the
number for an application that lists what a subject has (`best_key: subject/f1`).

### `torch.compile`

```python
m.compile("torch")                       # the blocks through torch.compile; one photo and batches of 2-8 warmed up
```

About 15 % less time per photo for EoMT-L and 25 % for EoMT-S (batches of 8 at 644 px, bf16, RTX 3090), in the precision
of before and with nothing to install. The compilation takes from 10 seconds to a minute, at the call and again in each
process, so it is for a service or a large folder. TensorRT, next, gains more.

### TensorRT

```python
m = EoMT("best.pt")
m.compile()                              # engines for one photo and batches of 2-8 at the trained size
m.predict("folder/")                     # the same calls; the network passes run in TensorRT
m.compile(tiles=True, max_image_side=2048)   # + the passes tiled inference makes on photos up to that side
m.compile(sets=True)                     # a multiview model: sets of 2 to max_views photos (trunk + head engines; with
                                         # rectangular inputs, a trunk engine per shape and the rest of the pass in PyTorch)
m.uncompile()                            # back to PyTorch
```

`compile` builds float16 engines for the passes a use makes (a 2.0x faster forward for EoMT-L at 644 px on an
RTX 5090, 1.5x for a set of 4 photos), checks each against PyTorch on a seeded probe and refuses one whose class
logits, masks or other outputs (attribute heads, quality, embeddings) stray or are not finite (the masks too: the
pixel-detail branch only feeds them; limits `max_gap` / `max_mask_gap`), and swaps the model's forward for a
dispatcher: a pass an engine takes runs there, any other runs in PyTorch as before,
with a warning the first time. Every module of the model goes in one engine, the pixel-detail branch and the
cross-view sublayers included. Engines are kept on disk, one file per engine about the size of the float16 weights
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
EOMT_TENSORRT=1                                          # every checkpoint EoMT(...) loads: compile()'s defaults
EOMT_TENSORRT="batch=1,tiles=on,max_image_side=2048"     # compile()'s arguments as key=value pairs (or JSON)
EOMT_TENSORRT="sets=on"                                  # multiview sets too (a single-photo model ignores it)
```

```python
from eomt.engine.tensorrt import report

m = EoMT("best.pt", tensorrt={"batch": 1, "tiles": True})   # from a service's YAML; wins over $EOMT_TENSORRT
m = EoMT("best.pt", tensorrt=False)                          # PyTorch, whatever the environment says
report(m.model)                                              # the engines in use (None: PyTorch), for the log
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

## Checkpoints

A checkpoint is a self-describing `torch.save` dict: the weights plus everything needed to rebuild and run the model
(size, classes, attribute heads, input size and preprocessing, link calibration, inference settings, the run). It loads
with `weights_only=True`, so loading one never runs code. Checkpoints of earlier versions are upgraded on load
(`eomt.migrate_checkpoint`). `scripts/info.py <ckpt>` prints one.

---

## Command line

| script | does |
|--------|------|
| `scripts/train.py` | train from a run config (`--set SECTION.KEY=VALUE` for any setting) |
| `scripts/val.py` | validate (`--augment`, `--tiles`, `--flip`, `--multiview`, `--run`, `--sets-file`) |
| `scripts/predict.py` | predict and render images (`--subject`, `--tiles`, `--batch`) |
| `scripts/match.py` | link the instances of a subject's photos (`--each-subdir`) |
| `scripts/export.py` | a bf16 copy of a checkpoint |
| `scripts/average.py` | the average of several checkpoints' weights (`WEIGHTS:SHARE`, `--calibrate`) |
| `scripts/info.py` | a checkpoint's metadata |
| `scripts/bench.py` | time and GPU memory of training and inference by photos per batch or set (`step`, `infer`, `views`) |

---

## Roadmap

- Pretrained COCO weights on the Hugging Face Hub (`EoMT.from_pretrained` is in place), a runnable sample dataset, and a
  public multi-photo dataset for `multiview` and matching.
- ONNX export.

## License

Apache-2.0. EoMT and DINOv2-with-registers are Apache-2.0 too.
