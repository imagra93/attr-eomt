# Changelog

## 3.4.0 (2027-01-01)

Faster inference, from the checkpoints there are, tracking through a video, and a validation that says what the attributes cost
and what several photos gain. Nothing changes for a model that is not slimmed: it loads, predicts and trains
as before (a detector, but for the rounding of its gradients), and its checkpoint still loads in 3.3.0. A slimmed one needs 3.4.0.

- **`EoMT.compile("torch")` gains twice as much**: a copy of the model for inference, whole in float16 on a GPU, in place of
  autocast's bf16 (which casts the weights again at every pass and leaves the norms and the sums in float32), with the layer scales
  inside the layers before them, the three projections of each attention in one product and the positions computed once per input
  shape; then `torch.compile`, as before. L 27 % less time per photo and 23 % in batches of 8, B 30 % and 29 %, S 31 % and 37 %
  (644 px, RTX 3090; in 3.3.0, 13 % for L and nothing for B and S).
  - Its outputs are as far from float32's as those of bf16. The copy is checked on a seeded probe first, as a TensorRT engine is,
    and not used if it strays; `compile` returns the gaps.
  - The model itself stays as it was, beside the copy: more GPU memory (L: 2.2 GB against 1.4).
  - It keeps up to 64 graphs per function, as training does: PyTorch's limit, 8, left part of the shapes and batches uncompiled.
- **TensorRT in INT8** (`EoMT.compile(int8=...)`, `eomt.engine.int8`): the linear layers of the ViT blocks, in a checkpoint that has
  the ranges of their inputs. `slim` measures them on photos without labels, and with `faster=0` does only that: the same model. L
  9 to 15 % less time per photo than in float16, B 7 to 9 % (RTX 3090). On the validation photos of three datasets the engines move
  the mask mAP by -0.003, -0.001 and -0.003, the photo F1 by 0.000, +0.002 and -0.002, and no attribute by more than 0.003.
  - It is what `compile()` does with a B or an L that has the ranges (an S gains 3 %: `int8=True` for it);
    `int8=False`: float16, as before. An engine is built in float16 first and has to pass the checks of always. Its INT8 one is then
    used unless it strays from PyTorch with the same rounding by more than twice what INT8 itself strays from the model.
  - The rounding is made small where a ViT needs it, at no cost for the engine: each channel is divided by a factor of its own
    (SmoothQuant); the middle of its range goes to 0, so that what leaves a GELU uses all of the integers; a neuron far larger than
    the others goes in as several; and the mean error of each output is taken from its bias.
- **A faster model out of a trained one** (`EoMT.slim(photos)`, `slim(photos, faster=0.3)`, `scripts/slim.py`,
  `eomt.engine.slim`), of masks or of boxes, on photos without labels and with that model as its only teacher:
  - `scan` measures what each part that can go saves on this machine and how far the answers move without it, the attributes as
    much as the masks: parts of the pixel-detail branch, the query blocks that read the multi-scale bank, the finest level of that
    bank, neurons of the MLPs, ViT blocks. `choose` takes the cheapest for each ms: what is nearly free, or until the network is
    as much faster as asked.
  - `cut` takes them out and fits what is left in closed form, block by block, on about a hundred photos (seconds): a linear map in
    place of the blocks that go, the neurons that explain most (optimal brain surgeon), the last layer of each MLP again.
  - `heal` trains the result to answer what the whole model answers, query by query, on photos one by one (a multi-view model, also
    in sets of unrelated photos).
  - `rescale` puts its scores on the whole model's scale with one factor, so that a threshold fitted for that one still holds.
  - `agreement` says, without labels, how alike two models see: the objects both find, and the same attributes.
  - A checkpoint says what a slimmed model lacks (`arch`; `scripts/info.py`), and it loads, trains, averages, compiles and exports
    like any other.
- **ONNX export** (`EoMT.export("onnx", folder)`, `scripts/export.py --onnx`, `pip install "attr-eomt[onnx]"`): a graph per input
  shape, which share one file of weights, with standard operators only (opset 18). One photo in; the `max_det` best queries out:
  scores by class, masks (or boxes) and the attributes, decoded. Each graph is run by ONNX Runtime and compared with PyTorch, and
  refused if it strays; classes, attributes, normalisation and thresholds go in its metadata. In a browser all of it runs on the GPU
  (WebGPU): in float32 with PyTorch's answers; in float16, half the file, 1 object in 100 came out otherwise.
- **Vertical 9:16 photos, a phone's video, have an engine of their own in `compile()`**: they went in the 3:4 one, a third larger. A
  720x1280 frame takes 19 ms in place of 26, from its array to its masks on the CPU (L in float16, 644 px, RTX 3090). It is one
  engine more per size, which holds its own weights on the GPU, as each does. `compile("torch")` warms that shape up too, and
  `export("onnx")` writes its graph.
- **Tracking** (`EoMT.track("video.mp4")`, `EoMT.tracker()`, `eomt.Tracker`, `scripts/track.py`; README, Video): any checkpoint, of
  masks or of boxes, follows its objects through a video, with nothing trained for it.
  - Who is who comes from the model: the embedding its class and attribute heads read, what the attributes say, and where each
    object should be by how the picture moved. One that something hid, or that left, has its number again when it is back.
  - What is shown comes from the last looks together, and goes with the picture by its optical flow (OpenCV, on the CPU): a dip does
    not hide an object, a reflection of one look does not show, and the model does not have to look at every frame.
  - `live=8` for a camera: no frame waits for the model. `whole=True` for a video that is over. `inventory()`: what the video had.
    `one_place`, `by_place`, `states`, `doubts`, `wide`, `polygons` and `max_gap` say the rest.
  - In 93 clips with their truth, an L of small marks with attributes: marks shown with everything right, 51.1 -> 58.2 % of those
    in view (60.4 with `by_place`); that say something else from a look to the next, 11.7 -> 1.2 %. In ten videos of a phone, those
    that go out from a look to the next, 10.6 -> 3.2 %. It adds 5 ms to a call with an L (4 to 8 ms of one CPU core, while the model works).
  - **`examples/track.py` is gone** (ByteTrack, by boxes alone), and the `track` extra no longer installs `supervision`, only OpenCV.
- **A multi-view model can read a photo it saw before** (`model(x, keep=True)` leaves what others read of it, `model(x, beside=[...])`
  reads that): a photo with its context for hardly more than alone. It is what `Tracker(wide=True)` uses.
- **The attributes inside the mAP** (`attrs/segm/mAP`, `attrs=<head>/segm/mAP`, `bbox` for a detector): a detection is right only
  with its class and its annotated attributes, all of them or that head's. A validation gave the mAP of the masks, which does not
  look at them, and their accuracy on what was found, which does not see what is missed. `val: {best_key: attrs/segm/mAP}` chooses
  the best epoch by both; the default is as it was. Also `aux_f1/<head>`, the mean F1 of its categories, where a rare one counts as
  much as a common one, and `photo/f1_class`, `subject/f1_class`, without the attributes.
- **What the photos of a set gain, instance by instance** (`sets/instances/*`, `sets/whole/*`, `sets/gain/*`, README): the share of
  the instances in several photos that are all right, alone and with the set; what the set puts right and what it spoils; how often
  two photos of an instance agree on its attributes; what each whole subject has once each identity votes its attributes; and the
  gains with a 95 % interval over the subjects.
- **A report in the run folder** (`report.html`, one file; `val(save=folder)`, `scripts/val.py --save`, `eomt.plotting.write_report`):
  the best epoch's numbers, what stands out, the confusion of each attribute, each class with and without its attributes, what the
  sets gain, and every epoch. `write_report(run)` makes one of an older run, from its `metrics.csv`.
  - `metrics.png` is drawn again, a question per panel with the best epoch marked. `attributes.png` and `classes.png` take the place
    of `aux_per_class.png` (and of `eomt.plotting.plot_aux_per_class`).
  - The columns of `metrics.csv` keep their names and values; the new ones come among them, so read it by name. A resumed run has
    them from there on. The scoring takes about a
    fifth longer: 3 s in a validation of 80 (an L, 250 photos and 250 sets).
- **`predict()` on a photo in memory** (a camera's frame, a request of a service) prepares it on the GPU and waits for no thread: an L
  in TensorRT takes 25 ms in place of 34 for a 1024 x 768 photo and, with the vertical engine, 19 in place of 34 for a 720 x 1280
  one. Lists of arrays take less too. The answers are the same.
- **Large masks reach the CPU sooner**: only what is inside each one's box travels. The masks are the same; 16 of 12 megapixels take 4
  to 11 ms less, by the GPU's link. And drawing them colours only where each one is.
- **Fix**: a detector's boxes in TensorRT were half a cell of its map off (1.75 px of 644), up and to the left: torch-tensorrt adds
  0.5 to a whole number as 0. An L lost 0.10 of box mAP. The engine passed the check of the boxes, which looked at their mean; it
  now looks at the median box, and refuses more than 0.6 px. **A detector that runs in TensorRT needs this version**; one of masks is
  the same. (`compile("torch")` was not affected.)
- **Fix**: the first model of a process that ran in TensorRT stayed on the GPU with its engines after `uncompile()` and after it was
  dropped (EoMT-L: 2.7 GB): a package that torch-tensorrt imports keeps the calls it was imported from. For a service that swaps
  models, one model less.
- **Fix**: an engine took twice its memory in the process that built it, with torch 2.11 (an L's in float16: 1.57 GB, and 0.86 once
  loaded from disk): torch keeps the copy it makes to save it.
- **Fix**: `scripts/tensorrt_check.py` takes a detector too.

## 3.3.0 (2026-12-27)

New training defaults and options (each with its switch; a checkpoint from before them loads, predicts and resumes as
it did), and the `detect` family (boxes only) up to date with the masks': [its own list](#boxes-only-the-detect-family).

**A checkpoint written by 3.3.0 needs 3.3.0**: 3.2.0 and earlier refuse it ("unknown loss_weights keys"), also one of
theirs that 3.3.0 saved again. Upgrade first where the models are served.

- **A new model starts from EoMT trained on COCO** (`pretrained: coco`, now the default of `EoMT("l")`, `train()` and
  `check_train()`): the ViT, the queries, the mask head and its upscaling, from the weights its authors publish on the
  Hugging Face Hub (MIT licence; instance segmentation for L, panoptic for S and B, the only ones of them), downloaded on
  first use. It was the DINOv2 backbone alone, which `pretrained: true` still is, so a run config that says it does not
  change. S, 8 epochs, one seed: mask mAP 0.18 -> 0.43. A longer training should gain less (not measured).
  - The classes and what that model has not (the pyramid, the pixel-detail branch, the attribute heads) start fresh. Its
    16 px patch embedding is converted to this model's 14 px: each patch gives the token it gave enlarged to 16 px.
  - Or from any EoMT in Hugging Face's format: `pretrained` takes a repository or a folder.
- **The class target of a new model no longer carries the mask IoU** (`model.iou_aware_cls`, now `false`; `true`: as in
  3.2): a matched query's class is taught as 1, not as `(1 + IoU) / 2`, and the quality head alone says how good the mask
  is. Against `true`, with one seed each: the same mAP on one dataset (S); on another, of small, ambiguous objects
  (L), 1 point more of F1 in what each subject has, and 2 of AP at IoU 0.1.
  - The class probabilities come out higher: fit a `conf_thres` again (or `conf_thres: auto`, below).
  - A checkpoint keeps its own, and so do its resumed run and its multi-view post-training. A fine-tuning from it
    (`--weights`) takes the run's, now `false`. `model.mal_gamma` needs `true`.
- **`torch.compile`** (`train(compile=True)`, on a GPU): the blocks a step repeats are compiled in place
  (`EoMTModel.compile_blocks()`); the checkpoints are the same. On an RTX 5090: 8-11 % per step in `scripts/bench.py`,
  4 % with real photos (the first steps of each input shape are slower).
- **Cross-view attention in the trunk for a new multi-view post-training, as an option** (`multiview.trunk`, default
  `0`: none; `4`: after the 4 ViT blocks right below the queries, blocks 16-19 of L): a sublayer of patches only, so a
  photo's queries are born on features that already saw the other photos of its set. Each starts closed (the identity) as
  a copy of its block's attention and trains with the `xview` group. A post-training from a checkpoint with cross-view
  attention keeps its own. Not a default: no full-length training has shown it better yet.
- **Multi-image augmentations only in the first part of the training** (`aug.multi_until`, default 0.5: DEIM): with
  `aug.mosaic_prob` / `copy_paste_prob` / `mixup_prob` set, they stop after that share of the epochs, and the photos
  are seen as they are for the rest. The trainer moves `TrainAugment.progress` on at each epoch, in shared memory so
  the data workers see it. Still off by default; never in the sets of a multi-view post-training.
- **MAL class loss, as an option** (`model.mal_gamma`, default 0: off; with `iou_aware_cls: true`): DEIM's
  matchability-aware loss on the softmax with "no object": a matched query's target is `IoU ** gamma`, an unmatched
  query's "no object" term is weighted by its objectness `** gamma`. Inference is unchanged, but the scores come out
  lower: retune a threshold. A multi-view post-training keeps its checkpoint's class loss. Not a default: in
  fine-tuning tests it lost a lot, with and without mosaic and copy-paste. It is an adaptation of DEIM's loss, not a
  copy: DEIM's is a BCE on the sigmoid scores whose negatives are weighted by the detached score alone; here it is the
  softmax CE, the weight keeps its gradient and it multiplies `no_object_weight`.
- **Set matcher**: relative positions in the attention within a photo (2D rotary on the box centres, LightGlue; no
  parameters: `multiview.match_rel_pos`, on for a new matcher, off for one trained without them) and, as an option,
  its loss on every layer (`multiview.match_deep`, LightGlue's deep supervision, off by default: not shown better in a
  full-length training yet); the links still read the last layer.
- **Loss weights of its own for a multi-view post-training** (`multiview.loss_weights`, default none: its
  checkpoint's, as before): the keys given replace the checkpoint's in a new post-training, e.g.
  `{iou_aware_cls: false}` for a class target without the mask overlap. They act on what `multiview.trainable` trains,
  and `quality_weight` cannot go to or from 0 (the quality head is the checkpoint's). The run's log now says when the
  `model` section's loss weights, or `imgsz`, differ from the checkpoint's: a post-training does not read them.
- **Rectangular inputs for new models** (`train(rect=...)`; `rect=False`: the squares of before): each photo in its own
  shape, `imgsz` along its long side and 9/16, 3/4 or 1 of it along the other, not in a padded square. 30 % fewer patches
  with 4:3 and 16:9 photos, 30 % less time per training step (L, 644 px, RTX 3090, without `compile`) and the same mAP or
  slightly better (S trained both ways, one dataset and one seed).
  - A batch takes photos of one shape, the same on every GPU; the few left over at the end of an epoch are padded. An
    epoch begins by its largest input, so a batch that does not fit in memory stops the run at its first step.
  - A multi-view post-training takes them from its checkpoint. The photos of a set mix shapes: each goes through the
    network in its own (`EoMTModel.forward(canvas=...)`), and they meet in the cross-view attention only, each photo
    reading every token of the others. 14 % less time per step with 23 % fewer patches (L with LoRA, sets of 2 photos at
    644 px, RTX 3090), without `torch.compile`, which these steps do not go through. Its effect on the mAP is not
    measured yet. Validation, `predict_set` and `predict(subject=True)` do the same.
  - The checkpoint keeps it: its model is validated and predicts so too, and a photo's result does not depend on the
    photos beside it. A checkpoint trained on squares keeps them, and so does a training that starts from it unless
    `rect=True`: without their padding it loses mAP.
  - TensorRT: an engine for 4:3, 16:9, 3:4 and square inputs, instead of one (each holds its own weights); a photo of
    another shape goes in the smallest that holds it. The photos of a set (`compile(sets=True)`) take an engine of the
    ViT blocks before the queries for each shape, and the rest of their pass runs in PyTorch: 25 % less time for a set
    of 4 (L, 644 px, RTX 3090), where the engines of a whole set of squares save more.
  - With the built-in augmentation.
- **Several input sizes in one training** (`train(imgsz_mix={966: 0.33})`, default off): that share of the batches at
  each other size, with the same augmentation settings, for a model also run larger (the 1.5x pass of `augment=True`).
  Photo by photo or in sets; validation and the checkpoints keep `imgsz`.
- **The photos of rare classes more often, as an option** (`train(balance=0.2)`, default off): repeat factor sampling, as
  LVIS does. A class that fewer than that share of the photos hold brings its photos `sqrt(balance / share)` times as
  often as the others, each time with another augmentation; an epoch has as many photos as before. The log says each
  class's factor. Photo by photo (masks or boxes), not for the sets of a multi-view post-training.
- **Instances too small to learn from left out, as an option** (`aug.ignore_px`, default 0: off): an instance that comes
  out of a crop smaller than this (the side of a square of its area, in input pixels) is neither an instance nor
  background there; the samples that show it larger still teach it (SNIP). Photo by photo.
- **A heavier class loss, as an option** (`model.class_scale`, default 1): the class loss times that, with the matching as
  it is (`class_weight` counts in both). That loss is an average over all the queries, the mask losses one over the
  instances, so with few instances per photo it counts little: 8 % of the gradient with 1.5 per photo, 20 % with 12.
  With 4, on photos of 1-2 instances, the F1 of what each photo has, and that of what each subject has over all its
  photos, went up by about a point (one dataset, one seed).
- **More of the mask loss for small objects, as an option** (`model.near_points`, default 0: off): that share of the
  12,544 points of the mask BCE is drawn around each object (its box at twice its size) instead of over the whole
  photo, where a 16 px object gets about a dozen. The same cost.
- **The pixel-detail branch on a finer photo, as an option** (`model.patch_size`, default 14): the input pixels a token of
  the ViT covers. With 21 at `imgsz` 966, the ViT gets the tokens it has with 14 at 644 px, at the same cost, and the
  detail branch and the mask loss see the photo at 1.5 times the size. DINOv2, COCO and a checkpoint to start from are
  resized to it, so a warm start begins as its checkpoint; the checkpoint keeps it.
- **Less training memory, as an option** (`train(recompute_masks=True)`, default off): the query blocks' masks are
  recomputed in the backward pass, not kept. The same gradients; 29.9 -> 22.4 GiB in a multi-view post-training of sets
  of 4 photos at 770 px, about 10 % slower.
- **`torch.compile` for inference too** (`EoMT.compile("torch")`): the blocks compiled in place, warmed up on the passes
  the arguments describe (as `compile()` builds TensorRT engines for them). About 15 % less time per photo for L and 25 %
  for S (batches of 8, 644 px, bf16, RTX 3090), the same precision, nothing to install; `uncompile()` takes it back.
- **The score of a detection, by name** (`inference.score`, `predict(score=...)`, `match(score=...)`,
  `val(score=...)`; default `quality`, as before: the class probability times the mask score): `class` is the class
  probability alone and `presence` how likely the object is there however good its mask (`2p / (1 + q)` for a model
  trained with the mask IoU in its class target, the class probability for any other). It is what `conf_thres` cuts
  and the detections are ranked by, also across the views of `augment` / `tiles`; saved in the checkpoint with the
  other inference settings. A multi-view post-training trains and calibrates its links on the detections they keep; the
  mAP of a training run is that of `quality`.
- **The average of several checkpoints' weights** (`scripts/average.py OUT WEIGHTS:SHARE ...`,
  `eomt.average_checkpoints`): of a fine-tuned model and the one it started from (WiSE-FT), or of several trainings from
  one start (a model soup), at the cost of one model. A multi-view post-training averages with its start too: it keeps
  its cross-view attention and its set matcher. `--calibrate` fits the average's own thresholds on the validation data:
  its links', and its detections' when its run fits it (`conf_thres: auto`, below). The checkpoint records whose average
  it is.
  - The last one may have attribute heads that the others lack.
  - `--alone` (`alone=True`) leaves out what a multi-view post-training has for sets of photos, for a model that predicts
    each photo by itself. The average of one and of a fine-tune of the same start on the data of both had a better F1 per
    subject than the first (one dataset).
- **What each photo has, in every validation** (`photo/{f1,precision,recall,conf}` in `val()` and
  `metrics.csv`): the different labels of a photo's instances (the class and every categorical attribute) found
  whatever their masks, at the `presence` threshold of the best F1 (`photo/conf`). It is what an application that lists
  the objects of a photo reports, and the mAP of a model can go one way and this the other. `val.best_key: photo/f1`
  keeps the best epoch by it. A validation of sets adds `sets/photo/*` and `sets/subject/*` (what a whole set has), of
  the photos alone and with their set. A label with an attribute nobody annotated is right with any value of it.
- **The threshold of the best F1, saved with the weights, as an option** (`inference: {score: presence, conf_thres: auto}`):
  each validation fits it on what its photos have (`photo/conf`, or `subject/conf` when that is the `best_key`), and
  `best.pt`, `final.pt` and the kept epochs carry it as the default of `predict()`. A fixed one suits one model: the best
  can differ by 0.2 between two models of the same objects, and one far from a model's own costs it several points of F1.
  A multi-view post-training starts from its checkpoint's, and its links follow it.
- **Fix**: `train(resume=...)` without the `inference` section of its run keeps it. The checkpoints written after the resume
  lost it.
- **Fix**: a resume with another `val.best_key` compares each epoch with what `best.pt` scored by it. It compared them with
  the best of the metric before, and `best.pt` could stay as it was to the end.
- **What each subject has, its photos predicted one by one** (`subject/{f1,precision,recall,conf}`; validation photos with
  their `subject_id`, some subject with two): each label once, at the score of the photo that shows it best, against
  those its photos have between them. It is the number of an application that predicts each photo alone and lists what
  the subject has, and a photo-by-photo training can keep its best epoch by it (`val.best_key: subject/f1`).
- **Fix**: the attribute gate's class check (`aux.class_gate`) reads the most likely real class, not "no object".
- **Fix**: close-ups of small instances (`aug.zoom_small_px`) never happened. The instances' size was measured on masks
  taken as 0 / 255, and the datasets decode them to 0 / 1: every instance measured 0 px, so none was small. A run of
  3.2.0 with it trained without close-ups.
- **Data workers take a fraction of the CPU, for the same samples** (rotated and sheared ones bit for bit too):
  - The warp of a crop was a matrix product large enough to wake every thread of numpy's BLAS in every worker, and
    those keep spinning: 5 times the CPU time of the sample itself, taken from the other workers. A worker runs on its
    own thread now.
  - Each mask is warped only where it lands, and an enlargement (a close-up) samples the photo's own pixels in the
    window, once: it no longer enlarges the whole photo and every mask first. 257 -> 78 ms per close-up, 106 -> 83 ms
    for any other sample (644 px, one core of an i9-14900KF).
- **Data workers no longer copy the annotations**: a forked worker copied the whole index of the annotation file, page by
  page, as it read it (2.2 GB each with a large file), and all at once in a full garbage collection.
  The photos' annotations are packed in one array of bytes that stays shared (`eomt.data.coco.PhotoRecords`), and the
  workers' collections leave the inherited objects alone (`eomt.data.init_worker`, for a data loader of your own too):
  8 MB each. A spawned worker (macOS, Windows, Python 3.14) gets the dataset without its index (`dataset.coco` is
  `None` there).
- **`iscrowd` annotations are left out of a photo-by-photo training**, as COCO's evaluation and the multi-view sets
  leave them out: neither instances nor background. A query whose mask lies mostly in such a region is not taught to be
  "no object", and no crop, close-up or copy-paste picks one. They were taught as background. Data without `iscrowd`
  trains as before. When the data has any, `CocoInstanceSeg` gives a fifth element, the photo's region map or `None`.
- **A run cut short loses half an hour at most** (`train(save_minutes=30)`): `last.pt` is written within an epoch too, not
  only at its end, and a resume goes on from there with the photos, the augmentations and the random numbers it would
  have had: on the CPU, the same weights bit for bit as a run that never stopped. A validation that was cut short is
  done first (the last one of a run was lost, and its `final.pt` with it), and a checkpoint is on the disk before it
  takes the old one's place.
- **A seed gives the same photos and augmentations with any number of `workers`**: a photo's random numbers come from the
  seed, the epoch and the photo, not from the worker that reads it. The draws are others than 3.2.0's for the same seed.
- **COCO evaluation on every core**: with 20,000 detections or more, the categories are shared over up to 16 processes
  (Linux). The same numbers in a quarter of the time (35 -> 8 s for several hundred thousand detections).
- **A validation takes one pass over the photos, not two**: the attribute metrics of the matched queries (`aux_acc/*`,
  `aux_mae/*`) come from the same forwards as the mAP. 43 % less time (L, 644 px, 200 photos), and the annotation file
  is read once. The mAP is the same; the attribute metrics may move in the fourth decimal, as they now read the photos
  resized as in prediction. `eomt.engine.validate.MatchedAttributes` replaces `aux_evaluate` (`CocoValImages` gives a
  photo's annotations with `targets="masks"` or `"boxes"`).
- **Drawings that show small objects** (`predict(plot=True)`, `match()`): a label goes beside its object, where it hides the
  least of any object and no other label, and a line joins the two when there is no room beside it. It was drawn over the
  object's corner, and hid a small one. In the grid of `match()`, the links stop at the edge of a small object and pass
  under the labels. The results are the same, and drawing them takes as long as before.
- **Fix**: a set matcher trained before its relative positions (3.2.0) loads without them. It was given them in silence.
- **Fix**: `compile_blocks()`, and so training on a GPU, failed on the detect family.
- **Fix**: `check_train` and `scripts/train.py --check` take the settings of the `model` section (`--set model.…`), as the
  training does. The start (a size or a checkpoint) is `check_train`'s second argument, and `model="s"` still says it.
- **`check_train` and `--check` find more before a training starts**: a `val.best_key` that is no metric of the validation
  data, a `val.group_by` that none of its photos has (it gave nothing, in silence), an `optim.freeze_blocks` past the
  blocks a size can freeze, an unknown key of an attribute (`attributes: {side: {flipaware: ...}}`) and a misspelt section
  of the YAML (`optmi:`, only a warning before; a key like no other still is one). An `imgsz_mix`, a `balance` or an
  `aux.per_head` that is not made of numbers and an on / off setting given as text (`"no"` was on) say so, and so does a
  `model.mal_gamma` without `iou_aware_cls`, which it needs (it did nothing).
- **Fix**: `train()` takes `pathlib.Path` objects for its data and its project. It stopped when it wrote `args.yaml`.
- **Fix**: a resume without its run config stops and says so (`train(resume=True)`, `scripts/train.py --resume` without
  `--data`). It took COCO for the run's data: a download of 19 GB, then a training on it.
- **Fix**: an attribute may be named as a method of PyTorch's modules (`type`, `half`...). The model could not be built. A
  name with a dot is refused before anything is loaded.
- **Fix**: training data without annotations stops with a message, not a `ZeroDivisionError`.
- `average_checkpoints` warns when the models take their inputs in another shape (`rect`) or were trained with another
  class target (`iou_aware_cls`): the average runs as the last one.
- `scripts/predict.py`, `scripts/val.py` and `scripts/match.py` take `--score`.
- **NOTICE**: the works this library builds on, with their licences. EoMT is MIT, not Apache-2.0 as the README said.
- The source distribution holds the code, the tests, the scripts and the sample data, and no longer the pictures of the
  documentation: 0.5 MB instead of 2.7.
- **Fix**: `5e-5` in a run config or in `--set` is a number: YAML takes it for text for want of a dot (`5.0e-5`), and the
  training stopped when it built the optimizer, once the data and the model were loaded. `check_train` names any other
  text given where a setting takes a number.
- **Fix**: with more than two input sizes (`imgsz_mix`), some of the compiled blocks' graphs went past PyTorch's limit and
  ran uncompiled, in silence.
- **Fix**: a `model.mal_gamma` between 0 and 1 gave infinite gradients once "no object" was certain for a query.
- Where `torch.compile` cannot build, a training says so and goes on without it, instead of stopping at its first step.

- **Faster training step, the same losses, matching and gradients**: 6-10 % on an RTX 5090 (6 % for L, 9 % for B, 10 %
  for S; 8 % for L with 50 instances per photo), 6 % in a multi-view post-training, and slightly less memory. Inference is
  unchanged. A checkpoint gives the same metrics with this version and the previous one, and the same TensorRT engines:
  - While attention is masked, only the queries' rows go through the masked kernel: 2 % per step on L (RTX 3090).
  - The GT masks are prepared once per step for every supervised prediction (`eomt.loss.MaskTargets`), and all their
    Hungarian assignments are solved with one wait for the GPU (`match_predictions`), not one per prediction.
  - The matcher's BCE cost takes one matrix product instead of two; in training, the attention's three projections are
    one, so its input is cast to bf16 once.
  - AdamW with its fused kernels on CUDA; the EMA updates every parameter in a few launches.
- **Cross-view attention keeps each photo's tokens twice, not once per other photo**: the memory of a set grows with its
  photos, not with their square. The loss on where the queries look (`multiview.attn_w`) has no loop over instances.
- **Fix**: the points the detail branch's deformable attention samples are computed and read in fp32. bf16 moved them by
  0.8 px on average, up to 2.3 px, at 644 px.
- **Fix**: training with data workers no longer fails where they are spawned (macOS, Windows, Python 3.14): the
  evaluation transform every dataset keeps is picklable.
- `scripts/bench.py`: time and GPU memory of a training step, of inference in batches and of sets of 1 to 64 photos, on
  made-up photos.
- **For code that calls the functions below `EoMT`**: `eomt.loss.dice_loss` and `pair_wise_dice_loss` need
  `labels_mass`, the mass of each target (`eomt.loss.MaskTargets` holds it), and `eomt.aux_cls.xview_attention_loss` has
  no `grid`. `encode_trunk` stops below the first cross-view sublayer of the trunk (the part a photo has the same alone
  and in its set), and `forward(trunk=...)` runs the rest.

### Boxes only: the `detect` family

- **New detectors find where things are** (`model.box_maps`, on for a new model; `false`: as in 3.2). A query marks its
  object on a map of the photo, made as the masks are but learned from the box alone (`model.map_weight`: the map's rows
  and columns on where the box spans them, off elsewhere, BoxInst's projection loss). The box is the one around what the
  map marks, its L1 and GIoU errors teach the map too, and the pixel-detail branch is sampled inside it. Early in the
  training the map also masks the query's attention, annealed away as the masks' is. Before, a box came out of a
  regression head alone, which needs a very long training. S from COCO, 4,000 photos, 8 epochs, the mean of two seeds:
  box mAP 0.06 -> 0.33 on one dataset, where a model trained with the masks of the same photos has 0.35, and what each
  photo has (`photo/f1`) is a tie, 0.83 and 0.82 (one seed of the first and of the masks'). On photos of COCO, 0.03 ->
  0.32 (one seed, before the last changes). From DINOv2 that training is too short, with masks too.
  - `map_weight` is 2. With 5 the box mAP is 0.004 higher, but the attributes learn later: `photo/f1` 0.76, not 0.83.
  - A checkpoint keeps its own way, and its predictions are the same.
  - From COCO the maps start from that model's mask head.
- **A box-quality head** (`model.quality_weight`, as the masks'): it predicts each box's IoU, and `score="quality"`, the
  default, is the class probability times it. Fit a `conf_thres` again; `score="class"` is the score of before.
- **A detector from a model trained with masks**: a warm start with `family="detect"` (`--task detect --weights masks.pt`)
  from an `instance` checkpoint. It was ignored, and trained an instance model.
- **Training on several photos, with boxes** (`multiview` from a `detect` checkpoint): the cross-view attention, the set
  matcher, LoRA, the attention loss (`attn_w`: at the patches of the object's box), the partial labels and the hard
  anchors, with `sets/bbox/*` in the validation, and then `predict(subject=True)`, `match()`, `val(multiview=True)` and
  `scripts/average.py --calibrate`. `multiview.loss_weights` takes the keys of the checkpoint's family.
- **Every augmentation acts on boxes**: `aug.mosaic_prob`, `mixup_prob`, `copy_paste_prob` and
  `instance_crop_visibility_px` were read and did nothing in a `detect` training. Without masks, copy-paste brings all
  that is in the box, and a box partly covered shrinks to what is in view. `aug.ignore_px` too, on the box's area.
- **Crowds are left out of a detector's loss**, as of the masks' (they were background).
- **`eomt.engine.sweep` for a detector**, over `conf_thres` and `max_det`.
- **Now for boxes too**: each photo in its own shape (`rect`, on for a new model), negatives (`keep_empty`), close-ups on
  small objects (`aug.zoom_*`), several input sizes (`imgsz_mix`), `augment` / `tiles` (each edge of a merged box is the
  score-weighted mean of the views' that see it), what each photo has (`photo/*`, `subject/*`) and `conf_thres: auto`.
- **The box of a turned object is closer to it**: rotation, shear and perspective took the hull of the box's corners, which
  an object seldom fills. Now, of a rounded shape that touches the four sides. Against the objects' own outlines, turned up
  to 10 degrees: mean IoU 0.89 instead of 0.86, and 0.91 instead of 0.86 on COCO.
- **One evaluation for both families**: `eomt.engine.validate.evaluate` (`evaluate_detection` is another name of it).

## 3.2.0 (2026-12-08)

- **TensorRT** (`EoMT.compile()`, `pip install "attr-eomt[tensorrt]"`): float16 engines for the passes a use makes,
  one photo and batches at the trained size by default, TTA passes with `augment` / `tiles`, multiview sets with
  `sets` (a trunk engine and a head engine per set size). The whole model goes in one engine, the pixel-detail branch
  and the cross-view sublayers included; anything no engine takes runs in PyTorch, with a warning the first time;
  `uncompile()` goes back to PyTorch.
  - Each engine is checked against PyTorch before it is used, its class logits, its masks and its other outputs
    (attribute heads, quality, embeddings), and refused if any strays or is not finite. The outputs are not
    bit-identical to PyTorch (float16) but no further from float32 than PyTorch's own bfloat16, and bit-identical
    across reruns and processes.
  - Engines are kept on disk, in a folder per GPU model and TensorRT version, and loaded by the next compile of the
    same model in seconds. On the GPU they take their working memory from PyTorch's allocator and share it (EoMT-L
    with its two default engines: ~2.9 GB in all, 1.5 without).
  - TensorRT never stops a model from loading: an engine whose build fails (e.g. out of GPU memory) is left out with a
    warning and its passes run in PyTorch; a cache folder that cannot be written keeps the engines in memory.
  - A service needs no TensorRT code: `EoMT(path, tensorrt=...)` or `$EOMT_TENSORRT` (`1`, `batch=1,tiles=on`, a
    mapping or JSON: `compile()`'s arguments, read alike by `eomt.engine.tensorrt.setting`) compiles a checkpoint as it
    loads; `eomt.engine.tensorrt.report(model)` gives the engines in use and the passes run in TensorRT and in PyTorch.
  - `scripts/tensorrt_check.py best.pt photos/ --tensorrt "<setting>"` checks every use of a setting on your photos:
    detections against float32 beside bfloat16, passes left in PyTorch, reruns, engines from disk, times, memory.
  - Checked with torch-tensorrt 2.11 (TensorRT 10.15), 2.12 (10.16), 2.14 (11.1) and 2.15 with TensorRT 11.5.
    TensorRT 11.4, the one torch-tensorrt 2.15 installs, can build wrong engines of the pixel-detail branch, so it is
    not used: the model runs in PyTorch and the warning says to install TensorRT 11.5 in its place
    (`eomt.engine.tensorrt.BAD_TENSORRT`).
- **The pixel-detail branch, on by default for new trainings** (`ModelConfig.detail_width`, 128): a small CNN on the
  pixels at stride 2 and 4 that every mask prediction reads and that also feeds the FPN's fine level
  (`detail_fine`), a last mask step at 8x the patch grid (`detail_upscale`: 368 px masks at 644 px input) and a
  deformable cross-attention (Deformable DETR) in every query block, around where the query looks (`detail_deform`).
  For small and thin objects. `detail_fine` / `detail_upscale` follow the architecture by default (on with the FPN's 2x
  level, with two mask-head upsampling steps). Checkpoints from before load without it, as they were; a warm start
  from one adds the branch at zero output, and a warm start from a checkpoint with a branch keeps that one.
  `detail_width: 0` trains the 3.1 architecture. The checkpoint records the branch (`detail_branch`). **A checkpoint
  with the branch needs attr-eomt 3.2.0 or later to load** (3.1 refuses its weights): a service that loads one moves
  to 3.2.0 first; `detail_width: 0` keeps a training loadable by 3.1.
- **Close-ups of small instances** (`AugConfig.zoom_small_px`, off by default): the close-up (`zoom_prob`,
  `zoom_scale`) centres on an instance smaller than `zoom_small_px`² at the whole-image view (32: COCO's small); a
  photo without one is not zoomed. For small objects: `zoom_prob: 0.3`, `zoom_scale: [2.0, 3.5]`, `zoom_small_px: 32`.
- **Warm starts at another input size**: `train.imgsz` different from the checkpoint's resizes its position
  embeddings; `model.num_upscale_blocks` set on a warm start adds an upscale step.
- **The deployable checkpoint, written by the trainer**: once the schedule is complete, `weights/final.pt` holds the
  last epoch's EMA weights (mask-free, LoRA merged), for when the last epoch, not the best validation, is what gets
  deployed. `EoMT(path, ema=True)`, `load_model(path, ema=True)` and `scripts/export.py --ema` take a trainer state's
  (`last.pt`) EMA weights instead of its raw ones, for runs from before. Every checkpoint records what its weights are
  (`weights`: `ema`, `raw`) and the EMA's memory then (`ema_memory`); `best.pt`, `final.pt` and `epoch*.pt` also how
  they were chosen (`selection`: `best`, `last` for the last epoch's, `epoch`).
- **The EMA in the log**: how many optimizer steps it averages at the end of the run, and the share of the
  masked-attention steps in it.
- **`optim.mask_anneal_span`**: where the masked-attention annealing starts and ends, as fractions of training (default
  the reference recipe's `[1/6, 5/6]`, split evenly between the query blocks). An earlier end leaves the EMA more
  mask-free steps.
- **The same photos and augmentations for every architecture**: with a seed, the train loader draws from its own random
  generator, not from the global one the model's initialization has used, so runs with the same seed and data see the
  same batches whatever their modules (with data workers, the default; with `workers: 0` the augmentations still draw
  from the global generator). A 3.2.0 run does not repeat a 3.1 run's augmentations with the same seed.
- **Multi-view post-training**: the detail branch's deformable attention trains with the `query_blocks` group and its
  readouts of the mask with `heads`; its CNN stays frozen, like the FPN.
- **Refused**: the detail branch's `upscale` with `num_upscale_blocks` other than 2 (its step goes to a fixed 8x grid).

## 3.1.1 (2026-12-01)

Faster training, validation, data loading and inference, new training options, and fixes from a review of the
whole package; no change to the models or checkpoints.

- **Dependencies**:
  - `torch>=2.6` / `torchvision>=0.21`. On older torch, a crafted `.pt` can run code despite `weights_only=True`
    (CVE-2025-32434); `load_raw` refuses to load checkpoints there.
  - `torchao` dropped, since nothing imports it.
  - OpenCV and supervision move to the `track` extra (`pip install "attr-eomt[track]"`, for `examples/track.py`); the
    `dev` extra keeps OpenCV for the augmentation tests.
  - The build backend is bounded (`hatchling>=1.27,<2`).
- **Packaging**: `data="coco"` works from an installed wheel. `coco.yaml` ships inside the package, and COCO 2017
  downloads into `$EOMT_DATASETS/coco`, else `./datasets/coco` under the current directory. In a source checkout it
  went to `configs/datasets/coco`.
- **Release CI**:
  - `publish.yml` runs only when `release.yml` / `prerelease.yml` call it, after their tests, so nothing reaches PyPI
    untested.
  - Workflows get read-only `permissions`.
  - The version is matched in bash instead of being pasted into Python code.
  - `twine` is pinned.
- **Validation speed**: the masks are run-length encoded where they are, on the GPU (`encode_masks`), byte for byte as
  pycocotools. `_records` takes 0.05 s instead of 1.7 s for 100 detections of a 12 MP photo; a validation is 5x faster
  on 1024 px photos and 13x on 3 MP ones, with identical metrics.
- **Data loading speed**: samples are bit-identical, for less time and memory.
  - Masks stay one byte per pixel until they are resized, shrunk in exact integers, decoded into one buffer, and
    flipped after the shrink; an empty mask is found from its RLE.
  - A 12 MP photo with 20 instances takes 0.29 s instead of 1.4 s per sample, and 0.46 GB instead of 2.3 GB.
- **Training without host-device waits**: the Hungarian assignments reach the GPU in one non-blocking copy, the
  instance count stays a Python number, and the attribute heads' checks are read at once. Multi-view groups and
  partners are built without blocking copies. That is ~133 waits for the GPU per step down to ~10, with equivalent
  results (the same matching, the loss to ~1 ulp, gradients within the GPU's own run-to-run noise): +1-2 % on a ViT-L
  step, more on smaller models.
- **Frozen ViT blocks**:
  - `optim.freeze_blocks: k` freezes the patch embedding and ViT blocks `0..k-1` (only blocks below the queries; not
    with `multiview`). With `llrd` 0.8 those blocks learn at 0.6-7 % of the head's LR anyway. **On a ViT-L it defaults
    to 8**; S / B train every block (not measured), a multi-view post-training and a resumed run are unchanged
    (a resume keeps its run's setting, 0 for runs from before).
  - Measured with ViT-L 644 on two datasets: steps 9-18 % faster and 2.8 GiB less, with the same or a better mAP:
    +0.009 (95 % CI [+0.006, +0.012]) and +0.0035 class-agnostic (CI [+0.0004, +0.0067]), where two seeds of one
    recipe differ by up to 0.003. On a full training set too: +0.0014 class-agnostic (CI [-0.002, +0.004]), 18 %
    faster, 2.8 GiB less.
  - 12 blocks: steps 16-25 % faster and 4.1 GiB less, but -0.007 mAP on one of the two datasets.
- **Weights of chosen epochs**: `train(save_epochs=...)` (`train.save_epochs` in the run config) also keeps the EMA
  weights of those epochs, stored as `best.pt` is (the weights only, with the LoRA factors merged, and the epoch's
  metrics row), in `weights/epoch<N>.pt`. It takes a list of epochs, numbered from 0 as `metrics.csv` and the log
  number them, or `k` for every k-th epoch (`k - 1`, `2k - 1`, ...). Use it to compare the epochs of a run on a test
  the validation does not stand for. An epoch whose masked attention is still annealing is saved too, with a note in
  the log: predict runs it mask-free, unlike its training.
- **Checking a run without training it**: `eomt.check_train(data, model=..., **kw)` and `scripts/train.py --check` check
  a run as `EoMT(model).train(data, **kw)` would start it: the run config (its sections, their keys and values, the
  `train` keys it cannot set), the `train()` keywords, and the files the run reads (the data, the checkpoint it starts
  from, the fixed validation sets). It takes ~2 s, with no GPU, and loads and downloads nothing. It prints the run's
  settings, or the first problem and exit status 1. `train()` checks its settings the same way before it loads anything.
- **Validation every epoch by default** (`val.interval`: 2 -> 1): the metrics of every epoch, and `best.pt` chosen
  among all of them. This costs one validation per epoch; in the ViT-L runs measured, ~2 % of an epoch with a photo
  validation and ~8 % with a multi-view set validation. `val: {interval: 2}` restores the old behaviour.
- **Inference speed**: `predict()` returns identical results, bit for bit (every tensor of 72 real photos, at the
  checkpoint's thresholds and at conf 0), faster. ViT-L 644 on an RTX 5090: one 12 MP photo takes ~72 ms instead of
  ~158 ms, a folder of 12 MP photos ~44 ms/photo instead of ~165; one ~1 MP photo ~24 ms instead of ~35, a folder of
  them ~17.5 ms/photo instead of ~20.
  - JPEG / PNG files are decoded by torchvision (`eomt.preprocess.decode_image` / `read_image`, the same pixels as
    PIL's, with the EXIF orientation applied as `open_image` does). A CUDA model gets them resized on its GPU,
    with `preprocess_torch`, whose input is `preprocess_numpy`'s bit for bit; it now also takes a `(3, H, W)` uint8
    tensor. Other formats, and layouts the two decoders might not agree on, are decoded by PIL as before. Pillow 13
    runs its vertical pass first when the height shrinks by more than twice as many pixels as the width; the GPU
    resize follows the installed Pillow's order, so the input stays PIL's bit for bit with Pillow 12 and 13.
  - A folder is decoded with one job per photo (8 threads, two batches ahead) instead of one per batch.
  - Masks come to the CPU through two reused pinned buffers, in chunks, the transfer of one overlapping the copy of
    the one before: 10 masks of 12 MP take ~6 ms instead of ~50 ms. Every result keeps its own memory.
  - On a folder or a list, each batch's results come to the CPU in a thread and on a CUDA stream of their own while
    the next batch runs: with 12 MP photos and ~7.6 detections each, 26.8 -> 23.6 ms/photo at batch 8 and 28.0 ->
    23.8 at batch 1 (unchanged with ~1 detection per photo).
  - Photos in memory (a PIL image of any mode, or an RGB uint8 array) given to `predict_image` / `predict_batch` /
    `predict_set` on a CUDA model are resized on the GPU too, from pinned memory: the same input bit for bit, 1.2 ms
    instead of 9.4 ms for a 1 MP photo. An app that runs two models on each 1-3 MP photo went from 103 to 89 ms
    per photo and from 90 to 76 ms per video frame, with identical responses.
- **Test-time augmentation** (`augment=` / `tiles=`, `predict_views`): on a CUDA model the photo is uploaded once
  and each view cut, mirrored and resized on the GPU (the same input as PIL's, bit for bit), and the views' match
  matrix is read back once instead of once per pair of views. Identical results; a 1024 px photo with ViT-L 644 on
  an RTX 5090: 12 views (flip, scales 1 and 1.5, tiles) 272 -> 259 ms, 2 views (flip) 40 -> 36 ms. The forward
  passes are now ~93 % of the time.
- **Blur**: on a photo the augmentation shrinks, the blur is applied after the resize, with sigma x the scale.
  - It uses a Gaussian corrected for small sigmas, and is skipped under 0.1 output px.
  - Before a JPEG step, or without a shrink, it stays at source resolution as before, now separable.
  - Blurred samples change by about 0.2 grey levels; every other output is identical.
  - A "degraded" 12 MP anchor takes 1.1 s instead of 4.0 s.

- **Prediction**:
  - `EoMT.predict` / `predict()` take a PIL image, an RGB array or a list (of files, folders and images), not only a
    path. Their results are on the CPU: a folder's full-resolution masks no longer pile up on the GPU (16 phone
    photos held 18 GiB).
  - Detections are always returned highest score first; before, that held only when `max_det` cut them.
  - Image files are turned upright by their EXIF orientation (`eomt.preprocess.open_image`), so a portrait phone photo
    is predicted and returned as a viewer shows it.
  - `predict_image(array, augment=True)` works.
  - `preprocess_numpy` resizes a PIL image as it is, and `open_image` decodes a photo with no copy when it needs no
    turn: two to four fewer full-resolution copies per 12 MP photo (139 -> 77 ms end to end for one), identical output.
- **Data**:
  - A dataset image is turned upright only when its record proves the annotations were made upright (a portrait record
    of landscape pixels, or the reverse); before, such masks were stretched onto the sideways pixels.
  - A missing `iscrowd` is 0, and degenerate polygons are left out at load time, instead of failing in a worker.
  - When every instance is cropped away, the photo has no target, instead of an invented class-0 one (a full-image box
    for the detect family).
  - Instances that mosaic / mixup / copy-paste paste into a negative image pass the keep filter.
  - Attribute sidecar values that are bare numbers map to their labels.
  - `flip_aware` swaps on a mirror image (one flip, horizontal or vertical), not on a horizontal flip.
  - The set validation letterboxes with `round`, as inference does (it gave 643 for 644).
  - `instances_val_<suffix>.json` is the `val` split.
- **Training**:
  - The Hungarian costs are computed in fp32 (under autocast their matmuls ran in bf16).
  - A dataset smaller than one batch trains on a partial batch (the sample run trained 0 steps and reported success);
    an empty loader raises.
  - A resume without `name` continues in the resumed run's folder (it wrote into `runs/train/eomt-<size>`).
  - Unknown `aux.per_head` heads raise.
  - TF32 / cuDNN settings are restored when `train()` returns.
  - `EoMT.train()` releases its loaded copy of the model during the run.
- **Validation**:
  - The val JSON's classes must be the model's, in the same order. Another order scored every class as another one.
  - COCO's `-1` (no ground truth) is NaN.
  - The best-F1 link threshold is found exactly over the observed similarities (a 0.01 grid gave `match_thres=0.02`).
- **Checkpoints**:
  - A bf16 checkpoint re-saves as bf16 (`dtype="fp32"` for full precision).
  - Saving over an existing file works on Windows.
  - `push_to_hub` refuses an existing repo of the other visibility and a file name with folders, and leaves out the
    run's local data paths, provenance and per-field metrics.

## 3.1.0 (2026-11-19)

The multi-view post-training, rebuilt from what the 3.0 runs showed: the cross-view attention's null token never
learned (its logit stayed at its starting value), the matching head linked hardly better than plain re-identification
(link F1 0.68 vs 0.66), and the photos' own features never saw the other photos. **Multi-view checkpoints of 3.0 and
before are refused** (their single-photo starting checkpoints load as before, with identical predictions).

- **Cross-view attention, gated.** Each row's update is gated per head by `tanh` of a learned function of the row,
  starting at 0 (the sublayer starts as the identity), in place of the null token and the LayerScale. The patch tokens,
  pooled 2x2, attend to the other photos too and their update is spread back over the patches, so the mask features see
  the other photos (`xview: {patches, pool}`; ~+3 % per step). One attention call per set. The output projection has no
  bias, so a closed gate adds nothing.
- **Attention supervision** (`multiview.attn_w`): a loss pointing each linked query's cross-view attention at the same
  instance in the other photos (its mask and its query there).
- **The set matcher** (`eomt.matcher.SetMatcher`, replaces the matching head, `match_dim`, `match_residual` and the
  sigmoid matching loss): the detected instances of the photos, by their query embedding and mask box, attend to each
  other within and across photos; every two instances of two photos get a probability of being the same (a dual softmax
  with a "no partner in that photo" bin), trained on the `instance_id` links (`multiview.match_w`). Inference links with
  it (the photos predicted together as one set, any other two as a pair) at its calibrated probability threshold.
- **LoRA** (`multiview.lora: {rank, blocks, alpha}`, `eomt.lora`): the attention of the frozen ViT blocks below the query
  blocks adapts; the trainer's `best.pt` holds the merged weights, and any checkpoint with factors is merged on loading.
  Trainable group `lora`; the `match_head` group is now `matcher`.
- **Validation**: `sets/{match,reid}_oracle/*`, the links between the annotated instances themselves (linking with
  perfect detection); the blocks below the queries run once per set for the photos alone and together;
  `val.final_epochs` validates every epoch at the end of a run validated every `interval` epochs.
- **Training**: DDP no longer searches for unused parameters (every trainable parameter joins each step's graph) and
  keeps the gradients in its buckets.
- `EoMTModel.forward(trunk=..., keep_xview_attn=...)` and `EoMTEncoder.encode_trunk()`.
- **Groups of a subject's photos** (`eomt.engine.predict`): a photo may be in several groups (predicted in the first,
  context in the others, `group_owners`); `fill=True` (`subject_groups`, `predict_subject`, `predict(subject=True)`,
  `match`, `scripts/match.py --fill`) tops the last default group up with the photos before it, so 5 photos at 4 a
  time are two groups of 4 instead of 4 + 1; `similar_groups(features, max_views)` groups photos by
  `photo_similarity`: the cosine of one or several descriptions of each photo (e.g. a first model's class areas and the
  photo's appearance), averaged with `weights`, optionally `center`ed, filled the same way.
- **`photo_embed`**: every forward returns each photo's mean final patch token `(B, hidden)` over the photo (the
  letterbox padding left out); `predict_set` results carry it, and `predict_batch(photo_embed=True)`.
- `predict_batch` / `predict_set` / `predict_subject` take RGB arrays as well as PIL images, already preprocessed inputs
  (`prepared`: numpy or tensors, from `preprocess_numpy` or `preprocess_torch`) and the size each result is returned at
  (`sizes`).


## 3.0.0 (2026-11-19)

A cleanup for a public release: one way to do each thing, one config per concern, and the options no trained model
uses removed. **Checkpoints of 2.x load and predict exactly as before** (they are upgraded on load); run configs and
code written for 2.x need the changes below.

### Training: settings by concern

`train()` keeps the keywords of the run (data, `size`, `family`, `epochs`, `batch`, `nominal_batch`, `imgsz`, `device`,
`workers`, `seed`, `project` / `name`, `resume` / `init_weights`, `keep_empty`, `stop_after_epochs`, `logger`) and takes
the rest by section, each a dataclass or a mapping (and a section of the run config YAML):

| 2.x keyword | 3.0 |
|---|---|
| `lr0`, `weight_decay`, `llrd`, `backbone_lr_mult`, `poly_power`, `warmup_steps`, `clip_norm`, `ema`, `ema_decay`, `ema_tau` | `optim: {...}` |
| `mask_anneal`, `mask_anneal_start` / `_end`, `--mask-free` | `optim.mask_anneal` (true: the reference windows; false: mask-free) |
| `fpn_scales`, `num_upscale_blocks`, loss weights, `iou_aware_cls`, `quality_weight`, `aux_head_*` | `model: {...}` (IoU-aware targets and the quality head now on by default) |
| `aux_w`, `aux_w_per_head`, `aux_class_weights`, `aux_iou_gate`, `aux_class_gate` | `aux: {w, per_head, class_weights, iou_gate, class_gate}` |
| `val_interval`, `val_imgsz`, `conf_thres`, `max_det`, `val_group_by`, `best_key` | `val: {interval, imgsz, conf_thres, max_det, group_by, best_key}` |
| `flip_prob`, `min_scale`, `max_scale`, `train_aug` (YAML) | `aug: {...}` |
| `accum`, `amp_dtype`, `tf32`, `prefetch`, `letterbox`, `ddp` | removed (from `nominal_batch`; bf16 where supported; always on) |

Removed options: `box_head`, `deep_supervision=False`, `hires_*`, `aux_balance`, `aux_w_warmup`, the gradient probe.

### Several photos of one subject

`multiview` is a post-training on **real** sets (images with `subject_id`, annotations with `instance_id`):
`{xview, matching, match_w, gate, trainable, sets, val_sets}`. `xview` and `matching` are each optional: the matching
head trains without cross-view attention too. `trainable` takes the presets `new` and `query_blocks`, or a dict.
New: `sets.groups` (an image field) trains on the fixed groups of photos an application predicts together, each once
per epoch, with a `sets.p_random` share of random sets; validation scores those groups.

Removed: synthetic sets (`sets.cases`, distractors, mirrored copies, `p_subject`, `focus`), the `real` sub-section (the
run's own data is the sets' data), the refiner, view types, `xview.keys`, `xview_scale`, the InfoNCE and dustbin
matching losses (sigmoid only), `match_dim` / `match_residual` / `match_tau` (a residual head at the hidden size),
`match_neg_conf` (the inference threshold), `match_hard_*`, `linked_w`, `consistency_*`, `harm_w`, `val_synthetic`,
per-part `val_interval`. The metrics are `val/sets/...` (was `val/real/...`); the link sources are `match` and `reid`.

### Inference and API

- `EoMT.match()` is the one linking entry point, for any number of photos (`infer_match` is gone);
  `predict_subject(identities=True)` links in code. The grouping modes `partition` / `anchor` are gone (`groups=`).
- `predict()` batches (`batch=8`), decodes in the background, streams (`stream=True`) and runs in bf16 by default.
- `val()` defaults to the checkpoint's own validation data.
- Tracking moved to `examples/track.py`; int8 compression and the auxiliary box head were removed.
- Checkpoints load with `weights_only=True` and strictly; `eomt.migrate_checkpoint` upgrades 2.x ones.
- Messages go through the standard `eomt` logger (stdout, INFO) instead of `print`:
  `logging.getLogger("eomt").setLevel(logging.WARNING)` silences them.

### Fixes

- Unaugmented validation sets are placed as inference letterboxes the photos (they were placed at random): the stored
  link threshold is calibrated on the inputs inference sees, and fixed sets read back reproduce the trainer's numbers.
- Validation runs in bf16 like training and inference (it ran in fp16), in PyTorch's default numerics.
- Thin or tiny instances are no longer dropped from the set validation's ground truth.
- `last.pt` is written before validating; a resumed run reads the best so far from `best.pt` too.
- No GPU synchronisation per forward pass (masked-attention probabilities) or per training step; the final matching is
  solved once per step; `predict()` keeps no full-resolution float copies of the masks.
