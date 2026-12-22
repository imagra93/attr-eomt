"""Rectangular inputs (``train(rect=True)``): each photo in its own shape, not in a padded square, from the training
batches to the prediction (CPU, no network)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

from eomt import EoMT, build_model
from eomt.data import CocoInstanceSeg, CocoValImages, collate_train
from eomt.data.transforms import build_val_transform
from eomt.engine import batches as engine_batches
from eomt.engine.batches import Batches
from eomt.engine.predict import predict_batch, predict_set
from eomt.engine.train import check_train, train
from eomt.engine.validate import evaluate
from eomt.model import NO_MASK, _Photos, _places
from eomt.postprocess import masks_to_original
from eomt.preprocess import preprocess_numpy, rect_canvas, rect_inputs
from eomt.serialization import load_model, summarize_checkpoint

IMGSZ = 112
SHAPES = [(60, 80), (80, 60), (45, 80), (64, 64), (60, 80), (30, 80)]  # (h, w) of the photos, in turn


def _photo(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def _data(root, n=13):
    """``n`` photos of :data:`SHAPES`, each with two rectangles."""
    (root / "images").mkdir(parents=True)
    images, anns = [], []
    for i in range(n):
        h, w = SHAPES[i % len(SHAPES)]
        Image.fromarray(_photo(h, w, i)).save(root / "images" / f"{i}.png")
        images.append({"id": i + 1, "file_name": f"{i}.png", "width": w, "height": h})
        for k in range(2):
            x, y, bw, bh = 4 + k * w // 2, 6, w // 3, h // 2
            anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": 1 + k, "iscrowd": 0, "bbox": [x, y, bw, bh],
                         "area": bw * bh, "segmentation": [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]})
    (root / "data.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": [
        {"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}))
    return root / "images", root / "data.json"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return _data(tmp_path_factory.mktemp("rect"))


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=IMGSZ, fpn_scales=[2.0, 1.0, 0.5],
                    detail_branch={"width": 16, "fine": True, "deform": True, "upscale": True}).eval()
    m.rect = True
    return m


@pytest.mark.parametrize("imgsz", [112, 644, 756, 770])
def test_the_canvas_holds_the_photo_in_few_shapes(imgsz):
    shapes = set()
    for h, w in [(3, 4), (768, 1024), (576, 1024), (1024, 576), (100, 100), (1000, 999), (100, 1000), (683, 1024), (461, 1024)]:
        ch, cw = rect_canvas(h, w, imgsz)
        content = preprocess_numpy(np.zeros((h, w, 3), np.uint8), imgsz, letterbox=True)[1]["content_hw"]
        assert content[0] <= ch <= imgsz and content[1] <= cw <= imgsz and max(ch, cw) == imgsz
        assert min(ch, cw) % 28 == 0 or min(ch, cw) == imgsz  # what the pyramid's levels divide
        shapes.add((ch, cw))
    assert rect_canvas(768, 1024, 644) == (504, 644) and rect_canvas(1024, 576, 644) == (644, 364)
    assert rect_canvas(1, 1, imgsz) == (imgsz, imgsz) and len(shapes) <= 5


def test_a_patch_keeps_its_position_embedding(model):
    emb = model.eomt.embeddings
    for side in (IMGSZ // 14, 12):  # the trained grid, and an interpolated one
        square = emb.positions((side, side))[0].view(side, side, -1)
        assert torch.equal(emb.positions((6, side))[0].view(6, side, -1), square[:6])
        assert torch.equal(emb.positions((side, 6))[0].view(side, 6, -1), square[:, :6])


def test_a_photos_result_does_not_depend_on_the_photos_beside_it(model):
    photos = [_photo(h, w, i) for i, (h, w) in enumerate(SHAPES)]
    seen = []
    hook = model.register_forward_pre_hook(lambda _, args: seen.append(tuple(args[0].shape)))
    kw = dict(device="cpu", imgsz=IMGSZ, conf_thres=0.0, max_det=20, amp=False)
    together = predict_batch(model, photos, **kw)
    assert sorted(seen) == [(1, 3, 112, 84), (1, 3, 112, 112), (4, 3, 84, 112)]  # one forward per shape
    for photo, res in zip(photos, together):
        alone = predict_batch(model, [photo], **kw)[0]
        assert res["masks"].shape[1:] == photo.shape[:2] and torch.equal(res["query_idx"], alone["query_idx"])
        assert torch.allclose(res["scores"], alone["scores"], atol=1e-5)
        assert (res["masks"] != alone["masks"]).float().mean() < 1e-3
    seen.clear()
    subject = predict_set(model, photos, **kw)  # no cross-view sublayers: as each photo alone
    assert len(seen) == 3 and all(torch.equal(r["masks"], t["masks"]) for r, t in zip(subject, together))
    seen.clear()
    model.rect = False  # any other model: one square batch
    predict_batch(model, photos, **kw)
    model.rect = True
    hook.remove()
    assert seen == [(len(photos), 3, IMGSZ, IMGSZ)]


@pytest.mark.parametrize("hw", SHAPES)
def test_masks_come_back_to_the_photo_as_from_the_square(model, hw):
    h, w = hw
    chw, meta = preprocess_numpy(_photo(h, w), IMGSZ, letterbox=True)
    ((_, x, (cut,)),) = rect_inputs(torch.from_numpy(chw)[None], [meta], model)
    ch, cw = cut["canvas_hw"]
    assert torch.equal(x[0], torch.from_numpy(chw)[:, :ch, :cw]) and x.shape[-2:] == (ch, cw)
    yy, xx = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
    logits = (4 - ((yy - 6) ** 2 + (xx - 7) ** 2).sqrt())[None]  # a disc on the square's grid of masks, 3.5 px cells
    square = masks_to_original(logits, h, w, meta, 0.5)
    rect = masks_to_original(logits[:, :ch * 32 // IMGSZ, :cw * 32 // IMGSZ], h, w, cut, 0.5)
    assert square.any() and torch.equal(square, rect)


def test_the_batches_hold_photos_of_one_shape(data, monkeypatch):
    ds = CocoInstanceSeg(*data, imgsz=IMGSZ, rect=True)
    canvas = np.repeat(ds.canvas, 40, axis=0)
    ranks = []
    for r in range(2):
        monkeypatch.setattr(engine_batches, "world_size", lambda: 2)
        monkeypatch.setattr(engine_batches, "rank", lambda r=r: r)
        ranks.append(Batches(len(canvas), 4, seed=1, drop_last=True, shapes=canvas.tolist()))
        ranks[-1].got = [[i for _, i, _ in b] for b in ranks[-1]]
    a, b = (r.got for r in ranks)
    assert len(a) == len(b) == len(ranks[0]) == len(canvas) // 8
    seen = [i for x in a + b for i in x]
    assert len(seen) == len(set(seen)) == 8 * len(a)  # each photo once, the last incomplete step dropped
    shapes = [{tuple(canvas[i]) for i in x + y} for x, y in zip(a, b)]  # of a step, on both GPUs
    assert sum(len(s) > 1 for s in shapes) <= len({tuple(c) for c in canvas.tolist()})
    area = [max(h for h, _ in s) * max(w for _, w in s) for s in shapes]
    assert area[0] == max(area) > min(area)  # the largest first: what does not fit in memory says so at once
    monkeypatch.setattr(engine_batches, "rank", lambda: 0)
    assert [[i for _, i, _ in x] for x in ranks[0]] == a  # the same epoch again (a resume)
    ranks[0].epoch = 1
    assert [[i for _, i, _ in x] for x in ranks[0]] != a
    # fewer photos than a batch: one step, with something for every process
    one = Batches(1, 4, seed=1, drop_last=False, shapes=canvas[:1].tolist())
    assert len(one) == 1 and list(one) == [[(0, 0, 0)]]


def test_the_training_samples_are_the_squares_without_their_padding(data):
    kw = dict(imgsz=IMGSZ, transform=build_val_transform(IMGSZ))
    rect, square = CocoInstanceSeg(*data, **kw, rect=True), CocoInstanceSeg(*data, **kw)
    for i in range(len(rect)):
        (x, m, *_), (xs, ms, *_), (h, w) = rect[i], square[i], rect.canvas[i]
        assert x.shape == (3, h, w) and torch.equal(x, xs[:, :h, :w]) and torch.equal(m, ms[:, :h, :w])
        assert m.sum() == ms.sum()  # nothing of the photo is lost
    aug = {"mosaic_prob": 0.3, "mixup_prob": 0.3, "copy_paste_prob": 0.5, "zoom_prob": 0.3, "rot90_prob": 0.5}
    for ds in (CocoInstanceSeg(*data, imgsz=IMGSZ, rect=True, aug=aug), CocoInstanceSeg(*data, imgsz=IMGSZ, rect=True)):
        for i in range(len(ds)):
            x, m, c, _ = ds[i]
            assert x.shape == (3, *ds.canvas[i]) and m.shape == (len(c), *ds.canvas[i])
        x, m, *_ = collate_train([ds[i] for i in range(3)])  # a batch of several shapes: padded
        assert x.shape == (3, 3, IMGSZ, IMGSZ) and all(k.shape[1:] == (IMGSZ, IMGSZ) for k in m)
        assert float(x[0, :, 84:].abs().sum()) == 0
        assert {tuple(v) for v in ds.at_imgsz(224).canvas} == {(168, 224), (224, 168), (140, 224), (224, 224)}


def test_a_training_keeps_its_shape_in_the_checkpoint_and_the_evaluation(data, tmp_path):
    kw = dict(train_images=str(data[0]), train_json=str(data[1]), val_images=str(data[0]), val_json=str(data[1]), size="s",
              imgsz=IMGSZ, batch=2, nominal_batch=2, workers=0, device="cpu", amp=False, pretrained=False, seed=0,
              optim={"warmup_steps": (1, 1)}, project=str(tmp_path), name="r")
    res = train(**kw, epochs=2, stop_after_epochs=1)  # a new model: on by itself
    first = load_model(res["last"], device="cpu")
    assert first.rect and summarize_checkpoint(res["last"])["rect"]
    res = train(**{**kw, "epochs": 2}, resume=res["last"], rect=False)  # a resume keeps the run's own
    m = load_model(res["final"], device="cpu")
    square = train(**{**kw, "name": "s"}, epochs=1, rect=False)["final"]
    assert m.rect and not load_model(square, device="cpu").rect
    for start in (res["final"], square):  # a warm start, as its checkpoint was trained
        assert load_model(train(**{**kw, "name": "w"}, epochs=1, init_weights=start)["final"], device="cpu").rect is (start != square)
    api = EoMT(res["final"], device="cpu")
    api.save(tmp_path / "again.pt")
    assert load_model(tmp_path / "again.pt", device="cpu").rect
    assert api.predict(_photo(45, 80), conf_thres=0.0)[0]["masks"].shape[1:] == (45, 80)
    ds = CocoValImages(*data, imgsz=IMGSZ)
    shapes = set()
    m.register_forward_pre_hook(lambda _, args: shapes.add(tuple(args[0].shape[-2:])))
    a, b = (evaluate(m, ds, device="cpu", batch_size=n, num_workers=0, verbose=False) for n in (1, 5))
    assert shapes == {(84, 112), (112, 84), (112, 112)}
    assert a.pop("photo/conf") == pytest.approx(b.pop("photo/conf"), abs=1e-5) and str(a) == str(b)  # a score, not a count


def test_a_batch_of_several_shapes_gives_what_each_photo_gives_alone(model):
    canvas = [(84, 112), (112, 84), (112, 112), (84, 112)]
    x = torch.randn(4, 3, IMGSZ, IMGSZ)  # past a photo's canvas there is noise: nothing may see it
    with torch.no_grad():
        out, trunk = model(x, canvas=canvas), model.eomt.encode_trunk(x, canvas)
        again = model(x, canvas=canvas, trunk=trunk)
        assert [len(t) for t in trunk] == [2, 1, 1] and torch.equal(again["masks_queries_logits"], out["masks_queries_logits"])
        for b, (h, w) in enumerate(canvas):
            alone, masks = model(x[b:b + 1, :, :h, :w]), out["masks_queries_logits"][b].clone()
            mh, mw = alone["masks_queries_logits"].shape[-2:]
            assert masks.shape[-2:] == (64, 64) and (mh, mw) == (h * 64 // 112, w * 64 // 112)
            assert torch.allclose(masks[:, :mh, :mw], alone["masks_queries_logits"][0], atol=1e-4)
            masks[:, :mh, :mw] = NO_MASK
            assert (masks == NO_MASK).all()
            for k in ("class_queries_logits", "query_embed", "photo_embed"):
                assert torch.allclose(out[k][b], alone[k][0], atol=1e-4), k
        # one shape, smaller than the batch
        same = model(x[:2], canvas=[(84, 112)] * 2)["masks_queries_logits"]
        assert torch.equal(same[:, :, :48], model(x[:2, :, :84])["masks_queries_logits"]) and (same[:, :, 48:] == NO_MASK).all()


def test_the_photos_of_a_set_read_each_other_whatever_their_shapes():
    """The cross-view sublayer on photos of two shapes against its definition, photo by photo: its queries and pooled
    patches attend to every token of the others. And the whole model: what a photo of a set gives does not depend on the
    padding or on its place in the batch."""
    torch.manual_seed(0)
    m = build_model("s", nc=2, imgsz=IMGSZ, fpn_scales=[2.0, 1.0, 0.5], xview={"max_views": 4, "trunk": [7]}, matcher={},
                    detail_branch={"width": 16, "fine": True, "deform": True, "upscale": True}).eval()
    m.init_xview()
    for sub in (*m.eomt.xview, *m.eomt.xview_trunk.values()):
        for gate in (sub.gate, sub.patch_gate):
            if gate is not None:
                torch.nn.init.normal_(gate.weight, std=0.02)
                torch.nn.init.constant_(gate.bias, 0.3)
    block, a = m.eomt.xview[0], m.eomt.xview[0].attention
    nq, prefix, d = m.config.num_queries, m.eomt.embeddings.num_prefix_tokens, m.config.hidden_size
    x, canvas = torch.randn(4, 3, IMGSZ, IMGSZ), [(84, 112), (112, 84), (84, 112), (112, 112)]
    shapes = _Photos.of(x, canvas, 14)
    grids = [p.grid for p in shapes]
    assert [p.rows for p in shapes] == [[0, 2], [1], [3]] and grids == [(6, 8), (8, 6), (8, 8)]
    hidden = [torch.randn(len(p.rows), nq + prefix + p.grid[0] * p.grid[1], d) for p in shapes]
    of = {b: (s, r) for s, p in enumerate(shapes) for r, b in enumerate(p.rows)}
    heads = lambda t: t.view(1, -1, a.num_heads, a.head_dim).transpose(1, 2)  # noqa: E731
    with torch.no_grad():
        out = block(hidden, grids, _places([[2, 0, 1]], shapes, "cpu"), nq, prefix)
        for b in range(3):
            (s, r), others = of[b], [of[j] for j in range(3) if j != b]
            own, grid = block.norm(hidden[s][r]), grids[s]
            pooled = F.avg_pool2d(own[nq + prefix:].T.view(1, d, *grid), 2)
            rows = torch.cat((own[:nq], pooled.flatten(2)[0].T))
            seen = torch.cat([block.norm(hidden[i][j]) for i, j in others])
            read = F.scaled_dot_product_attention(heads(a.q_proj(rows)), heads(a.k_proj(seen)), heads(a.v_proj(seen)))
            gate = torch.cat((block.gate(rows[:nq]), block.patch_gate(rows[nq:]))).tanh().T[None, :, :, None]
            upd = a.out_proj((read * gate).transpose(1, 2).reshape(-1, d))
            spread = F.interpolate(upd[nq:].T.view(1, d, *pooled.shape[-2:]), size=grid, mode="nearest")
            want = hidden[s][r] + torch.cat((upd[:nq], torch.zeros(prefix, d), spread.flatten(2)[0].T))
            assert torch.allclose(out[s][r], want, atol=1e-5)
        assert torch.equal(out[2], hidden[2])  # a photo of no set
        ids, order = torch.tensor([0, 0, 0, 1]), torch.tensor([3, 1, 2, 0])
        got = m(x, set_ids=ids, canvas=canvas)
        noise = x.clone()
        for b, (h, w) in enumerate(canvas):
            noise[b, :, h:], noise[b, :, :, w:] = 7.0, 7.0
        moved = m(noise[order], set_ids=ids[order], canvas=[canvas[i] for i in order])
        apart = m(x, set_ids=torch.arange(4), canvas=canvas)
    for k in ("masks_queries_logits", "class_queries_logits", "photo_embed"):
        assert torch.allclose(moved[k], got[k][order], atol=1e-3), k
        assert torch.allclose(apart[k][3], got[k][3], atol=1e-4) and not torch.allclose(apart[k][0], got[k][0], atol=1e-2)


def test_what_takes_square_inputs_says_so(data):
    kw = dict(train_images=str(data[0]), train_json=str(data[1]))
    assert check_train(**kw)["rect"] is True and check_train(**kw, rect=False)["rect"] is False
    for own in ({"family": "detect"}, {"train_transform": lambda *a: a}):
        assert check_train(**kw, **own)["rect"] is False  # square by itself
    for bad in ({"family": "detect"}, {"train_transform": lambda *a: a}):
        with pytest.raises(ValueError, match="rect"):
            check_train(**kw, **bad, rect=True)
