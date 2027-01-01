"""predict()'s pipeline: files decoded by torchvision and preprocessed on the GPU (the same input as PIL's, bit for
bit), one prefetch job per photo (results in order), and staged copies to the CPU (results never share memory).
The CPU parts run anywhere; the GPU parts are skipped without CUDA."""

from __future__ import annotations

import importlib
import random
import time

import numpy as np
import pytest
import torch
from PIL import Image

from eomt import EoMT
from eomt.preprocess import decode_image, open_image, preprocess_numpy, preprocess_torch, read_image

P = importlib.import_module("eomt.engine.predict")  # the module (eomt.engine.predict is also the function's name)

IMGSZ = 140
NC = 3
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]
MEAN, STD = (0.5, 0.4, 0.3), (0.2, 0.3, 0.25)


def _photo(h=150, w=211, seed=0) -> Image.Image:
    """A photo-like image (smooth, with edges), whose sides are not multiples of the JPEG blocks."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    arr = np.stack([(x * 255 // w), (y * 255 // h), ((x + y) % 64) * 4], -1) + rng.integers(0, 40, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _exif(orientation: int) -> Image.Exif:
    ex = Image.Exif()
    ex[0x0112] = orientation
    return ex


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    """Real-format files: JPEGs of every EXIF orientation and the three subsamplings, progressive, grey, PNG (with
    EXIF), and formats left to PIL (WebP, a palette PNG, CMYK JPEG)."""
    d = tmp_path_factory.mktemp("photos")
    base, files = _photo(), []
    for o in range(1, 9):
        base.save(d / f"o{o}.jpg", quality=90, exif=_exif(o))
        files.append(d / f"o{o}.jpg")
    for ss in (0, 1, 2):
        base.save(d / f"ss{ss}.jpg", quality=95, subsampling=ss, progressive=ss == 1, exif=_exif(6))
        files.append(d / f"ss{ss}.jpg")
    extra = {"grey_o8.jpg": (base.convert("L"), {"exif": _exif(8)}), "rgb_o3.png": (base, {"exif": _exif(3)}),
             "plain.png": (base, {}), "grey.png": (base.convert("L"), {}), "o7.webp": (base, {"exif": _exif(7)}),
             "pal.png": (base.convert("P"), {}), "cmyk.jpg": (base.convert("CMYK"), {})}
    for name, (im, kw) in extra.items():
        im.save(d / name, **kw)
        files.append(d / name)
    return files


def test_torchvision_decodes_the_common_formats(photos):
    """JPEG / PNG go through torchvision (the speedup), the rest through PIL; an axis-swapping orientation swaps."""
    names = {p.name: decode_image(p) for p in photos}
    assert all(names[n] is not None for n in names if n.endswith(".jpg") and n != "cmyk.jpg")
    assert names["rgb_o3.png"] is not None and names["rgb_o3.png"][1] == 3 and names["plain.png"] is not None
    assert names["o7.webp"] is None and names["pal.png"] is None and names["cmyk.jpg"] is None
    for o in (5, 6, 7, 8):
        assert names[f"o{o}.jpg"][1] == o and read_image(photos[o - 1]).shape == (3, 211, 150)  # upright: portrait


@pytest.mark.parametrize("device", DEVICES)
def test_decoded_input_equals_pil_input(photos, device):
    """Every file's pixels are open_image's, and its preprocessed input preprocess_numpy's, bit for bit."""
    for p in photos:
        ref = open_image(p)
        x = read_image(p, device)
        assert x.dtype == torch.uint8 and np.array_equal(x.permute(1, 2, 0).cpu().numpy(), np.asarray(ref)), p.name
        for size, letterbox in ((IMGSZ, True), (98, False), (308, True)):  # downscaled, stretched, upscaled
            chw, meta = preprocess_torch(x, size, letterbox=letterbox, mean=MEAN, std=STD, device=device)
            expected, expected_meta = preprocess_numpy(ref, size, letterbox=letterbox, mean=MEAN, std=STD)
            assert meta == expected_meta and np.array_equal(chw.cpu().numpy(), expected), (p.name, size)


@pytest.mark.parametrize("hw,out", [((211, 150), (98, 98)), ((150, 211), (98, 98)), ((300, 100), (50, 50)),
                                    ((200, 200), (50, 100)), ((400, 500), (80, 300)), ((64, 64), (32, 128)),
                                    ((64, 64), (128, 32)), ((120, 160), (240, 320)), ((1000, 700), (644, 644)),
                                    ((211, 150), (140, 100)), ((37, 300), (12, 300)), ((300, 37), (300, 12))])
def test_resize_is_the_installed_pils_bit_for_bit(hw, out):
    """Pillow 13 runs its vertical pass first when the height shrinks by more than twice the width's pixels; the order
    changes the rounding between the passes, and the torch resize follows the installed Pillow's."""
    from eomt.preprocess import _pil_resize

    arr = np.random.default_rng(sum(hw) + sum(out)).integers(0, 256, (*hw, 3), dtype=np.uint8)
    pil = np.asarray(Image.fromarray(arr).resize(out[::-1], Image.BILINEAR))
    got = _pil_resize(torch.from_numpy(arr).permute(2, 0, 1).contiguous(), *out).permute(1, 2, 0).numpy()
    assert np.array_equal(got, pil)


def test_pils_pass_order_by_version():
    from eomt.preprocess import _pil_vertical_first

    assert not any(_pil_vertical_first(211, 150, 98, 98, pil_major=m) for m in (10, 11, 12))
    assert _pil_vertical_first(211, 150, 98, 98, pil_major=13)            # 113 > 2 x 52
    assert not _pil_vertical_first(200, 200, 50, 100, pil_major=13)       # 150 < 2 x 100
    assert _pil_vertical_first(64, 64, 32, 128, pil_major=13)             # the width grows
    assert not _pil_vertical_first(120, 160, 240, 320, pil_major=13)      # the height grows


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ).model
    m.pixel_mean, m.pixel_std = MEAN, STD
    return m


@CUDA
def test_predict_feeds_the_model_pil_input(photos, model):
    """The input predict() prepares on the GPU, for a file of any format (turned and resized there) or a photo in memory, is
    preprocess_numpy's."""
    m = model.to("cuda")
    stream = torch.cuda.Stream()
    try:
        for p in [*photos, _photo(97, 260), np.asarray(_photo(301, 77, seed=3))]:
            path, image, (chw, meta), size, ready = P._load_photo(p, model=m, imgsz=IMGSZ, letterbox=True,
                                                                  prepare=True, stream=stream, plot=True)
            ready.synchronize()
            ref = open_image(p) if path else p
            expected, expected_meta = preprocess_numpy(ref, IMGSZ, mean=MEAN, std=STD)
            assert chw.is_cuda and np.array_equal(chw.cpu().numpy(), expected) and meta == expected_meta, path
            assert size == P._size(ref) and np.array_equal(np.asarray(image), np.asarray(ref))  # plotted as PIL shows it
    finally:
        model.to("cpu")


@CUDA
@pytest.mark.parametrize("letterbox", [True, False])
def test_in_memory_photos_are_prepared_on_the_gpu_as_by_pil(model, letterbox):
    """predict_image / predict_batch / predict_set prepare a PIL image (any mode) or an RGB uint8 array on a CUDA
    device, with preprocess_numpy's input bit for bit; anything else stays on the CPU path."""
    photo = _photo(97, 260)
    inputs = [photo, photo.convert("L"), photo.convert("RGBA"), photo.convert("P"), np.asarray(photo),
              np.ascontiguousarray(np.asarray(photo)[::-1]), _photo(301, 77, seed=3)]
    for image in inputs:
        chw, meta = P._preprocess(model, image, IMGSZ, letterbox, "cuda")
        expected, expected_meta = P._preprocess(model, image, IMGSZ, letterbox)
        assert chw.is_cuda and meta == expected_meta
        assert np.array_equal(chw.cpu().numpy(), expected)
    with pytest.raises(TypeError):  # not uint8: the CPU path, which refuses it as before
        P._preprocess(model, np.asarray(photo).astype(np.float32), IMGSZ, letterbox, "cuda")


def _folder(tmp_path, n=11):
    """``n`` JPEGs of distinct sizes (a result's mask shape tells its photo) and mixed orientations."""
    d = tmp_path / "folder"
    d.mkdir()
    sizes = []
    for i in range(n):
        h, w = 60 + 7 * i, 90 + 3 * i
        o = (1, 6, 3, 8)[i % 4]
        _photo(h, w, seed=i).save(d / f"p{i:02d}.jpg", quality=90, exif=_exif(o))
        sizes.append((w, h) if o in (1, 3) else (h, w))  # upright (w, h)
    return d, sizes


@pytest.mark.parametrize("device", DEVICES)
def test_folder_results_keep_their_order(tmp_path, model, device, monkeypatch):
    """Photos decoded in parallel, finishing in any order, come back in the folder's order and batches: each the
    result its batch gets from PIL's photos (3.1.1's way)."""
    d, sizes = _folder(tmp_path)
    for name in ("decode_image", "open_image"):  # the jobs finish out of order
        slow = getattr(P, name)
        monkeypatch.setattr(P, name, lambda path, _f=slow: (time.sleep(random.random() * 0.05), _f(path))[1])
    m = model.to(device)
    try:
        results = P.predict(m, d, save=None, batch=4, conf_thres=0.0, max_det=5, verbose=False)
        assert [r["path"] for r in results] == [str(p) for p in sorted(d.iterdir())]
        assert [tuple(r["masks"].shape[1:][::-1]) for r in results] == sizes
        files = sorted(d.iterdir())
        expected = [{k: v.cpu() if torch.is_tensor(v) else v for k, v in r.items()}
                    for i in range(0, len(files), 4)
                    for r in P.predict_batch(m, [open_image(p) for p in files[i:i + 4]], device=torch.device(device),
                                             imgsz=IMGSZ, conf_thres=0.0, max_det=5)]
        in_memory = P.predict(m, [open_image(p) for p in files], save=None, batch=4, conf_thres=0.0, max_det=5, verbose=False)
        for p, r, same, e in zip(files, results, in_memory, expected):
            assert torch.equal(r["masks"], e["masks"]) and torch.equal(r["scores"], e["scores"]), p.name
            assert torch.equal(same["masks"], e["masks"]) and torch.equal(same["scores"], e["scores"]), p.name
        frame = open_image(files[0])  # one alone, and in a list
        e, = P.predict_batch(m, [frame], device=torch.device(device), imgsz=IMGSZ, conf_thres=0.0, max_det=5)
        for r in P.predict(m, frame, save=None, conf_thres=0.0, max_det=5) + P.predict(m, [frame], save=None, conf_thres=0.0, max_det=5):
            assert torch.equal(r["masks"], e["masks"].cpu()) and torch.equal(r["scores"], e["scores"].cpu()) and r["path"] is None
    finally:
        model.to("cpu")


@pytest.mark.parametrize("device", DEVICES)
def test_results_never_share_memory(tmp_path, model, device, monkeypatch):
    """Every result owns its tensors: none is a view of a staging buffer or of another result (kept results stay
    what they were when yielded, whatever comes after), and none is pinned."""
    monkeypatch.setattr(P, "_STAGE_BYTES", 4096)  # stage even these small masks, in many chunks
    d, _ = _folder(tmp_path, n=6)
    m = model.to(device)
    try:
        kept, snapshots = [], []
        for r in P.predict(m, d, save=None, batch=4, conf_thres=0.0, max_det=5, verbose=False, stream=True):
            kept.append(r)
            snapshots.append({k: v.clone() for k, v in r.items() if torch.is_tensor(v)})
        ptrs = [t.untyped_storage().data_ptr() for r in kept for t in r.values() if torch.is_tensor(t) and t.numel()]
        assert len(ptrs) == len(set(ptrs))
        for r, snap in zip(kept, snapshots):
            for k, v in snap.items():
                assert r[k].device.type == "cpu" and not r[k].is_pinned() and torch.equal(r[k], v), k
    finally:
        model.to("cpu")


def test_masks_travel_inside_their_boxes(monkeypatch):
    """What comes to the CPU is the masks themselves: specks at the corners, one of several pieces, an empty one."""
    whole = []
    monkeypatch.setattr(P, "_staged_cpu", lambda t: whole.append(1) or t.cpu())
    masks = torch.zeros(6, 90, 70, dtype=torch.bool)
    masks[0, 0, 0] = masks[1, -1, -1] = masks[2, 3, 60] = masks[2, 40, 65] = True
    masks[3, 20:50, 10:30] = torch.rand(30, 20) > 0.5
    masks[4] = torch.rand(90, 70) > 0.5
    assert torch.equal(P._masks_cpu(masks), masks) and torch.equal(P._masks_cpu(masks[5:]), masks[5:]) and not whole
    assert torch.equal(P._masks_cpu(masks[4:5]), masks[4:5]) and whole  # all of the photo: there is nothing to save


@CUDA
@pytest.mark.parametrize("dtype, shape", [(torch.bool, (3, 1001, 717)), (torch.float32, (5, 333)),
                                          (torch.int64, (7,)), (torch.uint8, (2, 4096))])
def test_staged_copy_equals_cpu_copy(dtype, shape, monkeypatch):
    """The chunked copy through the pinned buffers is ``.cpu()``: any dtype, chunk boundary or tail, a strided input,
    and a fresh tensor each call."""
    monkeypatch.setattr(P, "_STAGE_BYTES", 1000)
    t = (torch.rand(shape, device="cuda") * 100).to(dtype)
    for src in (t, t.transpose(0, -1)):
        a, b = P._staged_cpu(src), P._staged_cpu(src)
        assert torch.equal(a, src.cpu()) and a.shape == src.shape and a.dtype == dtype
        assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr() and not a.is_pinned()
