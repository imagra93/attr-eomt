"""CPU, no-network smoke tests for the high-level :class:`eomt.EoMT` interface."""

from __future__ import annotations

import gc
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from eomt import EoMT, EoMTModel, summarize_checkpoint
from eomt.serialization import load_raw

IMGSZ = 140  # 14 * 10 -> tiny patch grid keeps the test fast
NC = 3


def test_init_from_size_builds_lazily():
    """``EoMT(size)`` defers building (and the DINOv2 load) until the model is used."""
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ)
    assert m.size == "s"
    assert m._model is None  # not built yet
    model = m.model  # triggers the lazy build
    assert isinstance(model, EoMTModel) and model.nc == NC


def test_init_rejects_unknown_spec():
    with pytest.raises(ValueError):
        EoMT("xl")  # neither a known size nor an existing checkpoint


def test_save_reload_and_predict_roundtrip(tmp_path):
    """save() writes a self-describing ckpt; EoMT(path) reloads it and predict() runs."""
    torch.manual_seed(0)
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ)
    ckpt = tmp_path / "m.pt"
    m.save(ckpt)

    reloaded = EoMT(ckpt, device="cpu")
    assert reloaded.size == "s" and reloaded.model.nc == NC

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.fromarray(np.random.randint(0, 255, (60, 80, 3), dtype=np.uint8)).save(img_dir / "a.png")

    out_dir = tmp_path / "out"
    results = reloaded.predict(img_dir, plot=True, save=str(out_dir), conf_thres=0.0)
    assert len(results) == 1
    r = results[0]
    assert {"num_detections", "boxes", "scores", "classes", "masks"} <= set(r)
    assert "plot_path" in r and (out_dir / "a.png").is_file() and "plot" not in r   # saved, not held in memory
    # streamed, the same results one at a time
    streamed = list(reloaded.predict(img_dir, conf_thres=0.0, stream=True))
    assert len(streamed) == 1 and torch.equal(streamed[0]["scores"], r["scores"])


def test_checkpoint_carries_norm_metadata(tmp_path):
    """save() records normalization + patch size so preprocessing is reproducible."""
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ)
    ckpt = tmp_path / "m.pt"
    m.save(ckpt)

    raw = load_raw(ckpt)
    assert raw["patch_size"] == 14
    assert [round(x, 3) for x in raw["norm_mean"]] == [0.485, 0.456, 0.406]
    assert [round(x, 3) for x in raw["norm_std"]] == [0.229, 0.224, 0.225]

    summary = summarize_checkpoint(ckpt)
    assert summary["size"] == "s" and summary["nc"] == NC and summary["imgsz"] == IMGSZ
    assert summary["norm_mean"] and summary["num_tensors"] > 0

    # Reload restores the normalization onto the model.
    reloaded = EoMT(ckpt, device="cpu")
    assert tuple(round(x, 3) for x in reloaded.model.pixel_mean) == (0.485, 0.456, 0.406)


def _write_photos(tmp_path, sizes):
    """A folder of random photos of differing sizes (exercises letterbox + panels)."""
    import numpy as np
    from PIL import Image

    d = tmp_path / "photos"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i, (w, h) in enumerate(sizes):
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype="uint8"), "RGB").save(
            d / f"{i:02d}.png"
        )
    return d


def test_match_roundtrip(tmp_path):
    import json

    from PIL import Image

    src = _write_photos(tmp_path, [(60, 80), (80, 60), (50, 50)])
    out = tmp_path / "run"
    model = EoMT("s", device="cpu", nc=3, imgsz=140, pretrained=False)
    result = model.match(src, plot=True, save=str(out), conf_thres=0.0, max_det=4, panel_size=96)

    assert result["num_images"] == 3 and len(result["images"]) == 3
    for i, res in enumerate(result["images"]):
        n = res["num_detections"]
        assert res["image_index"] == i
        assert len(res["query_idx"]) == len(res["embed"]) == len(res["identity_ids"]) == n
        assert "masks" not in res  # keep_masks defaults off
        if n:
            # ``embed`` is the RAW per-query embedding: normalization (and optional
            # centering) belong to the similarity step, which needs the raw vectors.
            assert res["embed"].dtype is torch.float32
            assert (res["embed"].norm(dim=-1) > 0).all()
            from eomt.reid import l2_normalize
            assert torch.allclose(
                l2_normalize(res["embed"]).norm(dim=-1), torch.ones(n), atol=1e-4
            )

    # Every identity holds at most one instance per photo.
    for rec in result["identities"]:
        photos = [m["image_index"] for m in rec["members"]]
        assert len(photos) == len(set(photos))

    # The summary half must be JSON-able: no tensor may have leaked into it.
    summary = json.loads(Path(result["summary_path"]).read_text())
    assert summary["num_identities"] == result["num_identities"]
    assert summary["config"]["group_by"] == ["class"]
    assert set(summary) >= {"diagnostics", "identities", "matches", "config"}
    Image.open(result["plot_path"]).close()


def test_match_rejects_unknown_group_by(tmp_path):
    src = _write_photos(tmp_path, [(40, 40), (40, 40)])
    model = EoMT("s", device="cpu", nc=3, imgsz=140, pretrained=False)
    # Must raise on the typo before any forward runs (this model has no aux heads,
    # which doubles as the "group_by on an aux-less checkpoint" case).
    with pytest.raises(ValueError, match="Unknown group_by key"):
        model.match(src, plot=False, save=None, group_by=("class", "colour"))
    # "class" alone is always valid.
    model.match(src, plot=False, save=None, conf_thres=0.0, max_det=2)


def test_chain_links_report_the_true_similarity_of_a_transitive_link():
    # An identity built from a-c and b-c puts a next to b in panel order, but that
    # cut was never matched directly. Defaulting it to 0.0 would clamp to hairline
    # under sim_range=(sim_thres, 1.0) and paint a confidently linked pair as a
    # barely-made match; the real cosine is what gets drawn.
    from eomt.engine.match import _links_for
    from eomt.reid import cluster, pairwise_matches

    sim = torch.tensor([[1.0, 0.50, 0.95], [0.50, 1.0, 0.90], [0.95, 0.90, 1.0]])
    photo = torch.tensor([0, 1, 2])
    pairs = pairwise_matches(sim, photo, [(0,)] * 3, sim_thres=0.6)
    identity, pairs = cluster(pairs, sim, photo, num_instances=3, sim_thres=0.6)
    assert len(set(identity.tolist())) == 1  # all three are one identity

    accepted = [p for p in pairs if p["accepted"]]
    assert {(p["a"], p["b"]) for p in accepted} == {(0, 2), (1, 2)}  # 0-1 never was
    origin = [(0, 0), (1, 0), (2, 0)]
    drawn = {
        (a["a_panel"], a["b_panel"]): a["similarity"]
        for a in _links_for("chain", accepted, origin, identity, sim)
    }
    assert drawn[(0, 1)] == pytest.approx(0.50, abs=1e-5)  # not 0.0
    assert drawn[(1, 2)] == pytest.approx(0.90, abs=1e-5)


def test_match_single_photo_and_empty_source(tmp_path):
    src = _write_photos(tmp_path, [(48, 48)])
    model = EoMT("s", device="cpu", nc=3, imgsz=140, pretrained=False)
    with pytest.warns(UserWarning, match="single photo"):
        result = model.match(src, plot=False, save=None, conf_thres=0.0, max_det=3)
    assert result["matches"] == []
    assert result["num_identities"] == result["images"][0]["num_detections"]

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="No images found"):
        model.match(empty, plot=False, save=None)


def test_resume_needs_a_checkpoint_and_val_needs_data(tmp_path):
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ)
    with pytest.raises(ValueError, match="resume=True"):
        m.train(data="coco", resume=True)   # raised before the data is resolved (no download)
    with pytest.raises(ValueError, match="no validation data"):
        m.val()


def test_save_in_bf16_halves_the_weights_and_keeps_what_the_checkpoint_records(tmp_path):
    from eomt.serialization import save_checkpoint, wrap_checkpoint

    torch.manual_seed(0)
    m = EoMT("s", device="cpu", pretrained=False, nc=NC, imgsz=IMGSZ)
    src = tmp_path / "src.pt"
    save_checkpoint(wrap_checkpoint(m.model.state_dict(), size="s", nc=NC, imgsz=IMGSZ, inference={"conf_thres": 0.4},
                                    run_config={"epochs": 3}, epoch=2, metrics={"val/segm/mAP": 0.5},
                                    best_key="segm/mAP"), src)
    loaded = EoMT(src, device="cpu")
    out = tmp_path / "bf16.pt"
    loaded.save(out, dtype="bf16")
    raw = load_raw(out)
    assert raw["model"]["eomt.class_predictor.weight"].dtype == torch.bfloat16
    assert raw["model"]["eomt.layernorm.weight"].dtype == torch.float32  # norms stay fp32
    assert raw["dtype"] == "bf16" and raw["inference"] == {"conf_thres": 0.4} and raw["epoch"] == 2
    assert raw["run_config"] == {"epochs": 3} and raw["best_key"] == "segm/mAP"
    assert out.stat().st_size < 0.6 * src.stat().st_size
    back = EoMT(out, device="cpu").model
    w = loaded.model.state_dict()["eomt.class_predictor.weight"]
    assert back.state_dict()["eomt.class_predictor.weight"].dtype == torch.float32
    assert torch.allclose(back.state_dict()["eomt.class_predictor.weight"], w, rtol=1e-2, atol=1e-3)


def test_compile_with_torch_runs_a_lighter_copy_and_uncompile_takes_it_back(tmp_path, monkeypatch, capsys):
    """``compile("torch")``: the same predictions from a copy with fewer operations, through torch.compile (here its CPU graph
    capture alone), a warm-up on the inputs asked for; the model itself untouched, and plain PyTorch again after
    ``uncompile`` or where the copy strays."""
    from eomt.engine import fast

    torch.manual_seed(0)
    m = EoMT("s", pretrained=False, nc=3, imgsz=112, device="cpu", fpn_scales=(2.0, 1.0, 0.5), xview={"max_views": 3},
             detail_branch={"width": 16, "fine": True, "upscale": True, "deform": True})
    m.model.rect = True
    for p in m.model.parameters():  # no module left at the zeros it starts from: each one counts
        p.data += 0.02 * torch.randn_like(p)
    x, sets = torch.randn(3, 3, 84, 112), {"set_ids": torch.tensor([0, 0, 1])}
    built, state = [], {k: v.clone() for k, v in m.model.state_dict().items()}
    copies, fused = [], fast.fused
    monkeypatch.setattr(fast, "fused", lambda net: (copies.append(weakref.ref((got := fused(net)).eomt.layers[0])), got)[1])
    real = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: built.append(1) or real(fn, **{**kw, "backend": "eager"}))

    def close(a, b):
        for k in ("class_queries_logits", "masks_queries_logits", "query_embed", "photo_embed"):
            torch.testing.assert_close(a[k], b[k], atol=1e-3, rtol=1e-3)

    with torch.no_grad():
        before, together = m.model(x), m.model(x, **sets)
        report = m.compile("torch", batch=4)
        n = len(built)
        assert n > len(m.model.eomt.layers) and report["gap"] < 1e-3
        # the graphs are those of a photo as predict gives it, in every shape: the first ones build none (the blocks that
        # read the pixels, those of the detail branch, have the strides of their input in their graphs)
        graphs = torch._dynamo.utils.counters["stats"]
        ready = graphs["unique_graphs"]
        photos = [np.zeros((*hw, 3), dtype=np.uint8) for hw in ((90, 120), (120, 90), (100, 100))]
        for photo in photos:
            m.predict(photo)
        m.predict([photos[0]] * 4)
        assert graphs["unique_graphs"] == ready > 0
        # one photo, and the largest and smallest batch, in each shape of a model of rectangular inputs
        assert report["passes"] == [(b, *hw) for bs in ((1,), (4, 2)) for hw in ((84, 112), (112, 84), (112, 112)) for b in bs]
        close(m.model(x), before)
        close(m.model(x, trunk=m.model.eomt.encode_trunk(x), **sets), together)
        assert all(b._compiled_call_impl is None for b in m.model.modules())
        assert all(torch.equal(v, state[k]) for k, v in m.model.state_dict().items())  # what is saved is the model
    assert m.model.train()(x)["class_queries_logits"].requires_grad  # and what trains
    m.model.eval()
    monkeypatch.setattr(fast, "compile_error", lambda dev: "RuntimeError: no Triton here")
    gc.disable()
    m.uncompile()
    gc.enable()
    assert copies[0]() is None  # the copy goes at once, with its memory
    with torch.no_grad():
        assert torch.equal(m.model(x)["masks_queries_logits"], before["masks_queries_logits"])
        assert m.compile("torch")["passes"] and "no Triton here" in capsys.readouterr().out
        close(m.model(x), before)
        assert len(built) == n and "forward" in m.model.__dict__
        monkeypatch.setattr(fast, "MAX_GAP", -1.0)
        assert m.compile("torch")["passes"] == [] and "forward" not in m.model.__dict__  # it strays: as before
    with pytest.raises(ValueError, match="backend"):
        m.compile("onnx")
