"""``optim.freeze_blocks``: the frozen blocks never move (the rest trains), and its default per model size."""

from __future__ import annotations

import pytest
import torch

from test_recipe import _mini_coco

FROZEN = ("eomt.embeddings.", "eomt.layers.0.", "eomt.layers.1.", "eomt.layers.2.")


def _run(tmp_path, img_dir, jf, name, epochs, freeze=0, **over):
    from eomt.engine.train import train

    kw = dict(train_images=str(img_dir), train_json=str(jf), val_images=None, val_json=None, size="s", imgsz=112,
              epochs=epochs, batch=1, nominal_batch=1, workers=0, device="cpu", amp=False, pretrained=False, seed=0,
              optim={"warmup_steps": (1, 1), "freeze_blocks": freeze}, project=str(tmp_path / "runs"), name=name)
    res = train(**{**kw, **over})
    return torch.load(res["last"], weights_only=True)["model"]


def test_freeze_blocks_never_moves_the_frozen_blocks(tmp_path):
    img_dir, jf = _mini_coco(tmp_path)
    # the same seed builds the same start: a frozen tensor is the same after 1 and 2 epochs, a trained one is not
    f1, f2 = (_run(tmp_path, img_dir, jf, f"f{e}", e, freeze=3) for e in (1, 2))
    frozen = [k for k in f1 if k.startswith(FROZEN) and f1[k].is_floating_point()]
    assert frozen and all(torch.equal(f1[k], f2[k]) for k in frozen)
    assert any(not torch.equal(f1[k], f2[k]) for k in f1 if k.startswith("eomt.layers.11."))
    # by default a ViT-S freezes nothing: block 0 does train
    p1, p2 = (_run(tmp_path, img_dir, jf, f"p{e}", e, freeze=None) for e in (1, 2))
    assert any(not torch.equal(p1[k], p2[k]) for k in p1 if k.startswith("eomt.layers.0."))
    with pytest.raises(ValueError, match="freeze_blocks"):
        _run(tmp_path, img_dir, jf, "bad", 1, freeze=99)


def test_freeze_blocks_default():
    """Unset: 8 on a ViT-L, none on S / B or for a multi-view post-training; a resume keeps its run's (none for a run
    from before the option), so its optimizer state still fits. A slimmed model, the same share of the blocks it has left."""
    from eomt.engine.train import _default_freeze_blocks as default

    assert [default(s, False, None) for s in ("l", "b", "s")] == [8, 0, 0]
    assert default("l", True, None) == 0
    assert default("l", False, {"run_config": {"optim": {"lr0": 1e-4}}}) == 0
    assert default("l", False, {"run_config": {"optim": {"freeze_blocks": 12}}}) == 12
    assert [default("l", False, None, {"layers": [4096] * n}) for n in (24, 21, 11)] == [8, 6, 2]
    assert default("l", False, None, {"fpn_blocks": [0, 3]}) == 8
