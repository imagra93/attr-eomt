"""encode_masks (run lengths found where the masks are) gives byte for byte pycocotools' encode."""

import numpy as np
import pytest
import torch
from pycocotools import mask as mask_utils

from eomt.engine import validate
from eomt.engine.validate import encode_masks

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _reference(masks: torch.Tensor) -> list[dict]:
    out = []
    for m in masks.cpu().numpy():
        rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("ascii")
        out.append(rle)
    return out


def _cases() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    low = torch.randn(6, 1, 5, 7, generator=g)
    blobs = torch.nn.functional.interpolate(low, size=(37, 53), mode="bilinear")[:, 0] > 0.3  # odd H and W
    pixel = torch.zeros(1, 9, 11, dtype=torch.bool)
    pixel[0, 4, 6] = True
    corners = torch.zeros(2, 5, 3, dtype=torch.bool)
    corners[0, 0, 0] = True    # the first pixel set: the counts start with a zero run of length 0
    corners[1, -1, -1] = True  # the last pixel set: no trailing zero run
    return {
        "random": torch.rand(5, 31, 17, generator=g) > 0.5,
        "blobs": blobs,
        "empty": torch.zeros(2, 13, 7, dtype=torch.bool),
        "full": torch.ones(2, 13, 7, dtype=torch.bool),
        "single_pixel": pixel,
        "corners": corners,
        "one_by_one": torch.tensor([[[True]], [[False]]]),
        "none": torch.zeros(0, 21, 15, dtype=torch.bool),
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", list(_cases()))
def test_encode_masks_matches_pycocotools(device, case):
    masks = _cases()[case].to(device)
    assert encode_masks(masks) == _reference(masks)


@pytest.mark.parametrize("device", DEVICES)
def test_encode_masks_chunks_alike(device, monkeypatch):
    masks = _cases()["random"].to(device)
    monkeypatch.setattr(validate, "_RLE_BUDGET", 31 * 17 * 2)  # two masks per chunk, the last one alone
    assert encode_masks(masks) == _reference(masks)
