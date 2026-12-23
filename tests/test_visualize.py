"""How the results are drawn: the labels beside their objects, and the links of a grid clear of both."""

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from eomt.visualize import _link_end, _overlap, _place_labels, class_color, draw_identity_grid, draw_instances


def _result(boxes, H, W, classes=None):
    n = len(boxes)
    masks = torch.zeros((n, H, W), dtype=torch.bool)
    for m, (x1, y1, x2, y2) in zip(masks, boxes):
        m[y1:y2, x1:x2] = True
    return {
        "num_detections": n,
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(n, 4),
        "scores": torch.linspace(0.9, 0.5, n),
        "classes": torch.tensor(classes if classes is not None else [0] * n),
        "masks": masks,
        "aux": {"shape": {"ids": torch.zeros(n, dtype=torch.long), "probs": torch.ones(n, 2)}},
    }


def _labels(monkeypatch):
    """The rectangles filled while drawing: the labels."""
    seen, fill = [], ImageDraw.ImageDraw.rectangle

    def rectangle(self, xy, fill_=None, **kw):
        color = kw.pop("fill", fill_)
        if color is not None:
            seen.append(tuple(float(v) for v in np.ravel(xy)))
        return fill(self, xy, fill=color, **kw)

    monkeypatch.setattr(ImageDraw.ImageDraw, "rectangle", rectangle)
    return seen


@pytest.mark.parametrize("box", [
    (190, 140, 206, 154),                          # the middle
    (0, 0, 14, 12), (386, 0, 400, 12), (0, 288, 14, 300), (386, 288, 400, 300),  # the corners
    (190, 0, 206, 10), (190, 290, 206, 300), (0, 140, 12, 156), (388, 140, 400, 156),  # the edges
])
def test_a_label_does_not_hide_a_small_object(box):
    """All of the mask is there to see, wherever the object is."""
    x1, y1, x2, y2 = box
    photo = Image.new("RGB", (400, 300), (90, 90, 90))
    names = {"names": {0: "scratch"}, "aux_names": {"shape": {0: "oval"}}}
    out = np.asarray(draw_instances(photo, _result([box], 300, 400), draw_boxes=True, **names)).astype(int)
    bare = np.asarray(draw_instances(photo, _result([box], 300, 400), draw_boxes=False, **names)).astype(int)
    inside = np.s_[y1 + 3:y2 - 3, x1 + 3:x2 - 3]  # what the outline of the box leaves
    assert out[inside].size and np.array_equal(out[inside], bare[inside])


def test_labels_stay_in_the_image_and_apart(monkeypatch):
    """Objects one beside the other: their labels neither overlap nor cover any of them."""
    seen = _labels(monkeypatch)
    boxes = [(20 + 125 * i, 60 + 75 * j, 44 + 125 * i, 80 + 75 * j) for i in range(5) for j in range(5)]
    draw_instances(Image.new("RGB", (640, 480)), _result(boxes, 480, 640), {0: "scratch"},
                   aux_names={"shape": {0: "oval"}})
    rects = np.array(seen)
    assert len(rects) == len(boxes)
    assert (rects[:, :2] >= 0).all() and (rects[:, 2] <= 640).all() and (rects[:, 3] <= 480).all()
    shared = _overlap(rects, rects)
    np.fill_diagonal(shared, 0)
    assert shared.max() == 0
    assert _overlap(rects, np.array(boxes, dtype=float)).max() == 0


def test_an_object_that_fills_the_photo_keeps_its_label(monkeypatch):
    """No place outside it: the label goes over it."""
    seen = _labels(monkeypatch)
    draw_instances(Image.new("RGB", (300, 200)), _result([(0, 0, 300, 200)], 200, 300), {0: "scratch"})
    (x1, y1, x2, y2), = seen
    assert 0 <= x1 < x2 <= 300 and 0 <= y1 < y2 <= 200


def test_the_best_scores_have_the_best_places():
    """Two objects at one spot: the label of the first is right above it, the second's gives way."""
    boxes = np.array([(100, 100, 120, 120), (102, 101, 121, 122)], dtype=float)
    first, second = _place_labels(boxes, [(60, 24), (60, 24)], (0, 0, 400, 300))
    assert first.tolist() == [100, 75, 160, 99]
    assert _overlap(first[None], second[None]).item() == 0


def test_a_link_stops_at_a_small_object_and_starts_inside_a_large_one():
    small, large = (90, 90, 110, 110), (0, 0, 200, 200)
    assert _link_end((100, 100), (300, 100), small, reach=20) == (110, 100)
    assert _link_end((100, 100), (100, 0), small, reach=20) == (100, 90)
    assert _link_end((100, 100), (300, 100), large, reach=20) == (100, 100)
    assert _link_end((100, 100), (104, 100), small, reach=20) == (100, 100)  # the other end is inside the box too


def test_the_links_of_a_grid_leave_the_objects_and_the_labels_to_be_seen():
    """The grid with its links and without them are the same over the objects and over the labels."""
    size, pad = 320, 12
    boxes = [[(60, 150, 80, 168), (200, 60, 222, 80)], [(240, 150, 262, 170), (90, 230, 110, 250)]]
    panels = [{"image": Image.new("RGB", (size, size), (90, 90, 90)), "result": _result(b, size, size),
               "identity_ids": [0, 1], "caption": ""} for b in boxes]
    links = [{"a_panel": 0, "a_det": k, "b_panel": 1, "b_det": k, "similarity": 1.0, "identity_id": k} for k in (0, 1)]
    kw = dict(names={0: "scratch"}, aux_names={"shape": {0: "oval"}}, cols=2, panel_size=size, pad=pad, legend=False)
    bare = np.asarray(draw_identity_grid(panels, links=[], **kw)).astype(int)
    grid = np.asarray(draw_identity_grid(panels, links=links, **kw)).astype(int)
    changed = np.abs(grid - bare).sum(2) > 0
    assert changed[:, pad + size + pad // 2].any()  # both links cross the gap between the photos
    for k, panel in enumerate(boxes):
        ox = pad + k * (size + pad)
        for x1, y1, x2, y2 in panel:
            assert not changed[pad + y1 + 3:pad + y2 - 3, ox + x1 + 3:ox + x2 - 3].any()
    labels = np.isin(bare @ (1, 256, 65536), [np.dot(class_color(k), (1, 256, 65536)) for k in (0, 1)])
    assert labels.sum() > 1000 and not (changed & labels).any()


def test_a_mask_colours_its_pixels_and_no_other():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (60, 90, 3), dtype=np.uint8)
    masks = torch.from_numpy(rng.random((3, 60, 90)) > 0.5)
    masks[0, :, :70], masks[1] = False, False  # one on a side, one empty
    result = {"masks": masks, "boxes": torch.zeros(3, 4), "scores": torch.ones(3), "classes": torch.tensor([0, 1, 2])}
    drawn = np.asarray(draw_instances(Image.fromarray(image), result, alpha=0.4, draw_boxes=False))
    want = image.astype(np.float32)
    for mask, k in zip(masks.numpy(), range(3)):
        want[mask] = want[mask] * (1.0 - 0.4) + np.array(class_color(k), dtype=np.float32) * 0.4
    assert (drawn == want.clip(0, 255).astype(np.uint8)).all()


def test_drawing_leaves_the_result_as_it_was():
    result = _result([(10, 10, 30, 30), (50, 20, 90, 70)], 100, 120)
    before = {k: v.clone() for k, v in result.items() if torch.is_tensor(v)}
    draw_instances(Image.new("RGB", (120, 100)), result, {0: "scratch"})
    assert all(torch.equal(result[k], v) for k, v in before.items())
