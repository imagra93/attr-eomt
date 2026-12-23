"""Lightweight PIL rendering of instance-segmentation results."""

from __future__ import annotations

import colorsys
import math
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def class_color(idx: int) -> tuple[int, int, int]:
    """Stable, well-spread RGB color for a class index (golden-angle hue)."""
    h = (idx * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _aux_label(
    result: dict,
    aux_names: dict[str, dict[int, str]] | None,
    i: int,
    *,
    multiline: bool = True,
    show_scores: bool = True,
) -> str:
    """Build the secondary-class text for instance ``i``.

    With ``multiline`` (default) each subclass gets its own indented, bulleted row,
    prefixed by the head name and with the probability in parentheses, e.g.::

          • scale: large (1.00)
          • occlusion: slight (0.90)

    With ``show_scores=False`` the parenthesised probabilities are omitted.
    Otherwise the legacy compact form is used (all heads on one space-joined row).
    """
    aux = result.get("aux") or {}
    rows = []
    for head, pred in aux.items():
        idx = int(pred["ids"][i])
        if idx < 0:  # -1 sentinel: class-scoped head does not apply to this instance
            continue
        prob = float(pred["probs"][i][idx])
        label = str(idx)
        if aux_names and head in aux_names:
            label = aux_names[head].get(idx, label)
        prob_txt = f" ({prob:.2f})" if show_scores else ""
        rows.append(f"  • {head}: {label}{prob_txt}" if multiline else f"{label}{prob_txt}")
    for head, values in (result.get("aux_values") or {}).items():
        v = float(values[i])
        if v == v:  # NaN: class-scoped head does not apply to this instance
            rows.append(f"  • {head}: {v:.3g}" if multiline else f"{head}={v:.3g}")
    return "\n".join(rows) if multiline else "  ".join(rows)


def _overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Area that every rectangle of ``a`` ``(M, 4)`` shares with every one of ``b`` ``(N, 4)``: ``(M, N)``."""
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    return np.maximum(w, 0) * np.maximum(h, 0)


def _place_labels(boxes: np.ndarray, sizes: list[tuple[int, int]], bounds: tuple[float, float, float, float],
                  gap: int = 1) -> np.ndarray:
    """The rectangle ``(N, 4)`` of each label, of ``sizes`` ``(width, height)``, within ``bounds``: beside its object
    (above it, else below, else at a side), where it hides the least of any object and no other label. What it hides of
    an object counts by the share of it: nothing over a large one, all of it over a small one. The labels are placed in
    order, so the first ones (the best scores) have the best places."""
    left, top, right, bottom = bounds
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1.0)
    placed = np.zeros((len(boxes), 4))
    for i, ((x1, y1, x2, y2), (w, h)) in enumerate(zip(boxes.tolist(), sizes)):
        above, below, after, before = y1 - gap - h, y2 + gap, x2 + gap, x1 - gap - w
        beside = [(x1, above), (x2 - w, above), (x1, below), (x2 - w, below), (after, y1), (after, y2 - h),
                  (before, y1), (before, y2 - h), (x1, y1)]
        further = [(x, y + k * (h + gap)) for k in (-1, 1, -2, 2, -3, 3, -4, 4)
                   for x, y in ((x1, above), (x1, below), (after, y1), (before, y1))]
        best = np.inf
        for extra, spots in enumerate((beside, further)):  # further away only when there is no good place beside it
            xy = np.array(spots)
            xy = np.maximum(np.minimum(xy, (right - w, bottom - h)), (left, top))
            rects = np.concatenate((xy, xy + (w, h)), axis=1)
            cost = ((_overlap(rects, boxes) / area).sum(1) + 4 * _overlap(rects, placed[:i]).sum(1) / (w * h)
                    + 0.5 * extra + 0.01 * np.arange(len(spots)))
            if cost.min() < best:
                best, placed[i] = cost.min(), rects[cost.argmin()]
            if best <= 0.5:
                break
    return placed


def _draw_labels(draw: ImageDraw.ImageDraw, labels: list[tuple[str, tuple, list[float]]], font, line_w: int,
                 bounds: tuple[float, float, float, float], origin: tuple[int, int] = (0, 0)) -> None:
    """Draw ``labels`` (``(text, color, box)``, the boxes from ``origin``) where :func:`_place_labels` puts them. One that
    is not beside its object is joined to it by a line."""
    if not labels:
        return
    pad = 2
    boxes = np.array([box for _, _, box in labels], dtype=float) + (*origin, *origin)
    texts = [draw.multiline_textbbox((0, 0), text, font=font) for text, _, _ in labels]
    rects = _place_labels(boxes, [(t[2] - t[0] + 2 * pad, t[3] - t[1] + 2 * pad) for t in texts], bounds)
    for (_, color, _), (x1, y1, x2, y2), (lx1, ly1, lx2, ly2) in zip(labels, boxes, rects):
        if max(lx1 - x2, x1 - lx2, ly1 - y2, y1 - ly2) > 3:
            at = min(max((x1 + x2) / 2, lx1), lx2), min(max((y1 + y2) / 2, ly1), ly2)
            draw.line([at, (min(max(at[0], x1), x2), min(max(at[1], y1), y2))], fill=color, width=max(1, line_w // 2))
    for (text, color, _), t, (lx1, ly1, lx2, ly2) in zip(labels, texts, rects):
        draw.rectangle([lx1, ly1, lx2, ly2], fill=color)
        draw.multiline_text((lx1 + pad - t[0], ly1 + pad - t[1]), text, fill=(0, 0, 0), font=font)


def draw_instances(
    image: Image.Image,
    result: dict,
    names: dict[int, str] | None = None,
    *,
    aux_names: dict[str, dict[int, str]] | None = None,
    alpha: float = 0.35,
    draw_boxes: bool = True,
    aux_multiline: bool = True,
    show_scores: bool = True,
    color_by: str = "class",
    color_ids: Sequence[int] | None = None,
    label_prefix: Sequence[str] | None = None,
) -> Image.Image:
    """Overlay masks, boxes and labels from a ``postprocess_instance`` result.

    Args:
        image: source PIL image (RGB).
        result: dict with ``masks`` ``(N,H,W)``, ``boxes`` ``(N,4)``, ``scores``,
            ``classes`` (cpu tensors), at the image's original resolution. May
            carry ``aux`` ``{head: {"ids", "probs"}}`` from secondary heads.
        names: optional ``{class_index: name}`` mapping for labels.
        aux_names: optional ``{head: {id: name}}`` mapping for attribute labels.
        alpha: mask fill opacity in ``[0, 1]`` (lower = more transparent).
        aux_multiline: render each secondary class on its own row, prefixed by the
            head name and with its probability in parentheses; ``False`` falls back
            to the compact single-row form.
        show_scores: include the primary score and attribute probabilities in the
            labels; ``False`` shows only the class/attribute names.
        color_by: ``"class"`` colors masks/boxes by class index (instances of the
            same class share a color); ``"instance"`` colors each instance distinctly
            by its position, so same-class instances stand apart.
        color_ids: optional per-instance color index, overriding ``color_by``. Pass
            cross-photo identity ids to color each instance by *which object it is*
            rather than what class it is (see :func:`draw_identity_grid`).
        label_prefix: optional per-instance string prepended to the first label row,
            e.g. ``"#3"`` for an identity id.

    Each label is drawn beside its object, where it hides the least of the others (:func:`_place_labels`).
    """
    out, labels, font, line_w = _draw_objects(
        image, result, names, aux_names=aux_names, alpha=alpha, draw_boxes=draw_boxes, aux_multiline=aux_multiline,
        show_scores=show_scores, color_by=color_by, color_ids=color_ids, label_prefix=label_prefix)
    _draw_labels(ImageDraw.Draw(out), labels, font, line_w, (0, 0, *out.size))
    return out


def _draw_objects(image: Image.Image, result: dict, names, *, aux_names, alpha: float, draw_boxes: bool,
                  aux_multiline: bool, show_scores: bool, color_by: str = "class", color_ids=None, label_prefix=None):
    """:func:`draw_instances` without its labels: the image with the masks and boxes, and the labels to draw on it, their
    font and the boxes' line width (:func:`_draw_labels`)."""
    def _color(i: int, cls: int) -> tuple[int, int, int]:
        if color_ids is not None:
            return class_color(int(color_ids[i]))
        return class_color(i if color_by == "instance" else cls)

    img = np.array(image.convert("RGB")).astype(np.float32)
    masks = result.get("masks")  # absent for detection (box) models
    boxes = result["boxes"]
    scores = result["scores"]
    classes = result["classes"]

    have_masks = isinstance(masks, torch.Tensor)
    n = int(masks.shape[0]) if have_masks else int(result.get("num_detections", len(boxes)))
    # Composite colored masks (skipped when the model emits boxes only).
    for i in range(n) if have_masks else ():
        m = masks[i].cpu().numpy().astype(bool)
        rows = np.flatnonzero(m.any(1))
        if not len(rows):
            continue
        cols = np.flatnonzero(m[rows[0] : rows[-1] + 1].any(0))
        at = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)  # only where it is: the photo is large
        m, part = m[at], img[at]
        color = np.array(_color(i, int(classes[i])), dtype=np.float32)
        part[m] = part[m] * (1.0 - alpha) + color * alpha

    out = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    line_w = max(2, int(round(max(out.size) / 320)))
    font = _font(max(11, int(round(max(out.size) / 80))))

    labels: list[tuple[str, tuple, list[float]]] = []
    for i in range(n):
        cls = int(classes[i])
        color = _color(i, cls)
        label = names.get(cls, str(cls)) if names else str(cls)
        # primary class + score on the first row; secondary classes on the rows below
        if show_scores:
            score = float(scores[i])
            text = f"{label} ({score:.2f})" if aux_multiline else f"{label} {score:.2f}"
        else:
            text = label
        if label_prefix is not None:
            text = f"{label_prefix[i]} {text}"
        aux = _aux_label(result, aux_names, i, multiline=aux_multiline, show_scores=show_scores)
        if aux:
            text += "\n" + aux
        if draw_boxes:
            box = [float(v) for v in boxes[i].tolist()]
            draw.rectangle(box, outline=color, width=line_w)
            labels.append((text, color, box))

    return out, labels, font, line_w


# ---------------------------------------------------------------------------
# Cross-photo identity grid
# ---------------------------------------------------------------------------
def _centroid(result: dict, i: int) -> tuple[float, float] | None:
    """Mask centroid for instance ``i``, falling back to the box center."""
    masks = result.get("masks")
    if isinstance(masks, torch.Tensor) and i < masks.shape[0]:
        m = masks[i].cpu().numpy().astype(bool)
        if m.any():
            ys, xs = np.nonzero(m)
            return float(xs.mean()), float(ys.mean())
    boxes = result.get("boxes")
    if boxes is not None and i < len(boxes):
        x1, y1, x2, y2 = (float(v) for v in boxes[i].tolist())
        return (x1 + x2) / 2, (y1 + y2) / 2
    return None


def _link_end(p: tuple[float, float], to: tuple[float, float], box, reach: float) -> tuple[float, float]:
    """Where a link from ``p``, inside ``box``, to ``to`` starts: the edge of the box when it is at most ``reach`` away (a
    small object, that the link would hide), else ``p``."""
    dx, dy = to[0] - p[0], to[1] - p[1]
    x1, y1, x2, y2 = box
    t = min(((x2 if dx > 0 else x1) - p[0]) / dx if dx else math.inf, ((y2 if dy > 0 else y1) - p[1]) / dy if dy else math.inf)
    return (p[0] + dx * t, p[1] + dy * t) if 0 < t < 1 and t * math.hypot(dx, dy) <= reach else p


#: Absolute link stroke band in pixels, mapped from ``sim_range``. Deliberately a
#: constant rather than a function of ``panel_size``: the same similarity must be the
#: same thickness in every grid, whatever resolution the panels were rendered at.
LINK_WIDTH_PX = (2, 12)


def _connector(draw, p0, p1, color, width: int) -> None:
    """A plain straight link between two instance centroids.

    No arrowheads. "These two are the same object" is a symmetric relation, so a head
    at each end carried no information — and because the head was clamped to half the
    connector's length, two links of equal similarity drew differently depending only
    on how far apart their panels happened to sit. Stroke width alone now encodes
    similarity, and it encodes nothing else.
    """
    (x0, y0), (x1, y1) = p0, p1
    if math.hypot(x1 - x0, y1 - y0) < 1e-6:  # both land on the same canvas point
        return
    draw.line([(x0, y0), (x1, y1)], fill=color, width=width)


def draw_identity_grid(
    panels: list[dict],
    *,
    names: dict[int, str] | None = None,
    aux_names: dict[str, dict[int, str]] | None = None,
    links: list[dict] | None = None,
    identities: list[dict] | None = None,
    cols: int | None = None,
    panel_size: int = 480,
    pad: int = 12,
    caption_h: int | None = None,
    bg: tuple[int, int, int] = (22, 22, 26),
    fg: tuple[int, int, int] = (235, 235, 235),
    alpha: float = 0.35,
    draw_boxes: bool = True,
    show_scores: bool = False,
    aux_multiline: bool = False,
    link_alpha: float = 0.55,
    link_width: tuple[int, int] | None = None,
    sim_range: tuple[float, float] | None = None,
    legend: bool = True,
    legend_cols: int = 3,
    legend_attr: str | None = None,
    max_legend: int = 24,
    title: str | None = None,
) -> Image.Image:
    """Render one grid image for a set of photos linked by cross-photo identity.

    Each panel is one photo with its instances outlined and colored by identity id
    (so the same physical object wears the same color in every photo it appears in),
    labelled ``#id class``. Connectors are drawn between the matched instances of an
    identity, so the actual pairwise links are visible and not just the final
    clustering. A legend strip summarizes each identity.

    Args:
        panels: one dict per photo, ``{"image": PIL.Image, "result": dict,
            "identity_ids": sequence[int], "caption": str}``. Images and results must
            already be at panel scale — see the note below.
        draw_boxes: :func:`draw_instances` renders labels only alongside boxes, so
            turning this off also hides the ``#id class`` labels the grid exists to
            show. Leave it on unless you want outlines alone.
        aux_names: pass to label each instance with its attributes too. ``None``
            (the default from :func:`eomt.engine.match.match`) keeps panel labels to
            ``#id class``; the legend already carries the dominant attribute.
        legend_attr: which attribute head to show beside the class in the legend.
            ``None`` (default) uses each identity's first attribute, which is the
            first head the checkpoint declares.
        links: plain lines to draw between matched instances, each ``{"a_panel",
            "a_det", "b_panel", "b_det", "similarity", "identity_id"}``. Stroke
            thickness scales with similarity: a confident match is drawn thick, a
            marginal one hairline. No arrowheads — the relation is symmetric.
        link_width: ``(thinnest, thickest)`` stroke width in pixels. ``None`` uses
            the absolute :data:`LINK_WIDTH_PX` band, so a given similarity draws at
            the same thickness no matter what ``panel_size`` the grid was rendered
            at. Pass an explicit pair only to override that deliberately.
        sim_range: the ``(low, high)`` similarity band mapped onto ``link_width``.
            Pass ``(sim_thres, 1.0)`` — as :func:`eomt.engine.match.match` does — to
            make widths **absolute**, so the same similarity is the same thickness in
            every grid and a link drawn at threshold is visibly hairline. ``None``
            falls back to min-maxing over the links actually drawn, which maximizes
            contrast within one grid but means nothing across grids (and makes a lone
            link thinnest regardless of how good the match is).
        identities: records from :func:`eomt.reid.summarize_identities`, used for the
            legend only.

    Note:
        Panels must be pre-scaled by the caller. :func:`draw_instances` derives its
        line width and font size from the image it is handed, so drawing on a 4000 px
        photo and downscaling afterwards turns every label to mush.

    Note:
        Identity colors come from :func:`class_color`, a golden-angle hue ramp. Past
        roughly 20 identities adjacent hues stop being distinguishable in a small
        legend swatch, so the ``#id`` text is the real key, not the color.
    """
    n = len(panels)
    cols = cols or max(1, math.ceil(math.sqrt(max(n, 1))))
    rows = max(1, math.ceil(n / cols)) if n else 1
    caption_h = caption_h or max(16, panel_size // 22)
    cell_h = panel_size + caption_h
    cap_font = _font(max(10, caption_h - 5))

    legend_rows = 0
    swatch = 14
    legend_row_h = swatch + 10
    shown = (identities or [])[:max_legend] if legend else []
    if shown:
        legend_rows = math.ceil(len(shown) / legend_cols) + (
            1 if identities and len(identities) > max_legend else 0
        )
    title_h = (max(18, panel_size // 18) + pad) if title else 0
    legend_h = (legend_rows * legend_row_h + 2 * pad) if legend_rows else 0

    W = cols * (panel_size + pad) + pad
    H = title_h + rows * (cell_h + pad) + pad + legend_h
    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)

    if title:
        draw.text((pad, pad // 2), title, fill=fg, font=_font(max(14, panel_size // 22)))

    # --- panels -----------------------------------------------------------
    origins: list[tuple[int, int]] = []
    texts = []  # the labels of each panel, drawn last: a link never crosses them
    for k, panel in enumerate(panels):
        r, c = divmod(k, cols)
        ox = pad + c * (panel_size + pad)
        oy = title_h + pad + r * (cell_h + pad)
        image, result = panel["image"], panel["result"]
        if aux_names is None:
            # _aux_label falls back to raw numeric ids when it has no name map, which
            # would tack an unreadable "0 0 1 4 3" row onto every label. No name map
            # here means "no attribute rows", so drop the key outright.
            result = {k: v for k, v in result.items() if k != "aux"}
        ids = [int(v) for v in panel.get("identity_ids", [])]
        rendered, *labels = _draw_objects(
            image, result, names, aux_names=aux_names,
            alpha=alpha, draw_boxes=draw_boxes, aux_multiline=aux_multiline,
            show_scores=show_scores,
            color_ids=ids or None,
            label_prefix=[f"#{i}" for i in ids] or None,
        )
        # Center the (already panel-scaled) photo in its cell.
        px = ox + (panel_size - rendered.width) // 2
        py = oy + (panel_size - rendered.height) // 2
        canvas.paste(rendered, (px, py))
        origins.append((px, py))
        texts.append((*labels, (ox, oy, ox + panel_size, oy + panel_size), (px, py)))
        caption = str(panel.get("caption", ""))
        if caption:
            draw.text((ox + 2, oy + panel_size + 2), caption, fill=fg, font=cap_font)

    # --- connectors -------------------------------------------------------
    # Drawn on an overlay and composited, so they never fully obliterate the
    # instances they point at.
    if links:
        # Cosine similarities bunch up well below 1.0 in practice (a strong match is
        # ~0.85, not ~0.99), so the top of the band is rarely reached — a generous
        # span is what makes "thick = confident" legible at a glance. The band is a
        # constant, NOT a function of ``panel_size``: width means similarity and
        # nothing else, so rendering the same set at a different panel resolution
        # must not change how thick a given match draws.
        w_min, w_max = link_width or LINK_WIDTH_PX
        if sim_range is not None:
            lo, hi = (float(v) for v in sim_range)
        else:
            sims = [float(a.get("similarity", 0.0)) for a in links]
            lo, hi = min(sims), max(sims)
        span = (hi - lo) or 1.0
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        for a in links:
            ia, ib = int(a["a_panel"]), int(a["b_panel"])
            if not (0 <= ia < n and 0 <= ib < n):
                continue
            ca = _centroid(panels[ia]["result"], int(a["a_det"]))
            cb = _centroid(panels[ib]["result"], int(a["b_det"]))
            if ca is None or cb is None:
                continue
            p0 = (origins[ia][0] + ca[0], origins[ia][1] + ca[1])
            p1 = (origins[ib][0] + cb[0], origins[ib][1] + cb[1])
            (xa, ya), (xb, yb), reach = origins[ia], origins[ib], panel_size / 10
            box_a, box_b = (panels[q]["result"]["boxes"][int(a[d])].tolist() for q, d in ((ia, "a_det"), (ib, "b_det")))
            p0, p1 = (_link_end(p0, p1, (box_a[0] + xa, box_a[1] + ya, box_a[2] + xa, box_a[3] + ya), reach),
                      _link_end(p1, p0, (box_b[0] + xb, box_b[1] + yb, box_b[2] + xb, box_b[3] + yb), reach))
            norm = min(1.0, max(0.0, (float(a.get("similarity", 0.0)) - lo) / span))
            color = (*class_color(int(a.get("identity_id", 0))), int(255 * link_alpha))
            _connector(odraw, p0, p1, color, max(1, round(w_min + (w_max - w_min) * norm)))
        canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(canvas)

    for labels in texts:
        _draw_labels(draw, *labels)

    # --- legend -----------------------------------------------------------
    if shown:
        lfont = _font(max(11, swatch))
        base_y = title_h + rows * (cell_h + pad) + pad
        col_w = (W - 2 * pad) // max(1, legend_cols)
        for i, rec in enumerate(shown):
            r, c = divmod(i, legend_cols)
            x = pad + c * col_w
            y = base_y + r * legend_row_h
            cid = int(rec["identity_id"])
            draw.rectangle([x, y, x + swatch, y + swatch], fill=class_color(cid))
            attrs = rec.get("attributes") or {}
            # Which attribute to put beside the class. Defaulting to the first one
            # keeps this working on any checkpoint; naming a head that does not exist
            # (or that this identity has no value for) just omits it.
            key = legend_attr if legend_attr is not None else next(iter(attrs), None)
            value = attrs.get(key) if key is not None else None
            label = f"#{cid}  {rec.get('class_name', '?')}"
            if value:
                label += f"/{value}"
            label += f"  ·  {rec.get('num_photos', 0)}/{n} photos"
            draw.text((x + swatch + 6, y), label, fill=fg, font=lfont)
        if identities and len(identities) > max_legend:
            y = base_y + math.ceil(len(shown) / legend_cols) * legend_row_h
            draw.text(
                (pad, y), f"+{len(identities) - max_legend} more identities",
                fill=fg, font=lfont,
            )
    return canvas
