"""What a validation says, drawn: the figures and the page of a run folder, or of ``val(save=...)``.

* ``metrics.png``: every epoch, straight from ``metrics.csv`` (:func:`plot_metrics_csv`, which redraws the file of any run,
  of older versions too).
* ``attributes.png``: what each attribute costs, and what is taken for what (:func:`plot_attributes`).
* ``classes.png``: each class, its masks and its attributes (:func:`plot_classes`).
* ``multiview.png``: what the photos of a set gain by being seen together (:func:`plot_multiview`).
* ``report.html``: all of it in one file, with the figures inside (:func:`write_report`), and ``validation.json``, the numbers
  behind it. Those and the three figures above are of one validation: in a training, the best epoch's.

``matplotlib`` is imported lazily (Agg backend) so the package still imports on a box without it; the trainer wraps these in
try/except so a plotting failure never interrupts training.
"""

from __future__ import annotations

import base64
import csv
import html
import json
import math
from pathlib import Path

# the colours of the series (fixed by what they show), then the text and the lines
_BLUE, _ORANGE, _AQUA, _YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
_INK, _MUTED, _GRID, _GREY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
_BEFORE, _AFTER = _ORANGE, _BLUE  # a photo alone, and with its set
_BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
_RC = {"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": _GRID,
       "axes.labelcolor": _MUTED, "axes.grid": True, "grid.color": _GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
       "axes.spines.top": False, "axes.spines.right": False, "xtick.color": _MUTED, "ytick.color": _MUTED, "text.color": _INK,
       "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
       "lines.solid_capstyle": "round", "text.parse_math": False}


def _use_agg():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, plt, out_png) -> None:
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def _read_csv(path: Path) -> tuple[list[str], dict[str, list[float]]]:
    """Read ``metrics.csv`` into ``(fieldnames, {col: [float|nan, ...]})``."""
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        cols: dict[str, list[float]] = {k: [] for k in fields}
        for r in reader:
            for k in fields:
                v = r.get(k, "")
                try:
                    cols[k].append(float(v))
                except (TypeError, ValueError):
                    cols[k].append(float("nan"))
    return fields, cols


def _ok(v) -> bool:
    return v is not None and math.isfinite(v)


def _task(keys) -> str:
    """What the run is scored on: ``segm`` when present (instance), else ``bbox`` (detect)."""
    return "segm" if any(k.removeprefix("val/").startswith("segm/") for k in keys) else "bbox"


def _heads(keys, kind: str) -> list[str]:
    """The attribute heads with a metric ``kind`` (``aux_acc``, ``aux_mae``), without the buckets of a regression head."""
    return list(dict.fromkeys(k.split(f"{kind}/", 1)[1].split("@")[0] for k in keys
                              if k.startswith((f"train/{kind}/", f"val/{kind}/", f"{kind}/"))))


# ---------------------------------------------------------------------------------------------------------------- epochs


def _epoch_panels(fields: list[str]) -> list[dict]:
    """The panels of ``metrics.png``: ``{"title", "series": [(column, label, colour)], "band": ..., "line": ...}``."""
    task = _task([f for f in fields if f.startswith("val/")])
    masks = "mask" if task == "segm" else "box"
    sets = "val/sets/"
    gate = "_gated" if f"{sets}match_gated/f1" in fields else ""  # the links as inference makes them
    panels = [
        {"title": "Training loss", "series": [("train/loss", "loss", _GREY)]},
        {"title": f"{masks.capitalize()} mAP of the photos one by one", "series": [
            (f"val/{task}/mAP", "mAP", _BLUE), (f"val/attrs/{task}/mAP", "with every attribute right", _ORANGE),
            (f"val/{task}/mAP50", "mAP50", _GREY)]},
        {"title": "What each photo has (F1)", "series": [
            ("val/photo/f1", "class and attributes", _BLUE), ("val/photo/f1_class", "class alone", _AQUA),
            ("val/subject/f1", "the same, by subject", _ORANGE)]},
        {"title": f"{masks.capitalize()} mAP by size", "series": [
            (f"val/{task}/mAP_small", "small", _BLUE), (f"val/{task}/mAP_medium", "medium", _ORANGE),
            (f"val/{task}/mAP_large", "large", _AQUA)]},
        {"title": f"Sets: {masks} mAP", "series": [
            (f"{sets}{task}/mAP_alone", "photo alone", _BEFORE), (f"{sets}{task}/mAP_set", "with its set", _AFTER)]},
        {"title": "Sets: mAP with every attribute right", "series": [
            (f"{sets}attrs/{task}/mAP_alone", "photo alone", _BEFORE), (f"{sets}attrs/{task}/mAP_set", "with its set", _AFTER)]},
        {"title": f"Sets: {masks} mAP, in several photos", "series": [
            (f"{sets}{task}/mAP_linked_alone", "photo alone", _BEFORE), (f"{sets}{task}/mAP_linked_set", "with its set", _AFTER)]},
        {"title": "Sets: in several photos, all right (share)", "series": [
            (f"{sets}instances/right_linked_alone", "photo alone", _BEFORE),
            (f"{sets}instances/right_linked_set", "with its set", _AFTER)]},
        {"title": "Sets: what each set has (F1)", "series": [
            (f"{sets}subject/f1_alone", "photos alone", _BEFORE), (f"{sets}subject/f1_set", "with the set", _AFTER)]},
        {"title": "Sets: gain in those, 95 % interval", "line": 0.0, "band": f"{sets}gain/right_linked",
         "series": [(f"{sets}gain/right_linked", "with the set less alone", _BLUE)]},
        {"title": "Links between photos (F1)", "series": [
            (f"{sets}match{gate}/f1", "set matcher", _BLUE), (f"{sets}reid{gate}/f1", "photos alone, by embedding", _ORANGE),
            (f"{sets}match/cluster_f1", "identities (B-cubed)", _AQUA)]},
    ]
    for h in _heads(fields, "aux_acc"):
        panels.append({"title": f"Attribute {h}, of what is found", "series": [
            (f"val/aux_acc/{h}", "accuracy", _BLUE), (f"val/aux_f1/{h}", "mean F1 of its categories", _ORANGE),
            (f"train/aux_acc/{h}", "accuracy in training", _GREY)]})
    for h in _heads(fields, "aux_mae"):  # one each, as their units differ
        buckets = [k for k in fields if k.startswith(f"val/aux_mae/{h}@")]
        shades = [_ORANGE, _AQUA, _YELLOW, "#ee7fac", "#008a17", "#6a4ce2"]
        panels.append({"title": f"Attribute {h}: mean absolute error", "series": [
            (f"val/aux_mae/{h}", "validation", _BLUE), (f"train/aux_mae/{h}", "training", _GREY)]
            + [(k, k.split("@", 1)[1], c) for k, c in zip(buckets, shades)]})
        panels.append({"title": f"Attribute {h}: predicted / annotated, median", "line": 1.0, "series": [
            (f"val/aux_ratio/{h}", "1 = no bias", _BLUE)]})
        panels.append({"title": f"Attribute {h}: error in log space", "series": [(f"val/aux_logmae/{h}", "validation", _BLUE)]})
    return panels


def _own_key(cols) -> str | None:
    """What a run with these columns chooses its best epoch on, unless told."""
    task = _task(k for k in cols if k.startswith("val/"))
    return next((k for k in (f"sets/{task}/mAP_set", f"{task}/mAP") if f"val/{k}" in cols), None)


def best_row(cols: dict, best_key: str | None = None) -> int | None:
    """The row of the best epoch of ``metrics.csv`` by ``best_key`` (with no key, by what a run of its kind is chosen on)."""
    best_key = best_key or _own_key(cols)
    rows = [(v, i) for i, v in enumerate(cols.get(f"val/{best_key}", [])) if _ok(v)]
    return max(rows, key=lambda r: (r[0], -r[1]))[1] if rows else None


def plot_metrics_csv(csv_path, out_png, *, best_key: str | None = None, best_epoch: int | None = None) -> None:
    """Render the run's metrics history to ``out_png`` (overwrites): a panel per question, with the value at the best epoch
    (``best_epoch``, else :func:`best_row`) in its legend. Columns that the file lacks are left out."""
    csv_path = Path(csv_path)
    fields, cols = _read_csv(csv_path)
    if not cols.get("epoch"):
        return
    x = cols["epoch"]
    at = x.index(best_epoch) if best_epoch in x else best_row(cols, best_key)
    panels = []
    for p in _epoch_panels(fields):
        series = [s for s in p["series"] if any(_ok(v) for v in cols.get(s[0], []))]
        if any(not s[0].startswith("train/") or p["title"] == "Training loss" for s in series):
            panels.append({**p, "series": series})
    if not panels:
        return
    plt = _use_agg()
    with plt.rc_context(_RC):
        rows = math.ceil(len(panels) / 3)
        fig, axes = plt.subplots(rows, 3, figsize=(15, 3.3 * rows + 0.6), squeeze=False)
        for ax, p in zip(axes.flat, panels):
            if "line" in p:
                ax.axhline(p["line"], color=_MUTED, lw=1.5, ls=(0, (6, 4)))
            if at is not None:
                ax.axvline(x[at], color=_GREY, lw=1)
            if "band" in p:
                low, high = cols.get(f"{p['band']}_low"), cols.get(f"{p['band']}_high")
                if low and high:
                    ax.fill_between(x, low, high, color=_BLUE, alpha=0.1, lw=0)
            for key, label, colour in p["series"]:
                pts = [(a, b) for a, b in zip(x, cols[key]) if _ok(b)]  # val every N epochs: join the points
                here = f"  {cols[key][at]:.4g}" if at is not None and _ok(cols[key][at]) else ""
                ax.plot(*zip(*pts), color=colour, label=label + here, marker="o", ms=3 if len(pts) > 1 else 7)
            ax.set_title(p["title"])
            ax.margins(y=0.12)
            low, high = ax.get_ylim()
            if high <= 1.1 and high - low < 0.02:  # shares that hardly move: not drawn as if they did
                low = min((low + high) / 2 - 0.01, 0.9805)
                ax.set_ylim(low, low + 0.02)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncols=2 if len(p["series"]) > 1 else 1, borderaxespad=0)
        for ax in axes.flat[len(panels):]:
            ax.axis("off")
        chosen = ", the best" if best_key or best_epoch is None else ""
        note = f"; the line and the numbers: epoch {int(x[at])}{chosen}" if at is not None else ""
        fig.suptitle(f"{csv_path.parent.name}: epochs {int(x[0])} to {int(x[-1])}{note}", x=0.01, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / fig.get_figheight()), h_pad=1.5)
        _save(fig, plt, out_png)


# ------------------------------------------------------------------------------------------------------- one validation


def _bars(ax, labels, values, colours, title, *, fmt="{:.3f}") -> None:
    """Horizontal bars from 0, the first on top, each with its value."""
    ax.barh(range(len(values)), values, height=0.55, color=colours)
    for i, v in enumerate(values):
        ax.annotate(fmt.format(v), (v, i), xytext=(4, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(labels)), labels, color=_INK)
    ax.invert_yaxis()
    ax.set_xlim(0, (max(values, default=0) or 1) * 1.15)
    ax.grid(False, axis="y")
    ax.set_title(title)


def _heat(ax, plt, shade, text, rows, columns) -> None:
    """A table of cells shaded 0 to 1 (None: empty), each with its text."""
    from matplotlib.colors import LinearSegmentedColormap

    grid = [[math.nan if v is None else v for v in r] for r in shade]
    ax.pcolormesh(grid, cmap=LinearSegmentedColormap.from_list("blues", _BLUES), vmin=0, vmax=1, edgecolors="white", lw=2)
    for i, r in enumerate(text):
        for j, t in enumerate(r):
            dark = _ok(shade[i][j]) and shade[i][j] > 0.55
            ax.text(j + 0.5, i + 0.5, t, ha="center", va="center", fontsize=7.5, color="white" if dark else _INK)
    ax.set_xticks([j + 0.5 for j in range(len(columns))], columns, rotation=35 if max(map(len, columns), default=0) > 6 else 0,
                  ha="right" if max(map(len, columns), default=0) > 6 else "center", color=_INK)
    ax.set_yticks([i + 0.5 for i in range(len(rows))], rows, color=_INK)
    ax.invert_yaxis()
    ax.grid(False)
    ax.spines[:].set_visible(False)


def _confusions(details: dict) -> dict:
    return details.get("confusion") or {}


def attribute_costs(metrics: dict) -> list[tuple[str, float]]:
    """``[("class and mask", mAP), (head, mAP with that head right), ..., ("all of them", ...)]``, the heads that cost most
    first; empty without heads."""
    t = _task(metrics)
    if not _ok(metrics.get(f"attrs/{t}/mAP")):
        return []
    each = sorted(((k[len("attrs="):-len(f"/{t}/mAP")], v) for k, v in metrics.items()
                   if k.startswith("attrs=") and k.endswith(f"/{t}/mAP") and _ok(v)), key=lambda r: r[1])
    return [(f"class and {'mask' if t == 'segm' else 'box'}", metrics[f"{t}/mAP"]), *((f"+ {n}", v) for n, v in each),
            ("+ every attribute", metrics[f"attrs/{t}/mAP"])]


#: Categories of a head whose confusion is drawn (the most frequent ones), and classes of ``classes.png``.
_MOST_CATEGORIES, _MOST_CLASSES = 15, 45


def plot_attributes(metrics: dict, details: dict, out_png) -> bool:
    """What each attribute costs (the mAP when it has to be right too), what the photos have by score, and the confusion of
    each head: of the instances annotated with a category, the share read as each. Returns whether there was anything to
    draw."""
    heads = {h: c for h, c in _confusions(details).items() if sum(map(sum, c))}
    pairs = {h: p for h, p in (details.get("regression") or {}).items() if p["annotated"]}
    costs, curve = attribute_costs(metrics), details.get("photo")
    if not (heads or pairs):
        return False
    plt = _use_agg()
    with plt.rc_context(_RC):
        n = bool(costs) + bool(curve) + len(heads) + len(pairs)
        rows = math.ceil(n / 3)
        fig, axes = plt.subplots(rows, 3, figsize=(15, 4.4 * rows), squeeze=False)
        cells = iter(axes.flat)
        if costs:
            _bars(next(cells), [k for k, _ in costs], [v for _, v in costs], [_GREY, *[_BLUE] * (len(costs) - 2), _ORANGE],
                  "mAP when this has to be right")
        if curve:
            ax = next(cells)
            for k, c in (("f1", _BLUE), ("precision", _ORANGE), ("recall", _AQUA)):
                ax.plot(curve["conf"], curve[k], color=c, label="F1" if k == "f1" else k)
            if _ok(metrics.get("photo/conf")):
                ax.axvline(metrics["photo/conf"], color=_MUTED, lw=1.5, ls=(0, (6, 4)),
                           label=f"best F1 {metrics['photo/f1']:.3f} at {metrics['photo/conf']:.2f}")
            ax.set_title("What each photo has, by minimum score")
            ax.set_xlabel("presence score")
            ax.set_ylim(0, 1.02)
            ax.legend(loc="lower left")
        for h, counts in heads.items():
            ax = next(cells)
            names = (details.get("categories") or {}).get(h) or list(map(str, range(len(counts))))
            there = [sum(r) for r in counts]
            keep = sorted(sorted((i for i, r in enumerate(there) if r), key=lambda i: -there[i])[:_MOST_CATEGORIES])
            shade = [[counts[i][j] / there[i] for j in keep] for i in keep]
            _heat(ax, plt, shade, [[f"{100 * v:.0f}" if v >= 0.005 else "" for v in r] for r in shade],
                  [f"{names[i]} ({there[i]:,})" for i in keep], [str(names[i]) for i in keep])
            f1 = f", mean F1 {metrics[f'aux_f1/{h}']:.3f}" if _ok(metrics.get(f"aux_f1/{h}")) else ""
            ax.set_title(f"{h}: read as, %{f1}")
            ax.set_ylabel("annotated (instances)")
        for h, p in pairs.items():
            ax = next(cells)
            ax.scatter(p["annotated"], p["predicted"], s=14, color=_BLUE, alpha=0.35, lw=0)
            ends = [min(p["annotated"]), max(p["annotated"])]
            ax.plot(ends, ends, color=_MUTED, lw=1.5, ls=(0, (6, 4)))
            if ends[0] >= 0 and ends[1] > 50 * max(sorted(p["annotated"])[len(p["annotated"]) // 4], 1e-9):
                ax.set_xscale("symlog")
                ax.set_yscale("symlog")
                for axis in (ax.xaxis, ax.yaxis):
                    axis.set_major_formatter(lambda v, _: f"{v:,.0f}")
            ax.set_title(f"{h}: predicted against annotated")
            ax.set_xlabel("annotated")
        for ax in cells:
            ax.axis("off")
        fig.tight_layout(h_pad=2, w_pad=2)
        _save(fig, plt, out_png)
    return True


def _main_classes(details: dict) -> list[dict]:
    """The classes with instances, the most frequent first, each with its contiguous id."""
    rows = [{**r, "id": i} for i, r in enumerate(details.get("classes") or []) if r["instances"]]
    return sorted(rows, key=lambda r: -r["instances"])


def plot_classes(metrics: dict, details: dict, out_png, regression=()) -> bool:
    """Each class, the most frequent first: its AP, its AP when the attributes have to be right too, and the errors of each
    attribute on its instances (of the heads in ``regression``, the mean absolute error in their units). Returns whether
    there was anything to draw."""
    rows = _main_classes(details)[:_MOST_CLASSES]
    if not rows:
        return False
    per_class = {h: {int(c): v for c, v in b.items()} for h, b in (details.get("per_class") or {}).items() if b}
    plt = _use_agg()
    with plt.rc_context(_RC):
        wide = 0.9 * len(per_class)
        fig, axes = plt.subplots(1, 2 if per_class else 1, figsize=(8 + 1.3 * wide, 0.3 * len(rows) + 1.9), squeeze=False,
                                 width_ratios=[7, max(wide, 1.5)] if per_class else None)
        ax = axes[0, 0]
        for key, label, colour in (("AP", "AP", _BLUE), ("AP_attrs", "AP with every attribute right", _ORANGE)):
            pts = [(r[key], i + 0.5) for i, r in enumerate(rows) if _ok(r.get(key))]
            if pts:
                ax.scatter(*zip(*pts), s=42, color=colour, label=label, zorder=3, edgecolors="white", lw=1)
        for i, r in enumerate(rows):
            if _ok(r.get("AP_attrs")) and _ok(r["AP"]):
                ax.plot([r["AP_attrs"], r["AP"]], [i + 0.5] * 2, color=_GREY, lw=1.5, zorder=2)
        ax.set_yticks([i + 0.5 for i in range(len(rows))], [f"{r['name']} ({r['instances']:,})" for r in rows], color=_INK)
        ax.set_ylim(len(rows), 0)
        ax.set_xlim(0, 1)
        ax.set_title("Each class (annotated instances)", pad=24)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, borderaxespad=0.2)
        if per_class:
            shade, text = [], []
            worst = {h: max((e / n for e, n in per_class[h].values() if n), default=0) or 1 for h in per_class if h in regression}
            for r in rows:
                s, t = [], []
                for h, b in per_class.items():
                    got, n = b.get(r["id"], (0, 0))
                    err = None if not n else got / n / worst[h] if h in regression else 1 - got / n
                    s.append(err)
                    t.append("" if not n else f"{got / n:,.0f}" if h in regression and got >= 100 * n
                             else f"{got / n:.3g}" if h in regression else f"{100 * err:.0f}")
                shade.append(s)
                text.append(t)
            _heat(axes[0, 1], plt, shade, text, [""] * len(rows), list(per_class))
            axes[0, 1].set_title("Attribute errors, %" + (" (or mean error)" if worst else ""), pad=24)
        fig.tight_layout()
        _save(fig, plt, out_png)
    return True


#: The rows of the comparison of a photo alone with its set: ``(key before, key after, label)``, ``{t}`` the task.
_COMPARED = (
    ("{t}/mAP_alone", "{t}/mAP_set", "mAP"),
    ("attrs/{t}/mAP_alone", "attrs/{t}/mAP_set", "mAP, attributes right"),
    ("{t}/mAP_linked_alone", "{t}/mAP_linked_set", "mAP, in several photos"),
    ("attrs/{t}/mAP_linked_alone", "attrs/{t}/mAP_linked_set", "mAP, in several photos, attributes right"),
    ("instances/found_linked_alone", "instances/found_linked_set", "instances in several photos: found"),
    ("instances/right_linked_alone", "instances/right_linked_set", "instances in several photos: all right"),
    ("instances/agree_alone", "instances/agree_set", "same attributes in two photos"),
    ("photo/f1_alone", "photo/f1_set", "what each photo has, F1"),
    ("subject/f1_alone", "subject/f1_set", "what each set has, F1"),
    ("whole/f1_alone", "whole/f1_voted", "what each subject has, F1 (voted)"),
)


def compared(metrics: dict) -> list[tuple[str, float, float]]:
    """``[(what, photo alone, with its set)]`` of a set validation, from its metrics (the keys without ``sets/``)."""
    t = "segm" if "segm/mAP_alone" in metrics else "bbox"
    rows = [(label, metrics.get(a.format(t=t)), metrics.get(b.format(t=t))) for a, b, label in _COMPARED]
    return [r for r in rows if _ok(r[1]) and _ok(r[2])]


_GAIN_NAMES = {"right_linked": "instances in several photos, all right", "photo_f1": "what each photo has, F1",
               "subject_f1": "what each set has, F1", "whole_f1": "what each subject has, F1 (voted)"}


def _gains(metrics: dict) -> list[tuple[str, float, float, float]]:
    rows = [(label, *(metrics.get(f"gain/{k}{e}") for e in ("", "_low", "_high"))) for k, label in _GAIN_NAMES.items()]
    return [r for r in rows if all(map(_ok, r[1:]))]


def plot_multiview(metrics: dict, details: dict, out_png) -> bool:
    """What a set gains over its photos alone, from the metrics (the keys without ``sets/``) and details of
    :func:`eomt.engine.validate.evaluate_sets`. Returns whether there was anything to draw."""
    rows = compared(metrics)
    if not rows:
        return False
    key = {"loc": "lower left", "bbox_to_anchor": (0, 1), "ncols": 2, "borderaxespad": 0.2}

    def both(ax):
        for i, (_, a, b) in enumerate(rows):
            ax.plot([a, b], [i, i], color=_GREY, lw=1.5, zorder=2)
            ax.annotate(f"{b - a:+.3f}", (max(a, b), i), xytext=(8, 0), textcoords="offset points", va="center")
        for k, c, label in ((1, _BEFORE, "photo alone"), (2, _AFTER, "with its set")):
            ax.scatter([r[k] for r in rows], range(len(rows)), s=48, color=c, label=label, zorder=3, edgecolors="white")
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=_INK)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        low, high = min(min(r[1:]) for r in rows), max(max(r[1:]) for r in rows)
        ax.set_xlim(low - 0.05 * (high - low) - 0.01, high + 0.22 * (high - low) + 0.02)
        ax.set_xticks([t for t in ax.get_xticks() if low - 0.1 <= t <= 1])
        ax.set_title("Each photo alone, and with its set", pad=22)
        ax.legend(**key)

    gains = _gains(metrics)

    def intervals(ax):
        ax.axvline(0, color=_MUTED, lw=1.5, ls=(0, (6, 4)))
        for i, (_, g, lo, hi) in enumerate(gains):
            ax.plot([100 * lo, 100 * hi], [i, i], color=_BLUE, lw=2)
            ax.scatter([100 * g], [i], s=55, color=_BLUE, zorder=3, edgecolors="white")
            ax.annotate(f"{100 * g:+.1f}", (100 * g, i), xytext=(0, 8), textcoords="offset points", ha="center")
        ax.set_yticks(range(len(gains)), [g[0].replace(", ", ",\n") for g in gains], color=_INK)
        ax.set_ylim(len(gains) - 0.5, -0.5)
        ax.set_xlabel("points, 95 % interval over the subjects")
        ax.set_title("Is the gain real?" + (f" ({details['subjects']:,} subjects)" if details.get("subjects") else ""))

    by = details.get("by_photos") or {}

    def photos(ax):
        for off, m, c, label in ((-0.2, "alone", _BEFORE, "photo alone"), (0.2, "set", _AFTER, "with its set")):
            v = [100 * b[f"right_{m}"] / b["instances"] for b in by.values()]
            ax.bar([i + off for i in range(len(v))], v, width=0.37, color=c, label=label)
            for i, y in enumerate(v):
                ax.annotate(f"{y:.0f}", (i + off, y), xytext=(0, 3), textcoords="offset points", ha="center")
        ax.set_xticks(range(len(by)), [f"{k}\n({b['instances']:,})" for k, b in by.items()], color=_INK)
        ax.set_xlabel("other photos showing it (instances)")
        ax.set_ylim(0, 112)
        ax.grid(False, axis="x")
        ax.set_title("Instances all right, %", pad=22)
        ax.legend(**key)

    linked = details.get("linked") or {}

    def changes(ax):
        names = {"both": "right both ways", "fixed": "the set puts right", "broken": "the set spoils", "neither": "wrong both ways"}
        _bars(ax, [f"{n} ({linked[k]:,})" for k, n in names.items()], [100 * linked[k] / sum(linked.values()) for k in names],
              [_GREY, _BLUE, _ORANGE, "#d5d5d5"], "Instances in several photos, %", fmt="{:.1f}")

    heads = {h: b for h, b in (details.get("by_head") or {}).items() if b["instances"]}

    def corrected(ax):
        for off, k, c, label in ((-0.2, "fixed", _BLUE, "put right"), (0.2, "broken", _ORANGE, "spoilt")):
            v = [100 * b[k] / b["instances"] for b in heads.values()]
            ax.barh([i + off for i in range(len(v))], v, height=0.37, color=c, label=label)
            for i, (x, b) in enumerate(zip(v, heads.values())):
                ax.annotate(f"{b[k]:,}", (x, i + off), xytext=(4, 0), textcoords="offset points", va="center")
        ax.set_yticks(range(len(heads)), [f"{h}\n{100 * b['alone'] / b['instances']:.1f} to {100 * b['set'] / b['instances']:.1f} %"
                                          for h, b in heads.items()], color=_INK)
        ax.set_ylim(len(heads) - 0.5, -0.5)
        ax.set_xlim(0, max(ax.get_xlim()[1], 1) * 1.1)
        ax.grid(False, axis="y")
        ax.set_xlabel("% of the same instances, found both ways")
        ax.set_title("Each attribute, by the other photos", pad=22)
        ax.legend(**key)

    gate = "_gated" if "match_gated/f1" in metrics else ""  # the links as inference makes them
    links = [(n, metrics.get(k), c) for n, k, c in (
        ("photos alone, by embedding", f"reid{gate}/f1", _ORANGE), ("set matcher", f"match{gate}/f1", _BLUE),
        ("set matcher, perfect detection", "match_oracle/f1", _GREY), ("identities of a subject", "match/cluster_f1", _AQUA))]
    links = [r for r in links if _ok(r[1])]
    panels = [both, *[intervals] * bool(gains), *[photos] * bool(by), *[changes] * bool(sum(linked.values())),
              *[corrected] * bool(heads)]
    if links:
        panels.append(lambda ax: _bars(ax, *zip(*links), "Links between photos, F1"))
    plt = _use_agg()
    with plt.rc_context(_RC):
        across = min(3, len(panels))
        down = math.ceil(len(panels) / across)
        fig, axes = plt.subplots(down, across, figsize=(5.8 * across, 4.8 * down), squeeze=False)
        for ax, draw in zip(axes.flat, panels):
            draw(ax)
        for ax in axes.flat[len(panels):]:
            ax.axis("off")
        fig.tight_layout(h_pad=2.5, w_pad=2)
        _save(fig, plt, out_png)
    return True


# --------------------------------------------------------------------------------------------------------------- the page


def findings(metrics: dict, details: dict) -> list[str]:
    """What stands out in a validation, in a few sentences: each only if its numbers are there."""
    out = []
    costs = attribute_costs(metrics)
    if costs:
        whole, every = costs[0][1], costs[-1][1]
        text = f"Asking for every attribute too takes the mAP from {whole:.3f} to {every:.3f}."
        if len(costs) > 2:
            text += f" The one that costs most is {costs[1][0][2:]}: with it alone, {costs[1][1]:.3f}."
        out.append(text)
    mistakes = [(n, i, j, h, sum(row)) for h, c in _confusions(details).items() for i, row in enumerate(c)
                for j, n in enumerate(row) if i != j and n]
    if mistakes:
        n, i, j, h, there = max(mistakes)
        names = (details.get("categories") or {}).get(h) or {}
        name = lambda k: names[k] if k < len(names) else k  # noqa: E731
        out.append(f"The most frequent mistake: {h} {name(i)} read as {name(j)}, {n:,} of {there:,} ({100 * n / there:.0f} %).")
    classes = [r for r in _main_classes(details) if r["instances"] >= 20 and _ok(r["AP"])]
    if len(classes) > 3:
        worst = sorted(classes, key=lambda r: r["AP"])[:3]
        out.append("The classes of lowest AP, of those with 20 instances or more: "
                   + ", ".join(f"{r['name']} ({r['AP']:.2f})" for r in worst) + ".")
    sets = {k[5:]: v for k, v in metrics.items() if k.startswith("sets/")}
    for label, g, low, high in _gains(sets):
        verdict = "a gain" if low > 0 else "a loss" if high < 0 else "within the noise of these subjects"
        out.append(f"With the set, {label}: {100 * g:+.1f} points ({100 * low:+.1f} to {100 * high:+.1f}), {verdict}.")
    if _ok(sets.get("instances/agree_set")):
        out.append(f"Two photos of one instance give it the same attributes {100 * sets['instances/agree_alone']:.0f} % of the times "
                   f"alone, {100 * sets['instances/agree_set']:.0f} % with the set.")
    return out


_STYLE = """
body{font:15px/1.5 system-ui,sans-serif;color:#191919;background:#fff;margin:0 auto;max-width:1500px;padding:24px}
h1{font-size:22px;margin:0}h2{font-size:17px;margin:32px 0 8px}p{color:#666;margin:4px 0 12px;max-width:90ch}
.tiles{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}.tile{border:1px solid #e6e6e6;border-radius:8px;padding:12px 18px}
.tile span{color:#666;font-size:13px;display:block}.tile b{font-size:26px;font-weight:600}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:5px 12px;border-bottom:1px solid #e6e6e6;text-align:right;white-space:nowrap}
th{color:#666;font-weight:500;font-size:13px}th:first-child,td:first-child{text-align:left}tr.best{background:#eef5fd}
img{max-width:100%;height:auto;border:1px solid #e6e6e6;border-radius:8px}details{margin:24px 0}summary{cursor:pointer}
"""


def _table(head: list[str], rows: list[list], best: int | None = None) -> str:
    cell = lambda v: html.escape("-" if v is None or v != v else f"{v:.4f}" if isinstance(v, float) else str(v))  # noqa: E731
    return ("<div class=scroll><table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>" + "".join(
        f"<tr{' class=best' if i == best else ''}>" + "".join(f"<td>{cell(v)}</td>" for v in r) + "</tr>"
        for i, r in enumerate(rows)) + "</table></div>")


def _page(folder: Path, title: str, metrics: dict, details: dict, epoch, best_key) -> str:
    t, sets = _task(metrics), {k[5:]: v for k, v in metrics.items() if k.startswith("sets/")}
    tiles = [("mAP", metrics.get(f"{t}/mAP")), ("mAP with every attribute right", metrics.get(f"attrs/{t}/mAP")),
             ("What each photo has, F1", metrics.get("photo/f1")), ("F1 of the class alone", metrics.get("photo/f1_class")),
             ("Set mAP with every attribute right", sets.get(f"attrs/{t}/mAP_set"))]
    gain = sets.get("gain/right_linked")
    body = ["<div class=tiles>", *(f"<div class=tile><span>{html.escape(n)}</span><b>{v:.3f}</b></div>" for n, v in tiles if _ok(v)),
            *([f"<div class=tile><span>Instances all right, with the set</span><b>{100 * gain:+.1f} points</b></div>"]
              if _ok(gain) else []), "</div>"]
    said = findings(metrics, details)
    if said:
        body += ["<h2>What stands out</h2><ul>", *(f"<li>{html.escape(s)}</li>" for s in said), "</ul>"]

    def figure(name, head, text):
        path = folder / name
        if path.is_file():
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            body.append(f"<h2>{head}</h2><p>{text}</p><img alt='{head}' src='data:image/png;base64,{data}'>")

    if sets:
        body += ["<h2>A photo alone, and with its set</h2>",
                 _table(["", "alone", "with the set", "change"], [[n, a, b, f"{b - a:+.4f}"] for n, a, b in compared(sets)])]
        figure("multiview.png", "What the other photos bring", "Every annotated instance is followed from its photo alone to its "
               "set, so an instance that is missed counts both times: the accuracy of the attributes alone may fall just because the "
               "set finds more of the difficult ones. The intervals say how much the gain depends on the subjects validated, not how "
               "much another training would move it.")
    figure("attributes.png", "The attributes", "On the left, the mAP when a detection also needs that attribute right. In each "
           "confusion, a row is what is annotated and its cells what the model reads, in % of the instances found.")
    figure("classes.png", "The classes", "The distance between the two points is what the attributes cost that class.")
    groups = sorted({k.split("/", 1)[0] for k in {**metrics, **sets} if "=" in k.split("/", 1)[0] and not k.startswith("attrs=")})
    if groups:
        rows = [[g, metrics.get(f"{g}/{t}/mAP"), *(sets.get(f"{g}/{k}") for k in (f"{t}/mAP_alone", f"{t}/mAP_set", "match/f1"))]
                for g in groups]
        names = ["photos one by one, mAP", "sets: photo alone, mAP", "sets: with the set, mAP", "links, F1"]
        keep = [0] + [i for i in range(1, 5) if any(_ok(r[i]) for r in rows)]
        body += ["<h2>By group</h2>", _table([["", *names][i] for i in keep], [[r[i] for i in keep] for r in rows])]
    if (folder / "metrics.csv").is_file():
        fields, cols = _read_csv(folder / "metrics.csv")
        wanted = [("train/loss", "loss"), (f"val/{t}/mAP", "mAP"), (f"val/attrs/{t}/mAP", "mAP, attributes right"),
                  ("val/photo/f1", "photo F1"), (f"val/sets/{t}/mAP_alone", "alone: mAP"), (f"val/sets/{t}/mAP_set", "set: mAP"),
                  ("val/sets/instances/right_linked_alone", "alone: all right"), ("val/sets/instances/right_linked_set", "set: all right"),
                  ("val/sets/subject/f1_set", "set F1"),
                  *((f"val/aux_f1/{h}", f"{h} F1") for h in _heads(fields, "aux_acc")),
                  *((f"val/aux_mae/{h}", f"{h} error") for h in _heads(fields, "aux_mae"))]
        wanted = [(k, n) for k, n in wanted if k in cols]
        figure("metrics.png", "Every epoch", "The vertical line is the best epoch, and so are the numbers of each legend.")
        body += ["<h2>The epochs</h2>", _table(["epoch", *(n for _, n in wanted)], [
            [int(e), *(cols[k][i] for k, _ in wanted)] for i, e in enumerate(cols["epoch"])],
            cols["epoch"].index(epoch) if epoch in cols["epoch"] else None)]
    body += ["<details><summary>Every metric</summary>", _table(["", "value"], [[k, float(v)] for k, v in metrics.items()]),
             "</details>"]
    what = f"Epoch {epoch}{f', the best by {best_key}' if best_key else ''}." if epoch is not None else ""
    return (f"<!DOCTYPE html><html lang=en><meta charset=utf-8><title>{html.escape(title)}</title><style>{_STYLE}</style>"
            f"<h1>{html.escape(title)}</h1><p>{html.escape(what)}</p>{''.join(body)}</html>")


def write_report(folder, metrics: dict | None = None, details: dict | None = None, *, epoch: int | None = None,
                 best_key: str | None = None, title: str | None = None) -> str:
    """Draw a validation in ``folder``: ``attributes.png``, ``classes.png``, ``multiview.png`` (those it has data for),
    ``validation.json`` and ``report.html``, whose path it returns; with a ``metrics.csv`` there, ``metrics.png`` too.

    ``metrics`` and ``details`` are those of :func:`eomt.engine.train.validate_parts` or
    :func:`eomt.engine.validate.evaluate`, and ``epoch`` the one they are of. Without ``metrics``, the page is made again
    from the ``validation.json`` of the folder and its figures (in a training, after an epoch that was not the best); a run
    of an older version has none: what its ``metrics.csv`` says of the best epoch."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "validation.json"
    if metrics is None:
        if saved.is_file():
            rec = json.loads(saved.read_text())
            metrics, details, epoch, best_key = rec["metrics"], rec["details"], rec["epoch"], best_key or rec.get("best_key")
            redraw = False
        else:
            _, cols = _read_csv(folder / "metrics.csv")
            best_key = best_key or _own_key(cols)
            at, details, redraw = best_row(cols, best_key), {}, True
            metrics = {} if at is None else {k[4:]: v[at] for k, v in cols.items() if k.startswith("val/")}
            epoch = None if at is None else int(cols["epoch"][at])
    else:
        details, redraw = details or {}, True
        saved.write_text(json.dumps({"epoch": epoch, "best_key": best_key, "metrics": metrics, "details": details}))
    if redraw:
        sets = {k[5:]: v for k, v in metrics.items() if k.startswith("sets/")}
        for name, draw in (("attributes.png", lambda p: plot_attributes(metrics, details, p)),
                           ("classes.png", lambda p: plot_classes(metrics, details, p, set(details.get("regression") or {}))),
                           ("multiview.png", lambda p: plot_multiview(sets, details.get("sets") or {}, p))):
            if not draw(folder / name):  # nothing of it in this validation: nor an earlier one's figure
                (folder / name).unlink(missing_ok=True)
    if (folder / "metrics.csv").is_file():
        plot_metrics_csv(folder / "metrics.csv", folder / "metrics.png", best_key=best_key, best_epoch=epoch)
    out = folder / "report.html"
    out.write_text(_page(folder, title or folder.resolve().name, metrics, details, epoch, best_key), encoding="utf-8")
    return str(out)
