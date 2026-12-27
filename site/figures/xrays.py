"""The four X-rays of the README and the page: two views of each breast of an invented exam. They are synthetic, noise and
curves drawn by this file, and no real image was used. 6 px are 1 mm.

    python site/figures/xrays.py      # -> site/assets/{R,L}_{CC,MLO}.webp and site/figures/outlines.js, then run export.py

The outlines are keyed by finding: 0 the calcifications, 1 and 2 the masses. site/index.html holds a copy of them.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

HERE = Path(__file__).resolve().parent
W, H = 900, 1200
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def fnoise(rng, beta, h=H, w=W, lo=0.0):
    """Noise with a 1/f^beta spectrum, from the frequency ``lo`` on."""
    f = np.hypot(np.fft.fftfreq(h)[:, None] * h / w, np.fft.rfftfreq(w)[None]) * w
    f[0, 0] = 1
    amp = np.where(f < lo, 0, f ** (-beta / 2))
    amp[0, 0] = 0
    z = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((h, w))) * amp, s=(h, w))
    return ((z - z.mean()) / z.std()).astype(np.float32)


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def spline(pts, n=600):
    p = np.array(pts, float)
    t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.linspace(0, t[-1], n)
    return np.c_[CubicSpline(t, p[:, 0])(s), CubicSpline(t, p[:, 1])(s)]


def breast(view):
    """The edge of a left breast, chest wall on the left, and the place of its nipple."""
    if view == "CC":
        y = np.linspace(58, 1142, 700)
        v = (y - 600) / 542
        v = v + 0.05 * (1 - v ** 2)
        x = 735 * np.clip(1 - np.abs(v) ** 2.25, 0, 1) ** 0.60
        return np.c_[x, y], (735, 588)
    p = spline([(452, -40), (520, 120), (612, 300), (700, 480), (752, 660), (738, 815), (655, 950), (500, 1050),
                (300, 1112), (90, 1138), (-120, 1146)])
    return p, (752, 672)


def blob(cx, cy, r, rng, rough, ratio=1.0, angle=0.0, n=240, ks=(2, 3, 4, 5, 7)):
    """An ellipse whose radius wavers with the harmonics ``ks``, the more the rougher."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = np.ones(n)
    for k in ks:
        rad += rough / np.sqrt(k) * rng.normal() * np.cos(k * th + rng.uniform(0, 6.28))
    x, y = r * rad * np.cos(th), r * rad * np.sin(th) * ratio
    c, s = np.cos(angle), np.sin(angle)
    return np.c_[cx + c * x - s * y, cy + s * x + c * y]


def fill(poly):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


def lines(polys, widths, vals):
    m = np.zeros((H, W), np.float32)
    for p, w, v in zip(polys, widths, vals):
        layer = np.zeros((H, W), np.uint8)
        cv2.polylines(layer, [np.round(p * 16).astype(np.int32)], False, 255, max(1, int(w)), cv2.LINE_AA, 4)
        m = np.maximum(m, layer.astype(np.float32) / 255 * v)
    return m


def render(job):
    """One X-ray: the breast, its glandular tissue as strands that fan out of the nipple, vessels, muscle and findings."""
    side, view, seed, lesions, dense = job
    gain = .47 if view == "CC" else .40
    rng = np.random.default_rng(seed)
    edge, nip = breast(view)
    poly = np.r_[[[-300, edge[0, 1]]], edge, [[-300, edge[-1, 1]]]]
    yy = np.linspace(-1, 1, 40)
    bump = np.c_[nip[0] + 24 * np.sqrt(np.clip(1 - yy ** 2, 0, 1)) - 6, nip[1] + 27 * yy]
    body = np.maximum(fill(poly), fill(bump))
    pad = 400
    big = np.pad(body > 0.5, ((pad, pad), (pad, 0)), mode="edge")
    d = distance_transform_edt(np.pad(big, ((0, 0), (0, 1))))[pad:pad + H, pad:pad + W].astype(np.float32)
    thick = 1 - (1 - np.clip(d / 150, 0, 1)) ** 2.6

    dx, dy = nip[0] - XX, YY - nip[1]
    r = np.hypot(dx, dy)
    tilt = 0.0 if view == "CC" else 0.42
    th = np.arctan2(dy, dx) + tilt                          # 0: from the nipple straight back (up and back in MLO)
    pol = rng.standard_normal((900, 700)).astype(np.float32)
    strands = []
    for s_r, s_t in ((60, 9), (34, 3.2), (22, 1.5)):
        z = gaussian_filter(pol[rng.permutation(900)], (s_t, s_r))
        z = (z - z.mean()) / z.std()
        warp = 15 * fnoise(rng, 4.4)
        strands.append(map_coordinates(z, [(th + 1.8) / 3.6 * 899 + warp, np.clip(r, 0, 1390) / 2], order=1, mode="reflect"))
    n1, n2, n3 = fnoise(rng, 3.3), fnoise(rng, 3.0, lo=5), fnoise(rng, 2.6, lo=14)
    env = np.exp(-(th / 0.72) ** 2) * smooth(r, 25, 170) * (1 - smooth(r, 470, 800)) * smooth(d, 18, 120)
    g = env * np.clip(0.62 + 0.34 * n1 + 0.26 * strands[0] + 0.16 * strands[1], 0, 1.7) ** 1.35
    for cx, cy, sx, sy, a in dense:
        g += a * np.exp(-((XX - cx) / sx) ** 2 - ((YY - cy) / sy) ** 2) * np.clip(0.85 + 0.25 * n2 + 0.18 * strands[1], 0, 2)
    ridge = lambda z, p: np.clip(1 - np.abs(z) / 1.15, 0, 1) ** p  # noqa: E731
    web = 0.17 * ridge(n2 + 0.5 * strands[1], 7) + 0.055 * ridge(n3, 6) + 0.10 * ridge(strands[2] + 0.4 * n3, 6)
    img = thick * (0.150 + gain * g + web * (0.55 + 0.75 * np.clip(g, 0, 1)) + 0.012 * fnoise(rng, 1.4))
    img += 0.13 * np.exp(-((d - 5) / 4.2) ** 2) * body

    ves = []                                                  # vessels
    for _ in range(4):
        y0 = nip[1] + rng.uniform(-330, 330)
        xs = np.linspace(-10, nip[0] - rng.uniform(120, 260), 7)
        ys = np.linspace(y0, nip[1] + (y0 - nip[1]) * 0.45, 7) + rng.normal(0, 20, 7)
        ves.append(spline(np.c_[xs, ys]))
    img += 0.075 * gaussian_filter(lines(ves, rng.uniform(3, 7, 4), rng.uniform(.6, 1, 4)), 1.4) * thick

    if view == "MLO":                                         # pectoral muscle
        e = spline([(335, -40), (300, 90), (240, 240), (160, 390), (70, 520), (-30, 640)])
        flat = fill(np.r_[[[-300, -40]], e, [[-300, 640]]])
        pec = gaussian_filter(flat, 7)
        inside = np.clip(distance_transform_edt(np.pad(flat > .5, ((40, 0), (300, 0)), mode="edge"))[40:, 300:] / 170, 0, 1)
        u, v = XX * .80 + YY * .60, -XX * .60 + YY * .80       # fibres along the muscle
        fib = gaussian_filter(rng.standard_normal((1500, 1500)), (2.2, 90))
        fib /= fib.std()
        fib = map_coordinates(fib, [(u * -.05 + v) % 1499, (u + v * .1) % 1499], order=1)
        img = img * (1 - .35 * pec) + pec * (.13 + .15 * inside ** .8 + .016 * n1 + .008 * fib) * smooth(d, 0, 90)

    marks = []
    for L in lesions:
        x, y, R, con = L["x"], L["y"], L["r"], L["contrast"]
        lr = np.random.default_rng(L["seed"])
        if L["kind"] == "spiculated":
            p = blob(x, y, R, lr, L.get("rough", .15), L.get("ratio", .88), L.get("angle", 0.3), ks=(2, 3, 5, 7, 9, 11))
            core = gaussian_filter(fill(p), 4.5)
            sp, wd, va = [], [], []
            for a in np.linspace(0, 2 * np.pi, 30, endpoint=False) + lr.normal(0, .09, 30):
                ln, bend = R * lr.uniform(1.5, 2.9), lr.normal(0, .22)
                t = np.linspace(.55, 1, 5)
                for k in range(4):                            # tapering: thinner and fainter outwards
                    q = np.linspace(t[k], t[k + 1], 8)
                    rr = R * .7 + (ln - R * .7) * (q - .55) / .45
                    sp.append(np.c_[x + rr * np.cos(a + bend * q ** 2), y + rr * np.sin(a + bend * q ** 2) * .95])
                    wd.append(4 - k), va.append(1 - .22 * k)
            spic = gaussian_filter(lines(sp, wd, va), 1.3)
            halo = np.exp(-((np.hypot(XX - x, YY - y) / (R * 1.9)) ** 2))
            img += con * (core * (0.92 + .10 * n3 * .5) + .36 * spic * (1 - core) + .16 * halo)
        elif L["kind"] == "oval":
            p = blob(x, y, R, lr, 0.018, L.get("ratio", .72), L.get("angle", -.35), ks=(2, 3))
            soft = gaussian_filter(fill(p), L.get("edge", 1.6))
            rim = np.clip(gaussian_filter(fill(p), 7) - soft, 0, 1)
            img += con * soft * (1 + .05 * n3) - .10 * con * rim * 2
        else:                                                 # a group of microcalcifications
            pts = []
            while len(pts) < L["n"]:
                q = lr.normal(0, 1, 2)
                if np.hypot(*q) < 1.7:
                    pts.append((x + q[0] * R * .74, y + q[1] * R * .6))
            c = np.zeros((H, W), np.float32)
            for px, py in pts:
                c = np.maximum(c, fill(blob(px, py, lr.uniform(2.0, 4.6), lr, .22, lr.uniform(.5, 1), lr.uniform(0, 3))) * lr.uniform(.6, 1))
            img += con * gaussian_filter(c, .9)
            hull = cv2.convexHull(np.array(pts, np.float32))[:, 0]
            c0 = hull.mean(0)
            p = spline(np.r_[hull, hull[:1]], 200)
            p = c0 + (p - c0) * (1 + 13 / np.maximum(np.hypot(*(p - c0).T), 1))[:, None]
        marks.append({"id": L["id"], "poly": p})

    img = 1 - np.exp(-2.05 * np.clip(img, 0, None))
    img = gaussian_filter(img, .7) + .011 * gaussian_filter(rng.standard_normal((H, W)), .7) * (.4 + body)
    img = np.clip((img - .015) / .90, 0, 1) ** .96
    rgb = np.stack([img * 244, img * 250, img * 255], -1) + np.array([7, 9, 11]) * (1 - img[..., None])
    out = {}
    for m in marks:
        q = np.array(m["poly"], float)
        if side == "R":
            q[:, 0] = W - q[:, 0]
        out[m["id"]] = {"poly": np.round(q[::2], 1).tolist(), "box": [*q.min(0).round(1).tolist(), *q.max(0).round(1).tolist()]}
    rgb = rgb.clip(0, 255).astype(np.uint8)
    if side == "R":                                           # the right breast is drawn as a left one and mirrored
        rgb = rgb[:, ::-1].copy()
    name = f"{side}_{view}"
    Image.fromarray(rgb).save(HERE.parent / f"assets/{name}.webp", quality=92, method=6)
    return name, out


XRAYS = [
    ("L", "CC", 11, [dict(id=1, kind="spiculated", x=395, y=372, r=46, contrast=.40, seed=5),
                     dict(id=2, kind="oval", x=452, y=848, r=37, contrast=.24, seed=8)],
     [(330, 470, 190, 170, .30)]),
    ("L", "MLO", 23, [dict(id=1, kind="spiculated", x=430, y=372, r=46, contrast=.44, seed=21, angle=1.0, rough=.12),
                      dict(id=2, kind="oval", x=486, y=836, r=36, contrast=.20, seed=9, ratio=.78, angle=.4, edge=5)],
     [(480, 812, 165, 140, .66), (360, 640, 170, 120, .16)]),
    ("R", "CC", 37, [dict(id=0, kind="calcifications", x=440, y=430, r=42, n=26, contrast=.95, seed=3)],
     [(340, 520, 200, 190, .26)]),
    ("R", "MLO", 41, [dict(id=0, kind="calcifications", x=462, y=560, r=42, n=26, contrast=.95, seed=4)],
     [(400, 640, 190, 190, .24)]),
]

if __name__ == "__main__":
    with Pool(4) as pool:
        outlines = dict(pool.map(render, XRAYS))
    (HERE / "outlines.js").write_text("const OUTLINES = " + json.dumps(outlines, separators=(",", ":")) + ";\n")
