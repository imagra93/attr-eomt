"""The pictures of the README, and the one that links to the page show: figures.html, photographed with Chrome.

    python site/figures/export.py [hero what why views how social]      # -> site/assets/*.webp and social.jpg

It needs Google Chrome, and a connection for the fonts. The README asks for each figure in the theme of its reader
(``what.webp`` and ``what-dark.webp``); ``hero`` and ``social`` are always dark.
"""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SIZES = {"hero": (1280, 806), "what": (1280, 560), "why": (1280, 500), "views": (1280, 566), "how": (1280, 536),
         "social": (1200, 630)}


def export(name, theme=""):
    w, h = SIZES[name]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-first-run", "--disable-sync",
                        "--password-store=basic", "--disable-background-networking", "--hide-scrollbars",
                        "--allow-file-access-from-files", "--default-background-color=00000000",
                        f"--force-device-scale-factor={1 if name == 'social' else 1.5}", f"--window-size={w},{h}",
                        "--virtual-time-budget=6000", f"--user-data-dir={tmp}/chrome", f"--screenshot={tmp}/shot.png",
                        f"{(HERE / 'figures.html').as_uri()}?f={name}&theme={theme}"],
                       check=True, capture_output=True, timeout=40)
        image = Image.open(f"{tmp}/shot.png").convert("RGBA")
    if name == "social":
        path = HERE.parent / "assets/social.jpg"
        image.convert("RGB").save(path, quality=90, optimize=True)
    else:
        path = HERE.parent / f"assets/{name}{'-dark' if theme else ''}.webp"
        image.save(path, method=6, **(dict(lossless=True, quality=100) if name == "why" else dict(quality=92)))
    return f"{path.name}: {image.width} x {image.height}, {path.stat().st_size / 1024:.0f} KB"


if __name__ == "__main__":
    names = sys.argv[1:] or list(SIZES)
    jobs = [(n, t) for n in names for t in (("",) if n in ("hero", "social") else ("", "dark"))]
    with ThreadPoolExecutor(5) as pool:
        print(*pool.map(lambda job: export(*job), jobs), sep="\n")
