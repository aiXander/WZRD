# /// script
# dependencies = ["numpy", "pillow"]
# ///
"""Regenerate every logo and icon from one flat-colour square image.

    uv run wzrd-app/scripts/brand_assets.py <source.png>

Needs `potrace` (brew) and the app's pnpm deps. Writes:
  brand/wzrd-logo-source.png    the original, kept for the next regeneration
  public/wzrd-logo.svg          wordmark on transparent, tight crop (TopBar)
  public/wzrd-logo.webp         the original as webp, square on black
  public/favicon.svg + .png     browser tab icon: the wordmark on a full-bleed black tile
  src-tauri/icons/*             program icon: the wordmark on a macOS-grid rounded tile

The tracer assumes pure additive colour: each channel is thresholded on its own,
which yields at most the 7 colours of RGB overlap. Each traced layer also covers
every layer painted after it, so no background shows through between colours.
"""
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

APP = Path(__file__).resolve().parent.parent
UPSCALE = 4  # traced pixels per source pixel: edges land between source pixels
CANVAS = 1024
APP_TILE_MARGIN = 100  # macOS icon grid: an 824 px tile on a 1024 px canvas
APP_TILE_RADIUS = 185
FAVICON_RADIUS = 180
TILE_PADDING = 44  # wordmark to tile edge
TAURI_ICONS = ["icon.png", "icon.icns", "icon.ico", "32x32.png", "128x128.png", "128x128@2x.png"]

# Paint order, bottom to top: (R, G, B) bits and the colour they stand for.
LAYERS = [
    ((0, 0, 1), "#0000ff"),
    ((1, 0, 0), "#ff0000"),
    ((0, 1, 0), "#00ff00"),
    ((0, 1, 1), "#00ffff"),
    ((1, 0, 1), "#ff00ff"),
    ((1, 1, 0), "#ffff00"),
    ((1, 1, 1), "#ffffff"),
]


def trace_layers(source: Image.Image, work: Path) -> tuple[str, tuple[int, int, int, int]]:
    """Return the SVG <path> elements in upscaled pixel coordinates and their bounding box."""
    big = source.convert("RGB").resize((source.width * UPSCALE, source.height * UPSCALE), Image.LANCZOS)
    pixels = np.asarray(big.filter(ImageFilter.GaussianBlur(UPSCALE * 0.5)))
    lit = pixels > 127
    codes = lit[..., 0] * 4 + lit[..., 1] * 2 + lit[..., 2]
    order = {4 * r + 2 * g + b: i for i, ((r, g, b), _) in enumerate(LAYERS)}
    rank = np.vectorize(lambda c: order.get(int(c), -1))(codes)

    paths = []
    for i, (_, color) in enumerate(LAYERS):
        pbm = work / f"layer{i}.pbm"
        Image.fromarray(np.where(rank >= i, 0, 255).astype("uint8")).convert("1").save(pbm)
        out = subprocess.run(
            ["potrace", str(pbm), "--svg", "--flat", "--unit", "1", "--turdsize", "60", "--opttolerance", "0.4", "-o", "-"],
            capture_output=True, text=True, check=True,
        ).stdout
        d = " ".join(re.findall(r'\sd="([^"]+)"', out))
        if d:
            flip = re.search(r'transform="([^"]+)"', out).group(1)
            paths.append(f'<path fill="{color}" transform="{flip}" d="{d}"/>')

    # Bounding box of real letter mass: stray specks that survive thresholding don't stretch it.
    mass = rank >= 0
    columns = np.flatnonzero(mass.sum(axis=0) > UPSCALE * 2)
    rows = np.flatnonzero(mass.sum(axis=1) > UPSCALE * 2)
    return "\n".join(paths), (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)


def wordmark_svg(paths: str, box: tuple[int, int, int, int]) -> str:
    x0, y0, x1, y1 = box
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} {y0} {x1 - x0} {y1 - y0}" role="img" aria-label="WZRD">\n{paths}\n</svg>\n'


def tile_svg(paths: str, box: tuple[int, int, int, int], margin: int, radius: int) -> str:
    """The wordmark centred on a black rounded square, filling the tile's width."""
    x0, y0, x1, y1 = box
    side = CANVAS - 2 * margin
    width = side - 2 * TILE_PADDING
    height = width * (y1 - y0) / (x1 - x0)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS} {CANVAS}">\n'
        f'<rect x="{margin}" y="{margin}" width="{side}" height="{side}" rx="{radius}" fill="#000"/>\n'
        f'<svg x="{margin + TILE_PADDING}" y="{(CANVAS - height) / 2:.1f}" width="{width}" height="{height:.1f}" '
        f'viewBox="{x0} {y0} {x1 - x0} {y1 - y0}">\n{paths}\n</svg>\n</svg>\n'
    )


def tauri_icon(svg: Path, out: Path, *flags: str) -> None:
    subprocess.run(["pnpm", "--silent", "tauri", "icon", str(svg), "-o", str(out), *flags], cwd=APP, check=True, capture_output=True)


def main(source_path: Path) -> None:
    source = Image.open(source_path)
    (APP / "brand").mkdir(exist_ok=True)
    keep = APP / "brand/wzrd-logo-source.png"
    if source_path.resolve() != keep.resolve():
        shutil.copyfile(source_path, keep)
    source.convert("RGB").save(APP / "public/wzrd-logo.webp", quality=95, method=6)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        paths, box = trace_layers(source, work)
        (APP / "public/wzrd-logo.svg").write_text(wordmark_svg(paths, box))

        favicon = APP / "public/favicon.svg"
        favicon.write_text(tile_svg(paths, box, 0, FAVICON_RADIUS))
        tauri_icon(favicon, work / "favicon", "--png", "64")
        shutil.copyfile(work / "favicon/64x64.png", APP / "public/favicon.png")

        app_tile = work / "app-icon.svg"
        app_tile.write_text(tile_svg(paths, box, APP_TILE_MARGIN, APP_TILE_RADIUS))
        tauri_icon(app_tile, work / "icons")
        for name in TAURI_ICONS:
            shutil.copyfile(work / "icons" / name, APP / "src-tauri/icons" / name)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
