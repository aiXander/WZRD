# /// script
# dependencies = ["pillow"]
# ///
"""Draw the projector's light box (widest + tightest zoom) on phone photos taken
from candidate projector spots, to compare spots before the projector is there.

    uv run .claude/skills/show-prep/box_overlay.py photo1.jpg [photo2.jpg …] [--out DIR] [--centre X,Y]

Writes <name>_box.jpg next to each photo (or into --out). --centre puts the box
centre at X,Y (0–1 of the photo, default the middle). The calibration is read
from wzrd-app/src/components/setup/projectorBox.ts, its single source of truth.
"""

import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "wzrd-app/src/components/setup/projectorBox.ts"


def calibration() -> tuple[float, float]:
    text = SRC.read_text()
    num = lambda key: float(re.search(rf"\b{key}:\s*([\d.]+)", text).group(1))  # noqa: E731
    wide = num("wide")
    return wide, wide * num("throwWide") / num("throwTele")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--centre", default="0.5,0.5")
    a = ap.parse_args()
    cx, cy = (float(v) for v in a.centre.split(","))
    wide, tele = calibration()
    for p in a.photos:
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=max(24, w // 60))
        for frac, col, lab in [(wide, (255, 60, 60), "WIDEST"), (tele, (60, 200, 255), "TIGHTEST")]:
            bw = frac * max(w, h)
            bh = bw * 9 / 16
            x0, y0 = cx * w - bw / 2, cy * h - bh / 2
            d.rectangle([x0, y0, x0 + bw, y0 + bh], outline=col, width=max(4, w // 330))
            d.text((x0 + 16, y0 + 12), f"{lab} zoom · {frac * 100:.0f}% of the long side", fill=col, font=font)
        dest = (a.out or p.parent) / f"{p.stem}_box.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.thumbnail((2400, 2400))
        im.save(dest, quality=88)
        print(dest)


if __name__ == "__main__":
    main()
