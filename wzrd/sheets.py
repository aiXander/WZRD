"""Drawing sheets: paper the audience draws on, and their photos squared back onto the canvas.

A **sheet** is an A4 landscape page: the projector's light box (= the show's
canvas, at its true aspect) as a thick black frame, the building's contours
inside it, and a solid square at each corner of the frame. People draw on it,
someone photographs it with a phone, and `rectify_drawing` finds the four
squares, undoes the perspective and returns the drawing at canvas size, so a
stroke lands on the wall exactly where it was drawn on the paper.

    python -m wzrd.sheets make <show dir> [--name "het Pannenhuis"] [--sign PANNENHUIS]
    python -m wzrd.sheets rectify <photo> <show dir> [--out DIR]

Why it's built this way:
- **The photo is matched to the page it was printed from**, first by the page's own text and lines (SIFT), so a sheet
  turned any way, tilted, in shadow or with a corner covered or cut off is found. The black corner squares are the
  backup, found by a morphological opening (it erases the 1.4 mm frame, keeps the 6 mm squares).
- **Then the photo is bent until the printed lines coincide** (`_refine`), all over the box: a sheet that curls puts
  strokes up to 8 px off when only its corners or frame are used. The share of lines found (`fit`) says how
  sure it is, and refuses a photo that isn't a sheet.
- **The page layout is one set of numbers** (`Layout`), written into
  `print/sheets.json` beside the pages, so a sheet printed for an older show
  still squares up if the defaults change later.
- **The printed lines are taken from the page images themselves** (any A4 page
  PNG in the show's `print/`), so whatever was printed is what gets removed.
  Only neutral ink on a printed line is removed: a coloured stroke over a line survives.
- **Black ink sends no light**, so `light.png` turns neutral ink white and
  keeps a coloured stroke's hue at full brightness: everything drawn lights up.
- **A ballpoint line is 1-2 canvas px**, so nothing may thin it: the photo is
  area-shrunk before the warp (a straight warp from 2-4x the canvas drops
  samples and dashes the line), a faint line reaches full light, and grain is
  removed by component size, not an opening (which erased every line under
  2 px). Found on the Pannenhuis night, 2026-11-12: ballpoint drawings came
  out dashed and patchy on the wall.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

DPI = 300
_MM = DPI / 25.4
_FONTS = {
    "title": ("/System/Library/Fonts/Supplemental/Futura.ttc", 2),
    "body": ("/System/Library/Fonts/Supplemental/Futura.ttc", 0),
    "sign": ("/System/Library/Fonts/Supplemental/Rockwell.ttc", 2),
}


@dataclass(frozen=True)
class Layout:
    """Where things sit on the page, in mm. The box is the canvas; its height follows the canvas aspect."""

    page_w: float = 297.0
    page_h: float = 210.0
    box_w: float = 265.0
    box_top: float = 31.0
    frame: float = 1.4  # the frame's thickness, just outside the box
    mark: float = 6.0  # corner squares, touching the frame's outer corners

    def box(self, canvas: tuple[int, int]) -> tuple[float, float, float, float]:
        """(x0, y0, w, h) of the box in mm."""
        h = self.box_w * canvas[1] / canvas[0]
        return (self.page_w - self.box_w) / 2, self.box_top, self.box_w, h

    def mark_centres(self, canvas: tuple[int, int]) -> np.ndarray:
        """The four squares' centres relative to the box's top-left, in mm: TL, TR, BR, BL."""
        _, _, w, h = self.box(canvas)
        o = self.frame + self.mark / 2
        return np.array([[-o, -o], [w + o, -o], [w + o, h + o], [-o, h + o]], np.float64)


def _font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    path, index = _FONTS[kind]
    try:
        return ImageFont.truetype(path, size, index=index)
    except OSError:  # not macOS: Pillow's own font, same size
        return ImageFont.load_default(size)


# ---------------------------------------------------------------------------
# Making sheets
# ---------------------------------------------------------------------------
def _drop_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]


def _keep_strokes(alpha: np.ndarray, printed: np.ndarray, chroma: np.ndarray) -> np.ndarray:
    """What of `alpha` is drawn: drops specks of paper grain and neutral bits lying along a printed
    line (a pixel of misfit leaves its edge behind), keeps every stroke however thin. A morphological
    opening did this before and erased each pen line under 2 px, leaving ballpoint drawings dashed."""
    mask = (alpha > 0.3).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    area = np.maximum(st[:, cv2.CC_STAT_AREA], 1)
    # Wider than the floor's 7 px: a sheet that fits a few pixels off leaves a whole thin copy of the printed line.
    near = cv2.dilate((printed > 0.3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    on_print = np.bincount(lab.ravel(), near.ravel().astype(np.float64), n) / area
    grey = np.bincount(lab.ravel(), (chroma < 0.18).ravel(), n) / area
    dash = (np.minimum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) <= 4) & (area < 150)  # tinted by the lens or the light
    keep = (area >= 6) & ~((on_print > 0.8) & ((grey > 0.5) | dash))
    keep[0] = False
    return cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)  # with each stroke's soft edge


def _fill_holes(mask: np.ndarray, max_px: int) -> np.ndarray:
    return ~_drop_small(~mask, max_px)


VARIANTS = {
    "1_eenvoudig": ("Teken mee op {name}!", "Wie komt er op bezoek? Teken figuren, dieren, monsters… op en rond het gebouw.", "simple"),
    "2_met_details": ("Teken mee op {name}!", "Maak het gebouw van jou: teken in de ramen, op het dak, op de muren.", "detail"),
    "3_lichte_foto": ("Teken mee op {name}!", "Wat gebeurt er vannacht met het gebouw? Teken het erbovenop.", "photo"),
    "4_ramen": ("Wie woont er achter de ramen?", "Teken in elk raam en in de deur wie of wat daar woont.", "openings"),
}
FOOTER = "Alles wat je binnen het kader tekent, wordt vannacht licht op het gebouw. Gebruik stiften en teken stevig."


def make_sheets(show: Path, out: Path | None = None, name: str = "het gebouw", sign: str | None = None,
                layout: Layout = Layout()) -> list[Path]:
    """Write the sheet variants for a show (PNG + PDF each, one PDF of all) and `sheets.json`.

    Needs the show's conditioning maps (`regions_color`, `edges_canny`,
    `lineart_xdog`, `surface_mask`) and its pack's `surface_lit.png`. `sign`
    swaps a row of letter-sized blobs in the openings region for a board with
    that text set in type (a segmented shop sign comes out as broken letters).
    """
    show = Path(show)
    out = Path(out or show / "print")
    cond = show / "conditioning"
    rc = np.array(Image.open(cond / "regions_color.png").convert("RGB"))
    ch, cw = rc.shape[:2]
    _, _, bw_mm, bh_mm = layout.box((cw, ch))
    BW, BH = round(bw_mm * _MM), round(bw_mm * _MM * ch / cw)
    S = BW / cw

    def up(mask: np.ndarray, blur_mm: float = 0.9) -> np.ndarray:
        m = cv2.resize(mask.astype(np.float32), (BW, BH), interpolation=cv2.INTER_LINEAR)
        k = int(blur_mm * _MM) | 1
        return cv2.GaussianBlur(m, (k, k), 0) > 0.5

    def contour(mask: np.ndarray, width_mm: float) -> np.ndarray:
        k = max(3, int(width_mm * _MM) | 1)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, se) > 0

    # Regions by colour: the biggest is the base wall (its outline is the
    # silhouette), the one in the most separate pieces is the openings.
    cols, counts = np.unique(rc.reshape(-1, 3), axis=0, return_counts=True)
    regions = {tuple(c): _fill_holes(_drop_small(np.all(rc == c, -1), 60), 40)
               for c, n in zip(cols, counts) if c.any() and n > 500}
    if not regions:
        raise ValueError("regions_color has no regions: build the pack and the conditioning maps first")
    base = max(regions, key=lambda c: regions[c].sum())
    pieces = {c: cv2.connectedComponents(m.astype(np.uint8))[0] for c, m in regions.items()}
    opening_col = max((c for c in regions if c != base), key=lambda c: pieces[c], default=base)

    letters = np.zeros_like(regions[opening_col])
    board = None
    if sign:
        om = regions[opening_col]
        n, lab, st, _ = cv2.connectedComponentsWithStats(om.astype(np.uint8), 8)
        small = np.isin(lab, [i for i in range(1, n)
                              if st[i, cv2.CC_STAT_HEIGHT] < ch * 0.06 and st[i, cv2.CC_STAT_AREA] < 3000])
        row = cv2.morphologyEx(small.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 41), np.uint8))
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(row, 8)
        for i in range(1, n2):
            x, y, w, h = st2[i, :4]
            if w > 6 * h and np.count_nonzero(small & (lab2 == i)) > 1500:
                board = (x - 8, y - 6, x + w + 8, y + h + 6)
                letters |= small & (lab2 == i)
        regions[opening_col] = om & ~letters
    building = np.zeros((ch, cw), bool)
    for m in regions.values():
        building |= m
    building = _fill_holes(_drop_small(building | letters, 2000), 400)

    big = {c: up(m) for c, m in regions.items()}
    silhouette = contour(up(building, 3.0), 0.9)
    structure = silhouette.copy()
    for c in regions:
        if c != base:
            structure |= contour(big[c], 0.7)
    structure &= _drop_small(structure, int(40 * _MM * _MM))
    openings_ink = silhouette | contour(big[opening_col], 1.1)
    for c in regions:
        if c not in (base, opening_col):
            openings_ink |= contour(big[c], 0.6)

    canny = np.array(Image.open(cond / "edges_canny.png").convert("L")) > 127
    xdog = np.array(Image.open(cond / "lineart_xdog.png").convert("L")) > 127
    on_building = cv2.erode(building.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    inside_open = cv2.erode(regions[opening_col].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    det = (canny | xdog) & on_building & ~inside_open
    if board:
        det[board[1] - 4: board[3] + 4, board[0] - 4: board[2] + 4] = False
    det = _drop_small(cv2.dilate(det.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0, 70)
    detail = cv2.dilate(up(det, 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    detail = _drop_small(detail, int(6 * _MM * _MM))

    packs = sorted(p for p in (show / "packs").iterdir() if (p / "surface_lit.png").is_file())
    lit = Image.open(packs[-1] / "surface_lit.png") if packs else None
    ghost = None
    if lit is not None:
        g = np.array(lit.convert("L").resize((BW, BH), Image.LANCZOS), np.float32) / 255
        ghost = 0.9 + 0.1 * g  # 90–100 % white: recognisable, still drawable, and below the ink threshold

    sky_path = cond / "surface_mask.png"
    sky = up(~(np.array(Image.open(sky_path).convert("L")) > 127), 1.2) if sky_path.is_file() else np.zeros((BH, BW), bool)
    yy, xx = np.mgrid[:BH, :BW]
    hatch = sky & (((xx + yy) % int(4 * _MM)) < 3)

    ink = {"simple": structure, "detail": structure | detail, "photo": structure, "openings": openings_ink}
    out.mkdir(parents=True, exist_ok=True)
    written, pages = [], []
    for vname, (title, prompt, kind) in VARIANTS.items():
        if kind == "photo" and ghost is None:
            continue
        box = ghost.copy() if kind == "photo" else np.ones((BH, BW), np.float32)
        box[hatch] = 0.82
        box[ink[kind]] = 0
        pg = _page(Image.fromarray((box * 255).astype(np.uint8)), layout, (cw, ch), S, board, sign,
                   title.format(name=name), prompt, FOOTER + ("  Gearceerd = lucht, daar landt geen licht." if hatch.any() else ""))
        pg.save(out / f"{vname}.png", dpi=(DPI, DPI))
        pg.convert("RGB").save(out / f"{vname}.pdf", resolution=DPI)
        pages.append(pg.convert("RGB"))
        written.append(out / f"{vname}.png")
    pages[0].save(out / "alle_varianten.pdf", resolution=DPI, save_all=True, append_images=pages[1:])
    (out / "sheets.json").write_text(json.dumps(
        {"layout": asdict(layout), "canvas": [cw, ch], "dpi": DPI, "pages": [p.name for p in written]}, indent=2))
    return written


def _page(art: Image.Image, layout: Layout, canvas: tuple[int, int], S: float, board, sign,
          title: str, prompt: str, foot: str) -> Image.Image:
    BW, BH = art.size
    pg = Image.new("L", (round(layout.page_w * _MM), round(layout.page_h * _MM)), 255)
    d = ImageDraw.Draw(pg)
    x0 = (pg.width - BW) // 2
    y0 = round(layout.box_top * _MM)
    pg.paste(art, (x0, y0))
    fw = round(layout.frame * _MM)
    d.rectangle([x0 - fw, y0 - fw, x0 + BW + fw - 1, y0 + BH + fw - 1], outline=0, width=fw)
    cm = round(layout.mark * _MM)
    for cx, cy in [(x0 - fw, y0 - fw), (x0 + BW + fw, y0 - fw), (x0 - fw, y0 + BH + fw), (x0 + BW + fw, y0 + BH + fw)]:
        sx = -1 if cx <= x0 else 1
        sy = -1 if cy <= y0 else 1
        d.rectangle([min(cx, cx + sx * cm), min(cy, cy + sy * cm), max(cx, cx + sx * cm), max(cy, cy + sy * cm)], fill=0)
    if board and sign:
        sx0, sy0, sx1, sy1 = (round(c * S) for c in board)
        d.rounded_rectangle([x0 + sx0, y0 + sy0, x0 + sx1, y0 + sy1], radius=round(1.5 * _MM), outline=0,
                            width=round(0.8 * _MM), fill=255)
        size = sy1 - sy0
        while True:
            f = _font("sign", size)
            if (d.textlength(sign, font=f) < (sx1 - sx0) * 0.9 and size < (sy1 - sy0) * 0.75) or size < 8:
                break
            size -= 2
        st_w = round(0.45 * _MM)
        bx = d.textbbox((0, 0), sign, font=f, stroke_width=st_w)
        d.text((x0 + (sx0 + sx1 - bx[2] - bx[0]) // 2, y0 + (sy0 + sy1 - bx[3] - bx[1]) // 2), sign, font=f,
               fill=255, stroke_width=st_w, stroke_fill=0)
    mid = _font("body", round(4.2 * _MM))
    d.text((x0, round(8 * _MM)), title, font=_font("title", round(9 * _MM)), fill=0, anchor="lt")
    d.text((x0, round(19 * _MM)), prompt, font=mid, fill=60)
    d.text((x0 + BW, round(11 * _MM)), "naam: ____________________", font=mid, fill=0, anchor="rt")
    d.text((x0 + BW, round(19.5 * _MM)), "leeftijd: ______", font=mid, fill=0, anchor="rt")
    d.text((x0, y0 + BH + round(5.5 * _MM)), foot, font=_font("body", round(3.3 * _MM)), fill=90)
    return pg


# ---------------------------------------------------------------------------
# Squaring a photo of a sheet back onto the canvas
# ---------------------------------------------------------------------------
def _layout_for(show: Path | None) -> tuple[Layout, list[Path]]:
    """The layout the show's sheets were printed with, and its page images (templates)."""
    folder = Path(show) / "print" if show else None
    if folder and (folder / "sheets.json").is_file():
        meta = json.loads((folder / "sheets.json").read_text())
        return Layout(**meta["layout"]), [folder / p for p in meta.get("pages", []) if (folder / p).is_file()]
    pages = []
    if folder and folder.is_dir():
        size = (round(Layout.page_w * _MM), round(Layout.page_h * _MM))
        pages = [p for p in sorted(folder.glob("*.png")) if Image.open(p).size == size]
    return Layout(), pages


def find_marks(gray: np.ndarray, keep: int = 6) -> list[np.ndarray]:
    """Candidate sets of the four corner squares' centres in a photo (pixels, 4×2 each), likeliest first.

    Dark squares turn up in ordinary photos too (windows, tiles), so these are
    only candidates: `_find_sheet` keeps the one where the printed lines fit. Raises ValueError when no four squares are found."""
    long_side = max(gray.shape)
    f = 1600 / long_side
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray.copy()
    f = min(f, 1.0)
    # Paper brightness without the marks (a close wider than a square), then ink = clearly darker than the paper.
    k = max(15, int(max(small.shape) / 22) | 1)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    paper = cv2.GaussianBlur(paper, (k, k), 0).astype(np.float32) + 1
    dark = ((small.astype(np.float32) / paper) < 0.55).astype(np.uint8)

    found: list[tuple[float, np.ndarray]] = []
    side = max(small.shape)
    for r in np.unique(np.geomspace(side / 450, side / 70, 9).astype(int)):
        se = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1))
        opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, se)
        n, lab, st, cen = cv2.connectedComponentsWithStats(opened, 8)
        cands = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if not (2 * r < min(w, h) and max(w, h) < 7 * r):  # the kernel is a third to a half of a square
                continue
            if a < 0.75 * w * h or max(w, h) > 1.5 * min(w, h):
                continue
            cands.append((cen[i], a))
        if len(cands) < 4 or len(cands) > 10:
            continue
        for quad in itertools.combinations(cands, 4):
            areas = np.array([q[1] for q in quad], float)
            if areas.max() > 2.2 * areas.min():
                continue
            pts = _order(np.array([q[0] for q in quad], np.float64))
            hull = cv2.convexHull(pts.astype(np.float32))
            if len(hull) != 4:
                continue
            top, left = np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[3] - pts[0])
            aspect = max(top, left) / max(min(top, left), 1)
            if not 1.1 < aspect < 3.0:
                continue
            # Bigger quads win (the real marks span the sheet); squares of one size win over a mix.
            found.append((cv2.contourArea(hull) * (areas.min() / areas.max()), pts))
    if not found:
        raise ValueError("couldn't find the sheet's four corner squares: is the whole sheet in the photo, in focus?")
    out: list[np.ndarray] = []
    for _, pts in sorted(found, key=lambda t: -t[0]):  # the same squares found at several kernel sizes count once
        if all(np.abs(pts - o).max() > 0.01 * side for o in out):
            out.append(pts)
        if len(out) == keep:
            break
    return [o / f for o in out]


def _order(pts: np.ndarray) -> np.ndarray:
    """Clockwise from the top-left (by the image axes)."""
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]  # clockwise in image coords (y down), starting near -pi = left
    start = np.argmin(pts.sum(1))
    return np.roll(pts, -start, 0)


def _to_canvas(marks: np.ndarray, layout: Layout, canvas: tuple[int, int]) -> np.ndarray:
    """Homography photo → canvas pixels."""
    dst = layout.mark_centres(canvas) * canvas[0] / layout.box_w
    return cv2.getPerspectiveTransform(marks.astype(np.float32), dst.astype(np.float32))


_MARGIN = 9.0  # mm of paper round the box that alignment and paper brightness also look at: it holds the frame and squares


@dataclass(frozen=True, eq=False)
class _Page:
    """A printed page, ready to look for in a photo."""

    samples: tuple  # `_samples`
    features: tuple  # `_features`


@lru_cache(maxsize=16)  # a night squares many photos of the same few pages
def _load_page(path: Path, _mtime: int, layout: Layout, canvas: tuple[int, int]) -> _Page:
    image = np.array(Image.open(path).convert("L"))
    return _Page(_samples(image, layout, canvas), _features(image, 1500))


def _samples(page: np.ndarray, layout: Layout, canvas: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the page is checked against a photo: points on the edges of its printed lines (canvas px), the direction
    across the line at each, and the printed darkness along that direction, `_WIN` px either way."""
    s = canvas[0] / layout.box_w
    x0, y0, w, h = layout.box(canvas)
    m = round(_MARGIN * s)
    to_page = np.array([[_MM / s, 0, (x0 - _MARGIN) * _MM], [0, _MM / s, (y0 - _MARGIN) * _MM]], np.float32)
    ink = 1 - cv2.warpAffine(cv2.GaussianBlur(page, (0, 0), 0.4 * _MM / s), to_page, (canvas[0] + 2 * m, canvas[1] + 2 * m),
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255).astype(np.float32) / 255
    soft = cv2.GaussianBlur(ink, (0, 0), 1.2)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(soft, cv2.CV_32F, 0, 1) / 8
    mag = np.hypot(gx, gy)
    mag[:4], mag[-4:], mag[:, :4], mag[:, -4:] = 0, 0, 0, 0
    cell = 9  # the strongest edge of every 9x9 cell
    H, W = mag.shape[0] // cell, mag.shape[1] // cell
    blocks = mag[: H * cell, : W * cell].reshape(H, cell, W, cell).transpose(0, 2, 1, 3).reshape(H * W, -1)
    best = blocks.argmax(1)
    on = blocks.max(1) > 0.08
    pts = np.stack([np.arange(H * W) % W * cell + best % cell, np.arange(H * W) // W * cell + best // cell], 1)[on]
    normal = np.stack([gx[pts[:, 1], pts[:, 0]], gy[pts[:, 1], pts[:, 0]]], 1) / mag[pts[:, 1], pts[:, 0]][:, None]
    t = np.arange(-_WIN, _WIN + 1)
    prof = _look(soft, pts[:, None] + t[None, :, None] * normal[:, None])
    return (pts - m).astype(np.float32), normal.astype(np.float32), prof


_WIN = 13


def _look(img: np.ndarray, at: np.ndarray, border: float = 0.0) -> np.ndarray:
    return cv2.remap(img, at[..., 0].astype(np.float32), at[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderValue=border)


def _basis(pts: np.ndarray, degree: int, canvas: tuple[int, int]):
    """The terms u^i v^j of a polynomial over the canvas (-1..1 each way), one at a time."""
    u, v = pts[..., 0] / canvas[0] * 2 - 1, pts[..., 1] / canvas[1] * 2 - 1
    ui = np.ones_like(u)
    for i in range(degree + 1):
        term = ui
        for _ in range(degree + 1 - i):
            yield term
            term = term * v
        ui = ui * u


@dataclass
class _Fit:
    """Canvas px → photo px: a homography of the canvas point moved by a smooth bend (`coef`, a polynomial of `degree`)."""

    to_photo: np.ndarray
    canvas: tuple[int, int]
    degree: int = 1
    coef: np.ndarray | None = None  # terms × 2, canvas px
    fit: float = 0.0  # share of the printed line samples found where the page has them

    def shift(self, pts: np.ndarray) -> np.ndarray:
        out = np.zeros(pts.shape, np.float32)
        if self.coef is not None:
            for term, (cx, cy) in zip(_basis(pts, self.degree, self.canvas), self.coef):
                out[..., 0] += cx * term
                out[..., 1] += cy * term
        return out

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        p = pts + self.shift(pts)
        w = p @ self.to_photo[:, :2].T + self.to_photo[:, 2]
        return (w[..., :2] / w[..., 2:]).astype(np.float32)


def _refine(fit: _Fit, dark: np.ndarray, samples, rounds=((30, 2), (14, 4), (7, 5), (5, 6))) -> _Fit:
    """Bend `fit` until the page's printed lines lie on the photo's (`dark`: 0..1, neutral darkness).

    Each round looks (reach) px across every sampled line for the profile the page has there, then fits one smooth
    surface (degree) to all the offsets. A straight line only tells its offset across itself, so the fit is
    on that component alone. Robust: a stroke or a hand over a line gives strays, which the refits drop.
    """
    pts, normal, prof = samples
    tm = prof - prof.mean(1, keepdims=True)
    tm /= np.linalg.norm(tm, axis=1, keepdims=True) + 1e-6
    outside = np.pad(np.ones(dark.shape, np.float32), 1)
    for reach, degree in rounds:
        t = np.arange(-reach - _WIN, reach + _WIN + 1)
        at = fit(pts[:, None] + t[None, :, None] * normal[:, None])
        seen = _look(outside, at + 1).min(1) > 0.99
        win = np.lib.stride_tricks.sliding_window_view(_look(dark, at), 2 * _WIN + 1, axis=1)
        win = win - win.mean(-1, keepdims=True)
        spread = np.linalg.norm(win, axis=-1)
        ncc = np.einsum("nsk,nk->ns", win, tm) / (spread + 1e-6) * (spread > 0.15)
        o = np.arange(-reach, reach + 1)
        k = (ncc - 0.15 * np.abs(o) / reach).argmax(1)
        n = np.arange(len(k))
        c, left, right = ncc[n, k], ncc[n, np.maximum(k - 1, 0)], ncc[n, np.minimum(k + 1, 2 * reach)]
        off = o[k] + np.clip(0.5 * (left - right) / np.minimum(left - 2 * c + right, -1e-6), -0.5, 0.5)
        good = seen & (c > 0.7)
        if good.sum() < 60:
            return replace(fit, fit=0.0)
        B = np.stack(list(_basis(pts, degree, fit.canvas)), 1)
        A = np.concatenate([B * normal[:, :1], B * normal[:, 1:]], 1)
        y = (fit.shift(pts) * normal).sum(1) + off
        ridge = np.diag(np.tile([0.02 if i + j <= 1 else 0.3 for i in range(degree + 1) for j in range(degree + 1 - i)], 2))
        w = good.astype(np.float32)
        for scale in (reach / 2, reach / 4, max(1.0, reach / 8), 1.0 if reach < 10 else reach / 8):
            x, *_ = np.linalg.lstsq(np.concatenate([A * w[:, None], ridge]), np.concatenate([y * w, np.zeros(len(ridge))]), rcond=None)
            res = np.abs(A @ x - y)
            w = np.sqrt(good * np.clip(1 - (res / (3 * scale)) ** 2, 0, None) ** 2)
        fit = replace(fit, degree=degree, coef=x.reshape(2, -1).T, fit=float((good & (res < 1.5)).mean()))
    return fit


def _features(gray: np.ndarray, long_side: int) -> tuple[np.ndarray, np.ndarray]:
    f = min(1.0, long_side / max(gray.shape))
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    small = cv2.createCLAHE(3.0, (8, 8)).apply(small)  # a shadow or a dim room
    kp, des = cv2.SIFT_create(6000).detectAndCompute(small, None)
    return np.array([k.pt for k in kp], np.float32).reshape(-1, 2) / f, des


def _match_page(photo: tuple[np.ndarray, np.ndarray], page: _Page, layout: Layout, canvas: tuple[int, int]) -> np.ndarray | None:
    """Homography canvas → photo from the page's own text and lines: any rotation, corners hidden or cut off."""
    (pp, pd), (qp, qd) = photo, page.features
    if pd is None or qd is None or min(len(pd), len(qd)) < 8:
        return None
    pairs = cv2.BFMatcher().knnMatch(qd, pd, k=2)
    good = [m for m, n in pairs if m.distance < 0.8 * n.distance]
    if len(good) < 8:
        return None
    s = canvas[0] / layout.box_w
    x0, y0, _, _ = layout.box(canvas)
    src = (qp[[m.queryIdx for m in good]] / _MM - [x0, y0]) * s
    H, inliers = cv2.findHomography(src.astype(np.float32), pp[[m.trainIdx for m in good]], cv2.USAC_MAGSAC,
                                    0.005 * float(np.ptp(pp, 0).max()), maxIters=5000)
    return H if H is not None and inliers.sum() >= 12 else None


def _find_sheet(gray: np.ndarray, dark: np.ndarray, pages: list[_Page], layout: Layout, canvas: tuple[int, int]) -> _Fit:
    """Where the sheet is in a photo. First by the page's own text and lines; when that fails (a page
    drawn full), by its four corner squares, tried in all four rotations. Either way the printed lines decide."""
    photo = _features(gray, 1800)
    best = _Fit(np.eye(3), canvas)
    for page in pages:
        H = _match_page(photo, page, layout, canvas)
        if H is not None:
            best = max(best, _refine(_Fit(H, canvas), dark, page.samples), key=lambda f: f.fit)
        if best.fit > 0.8:  # found; which page it is, `_template` decides
            return best
    if best.fit > 0.6:
        return best
    no_marks = None
    try:
        quads = find_marks(gray)
    except ValueError as exc:
        quads, no_marks = [], exc
    for quad in quads:
        for turn in range(4):
            H = np.linalg.inv(_to_canvas(np.roll(_order(quad), -turn, 0), layout, canvas))
            for page in pages:
                best = max(best, _refine(_Fit(H, canvas), dark, page.samples), key=lambda f: f.fit)
    if best.fit < _MIN_FIT:
        raise no_marks or ValueError("found dark squares, but no sheet frame between them: "
                                     "is this one of the show's drawing sheets, whole in the photo?")
    return best


_MIN_FIT = 0.35  # sheets, also damaged ones, fit 0.5 or more; other photos under 0.15


# ---------------------------------------------------------------------------
# From the squared photo to the strokes
# ---------------------------------------------------------------------------
_GRAIN = 0.03  # stains, shadows and lamplight measure under 0.02 on real photos, crayon and pencil fills 0.05 and up


def _flatten(rgb: np.ndarray, margin: int) -> np.ndarray:
    """Divide out the light falling on the paper. `rgb` has `margin` px of undrawn paper round the box.

    A smooth quadratic through the paper-coloured pixels, then what it can't follow: shadows, two lamps of different
    colour, damp or stained patches. Those are smooth and fade out; what someone coloured in has grain, a strong
    colour or a sharp edge. A neutral darkening that runs on into the margin is a shadow however sharp or deep.
    """
    h, w = rgb.shape[:2]
    # The printed lines closed away: what's left is paper, fills and shadow.
    small = cv2.morphologyEx(cv2.resize(rgb, (320, max(2, round(320 * h / w))), interpolation=cv2.INTER_AREA),
                             cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
    sh, sw = small.shape[:2]
    v, u = np.mgrid[:sh, :sw].astype(np.float32) / np.float32([sh, sw]).reshape(2, 1, 1)
    X = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)
    top = small.max(-1)
    sat = (top - small.min(-1)) / (top + 1)
    keep = (top >= np.percentile(top, 40)) & (sat <= np.percentile(sat, 40) + 0.12)
    bg = np.empty_like(small)
    for ch in range(3):
        k = keep.copy()
        for _ in range(3):  # refit without the pixels the first fit calls ink
            coef, *_ = np.linalg.lstsq(X[k], small[..., ch][k], rcond=None)
            k &= small[..., ch] > (X @ coef) * 0.88
        bg[..., ch] = X @ coef
    bg = np.maximum(bg, 8)
    ratio = small / bg

    # Grain: how much a pixel typically differs from its surroundings, as a share of the paper there. A few pen lines don't count (a median).
    grey = cv2.min(cv2.min(rgb[..., 0], rgb[..., 1]), rgb[..., 2]).astype(np.float32)
    soft = cv2.GaussianBlur(grey, (0, 0), 3)
    grain = cv2.medianBlur(np.clip(np.abs(grey - soft) / np.maximum(soft, 8) * 1000, 0, 255).astype(np.uint8), 31)
    smooth = cv2.resize(grain, (sw, sh), interpolation=cv2.INTER_AREA) < _GRAIN * 1000
    low = ratio.min(-1)
    step = cv2.morphologyEx(cv2.GaussianBlur(ratio, (0, 0), 0.7), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(-1)
    # A tinted patch with a sharp edge most of the way round is a felt-tip fill.
    patch = ((low < 0.9) & smooth).astype(np.uint8)
    n, lab = cv2.connectedComponents(patch)
    rim = patch - cv2.erode(patch, np.ones((3, 3), np.uint8), borderValue=1)
    depth = cv2.dilate(1 - low, np.ones((9, 9), np.uint8))  # how dark the patch is just inside its edge
    sharp = cv2.dilate((step > 0.6 * depth).astype(np.uint8), np.ones((3, 3), np.uint8))
    filled = np.bincount(lab.ravel(), (rim * sharp).ravel(), n) > 0.5 * np.maximum(np.bincount(lab.ravel(), rim.ravel(), n), 1)
    filled[0] = False
    paper = smooth & (low > 0.55) & ~filled[lab]

    tint = ratio.max(-1) - ratio.min(-1)
    shade = ((ratio.mean(-1) < 0.93) & (ratio.mean(-1) > 0.25) & (tint < 0.1 * ratio.max(-1) + 0.02)).astype(np.uint8)
    n, lab = cv2.connectedComponents(shade)
    m = max(2, round(margin * sw / w * 0.6))
    border = np.ones((sh, sw), bool)
    border[m:-m, m:-m] = False
    share = np.bincount(lab[border], minlength=n) / (2 * m * (sh + sw))
    paper = (paper | ((share > 0.03)[lab] & (shade > 0))).astype(np.float32)
    if (k := paper > 0).mean() > 0.2:  # the first fit saw only the brightest paper, and can run wild in a dark corner
        bg = np.maximum(X @ np.linalg.lstsq(X[k], small[k], rcond=None)[0], 8)
        ratio = small / bg
    # The paper's own colour here; under a fill, that of the nearest paper.
    local = np.ones_like(ratio)
    for sigma in (24, 6, 1.5):
        weight = cv2.GaussianBlur(paper, (0, 0), sigma)[..., None]
        local = (cv2.GaussianBlur(ratio * paper[..., None], (0, 0), sigma) + 0.05 * local) / (weight + 0.05)
    bg = (bg * local).astype(np.float32)
    return np.clip(rgb.astype(np.float32) / np.maximum(cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC), 1), 0, 1)


def _template(pages: list[Path], layout: Layout, canvas: tuple[int, int], observed: np.ndarray) -> tuple[np.ndarray | None, str | None]:
    """What was printed in the box of whichever page this is: canvas-size darkness 0..1.

    The page is the one whose lines are found in the photo (`hit`) and that
    explains most of what's dark there (`explained`): a page whose lines are
    a subset of another's hits as well, but explains less. Pages with the same
    lines (plain, or over a pale photo) tie, so a page's pale photo only counts as
    printed when the photo shows it: otherwise it would eat thin pen strokes.
    `observed` is the photo's darkness 0..1 at canvas size.
    """
    dark = observed > 0.35
    best, best_name, best_score = None, None, 0.0
    x0, y0, bw, bh = layout.box(canvas)
    near_dark = cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for p in pages:
        g = np.array(Image.open(p).convert("L"))
        box = g[round(y0 * _MM): round((y0 + bh) * _MM), round(x0 * _MM): round((x0 + bw) * _MM)]
        printed = 1 - cv2.resize(box, canvas, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        lines = printed > 0.37
        if not lines.any():
            continue
        hit = float(near_dark[lines].mean())
        near_lines = cv2.dilate(lines.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        explained = float(near_lines[dark].mean()) if dark.any() else 0.0
        score = hit + explained
        if hit > 0.5 and score > best_score:
            pale = (cv2.dilate(lines.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0) & ~dark
            a, b = cv2.blur(observed, (5, 5))[pale], cv2.blur(printed, (5, 5))[pale]
            # On eight sheets without the pale photo at most 0.22; on a (simulated) one with it 0.48.
            if a.size and a.std() > 0 and b.std() > 0 and np.corrcoef(a, b)[0, 1] < 0.35:
                printed = np.where(near_lines | (cv2.dilate(printed, np.ones((3, 3), np.uint8)) > 0.115), printed, 0).astype(np.float32)  # the hatching is darker than any photo
            best, best_name, best_score = printed, p.stem, score
    return best, best_name


def _neutral_black(flat: np.ndarray, printed: np.ndarray) -> np.ndarray:
    """Takes the colour out of the photo's blacks. Under bluish light a phone records black print as dark blue (up to 40%
    blue on real sheets), which then counts as a coloured stroke. The printed lines are known to be black: what
    they show above their darkest channel is that cast."""
    line = printed > 0.6
    line[:12] = line[-12:] = line[:, :12] = line[:, -12:] = False  # the frame can lie just off the paper
    if line.sum() < 200:
        return flat
    cast = np.median(flat[line], 0)
    cast = np.minimum(cast - cast.min(), 0.6)
    return np.clip((flat - cast) / (1 - cast), 0, 1).astype(np.float32)


def _pale_fill(flat: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Light (0..1) for areas coloured in with a pen too pale for the plain threshold. Paper grain has no colour once it
    is averaged over a few pixels (under 0.02 on real sheets), a pale pink has 0.08."""
    colour = np.full(band.shape, np.inf, np.float32)
    for sigma in (2.5, 1):  # the small one too: a thin line spreads its colour over the paper beside it
        weight = cv2.GaussianBlur((~band).astype(np.float32), (0, 0), sigma)
        soft = cv2.GaussianBlur(flat * ~band[..., None], (0, 0), sigma) / np.maximum(weight, 1e-3)[..., None]
        colour = np.minimum(colour, np.where(weight > 0.05, np.ptp(soft, -1), 0))
    n, lab, st, _ = cv2.connectedComponentsWithStats((colour > 0.045).astype(np.uint8), 8)
    keep = (np.bincount(lab.ravel(), (colour > 0.08).ravel(), n) >= 100) & (st[:, cv2.CC_STAT_AREA] >= 400)
    keep[0] = False
    return np.where(band, 0, keep[lab] * np.clip((colour - 0.045) / 0.03, 0, 1)).astype(np.float32)


def _line_strength(darkness: np.ndarray) -> np.ndarray:
    """How dark each pixel is as part of a thin line, 0..1: averaged ~9 px along the line's own direction, so a pencil
    line adds up while paper grain cancels out. It must be darker than the paper on both sides, so a crease's shade
    and the rim of a dark blob score 0."""
    best = np.zeros_like(darkness)
    r = 8
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    for a in np.arange(12) * np.pi / 12:
        along, across = xx * np.cos(a) + yy * np.sin(a), -xx * np.sin(a) + yy * np.cos(a)
        g = np.exp(-(along / 3.2) ** 2 / 2)
        line = g * np.exp(-(across / 0.9) ** 2 / 2)
        here = cv2.filter2D(darkness, -1, line / line.sum())
        sides = [g * np.exp(-((across + off) ** 2) / 2) for off in (-4, 4)]
        best = np.maximum(best, here - np.maximum(*(cv2.filter2D(darkness, -1, k / k.sum()) for k in sides)))
    return best


_FAINT = 0.03  # line strength a stroke must reach somewhere. Higher drops half a pale drawing (0.036), lower lights show-through


def _faint_strokes(darkness: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Light for strokes too pale for the plain threshold (0..1): a line that is clearly there in one place is followed
    to where it nearly fades out. `band`: on or right beside a printed line, where only print would be found."""
    s = np.where(band, 0, _line_strength(np.where(band, 0, darkness)))
    grain = 1.4826 * np.median(np.abs(s[~band] - np.median(s[~band]))) if not band.all() else 0.0
    high = max(_FAINT, 6 * grain)
    # Beside a printed line its own soft edge looks like a pale stroke: ask for more there, and drop what only follows it.
    rim = cv2.dilate(band.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((s > np.where(rim, 1.6, 0.5) * high).astype(np.uint8), 8)
    strong = np.bincount(lab.ravel(), (s > high).ravel(), n)
    beside = np.bincount(lab.ravel(), rim.ravel(), n) / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
    keep = (strong >= 8) & (np.hypot(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= 14) & (beside < 0.7)
    keep[0] = False
    # Lit by each pixel's own share of the line's darkness, so a line keeps its width, its ends and the gaps beside it.
    own = cv2.GaussianBlur(np.where(band, 0, darkness), (0, 0), 0.7)
    core = cv2.dilate(own, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return keep[lab] * np.clip((own / np.maximum(core, 1e-3) - 0.35) / 0.35, 0, 1)


def _bridge(alpha: np.ndarray, band: np.ndarray, length: int) -> np.ndarray:
    """Join strokes across the printed lines they cross: inside `band` a pixel lights when a thin stroke runs up to the
    line on both sides in one direction."""
    pad = length
    a = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    a = a * (cv2.dilate(cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), np.ones((3, 3), np.uint8)) < 0.3)
    out = np.zeros_like(a)

    def segment(angle: float, r: int) -> np.ndarray:
        se = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        dx, dy = r * np.cos(angle), r * np.sin(angle)
        cv2.line(se, (round(r - dx), round(r - dy)), (round(r + dx), round(r + dy)), 1)
        return se

    for angle in np.arange(16) * np.pi / 16:
        along = cv2.morphologyEx(a, cv2.MORPH_OPEN, segment(angle, 4))
        out = np.maximum(out, cv2.morphologyEx(along, cv2.MORPH_CLOSE, segment(angle, length // 2)))
    return np.where(band, np.maximum(alpha, out[pad:-pad, pad:-pad]), alpha)


def _ink_light(flat: np.ndarray, alpha: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Each stroke's colour as light at full brightness (RGB 0..255); black, pencil and blue ballpoint turn white.

    A thin or soft-edged stroke is ink mixed with paper, so its own pixels look greyer than the ink is. How coloured
    an ink is, is read as chroma per darkness, averaged over the stroke nearby: paper mixed in cancels out of that. Too pale to tell from the paper's own tint: white. In `band`
    (on a printed line) the pixel is the print's black, so the stroke's colour beside it counts.
    """
    absorbed = cv2.GaussianBlur((1 - flat) * (alpha * ~band)[..., None], (0, 0), 2.5)
    deep = absorbed.max(-1)
    purity = (deep - absorbed.min(-1)) / np.maximum(deep, 1e-3)
    chroma = flat.max(-1) - flat.min(-1)
    own = np.where(chroma < 0.15, 0, 1.3 * chroma / np.maximum(flat.max(-1), 1e-3))
    sat = np.clip(np.maximum(own, np.clip((purity - 0.25) / 0.2, 0, 1) * np.clip((purity * deep - 0.04) / 0.04, 0, 1) * 0.6 * purity), 0, 1)
    # Blue ballpoint pressed hard is a greyish blue (purity up to 0.63 on eight real sheets); blue crayon starts at 0.69, and
    # purple felt-tip at hue 272. Xander wants pen as pure white, however dense.
    near = cv2.cvtColor((deep[..., None] - absorbed).astype(np.float32), cv2.COLOR_RGB2HSV)[..., 0]
    pen = np.clip((near - 200) / 10, 0, 1) * np.clip((272 - near) / 5, 0, 1) * np.clip((0.7 - purity) / 0.04, 0, 1)
    sat = sat * (1 - pen)
    colour = np.where((chroma < 0.15)[..., None], deep[..., None] - absorbed, flat)
    hue = cv2.cvtColor(colour.astype(np.float32), cv2.COLOR_RGB2HSV)[..., 0]
    return cv2.cvtColor(np.dstack([hue, sat.astype(np.float32), np.ones_like(hue)]), cv2.COLOR_HSV2RGB) * 255


def rectify_drawing(photo: str | Path, show: str | Path | None, canvas: tuple[int, int] | None, out_stem: str | Path,
                    corners: list[tuple[float, float]] | None = None) -> dict:
    """Square a phone photo of a sheet onto the canvas. Writes `<stem>.drawing.png`, `.strokes.png`, `.light.png`.

    `show` gives the sheets' layout and printed pages (`<show>/print/`), which the photo is matched to; without
    them only `corners` works, and no printed lines are removed. `canvas`
    defaults to the size in `sheets.json`. `corners`, for a photo that is refused: the drawn
    box's top-left, top-right, bottom-right and bottom-left corner in the (upright) photo, as fractions. Roughly is
    enough on a printed sheet: the printed lines pull it into place.
    """
    layout, pages = _layout_for(Path(show) if show else None)
    if canvas is None:
        meta = Path(show) / "print" / "sheets.json" if show else None
        if not (meta and meta.is_file()):
            raise ValueError("no canvas size: pass one, or make the sheets with `python -m wzrd.sheets make`")
        canvas = tuple(json.loads(meta.read_text())["canvas"])
    canvas = (int(canvas[0]), int(canvas[1]))
    img = np.array(ImageOps.exif_transpose(Image.open(photo)).convert("RGB"))
    known = [_load_page(p, p.stat().st_mtime_ns, layout, canvas) for p in pages]

    # Aligned at about canvas scale: enough for a fraction of a pixel, and grain averages out.
    f = min(1.0, 2000 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img
    top = small.max(-1)  # the brightest channel: black print is dark in it, crayon and coloured pens hardly
    k = max(15, max(top.shape) // 40 | 1)
    paper = cv2.blur(cv2.morphologyEx(top, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)), (k, k)).astype(np.float32)
    dark = cv2.GaussianBlur(1 - np.clip(top / np.maximum(paper, 1), 0, 1), (0, 0), 0.8).astype(np.float32)
    if corners:
        box = np.array([[0, 0], [canvas[0], 0], canvas, [0, canvas[1]]], np.float32)
        hand = _Fit(cv2.getPerspectiveTransform(box, (np.array(corners) * small.shape[1::-1]).astype(np.float32)), canvas)
        found = max((_refine(hand, dark, p.samples) for p in known), key=lambda t: t.fit, default=hand)
        if found.fit < _MIN_FIT:  # plain paper, or no print to hold on to: exactly where the hand put it
            found = replace(hand, fit=1.0)
    elif not known:
        raise ValueError("the show has no printed sheets (print/) to find in the photo: make them, or give the corners")
    else:
        found = _find_sheet(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), dark, known, layout, canvas)

    s = canvas[0] / layout.box_w
    m = round(_MARGIN * s)
    yy, xx = np.mgrid[-m:canvas[1] + m, -m:canvas[0] + m].astype(np.float32)
    at = found(np.stack([xx, yy], -1)) / f
    # A phone photo is 2-4x the canvas. Sampled straight, each canvas pixel sees 4 photo pixels
    # and a thin pen line falls between samples in places (a dashed line): area-shrink to ~1.25x first.
    k = float(np.median(np.hypot(*(at[m, m + 1:] - at[m, m:-1]).T))) / 1.25
    if k > 1:
        img = cv2.resize(img, (round(img.shape[1] / k), round(img.shape[0] / k)), interpolation=cv2.INTER_AREA)
        at = at / k
    wide = cv2.remap(img, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = (slice(m, -m), slice(m, -m))
    cut = ((at < 0) | (at > np.array(img.shape[1::-1], np.float32) - 1)).any(-1)[inside]
    bend = float(np.abs(found.shift(np.stack([xx, yy], -1)[inside][::8, ::8])).max()) / s

    flat = _flatten(wide, m)[inside]
    printed, page = _template(pages, layout, canvas, np.where(cut, 0, 1 - flat.min(-1)))
    if printed is None:
        printed = np.zeros(canvas[::-1], np.float32)
    # Corrected to tell ink from print; the strokes' colours stay as photographed (a dark blue would turn grey).
    level = _neutral_black(flat, printed)
    darkness = 1 - level.min(-1)
    darkness[cut] = 0
    chroma = np.minimum(np.ptp(level, -1), np.ptp(flat, -1))  # the cast varies over a photo: neutral in either is neutral
    # The frame sits just outside the box, but a pixel of misfit or blur brings it in along the edges.
    edge = max(2, round(0.6 * s))
    printed[:edge], printed[-edge:], printed[:, :edge], printed[:, -edge:] = 1, 1, 1, 1
    # Neutral ink is the kid's only where it's darker than what was printed there (lines widened for a
    # few pixels of misfit; a pale photo print counts too). Coloured ink is always theirs.
    printed = cv2.dilate(printed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    floor = np.where(chroma < 0.18, 0.12 + 1.5 * printed, 0.12)
    band = cv2.dilate((printed > 0.1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # Crayon leaves white grain that would be black holes in the light: an area that is mostly coloured in counts whole.
    fill = cv2.medianBlur((np.where(band, 0, darkness) * 255).astype(np.uint8), 7).astype(np.float32) / 255
    alpha = np.clip((np.maximum(darkness, fill) - floor) / 0.15, 0, 1).astype(np.float32)  # a ballpoint line reaches full light
    alpha *= _keep_strokes(alpha, printed, chroma)
    pale = _pale_fill(flat, band)
    pale[cut] = 0
    alpha = np.maximum(np.maximum(alpha, pale), _faint_strokes(darkness, band)).astype(np.float32)
    n, lab, st, _ = cv2.connectedComponentsWithStats((alpha > 0.2).astype(np.uint8), 8)
    # Specks that are pale too: grain of a dark photo, bits beside a stroke. A pen's dot is small but dark.
    peak = np.zeros(n)
    np.maximum.at(peak, lab.ravel(), cv2.GaussianBlur(darkness, (0, 0), 1.0).ravel())
    crumb = (st[:, cv2.CC_STAT_AREA] < 25) & (peak < 0.2)
    alpha[crumb[lab] & (lab > 0)] = 0
    alpha = _bridge(alpha, cv2.dilate(band.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0, round(4.2 * s))
    # A line of 1-2 px hardly shows on a facade: whatever is thinner than 3 px gets a soft pixel on each side.
    square = np.ones((3, 3), np.uint8)
    thin = np.clip(alpha - cv2.dilate(cv2.morphologyEx(alpha, cv2.MORPH_OPEN, square), square), 0, 1)
    alpha = np.maximum(alpha, 0.5 * cv2.dilate(thin, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))))

    light = _ink_light(flat, alpha, band) * alpha[..., None]
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {k: stem.with_name(f"{stem.name}.{k}.png") for k in ("drawing", "strokes", "light")}
    Image.fromarray((flat * 255).astype(np.uint8)).save(paths["drawing"])
    Image.fromarray(np.dstack([(flat * 255).astype(np.uint8), (alpha * 255).astype(np.uint8)])).save(paths["strokes"])
    Image.fromarray(light.astype(np.uint8)).save(paths["light"])
    warnings = []
    if found.fit < 0.5:
        warnings.append(f"only {found.fit:.0%} of the printed lines were found (a fold, a hand, very blurred?): strokes can sit a few pixels off")
    if cut.mean() > 0.01:
        warnings.append(f"{cut.mean():.0%} of the drawing is outside the photo")
    if page is None and pages:
        warnings.append("this isn't one of the show's printed pages, so the printed lines are still in strokes/light")
    ink = float((alpha > 0.5).mean())
    if ink < 0.002:
        warnings.append("almost nothing is drawn on this sheet")
    return {**{k: str(v) for k, v in paths.items()}, "canvas": list(canvas), "fit": round(found.fit, 3), "bend_mm": round(bend, 1),
            "page": page, "ink": round(ink, 4), "warnings": warnings}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="write a show's sheets into <show>/print/")
    mk.add_argument("show", type=Path)
    mk.add_argument("--out", type=Path)
    mk.add_argument("--name", default="het gebouw", help='how the title names the building ("het Pannenhuis")')
    mk.add_argument("--sign", help="replace a segmented shop sign with a board carrying this text")
    rc = sub.add_parser("rectify", help="square a photo of a sheet onto the show's canvas")
    rc.add_argument("photo", type=Path)
    rc.add_argument("show", type=Path)
    rc.add_argument("--out", type=Path, help="folder for the outputs (default: next to the photo)")
    a = ap.parse_args(argv)
    if a.cmd == "make":
        for p in make_sheets(a.show, a.out, a.name, a.sign):
            print(p)
    else:
        canvas = json.loads((a.show / "project.json").read_text())["canvas"]
        res = rectify_drawing(a.photo, a.show, canvas, (a.out or a.photo.parent) / a.photo.stem)
        json.dump(res, sys.stdout, indent=2)
        print()


if __name__ == "__main__":
    main()
