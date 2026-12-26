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
- **Corner squares, found by a morphological opening.** The squares touch the
  frame at its outer corners, so they are one connected blob with it; an
  opening with a kernel about half a square wide erases the 1.4 mm frame and any
  thin stroke but keeps the 6 mm squares. The kernel is swept because the
  sheet's size in the photo isn't known.
- **The page layout is one set of numbers** (`Layout`), written into
  `print/sheets.json` beside the pages, so a sheet printed for an older show
  still squares up if the defaults change later.
- **Which way up** comes from the header: the title side of the frame carries
  far more ink than the footer side, which also catches a sheet shot upside down.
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
from dataclasses import asdict, dataclass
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
    keep = (area >= 6) & ~((on_print > 0.8) & (grey > 0.5))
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
    only candidates: `rectify_drawing` keeps the one with a sheet's frame
    between its squares. Raises ValueError when no four squares are found."""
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


def _to_canvas(marks: np.ndarray, layout: Layout, canvas: tuple[int, int], margin_mm: float = 0.0) -> np.ndarray:
    """Homography photo → canvas pixels (optionally a canvas grown by margin_mm on every side)."""
    s = canvas[0] / layout.box_w
    dst = (layout.mark_centres(canvas) + margin_mm) * s
    return cv2.getPerspectiveTransform(marks.astype(np.float32), dst.astype(np.float32))


def _upright(marks: np.ndarray, gray: np.ndarray, layout: Layout, canvas: tuple[int, int]) -> np.ndarray:
    """Order the marks TL, TR, BR, BL of the *sheet*: the long side is the top, and the title side is up."""
    if np.linalg.norm(marks[1] - marks[0]) < np.linalg.norm(marks[3] - marks[0]):
        marks = np.roll(marks, -1, 0)  # a portrait photo of a landscape sheet
    s = canvas[0] / layout.box_w
    _, _, _, bh = layout.box(canvas)
    band = 22.0  # mm of header (or footer) beyond the frame

    def ink(m: np.ndarray) -> float:
        H = _to_canvas(m, layout, canvas, margin_mm=band)
        size = (round(canvas[0] + 2 * band * s), round(canvas[1] + 2 * band * s))
        w = cv2.warpPerspective(gray, H, size, borderValue=255).astype(np.float32)
        top = w[: round((band - 4) * s)]
        bottom = w[-round((band - 4) * s):]
        paper = np.percentile(w, 90) + 1
        return float((top / paper < 0.6).mean() - (bottom / paper < 0.6).mean())

    return marks if ink(marks) >= ink(np.roll(marks, 2, 0)) else np.roll(marks, 2, 0)


_TRY_SIDES = (1920, 1600, 1300, 1000)  # long sides, in px, a photo is also traced at
_MARGIN = 9.0  # mm of paper kept round the box while tracing the frame: room for a few mm of bend


def _wide(img: np.ndarray, marks: np.ndarray, layout: Layout, canvas: tuple[int, int]) -> np.ndarray:
    """The photo squared onto the canvas plus `_MARGIN` mm of paper on every side."""
    s = canvas[0] / layout.box_w
    size = (round(canvas[0] + 2 * _MARGIN * s), round(canvas[1] + 2 * _MARGIN * s))
    return cv2.warpPerspective(img, _to_canvas(marks, layout, canvas, _MARGIN), size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def _trace_frame(wide: np.ndarray, layout: Layout, canvas: tuple[int, int]) -> tuple[dict, float, float]:
    """Where each side of the printed frame really is, in a squared photo (`_wide`, grey).

    A sheet that bends bows the frame; the squares at its corners stay put.
    Every ~4 mm along each side, the outermost dark run about as thick as the
    frame is its centre (outermost, because only blank margin lies outside it
    and the building's lines lie inside). A smooth curve through those points,
    pinned at the corners, gives the side's offset from where a flat sheet
    has it: `{side: offset in px per canvas px along it}`. Also returns the share
    of samples on that curve (`fit`) and of blank margin just outside it
    (`margin`): an ordinary photo with four dark squares has neither.
    """
    s = canvas[0] / layout.box_w
    W, H = canvas
    o = _MARGIN * s
    paper = np.percentile(wide, 90) + 1
    dark = wide / paper < 0.55
    centre = layout.frame / 2 * s
    reach = (_MARGIN - 1.0) * s  # outward: blank paper up to the squares; inward: the same distance
    curves, hits, margins = {}, [], []
    for side in ("top", "bottom", "left", "right"):
        length = W if side in ("top", "bottom") else H
        ts = np.arange(10 * s, length - 10 * s, 4 * s)
        found_t, found_d = [], []
        for t in ts:
            across = int(round(t + o))
            # Image coordinates of a profile from the blank margin outside, inward through where a flat frame is.
            if side == "top":
                at = o - centre
                pos = np.arange(int(at - reach), int(at + reach))
            elif side == "bottom":
                at = o + H + centre
                pos = np.arange(int(at + reach), int(at - reach), -1)
            elif side == "left":
                at = o - centre
                pos = np.arange(int(at - reach), int(at + reach))
            else:
                at = o + W + centre
                pos = np.arange(int(at + reach), int(at - reach), -1)
            prof = dark[pos, across] if side in ("top", "bottom") else dark[across, pos]
            edges = np.flatnonzero(np.diff(np.concatenate([[0], prof.astype(np.int8), [0]])))
            runs = list(zip(edges[::2], edges[1::2]))  # [start, end) of each dark run, outermost first
            run = next(((a, b) for a, b in runs if 0.6 * layout.frame * s <= b - a <= 2.6 * layout.frame * s), None)
            if run is None:
                continue
            found_t.append(t)
            found_d.append((pos[run[0]] + pos[run[1] - 1]) / 2 - at)
            gap = prof[max(0, run[0] - int(3.3 * s)): max(0, run[0] - int(0.6 * s))]
            margins.append(float(1 - gap.mean()) if gap.size else 0.0)
        u = np.array(found_t) / length
        d = np.array(found_d)
        keep = np.ones(len(u), bool)
        coef = np.zeros(5)
        for _ in range(3):  # a degree-4 curve pinned at both corners; drop strays (a stroke over the frame) and refit
            uu = np.concatenate([u[keep], [0, 1]])
            dd = np.concatenate([d[keep], [0, 0]])
            wts = np.concatenate([np.ones(keep.sum()), [10, 10]])
            if keep.sum() < 4:
                break
            coef = np.polyfit(uu, dd, 4, w=wts)
            keep = np.abs(np.polyval(coef, u) - d) < 1.0 * s
        hits.append((keep.sum(), len(ts)))
        curves[side] = np.polyval(coef, (np.arange(length) + 0.5) / length) if keep.sum() >= 4 else np.zeros(length)
    fit = sum(h for h, _ in hits) / max(1, sum(n for _, n in hits))
    margin = float(np.mean(margins)) if margins else 0.0
    return curves, fit, margin


def _unbend(wide: np.ndarray, curves: dict, layout: Layout, canvas: tuple[int, int]) -> np.ndarray:
    """The box, with the frame's traced bends taken out: each side's offset, blended across the sheet."""
    s = canvas[0] / layout.box_w
    W, H = canvas
    o = _MARGIN * s
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    u, v = (xx + 0.5) / W, (yy + 0.5) / H
    dy = (1 - v) * curves["top"][None, :] + v * curves["bottom"][None, :]
    dx = (1 - u) * curves["left"][:, None] + u * curves["right"][:, None]
    return cv2.remap(wide, (xx + o + dx).astype(np.float32), (yy + o + dy).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _flatten(rgb: np.ndarray) -> np.ndarray:
    """Divide out the light falling on the paper: a smooth quadratic fitted to the paper-coloured pixels."""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (160, max(2, round(160 * h / w))), interpolation=cv2.INTER_AREA).astype(np.float64)
    sh, sw = small.shape[:2]
    yy, xx = np.mgrid[:sh, :sw]
    X = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], -1).reshape(-1, 6) / [1, sw, sh, sw * sw, sw * sh, sh * sh]
    v = small.max(-1).reshape(-1)
    sat = (small.max(-1) - small.min(-1)).reshape(-1) / (v + 1)
    keep = (v > np.percentile(v, 40)) & (sat < 0.25)
    bg = np.empty((h, w, 3), np.float32)
    by, bx = np.mgrid[:h, :w].astype(np.float32)
    bx, by = bx * sw / w, by * sh / h  # the small image's pixel grid, so the same normalisation applies
    Xb = [np.ones_like(bx), bx / sw, by / sh, bx * bx / (sw * sw), bx * by / (sw * sh), by * by / (sh * sh)]
    for ch in range(3):
        y = small[..., ch].reshape(-1)
        k = keep.copy()
        for _ in range(2):  # refit without the pixels the first fit calls ink
            coef, *_ = np.linalg.lstsq(X[k], y[k], rcond=None)
            k &= y > (X @ coef) * 0.85
        bg[..., ch] = sum(c * t for c, t in zip(coef, Xb))
    return np.clip(rgb.astype(np.float32) / np.maximum(bg, 1), 0, 1)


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
                printed = np.where(near_lines, printed, 0).astype(np.float32)
            best, best_name, best_score = printed, p.stem, score
    return best, best_name


def _find_sheet(img: np.ndarray, layout: Layout, canvas: tuple[int, int]) -> tuple[np.ndarray, dict, float]:
    """The sheet's corner squares in a photo, the bends of its frame (`_trace_frame`) and how well they fit."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # Whether the frame traces well depends on the photo's size (grain, blur), so a sheet refused at one size passes
    # at the next: try a few and keep the best fit.
    checked, no_marks = [], None
    long_side = max(gray.shape)
    for side in [long_side] + [s for s in _TRY_SIDES if s < long_side]:
        f = side / long_side
        small = gray if f == 1 else cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        try:
            quads = find_marks(small)
        except ValueError as exc:
            no_marks = exc
            continue
        for quad in quads:
            m = _upright(_order(quad), small, layout, canvas)
            curves, fit, margin = _trace_frame(_wide(small, m, layout, canvas).astype(np.float32), layout, canvas)
            checked.append((fit, margin, m / f, curves))
    if not checked:
        raise no_marks
    fit, margin, marks, curves = max(checked, key=lambda t: t[0] + t[1])
    if fit < 0.7 or margin < 0.7:
        raise ValueError("found dark squares, but no sheet frame between them: "
                         "is this one of the show's drawing sheets, whole in the photo?")
    return marks, curves, fit


def rectify_drawing(photo: str | Path, show: str | Path | None, canvas: tuple[int, int] | None, out_stem: str | Path,
                    corners: list[tuple[float, float]] | None = None) -> dict:
    """Square a phone photo of a sheet onto the canvas. Writes `<stem>.drawing.png`, `.strokes.png`, `.light.png`.

    `show` gives the sheets' layout and printed pages (`<show>/print/`); without
    them the default layout is used and no printed lines are removed. `canvas`
    defaults to the size in `sheets.json`. `corners`, for a photo whose corner squares can't be found: the drawn
    box's top-left, top-right, bottom-right and bottom-left corner in the (upright) photo, as fractions.
    """
    layout, pages = _layout_for(Path(show) if show else None)
    if canvas is None:
        meta = Path(show) / "print" / "sheets.json" if show else None
        if not (meta and meta.is_file()):
            raise ValueError("no canvas size: pass one, or make the sheets with `python -m wzrd.sheets make`")
        canvas = tuple(json.loads(meta.read_text())["canvas"])
    canvas = (int(canvas[0]), int(canvas[1]))
    img = np.array(ImageOps.exif_transpose(Image.open(photo)).convert("RGB"))
    if corners:
        box = np.array([[0, 0], [canvas[0], 0], canvas, [0, canvas[1]]], np.float32) * layout.box_w / canvas[0]
        to_photo = cv2.getPerspectiveTransform(box, (np.array(corners) * img.shape[1::-1]).astype(np.float32))
        marks = cv2.perspectiveTransform(layout.mark_centres(canvas)[None], to_photo)[0]
        fit, curves = 1.0, {k: np.zeros(canvas[k in ("left", "right")]) for k in ("top", "bottom", "left", "right")}
    else:
        marks, curves, fit = _find_sheet(img, layout, canvas)
    # A phone photo is 2-4x the canvas. Warped straight down, each canvas pixel samples 4 photo pixels
    # and a thin pen line falls between samples in places (a dashed line): area-shrink to ~1.25x first.
    k = max(float(np.linalg.norm(marks[1] - marks[0])), float(np.linalg.norm(marks[2] - marks[1]))) / (1.25 * canvas[0])
    if k > 1:
        img = cv2.resize(img, (round(img.shape[1] / k), round(img.shape[0] / k)), interpolation=cv2.INTER_AREA)
        marks = marks / k
    rgb = _unbend(_wide(img, marks, layout, canvas), curves, layout, canvas)
    bend = max(float(np.abs(c).max()) for c in curves.values()) / (canvas[0] / layout.box_w)

    flat = _flatten(rgb)
    darkness = 1 - flat.min(-1)
    chroma = flat.max(-1) - flat.min(-1)
    printed, page = _template(pages, layout, canvas, darkness)
    if printed is None:
        printed = np.zeros(canvas[::-1], np.float32)
    # The frame sits just outside the box, but a pixel of misfit or blur brings it in along the edges.
    edge = max(2, round(0.6 * canvas[0] / layout.box_w))
    printed[:edge], printed[-edge:], printed[:, :edge], printed[:, -edge:] = 1, 1, 1, 1
    # Neutral ink is the kid's only where it's darker than what was printed there (lines widened for a
    # few pixels of misfit; a pale photo print counts too). Coloured ink is always theirs.
    printed = cv2.dilate(printed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    floor = np.where(chroma < 0.18, 0.12 + 1.5 * printed, 0.12)
    alpha = np.clip((darkness - floor) / 0.15, 0, 1).astype(np.float32)  # a faint ballpoint line reaches full light
    alpha *= _keep_strokes(alpha, printed, chroma)

    hsv = cv2.cvtColor((flat * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = np.where(chroma < 0.15, 0, np.clip(hsv[..., 1] * 1.3, 0, 255))
    light_hsv = np.stack([hsv[..., 0], sat, np.full_like(sat, 255)], -1).astype(np.uint8)
    light = cv2.cvtColor(light_hsv, cv2.COLOR_HSV2RGB).astype(np.float32) * alpha[..., None]

    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {k: stem.with_name(f"{stem.name}.{k}.png") for k in ("drawing", "strokes", "light")}
    Image.fromarray((flat * 255).astype(np.uint8)).save(paths["drawing"])
    Image.fromarray(np.dstack([(flat * 255).astype(np.uint8), (alpha * 255).astype(np.uint8)])).save(paths["strokes"])
    Image.fromarray(light.astype(np.uint8)).save(paths["light"])
    warnings = []
    if fit < 0.75:
        warnings.append(f"only {fit:.0%} of the frame was traced (a fold, a hand over it?): strokes can sit a few pixels off")
    if page is None and pages:
        warnings.append("this isn't one of the show's printed pages, so the printed lines are still in strokes/light")
    ink = float((alpha > 0.5).mean())
    if ink < 0.002:
        warnings.append("almost nothing is drawn on this sheet")
    return {**{k: str(v) for k, v in paths.items()}, "canvas": list(canvas), "fit": round(fit, 3), "bend_mm": round(bend, 1),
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
