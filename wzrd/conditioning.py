"""
Conditioning maps of a show's surface: clean pictures of its shape that agents
hand to generators (TextureFlow's shape input, Nano Banana references) and read
in shaders (any PNG binds as an effect's ``image``), so new content follows the
real wall.

Made from the pack show setup built: its lit crop (``surface_lit.png``, the
projector's white on the wall = where light lands), its region masks and, when it
has one, its depth map. Every map is a PNG at the canvas size, one fixed filename
per map, in one folder (``<show>/conditioning/``). Convention: **white = the
feature** (an edge, a region, near), black = nothing, so a map projected as-is
lights exactly what it names. Cheap on purpose: OpenCV only, about a second for
the whole set at 1376×768.

    edges_canny        thin edges of every visible shape (ControlNet canny style)
    edges_direction    edges coloured by the way they run (hue = angle)
    lineart_xdog       XDoG line drawing, white lines on black
    surface_soft       the lit crop smoothed and faded: broad shapes, no specks or holes
    surface_mask       where there is a surface to land on (white) vs sky/voids (black)
    surface_pale       the pale materials, where projected light reads best (white)
    regions_color      each region one flat, distinct colour (black = no region)
    regions_outline    the borders between regions, white on black
    regions_distance   per region: 0 at its edge, 1 at its deepest inside point
    depth_normals      surface normals from the depth map (RGB = xyz, OpenGL, up = +G)
    depth_contours     lines of equal depth, like a topographic map

A map whose input the show lacks is not written: no depth map -> no surface_mask
/ depth_*; no regions -> no regions_*; a surface_mask that would be all white (no
sky or voids in frame) is skipped too, since it says nothing.

Usage::

    python -m wzrd.conditioning projects/fey            # the show's current pack -> projects/fey/conditioning/
    python -m wzrd.conditioning projects/fey/packs/main -o out/ --maps edges_canny regions_color
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

from .align_aids import sobel_hsv

PathLike = Union[str, Path]
FOLDER = "conditioning"


# ──────────────────────────────────────────────────────────────────────────────
# Inputs
# ──────────────────────────────────────────────────────────────────────────────

class Surface:
    """Everything a map is made from, read once from a pack."""

    def __init__(self, pack_dir: PathLike, depth: Optional[PathLike] = None):
        self.pack_dir = Path(pack_dir)
        self._depth_path = Path(depth) if depth else self.pack_dir / "depth.png"
        manifest = json.loads((self.pack_dir / "pack.json").read_text())
        self.size = tuple(manifest["projector_resolution"])  # (w, h)
        lit = self.pack_dir / manifest.get("surface_lit", "surface_lit.png")
        if not lit.is_file():
            lit = self.pack_dir / manifest["surface"]
        self.lit = _read_bgr(lit, self.size)
        self.regions = self._masks(manifest)
        self.depth = self._depth()

    def _masks(self, manifest: dict) -> List[np.ndarray]:
        """Binary region masks (bool), in z order (later paints over earlier)."""
        regions = manifest.get("regions") or manifest.get("layers") or []  # "layers": packs before the rename
        regions = sorted(regions, key=lambda r: r.get("z", 0))
        out = []
        for r in regions:
            m = cv2.imread(str(self.pack_dir / r["mask"]), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            if (m.shape[1], m.shape[0]) != self.size:
                m = cv2.resize(m, self.size, interpolation=cv2.INTER_LINEAR)
            out.append(m >= 128)
        return out

    def _depth(self) -> Optional[np.ndarray]:
        """The depth map as float 0..1 (near = 1, 0 = no surface), or None."""
        p = self._depth_path
        if not p.is_file():
            return None
        d = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if d is None:
            return None
        if d.ndim == 3:
            d = d[..., 0]
        d = d.astype(np.float32) / (65535.0 if d.dtype == np.uint16 else 255.0)
        if (d.shape[1], d.shape[0]) != self.size:
            d = cv2.resize(d, self.size, interpolation=cv2.INTER_LINEAR)
        return d

    @property
    def on_surface(self) -> np.ndarray:
        """Where the depth map sees a surface (all True without a depth map)."""
        if self.depth is None:
            return np.ones((self.size[1], self.size[0]), bool)
        return self.depth > 0.004

    @property
    def gray(self) -> np.ndarray:
        return cv2.cvtColor(self.lit, cv2.COLOR_BGR2GRAY)

def _read_bgr(path: Path, size) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read {path}")
    if (img.shape[1], img.shape[0]) != tuple(size):
        img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
    return img


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _scale(s: Surface, frac: float) -> float:
    """A length as a fraction of the canvas height, in pixels (maps look alike at any canvas)."""
    return max(0.5, frac * s.size[1])


def _drop_specks(mask: np.ndarray, min_px: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[labels]


def _fill_holes(mask: np.ndarray, max_px: int) -> np.ndarray:
    """Fill enclosed holes smaller than *max_px*."""
    return ~_drop_specks(~mask, max_px + 1) | mask if max_px > 0 else mask


# ──────────────────────────────────────────────────────────────────────────────
# Maps (each: Surface -> uint8 image at the canvas, or None when its input is missing)
# ──────────────────────────────────────────────────────────────────────────────

def _calm(s: Surface) -> np.ndarray:
    """Greyscale smoothed by an edge-preserving filter: texture (tiles, foliage,
    brick) flattened, shape outlines kept. What the line maps trace."""
    g = s.gray
    for _ in range(2):
        g = cv2.bilateralFilter(g, 0, 30, _scale(s, 0.006))
    return g


def edges_canny(s: Surface) -> np.ndarray:
    """Thin edges of every visible shape, traced on the calmed photo (texture
    left out), thresholds from its own gradient, fragments shorter than ~2 % of
    the height dropped."""
    g = _calm(s)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    hi = float(np.percentile(mag, 90))
    e = cv2.Canny(g, 0.4 * hi, hi) > 0
    return _u8(_drop_specks(e, int(_scale(s, 0.02))))


def edges_direction(s: Surface) -> np.ndarray:
    """Edges coloured by the way they run (hue = angle), brighter where stronger."""
    return sobel_hsv(s.lit)


def _xdog(s: Surface, fine: float, broad: float) -> np.ndarray:
    """Difference of Gaussians as ControlNet's scribble XDoG does it: how much
    darker each pixel is than its surroundings (0..1, 1 = ink), on the calmed photo."""
    g = _calm(s).astype(np.float32) / 255.0
    g1 = cv2.GaussianBlur(g, (0, 0), _scale(s, fine))
    g2 = cv2.GaussianBlur(g, (0, 0), _scale(s, broad))
    return np.clip(g2 - g1, 0, 1)


def lineart_xdog(s: Surface) -> np.ndarray:
    """A clean line drawing: XDoG thresholded, white lines on black."""
    d = _xdog(s, 0.0008, 0.006)
    lines = d > max(0.035, float(np.percentile(d, 88)))
    return _u8(_drop_specks(lines, int(_scale(s, 0.03))))


def surface_soft(s: Surface) -> np.ndarray:
    """The lit crop with specks and small holes gone and edges kept: broad shapes,
    contrast faded toward the middle so nothing is pure white or pure black."""
    img = cv2.medianBlur(s.lit, 2 * int(_scale(s, 0.005)) + 1)
    r = int(_scale(s, 0.008))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    for _ in range(3):
        img = cv2.bilateralFilter(img, 0, 40, _scale(s, 0.012))
    img = cv2.GaussianBlur(img, (0, 0), _scale(s, 0.004)).astype(np.float32) / 255.0
    return _u8(0.12 + 0.76 * img)


def _clean_mask(s: Surface, m: np.ndarray) -> np.ndarray:
    area = s.size[0] * s.size[1]
    m = _drop_specks(m, int(area * 0.0005))
    m = _fill_holes(m, int(area * 0.002))
    r = int(_scale(s, 0.003))
    return cv2.morphologyEx(_u8(m), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))


def surface_mask(s: Surface) -> Optional[np.ndarray]:
    """Where there is a surface for light to land on (white) vs sky and voids
    (black): the depth map's nonzero area, cleaned. Needs a depth map; None when
    it would be (nearly) all white, i.e. the frame has no sky or voids."""
    if s.depth is None:
        return None
    m = _clean_mask(s, s.depth > 0.004)
    return None if (m > 0).mean() > 0.99 else m


def surface_pale(s: Surface) -> np.ndarray:
    """The pale materials (white): where projected light reads best. The smoothed
    lit crop's brighter part (Otsu split over the surface only, so sky never
    counts when there is a depth map), specks and small holes cleaned."""
    g = cv2.cvtColor(surface_soft(s), cv2.COLOR_BGR2GRAY)
    on = s.on_surface
    t, _ = cv2.threshold(g[on].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _clean_mask(s, (g > t) & on)


def _palette(n: int) -> List[tuple]:
    """*n* well-separated saturated colours (BGR), golden-ratio hue steps."""
    out = []
    for i in range(n):
        h = (i * 0.61803398875) % 1.0
        v = 1.0 if i % 2 == 0 else 0.78
        r, g, b = colorsys.hsv_to_rgb(h, 0.85, v)
        out.append((int(b * 255), int(g * 255), int(r * 255)))
    return out


def regions_color(s: Surface) -> Optional[np.ndarray]:
    """Each region one flat colour (z order: upper regions win), black elsewhere.
    Region i (pack order by z) gets palette colour i, so it is stable per pack."""
    if not s.regions:
        return None
    out = np.zeros((s.size[1], s.size[0], 3), np.uint8)
    for m, c in zip(s.regions, _palette(len(s.regions))):
        out[m] = c
    return out


def _label_map(s: Surface) -> np.ndarray:
    lab = np.zeros((s.size[1], s.size[0]), np.int32)
    for i, m in enumerate(s.regions, 1):
        lab[m] = i
    return lab


def regions_outline(s: Surface) -> Optional[np.ndarray]:
    """The borders of every region (incl. against the background), ~2 px, white on black."""
    if not s.regions:
        return None
    lab = _label_map(s).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    edge = cv2.dilate(lab, k) != cv2.erode(lab, k)
    return _u8(edge)


def regions_distance(s: Surface) -> Optional[np.ndarray]:
    """Inside each region, how far from its own edge: 0 at the edge, 1 at its
    deepest point (each region normalised on its own). Glows, insets, pulses."""
    if not s.regions:
        return None
    lab = _label_map(s)
    out = np.zeros(lab.shape, np.float32)
    for i in range(1, lab.max() + 1):
        m = (lab == i).astype(np.uint8)
        if not m.any():
            continue
        d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        out = np.where(m > 0, d / max(d.max(), 1e-6), out)
    return _u8(np.sqrt(out))


def _smooth_depth(s: Surface) -> np.ndarray:
    return cv2.bilateralFilter(s.depth, 0, 0.05, _scale(s, 0.006))


def depth_normals(s: Surface, strength: float = 12.0) -> Optional[np.ndarray]:
    """Surface normals from the depth map, RGB = (x, y, z)·0.5+0.5, x right, y up
    (OpenGL / most shader code), black where there is no surface."""
    if s.depth is None:
        return None
    d = _smooth_depth(s) * s.size[1] / 100.0 * strength / 12.0
    dx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    n = np.dstack([-dx * strength, dy * strength, np.ones_like(d)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    rgb = n * 0.5 + 0.5
    rgb[s.depth <= 0.004] = 0
    return cv2.cvtColor(_u8(rgb), cv2.COLOR_RGB2BGR)


def depth_contours(s: Surface, bands: int = 14) -> Optional[np.ndarray]:
    """Lines of equal depth (bands split at the surface's own depth quantiles, so
    every band covers about the same area), white on black."""
    if s.depth is None:
        return None
    d = cv2.GaussianBlur(_smooth_depth(s), (0, 0), _scale(s, 0.004))
    valid = s.depth > 0.004
    cuts = np.quantile(d[valid], np.linspace(0, 1, bands + 1)[1:-1]) if valid.any() else []
    idx = np.digitize(d, cuts).astype(np.float32)
    idx[~valid] = -1
    k = np.ones((3, 3), np.uint8)
    edge = (cv2.dilate(idx, k) != cv2.erode(idx, k)) & valid
    return _u8(_drop_specks(edge, int(_scale(s, 0.02))))


#: id -> (what it is, function). Play order = the order written and shown.
MAPS: Dict[str, tuple] = {
    "edges_canny": ("thin edges of every visible shape", edges_canny),
    "edges_direction": ("edges coloured by direction (hue = angle)", edges_direction),
    "lineart_xdog": ("clean XDoG line drawing, white lines on black", lineart_xdog),
    "surface_soft": ("the lit crop smoothed and faded: broad shapes, no specks or holes", surface_soft),
    "surface_mask": ("white where there is a surface, black for sky and voids", surface_mask),
    "surface_pale": ("white on the pale materials, where projected light reads best", surface_pale),
    "regions_color": ("each region one flat, distinct colour", regions_color),
    "regions_outline": ("the borders between regions, white on black", regions_outline),
    "regions_distance": ("per region: 0 at its edge, 1 at its deepest inside point", regions_distance),
    "depth_normals": ("surface normals from the depth map (RGB = xyz, y up)", depth_normals),
    "depth_contours": ("lines of equal depth, like a topographic map", depth_contours),
}


# ──────────────────────────────────────────────────────────────────────────────
# Writing
# ──────────────────────────────────────────────────────────────────────────────

def resolve_pack(path: PathLike) -> Path:
    """A pack folder, or a show folder (-> the pack its scene.json plays)."""
    p = Path(path)
    if (p / "pack.json").is_file():
        return p
    scene = p / "scene.json"
    if scene.is_file():
        pack = json.loads(scene.read_text()).get("pack")
        if pack and (p / pack / "pack.json").is_file():
            return p / pack
    raise FileNotFoundError(f"{p} is neither a pack nor a show with a scene.json pack")


def write_maps(pack_dir: PathLike, out_dir: PathLike,
               maps: Optional[Sequence[str]] = None,
               depth: Optional[PathLike] = None) -> Dict[str, str]:
    """Render *maps* (default: all) of *pack_dir* into *out_dir* as ``<id>.png``.
    Returns id -> path for the maps written; a map whose input the pack lacks
    (no depth map, no regions) is skipped. *depth* overrides the pack's
    ``depth.png`` (a depth map that hasn't been copied in yet). Unknown ids: ValueError."""
    ids = list(maps) if maps else list(MAPS)
    unknown = [m for m in ids if m not in MAPS]
    if unknown:
        raise ValueError(f"unknown conditioning maps {unknown}; known: {list(MAPS)}")
    s = Surface(pack_dir, depth)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for mid in ids:
        img = MAPS[mid][1](s)
        if img is None:
            continue
        path = out / f"{mid}.png"
        tmp = out / f".{mid}.tmp.png"
        cv2.imwrite(str(tmp), img)
        tmp.replace(path)
        written[mid] = str(path)
    return written


def refresh(pack_dir: PathLike, out_dir: PathLike, depth: Optional[PathLike] = None) -> Dict[str, str]:
    """Remake the whole set from *pack_dir* and delete catalog maps this pack can't
    make (a map of the previous pack would no longer line up). Other files in
    *out_dir* are left alone."""
    written = write_maps(pack_dir, out_dir, depth=depth)
    for mid in MAPS:
        if mid not in written:
            Path(out_dir, f"{mid}.png").unlink(missing_ok=True)
    return written


def _show_depth(show: Path) -> Optional[str]:
    """The path pinned as the show's `depth` asset (assets.json), if it exists."""
    try:
        p = json.loads((show / "assets.json").read_text())["assets"]["depth"]["path"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return p if Path(p).is_file() else None


def _cli() -> None:
    ap = argparse.ArgumentParser(prog="python -m wzrd.conditioning", description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="a show folder (uses its scene's pack) or a pack folder")
    ap.add_argument("-o", "--out", help=f"output folder (default: <show>/{FOLDER}/)")
    ap.add_argument("--maps", nargs="+", choices=list(MAPS), help="only these maps")
    ap.add_argument("--depth", help="depth map to use (default: the pack's depth.png, else the show's `depth` asset)")
    a = ap.parse_args()
    pack = resolve_pack(a.source)
    show = pack.parent.parent if pack.parent.name == "packs" else pack
    out = Path(a.out) if a.out else show / FOLDER
    import time
    t = time.perf_counter()
    depth = a.depth or _show_depth(show)
    written = write_maps(pack, out, a.maps, depth if not (pack / "depth.png").is_file() else a.depth)
    print(f"{len(written)} maps in {time.perf_counter() - t:.2f} s -> {out}")
    for mid, p in written.items():
        print(f"  {mid:18s} {p}")


if __name__ == "__main__":
    _cli()
