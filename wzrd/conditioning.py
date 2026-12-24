"""
Conditioning maps of a show's surface: clean pictures of its shape that agents
hand to generators (TextureFlow's shape input, Nano Banana references) and that
shaders read through ``conditioning(MAP_<ID>, uv, blur)`` (the map's id in
capitals, e.g. ``MAP_LINEART_XDOG``), so new content follows the real wall.

Made from the pack show setup built: its lit crop (``surface_lit.png``, the
projector's white on the wall = where light lands), its region masks and, when it
has one, its depth map; ``surface_reflectance`` falls back to the show's
undarkened ``surface_ambient`` photo when the pack has no lit crop. Every map is a PNG at the canvas size, one fixed filename
per map, in one folder (``<show>/conditioning/``). Convention: **white = the
feature** (an edge, a region, near), black = nothing, so a map projected as-is
lights exactly what it names. Cheap on purpose: about 2.5 s for the whole set at
1376×768, of which the three growth maps (``wzrd.growth``: a Dijkstra solve each,
scipy) take about 1.5 s; the rest is OpenCV.

**The catalog, ``library/conditioning_maps.json``, is the only list of maps**:
``[{id, index, what}]``, indices frozen and append-only (a retired map keeps its
index with ``"retired": true``). This module takes the ids and descriptions from
it and keeps only the functions (one per id, the function named like the map);
render-core compiles the same file in, and a map's ``index`` is its layer in the
engine's conditioning texture. A new map: append an entry, write its function,
add it to ``_FUNCTIONS``. Entries with ``"source": "show"`` (``growth_show_<n>``)
are slots with no function: a show fills them with its own PNGs and names them
(:func:`set_show_maps`, ``show_maps.json``), e.g. curated growth masks.

``refresh`` writes the folder's index ``maps.json`` last
(``{"pack": "packs/<name>", "maps": [ids]}``, the pack relative to the show
folder as in ``scene.json``): the engine loads the folder by it, and only when it
names the pack the engine plays.

A map whose input the show lacks is not written: no depth map -> no surface_mask
/ depth_*; no relief map (``wzrd.depth_tune``, a pack from before it) -> no
depth_relief; no regions -> no regions_*; a surface_mask that would be all white (no
sky or voids in frame) is skipped too, since it says nothing; so are
surface_reflectance / surface_pale when no region can put light anywhere.

Usage::

    python -m wzrd.conditioning projects/fey            # the show's current pack -> projects/fey/conditioning/ (+ maps.json)
    python -m wzrd.conditioning projects/fey/packs/main -o out/ --maps edges_canny regions_color   # loose PNGs, no index
"""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

from .align_aids import sobel_hsv
from .utils import srgb_decode, srgb_encode, write_text_atomic

PathLike = Union[str, Path]
FOLDER = "conditioning"


# ──────────────────────────────────────────────────────────────────────────────
# Inputs
# ──────────────────────────────────────────────────────────────────────────────

class Surface:
    """Everything a map is made from, read once from a pack.

    *ambient* (an undarkened photo of the wall at the canvas) defaults to the
    show's ``surface_ambient`` asset when the pack sits in a show's ``packs/``. *lit*
    is the show's shape photo (`shape_photo`) when it has one."""

    def __init__(self, pack_dir: PathLike, depth: Optional[PathLike] = None,
                 ambient: Optional[PathLike] = None):
        self.pack_dir = Path(pack_dir)
        self._depth_path = Path(depth) if depth else self.pack_dir / "depth.png"
        manifest = json.loads((self.pack_dir / "pack.json").read_text())
        self.size = tuple(manifest["projector_resolution"])  # (w, h)
        lit = self.pack_dir / manifest.get("surface_lit", "surface_lit.png")
        #: False when the pack has no lit crop and `lit` is its darkened surface.
        self.has_lit = lit.is_file()
        if not self.has_lit:
            lit = self.pack_dir / manifest["surface"]
        shape = shape_photo(_show_asset(self.pack_dir.parent.parent, "surface_lit")) if self.pack_dir.parent.name == "packs" else None
        self.lit = _read_bgr(shape or lit, self.size)
        if ambient is None and self.pack_dir.parent.name == "packs":
            ambient = _show_asset(self.pack_dir.parent.parent, "surface_ambient")
        self.ambient = _read_bgr(Path(ambient), self.size) if ambient and Path(ambient).is_file() else None
        self.regions = self._masks(manifest)
        self.depth = self._depth()
        self.relief = self._relief(depth)
        self._reflectance: Optional[np.ndarray] = None
        self._edges: Optional[np.ndarray] = None
        #: The pack.json bytes' hash: seeds every random draw (growth maps), so
        #: remaking a pack's maps reproduces them byte for byte.
        self.seed = int.from_bytes(hashlib.sha256((self.pack_dir / "pack.json").read_bytes()).digest()[:8], "little")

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

    def _relief(self, depth: Optional[PathLike]) -> Optional[np.ndarray]:
        """The relief map as float -1..1 (``wzrd.depth_tune``: + proud, - recessed),
        or None: the pack's ``relief.png``, or for a *depth* override the tuned
        map's own sibling."""
        from .depth_tune import RELIEF_SUFFIX, TUNED_SUFFIX

        if depth is None:
            p = self.pack_dir / "relief.png"
        elif Path(depth).name.endswith(TUNED_SUFFIX):
            p = Path(depth).with_name(Path(depth).name[: -len(TUNED_SUFFIX)] + RELIEF_SUFFIX)
        else:
            return None
        r = cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p.is_file() else None
        if r is None or r.dtype != np.uint16:
            return None
        if r.ndim == 3:
            r = r[..., 0]
        r = r.astype(np.float32) / 65535.0 * 2.0 - 1.0
        if (r.shape[1], r.shape[0]) != self.size:
            r = cv2.resize(r, self.size, interpolation=cv2.INTER_LINEAR)
        return r

    @property
    def on_surface(self) -> np.ndarray:
        """Where the depth map sees a surface (all True without a depth map)."""
        if self.depth is None:
            return np.ones((self.size[1], self.size[0]), bool)
        return self.depth > 0.004

    @property
    def covered(self) -> np.ndarray:
        """Where a region can put light (all True for a pack without regions),
        with the hairline seams between touching regions closed, as the engine
        closes them (masks from separate segments leave 1-2 px unclaimed)."""
        if not self.regions:
            return np.ones((self.size[1], self.size[0]), bool)
        union = np.logical_or.reduce(self.regions).astype(np.uint8)
        r = max(2, int(_scale(self, 0.004)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
        return cv2.morphologyEx(union, cv2.MORPH_CLOSE, k) > 0

    @property
    def reflectance_from(self) -> str:
        """Which photo says how much light the wall returns, as the wall model
        picks it (``wzrd.wall_model``): the lit crop (the projector's white, or a
        daylight stand-in), else the undarkened ambient photo, else the darkened
        surface (histogram-processed, so material differences are rough)."""
        if self.has_lit:
            return "lit"
        return "ambient" if self.ambient is not None else "dark"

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
    the height dropped. Cached on *s*: the growth maps steer by it."""
    if s._edges is not None:
        return s._edges
    s._edges = _edges_canny(s)
    return s._edges


def _edges_canny(s: Surface) -> np.ndarray:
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


def _soften(s: Surface, img: np.ndarray) -> np.ndarray:
    """A photo (BGR uint8) with specks and small holes gone and edges kept:
    median, a closing (fills dark specks: joints, cracks), edge-preserving
    smoothing, a light blur. Behind surface_soft and surface_reflectance."""
    img = cv2.medianBlur(img, 2 * int(_scale(s, 0.005)) + 1)
    r = int(_scale(s, 0.008))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    for _ in range(3):
        img = cv2.bilateralFilter(img, 0, 40, _scale(s, 0.012))
    return cv2.GaussianBlur(img, (0, 0), _scale(s, 0.004))


def surface_soft(s: Surface) -> np.ndarray:
    """The lit crop with specks and small holes gone and edges kept: broad shapes,
    contrast faded toward the middle so nothing is pure white or pure black."""
    return _u8(0.12 + 0.76 * (_soften(s, s.lit).astype(np.float32) / 255.0))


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


def reflectance(s: Surface) -> np.ndarray:
    """How much light each spot returns, linear 0..1 (1 = the palest material in
    frame), 0 where light can't land. Cached on *s*: two maps read it."""
    if s._reflectance is not None:
        return s._reflectance
    photo = {"lit": s.lit, "ambient": s.ambient, "dark": s.lit}[s.reflectance_from]
    lin = srgb_decode(_soften(s, photo))
    y = lin[..., 2] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 0] * 0.0722  # BGR
    valid = s.on_surface & s.covered
    m = valid.astype(np.float32)
    top = float(np.percentile(y[valid], 98)) if valid.any() else 0.0
    y = np.clip(y / max(top, 1e-6), 0, 1) * cv2.GaussianBlur(m, (0, 0), 1.0)
    s._reflectance = y
    return y


def surface_reflectance(s: Surface) -> Optional[np.ndarray]:
    """How much projected light each spot sends back to the audience, smoothed:
    white = the palest material in frame, grey = dimmer in proportion, black =
    nothing returns (sky and voids by the depth map, wall outside every region).
    Luminance of the best photo the show has (``Surface.reflectance_from``),
    normalised to its brightest 2 %, specks and small holes removed, edges
    between materials kept. sRGB-encoded, so it looks like projected white
    would (a value^2.2 is linear). From a daylight photo, cast shadows, sunlit
    ground and sky reflections on glass read as material. None when no region can light."""
    y = reflectance(s)
    return srgb_encode(y) if y.any() else None


def surface_pale(s: Surface) -> Optional[np.ndarray]:
    """The pale materials (white): where projected light reads best. The brighter
    part of ``surface_reflectance``: an Otsu split where light can land, but
    anything returning at least 40 % of the palest material always counts (a
    near-uniform wall would otherwise be split at random), specks and small holes
    cleaned."""
    y = reflectance(s)
    valid = y > 0
    if not valid.any():
        return None
    g = srgb_encode(y)
    t, _ = cv2.threshold(g[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = min(t, float(srgb_encode(np.float32(0.4))))
    return _clean_mask(s, (g > t) & valid)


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
    for m, c in zip(s.regions, _palette(len(s.regions)), strict=True):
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


#: How far the steeper slopes lean in `depth_normals` (1 - z at the surface's 90th
#: percentile): what `conditioning_field` in the shader prelude is calibrated on.
NORMALS_P90_LEAN = 0.02


def depth_normals(s: Surface, strength: float = 1.0) -> Optional[np.ndarray]:
    """Surface normals from the depth map, RGB = (x, y, z)·0.5+0.5, x right, y up
    (OpenGL / most shader code), black where there is no surface. The slopes are
    scaled per show so its steeper ones (the 90th percentile) lean by
    `NORMALS_P90_LEAN`: the same wall reads alike however its depth map was tuned.
    *strength* multiplies that."""
    if s.depth is None:
        return None
    d = _smooth_depth(s)
    dx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    on = s.depth > 0.004
    steep = float(np.percentile(np.hypot(dx, dy)[on], 90)) if on.any() else 0.0
    z = 1.0 - NORMALS_P90_LEAN
    k = strength * np.sqrt(1.0 / (z * z) - 1.0) / max(steep, 1e-9)
    n = np.dstack([-dx * k, dy * k, np.ones_like(d)])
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


def depth_relief(s: Surface) -> Optional[np.ndarray]:
    """The wall's fine relief (cornices, sills, lettering, joints) as a plaster cast
    lit from the upper left: flat wall mid-grey, black off the wall. From the relief
    map show setup's depth tuning writes (``wzrd.depth_tune``); None without one."""
    if s.relief is None:
        return None
    from .depth_tune import shade_relief

    on = s.on_surface if s.depth is not None else np.ones(s.relief.shape, bool)
    return shade_relief(s.relief, on)


# Growth maps: arrival times (``wzrd.growth``), encoded white = lights first,
# 255 = first … 1 = last, 0 = never lit. Shaders read them at blur 0 (a blurred
# read mixes the "never lit" zeros in at the domain's edge).

def _rng(s: Surface, mid: str) -> np.random.Generator:
    """A generator per (pack, map): one map's draws never shift another's."""
    return np.random.default_rng([s.seed, int(hashlib.sha256(mid.encode()).hexdigest()[:8], 16)])


def growth_regions(s: Surface) -> Optional[np.ndarray]:
    """Per region: when light arrives, growing from each island's deepest point,
    hugging the edges, never across a region border; every region starts and
    finishes together. None without regions."""
    if not s.regions:
        return None
    from . import growth
    lab = _label_map(s)
    domain = lab > 0
    rng = _rng(s, "growth_regions")
    seeds = growth.seeds_deepest(domain, labels=lab, min_area=20)
    cost = growth.cost_field(domain.shape, texture=1.0, follow=growth.steer(edges_canny(s)), follow_gain=10.0, rng=rng)
    T, _ = growth.arrival(domain, seeds, cost, barriers=lab)
    return growth.encode(growth.equalise(T, parts=lab))


def growth_wall(s: Surface) -> np.ndarray:
    """The whole lit wall filled from five seeds spread over its palest stone
    (plus one per island they can't reach), hugging the edges, one shared clock."""
    from . import growth
    domain = s.covered
    rng = _rng(s, "growth_wall")
    seeds = growth.seeds_spread(domain, 5, weight=reflectance(s), rng=rng)
    seeds = growth.seed_islands(domain, seeds)
    cost = growth.cost_field(domain.shape, texture=1.0, follow=growth.steer(edges_canny(s)), follow_gain=10.0, rng=rng)
    T, _ = growth.arrival(domain, seeds, cost)
    return growth.encode(growth.equalise(T))


def growth_rise(s: Surface) -> np.ndarray:
    """Light climbing the wall from the ground up, racing up its lines first. It
    rises through the gaps too (at 4× the cost, never lit there), so a window or
    a part above a gap lights when the climb gets there, not from its own sill."""
    from . import growth
    domain = s.covered
    h, w = domain.shape
    rng = _rng(s, "growth_rise")
    cost = growth.cost_field(domain.shape, texture=0.8, follow=growth.steer(edges_canny(s)), follow_gain=-1.0, rng=rng)
    cost = np.where(domain, cost, 4.0 * cost)
    T, _ = growth.arrival(np.ones((h, w), bool), growth.seeds_bottom(domain), cost)
    T[~domain] = np.inf
    return growth.encode(growth.equalise(T))


CATALOG_PATH = Path(__file__).resolve().parents[1] / "library" / "conditioning_maps.json"
INDEX = "maps.json"
#: A show's own maps (``<show>/conditioning/show_maps.json``): ``{"maps": {slot id:
#: {"label", ...}}, "skip": [computed ids this show doesn't want]}``. Written by
#: :func:`set_show_maps`, honoured by :func:`refresh`.
SHOW_INDEX = "show_maps.json"

#: id -> function. Every live catalog id needs one, except the show slots
#: (``"source": "show"``: a show supplies the PNG). ``test.py conditioning`` checks both ways.
_FUNCTIONS = {f.__name__: f for f in (
    edges_canny, edges_direction, lineart_xdog, surface_soft, surface_mask, surface_pale,
    regions_color, regions_outline, regions_distance, depth_normals, depth_contours,
    surface_reflectance, growth_regions, growth_wall, growth_rise, depth_relief,
)}


def _load_catalog() -> List[dict]:
    try:
        return json.loads(CATALOG_PATH.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(
            f"the conditioning map catalog is missing: {CATALOG_PATH} (the only list of maps; "
            "it ships in the repo's library/ folder)") from None


#: The catalog as read (retired entries included): ``[{id, index, what[, retired, source]}]``.
CATALOG: List[dict] = _load_catalog()

#: Slots a show fills with its own maps (``"source": "show"``), catalog order.
SHOW_SLOTS: List[str] = [e["id"] for e in sorted(CATALOG, key=lambda e: e["index"])
                         if e.get("source") == "show" and not e.get("retired")]

#: id -> (what it is, function), catalog order = the order written and shown;
#: retired maps and ids without a function are left out.
MAPS: Dict[str, tuple] = {
    e["id"]: (e["what"], _FUNCTIONS[e["id"]])
    for e in sorted(CATALOG, key=lambda e: e["index"])
    if not e.get("retired") and e.get("source") != "show" and e["id"] in _FUNCTIONS
}


# ──────────────────────────────────────────────────────────────────────────────
# Writing
# ──────────────────────────────────────────────────────────────────────────────

def resolve_pack(path: PathLike) -> Path:
    """A pack folder, or a show folder (-> the pack its scene.json plays)."""
    from .pack import scene_pack

    p = Path(path)
    if (p / "pack.json").is_file():
        return p
    pack = scene_pack(p)
    if pack and (pack / "pack.json").is_file():
        return pack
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


def show_maps(out_dir: PathLike) -> dict:
    """The folder's ``show_maps.json`` (``{"maps": {}, "skip": []}`` without one)."""
    try:
        d = json.loads(Path(out_dir, SHOW_INDEX).read_text())
    except (OSError, ValueError):
        d = {}
    return {"maps": dict(d.get("maps") or {}), "skip": list(d.get("skip") or [])}


def refresh(pack_dir: PathLike, out_dir: PathLike, depth: Optional[PathLike] = None) -> Dict[str, str]:
    """Remake the whole set from *pack_dir* and delete catalog maps this pack can't
    make (a map of the previous pack would no longer line up), then write the
    folder's index ``maps.json`` last (``{"pack", "maps", "labels"}``: the pack
    relative to *out_dir*'s parent, the show folder, posix separators; the ids,
    catalog order; labels of the show's own maps). ``show_maps.json`` is honoured:
    its ``skip`` ids are neither made nor kept, its slot maps are listed when their
    PNG is there at the canvas size (they are the show's, never remade or deleted
    here). Other files in *out_dir* are left alone."""
    out = Path(out_dir)
    own = show_maps(out)
    written = write_maps(pack_dir, out, [m for m in MAPS if m not in own["skip"]], depth=depth)
    for mid in MAPS:
        if mid not in written:
            Path(out, f"{mid}.png").unlink(missing_ok=True)
    size = tuple(json.loads(Path(pack_dir, "pack.json").read_text())["projector_resolution"])
    labels = {}
    for slot in SHOW_SLOTS:
        if slot not in own["maps"]:
            continue
        png = out / f"{slot}.png"
        img = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        if img is None or (img.shape[1], img.shape[0]) != size:
            continue  # missing, or made for another canvas: it would not line up
        written[slot] = str(png)
        labels[slot] = str(own["maps"][slot].get("label") or slot)
    ids = [e["id"] for e in sorted(CATALOG, key=lambda e: e["index"]) if e["id"] in written]
    written = {mid: written[mid] for mid in ids}
    pack_rel = Path(os.path.relpath(Path(pack_dir).resolve(), out.resolve().parent)).as_posix()
    index = {"pack": pack_rel, "maps": ids, **({"labels": labels} if labels else {})}
    write_text_atomic(out / INDEX, json.dumps(index, indent=2) + "\n", out / f".{INDEX}.tmp")
    return written


def set_show_maps(show: PathLike, maps: Sequence[dict], skip: Sequence[str] = ()) -> Dict[str, str]:
    """Make *maps* the show's own maps, slot by slot, then :func:`refresh` the set.

    *maps*: ``[{"png": growth-map PNG at the canvas, "label": picker name, ...}]``
    (any other keys are kept in ``show_maps.json`` as the map's record), filling
    :data:`SHOW_SLOTS` in order. Replaces the show's previous own maps (slot PNGs
    no longer used are deleted). *skip*: computed map ids this show drops."""
    show = Path(show)
    if len(maps) > len(SHOW_SLOTS):
        raise ValueError(f"{len(maps)} maps, but the catalog has {len(SHOW_SLOTS)} show slots")
    unknown = [m for m in skip if m not in MAPS]
    if unknown:
        raise ValueError(f"skip names maps that aren't computed ones: {unknown}")
    pack = resolve_pack(show)
    w, h = json.loads((pack / "pack.json").read_text())["projector_resolution"]
    out = show / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    record = {}
    for slot, m in zip(SHOW_SLOTS, maps):
        img = cv2.imread(str(m["png"]), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != (h, w):
            raise ValueError(f"{m['png']}: not a {w}x{h} image (the show's canvas)")
        tmp = out / f".{slot}.tmp.png"
        cv2.imwrite(str(tmp), img)
        tmp.replace(out / f"{slot}.png")
        record[slot] = {k: str(v) for k, v in m.items() if k != "png"} | {"from": str(m["png"])}
    for slot in SHOW_SLOTS[len(maps):]:
        Path(out, f"{slot}.png").unlink(missing_ok=True)
    (out / SHOW_INDEX).write_text(json.dumps({"maps": record, "skip": list(skip)}, indent=2) + "\n")
    depth = None if (pack / "depth.png").is_file() else _show_depth(show)
    return refresh(pack, out, depth)


def shape_photo(lit: Optional[PathLike]) -> Optional[str]:
    """``<run>_shape.png`` beside the crop ``<run>_lit.png``, if someone made one: the
    same picture without what hangs in front of the wall (branches, a car), so maps and
    depth trace the building. By name, so a newly locked crop never inherits it."""
    p = Path(lit) if lit else None
    if p is None or not p.stem.endswith("_lit"):
        return None
    shape = p.with_name(p.stem[: -len("_lit")] + "_shape.png")
    return str(shape) if shape.is_file() else None


def _show_asset(show: Path, name: str) -> Optional[str]:
    """The path pinned as the show's *name* asset (assets.json), if it exists."""
    try:
        raw = json.loads((show / "assets.json").read_text())["assets"][name]["path"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    p = show / raw if raw else None  # a relative pin is relative to the show
    return str(p) if p and p.is_file() else None


def _show_depth(show: Path) -> Optional[str]:
    return _show_asset(show, "depth")


def _cli() -> None:
    ap = argparse.ArgumentParser(prog="python -m wzrd.conditioning", description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="a show folder (uses its scene's pack) or a pack folder")
    ap.add_argument("-o", "--out", help=f"output folder (default: <show>/{FOLDER}/)")
    ap.add_argument("--maps", nargs="+", choices=list(MAPS), help="only these maps")
    ap.add_argument("--depth", help="depth map to use (default: the pack's depth.png, else the show's `depth` asset)")
    a = ap.parse_args()
    pack = resolve_pack(a.source)
    if pack != Path(a.source):  # a show folder: its maps go beside its scene.json
        show = Path(a.source)
    else:
        show = pack.parent.parent if pack.parent.name == "packs" else pack
    out = Path(a.out) if a.out else show / FOLDER
    import time
    t = time.perf_counter()
    depth = a.depth or _show_depth(show)
    depth = depth if not (pack / "depth.png").is_file() else a.depth
    if a.maps or a.out:  # a subset or a loose folder: PNGs only, no index
        written = write_maps(pack, out, a.maps, depth)
    else:  # the show's own folder: the whole set + maps.json, as the hub makes it
        written = refresh(pack, out, depth)
    print(f"{len(written)} maps in {time.perf_counter() - t:.2f} s -> {out}")
    for mid, p in written.items():
        print(f"  {mid:18s} {p}")


if __name__ == "__main__":
    _cli()
