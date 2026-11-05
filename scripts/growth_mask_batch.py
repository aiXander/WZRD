"""A curation batch of full-screen growth masks for a show: many ways of filling the
whole canvas black → white, holding full white, and wiping it clear in the same order.

Each variant is one arrival field (``wzrd.growth``: when each pixel lights), built
either by Dijkstra growth from seeds over a noisy cost (family ``grow``) or by
ranking one of the show's conditioning maps directly (family ``map``), or both
(``combo``). The domain is the entire canvas, so every pixel ends up white.
Timeline per loop: fill 24 % · full white 50 % · clear in the same order 24 % ·
black 2 % (start and end frames black, so it loops).

Per variant ``NN_<slug>``: ``.mp4`` (white-on-black, libx264), ``_arrival.png``
(16-bit, ``growth.arrival_png``), ``_map.png`` (8-bit growth-map encoding,
``growth.encode``: what the engine's growth effects read), ``_sheet.jpg`` (the
map + 8 moments), ``.json`` (the labeling page's sidecar, skill ``labeling-ui``). The folder gets ``index.json`` (every recipe, so a look can be
remade) and ``_contact_sheet.jpg`` (all variants, one row each).

Reads the show's pack and ``conditioning/`` maps; writes only into ``--out``.
Free and local. Rank-equalised time (the white area grows at a constant rate)
unless a slug ends in ``truespeed``.

Usage::

    uv run python scripts/growth_mask_batch.py                     # all variants for projects/fey
    uv run python scripts/growth_mask_batch.py --only 03 clock_burst --seconds 10 --fps 30
    uv run python scripts/growth_mask_batch.py --batch v2           # the second round -> <show>/generated/growth_masks_v2
    uv run python scripts/growth_mask_batch.py --list
    uv run python scripts/growth_mask_batch.py --install race_the_lines="Lines race first" ...   # -> the show's growth_show_<n> maps
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wzrd import conditioning, growth  # noqa: E402

HOLD_FULL, HOLD_EMPTY, SOFT = 0.5, 0.02, 0.02
#: Sheet moments as loop phases: four in the fill, one in the hold, three in the clear.
SHEET_PHASES = (0.04, 0.10, 0.16, 0.22, 0.49, 0.78, 0.86, 0.94)


# ──────────────────────────────────────────────────────────────────────────────
# Context: the show's surface and maps, read once per process
# ──────────────────────────────────────────────────────────────────────────────

class Ctx:
    def __init__(self, show: Path):
        self.show = show
        self.s = conditioning.Surface(conditioning.resolve_pack(show))
        self.w, self.h = self.s.size
        self.shape = (self.h, self.w)
        self.domain = np.ones(self.shape, bool)  # the entire screen
        lab = conditioning._label_map(self.s)
        if (lab == 0).any():  # seams no region claims: give each pixel its nearest region
            from scipy.ndimage import distance_transform_edt
            _, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)
            lab = lab[iy, ix]
        self.labels = lab
        self._maps: Dict[str, np.ndarray] = {}

    def map(self, mid: str) -> np.ndarray:
        """A conditioning map as float 0..1 greyscale (from the show's folder, else made)."""
        if mid not in self._maps:
            p = self.show / conditioning.FOLDER / f"{mid}.png"
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.is_file() else None
            if g is None:
                img = conditioning.MAPS[mid][1](self.s)
                g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self._maps[mid] = g.astype(np.float32) / 255.0
        return self._maps[mid]

    def uv(self, u: float, v: float) -> Tuple[int, int]:
        return int(round(v * (self.h - 1))), int(round(u * (self.w - 1)))


# ──────────────────────────────────────────────────────────────────────────────
# Building blocks
# ──────────────────────────────────────────────────────────────────────────────

def grow(c: Ctx, seeds, rng, *, texture=1.0, grain=3.0, follow: Optional[str] = "edges_canny",
         follow_gain=10.0, barriers=None, delays=None) -> Tuple[np.ndarray, float]:
    """Arrival T over the whole screen from *seeds*; unreached pixels (an island no
    seed is on) take their nearest reached time. Returns (T, coverage before that)."""
    feat = growth.steer(c.map(follow)) if follow and follow_gain else None
    cost = growth.cost_field(c.shape, texture=texture, grain=grain, follow=feat, follow_gain=follow_gain, rng=rng)
    T, _ = growth.arrival(c.domain, seeds, cost, barriers=barriers, delays=delays)
    cov = float(np.isfinite(T).mean())
    if cov < 1.0:
        from scipy.ndimage import distance_transform_edt
        _, (iy, ix) = distance_transform_edt(~np.isfinite(T), return_indices=True)
        T = T[iy, ix]
    return T, cov


def rank(primary: np.ndarray, rng, *, jitter=0.0, grain=3.0) -> np.ndarray:
    """A map used as the arrival order (low first), rank-equalised to 0..1. Ties
    (8-bit maps are full of them) break by smooth noise, never by raster order;
    *jitter* > 0 also mixes that noise into the order itself (organic edges)."""
    p = primary.astype(np.float64)
    p = (p - p.min()) / max(p.max() - p.min(), 1e-9)
    noise = growth.fbm(primary.shape, grain, 5, rng).astype(np.float64)
    key = p + jitter * noise * p.std() * 2 if jitter else p
    order = np.lexsort((noise.ravel(), key.ravel()))
    t = np.empty(order.size, np.float32)
    t[order] = np.arange(order.size, dtype=np.float32) / (order.size - 1)
    return t.reshape(primary.shape)


def mask_pixels(m: np.ndarray, step: int = 1) -> List[Tuple[int, int]]:
    pts = np.argwhere(m > 0.5)
    return [(int(y), int(x)) for y, x in pts[::step]]


def frame_border(c: Ctx, sides=("top", "bottom", "left", "right")) -> List[Tuple[int, int]]:
    h, w = c.shape
    out = []
    if "top" in sides:
        out += [(0, x) for x in range(w)]
    if "bottom" in sides:
        out += [(h - 1, x) for x in range(w)]
    if "left" in sides:
        out += [(y, 0) for y in range(h)]
    if "right" in sides:
        out += [(y, w - 1) for y in range(h)]
    return out


def region_seeds(c: Ctx) -> List[Tuple[int, int]]:
    return growth.seeds_deepest(c.domain, labels=c.labels, min_area=1)


def region_sequence(c: Ctx, T: np.ndarray, order_key: Dict[int, float]) -> np.ndarray:
    """Regions one after another (by *order_key*), each filling by its own T:
    a global rank of (region's place, the region's own equalised time)."""
    t_part = growth.equalise(T, parts=c.labels)
    place = np.vectorize(lambda v: order_key[int(v)])(c.labels).astype(np.float64)
    order = np.lexsort((t_part.ravel(), place.ravel()))
    t = np.empty(order.size, np.float32)
    t[order] = np.arange(order.size, dtype=np.float32) / (order.size - 1)
    return t.reshape(c.shape)


def regions_distance_float(c: Ctx) -> np.ndarray:
    """regions_distance in float (0 at each region's edge, 1 at its deepest point)."""
    out = np.zeros(c.shape, np.float32)
    for v in np.unique(c.labels):
        m = (c.labels == v).astype(np.uint8)
        d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        out = np.where(m > 0, d / max(float(d.max()), 1e-6), out)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Variants: (slug, family, one line, builder(ctx, rng) -> (t or T, recipe, equalise?))
# A builder returns T (raw arrival; equalised here unless the recipe says
# "truespeed") or a finished t (recipe "t": True).
# ──────────────────────────────────────────────────────────────────────────────

Variant = Tuple[str, str, str, Callable]
#: batch -> its variants, in order (numbers are positions in the batch).
BATCHES: Dict[str, List[Variant]] = {"v1": [], "v2": []}


def variant(slug: str, family: str, what: str, batch: str = "v1"):
    def deco(fn):
        BATCHES[batch].append((slug, family, what, fn))
        return fn
    return deco


def _g(c, rng, seeds, seeds_desc, **kw):
    T, cov = grow(c, seeds, rng, **kw)
    rec = {"seeds": seeds_desc, "n_seeds": len(seeds), "texture": kw.get("texture", 1.0),
           "grain": kw.get("grain", 3.0), "follow": kw.get("follow", "edges_canny"),
           "follow_gain": kw.get("follow_gain", 10.0), "barriers": kw.get("barriers") is not None,
           "coverage_before_fill": round(cov, 5)}
    return T, rec


# ── family grow: seeds + Dijkstra ────────────────────────────────────────────

@variant("centre_bloom", "grow", "One seed in the middle; an organic blob that hugs the architecture's edges as it spreads.")
def _(c, rng):
    return _g(c, rng, [c.uv(0.5, 0.5)], "canvas centre", texture=1.0, grain=3.0, follow_gain=10.0)


@variant("centre_circle_clean", "map", "Euclidean distance from the centre: a perfect expanding circle (Dijkstra's 8-neighbour grid would make an octagon).")
def _(c, rng):
    yy, xx = np.mgrid[0:c.h, 0:c.w].astype(np.float32)
    return _m("distance from the canvas centre", "centre first", rank(np.hypot(yy - c.h / 2, xx - c.w / 2), rng))


@variant("clock_burst", "grow", "Starts at the clock and blooms outward over the gable, hugging edges.")
def _(c, rng):
    return _g(c, rng, [c.uv(0.506, 0.16)], "the clock (u 0.506, v 0.16)", texture=1.0, grain=4.0, follow_gain=10.0)


@variant("door_climb", "grow", "Starts at the front door's foot and races up the facade along its lines.")
def _(c, rng):
    return _g(c, rng, [c.uv(0.506, 0.97)], "door foot (u 0.506, v 0.97)", texture=0.6, grain=3.0, follow_gain=-1.0)


@variant("frame_inward", "grow", "Grows in from all four frame edges with organic fingers, closing in the middle.")
def _(c, rng):
    return _g(c, rng, frame_border(c), "every frame-border pixel", texture=1.0, grain=3.0, follow_gain=10.0)


@variant("frame_inward_soft", "grow", "From all four frame edges, nearly clean: a soft rounded inset that shrinks to the centre.")
def _(c, rng):
    return _g(c, rng, frame_border(c), "every frame-border pixel", texture=0.3, grain=2.0, follow=None, follow_gain=0.0)


@variant("ground_up_racing", "grow", "Rises from the bottom edge, racing up the vertical lines (pilasters, shutters) first.")
def _(c, rng):
    return _g(c, rng, frame_border(c, ("bottom",)), "bottom frame edge", texture=0.8, grain=3.0, follow_gain=-1.0)


@variant("top_down_drip", "grow", "Comes down from the roofline in dripping fingers that catch on the edges.")
def _(c, rng):
    return _g(c, rng, frame_border(c, ("top",)), "top frame edge", texture=1.4, grain=4.0, follow_gain=10.0)


@variant("left_to_right", "grow", "A ragged organic front sweeping from the left edge to the right.")
def _(c, rng):
    return _g(c, rng, frame_border(c, ("left",)), "left frame edge", texture=1.0, grain=3.0, follow_gain=10.0)


@variant("sides_to_centre", "grow", "From the left and right edges at once, racing along lines, meeting at the central gable.")
def _(c, rng):
    return _g(c, rng, frame_border(c, ("left", "right")), "left + right frame edges", texture=0.8, grain=3.0, follow_gain=-1.0)


@variant("palest_stone", "grow", "Five blooms on the palest stone (like growth_wall), hugging edges, then into the darker parts.")
def _(c, rng):
    seeds = growth.seeds_spread(c.domain, 5, weight=conditioning._reflectance(c.s), rng=rng)
    return _g(c, rng, seeds, "5 spread over the palest 30 % (reflectance)", texture=1.0, grain=3.0, follow_gain=10.0)


@variant("random_six", "grow", "Six random seeds with coarse organic fingers.")
def _(c, rng):
    return _g(c, rng, growth.seeds_random(c.domain, 6, rng=rng), "6 random", texture=1.5, grain=3.0, follow_gain=5.0)


@variant("speckle_forty", "grow", "Forty random seeds: a speckled bloom that merges into white.")
def _(c, rng):
    return _g(c, rng, growth.seeds_random(c.domain, 40, rng=rng), "40 random", texture=1.0, grain=6.0, follow=None, follow_gain=0.0)


@variant("wild_two", "grow", "Two seeds, wild coarse noise: big lurching tongues of light.")
def _(c, rng):
    return _g(c, rng, growth.seeds_spread(c.domain, 2, rng=rng), "2 spread", texture=2.0, grain=2.0, follow_gain=5.0)


@variant("fine_lichen", "grow", "Four seeds, fine-grained noise: a lichen/frost-like creeping edge.")
def _(c, rng):
    return _g(c, rng, growth.seeds_spread(c.domain, 4, rng=rng), "4 spread", texture=1.5, grain=14.0, follow_gain=5.0)


@variant("hug_architecture", "grow", "Three seeds, edges as strong walls (gain 40): the light creeps around every moulding.")
def _(c, rng):
    return _g(c, rng, growth.seeds_spread(c.domain, 3, rng=rng), "3 spread", texture=0.4, grain=3.0, follow_gain=40.0)


@variant("race_the_lines", "grow", "One central seed; the drawing's lines conduct (gain -3), so the line work lights first, then fills.")
def _(c, rng):
    return _g(c, rng, [c.uv(0.5, 0.55)], "near centre (u 0.5, v 0.55)", texture=0.3, grain=3.0, follow_gain=-3.0)


@variant("from_canny_lines", "grow", "Every edge pixel is a seed: light spreads outward from the whole drawing at once.")
def _(c, rng):
    return _g(c, rng, mask_pixels(c.map("edges_canny")), "every edges_canny pixel", texture=1.0, grain=4.0, follow=None, follow_gain=0.0)


@variant("from_lineart", "grow", "Every lineart_xdog stroke is a seed: the drawing thickens organically until it fills.")
def _(c, rng):
    return _g(c, rng, mask_pixels(c.map("lineart_xdog")), "every lineart_xdog pixel", texture=1.5, grain=3.0, follow=None, follow_gain=0.0)


@variant("region_rims_inward", "grow", "Each region fills from its own outline inward (organic), all regions closing together.")
def _(c, rng):
    T, rec = _g(c, rng, mask_pixels(c.map("regions_outline")), "every regions_outline pixel",
                texture=1.0, grain=4.0, follow=None, follow_gain=0.0, barriers=c.labels)
    rec["equalise"] = "per region (all start and finish together)"
    return growth.equalise(T, parts=c.labels), {**rec, "t": True}


@variant("regions_together", "grow", "Each region blooms from its deepest point, walled in, all regions in sync.")
def _(c, rng):
    T, rec = _g(c, rng, region_seeds(c), "deepest point per region island", texture=1.0, grain=3.0,
                follow_gain=10.0, barriers=c.labels)
    rec["equalise"] = "per region (all start and finish together)"
    return growth.equalise(T, parts=c.labels), {**rec, "t": True}


@variant("regions_leak", "grow", "Seeds at each region's deepest point but no walls: blooms leak across borders and merge.")
def _(c, rng):
    return _g(c, rng, region_seeds(c), "deepest point per region island", texture=1.0, grain=3.0, follow_gain=10.0)


@variant("regions_one_by_one_top_down", "grow", "Region after region, top to bottom (roof, dormers, gable, ...), each growing from its centre.")
def _(c, rng):
    T, rec = _g(c, rng, region_seeds(c), "deepest point per region island", texture=0.8, grain=3.0,
                follow_gain=10.0, barriers=c.labels)
    ys = {int(v): float(np.argwhere(c.labels == v)[:, 0].mean()) for v in np.unique(c.labels)}
    rec["order"] = "regions by centroid height, top first"
    return region_sequence(c, T, ys), {**rec, "t": True}


@variant("regions_one_by_one_near_first", "grow", "Region after region, nearest (by depth) first, each growing from its centre.")
def _(c, rng):
    T, rec = _g(c, rng, region_seeds(c), "deepest point per region island", texture=0.8, grain=3.0,
                follow_gain=10.0, barriers=c.labels)
    d = c.s.depth
    near = {int(v): -float(d[c.labels == v].mean()) for v in np.unique(c.labels)}
    rec["order"] = "regions by mean depth, nearest first"
    return region_sequence(c, T, near), {**rec, "t": True}


@variant("staggered_blooms", "grow", "One bloom per region, each starting at a random moment, merging freely.")
def _(c, rng):
    seeds = region_seeds(c)
    delays = list(rng.uniform(0, 400, len(seeds)))
    T, rec = _g(c, rng, seeds, "deepest point per region island", texture=1.0, grain=3.0, follow_gain=10.0, delays=delays)
    rec["delays"] = "uniform 0-400 cost units per seed"
    return T, rec


@variant("centre_bloom_truespeed", "grow", "A centre bloom in true time (not rank-equalised): the front moves at a steady speed, so the white area starts small, accelerates, and the corners come last.")
def _(c, rng):
    T, rec = _g(c, rng, [c.uv(0.5, 0.5)], "canvas centre", texture=0.6, grain=3.0, follow=None, follow_gain=0.0)
    top = float(np.percentile(T, 99.5))
    rec["equalise"] = "none: min(T / p99.5(T), 1) (steady front speed)"
    return np.minimum(T / top, 1.0).astype(np.float32), {**rec, "t": True}


# ── family map: a conditioning map ranked as the arrival order ────────────────

def _m(source: str, order: str, t: np.ndarray, **extra):
    return t, {"source_map": source, "order": order, "t": True, **extra}


@variant("depth_near_first", "map", "The depth map as the order: the nearest parts of the building light first, the far ones last.")
def _(c, rng):
    return _m("depth (pack depth.png)", "near first", rank(-c.s.depth, rng))


@variant("depth_far_first", "map", "The depth map reversed: the recessed parts glow first, the front-most last.")
def _(c, rng):
    return _m("depth (pack depth.png)", "far first", rank(c.s.depth, rng))


@variant("region_centres_out", "map", "regions_distance white first: every region lights from its centre outward to its rim.")
def _(c, rng):
    return _m("regions_distance (float)", "centres first", rank(-regions_distance_float(c), rng))


@variant("region_rims_in", "map", "regions_distance black first: every region's outline lights first and closes to its centre.")
def _(c, rng):
    return _m("regions_distance (float)", "rims first", rank(regions_distance_float(c), rng))


@variant("palest_first", "map", "surface_reflectance as the order: the palest stone lights first, dark slate and foliage last.")
def _(c, rng):
    return _m("surface_reflectance (linear)", "palest first", rank(-conditioning._reflectance(c.s), rng))


@variant("lines_outward_clean", "map", "Distance from edges_canny: every line lights first and thickens evenly into the gaps.")
def _(c, rng):
    e = (c.map("edges_canny") > 0.5).astype(np.uint8)
    d = cv2.distanceTransform(1 - e, cv2.DIST_L2, 5)
    return _m("edges_canny distance", "lines first", rank(d, rng))


@variant("facing_sweep", "map", "The depth normals' horizontal tilt: surfaces facing left light first, a sun sweeping across the relief.")
def _(c, rng):
    d = cv2.GaussianBlur(c.s.depth, (0, 0), 6)
    nx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=5)
    nx = cv2.GaussianBlur(nx, (0, 0), 3)
    xx = np.linspace(0, 1, c.w, dtype=np.float32)[None, :].repeat(c.h, 0)
    key = np.clip(nx / (np.percentile(np.abs(nx), 98) + 1e-9), -1, 1) * 0.6 + xx * 0.4
    return _m("depth normals x (blurred) + 0.4 · left→right", "left-facing first", rank(key, rng))


@variant("depth_contours_outward", "map", "Distance from the depth_contours lines: the relief's contour lines light first and swell into broad bands.")
def _(c, rng):
    e = (c.map("depth_contours") > 0.5).astype(np.uint8)
    d = cv2.distanceTransform(1 - e, cv2.DIST_L2, 5)
    return _m("depth_contours distance", "contour lines first", rank(d, rng))


# ── combos ───────────────────────────────────────────────────────────────────

@variant("depth_near_first_organic", "combo", "Depth order (near first) with coarse noise mixed in: the near-first idea but with organic fingers.")
def _(c, rng):
    return _m("depth (pack depth.png) + fbm", "near first, jitter 0.35", rank(-c.s.depth, rng, jitter=0.35, grain=3.0), jitter=0.35)


@variant("palest_first_fingers", "combo", "Palest stone first, broken up by noise so it creeps into the stone in fingers.")
def _(c, rng):
    return _m("surface_reflectance + fbm", "palest first, jitter 0.5",
              rank(-conditioning._reflectance(c.s), rng, jitter=0.5, grain=4.0), jitter=0.5)


@variant("region_centres_out_organic", "combo", "Each region from its centre outward, with noisy organic rims instead of clean insets.")
def _(c, rng):
    return _m("regions_distance (float) + fbm", "centres first, jitter 0.3",
              rank(-regions_distance_float(c), rng, jitter=0.3, grain=5.0), jitter=0.3)


@variant("palest_seeds_depth_cost", "combo", "Five blooms on the palest stone, but crossing deep (recessed) parts is slow: the front pours over the relief.")
def _(c, rng):
    seeds = growth.seeds_spread(c.domain, 5, weight=conditioning._reflectance(c.s), rng=rng)
    feat = growth.steer(c.map("edges_canny"))
    cost = growth.cost_field(c.shape, texture=0.7, grain=3.0, follow=feat, follow_gain=6.0, rng=rng)
    d = c.s.depth
    cost = cost * np.exp(2.5 * (1.0 - (d - d.min()) / max(float(d.max() - d.min()), 1e-6))).astype(np.float32)
    T, _ = growth.arrival(c.domain, seeds, cost)
    return T, {"seeds": "5 spread over the palest 30 %", "texture": 0.7, "grain": 3.0, "follow": "edges_canny",
               "follow_gain": 6.0, "cost_extra": "× exp(2.5 · (1 − depth_norm)): far is slow",
               "coverage_before_fill": float(np.isfinite(T).mean())}


# ──────────────────────────────────────────────────────────────────────────────
# Batch v2: built on what v1's scores favoured (regions in sequence, the lines
# racing first, palest / depth order, climbs from the frame edges); the generic
# blobs, circles and random seeds are gone.
# ──────────────────────────────────────────────────────────────────────────────

def pieces(c: Ctx) -> np.ndarray:
    """Every connected island of every region as its own unit (0..n-1): a dormer
    pair or the pilasters become separate steps of a sequence."""
    if getattr(c, "_pieces", None) is None:
        out, n = np.zeros(c.shape, np.int32), 0
        for v in np.unique(c.labels):
            k, lab = cv2.connectedComponents((c.labels == v).astype(np.uint8), connectivity=8)
            m = lab > 0
            out[m] = lab[m] - 1 + n
            n += k - 1
        c._pieces = out
    return c._pieces


def units_of(c: Ctx, kind: str) -> np.ndarray:
    return c.labels if kind == "regions" else pieces(c)


def unit_distance(c: Ctx, units: np.ndarray) -> np.ndarray:
    """0 at each unit's rim, 1 at its deepest point (regions_distance, per unit)."""
    out = np.zeros(c.shape, np.float32)
    for v in np.unique(units):
        ys, xs = np.nonzero(units == v)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        m = (units[y0:y1, x0:x1] == v).astype(np.uint8)
        d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        out[y0:y1, x0:x1] = np.where(m > 0, d / max(float(d.max()), 1e-6), out[y0:y1, x0:x1])
    return out


def inner(c: Ctx, units: np.ndarray, style: str, rng) -> np.ndarray:
    """How each unit fills on its own, equalised to 0..1 per unit: ``rims_in`` /
    ``centres_out`` (clean distance), ``bloom`` (organic, from its deepest point,
    hugging edges), ``race`` (from its deepest point, racing its lines first),
    ``climb`` (from its bottom edge up, racing its lines)."""
    if style in ("rims_in", "centres_out"):
        d = unit_distance(c, units)
        v = (d if style == "rims_in" else -d) + 1e-4 * growth.fbm(c.shape, 6.0, 3, rng)
        return growth.equalise(v, parts=units)
    if style == "climb":
        below = np.vstack([units[1:], np.full((1, c.w), -1, units.dtype)])
        seeds = [(int(y), int(x)) for y, x in np.argwhere(units != below)]
        T, _ = grow(c, seeds, rng, texture=0.3, grain=3.0, follow_gain=-3.0, barriers=units)
    else:
        seeds = growth.seeds_deepest(c.domain, labels=units, min_area=1)
        kw = dict(texture=0.8, follow_gain=10.0) if style == "bloom" else dict(texture=0.3, follow_gain=-3.0)
        T, _ = grow(c, seeds, rng, grain=3.0, barriers=units, **kw)
    return growth.equalise(T, parts=units)


def unit_place(c: Ctx, units: np.ndarray, by: str) -> np.ndarray:
    """Each pixel's unit's place in the order *by* (0 = first … 1 = last)."""
    ids = units.ravel()
    n = int(ids.max()) + 1
    cnt = np.maximum(np.bincount(ids, minlength=n), 1)
    yy, xx = np.mgrid[0:c.h, 0:c.w]
    mean = lambda f: np.bincount(ids, f.ravel().astype(np.float64), n) / cnt  # noqa: E731
    key = {
        "near": lambda: -mean(c.s.depth), "far": lambda: mean(c.s.depth),
        "top": lambda: mean(yy), "bottom": lambda: -mean(yy), "left": lambda: mean(xx),
        "centre": lambda: np.hypot(mean(xx) - c.w / 2, (mean(yy) - c.h / 2) * 1.5),
        "palest": lambda: -mean(conditioning._reflectance(c.s)),
        "small": lambda: cnt.astype(np.float64),
    }[by]()
    place = np.empty(n, np.float64)
    place[np.argsort(key, kind="stable")] = np.arange(n) / max(n - 1, 1)
    return place[units]


def sequence(c: Ctx, units: np.ndarray, by: str, t_in: np.ndarray, overlap: float = 0.0) -> np.ndarray:
    """Units one after another in the order *by*, each filling by *t_in*. With
    *overlap* > 0 the next unit starts before the last one is done (a cascade):
    each unit's fill spans *overlap* of the timeline, starts spaced evenly."""
    place = unit_place(c, units, by)
    if overlap <= 0:
        order = np.lexsort((t_in.ravel(), place.ravel()))
    else:
        order = np.argsort((place * (1 - overlap) + overlap * t_in).ravel(), kind="stable")
    t = np.empty(order.size, np.float32)
    t[order] = np.arange(order.size, dtype=np.float32) / (order.size - 1)
    return t.reshape(c.shape)


def _seq(c, rng, kind, by, style, overlap=0.0):
    units = units_of(c, kind)
    t = sequence(c, units, by, inner(c, units, style, rng), overlap)
    return t, {"units": f"{kind} ({int(units.max()) + 1})", "order": by, "inside_each": style,
               "overlap": overlap, "t": True, "equalise": "global rank of (unit place, unit's own equalised time)"}


_V2_SEQ = [
    ("seq_regions_near_rims_in", "regions", "near", "rims_in", 0.0, "Region after region, nearest first; each fills from its outline inward."),
    ("seq_regions_near_centres_out", "regions", "near", "centres_out", 0.0, "Region after region, nearest first; each fills from its centre outward."),
    ("seq_regions_near_race", "regions", "near", "race", 0.0, "Region after region, nearest first; inside each the lines light first, then it fills."),
    ("seq_pieces_near_bloom", "pieces", "near", "bloom", 0.0, "Every region island in turn (dormers, pilasters, windows separately), nearest first, organic bloom inside."),
    ("seq_pieces_top_down_rims_in", "pieces", "top", "rims_in", 0.0, "Islands in turn from the roof down, each closing from its outline inward."),
    ("seq_pieces_bottom_up_climb", "pieces", "bottom", "climb", 0.0, "Islands in turn from the ground up, each climbing from its own bottom edge along its lines."),
    ("seq_pieces_left_right_centres_out", "pieces", "left", "centres_out", 0.0, "Islands in turn left to right, each opening from its centre."),
    ("seq_pieces_centre_out_rims_in", "pieces", "centre", "rims_in", 0.0, "Islands in turn from the portico outward to the sides, each closing rim-in."),
    ("seq_pieces_palest_race", "pieces", "palest", "race", 0.0, "Islands in turn, palest stone first; inside each the lines race first."),
    ("seq_pieces_small_to_large", "pieces", "small", "centres_out", 0.0, "Islands in turn from the smallest (ornaments, pilasters) to the biggest masses."),
    ("cascade_pieces_near_bloom", "pieces", "near", "bloom", 0.5, "Islands cascade nearest first, overlapping (the next starts while the last still fills), organic inside."),
    ("cascade_pieces_top_down_rims_in", "pieces", "top", "rims_in", 0.4, "Islands cascade from the roof down, overlapping, each closing rim-in."),
    ("cascade_regions_far_race", "regions", "far", "race", 0.5, "Regions cascade from the farthest forward, overlapping, lines first inside each."),
    ("cascade_pieces_left_right_climb", "pieces", "left", "climb", 0.6, "Islands cascade left to right, overlapping, each climbing from its base."),
]
for _slug, _kind, _by, _style, _ov, _what in _V2_SEQ:
    variant(_slug, "sequence", _what, batch="v2")(
        lambda c, rng, k=_kind, b=_by, st=_style, ov=_ov: _seq(c, rng, k, b, st, ov))


def _race(c, rng, seeds, desc, follow="edges_canny", gain=-3.0, texture=0.3):
    return _g(c, rng, seeds, desc, texture=texture, grain=3.0, follow=follow, follow_gain=gain)


@variant("race_from_door", "race", "From the front door, the drawing's lines conduct: line work lights first, then the spaces fill.", batch="v2")
def _(c, rng):
    return _race(c, rng, [c.uv(0.506, 0.97)], "door foot (u 0.506, v 0.97)")


@variant("race_from_clock", "race", "From the clock, racing out along the lines, then filling.", batch="v2")
def _(c, rng):
    return _race(c, rng, [c.uv(0.506, 0.16)], "the clock (u 0.506, v 0.16)")


@variant("race_ground_up", "race", "From the bottom edge, lines conduct strongly: the verticals shoot up first, then fill.", batch="v2")
def _(c, rng):
    return _race(c, rng, frame_border(c, ("bottom",)), "bottom frame edge")


@variant("race_top_down", "race", "From the roofline down, lines conduct: the drawing drips down first, then fills.", batch="v2")
def _(c, rng):
    return _race(c, rng, frame_border(c, ("top",)), "top frame edge")


@variant("race_sides_in", "race", "From both side edges, racing along the lines toward the centre.", batch="v2")
def _(c, rng):
    return _race(c, rng, frame_border(c, ("left", "right")), "left + right frame edges")


@variant("race_lineart_centre", "race", "From the centre, the line-art strokes conduct (a sketchier, denser drawing appears first).", batch="v2")
def _(c, rng):
    return _race(c, rng, [c.uv(0.5, 0.55)], "near centre (u 0.5, v 0.55)", follow="lineart_xdog")


@variant("outline_relay_door", "race", "From the door, the region outlines conduct: the segmentation's borders light up first, then each region fills from its rim.", batch="v2")
def _(c, rng):
    return _race(c, rng, [c.uv(0.506, 0.97)], "door foot (u 0.506, v 0.97)", follow="regions_outline", gain=-4.0, texture=0.2)


@variant("outline_relay_clock", "race", "Same relay along the region outlines, starting at the clock.", batch="v2")
def _(c, rng):
    return _race(c, rng, [c.uv(0.506, 0.16)], "the clock (u 0.506, v 0.16)", follow="regions_outline", gain=-4.0, texture=0.2)


@variant("centres_out_near_lead", "regions", "Every region opens from its centre (like v1's region_centres_out), the nearest regions slightly ahead.", batch="v2")
def _(c, rng):
    near = rank(-c.s.depth, rng)
    return _m("regions_distance + depth", "centres first, near leads (0.35)", rank(-regions_distance_float(c) + 0.35 * near, rng))


@variant("rims_in_top_lead", "regions", "Every region closes from its outline (like v1's region_rims_in), the top of the building slightly ahead.", batch="v2")
def _(c, rng):
    yy = np.linspace(0, 1, c.h, dtype=np.float32)[:, None].repeat(c.w, 1)
    return _m("regions_distance + height", "rims first, top leads (0.35)", rank(regions_distance_float(c) + 0.35 * yy, rng))


@variant("rims_and_centres_alternating", "regions", "Neighbouring regions alternate: some close from their rims while others open from their centres, in sync.", batch="v2")
def _(c, rng):
    d = regions_distance_float(c)
    key = np.where(c.labels % 2 == 0, d, -d + 1.0)
    return _m("regions_distance, sign flipped on odd regions", "rims-in on even regions, centres-out on odd", rank(key, rng))


@variant("palest_by_region", "palest", "Inside every region the palest stone lights first, all regions in sync.", batch="v2")
def _(c, rng):
    v = -conditioning._reflectance(c.s) + 1e-4 * growth.fbm(c.shape, 6.0, 3, rng)
    t = growth.equalise(v, parts=c.labels)
    return _m("surface_reflectance per region", "palest first, regions in sync", t, equalise="per region")


@variant("palest_broad", "palest", "Palest first, from a blurred reflectance: broad bright shapes first, less fussy than v1's palest_first.", batch="v2")
def _(c, rng):
    return _m("surface_reflectance blurred σ 12 px", "palest first", rank(-cv2.GaussianBlur(conditioning._reflectance(c.s), (0, 0), 12), rng))


@variant("darkest_first", "palest", "The reverse: slate, glass and foliage first, the pale stone holds out to the end.", batch="v2")
def _(c, rng):
    return _m("surface_reflectance", "darkest first", rank(conditioning._reflectance(c.s), rng))


@variant("depth_layers_climb", "depth", "Five depth layers, nearest first; inside each layer the light climbs bottom-up.", batch="v2")
def _(c, rng):
    d = cv2.GaussianBlur(c.s.depth, (0, 0), 3)
    layer = np.digitize(-d, np.quantile(-d, [0.2, 0.4, 0.6, 0.8])).astype(np.float32)
    yy = np.linspace(1, 0, c.h, dtype=np.float32)[:, None].repeat(c.w, 1)
    return _m("depth in 5 equal-area layers + height", "near layer first, bottom-up inside", rank(layer + 0.98 * yy, rng))


@variant("depth_by_region", "depth", "Inside every region its nearest parts light first, all regions in sync.", batch="v2")
def _(c, rng):
    v = -c.s.depth + 1e-4 * growth.fbm(c.shape, 6.0, 3, rng)
    return _m("depth per region", "near first, regions in sync", growth.equalise(v, parts=c.labels), equalise="per region")


# ──────────────────────────────────────────────────────────────────────────────
# Rendering one variant
# ──────────────────────────────────────────────────────────────────────────────

_CTX: Optional[Ctx] = None


def _ctx(show: Path) -> Ctx:
    global _CTX
    if _CTX is None or _CTX.show != show:
        _CTX = Ctx(show)
    return _CTX


def stage_label(phase: float) -> str:
    """'fill 25%' / 'hold' / 'clear 33%': progress through the loop's stage at *phase*."""
    fill = (1.0 - HOLD_FULL - HOLD_EMPTY) / 2
    if phase < fill:
        return f"fill {phase / fill:.0%}"
    if phase < fill + HOLD_FULL:
        return "hold"
    return f"clear {(phase - fill - HOLD_FULL) / fill:.0%}" if phase < 2 * fill + HOLD_FULL else "black"


def _tile(img: np.ndarray, label: str, size=(458, 256)) -> np.ndarray:
    t = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR) if t.ndim == 2 else t
    cv2.putText(t, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(t, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 200, 255), 1, cv2.LINE_AA)
    return t


def render(job: dict) -> dict:
    num, slug, family, what = job["num"], job["slug"], job["family"], job["what"]
    c = _ctx(Path(job["show"]))
    out = Path(job["out"])
    fn = {v[0]: v[3] for v in BATCHES[job["batch"]]}[slug]
    rng_seed = zlib.crc32(slug.encode())
    rng = np.random.default_rng(rng_seed)
    t0 = time.perf_counter()
    field, recipe = fn(c, rng)
    t = field if recipe.pop("t", False) else growth.equalise(field)
    assert np.isfinite(t).all(), f"{slug}: unreached pixels"
    stem = f"{num:02d}_{slug}"
    growth.arrival_png(t, out / f"{stem}_arrival.png")
    gmap = growth.encode(t)
    cv2.imwrite(str(out / f"{stem}_map.png"), gmap)

    seconds, fps = job["seconds"], job["fps"]
    n = int(round(seconds * fps))
    want = {min(n - 1, int(round(p * n))): p for p in SHEET_PHASES}
    picks: Dict[int, np.ndarray] = {}
    lit: List[float] = []

    def tap():
        for i, f in enumerate(growth.frames(t, seconds=seconds, fps=fps, cycle="wipe", soft=SOFT,
                                            hold_full=HOLD_FULL, hold_empty=HOLD_EMPTY)):
            lit.append(float(f.mean()) / 255.0)
            if i in want:
                picks[i] = f
            yield f

    growth.write_video(tap(), out / f"{stem}.mp4", fps)
    tiles = [_tile(gmap, "map (white = first)")]
    for i in sorted(picks):
        tiles.append(_tile(picks[i], f"{stage_label(want[i])}  (lit {lit[i]:.0%})"))
    sheet = np.vstack([np.hstack(tiles[k:k + 3]) for k in range(0, 9, 3)])
    banner = np.zeros((34, sheet.shape[1], 3), np.uint8)
    cv2.putText(banner, f"{stem}  ({family})", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / f"{stem}_sheet.jpg"), np.vstack([banner, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # The labeling page's sidecar (skill labeling-ui): id = the slug, stable if the numbers shift.
    recipe_txt = "; ".join(f"{k}: {v}" for k, v in recipe.items())
    (out / f"{stem}.json").write_text(json.dumps({
        "image": f"{stem}.mp4", "id": slug, "concept": f"{num:02d} {slug}", "engine": family,
        "model": "wzrd.growth", "round": job.get("round", 1),
        "prompt": f"{what}\n\n{recipe_txt}; rng_seed: {rng_seed}\nremake: uv run python scripts/growth_mask_batch.py --batch {job['batch']} --only {slug}",
    }, indent=2) + "\n")

    from wzrd.check_frames import _video_frames, check_flash
    vf, vfps = _video_frames(out / f"{stem}.mp4")
    flash = check_flash(vf, vfps)
    lit_a = np.array(lit)
    return {
        "num": num, "slug": slug, "stem": stem, "family": family, "what": what,
        "recipe": {**recipe, "rng_seed": rng_seed, "rng": "numpy default_rng(crc32(slug))",
                   "domain": "entire canvas", "equalise": recipe.get("equalise", "global rank (constant area rate)")},
        "files": {"video": f"{stem}.mp4", "arrival": f"{stem}_arrival.png", "map": f"{stem}_map.png",
                  "sheet": f"{stem}_sheet.jpg"},
        "frames": n, "fps": fps, "seconds": seconds,
        "first_last_lit": [round(lit[0], 4), round(lit[-1], 4)],
        "full_frames": int((lit_a > 0.999).sum()),
        "max_step": round(float(np.abs(np.diff(lit_a)).max()), 4),
        "flash": flash,
        "build_s": round(time.perf_counter() - t0, 1),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Batch
# ──────────────────────────────────────────────────────────────────────────────

def frame_at(t: np.ndarray, phase: float) -> np.ndarray:
    """One frame of the loop at *phase*, as growth.frames draws it."""
    lead, trail = growth._edges(phase, "wipe", HOLD_FULL, HOLD_EMPTY, SOFT)
    on = np.clip((lead - t) / SOFT, 0, 1) * np.clip((t - trail) / SOFT, 0, 1)
    return np.clip(on * 255 + 0.5, 0, 255).astype(np.uint8)


def overall_sheet(out: Path, rows: List[dict]) -> None:
    phases = (("map", None), ("fill 25%", 0.06), ("fill 50%", 0.12), ("fill 75%", 0.18), ("clear 33%", 0.82), ("clear 66%", 0.90))
    lines = []
    for r in rows:
        t = growth.decode(cv2.imread(str(out / r["files"]["map"]), cv2.IMREAD_GRAYSCALE))
        tiles = []
        for name, p in phases:
            img = cv2.imread(str(out / r["files"]["map"]), cv2.IMREAD_GRAYSCALE) if p is None else frame_at(t, p)
            tiles.append(_tile(img, f"{r['num']:02d} {name}" if p is None else name, (229, 128)))
        row = np.hstack(tiles)
        lab = np.zeros((128, 300, 3), np.uint8)
        words, line, y = r["slug"].split("_"), "", 30
        cv2.putText(lab, f"{r['num']:02d}", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 200, 255), 2, cv2.LINE_AA)
        y += 28
        for wd in words:
            if len(line) + len(wd) > 20:
                cv2.putText(lab, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                line, y = "", y + 24
            line = f"{line}_{wd}" if line else wd
        cv2.putText(lab, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        lines.append(np.hstack([lab, row]))
    cv2.imwrite(str(out / "_contact_sheet.jpg"), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 85])


def install(show: Path, picks: List[str]) -> None:
    """``--install``: the picked variants' 8-bit maps -> the show's own growth maps
    (``conditioning.set_show_maps``), its computed growth maps skipped."""
    found = {}
    for idx in sorted((show / "generated").glob("growth_masks*/index.json")):
        for r in json.loads(idx.read_text())["variants"]:
            found.setdefault(r["slug"], (idx.parent, r))
    maps = []
    for pick in picks:
        slug, _, label = pick.partition("=")
        if slug not in found:
            raise SystemExit(f"no variant {slug!r} in {show}/generated/growth_masks*/")
        folder, r = found[slug]
        maps.append({"png": str(folder / r["files"]["map"]), "label": label or slug, "slug": slug,
                     "batch": folder.name, "what": r["what"]})
    skip = [m for m in ("growth_regions", "growth_wall", "growth_rise") if m in conditioning.MAPS]
    written = conditioning.set_show_maps(show, maps, skip=skip)
    for slot, m in zip(conditioning.SHOW_SLOTS, maps):
        print(f"{slot:15s} <- {m['batch']}/{m['slug']}  ({m['label']})")
    print(f"{len(written)} maps listed in {show / conditioning.FOLDER / conditioning.INDEX}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--show", default=str(ROOT / "projects" / "fey"))
    ap.add_argument("--batch", choices=list(BATCHES), default="v1", help="which recipe set (v2: built on v1's scores)")
    ap.add_argument("--out", help="output folder (default: <show>/generated/growth_masks, _<batch> after v1)")
    ap.add_argument("--only", nargs="+", help="variant numbers or slugs to (re)make; index.json keeps the others")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--install", nargs="+", metavar="SLUG=LABEL",
                    help="make these variants (from any batch folder of the show) the show's own growth maps, "
                         "slots growth_show_1.. in this order, LABEL = the effect picker's name; replaces the "
                         "show's previous set and drops its computed growth_* maps")
    a = ap.parse_args()
    if a.install:
        install(Path(a.show).resolve(), a.install)
        return
    variants = BATCHES[a.batch]
    if a.list:
        for i, (slug, fam, what, _) in enumerate(variants, 1):
            print(f"{i:02d} {slug:32s} {fam:6s} {what}")
        return
    show = Path(a.show).resolve()
    out = Path(a.out).resolve() if a.out else show / "generated" / ("growth_masks" if a.batch == "v1" else f"growth_masks_{a.batch}")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [{"num": i, "slug": slug, "family": fam, "what": what, "show": str(show), "out": str(out),
             "seconds": a.seconds, "fps": a.fps, "batch": a.batch} for i, (slug, fam, what, _) in enumerate(variants, 1)]
    if a.only:
        keep = set(a.only)
        jobs = [j for j in jobs if j["slug"] in keep or f"{j['num']:02d}" in keep or str(j["num"]) in keep]
    index_path = out / "index.json"
    prev = {r["slug"]: r for r in json.loads(index_path.read_text())["variants"]} if index_path.is_file() and a.only else {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for r in ex.map(render, jobs):
            prev[r["slug"]] = r
            fl = r["flash"]
            print(f"{r['stem']:40s} {r['build_s']:5.1f}s  full {r['full_frames']:3d}f  step {r['max_step']:.3f}  "
                  f"flash {fl['status']} ({fl['max_flashes_per_s']}/s)", flush=True)
    order = {v[0]: i for i, v in enumerate(variants)}
    rows = sorted((r for r in prev.values() if r["slug"] in order), key=lambda r: order[r["slug"]])  # retired slugs drop out
    index = {
        "show": show.name, "batch": a.batch, "canvas": list(_ctx(show).s.size),
        "timeline": {"cycle": "wipe", "fill": 0.24, "hold_full": HOLD_FULL, "clear": 0.24, "hold_empty": HOLD_EMPTY,
                     "soft": SOFT, "seconds": a.seconds, "fps": a.fps},
        "remake": f"uv run python scripts/growth_mask_batch.py --batch {a.batch} --only <NN or slug>",
        "map_encoding": "growth.encode: 255 = lights first ... 1 = last, 0 = never",
        "variants": rows,
    }
    index_path.write_text(json.dumps(index, indent=2) + "\n")
    overall_sheet(out, rows)
    print(f"{len(jobs)} variants in {time.perf_counter() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
