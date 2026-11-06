"""
A character that walks the surface: hides behind nearer parts, climbs edges.

The projector sits about where the camera that shot the surface stood, so no 3D
scene is needed: everything happens in the canvas, and the depth map (inverse
depth, near = bright, see `wzrd.depth`) answers *is the character hidden here*.
The character is a flat card at its own depth; a wall pixel nearer than the card
by more than `margin` covers it.

Three parts:

- **Sprite** (`cut_sheet`): a walk cycle drawn side by side on black (or on
  transparency), cut into frames at the empty columns between figures. Each frame
  is centred on its torso, not its outline (a swinging arm or lantern would make
  the body jitter), and all share one baseline. One figure = no cycle: the card
  bobs instead.
- **Route** (`build_route`): straight lines between points, a region's outline
  between two points, or an arc. The card's depth comes from the surface where
  its feet are (line ends only, so a line passing behind a nearer part keeps the
  depth it started on), unless a point pins it.
- **Occluders** (`Occluders`): the flicker fix. The raw depth map has small
  blips; testing the card against it pixel by pixel makes edges shimmer as the
  character moves. So the map is smoothed edge-preserving, thresholded, and only
  solid occluders survive: specks under `min_area` are dropped, small holes
  filled, the edge feathered a pixel or two. Masks are cached per depth step
  and blended between steps, so a card whose depth glides never pops.

Two poses: `upright` stands and faces the way it walks; `cling` stands on the
route itself, head pointing away from it (out of a region for an outline, away
from the centre for an arc), so it climbs a wall sideways and walks round an
arch.

Usage::

    python -m wzrd.walker sheet.png --pack projects/fey/packs/main \\
        --route '[[-60, 392], [1436, 392]]' --height 80 -o walk.mp4
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

PathLike = Union[str, Path]

DEFAULT_SPEED = 80.0           # px per second along the route
DEFAULT_HEIGHT_FRAC = 1 / 7    # character height as a share of the canvas height
DEFAULT_MARGIN = 0.012         # depth units: how much nearer a wall must be to cover the card
DEFAULT_MIN_AREA = 0.0008      # share of the canvas: smaller occluders are noise
DEFAULT_SMOOTH_PX = 4.0        # spatial reach of the edge-preserving depth smoothing
DEFAULT_FEATHER_PX = 1.2       # softness of an occluder's edge
DEFAULT_HIDDEN_RUSH = 3.0      # speed-up while nobody can see the character
CYCLE_PER_HEIGHT = 0.96        # route length of one full cycle (two steps) per character height
_DEPTH_STEP = 0.002            # occluder masks are cached per this much card depth
_BLACK = 28 / 255              # brighter than this on a black sheet = the character


# ──────────────────────────────────────────────────────────────────────────────
# Sprite
# ──────────────────────────────────────────────────────────────────────────────

def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """*mask* with every enclosed hole filled (outlines, eyes, the gap under an arm)."""
    inv = (~mask).astype(np.uint8)
    n, lab = cv2.connectedComponents(inv, connectivity=4)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    outside = np.isin(lab, border[border > 0])
    return ~outside


def _drop_specks(mask: np.ndarray, min_px: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]


def _column_groups(fg: np.ndarray, gap: int) -> List[Tuple[int, int]]:
    """Runs of columns holding foreground, split at empty runs of at least *gap*."""
    cols = np.nonzero(fg.any(axis=0))[0]
    if not len(cols):
        return []
    groups, start = [], cols[0]
    for a, b in zip(cols[:-1], cols[1:]):
        if b - a > gap:
            groups.append((int(start), int(a)))
            start = b
    groups.append((int(start), int(cols[-1])))
    return groups


def cut_sheet(image: Union[PathLike, np.ndarray], frames: Optional[int] = None,
              faces: str = "right") -> List[np.ndarray]:
    """A walk-cycle sheet → frames, each float32 RGBA (h, w, 4), feet on the bottom
    row, centred on the torso, facing right.

    Args:
        image: The sheet (path or RGB/RGBA uint8): figures side by side on black,
            or on transparency.
        frames: How many figures the sheet holds; None = count the empty column
            gaps. When given and the figures touch, the sheet is cut in equal columns.
        faces: Which way the figures walk on the sheet ("right" or "left").
    """
    if isinstance(image, (str, Path)):
        raw = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"could not read {image} as an image")
        if raw.ndim == 2:
            raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        rgba = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA if raw.shape[2] == 4 else cv2.COLOR_BGR2RGBA)
        has_alpha = raw.shape[2] == 4 and raw[..., 3].min() < 250
    else:
        arr = np.asarray(image)
        has_alpha = arr.shape[2] == 4 and arr[..., 3].min() < 250
        rgba = arr if arr.shape[2] == 4 else np.dstack([arr, np.full(arr.shape[:2], 255, np.uint8)])
    if rgba.dtype != np.uint8:
        raise ValueError("the sheet must be 8-bit")
    img = rgba.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    fg = img[..., 3] > 0.5 if has_alpha else img[..., :3].max(axis=2) > _BLACK
    fg = _drop_specks(fg, max(8, int(h * w * 2e-5)))
    if not fg.any():
        raise ValueError("the sheet is empty: no figure brighter than black (or opaque)")

    groups = _column_groups(fg, max(4, w // 200))
    # a sliver (a lantern or a hand cut off by a gap) joins its nearest neighbour
    while len(groups) > 1:
        widths = [b - a for a, b in groups]
        k = int(np.argmin(widths))
        if widths[k] >= 0.35 * float(np.median(widths)):
            break
        j = k - 1 if k == len(groups) - 1 or (k > 0 and groups[k][0] - groups[k - 1][1] < groups[k + 1][0] - groups[k][1]) else k + 1
        a, b = sorted([k, j])
        groups[a:b + 1] = [(groups[a][0], groups[b][1])]
    if frames is not None and len(groups) != frames:
        if len(groups) == 1 and frames > 1:  # figures touching: equal columns
            a, b = groups[0]
            edges = np.linspace(a, b + 1, frames + 1).astype(int)
            groups = [(int(edges[i]), int(edges[i + 1]) - 1) for i in range(frames)]
        else:
            raise ValueError(f"the sheet holds {len(groups)} figures, not {frames}: pass frames={len(groups)} "
                             "or regenerate the sheet with clear black gaps between figures")

    rows = np.nonzero(fg.any(axis=1))[0]
    y0, y1 = max(0, rows[0] - 2), min(h, rows[-1] + 3)
    half = max(b - a for a, b in groups) // 2 + 6
    out = []
    for a, b in groups:
        part = fg[y0:y1, a:b + 1]
        ys = np.nonzero(part.any(axis=1))[0]
        lo, hi = ys[0] + int(0.3 * len(ys)), ys[0] + int(0.75 * len(ys))  # the torso band
        xs = np.nonzero(part[lo:hi])[1] if part[lo:hi].any() else np.nonzero(part)[1]
        cx = a + int(np.median(xs))
        pad = np.zeros((y1 - y0, 2 * half, 4), np.float32)
        sx0, sx1 = max(0, cx - half), min(w, cx + half)
        crop = img[y0:y1, sx0:sx1].copy()
        m = fg[y0:y1, sx0:sx1].copy()
        # keep only this figure's columns: a neighbour's arm must not ride along
        cols = np.arange(sx0, sx1)
        own = (cols >= a) & (cols <= b)
        m[:, ~own] = False
        if has_alpha:
            alpha = crop[..., 3] * own[None, :]
        else:
            alpha = cv2.GaussianBlur(_fill_holes(m).astype(np.float32), (3, 3), 0)
        crop[..., 3] = alpha
        pad[:, sx0 - (cx - half): sx1 - (cx - half)] = crop
        out.append(pad[:, ::-1].copy() if faces == "left" else pad)
    # one shared baseline: crop the stack to its lowest opaque row
    bottom = max(int(np.nonzero(f[..., 3].max(axis=1) > 0.5)[0][-1]) for f in out)
    return [f[:bottom + 1] for f in out]


# ──────────────────────────────────────────────────────────────────────────────
# Route
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Route:
    """A route sampled every pixel: positions, an optional outward normal per
    sample (edges only, else NaN), and per-sample scale / speed factor / pinned depth."""
    xy: np.ndarray                     # (n, 2) float
    outward: np.ndarray                # (n, 2) float, NaN off edges
    scale: np.ndarray                  # (n,)
    speed: np.ndarray                  # (n,)
    depth: np.ndarray                  # (n,) NaN = auto
    line_end: np.ndarray               # (n,) bool: a line segment's end (auto depth samples here)
    on_edge: np.ndarray = field(default=None)  # (n,) bool

    def __len__(self) -> int:
        return len(self.xy)


def _resample(pts: np.ndarray, step: float = 1.0) -> np.ndarray:
    pts = np.asarray(pts, np.float64)
    if len(pts) < 2:
        return pts.copy()
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] == 0:
        return pts[:1].copy()
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def _outline_path(mask: np.ndarray, start: Sequence[float], end: Sequence[float],
                  via: Optional[Sequence[float]]) -> Tuple[np.ndarray, np.ndarray]:
    """The mask's outline from the point nearest *start* to the one nearest *end*:
    the way that passes nearer *via*, else the shorter way. Returns (points, outward normals)."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise ValueError("the outline's region is empty")
    pts_all = [c[:, 0, :].astype(np.float64) for c in cs]
    s, e = np.asarray(start, float), np.asarray(end, float)
    c = min(pts_all, key=lambda p: np.linalg.norm(p - s, axis=1).min() + np.linalg.norm(p - e, axis=1).min())
    i0 = int(np.argmin(np.linalg.norm(c - s, axis=1)))
    i1 = int(np.argmin(np.linalg.norm(c - e, axis=1)))
    fwd = np.roll(c, -i0, axis=0)[: (i1 - i0) % len(c) + 1]
    bwd = np.roll(c[::-1], -(len(c) - 1 - i0), axis=0)[: (i0 - i1) % len(c) + 1]
    if via is not None:
        v = np.asarray(via, float)
        path = min((fwd, bwd), key=lambda p: np.linalg.norm(p - v, axis=1).min())
    else:
        path = min((fwd, bwd), key=len)
    # outward = down the gradient of the inside distance, smoothed
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (0, 0), 3)
    gy, gx = np.gradient(dist)
    h, w = m.shape
    xi = np.clip(path[:, 0].round().astype(int), 0, w - 1)
    yi = np.clip(path[:, 1].round().astype(int), 0, h - 1)
    n = -np.stack([gx[yi, xi], gy[yi, xi]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    path = _resample(path, 1.0)
    n = np.stack([np.interp(np.linspace(0, 1, len(path)), np.linspace(0, 1, len(n)), n[:, k]) for k in (0, 1)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    return path, n


def build_route(items: Sequence, mask_of: Optional[Callable[[str], np.ndarray]] = None,
                corner_px: float = 8.0) -> Route:
    """Route items → a sampled route.

    Items, in order (canvas pixels, y down):
      - ``[x, y]`` or ``{"x", "y", "depth"?, "scale"?, "speed"?}``: a point; points join by
        straight lines. ``depth`` pins the card's depth there (0..1, near = 1),
        ``scale`` multiplies the height, ``speed`` the pace (both glide to the next point that sets them).
      - ``{"outline": <name>, "from": [x, y], "to": [x, y], "via"?: [x, y]}``: along the
        outline of ``mask_of(name)`` between the points nearest from and to.
      - ``{"center": [x, y], "radius": r, "start_deg": a, "end_deg": b}``: an arc,
        degrees counter-clockwise on screen (0 = right, 90 = up).
    Consecutive pieces join with a straight line. Corners round off at *corner_px*.
    """
    pieces: List[dict] = []
    for k, it in enumerate(items):
        if isinstance(it, (list, tuple)):
            it = {"x": it[0], "y": it[1]}
        if not isinstance(it, dict):
            raise ValueError(f"route item {k} is neither [x, y] nor an object")
        if "outline" in it:
            if mask_of is None:
                raise ValueError("an outline item needs region masks")
            if "from" not in it or "to" not in it:
                raise ValueError(f"route item {k}: an outline needs from and to")
            p, n = _outline_path(mask_of(it["outline"]), it["from"], it["to"], it.get("via"))
            pieces.append({"xy": p, "out": n, "attrs": {}})
        elif "center" in it:
            cx, cy = it["center"]
            r = float(it["radius"])
            a0, a1 = np.radians(float(it.get("start_deg", 180))), np.radians(float(it.get("end_deg", 0)))
            n = max(8, int(abs(a1 - a0) * r))
            th = np.linspace(a0, a1, n)
            out = np.stack([np.cos(th), -np.sin(th)], 1)
            pieces.append({"xy": np.stack([cx + r * out[:, 0], cy + r * out[:, 1]], 1), "out": out, "attrs": {}})
        elif "x" in it and "y" in it:
            attrs = {key: float(it[key]) for key in ("depth", "scale", "speed") if it.get(key) is not None}
            pieces.append({"xy": np.array([[float(it["x"]), float(it["y"])]]), "out": None, "attrs": attrs})
        else:
            raise ValueError(f"route item {k}: expected x/y, outline or center/radius")
    if not pieces:
        raise ValueError("the route is empty")

    xy, out, line_end, anchors = [], [], [], []  # anchors: (sample index, attrs)

    def add(points, normals, is_end_at=()):
        start = sum(len(p) for p in xy)
        xy.append(points)
        out.append(normals if normals is not None else np.full((len(points), 2), np.nan))
        le = np.zeros(len(points), bool)
        for i in is_end_at:
            le[i] = True
        line_end.append(le)
        return start

    prev_end = None
    for pc in pieces:
        first = pc["xy"][0]
        if prev_end is not None and np.linalg.norm(first - prev_end) > 0.5:
            seg = _resample(np.stack([prev_end, first]), 1.0)[1:-1]
            if len(seg):
                add(seg, None)
        i = add(pc["xy"], pc["out"], (0, len(pc["xy"]) - 1) if pc["out"] is None else ())
        if pc["attrs"]:
            anchors.append((i, pc["attrs"]))
        prev_end = pc["xy"][-1]

    P = np.concatenate(xy)
    N = np.concatenate(out)
    LE = np.concatenate(line_end)
    # drop duplicate neighbours, then resample to 1 px keeping the per-sample data
    keep = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6])
    P, N, LE = P[keep], N[keep], LE[keep]
    remap = np.cumsum(keep) - 1
    anchors = [(int(remap[i]), a) for i, a in anchors]
    if len(P) < 2:
        raise ValueError("the route needs at least two distinct points")
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1] + 1e-9, 1.0)
    idx = np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(P) - 1)
    xy_r = np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)
    if corner_px > 0:
        xy_r = np.stack([gaussian_filter1d(xy_r[:, k], corner_px, mode="nearest") for k in (0, 1)], 1)
    out_r = N[idx]
    le_r = np.zeros(len(t), bool)
    for i in np.nonzero(LE)[0]:
        le_r[int(np.argmin(np.abs(t - s[i])))] = True

    def glide(key: str, default: float) -> np.ndarray:
        pts = [(s[i], a[key]) for i, a in anchors if key in a]
        if not pts:
            return np.full(len(t), default, np.float64)
        return np.interp(t, [p[0] for p in pts], [p[1] for p in pts])

    depth = np.full(len(t), np.nan)
    for i, a in anchors:
        if "depth" in a:
            depth[int(np.argmin(np.abs(t - s[i])))] = a["depth"]
    return Route(xy=xy_r, outward=out_r, scale=glide("scale", 1.0), speed=glide("speed", 1.0),
                 depth=depth, line_end=le_r, on_edge=~np.isnan(out_r[:, 0]))


def _up_vectors(route: Route, pose: str, sigma: float) -> np.ndarray:
    """The character's up per sample, as an angle (radians, screen coords), smoothed."""
    n = len(route)
    if pose == "upright":
        return np.full(n, -np.pi / 2)
    tang = np.gradient(route.xy, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    cand = np.stack([tang[:, 1], -tang[:, 0]], 1)  # one of the two normals
    up = np.empty_like(cand)
    prev = np.array([0.0, -1.0])
    for i in range(n):
        c = cand[i]
        ref = route.outward[i] if route.on_edge[i] else prev
        up[i] = c if c @ ref >= 0 else -c
        prev = up[i]
    ang = np.unwrap(np.arctan2(up[:, 1], up[:, 0]))
    return gaussian_filter1d(ang, sigma, mode="nearest") if sigma > 0 else ang


# ──────────────────────────────────────────────────────────────────────────────
# Occluders
# ──────────────────────────────────────────────────────────────────────────────

class Occluders:
    """Where the wall covers a card at a given depth, with the depth map's noise
    removed: only solid occluders (a step of more than *margin*, larger than
    *min_area* of the canvas) count."""

    def __init__(self, depth: np.ndarray, margin: float = DEFAULT_MARGIN, min_area: float = DEFAULT_MIN_AREA,
                 smooth_px: float = DEFAULT_SMOOTH_PX, feather_px: float = DEFAULT_FEATHER_PX):
        d = depth.astype(np.float32)
        d = cv2.medianBlur(d, 5)
        if smooth_px > 0:
            d = cv2.bilateralFilter(d, d=0, sigmaColor=max(margin * 0.75, 1e-3), sigmaSpace=smooth_px)
        self.depth = d
        self.margin = float(margin)
        self.min_px = max(1, int(min_area * d.size))
        self.feather = float(feather_px)
        self._cache: Dict[int, np.ndarray] = {}

    def _mask(self, q: int) -> np.ndarray:
        if q not in self._cache:
            occ = self.depth > q * _DEPTH_STEP + self.margin
            occ = cv2.morphologyEx(occ.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            occ = _drop_specks(occ, self.min_px)
            occ = ~_drop_specks(~occ, self.min_px)  # fill small holes too
            vis = 1.0 - occ.astype(np.float32)
            if self.feather > 0:
                vis = cv2.GaussianBlur(vis, (0, 0), self.feather)
            if len(self._cache) > 48:
                self._cache.pop(next(iter(self._cache)))
            self._cache[q] = (vis * 255 + 0.5).astype(np.uint8)
        return self._cache[q]

    def visibility(self, card_depth: float) -> np.ndarray:
        """float32 0..1 per pixel: 1 = the card shows, 0 = the wall covers it."""
        f = card_depth / _DEPTH_STEP
        q0 = int(np.floor(f))
        a = f - q0
        v0 = self._mask(q0).astype(np.float32)
        if a < 1e-3:
            return v0 / 255.0
        return ((1 - a) * v0 + a * self._mask(q0 + 1).astype(np.float32)) / 255.0

    def sample(self, x: float, y: float, r: int = 3) -> float:
        h, w = self.depth.shape
        xi, yi = int(round(x)), int(round(y))
        win = self.depth[max(0, yi - r): min(h, yi + r + 1), max(0, xi - r): min(w, xi + r + 1)]
        return float(np.median(win)) if win.size else float("nan")


def _card_depths(route: Route, occ: Occluders, up_ang: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """The card's depth per sample: pinned values, else the surface under the feet
    (every sample on an edge, only the ends of a line), interpolated, smoothed."""
    w, h = size
    n = len(route)
    raw = route.depth.copy()
    inside = (route.xy[:, 0] >= 0) & (route.xy[:, 0] < w) & (route.xy[:, 1] >= 0) & (route.xy[:, 1] < h)
    if not inside.any():
        raise ValueError("the route never enters the canvas")
    in_idx = np.nonzero(inside)[0]
    probe = route.line_end | route.on_edge
    for i in np.nonzero(probe & np.isnan(raw))[0]:
        j = i if inside[i] else int(in_idx[np.argmin(np.abs(in_idx - i))])  # off-canvas: the nearest sample inside
        x, y = route.xy[j]
        ux, uy = np.cos(up_ang[j]), np.sin(up_ang[j])
        raw[i] = occ.sample(x - 4 * ux, y - 4 * uy)  # just under the feet: what it stands on
    known = np.nonzero(~np.isnan(raw))[0]
    if not len(known):
        raise ValueError("no depth along the route")
    d = np.interp(np.arange(n), known, raw[known])
    pinned = ~np.isnan(route.depth)
    sm = gaussian_filter1d(d, 12.0, mode="nearest")
    sm[pinned] = route.depth[pinned]
    return sm


# ──────────────────────────────────────────────────────────────────────────────
# Render
# ──────────────────────────────────────────────────────────────────────────────

def walk_frames(frames: List[np.ndarray], route: Route, depth: np.ndarray, *, height: float,
                speed: float = DEFAULT_SPEED, pose: str = "upright", fps: float = 25.0,
                margin: float = DEFAULT_MARGIN, min_area: float = DEFAULT_MIN_AREA,
                smooth_px: float = DEFAULT_SMOOTH_PX, hidden_rush: float = DEFAULT_HIDDEN_RUSH,
                fade_in: float = 0.5, fade_out: float = 0.5, max_seconds: float = 600.0,
                stats: Optional[dict] = None) -> Iterator[np.ndarray]:
    """Yield RGB uint8 canvas frames of the character walking *route* (black elsewhere).
    *stats* (a dict) fills with a per-frame track: t, x, y, visible share."""
    if pose not in ("upright", "cling"):
        raise ValueError(f"pose must be upright or cling, not {pose!r}")
    if speed <= 0 or height <= 0 or fps <= 0:
        raise ValueError("speed, height and fps must be positive")
    h, w = depth.shape
    occ = Occluders(depth, margin=margin, min_area=min_area, smooth_px=smooth_px)
    sh, sw = frames[0].shape[:2]
    up_ang = _up_vectors(route, pose, sigma=max(4.0, 0.15 * height))
    dcard = _card_depths(route, occ, up_ang, (w, h))
    L = len(route) - 1
    tang_x = np.gradient(route.xy[:, 0])
    stride = CYCLE_PER_HEIGHT * height / max(1, len(frames))
    track: List[dict] = []
    dist, f, end_t, facing = 0.0, 0, None, 1
    while True:
        t = f / fps
        if dist >= L and end_t is None:
            end_t = t
        if end_t is not None and (t - end_t > fade_out or fade_out <= 0):
            break
        if t > max_seconds:
            raise ValueError(f"the walk would take over {max_seconds:.0f} s: raise speed or shorten the route")
        d = min(dist, L)
        i0 = int(d)
        a = d - i0
        i1 = min(i0 + 1, L)
        x, y = (1 - a) * route.xy[i0] + a * route.xy[i1]
        ang = (1 - a) * up_ang[i0] + a * up_ang[i1]
        dc = (1 - a) * dcard[i0] + a * dcard[i1]
        s = height * ((1 - a) * route.scale[i0] + a * route.scale[i1]) / sh
        upv = np.array([np.cos(ang), np.sin(ang)])
        fwd_r = np.array([-upv[1], upv[0]])  # forward when facing right on the sheet
        if pose == "upright":
            if tang_x[i0] > 0.3:
                facing = 1
            elif tang_x[i0] < -0.3:
                facing = -1
        else:
            tv = route.xy[i1] - route.xy[max(i1 - 1, 0)] if i1 > 0 else route.xy[1] - route.xy[0]
            facing = 1 if tv @ fwd_r >= 0 else -1
        if len(frames) > 1:
            spr = frames[int(d / stride) % len(frames)]
            bob = 0.0
        else:  # one figure: a cardboard bob instead of a cycle
            spr = frames[0]
            ph = np.pi * d / (stride * 0.5) if stride else 0.0
            bob = abs(np.sin(ph)) * 0.04 * height
            tilt = np.radians(3.0) * np.sin(ph)
            c, si = np.cos(tilt), np.sin(tilt)
            upv = np.array([c * upv[0] - si * upv[1], si * upv[0] + c * upv[1]])
            fwd_r = np.array([-upv[1], upv[0]])
        fwd = fwd_r * facing
        A = np.zeros((2, 3))
        A[:, 0] = fwd * s
        A[:, 1] = -upv * s
        A[:, 2] = np.array([x, y]) + upv * bob - A[:, 0] * (sw / 2) - A[:, 1] * sh
        warped = cv2.warpAffine(spr, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rgb, alpha = warped[..., :3], warped[..., 3]
        vis = occ.visibility(dc)
        fade = min(1.0, t / fade_in) if fade_in > 0 else 1.0
        if end_t is not None and fade_out > 0:
            fade *= max(0.0, 1 - (t - end_t) / fade_out)
        cover = alpha * vis
        total = float(alpha.sum())
        share = float(cover.sum()) / total if total > 50 else None  # None: off the canvas
        yield (np.clip(rgb * (cover * fade)[..., None], 0, 1) * 255 + 0.5).astype(np.uint8)
        track.append({"t": round(t, 3), "x": round(float(x), 1), "y": round(float(y), 1),
                      "visible": None if share is None else round(share, 3), "depth": round(float(dc), 4)})
        hidden = share is not None and share < 0.002
        dist += speed * float((1 - a) * route.speed[i0] + a * route.speed[i1]) * (hidden_rush if hidden else 1.0) / fps
        f += 1
    if stats is not None:
        stats["track"] = track


def summarize(track: List[dict], every: float = 1.0) -> dict:
    """A track → what an agent needs to pick moments: a timeline (one entry per
    *every* seconds; visible null = off the canvas) and the stretches [t0, t1] where
    the character is on the canvas but hidden."""
    timeline, nxt = [], 0.0
    for e in track:
        if e["t"] + 1e-9 >= nxt:
            timeline.append({k: e[k] for k in ("t", "x", "y", "visible")})
            nxt += every
    hidden, start = [], None
    for e in track:
        gone = e["visible"] is not None and e["visible"] < 0.05
        if gone and start is None:
            start = e["t"]
        elif not gone and start is not None:
            hidden.append([start, e["t"]])
            start = None
    if start is not None:
        hidden.append([start, track[-1]["t"]])
    return {"timeline": timeline, "hidden": hidden}


def render_walk(sheet: Union[PathLike, np.ndarray], route_items: Sequence, depth: np.ndarray, out: PathLike, *,
                frames: Optional[int] = None, faces: str = "right", height: Optional[float] = None,
                mask_of: Optional[Callable[[str], np.ndarray]] = None, codec: str = "libx264", fps: float = 25.0,
                **kw) -> dict:
    """Sheet + route + depth map → an mp4 of projector light (black + the character).

    *kw* goes to `walk_frames` (speed, pose, margin, min_area, smooth_px,
    hidden_rush, fade_in, fade_out). Returns {path, frames, seconds, fps, size,
    sprite_frames, route_px, timeline, hidden}."""
    from .utils import VideoWriter

    sprite = cut_sheet(sheet, frames, faces)
    h, w = depth.shape
    height = float(height or round(h * DEFAULT_HEIGHT_FRAC))
    route = build_route(route_items, mask_of)
    stats: dict = {}
    n = 0
    with VideoWriter(out, w, h, fps, crf=14, codec=codec) as vw:
        for frame in walk_frames(sprite, route, depth, height=height, fps=fps, stats=stats, **kw):
            vw.write(frame)
            n += 1
    return {"path": str(out), "frames": n, "seconds": round(n / fps, 2), "fps": fps, "size": [w - w % 2, h - h % 2],
            "sprite_frames": len(sprite), "route_px": len(route), "height": height,
            **summarize(stats["track"])}


def read_depth(path: PathLike, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """A depth PNG (16-bit or 8-bit, near = bright) as float32 0..1, at *size* (w, h)."""
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise ValueError(f"could not read {path} as a depth map")
    if d.ndim == 3:
        d = d[..., 0]
    d = d.astype(np.float32) / (65535.0 if d.dtype == np.uint16 else 255.0)
    if size and (d.shape[1], d.shape[0]) != tuple(size):
        d = cv2.resize(d, tuple(size), interpolation=cv2.INTER_LINEAR)
    return d


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _cli() -> None:
    ap = argparse.ArgumentParser(description="Walk a sprite-sheet character across a pack's surface, using its depth map.")
    ap.add_argument("sheet", help="walk-cycle sheet: figures side by side on black (or transparent)")
    ap.add_argument("--pack", required=True, help="pack folder (pack.json + depth.png + masks/)")
    ap.add_argument("--route", required=True, help="JSON list of route items (see build_route)")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--faces", choices=["right", "left"], default="right")
    ap.add_argument("--pose", choices=["upright", "cling"], default="upright")
    ap.add_argument("--height", type=float)
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    ap.add_argument("--codec", default="libx264")
    a = ap.parse_args()
    pack = Path(a.pack)
    manifest = json.loads((pack / "pack.json").read_text())
    size = tuple(manifest["projector_resolution"])
    masks = {r["id"]: pack / r["mask"] for r in manifest.get("regions", [])}

    def mask_of(name: str) -> np.ndarray:
        m = cv2.imread(str(masks[name]), cv2.IMREAD_GRAYSCALE)
        return cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) >= 128

    r = render_walk(a.sheet, json.loads(a.route), read_depth(pack / "depth.png", size), a.out, frames=a.frames,
                    faces=a.faces, height=a.height, mask_of=mask_of, codec=a.codec, pose=a.pose, speed=a.speed,
                    margin=a.margin)
    print(json.dumps({k: v for k, v in r.items() if k != "timeline"}))


if __name__ == "__main__":
    _cli()
