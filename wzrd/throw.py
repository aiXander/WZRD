"""
Find the projector's throw in a photo: the quad of light the projector casts
while it shows full white, photographed from (near) the projector's position.

Seen from near the projector, the throw's outline is a four-sided shape even on
a bumpy facade (all its rays leave one point), so the finder fits four straight
sides, not a rectangle, and a side may run past the photo's edge.

`find_throw` (the only entry point):

1. **Light maps**: candidate pictures of "where the projector's light is", each
   scaled 0-1 by percentiles (so one lamp can't set the scale): the lit photo's
   closeness to the throw's colour, its brightness, and, with an ambient photo
   (same view, projector off), the log-ratio lit / ambient after lining the two
   up. The ratio ignores exposure and the wall's own colour, and leaves only light
   that changed.
2. **Point lights** (moon, street lamps, lit windows, sun glints): small,
   clipped, isolated hot spots and their bloom are cut out of every map. A
   light that is on in only one photo of a pair is exactly such a spot.
3. **Blob**: Otsu threshold, close (fills dark windows), open (cuts the thin
   bridge to a lamp next to the throw), keep the largest piece. A seed quad
   from the operator limits the search to around it.
4. **Sides**: one straight line per side, fitted with RANSAC to the blob's
   outline, so a lamp's bulge or a void in the facade is outvoted. Outline that
   lies on the photo's border is the frame, not the light's edge, and is
   ignored; corners come from intersecting neighbours, so a corner off the
   photo is extrapolated.
5. **Refine**: at high resolution, find the light's edge along each side's
   normal (the steepest bright-to-dark step), refit the side, re-intersect.
6. **Score**: per-side edge support, contrast inside vs outside, how well the
   blob fills the quad. The best candidate wins; warnings say what's doubtful
   in the operator's words.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

WORK_SIZE = 800          # long side of the detection image (px)
REFINE_SIZE = 4096       # long side the edges are refined at (px)
SIDE_NAMES = ("top", "right", "bottom", "left")
CORNER_NAMES = ("top-left", "top-right", "bottom-right", "bottom-left")
LOW_CONFIDENCE = 0.4     # below this the finder says it's unsure
SUB = 7                  # parallel profiles averaged per edge sample


@dataclass
class Throw:
    """A found throw. `corners` are pixels of the input photo, TL TR BR BL, and
    may lie outside it (extrapolated)."""
    corners: np.ndarray
    confidence: float
    method: str
    side_support: List[float]
    warnings: List[str] = field(default_factory=list)
    off_photo_sides: List[str] = field(default_factory=list)
    off_photo_corners: List[str] = field(default_factory=list)
    ignored_lights: int = 0

    def as_dict(self, size: Tuple[int, int]) -> dict:
        w, h = size
        return {
            "corners": [[round(float(x) / w, 6), round(float(y) / h, 6)] for x, y in self.corners],
            "confidence": round(float(self.confidence), 3),
            "method": self.method,
            "side_support": {n: round(float(s), 3) for n, s in zip(SIDE_NAMES, self.side_support, strict=True)},
            "warnings": list(self.warnings),
            "off_photo_sides": list(self.off_photo_sides),
            "off_photo_corners": list(self.off_photo_corners),
            "ignored_lights": int(self.ignored_lights),
        }


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def order_quad(pts: np.ndarray) -> np.ndarray:
    """Any 4 points -> TL, TR, BR, BL. Sorts by angle around the centre, so a
    quad rolled by any angle keeps 4 distinct corners."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    # y points down, so increasing angle runs clockwise on screen: TL, TR, BR, BL.
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    ring = pts[np.argsort(ang)]
    start = int(np.argmin(ring.sum(axis=1)))
    return np.roll(ring, -start, axis=0).astype(np.float32)


def _line_through(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, float]:
    d = b - a
    n = np.array([-d[1], d[0]], dtype=np.float64)
    n /= max(np.linalg.norm(n), 1e-9)
    return n, float(n @ a)


def _intersect(l1, l2) -> Optional[np.ndarray]:
    (n1, c1), (n2, c2) = l1, l2
    A = np.array([n1, n2])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([c1, c2]))


def _quad_lines(q: np.ndarray) -> list:
    """Side i runs corner i -> i+1 (top, right, bottom, left); normals point out."""
    c = q.mean(axis=0)
    out = []
    for i in range(4):
        a, b = q[i].astype(np.float64), q[(i + 1) % 4].astype(np.float64)
        n, k = _line_through(a, b)
        if n @ ((a + b) / 2 - c) < 0:
            n, k = -n, -k
        out.append((n, k))
    return out


def _quad_from_lines(lines: list) -> Optional[np.ndarray]:
    pts = []
    for i in range(4):
        p = _intersect(lines[(i - 1) % 4], lines[i])  # corner i = left-of-it side ∩ side i
        if p is None:
            return None
        pts.append(p)
    return np.array(pts, dtype=np.float32)


def _sane(q: Optional[np.ndarray], w: int, h: int, min_area: float) -> bool:
    if q is None or not np.all(np.isfinite(q)):
        return False
    if np.any(q[:, 0] < -0.5 * w) or np.any(q[:, 0] > 1.5 * w) or np.any(q[:, 1] < -0.5 * h) or np.any(q[:, 1] > 1.5 * h):
        return False
    if not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.float32)):
        return False
    return cv2.contourArea(q.astype(np.float32)) >= min_area


def _ransac_line(pts: np.ndarray, thr: float, rng: np.random.Generator, iters: int = 150):
    """Robust line through pts -> (n, c, inlier mask) or None."""
    n_pts = len(pts)
    if n_pts < 2:
        return None
    # All candidate lines at once (same draws, in the same order, as one at a time).
    ij = np.array([rng.choice(n_pts, 2, replace=False) for _ in range(iters)])
    a, b = pts[ij[:, 0]], pts[ij[:, 1]]
    distinct = ~np.isclose(a, b).all(axis=1)  # np.allclose, per pair
    if not distinct.any():
        return None
    a, b = a[distinct], b[distinct]
    d = (b - a).astype(np.float64)
    n = np.stack([-d[:, 1], d[:, 0]], axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    c = np.einsum("ij,ij->i", n, a.astype(np.float64))
    inliers = np.abs(pts @ n.T - c) < thr                  # (n_pts, candidates)
    counts = inliers.sum(axis=0)
    k = int(np.argmax(counts))                             # first of the best, as the loop kept
    best, best_count = inliers[:, k], int(counts[k])
    if best_count < 2:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts[best].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    n = np.array([-vy, vx], dtype=np.float64)
    c = float(n @ np.array([x0, y0]))
    inl = np.abs(pts @ n - c) < thr
    return n, c, inl


# ---------------------------------------------------------------------------
# Light maps
# ---------------------------------------------------------------------------

def _resize_long(img: np.ndarray, long_side: int) -> Tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(long_side / max(h, w), 1.0)
    if s < 1.0:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return img, s


def _lum(bgr: np.ndarray) -> np.ndarray:
    """BT.709 luminance, 0-1."""
    f = bgr.astype(np.float32) / 255.0
    return 0.0722 * f[..., 0] + 0.7152 * f[..., 1] + 0.2126 * f[..., 2]


def _pct_norm(m: np.ndarray, lo: float = 1.0, hi: float = 99.0, valid: Optional[np.ndarray] = None) -> np.ndarray:
    vals = m[valid] if valid is not None else m
    if vals.size == 0:
        return np.zeros_like(m, dtype=np.float32)
    a, b = np.percentile(vals, [lo, hi])
    if b - a < 1e-6:
        return np.zeros_like(m, dtype=np.float32)
    return np.clip((m - a) / (b - a), 0, 1).astype(np.float32)


def _brightness_map(bgr: np.ndarray) -> np.ndarray:
    """Luminance, lifted for strongly saturated bright light (a coloured throw)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s, v = hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    sat = np.clip((s - 0.3) / 0.7, 0, 1) * v * v * 2.0
    return _pct_norm(np.maximum(_lum(bgr), np.clip(sat, 0, 1)), 1, 99.5)


def _colour_map(bgr: np.ndarray, weight: np.ndarray, ignore: np.ndarray) -> Optional[np.ndarray]:
    """Closeness to the throw's colour (read from the brightest half of the
    photo), times brightness: tells a coloured or tinted throw from ambient."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sel = (weight > np.percentile(weight, 50)) & ~ignore
    if not np.any(sel):
        return None
    wts = weight[sel].astype(np.float64) + 1e-6
    rad = h[sel] * np.pi / 90.0
    th = (np.arctan2((np.sin(rad) * wts).sum(), (np.cos(rad) * wts).sum()) * 90.0 / np.pi) % 180
    ts = float((s[sel] * wts).sum() / wts.sum())
    tv = float((v[sel] * wts).sum() / wts.sum())
    hd = np.minimum(np.abs(h - th), 180 - np.abs(h - th)) / 90.0
    sd = np.abs(s - ts) / 255.0
    vd = np.abs(v - tv) / 255.0
    dist = 0.7 * vd + 0.3 * sd if ts < 50 else 0.5 * vd + 0.3 * hd + 0.2 * sd
    prox = np.exp(-3.5 * dist) * (0.23 + 0.77 * v / 255.0)
    return _pct_norm(prox, 1, 99.5)


def point_light_mask(lum: np.ndarray, max_fraction: float = 0.02) -> Tuple[np.ndarray, int]:
    """Small, clipped, isolated hot spots (moon, lamps, glints) + their bloom.

    A spot counts when it is near the photo's clipping level, covers less than
    `max_fraction` of the photo, and the ring around it (beyond its bloom) is
    much darker than it: a piece of the throw between two dark windows has lit
    throw around it and is kept.
    """
    h, w = lum.shape
    top = float(np.percentile(lum, 99.95))
    if top < 0.35:
        return np.zeros_like(lum, dtype=bool), 0
    hot = (lum >= 0.94 * top).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(hot, connectivity=8)
    out = np.zeros((h, w), np.uint8)
    count = 0
    max_area = max_fraction * h * w
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:300] + 1
    for k in order:
        area = stats[k, cv2.CC_STAT_AREA]
        if area > max_area:
            continue
        bw, bh = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        r = 0.5 * max(bw, bh)
        cx, cy = cents[k]
        bloom = 2.0 * r + 3
        # Isolation: mean brightness in a ring just outside the bloom.
        r_in, r_out = bloom, bloom + max(3.0, r)
        x0, x1 = int(max(0, cx - r_out)), int(min(w, cx + r_out + 1))
        y0, y1 = int(max(0, cy - r_out)), int(min(h, cy + r_out + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - cx, yy - cy)
        ring = (d >= r_in) & (d < r_out)
        if not np.any(ring):
            continue
        if float(np.median(lum[y0:y1, x0:x1][ring])) > 0.55 * top:
            continue
        cv2.circle(out, (int(round(cx)), int(round(cy))), int(np.ceil(bloom)), 1, -1)
        count += 1
    return out.astype(bool), count


def _log_ratio(lit: np.ndarray, amb_aligned: np.ndarray, cover: np.ndarray, sigma: float) -> np.ndarray:
    lit_l = cv2.GaussianBlur(_lum(lit), (0, 0), sigma)
    amb_l = cv2.GaussianBlur(_lum(amb_aligned), (0, 0), sigma)
    d = np.log(lit_l + 0.02) - np.log(amb_l + 0.02)
    m = _pct_norm(d, 2, 98, valid=cover)
    m[~cover] = float(np.median(m[cover]))  # neutral: "no evidence", not "dark"
    return m


def _ambient_map(lit_w: np.ndarray, ambient: np.ndarray):
    """Log-ratio lit / ambient at the work size -> (map, None, H) with H the
    homography ambient pixels -> lit work pixels, or (None, why, None).

    Global exposure is a constant offset in log space, so percentile scaling
    removes it; so does the wall's albedo (it scales both photos). What stays
    bright is light the lit photo has and the ambient one hasn't. Areas the
    ambient photo doesn't cover get the median: no evidence either way.
    """
    from .align import align_images

    amb_w, sa = _resize_long(ambient, WORK_SIZE)
    if amb_w.shape == lit_w.shape and float(np.mean(cv2.absdiff(amb_w, lit_w))) < 2.0:
        return None, "same", None
    try:
        warped, res = align_images(amb_w, lit_w, use_ecc_refinement=True)
    except Exception:
        return None, "align", None
    ok = (res.method == "feature") or (res.confidence >= 0.8)
    if not ok:
        return None, "align", None
    hh, ww = lit_w.shape[:2]
    cover = cv2.warpPerspective(np.ones(amb_w.shape[:2], np.uint8), res.homography, (ww, hh),
                                flags=cv2.INTER_NEAREST) > 0
    cover = cv2.erode(cover.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if cover.mean() < 0.3:
        return None, "align", None
    H = res.homography @ np.diag([sa, sa, 1.0])
    return _log_ratio(lit_w, warped, cover, 1.5), None, H


# ---------------------------------------------------------------------------
# Blob -> sides -> refine -> score
# ---------------------------------------------------------------------------

def _disk(diameter: float) -> np.ndarray:
    d = max(3, int(diameter) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def _blob(m: np.ndarray, min_area: float, region: Optional[np.ndarray]):
    h, w = m.shape
    short = min(h, w)
    sm = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.004 * max(h, w)))
    u8 = (sm * 255).astype(np.uint8)
    vals = u8[region] if region is not None else u8.ravel()
    if vals.size < 16 or int(vals.max()) - int(vals.min()) < 8:
        return None
    thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = (u8 > thr).astype(np.uint8)
    if region is not None:
        binary &= region.astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _disk(0.025 * short))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _disk(0.02 * short))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < min_area:
        return None
    comp = (labels == k).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, [outline], -1, 1, -1)
    return filled.astype(bool), outline.reshape(-1, 2).astype(np.float64)


def _init_quad(outline: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(outline.astype(np.float32))
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.15, 29):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_quad(approx.reshape(4, 2))
        if len(approx) < 4:
            break
    return order_quad(cv2.boxPoints(cv2.minAreaRect(hull)))


def _near_border(n: np.ndarray, c: float, w: int, h: int, tol: float) -> bool:
    """Is the line (n, c) one of the photo's own edges?"""
    for bn, bc in (((0.0, 1.0), 0.0), ((1.0, 0.0), w - 1.0), ((0.0, 1.0), h - 1.0), ((1.0, 0.0), 0.0)):
        bn = np.array(bn)
        if abs(abs(n @ bn) - 1) < 0.02 and abs(abs(c) - bc) < tol:
            return True
    return False


def _fit_sides(outline: np.ndarray, q0: np.ndarray, w: int, h: int, min_area: float,
               rng: np.random.Generator, iters: int = 3):
    """Straight sides through the blob outline, starting from quad q0.
    Returns (quad, off-photo side flags)."""
    diag = float(np.hypot(w, h))
    on_border = (outline[:, 0] <= 1) | (outline[:, 0] >= w - 2) | (outline[:, 1] <= 1) | (outline[:, 1] >= h - 2)
    pts = outline[~on_border]
    q = q0.astype(np.float64)
    off = [False] * 4
    for it in range(iters):
        lines = _quad_lines(q)
        # Each outline point belongs to the side it is nearest to.
        d = np.empty((len(pts), 4))
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            ab = b - a
            t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
            d[:, i] = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
        owner = np.argmin(d, axis=1)
        tol = (0.08 if it == 0 else 0.03) * diag
        thr = max(1.5, 0.006 * diag)
        new = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            side_len = float(np.linalg.norm(b - a))
            sel = pts[(owner == i) & (d[:, i] < tol)]
            fit = _ransac_line(sel, thr, rng) if len(sel) >= 12 else None
            ok = False
            if fit is not None:
                n, c, inl = fit
                tang = np.array([n[1], -n[0]])
                proj = sel[inl] @ tang
                ok = inl.sum() >= 12 and (proj.max() - proj.min()) >= 0.2 * side_len
            if ok:
                mid = (a + b) / 2
                if n @ (mid - q.mean(axis=0)) < 0:
                    n, c = -n, -c
                new.append((n, c))
                off[i] = False
            else:
                new.append(lines[i])
                off[i] = _near_border(lines[i][0], lines[i][1], w, h, 0.015 * diag)
        cand = _quad_from_lines(new)
        if not _sane(cand, w, h, 0.5 * min_area):
            break
        q = cand.astype(np.float64)
    return q.astype(np.float32), off


def _refine_edges(lum: np.ndarray, q: np.ndarray, band: float, drop_min: float,
                  rng: np.random.Generator, n_samples: int = 72):
    """Snap each side onto the steepest bright-to-dark step within `band` px of
    it, along its normal. The step itself is judged over a wider stretch, so a
    soft (out-of-focus, feathered) edge still counts.
    Returns (quad, per-side support 0-1, per-side refined flags)."""
    h, w = lum.shape
    diag = float(np.hypot(w, h))
    lines = _quad_lines(q.astype(np.float64))
    new_lines, support, refined = [], [], []
    context = max(band, 0.03 * diag)
    steps = int(min(321, 2 * context + 1))
    offs = np.linspace(-context, context, steps)
    step = offs[1] - offs[0]
    quarter = max(2, steps // 5)
    in_band = np.abs(offs[:-1] + 0.5 * step) <= band
    for i in range(4):
        a, b = q[i].astype(np.float64), q[(i + 1) % 4].astype(np.float64)
        n = lines[i][0]
        ts = np.linspace(0.06, 0.94, n_samples)
        centres = a + ts[:, None] * (b - a)
        # Each profile is the mean of SUB parallel profiles spread along the
        # side: surface texture varies along it, the light's edge doesn't.
        tang = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        spread = (ts[1] - ts[0]) * np.linalg.norm(b - a)
        subs = np.linspace(-0.5, 0.5, SUB) * spread
        coords = (centres[:, None, None, :] + subs[None, :, None, None] * tang
                  + offs[None, None, :, None] * n[None, None, None, :])
        mx = coords[..., 0].reshape(n_samples * SUB, steps).astype(np.float32)
        my = coords[..., 1].reshape(n_samples * SUB, steps).astype(np.float32)
        raw = cv2.remap(lum, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
        raw = raw.reshape(n_samples, SUB, steps)
        prof = np.where(np.all(raw >= 0, axis=1), raw.mean(axis=1), -1.0)
        inside = (centres[:, 0] >= 0) & (centres[:, 0] <= w - 1) & (centres[:, 1] >= 0) & (centres[:, 1] <= h - 1)
        n_in = int(inside.sum())  # support counts only the stretch of the side inside the photo
        valid = np.all(prof >= 0, axis=1)
        drop = prof[:, :quarter].mean(axis=1) - prof[:, -quarter:].mean(axis=1)
        valid &= drop >= drop_min
        g = prof[:, :-1] - prof[:, 1:]          # inside -> outside: a positive step is the edge
        g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigmaX=1.0, sigmaY=0.01)
        k = np.argmax(np.where(in_band[None, :], g, -np.inf), axis=1)
        rows = np.arange(n_samples)
        # The peak in the window must be a real part of the step, not the
        # flat foot of a stronger edge outside the window.
        valid &= g[rows, k] >= 0.3 * g.max(axis=1)
        valid &= g[rows, k] > 0
        # Sub-pixel: parabola through the peak and its neighbours.
        km = np.clip(k, 1, g.shape[1] - 2)
        y0, y1, y2 = g[rows, km - 1], g[rows, km], g[rows, km + 1]
        den = y0 - 2 * y1 + y2
        delta = np.divide(0.5 * (y0 - y2), den, out=np.zeros_like(den), where=np.abs(den) > 1e-9)
        delta = np.where(k == km, np.clip(delta, -0.5, 0.5), 0.0)
        pos = offs[k] + (0.5 + delta) * step
        edge = centres + pos[:, None] * n[None, :]
        pts = edge[valid]
        thr = max(1.0, 0.0015 * diag)
        fit = _ransac_line(pts, thr, rng) if len(pts) >= 8 else None
        if fit is None or n_in < 0.25 * n_samples:
            new_lines.append(lines[i])
            support.append(0.0)
            refined.append(False)
            continue
        nn, c, inl = fit
        sup = min(1.0, float(inl.sum()) / n_in)
        if sup < 0.2 or abs(nn @ n) < 0.9:
            new_lines.append(lines[i])
            support.append(sup if sup < 0.2 else 0.0)
            refined.append(False)
            continue
        if nn @ n < 0:
            nn, c = -nn, -c
        new_lines.append((nn, c))
        support.append(sup)
        refined.append(True)
    out = _quad_from_lines(new_lines)
    return (out if out is not None else q.astype(np.float32)), support, refined


def _poly_mask(q: np.ndarray, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
    return m.astype(bool)


def _contrast(m: np.ndarray, q: np.ndarray) -> Tuple[float, float, float]:
    """(median inside, median just outside, contrast) of map m around quad q."""
    h, w = m.shape
    short = min(h, w)
    poly = _poly_mask(q, (h, w)).astype(np.uint8)
    inner = cv2.erode(poly, _disk(0.03 * short)).astype(bool)
    ring = cv2.dilate(poly, _disk(0.08 * short)).astype(bool) & ~cv2.dilate(poly, _disk(0.02 * short)).astype(bool)
    if not inner.any():
        inner = poly.astype(bool)
    vin = float(np.median(m[inner])) if inner.any() else 0.0
    if ring.sum() < 50:
        rest = ~poly.astype(bool)
        vout = float(np.percentile(m[rest], 50)) if rest.sum() >= 50 else 0.0
    else:
        vout = float(np.median(m[ring]))
    return vin, vout, max(0.0, vin - vout)


def _sample_across(m: np.ndarray, pts: np.ndarray, n: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Per point: the mean of map m at pts + each offset along normal n (NaN when any falls off the map)."""
    c = pts[:, None, :] + offsets[None, :, None] * n[None, None, :]
    v = cv2.remap(m, c[..., 0].astype(np.float32), c[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
    return np.where(np.all(v >= 0, axis=1), v.mean(axis=1), np.nan)


def _side_steps(m: np.ndarray, q: np.ndarray, n_pts: int = 40) -> List[float]:
    """Per side: how much the light map drops from just inside it to just
    outside it (median over points along the side). A side parked on the
    wrong edge, in unlit wall, has no drop."""
    h, w = m.shape
    diag = float(np.hypot(w, h))
    ds = np.array([0.004, 0.008, 0.012]) * diag
    out = []
    for i, (n, _) in enumerate(_quad_lines(q.astype(np.float64))):
        a, b = q[i].astype(np.float64), q[(i + 1) % 4].astype(np.float64)
        ts = np.linspace(0.1, 0.9, n_pts)
        pts = a + ts[:, None] * (b - a)
        diff = _sample_across(m, pts, n, -ds) - _sample_across(m, pts, n, ds)
        out.append(float(np.nanmedian(diff)) if np.any(np.isfinite(diff)) else 0.0)
    return out


def _score(m: np.ndarray, blob: np.ndarray, q: np.ndarray, support: Sequence[float], off: Sequence[bool]) -> float:
    _, _, con = _contrast(m, q)
    poly = _poly_mask(q, m.shape)
    fill = float((blob & poly).sum()) / max(1, poly.sum())
    spill = float((blob & ~poly).sum()) / max(1, blob.sum())
    # A side off the photo has no edge to check: it counts as half-supported,
    # and a quad with most of its sides off the photo is a guess.
    # A side counts when it sits on a crisp straight edge (support) *and* the
    # light really drops across it in this candidate's map (step).
    steps = _side_steps(m, q)
    need = max(0.1, 0.5 * con)
    edge = float(np.mean([0.5 if o else sup * min(1.0, max(0.0, st) / need)
                          for sup, st, o in zip(support, steps, off, strict=True)]))
    n_off = sum(bool(o) for o in off)
    off_pen = 1.0 if n_off <= 1 else 0.5 ** (n_off - 1)
    # Crisp straight edges on all four sides are what a throw has and a bright
    # facade or sky doesn't, so they weigh most.
    return float(min(1.0, edge / 0.85) * np.sqrt(min(1.0, con / 0.4)) * min(1.0, fill / 0.7)
                 * (1.0 - min(1.0, spill)) * off_pen)


def _join(words: Sequence[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _grow(q: np.ndarray, frac: float, pad: float) -> np.ndarray:
    c = q.mean(axis=0)
    v = q - c
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return (c + v * (1 + frac) + v / np.maximum(norm, 1e-9) * pad).astype(np.float32)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def find_throw(
    lit: np.ndarray,
    ambient: Optional[np.ndarray] = None,
    seed: Optional[np.ndarray] = None,
    min_projection_fraction: float = 0.10,
    debug=None,
) -> Optional[Throw]:
    """Find the projector's throw in the BGR photo `lit`.

    ambient: optional BGR photo of the same view with the projector off (any
        exposure, a little off-axis is fine); it is lined up with `lit` and
        the change between them is one more candidate map.
    seed: optional rough quad (4 points in `lit` pixels, TL TR BR BL) from the
        operator; the search stays near it and starts from it. With a seed the
        result is never None: if nothing better is found the seed comes back
        with confidence 0 and a warning.
    Returns a Throw, or None when no throw-like light is found (no seed).
    """
    rng = np.random.default_rng(7)
    H, W = lit.shape[:2]
    lit_w, s = _resize_long(lit, WORK_SIZE)
    hw, ww = lit_w.shape[:2]
    lum_w = _lum(lit_w)
    lights, n_lights = point_light_mask(lum_w)
    brightness = _brightness_map(lit_w)
    maps = {"brightness": brightness}
    colour = _colour_map(lit_w, cv2.GaussianBlur(brightness, (0, 0), 0.02 * max(hw, ww)), lights)
    if colour is not None:
        maps["colour"] = colour
    notes: List[str] = []
    if ambient is not None:
        amb_map, why, amb_H = _ambient_map(lit_w, ambient)
        if amb_map is not None:
            maps["ambient"] = amb_map
        elif why == "align":
            notes.append("The ambient photo couldn't be lined up with the lit one, so the light was found "
                         "in the lit photo alone.")
    for m in maps.values():
        m[lights] = 0.0
    if debug is not None and getattr(debug, "enabled", False):
        debug.save("throw_point_lights", (lights * 255).astype(np.uint8))
        for k, m in maps.items():
            debug.save(f"throw_map_{k}", (m * 255).astype(np.uint8))

    # High-res luminance the edges are refined on.
    lit_r, r = _resize_long(lit, REFINE_SIZE)
    lum_r = cv2.GaussianBlur(_lum(lit_r), (0, 0), max(0.8, max(lit_r.shape[:2]) / 2500))
    lum_r = _pct_norm(lum_r, 0.5, 99.5)
    diag_r = float(np.hypot(*lum_r.shape))
    edge_img = {}
    if "ambient" in maps:
        # The ambient candidate snaps onto the ratio's edges: a building edge
        # next to the throw is in both photos and cancels out there.
        H_r = np.diag([r / s, r / s, 1.0]) @ amb_H
        size_r = (lit_r.shape[1], lit_r.shape[0])
        amb_r = cv2.warpPerspective(ambient, H_r, size_r, flags=cv2.INTER_AREA)
        cover_r = cv2.warpPerspective(np.ones(ambient.shape[:2], np.uint8), H_r, size_r, flags=cv2.INTER_NEAREST) > 0
        edge_img["ambient"] = _log_ratio(lit_r, amb_r, cover_r, max(0.8, max(size_r) / 2500))

    min_area = min_projection_fraction * hw * ww
    region = None
    seed_w = None
    if seed is not None:
        seed_w = order_quad(np.asarray(seed, np.float64) * s)
        region = _poly_mask(_grow(seed_w, 0.12, 0.02 * np.hypot(hw, ww)), (hw, ww))
        min_area = min(min_area, 0.3 * cv2.contourArea(seed_w))

    cands = []

    def finish(name: str, q_w: np.ndarray, off: List[bool], m: np.ndarray, blob: np.ndarray, band_frac: float):
        vin, vout, _ = _contrast(_pct_norm(lum_w), q_w)
        drop_min = max(0.03, 0.25 * (vin - vout))
        q_r = q_w * (r / s)
        support = [0.0] * 4
        img = edge_img.get(name.split("+")[0], lum_r)
        if img is not lum_r:
            vin, vout, _ = _contrast(m, q_w)
            drop_min = max(0.03, 0.25 * (vin - vout))
        for band in (band_frac * diag_r, 0.004 * diag_r):
            q_new, support, refined = _refine_edges(img, q_r, max(6.0, band), drop_min, rng)
            if _sane(q_new, lum_r.shape[1], lum_r.shape[0], 0.25 * min_area * (r / s) ** 2):
                q_r = q_new
        q_back = q_r * (s / r)
        sc = _score(m, blob, q_back, support, off)
        cands.append((sc, name, q_r / r, support, off))

    for name, m in maps.items():
        got = _blob(m, min_area, region)
        if got is None:
            continue
        blob, outline = got
        q0 = seed_w if seed_w is not None else _init_quad(outline)
        q1, off = _fit_sides(outline, q0, ww, hw, min_area, rng)
        finish(name, q1, off, m, blob, 0.012)

    if seed_w is not None:
        # The operator's quad itself, snapped straight onto nearby edges.
        off = [_near_border(*ln, ww, hw, 0.015 * np.hypot(hw, ww)) for ln in _quad_lines(seed_w.astype(np.float64))]
        for name, m in (("seed", brightness),) + ((("ambient", maps["ambient"]),) if "ambient" in maps else ()):
            finish(name, seed_w, off, m, _poly_mask(seed_w, (hw, ww)) & (m > 0.5), 0.04)

    if not cands:
        if seed is None:
            return None
        q = order_quad(np.asarray(seed, np.float64))
        return Throw(q, 0.0, "seed", [0.0] * 4,
                     ["Couldn't find the light's edge near your corners; they were kept as placed."],
                     ignored_lights=n_lights)

    # Light that changed between the photos is the most trustworthy evidence.
    best = max(cands, key=lambda c: c[0] + (0.05 if c[1] == "ambient" else 0.0))
    score, name, q, support, off = best
    q = q.astype(np.float32)
    if seed is not None and name != "seed":
        name = f"{name}+seed"

    warnings = list(notes)
    off_sides = [SIDE_NAMES[i] for i in range(4) if off[i]]
    off_corners = [CORNER_NAMES[i] for i in range(4)
                   if q[i, 0] < -1 or q[i, 0] > W or q[i, 1] < -1 or q[i, 1] > H]
    if off_sides:
        many = len(off_sides) > 1
        warnings.append(f"The light's {_join(off_sides)} edge{'s run' if many else ' runs'} off the photo, so the crop "
                        f"stops at the photo's edge there. Reshoot wider if you can.")
    elif off_corners:
        warnings.append(f"The light runs off the photo at the {_join(off_corners)} corner"
                        f"{'s' if len(off_corners) > 1 else ''}: worked out from its edges.")
    weak = [SIDE_NAMES[i] for i in range(4) if not off[i] and support[i] < 0.35]
    if weak and score >= LOW_CONFIDENCE:
        warnings.append(f"The {_join(weak)} edge{'s are' if len(weak) > 1 else ' is'} faint or broken, "
                        f"so {'they are' if len(weak) > 1 else 'it is'} an estimate: check "
                        f"{'them' if len(weak) > 1 else 'it'}.")
    if score < LOW_CONFIDENCE:
        warnings.insert(0, "Not sure this is the projector's light: check the corners, or drag them roughly "
                           "into place and use Snap to the light.")
    return Throw(q, float(np.clip(score, 0, 1)), name, [float(x) for x in support], warnings,
                 off_sides, off_corners, n_lights)
