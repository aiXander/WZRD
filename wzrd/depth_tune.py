"""
Depth tuning: the depth model's map of a crop -> the two maps a show plays with.

A show cares about relative depth *on* its surface, not distance from the lens. The
model's map (`wzrd.depth`, `<run>_depth.png`) spends its range on whatever is in
frame: a tree in front, the street behind, the wall's tilt across the picture. This
module refits it to the wall, from four dials the operator sets in show setup:

- **near / far** (the range): how far in front of / behind the wall still counts,
  measured from the wall's own plane, so a tilted wall is cut evenly. Nearer than
  *near* is foreground (a tree, a car): flattened into the wall behind it. Farther
  than *far* is background: no surface, like sky. ``None`` = no cut.
- **flatten** (0..1): how much of the wall's overall tilt is taken out of the depth
  map. 1 = depth relative to the wall (whole volumes: a bay proud, a wing back).
- **detail** (fraction of the canvas height): the size that splits relief from the
  rest. Shapes smaller than this are relief; larger ones stay in the depth map only.
- **smooth** (0..1): edge-preserving smoothing of the model's noise before the split.

Out come two 16-bit PNGs at the crop's size, beside the model's map:

- ``<run>_depth_tuned.png``: the show's depth map, the same contract as the model's
  (inverse depth, near = bright, the surface in [VALID_FLOOR, 1], 0 = no surface),
  over the kept range only.
- ``<run>_relief.png``: fine relief against a local smooth base, **signed**:
  ``value / 65535 * 2 - 1``, +1 proud of the wall (cornice, sill, lettering), -1
  recessed (window reveal, joint), 0 flat, off the surface or cut foreground.
  Normalised over the kept wall.

The dials live in ``<show>/depth_tuning.json`` (:func:`saved_dials`), so remaking the
maps reproduces them; a show without the file gets :data:`DEFAULTS`. The model's map
is never changed: re-tuning never needs the model again.

The whole pipeline is :class:`Tuner`, at any resolution (every length is a fraction
of the height): show setup's preview runs it on a small copy, :func:`apply` on the
full map, so the picture the operator dials is the one that gets written.

Usage:
    python -m wzrd.depth_tune projects/fey [--near 0.1 --far -0.05 --flatten 1 --detail 0.03 --smooth 0.3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from .depth import VALID_FLOOR
from .utils import write_text_atomic

PathLike = Union[str, Path]

#: The dials and what an untouched show gets.
DEFAULTS: dict = {"near": None, "far": None, "flatten": 1.0, "detail": 0.03, "smooth": 0.3}
#: (min, max) of the plain dials, for the UI and for clamping what a file says.
LIMITS = {"flatten": (0.0, 1.0), "detail": (0.005, 0.12), "smooth": (0.0, 1.0)}
TUNING_FILE = "depth_tuning.json"
TUNED_SUFFIX = "_depth_tuned.png"
RELIEF_SUFFIX = "_relief.png"
_ON_SURFACE = 0.004  # as wzrd.conditioning: below this the model saw no surface


def clean_dials(dials: Optional[dict]) -> dict:
    """*dials* over :data:`DEFAULTS`, unknown keys dropped, numbers clamped."""
    out = dict(DEFAULTS)
    for k, v in (dials or {}).items():
        if k in ("near", "far"):
            out[k] = None if v is None else float(v)
        elif k in LIMITS and v is not None:
            out[k] = float(np.clip(float(v), *LIMITS[k]))
    return out


def read_base(path: PathLike) -> np.ndarray:
    """The model's depth PNG as float32 0..1 (near = 1, 0 = no surface)."""
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(f"could not read depth map {path}")
    if d.ndim == 3:
        d = d[..., 0]
    return d.astype(np.float32) / (65535.0 if d.dtype == np.uint16 else 255.0)


def _nblur(x: np.ndarray, w: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian blur of *x* over the pixels weighted by *w* only: (value, weight).
    A wide blur runs on a smaller copy (its result has no detail to lose)."""
    h, wd = x.shape
    f = max(1, int(sigma / 3.0))
    small = (max(1, wd // f), max(1, h // f))
    num, den = x * w, w
    if f > 1:
        num = cv2.resize(num, small, interpolation=cv2.INTER_AREA)
        den = cv2.resize(den, small, interpolation=cv2.INTER_AREA)
    num = cv2.GaussianBlur(num, (0, 0), sigma / f)
    den = cv2.GaussianBlur(den, (0, 0), sigma / f)
    if f > 1:
        num = cv2.resize(num, (wd, h), interpolation=cv2.INTER_LINEAR)
        den = cv2.resize(den, (wd, h), interpolation=cv2.INTER_LINEAR)
    return num / np.maximum(den, 1e-6), den


class Tuner:
    """One model map, ready to be tuned again and again (the plane fit is done once)."""

    def __init__(self, base: np.ndarray, width: Optional[int] = None):
        """*base*: :func:`read_base`'s array. *width*: work on a copy this wide (a preview)."""
        valid = base > _ON_SURFACE
        if width and width < base.shape[1]:
            size = (width, max(1, round(base.shape[0] * width / base.shape[1])))
            w = cv2.resize(valid.astype(np.float32), size, interpolation=cv2.INTER_AREA)
            b = cv2.resize(base * valid, size, interpolation=cv2.INTER_AREA)
            base, valid = b / np.maximum(w, 1e-6), w > 0.5
        self.valid = valid
        self.h, self.w = base.shape
        # The wall's plane: a plane's inverse depth is affine in pixel coordinates,
        # so one trimmed least-squares fit over the surface finds the wall under
        # whatever else is in frame.
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32) / self.h
        step = max(1, int(np.sqrt(valid.sum() / 60000.0)))
        sub = np.zeros_like(valid)
        sub[::step, ::step] = True
        sub &= valid
        if sub.sum() < 16:
            raise ValueError("the depth map has no surface in it")
        A = np.stack([xx[sub], yy[sub], np.ones(int(sub.sum()), np.float32)], 1).astype(np.float64)
        v = base[sub].astype(np.float64)
        keep = np.ones(len(v), bool)
        coef, sigma = np.zeros(3), 1.0
        for _ in range(8):
            coef, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
            res = v - A @ coef
            sigma = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep])))) + 1e-9
            keep = np.abs(res) < 3.0 * sigma
        self.plane = (coef[0] * xx + coef[1] * yy + coef[2]).astype(np.float32)
        #: Offset from the wall's plane, in the model map's units (+ = in front of it).
        self.offset = np.where(valid, base - self.plane, 0.0).astype(np.float32)
        #: The wall's own spread around its plane (robust): the unit smoothing works in.
        self.sigma = sigma
        r = self.offset[valid]
        lo, hi = np.percentile(r, [0.1, 99.9])
        pad = 0.03 * max(float(hi - lo), 1e-6)
        #: The range slider's ends: all but a few stray pixels lie between them.
        self.domain = (float(lo - pad), float(hi + pad))

    def histogram(self, bins: int = 96) -> list[float]:
        """How much surface sits at each offset across :attr:`domain`, 0..1 (square-root
        scale: the wall's peak stands out, a tree's thin spread still shows)."""
        hist, _ = np.histogram(self.offset[self.valid], bins=bins, range=self.domain)
        hist = np.sqrt(hist.astype(np.float64))
        return [round(float(x), 3) for x in hist / max(float(hist.max()), 1e-9)]

    def maps(self, dials: Optional[dict] = None) -> dict:
        """The tuned maps: ``depth`` (float32 0..1, the PNG contract), ``relief``
        (float32 -1..1), and the bool masks ``near`` (foreground, flattened), ``far``
        (background, no surface) and ``kept`` (the wall the maps are normalised on)."""
        d = clean_dials(dials)
        h, valid, r = self.h, self.valid, self.offset
        if d["smooth"] > 0:
            r = cv2.bilateralFilter(r, 0, float(d["smooth"] * 1.5 * self.sigma), max(0.5, 0.004 * h))
        grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(0.003 * h)) + 1,) * 2)
        near = np.zeros_like(valid) if d["near"] is None else valid & (self.offset > d["near"])
        far = np.zeros_like(valid) if d["far"] is None else valid & (self.offset < d["far"])
        # A cut object's rim is half wall, half object: take it along.
        near = cv2.dilate(near.astype(np.uint8), grow) > 0
        near &= valid & ~far
        kept = valid & ~near & ~far
        surface = kept | near
        if not kept.any():
            z = np.zeros((self.h, self.w), np.float32)
            return {"depth": z, "relief": z.copy(), "near": near, "far": far, "kept": kept}
        # Foreground takes the wall around it: filled from the kept pixels, near first.
        filled, todo = np.where(kept, r, 0.0).astype(np.float32), near.copy()
        for frac in (0.01, 0.04, 0.16, 0.64):
            if not todo.any():
                break
            val, wt = _nblur(filled, (surface & ~todo).astype(np.float32), frac * h)
            got = todo & (wt > 0.02)
            filled[got] = val[got]
            todo &= ~got
        # Relief: what stands off a local smooth base. Strong narrow features are
        # clipped out of the base's input, so a cornice doesn't drag the base up
        # and leave a dark halo on either side.
        sw = surface.astype(np.float32)
        sig = max(1.0, d["detail"] * h)
        base, _ = _nblur(filled, sw, sig)
        for _ in range(2):
            res = filled - base
            c = 2.5 * 1.4826 * float(np.median(np.abs(res[kept]))) + 1e-9
            base, _ = _nblur(base + np.clip(res, -c, c), sw, sig)
        relief = np.where(kept, filled - base, 0.0)
        relief = np.clip(relief / max(float(np.percentile(np.abs(relief[kept]), 99)), 1e-9), -1.0, 1.0)
        # Depth: the kept range, the wall's tilt back in as far as `flatten` leaves it.
        tilt = self.plane - float(self.plane[surface].mean())
        m = filled + (1.0 - d["flatten"]) * tilt
        lo, hi = np.percentile(m[surface], [0.5, 99.5])
        depth = VALID_FLOOR + (1.0 - VALID_FLOOR) * np.clip((m - lo) / max(float(hi - lo), 1e-9), 0.0, 1.0)
        depth = np.where(surface, depth, 0.0)
        return {"depth": depth.astype(np.float32), "relief": relief.astype(np.float32),
                "near": near, "far": far, "kept": kept}


# ──────────────────────────────────────────────────────────────────────────────
# Pictures of the maps (show setup's preview, the `depth_relief` conditioning map)
# ──────────────────────────────────────────────────────────────────────────────

def shade_relief(relief: np.ndarray, on: np.ndarray) -> np.ndarray:
    """*relief* (-1..1) as a plaster cast lit from the upper left: uint8 grey, flat
    wall mid-grey, black where *on* is False. Slopes are in canvas heights, so the
    picture looks the same at any resolution."""
    h = relief.shape[0]
    soft = cv2.GaussianBlur(relief, (0, 0), max(0.6, 0.0012 * h))
    gy, gx = np.gradient(soft)
    k = 0.012 * h
    n = np.dstack([-gx * k, -gy * k, np.ones_like(soft)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    light = np.array([-0.62, -0.62, 0.48], np.float32)
    light /= np.linalg.norm(light)
    shade = np.clip((n @ light) / light[2] * 0.5, 0.0, 1.0)
    return np.where(on, shade * 255.0 + 0.5, 0.0).astype(np.uint8)


def picture_depth(maps: dict) -> np.ndarray:
    """The tuned depth as the operator reads it (BGR uint8): grey = depth, amber =
    foreground cut by `near` (flattened into the wall), blue = background cut by
    `far` (no surface), black = no surface in the model's map."""
    g = maps["depth"] * 255.0
    img = np.dstack([g, g, g])
    img[maps["near"]] = img[maps["near"]] * 0.35 + np.array([20, 120, 190], np.float32) * 0.65
    img[maps["far"]] = np.array([110, 50, 20], np.float32)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def picture_signed(maps: dict) -> np.ndarray:
    """The relief's sign (BGR uint8): orange = proud, blue = recessed, black = flat."""
    x = maps["relief"]
    pos, neg = np.clip(x, 0, 1), np.clip(-x, 0, 1)
    img = np.dstack([0.25 * pos + 1.0 * neg, 0.6 * pos + 0.55 * neg, 1.0 * pos + 0.15 * neg])
    img = img ** 0.7 * 255.0
    img[~maps["kept"]] = 28
    return img.astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────────
# A show's files
# ──────────────────────────────────────────────────────────────────────────────

def outputs_for(base: PathLike) -> dict:
    """Where a model map's tuned maps go: ``{depth, relief}`` beside it."""
    p = Path(base)
    stem = p.name[: -len("_depth.png")] if p.name.endswith("_depth.png") else p.stem
    return {"depth": p.with_name(stem + TUNED_SUFFIX), "relief": p.with_name(stem + RELIEF_SUFFIX)}


def is_tuned(path: PathLike) -> bool:
    """Is *path* a tuned map (never the input of another tuning)?"""
    return Path(path).name.endswith((TUNED_SUFFIX, RELIEF_SUFFIX))


def saved_dials(show_dir: PathLike, base: Optional[PathLike] = None) -> dict:
    """The show's dials (:data:`DEFAULTS` without a file). The range is measured on
    one model map, so for another *base* (a new crop) it starts open again."""
    try:
        doc = json.loads((Path(show_dir) / TUNING_FILE).read_text())
    except (OSError, ValueError):
        return dict(DEFAULTS)
    dials = clean_dials(doc.get("dials") if isinstance(doc, dict) else None)
    if base is not None and doc.get("base") != Path(base).name:
        dials["near"] = dials["far"] = None
    return dials


def apply(show_dir: PathLike, base: PathLike, dials: Optional[dict] = None) -> dict:
    """Tune *base* (the model's map) with *dials* (default: the show's saved ones)
    and write both maps beside it and the dials to the show. Returns ``{depth,
    relief, dials, near_cut, far_cut}`` (the cuts as shares of the frame)."""
    base = Path(base)
    if is_tuned(base):
        raise ValueError(f"{base.name} is a tuned map, not the depth model's")
    dials = saved_dials(show_dir, base) if dials is None else clean_dials(dials)
    maps = Tuner(read_base(base)).maps(dials)
    out = outputs_for(base)
    _write16(out["depth"], maps["depth"])
    _write16(out["relief"], maps["relief"] * 0.5 + 0.5)
    doc = {"version": 1, "base": base.name, "dials": dials}
    path = Path(show_dir) / TUNING_FILE
    write_text_atomic(path, json.dumps(doc, indent=2) + "\n", path.with_name(f".{TUNING_FILE}.tmp"))
    return {"depth": str(out["depth"]), "relief": str(out["relief"]), "dials": dials,
            "near_cut": round(float(maps["near"].mean()), 4), "far_cut": round(float(maps["far"].mean()), 4)}


def _write16(path: Path, unit: np.ndarray) -> None:
    tmp = path.with_name(f".{path.stem}.tmp.png")
    if not cv2.imwrite(str(tmp), np.round(np.clip(unit, 0.0, 1.0) * 65535.0).astype(np.uint16)):
        raise RuntimeError(f"could not write {path}")
    tmp.replace(path)


def show_base(show_dir: PathLike) -> Optional[Path]:
    """The model's map of the show's locked crop: the pinned ``depth_model`` asset,
    else (a show from before tuning) its ``depth`` asset."""
    try:
        assets = json.loads((Path(show_dir) / "assets.json").read_text())["assets"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    for name in ("depth_model", "depth"):
        raw = (assets.get(name) or {}).get("path")
        if not raw:
            continue
        p = Path(show_dir) / raw  # a relative pin is relative to the show
        if p.is_file() and not is_tuned(p):
            return p
        if p.name.endswith(TUNED_SUFFIX):  # the tuned map is pinned, its model map lost its pin
            sib = p.with_name(p.name[: -len(TUNED_SUFFIX)] + "_depth.png")
            if sib.is_file():
                return sib
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("show", help="a show folder (its locked crop's model map is tuned)")
    for k in ("near", "far", "flatten", "detail", "smooth"):
        ap.add_argument(f"--{k}", type=float, help="default: the show's saved value")
    a = ap.parse_args()
    base = show_base(a.show)
    if base is None:
        raise SystemExit(f"{a.show} has no depth map: lock in a crop in show setup first")
    dials = saved_dials(a.show, base)
    dials.update({k: getattr(a, k) for k in DEFAULTS if getattr(a, k) is not None})
    print(apply(a.show, base, dials))


if __name__ == "__main__":
    main()
