"""
Estimate how far a photo is rolled off level, from its straight lines.

A building shot head-on is full of lines that are horizontal in the world
(gutters, string courses, window rows, the roof ridge). Camera roll tilts
them all by the same angle, so the strongest cluster of near-horizontal line
segments gives the correction. Clutter in front (chairs, gravel, plants)
throws short segments at random angles; weighting by length and taking the
mode of the angle distribution, not the mean, keeps them out.

Near-vertical lines tilt with roll the same way, but a camera tilted up makes
them converge (keystone), and an off-centre framing shifts their peak, so they
only join in when the horizontals are too few or too scattered to decide.

Accuracy on real photos is a few tenths of a degree (a facade has several
line families that disagree that much); the operator's eye has the last word.

The result is the angle to rotate the photo counter-clockwise (degrees, the
`cv2.getRotationMatrix2D` sign) to level it. It is a suggestion: the show-setup
wizard pre-fills its tilt slider with it and the operator judges by eye.
Organic surfaces (rock, trees) have no reliable lines; `confidence` says so.

Example usage:
    python -m wzrd.level photo.jpg
    python -m wzrd.level photo.jpg -o levelled.jpg
"""

from pathlib import Path
from typing import Union

import cv2
import numpy as np

from .utils import load_upright

# Long side the photo is analysed at: enough for the lines, quick on any photo.
ANALYSIS_SIZE = 1600
# Segments shorter than this fraction of the long side don't vote.
MIN_SEGMENT = 0.025
# Only lines within this many degrees of horizontal / vertical vote.
MAX_TILT = 10.0
# Width (degrees) of the kernel the length-weighted votes are smoothed with.
BANDWIDTH = 0.15
# Total voting length, in long sides, below which there is no estimate.
MIN_EVIDENCE = 2.0
# Share of the votes that must agree with the peak for an estimate.
MIN_AGREEMENT = 0.1
# Votes within this many degrees of the peak count as agreeing with it.
AGREE = 0.4


def _segments(gray: np.ndarray) -> np.ndarray:
    """Line segments (x1, y1, x2, y2), LSD with a Hough fallback."""
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines = lsd.detect(gray)[0]
    except (cv2.error, AttributeError):
        lines = None
    if lines is None:
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, 80, minLineLength=40, maxLineGap=5)
    return np.zeros((0, 4), np.float32) if lines is None else lines.reshape(-1, 4)


def _peak(angles: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """(angle at the densest cluster, share of the weight agreeing with it)."""
    if len(angles) == 0 or weights.sum() <= 0:
        return 0.0, 0.0
    grid = np.arange(-MAX_TILT, MAX_TILT + 1e-9, 0.01)
    dens = (weights[None, :] * np.exp(-0.5 * ((grid[:, None] - angles[None, :]) / BANDWIDTH) ** 2)).sum(1)
    mode = grid[int(np.argmax(dens))]
    near = np.abs(angles - mode) < AGREE
    refined = float((angles[near] * weights[near]).sum() / weights[near].sum())
    return refined, float(weights[near].sum() / weights.sum())


def estimate_tilt(image: Union[str, Path, np.ndarray]) -> dict:
    """How far to rotate `image` counter-clockwise to level it.

    Returns:
        angle       — degrees, counter-clockwise positive (0 when nothing usable)
        confidence  — 0..1: share of the line evidence that agrees with `angle`
                      (0 = no estimate; below ~0.25 treat it as a weak hint)
        lines       — how many segments voted
    """
    if isinstance(image, np.ndarray):
        arr = image
    else:
        arr = np.asarray(load_upright(image).convert("RGB"))[:, :, ::-1]
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
    h, w = gray.shape
    scale = ANALYSIS_SIZE / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    long_side = max(gray.shape)

    seg = _segments(gray)
    dx, dy = seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]
    length = np.hypot(dx, dy)
    keep = length >= MIN_SEGMENT * long_side
    dx, dy, length = dx[keep], dy[keep], length[keep]
    # Image y points down: a line whose right end sits lower has a positive
    # atan2, and needs a counter-clockwise (positive) rotation to level.
    ang = np.degrees(np.arctan2(dy, dx))
    ang = (ang + 90) % 180 - 90  # direction-free: -90..90

    hor = np.abs(ang) < MAX_TILT
    # A vertical line leaning right at the top is rolled the same way as a
    # horizontal sloping down to the right: both vote for the same angle.
    vang = np.where(ang > 0, ang - 90, ang + 90)
    ver = np.abs(vang) < MAX_TILT

    # Horizontals decide when there are plenty and they agree: a facade's
    # verticals are skewed by keystone (the chateau test photo: horizontals
    # 1.1°, verticals -0.95°). Otherwise (crenellations, mud walls, few long
    # straight edges) both kinds vote together.
    angle, conf = _peak(ang[hor], length[hor])
    n = int(hor.sum())
    if length[hor].sum() / long_side < 3 or conf < 0.25:
        votes = np.concatenate([ang[hor], vang[ver]])
        weights = np.concatenate([length[hor], length[ver]])
        angle, conf = _peak(votes, weights)
        n = len(votes)
        if weights.sum() / long_side < MIN_EVIDENCE or conf < MIN_AGREEMENT:
            angle, conf = 0.0, 0.0
    return {"angle": round(angle, 3), "confidence": round(conf, 3), "lines": n}


def level_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate counter-clockwise by `angle` and crop the largest same-shape
    rectangle with no empty corners."""
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rot = cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_LANCZOS4)
    t = np.radians(abs(angle))
    s = min(w / (w * np.cos(t) + h * np.sin(t)), h / (w * np.sin(t) + h * np.cos(t)))
    cw, ch = int(w * s), int(h * s)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return rot[y0:y0 + ch, x0:x0 + cw]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Estimate a photo's roll from its straight lines (and optionally level it).")
    p.add_argument("image")
    p.add_argument("-o", "--output", help="Write the levelled, cropped photo here")
    p.add_argument("--angle", type=float, help="Use this angle instead of estimating one")
    a = p.parse_args()
    res = estimate_tilt(a.image)
    print(res)
    if a.output:
        arr = np.asarray(load_upright(a.image).convert("RGB"))[:, :, ::-1]
        out = level_image(arr, a.angle if a.angle is not None else res["angle"])
        cv2.imwrite(a.output, out, [cv2.IMWRITE_JPEG_QUALITY, 97])
        print(f"→ {a.output}")
