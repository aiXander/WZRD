"""
Projector-alignment maps: pictures made from a surface crop, projected back onto
the wall so the operator can line the projector up with the real facade, and the
looping video that cross-fades a chosen set of them.

Picked 2026-11-03 by simulating every candidate on two real facades through the
wall model, aligned and 3 / 6 / 24 px off: what changes clearly (and shows which
way) as soon as the projection is off. What each map is for:

    photo_boost        coarse: the building on the building, readable from far away
    rest               a calm, dim view of the facade
    sobel_hsv          edges coloured by direction
    lines_white        every edge, white on black
    lines_white_floor  every edge on a deep-indigo base light
    lines_white_grey   every edge on a dim grey wash (the real wall stays visible)
    lines_struct_grey  only long structural lines (cornices, frames) on grey
    negative           nulling: aligned, the facade goes flat; an offset embosses edges
    negative_rgb       nulling per colour channel: aligned, one neutral grey everywhere

Every map is BGR uint8 at the crop's own size. A projector only adds light, so
"black" is no light: the wall is invisible there at night.

Usage::

    python -m wzrd.align_aids surface_lit.png -o aid.mp4 --maps sobel_hsv negative_rgb
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple, Union

import cv2
import numpy as np

from .utils import VideoWriter, _apply_colormap, _normalize_to_full_range

INDIGO = (100, 30, 30)       # BGR base light under the indigo variants: dark, but it shows the wall
GREY_WASH = (70, 70, 70)     # BGR base light under the grey variants
HOLD_SECONDS = 3.0
FADE_SECONDS = 1.0
FPS = 12                     # the loop is mostly holds: 12 fps looks the same as 24 at half the size


def _gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _enhanced(bgr: np.ndarray) -> np.ndarray:
    """Greyscale with local contrast equalised (CLAHE): detail in shadows and highlights alike."""
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(_gray(bgr))


def _lift(img: np.ndarray, floor: Tuple[int, int, int]) -> np.ndarray:
    return np.maximum(img, np.array(floor, np.uint8).reshape(1, 1, 3))


def _wash(bgr: np.ndarray, colour: Tuple[int, int, int]) -> np.ndarray:
    return np.broadcast_to(np.array(colour, np.uint8), (*bgr.shape[:2], 3)).copy()


def _all_edges(bgr: np.ndarray) -> np.ndarray:
    """Every edge, ~2 px wide (a mask)."""
    e = cv2.Canny(cv2.GaussianBlur(_enhanced(bgr), (5, 5), 1.2), 40, 110)
    return cv2.dilate(e, np.ones((2, 2), np.uint8)) > 0


def _structural_edges(bgr: np.ndarray, min_len: int = 60) -> np.ndarray:
    """Only long edges (a mask, ~3 px): heavier blur, higher thresholds, fragments
    shorter than *min_len* px dropped, so brick joints and texture don't bury them."""
    e = cv2.Canny(cv2.GaussianBlur(_enhanced(bgr), (0, 0), 2.5), 50, 130)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(e, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]) >= min_len
    return cv2.dilate(keep[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def _nulling(lin: np.ndarray) -> np.ndarray:
    """Light inversely proportional to the wall's linear brightness, scaled so the
    darkest ~8 % of the wall gets full light: their product is one flat tone."""
    lin = cv2.GaussianBlur(lin, (0, 0), 1.0)
    floor = np.percentile(lin if lin.ndim == 2 else lin.mean(axis=2), 8)
    light = np.clip(floor / np.maximum(lin, 1e-3), 0, 1) ** (1 / 2.2)
    return (light * 255).astype(np.uint8)


# ---- the maps ---------------------------------------------------------------

def photo_boost(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def rest(bgr: np.ndarray) -> np.ndarray:
    dim = _normalize_to_full_range((_gray(bgr) * 0.3).astype(np.uint8))
    return _lift(_apply_colormap(dim, cv2.COLORMAP_BONE), INDIGO)


def sobel_hsv(bgr: np.ndarray) -> np.ndarray:
    b = cv2.GaussianBlur(_enhanced(bgr), (7, 7), 2.0)
    sx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    hsv = np.zeros((*b.shape, 3), np.uint8)
    hsv[..., 0] = ((np.arctan2(sy, sx) + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = _normalize_to_full_range(np.sqrt(sx ** 2 + sy ** 2))
    return _lift(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), INDIGO)


def lines_white(bgr: np.ndarray) -> np.ndarray:
    out = np.zeros_like(bgr)
    out[_all_edges(bgr)] = 255
    return out


def lines_white_floor(bgr: np.ndarray) -> np.ndarray:
    out = _wash(bgr, INDIGO)
    out[_all_edges(bgr)] = 255
    return out


def lines_white_grey(bgr: np.ndarray) -> np.ndarray:
    out = _wash(bgr, GREY_WASH)
    out[_all_edges(bgr)] = 255
    return out


def lines_struct_grey(bgr: np.ndarray) -> np.ndarray:
    out = _wash(bgr, GREY_WASH)
    out[_structural_edges(bgr)] = 255
    return out


def negative(bgr: np.ndarray) -> np.ndarray:
    g = _nulling((_gray(bgr).astype(np.float32) / 255) ** 2.2)
    return cv2.merge([g, g, g])


def negative_rgb(bgr: np.ndarray) -> np.ndarray:
    return _nulling((bgr.astype(np.float32) / 255) ** 2.2)


# id → (label, what it's for, the function). Order = the order they play in.
MAPS: Dict[str, Tuple[str, str, Callable[[np.ndarray], np.ndarray]]] = {
    "photo_boost": ("Photo, boosted", "The crop with its contrast pushed: coarse placement, readable from far away", photo_boost),
    "rest": ("Dim photo", "A calm, dim greyscale view of the facade", rest),
    "sobel_hsv": ("Edges by direction", "Edges coloured by the way they run, brighter where stronger", sobel_hsv),
    "lines_white": ("All edges, on black", "Every edge as a thin white line, no other light", lines_white),
    "lines_white_floor": ("All edges, on indigo", "Every edge in white over a deep-indigo base light", lines_white_floor),
    "lines_white_grey": ("All edges, on grey", "Every edge in white over a dim grey wash, so the real wall shows beside them", lines_white_grey),
    "lines_struct_grey": ("Structural lines", "Only long lines (cornices, frames, panel edges) in white over a dim grey wash", lines_struct_grey),
    "negative": ("Flatten, grey", "Light inverse to the wall's brightness: aligned the facade goes flat, an offset embosses every edge", negative),
    "negative_rgb": ("Flatten, colour", "Light inverse to the wall's colour: aligned one neutral grey everywhere, an offset shows bright and coloured slivers on the side it moved to", negative_rgb),
}
DEFAULT_MAPS = ("sobel_hsv", "negative_rgb", "lines_struct_grey", "lines_white_grey")


def catalog() -> List[dict]:
    """The maps for a picker: id, label, what, default (in play order)."""
    return [{"id": k, "label": v[0], "what": v[1], "default": k in DEFAULT_MAPS} for k, v in MAPS.items()]


def render_maps(bgr: np.ndarray, maps: Sequence[str] = DEFAULT_MAPS) -> List[np.ndarray]:
    """The chosen maps of a crop (BGR uint8), in play order. Unknown ids: ValueError."""
    unknown = [m for m in maps if m not in MAPS]
    if unknown:
        raise ValueError(f"unknown alignment map(s) {unknown}; known: {list(MAPS)}")
    if not maps:
        raise ValueError("pick at least one alignment map")
    return [MAPS[m][2](bgr) for m in MAPS if m in set(maps)]


def write_loop(frames: Sequence[np.ndarray], path: Union[str, Path], fps: float = FPS,
               hold_seconds: float = HOLD_SECONDS, fade_seconds: float = FADE_SECONDS) -> Path:
    """A seamless loop (mp4) of BGR *frames*: each held, then cross-faded into the
    next, the last back into the first. One frame is simply held."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    hold = max(int(round(fps * hold_seconds)), 1)
    fade = max(int(round(fps * fade_seconds)), 1) if len(rgb) > 1 else 0
    ch, cw = h - h % 2, w - w % 2  # the writer crops to even sizes
    with VideoWriter(path, w, h, fps) as writer:
        for i, f in enumerate(rgb):
            writer.write_raw(np.ascontiguousarray(f[:ch, :cw]).tobytes(), hold)
            a, b = f.astype(np.float32), rgb[(i + 1) % len(rgb)].astype(np.float32)
            for t in range(fade):
                k = (t + 1) / (fade + 1)
                writer.write(((1 - k) * a + k * b).astype(np.uint8))
    return path


def alignment_video(bgr: np.ndarray, path: Union[str, Path], maps: Sequence[str] = DEFAULT_MAPS,
                    fps: float = FPS) -> Path:
    """The alignment loop of a surface crop (BGR uint8) as an mp4 at the crop's own size."""
    return write_loop(render_maps(bgr, maps), path, fps)


def simulate_previews(lit: Union[str, Path], out_dir: Union[str, Path], dark: Union[str, Path, None] = None,
                      width: int = 960) -> Dict[str, Path]:
    """Every map of the crop *lit*, as the wall model predicts it on the facade
    (`wzrd.wall_model`: *lit* is the wall under white, *dark* the darkened surface
    as the room light), one JPEG per map in *out_dir*, *width* px wide. Needs a
    built `render-core`. Returns {map id: path}, in play order."""
    from .wall_model import WallModel

    bgr = cv2.imread(str(lit), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"can't read {lit}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    h, w = bgr.shape[:2]
    size = (width, round(h * width / w)) if w > width else (w, h)
    paths: Dict[str, Path] = {}
    with WallModel(lit=str(lit), dark=str(dark) if dark else None) as model:
        for m, (_, _, fn) in MAPS.items():
            view = model.render(cv2.cvtColor(fn(bgr), cv2.COLOR_BGR2RGB), measure=False).view
            path = out / f"{m}.jpg"
            cv2.imwrite(str(path), cv2.resize(cv2.cvtColor(view, cv2.COLOR_RGB2BGR), size, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 86])
            paths[m] = path
    return paths


def _cli() -> None:
    import argparse

    p = argparse.ArgumentParser(prog="python -m wzrd.align_aids", description=__doc__.strip().split("\n\n")[0])
    p.add_argument("image", help="the surface crop (the show's lit crop)")
    p.add_argument("-o", "--output", required=True, help="the loop (.mp4), or a folder for one PNG per map with --stills")
    p.add_argument("--maps", nargs="+", default=list(DEFAULT_MAPS), help=f"which maps, of {list(MAPS)}")
    p.add_argument("--stills", action="store_true", help="write each map as a PNG instead of the loop")
    a = p.parse_args()
    bgr = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"can't read {a.image}")
    if a.stills:
        out = Path(a.output)
        out.mkdir(parents=True, exist_ok=True)
        for m, img in zip([m for m in MAPS if m in set(a.maps)], render_maps(bgr, a.maps), strict=True):
            cv2.imwrite(str(out / f"{m}.png"), img)
        print(out)
    else:
        print(alignment_video(bgr, a.output, a.maps))


if __name__ == "__main__":
    _cli()
