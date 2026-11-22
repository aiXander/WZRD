"""
Background subtraction: from a render of the surface to projector light.

One pipeline for stills and video, because a video is just stills that share one
background and one colour correction:

  1. Colour correction: a global RGB shift between the render and the surface,
     from pixels that barely differ (per image; once per video, on its most
     static frame, so it can't flicker)
  2. Luminance difference at half resolution
  3. Soft ramp threshold
  4. Optional morphological opening
  5. Gaussian blur for smooth falloff (max of original and blurred, so the blur
     only adds glow and small bright features keep their full mask)
  6. Upscale the mask to full resolution
  7. Extract the light, by *mode*:
     "additive": the difference in linear light (`utils.extract_additive`): what,
     added to the wall, makes the render. Nothing of the wall's own picture is sent.
     "mask": the render itself where the mask is solid, the sRGB difference at its
     edges, gamma brightened (`utils.extract_creature`). The look every clip so far
     was made with. Under a keyframe's soft glow the mask is solid too, so it sends
     some of the wall's own picture back onto the wall there. Against additive, on the
     two keyframes measured: 16-22 % more light overall, 50-60 % more in the glow, about
     70 % of that from the gamma and the rest from the wall not being subtracted.
  8. Separate (`separation`, 0-1, default 0.5; 0 skips it): split the light into the
     *figure* and the light it *casts on the wall*, and send them differently
     (`_Separator`). `separation` blends the cast light between the render's own
     (0) and the separated version (1); the figure is the same either way.
     The figure keeps step 7's light, sharp. The separated cast light is sent
     as what it physically is, a gain over the wall (render ÷ surface), so the
     wall's own texture divides out instead of being projected onto itself a second
     time; it is diffused, and held under `ambient_ratio` of the figure's brightness
     by a soft knee, so the subject always stands out. Relative, never absolute: a
     dim, subdued figure stays dim and its cast light stays under it. A video
     smooths the figure's level over time, so the cast light never pumps.
     How a pixel is told apart: lit wall shows the wall's texture (log-luminance
     detail that matches the surface's, a local structure similarity); a figure
     doesn't, nor do thin strokes brighter than their surround or blown-out pixels.
     Small dim fragments of "figure" are dropped (bright sparks are kept).
     Both kinds of cast light then fade out at the mask's edge instead of stopping
     there (`spill_fade`): near and past the edge the spill is swapped for a blurred
     copy of itself, so it is at half strength on the old edge and tails off softly
     beyond it, while the inside keeps its detail.

The light always comes out in the surface's frame (the show's canvas, for
`asset:surface`): a render of another size is mapped into it by undoing the
model's crop (`align_to_reference` for a still, `uncrop_array_to_size` per video
frame), the bands filled from the surface so they carry no light. Never a
stretch (D8). A video model that cover-crops its keyframe (Pika: 1376x768 in,
1344x768 out) comes back at the canvas size.

Usage::

    python -m wzrd.subtract keyframe.png surface.png -o light.png
    python -m wzrd.subtract clip.mp4 surface.png -o light.mp4 --codec h264_videotoolbox
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from multiprocessing import cpu_count
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Callable, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from .utils import (
    VideoWriter,
    align_to_reference,
    downscale_arr,
    extract_additive,
    extract_creature,
    frac_to_px,
    get_video_info,
    is_video,
    iter_video_frames,
    iter_video_frames_batched,
    srgb_decode,
    srgb_encode,
    uncrop_array_to_size,
    upscale_arr,
)

MODES = ("mask", "additive")
DEFAULT_MODE = "mask"
DEFAULT_THRESHOLD = 10
DEFAULT_RAMP = 20
DEFAULT_GAMMA = {"mask": 0.85, "additive": 1.0}
DEFAULT_BLUR_RADIUS = 0.004          # fraction of min(H,W); ≈ 4 px at 1080p
DEFAULT_MORPH_SIZE = 0               # off by default (0 = disabled)
DEFAULT_ASPECT_TOLERANCE = 0.02
DEFAULT_COLOR_CORRECTION_THRESHOLD = 15  # max luminance diff to count as "background" pixel
DEFAULT_SEPARATION = 0.5             # 0 = cast light as rendered, 1 = fully separated
DEFAULT_AMBIENT_RATIO = 0.35         # cast light ceiling, fraction of the figure's level (linear light)
DEFAULT_AMBIENT_BLUR = 0.004         # cast light diffusion sigma, fraction of min(H,W)
DEFAULT_SPILL_FADE = 0.02            # cast light's fade-out at the mask edge, sigma as a fraction of min(H,W)
FIGURE_LEVEL_SMOOTHING = 0.9         # video: per-frame EMA weight of the previous figure level

# Frames subsampled when looking for a video's most static frame
COLOR_SHIFT_SAMPLE_FRAMES = 50

PathLike = Union[str, Path]


def _gauss(src: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; a large sigma runs as shrink → small blur → grow (the separator's cost).

    The effective sigma matches within ~2 % (box-down var (f²-1)/12 + (f·s)² + linear-up f²/6).
    A/B on real clips (2026-11-05): mean |diff| ≈ 0.01 levels, no visible change, separator ~1.5× faster.
    """
    if sigma < 4.0:
        return cv2.GaussianBlur(src, (0, 0), sigma)
    f = 1
    while f * 2 <= 8 and sigma / (f * 2) >= 2.0:
        f *= 2
    h, w = src.shape[:2]
    small = cv2.resize(src, (max(1, -(-w // f)), max(1, -(-h // f))), interpolation=cv2.INTER_AREA)
    s = max(sigma * sigma - (f * f - 1) / 12 - f * f / 6, 0.25) ** 0.5 / f
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), s), (w, h), interpolation=cv2.INTER_LINEAR)


def _luminance(arr: np.ndarray) -> np.ndarray:
    """Luminance of float32 RGB (HWC, 0-255). Returns HW float32."""
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def _color_shift(gen_arr: np.ndarray, bg_arr: np.ndarray, threshold: float) -> np.ndarray:
    """Mean per-channel shift (render − surface) over pixels within *threshold*
    in luminance: the ones confidently showing the surface. To be added to the
    surface; zeros when too few pixels qualify."""
    bg_mask = np.abs(_luminance(gen_arr) - _luminance(bg_arr)) < threshold
    if np.sum(bg_mask) < 100:
        return np.zeros(3, dtype=np.float32)
    return np.array([np.mean(gen_arr[bg_mask, c] - bg_arr[bg_mask, c]) for c in range(3)], dtype=np.float32)


def _video_color_shift(video_path: PathLike, bg_arr: np.ndarray, threshold: float,
                       place: Callable[[np.ndarray], np.ndarray],
                       n_samples: int = COLOR_SHIFT_SAMPLE_FRAMES) -> np.ndarray:
    """`_color_shift` on the most static of *n_samples* evenly spaced frames, each
    put in the surface's frame by *place*."""
    _, _, _, frame_count = get_video_info(video_path)
    if not frame_count:
        return np.zeros(3, dtype=np.float32)
    sample = set(range(0, frame_count, max(1, frame_count // n_samples)))
    bg_lum = _luminance(bg_arr)
    best, best_diff = None, float("inf")
    for fn, frame in iter_video_frames(video_path):
        if fn not in sample:
            continue
        frame_f = place(frame.astype(np.float32))
        diff = float(np.mean(np.abs(_luminance(frame_f) - bg_lum)))
        if diff < best_diff:
            best, best_diff = frame_f, diff
    return _color_shift(best, bg_arr, threshold) if best is not None else np.zeros(3, dtype=np.float32)


def _check_mode(mode: str, gamma: Optional[float]) -> float:
    """The mode, checked, and its gamma when none was asked for."""
    if mode not in MODES:
        raise ValueError(f"mode is one of {MODES} (got {mode!r})")
    return DEFAULT_GAMMA[mode] if gamma is None else gamma


def _extract(gen_arr, bg_arr, mask, gamma: float, subtract_bg: bool, mode: str) -> np.ndarray:
    if mode == "additive":
        return extract_additive(gen_arr, bg_arr, mask, gamma=gamma)
    return extract_creature(gen_arr, bg_arr, mask, gamma=gamma, subtract_bg=subtract_bg)


class _Masker:
    """Steps 2-6 for one frame size and one (colour-corrected) surface."""

    def __init__(self, bg_arr: np.ndarray, threshold: float, ramp: float, blur_radius: float, morph_size: float):
        self.h, self.w = bg_arr.shape[:2]
        half_ref = min(self.h // 2, self.w // 2)
        self.bg_lum_half = _luminance(downscale_arr(bg_arr, 2))
        self.threshold = threshold
        self.ramp = max(float(ramp), 1e-6)
        self.morph_px = frac_to_px(morph_size, half_ref, odd=True) if morph_size > 0 else 0
        blur_px = frac_to_px(blur_radius, half_ref) if blur_radius > 0 else 0
        self.blur_ksize = blur_px * 2 + 1 if blur_px > 0 else 0

    def __call__(self, gen_arr: np.ndarray) -> np.ndarray:
        diff = np.abs(_luminance(downscale_arr(gen_arr, 2)) - self.bg_lum_half)
        mask = np.clip((diff - self.threshold) / self.ramp, 0, 1).astype(np.float32)
        if self.morph_px > 0:
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_px, self.morph_px))
            mask_u8 = cv2.morphologyEx((mask * 255).astype(np.uint8), cv2.MORPH_OPEN, kern)
            mask = mask_u8.astype(np.float32) / 255.0
        if self.blur_ksize > 0:
            mask = np.maximum(mask, cv2.GaussianBlur(mask, (self.blur_ksize, self.blur_ksize), 0))
        return upscale_arr(mask, (self.h, self.w))


def _lin_lum(arr: np.ndarray) -> np.ndarray:
    """Luminance of linear RGB (HWC). Returns HW float32."""
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


class _Separator:
    """Step 8 for one frame size and one (colour-corrected) surface: the light split
    into a sharp figure and diffuse, capped cast light (module docstring).

    The analysis runs at half resolution (everything it makes is smooth: the figure
    weight is feathered, the cast light diffused); only the figure keeps full detail.
    Sizes are tuned at a 768-px short side and scale with the frame.
    `split` is per frame and thread-safe (the video path runs it on the pool);
    `compose` applies the cap from a figure level, which a video smooths over time.
    """

    LOG_FLOOR = 4e-3        # linear; keeps log-ratios sane on near-black wall
    GAIN_FLOOR = 0.1        # gain over the wall below this is model noise, not light
    SIM_FIGURE, SIM_WALL = 0.2, 0.6   # structure similarity: figure below, lit wall above
    STROKE_GAIN = (0.3, 0.7)          # log-gain peak above the surround: a stroke
    BLOWN_OUT = (0.85, 0.97)          # render luminance: no texture left to test
    MIN_FIGURE_AREA = 4e-4            # fraction of the frame; smaller dim fragments go
    SPARK_LEVEL = 0.7                 # ...unless this bright
    TUNED_AT = 768                    # short side the pixel sizes below were tuned at
    DETAIL, WINDOW, FEATHER = 1.5, 4.0, 3.0   # px at TUNED_AT: texture scale, similarity window, weight feather
    OPEN, CLOSE, STROKE, SURROUND = 5, 15, 9, 121  # px at TUNED_AT: kernels; how far "around" reaches
    EXCESS = (0.15, 0.5)              # log-gain above the surrounding light: brighter than its surround

    def __init__(self, bg_arr: np.ndarray, ambient_ratio: float, ambient_blur: float, strength: float = 1.0,
                 spill_fade: float = DEFAULT_SPILL_FADE):
        self.ratio = float(ambient_ratio)
        self.strength = float(np.clip(strength, 0, 1))
        self.hw = bg_arr.shape[:2]
        bg_lin = srgb_decode(np.clip(downscale_arr(bg_arr, 2) + 0.5, 0, 255).astype(np.uint8))
        self.bg_lin = bg_lin
        self.yb = _lin_lum(bg_lin)
        m = min(self.yb.shape)
        k = m / self.TUNED_AT

        def px(size):
            return max(1.0, size * k)

        def kern(size):
            n = max(3, int(round(size * k)) | 1)
            return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

        self.detail, self.window, self.feather = px(self.DETAIL), px(self.WINDOW), px(self.FEATHER)
        self.se_open, self.se_close, self.se_stroke = kern(self.OPEN), kern(self.CLOSE), kern(self.STROKE)
        self.surround = px(self.SURROUND / 3)
        self.sigma = max(ambient_blur * m, 0.5)
        self.fade = spill_fade * m
        self.ybar = _gauss(self.yb, 0.04 * m)      # the wall's local mean brightness
        self.log_yb = np.log(self.yb + self.LOG_FLOOR)
        self.b = self.log_yb - _gauss(self.log_yb, self.detail)  # the wall's texture
        self.vb = _gauss(self.b * self.b, self.window)
        self.area_min = self.MIN_FIGURE_AREA * self.yb.size

    @staticmethod
    def _ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        return np.clip((x - lo) / (hi - lo), 0, 1)

    def figure_weight(self, yr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """0-1 per (half-resolution) pixel: 1 = the figure, 0 = the wall, lit or not."""
        log_yr = np.log(yr + self.LOG_FLOOR)
        a = log_yr - _gauss(log_yr, self.detail)
        cov = _gauss(a * self.b, self.window)
        va = _gauss(a * a, self.window)
        sim = np.clip(2 * cov / (va + self.vb + 1e-4), 0, 1)
        log_gain = log_yr - self.log_yb
        # the light on the lit wall around it: a figure stands out of it, repainted wall doesn't
        wall = self._ramp(sim, self.SIM_FIGURE, self.SIM_WALL) * self._ramp(log_gain, 0.05, 0.2)
        num = _gauss(log_gain * wall, self.surround)
        den = _gauss(wall, self.surround)
        surround = num / (den + 0.05)            # no lit wall nearby: the unlit wall, gain 0
        wf = (1 - self._ramp(sim, self.SIM_FIGURE, self.SIM_WALL)) * self._ramp(log_gain - surround, *self.EXCESS)
        peaks = cv2.morphologyEx(log_gain, cv2.MORPH_TOPHAT, self.se_stroke)
        wf = np.maximum(wf, self._ramp(peaks, *self.STROKE_GAIN))
        wf = np.maximum(wf, self._ramp(yr, *self.BLOWN_OUT))
        wf = cv2.morphologyEx(cv2.morphologyEx(wf, cv2.MORPH_OPEN, self.se_open), cv2.MORPH_CLOSE, self.se_close)
        n, lab, stats, _ = cv2.connectedComponentsWithStats((wf > 0.5).astype(np.uint8), connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= self.area_min
        keep[np.unique(lab[yr >= self.SPARK_LEVEL])] = True      # bright sparks stay whatever their size
        keep[0] = False
        wf = wf * keep[lab] if n > 1 else np.zeros_like(wf)
        return _gauss(wf, self.feather) * mask

    def split(self, gen_arr: np.ndarray, light: np.ndarray, mask: np.ndarray):
        """(figure, separated cast light, the render's own cast light: linear HWC; figure level or None)."""
        gen_lin = srgb_decode(np.clip(downscale_arr(gen_arr, 2) + 0.5, 0, 255).astype(np.uint8))
        mask_h = downscale_arr(mask, 2)
        yr = _lin_lum(gen_lin)
        wf = self.figure_weight(yr, mask_h)

        # cast light: the gain over the wall, the wall's texture divided out, diffused around the figure
        keep = 1 - wf
        log_gain = (np.log(yr + self.LOG_FLOOR) - self.log_yb) * keep
        den = _gauss(keep, self.sigma)
        log_gain = _gauss(log_gain, self.sigma) / np.maximum(den, 1e-3)
        added = np.clip(np.exp(log_gain) - 1 - self.GAIN_FLOOR, 0, None) * self.ybar
        gate = np.clip(_gauss(mask_h, self.sigma) * 2, 0, 1)   # soft: no hard mask edge
        diff = _gauss(np.clip(gen_lin - self.bg_lin, 0, None) * keep[..., None], 2 * self.sigma)
        colour = diff / np.maximum(_lin_lum(diff), 1e-5)[..., None]
        colour /= np.maximum(colour.max(axis=-1, keepdims=True), 1.0)            # stay in gamut
        cast_h = (added * gate)[..., None] * colour

        wf_full = upscale_arr(wf, self.hw)[..., None]
        light_lin = srgb_decode(light)
        figure, rendered = light_lin * wf_full, light_lin * (1 - wf_full)
        cast, rendered = self._fade_out(cast_h, rendered, mask_h)
        yf = _lin_lum(figure[::2, ::2])[wf_full[::2, ::2, 0] > 0.5]
        level = float(np.percentile(yf, 99)) if yf.size >= 50 else None
        return figure, cast, rendered, level

    def _fade_out(self, cast_h: np.ndarray, rendered: np.ndarray, mask_h: np.ndarray):
        """Both cast lights (*cast_h* half resolution, *rendered* full) with a soft outer
        edge instead of the mask's: toward the edge each is swapped for a copy blurred by
        `fade`, half strength on the old edge and a smooth tail past it. The weight is
        the mask blurred by the same sigma, so the inside (where it is ≥ 0.5) keeps its
        detail. Returns (cast, rendered), full resolution."""
        if self.fade < 0.5:
            return upscale_arr(cast_h, self.hw), rendered
        inner = np.clip(_gauss(mask_h, self.fade) * 2 - 1, 0, 1)[..., None]
        blurred = lambda a: _gauss(a, self.fade)  # noqa: E731
        cast = cast_h * inner + blurred(cast_h) * (1 - inner)
        tail = upscale_arr(blurred(downscale_arr(rendered, 2)) * (1 - inner), self.hw)
        return upscale_arr(cast, self.hw), rendered * upscale_arr(inner, self.hw)[..., None] + tail

    def compose(self, figure: np.ndarray, cast: np.ndarray, rendered: np.ndarray, level: Optional[float]) -> np.ndarray:
        """The light to send: the figure plus its cast light, `strength` of the way from
        the render's own (*rendered*) to the separated one (*cast*, under a soft knee at
        `ratio` × *level*; no figure: at `ratio` of full white). sRGB uint8."""
        ceiling = max(self.ratio * (level if level is not None else 1.0), 1e-3)
        yc = _lin_lum(cast)
        cast = cast * (ceiling * (1 - np.exp(-yc / ceiling)) / np.maximum(yc, 1e-6))[..., None]
        return srgb_encode(np.clip(figure + (1 - self.strength) * rendered + self.strength * cast, 0, 1))


def subtract_background(
    generated: Union[Image.Image, np.ndarray],
    background: Union[Image.Image, np.ndarray],
    threshold: int = DEFAULT_THRESHOLD,
    ramp: int = DEFAULT_RAMP,
    gamma: Optional[float] = None,
    blur_radius: float = DEFAULT_BLUR_RADIUS,
    morph_size: float = DEFAULT_MORPH_SIZE,
    color_correction: bool = True,
    color_correction_threshold: float = DEFAULT_COLOR_CORRECTION_THRESHOLD,
    subtract_bg: bool = True,
    align: bool = True,
    aspect_tolerance: float = DEFAULT_ASPECT_TOLERANCE,
    mode: str = DEFAULT_MODE,
    separation: float = DEFAULT_SEPARATION,
    ambient_ratio: float = DEFAULT_AMBIENT_RATIO,
    ambient_blur: float = DEFAULT_AMBIENT_BLUR,
    spill_fade: float = DEFAULT_SPILL_FADE,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """One still → its projector light.

    Args:
        generated: The render of the surface (PIL image or RGB array).
        background: The bare surface it was made on.
        threshold: Luminance difference cutoff (0-255).
        ramp: Soft transition width above threshold.
        gamma: Gamma correction (< 1.0 brightens). Default by mode: mask 0.85, additive 1.
        blur_radius: Mask feathering as a fraction of min(H,W) (0 = off).
        morph_size: Morphological opening kernel as a fraction of min(H,W) (0 = off).
        color_correction: Estimate and correct a global colour shift.
        color_correction_threshold: Max luminance diff for "background" pixels.
        subtract_bg: Mask mode: subtract the surface before masking (False keeps raw colours).
        align: Map the render into the surface's frame when sizes differ.
        aspect_tolerance: Aspect mismatch above which a re-framing warning is added.
        mode: "mask" or "additive" (module docstring).
        separation: Step 8, 0-1: how far the cast light goes from the render's own (0)
            to diffuse, texture-free and held under the figure (1).
        ambient_ratio: Cast light ceiling as a fraction of the figure's brightness.
        ambient_blur: Cast light diffusion as a fraction of min(H,W).
        spill_fade: How softly the cast light fades out past the mask's edge, a blur
            sigma as a fraction of min(H,W) (0 = it stops at the edge).

    Returns:
        (light uint8 HWC, mask float32 HW 0-1, info).
    """
    gamma = _check_mode(mode, gamma)
    info = {
        "threshold": threshold, "ramp": ramp, "gamma": gamma, "blur_radius": blur_radius,
        "morph_size": morph_size, "aligned": False, "cropped": False, "mode": mode,
    }
    if isinstance(background, np.ndarray):
        background = Image.fromarray(background.astype(np.uint8))
    background = background.convert("RGB")
    if isinstance(generated, np.ndarray):
        generated = Image.fromarray(generated.astype(np.uint8))
    generated = generated.convert("RGB")

    if align and generated.size != background.size:
        generated, align_info = align_to_reference(generated, background, aspect_tolerance)
        info.update(aligned=align_info["resized"], cropped=align_info["cropped"], alignment_info=align_info)

    gen_arr = np.array(generated, dtype=np.float32)
    bg_arr = np.array(background, dtype=np.float32)

    if color_correction:
        shift = _color_shift(gen_arr, bg_arr, color_correction_threshold)
        if np.any(np.abs(shift) > 0.5):
            bg_arr = np.clip(bg_arr + shift, 0, 255)
            info["color_shift_rgb"] = shift.tolist()
        else:
            info["color_shift_rgb"] = [0.0, 0.0, 0.0]

    mask = _Masker(bg_arr, threshold, ramp, blur_radius, morph_size)(gen_arr)
    light = _extract(gen_arr, bg_arr, mask, gamma, subtract_bg, mode)
    info["separation"] = separation
    if separation > 0:
        sep = _Separator(bg_arr, ambient_ratio, ambient_blur, separation, spill_fade)
        figure, cast, rendered, level = sep.split(gen_arr, light, mask)
        light = sep.compose(figure, cast, rendered, level)
        info.update(ambient_ratio=ambient_ratio, ambient_blur=ambient_blur, spill_fade=spill_fade, figure_level=level)

    info["mask_coverage"] = float(np.mean(mask > 0.5) * 100)
    info["creature_max_brightness"] = int(light.max())
    nonzero = light[light > 0]
    info["creature_mean_brightness"] = float(nonzero.mean()) if len(nonzero) > 0 else 0.0
    return light, mask, info


def subtract_background_file(
    generated_path: PathLike,
    background_path: PathLike,
    output_path: Optional[PathLike] = None,
    preview: bool = False,
    **params,
) -> Tuple[Image.Image, dict]:
    """`subtract_background` from and to files. *preview* also saves the light added
    over the surface as `<output>.preview.png`."""
    background = Image.open(background_path).convert("RGB")
    generated = Image.open(generated_path).convert("RGB")
    light_arr, _, info = subtract_background(generated, background, **params)
    light = Image.fromarray(light_arr)
    if output_path is not None:
        light.save(output_path, **({"quality": 90} if str(output_path).lower().endswith(".webp") else {}))
        info["output_path"] = str(output_path)
        if preview:
            composite = np.clip(np.array(background, dtype=np.float32) + light_arr.astype(np.float32), 0, 255)
            preview_path = Path(output_path).with_suffix(".preview.png")
            Image.fromarray(composite.astype(np.uint8)).save(preview_path)
            info["preview_path"] = str(preview_path)
    return light, info


def subtract_background_video(
    video_path: PathLike,
    background_path: PathLike,
    output_path: Optional[PathLike] = None,
    threshold: int = DEFAULT_THRESHOLD,
    ramp: int = DEFAULT_RAMP,
    gamma: Optional[float] = None,
    blur_radius: float = DEFAULT_BLUR_RADIUS,
    morph_size: float = DEFAULT_MORPH_SIZE,
    color_correction: bool = True,
    color_correction_threshold: float = DEFAULT_COLOR_CORRECTION_THRESHOLD,
    subtract_bg: bool = True,
    mode: str = DEFAULT_MODE,
    separation: float = DEFAULT_SEPARATION,
    ambient_ratio: float = DEFAULT_AMBIENT_RATIO,
    ambient_blur: float = DEFAULT_AMBIENT_BLUR,
    spill_fade: float = DEFAULT_SPILL_FADE,
    preview: bool = False,
    crf: int = 18,
    codec: str = "libx264",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """A video → its projector light, frame by frame. Same args as
    `subtract_background`, plus *crf*, *codec*, *progress_callback(frame, total)*
    and *preview* (also write the light over the surface as `<output>_preview.mp4`).
    Expensive per-frame work (mask, extraction, separation) runs on a thread pool;
    the figure level is smoothed and frames encoded in order.

    The output is in the surface's frame (module docstring), at its size rounded down
    to even (codecs want even sizes).

    Returns an info dict: `output_video`, `frames_processed`, `fps`, `video_size`,
    `output_size`, `color_shift`, `mask_coverage` (mean % of the frame carrying light).
    """
    gamma = _check_mode(mode, gamma)
    video_path, background_path = Path(video_path), Path(background_path)
    width, height, fps, frame_count = get_video_info(video_path)

    background = Image.open(background_path).convert("RGB")
    bg_orig_size = background.size
    output_size = (bg_orig_size[0] - bg_orig_size[0] % 2, bg_orig_size[1] - bg_orig_size[1] % 2)
    if background.size != output_size:
        background = background.crop((0, 0, *output_size))
    bg_arr = np.array(background, dtype=np.float32)
    mapped = (width, height) != output_size

    def place(frame: np.ndarray, fill: np.ndarray) -> np.ndarray:
        """A float frame in the surface's frame: the model's crop undone, bands from *fill*."""
        return uncrop_array_to_size(frame, output_size, cv2.INTER_AREA, fill) if mapped else frame

    color_shift = np.zeros(3, dtype=np.float32)
    if color_correction:
        print("  Estimating color shift...", flush=True)
        color_shift = _video_color_shift(video_path, bg_arr, color_correction_threshold, lambda f: place(f, bg_arr))
        if np.any(np.abs(color_shift) > 0.5):
            print(f"  Color shift (RGB): [{color_shift[0]:+.1f}, {color_shift[1]:+.1f}, {color_shift[2]:+.1f}]",
                  flush=True)
            bg_arr = np.clip(bg_arr + color_shift, 0, 255)
        else:
            print("  No significant color shift detected.", flush=True)
            color_shift = np.zeros(3, dtype=np.float32)

    if output_path is None:
        output_path = video_path.with_name(f"{video_path.stem}_light_t{threshold}_g{gamma:.2f}_r{ramp}.mp4")
    output_path = Path(output_path)
    preview_path = output_path.with_name(f"{output_path.stem}_preview.mp4") if preview else None

    info = {
        "input_video": str(video_path), "output_video": str(output_path), "background": str(background_path),
        "video_size": (width, height), "output_size": output_size, "fps": fps, "frame_count": frame_count,
        "threshold": threshold, "ramp": ramp, "gamma": gamma, "blur_radius": blur_radius,
        "morph_size": morph_size, "mode": mode, "color_shift": color_shift.tolist(), "bg_original_size": bg_orig_size,
        "separation": separation,
    }

    masker = _Masker(bg_arr, threshold, ramp, blur_radius, morph_size)
    separator = _Separator(bg_arr, ambient_ratio, ambient_blur, separation, spill_fade) if separation > 0 else None

    def compute(item):
        fn, frame = item
        gen_arr = place(frame.astype(np.float32), bg_arr)  # the corrected surface: the bands match it exactly
        mask = masker(gen_arr)
        light = _extract(gen_arr, bg_arr, mask, gamma, subtract_bg, mode)
        parts = separator.split(gen_arr, light, mask) if separator else None
        return fn, light, mask, parts

    num_workers = min(cpu_count(), 8)
    frame_queue: Queue = Queue(maxsize=2)  # read ahead on a thread, to overlap I/O with compute

    def read_frames():
        for batch in iter_video_frames_batched(video_path, batch_size=num_workers * 2):
            frame_queue.put(batch)
        frame_queue.put(None)

    Thread(target=read_frames, daemon=True).start()

    frame_num, coverage, level = 0, 0.0, None
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=num_workers) as executor:
        writers = [stack.enter_context(VideoWriter(path, *output_size, fps, crf=crf, codec=codec))
                   for path in (output_path, preview_path) if path is not None]
        while (batch := frame_queue.get()) is not None:
            results = sorted(executor.map(compute, batch), key=lambda r: r[0])
            if separator:
                # the figure level is smoothed in frame order; composing is per frame again
                levels = []
                for _, _, _, (_, _, _, frame_level) in results:
                    if frame_level is not None:   # no figure this frame: hold the last level
                        level = frame_level if level is None else (
                            FIGURE_LEVEL_SMOOTHING * level + (1 - FIGURE_LEVEL_SMOOTHING) * frame_level)
                    levels.append(level)
                lights = list(executor.map(lambda r, lv: separator.compose(*r[3][:3], lv), results, levels))
                results = [(fn, lt, mask, None) for (fn, _, mask, _), lt in zip(results, lights, strict=True)]
            for fn, light, mask, _ in results:
                frame_num = fn
                coverage += float(np.mean(mask > 0.5))
                if progress_callback:
                    progress_callback(frame_num, frame_count or 0)
                writers[0].write(light)
                if preview:
                    writers[1].write(np.clip(bg_arr + light.astype(np.float32), 0, 255).astype(np.uint8))

    info["frames_processed"] = frame_num
    info["mask_coverage"] = round(coverage / max(frame_num, 1) * 100, 2)
    if preview_path:
        info["preview_video"] = str(preview_path)
    return info


def subtract_media(media: PathLike, background: PathLike, output_path: Optional[PathLike] = None, **params) -> dict:
    """A still or a video → its projector light. The one entry point: *params* are
    `subtract_background`'s (a video also takes *crf*, *codec*, *preview*, a still
    ignores them), so a caller needn't care which it has.

    Returns `{"path", "kind": "image"|"video", "size", "mask_coverage", "color_shift"}`,
    plus `frames` and `fps` for a video and `uncropped_from` (the media's own size)
    when it was mapped into the surface's frame.
    """
    media = Path(media)
    if is_video(media):
        info = subtract_background_video(media, background, output_path, **params)
        size, source = list(info["output_size"]), list(info["video_size"])
        return {"path": info["output_video"], "kind": "video", "size": size,
                **({"uncropped_from": source} if source != size else {}),
                "frames": info["frames_processed"], "fps": info["fps"], "mask_coverage": info["mask_coverage"],
                "color_shift": [round(c, 1) for c in info["color_shift"]]}
    for video_only in ("crf", "codec", "progress_callback"):
        params.pop(video_only, None)
    out = output_path or media.with_name(f"{media.stem}_light.png")
    light, info = subtract_background_file(media, background, out, **params)
    source = list((info.get("alignment_info") or {}).get("original_size") or light.size)
    return {"path": str(out), "kind": "image", "size": list(light.size),
            **({"uncropped_from": source} if source != list(light.size) else {}),
            "mask_coverage": round(info["mask_coverage"], 2),
            "color_shift": [round(c, 1) for c in info.get("color_shift_rgb", [0.0, 0.0, 0.0])]}


def _cli() -> None:
    import argparse

    p = argparse.ArgumentParser(prog="python -m wzrd.subtract",
                                description="Turn a render of the surface (still or video) into projector light.")
    p.add_argument("media", help="the render: a still or a video")
    p.add_argument("background", help="the bare surface it was made on")
    p.add_argument("-o", "--output", default=None, help="output path (default: beside the input)")
    p.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD, help="luminance difference cutoff, 0-255")
    p.add_argument("--ramp", type=int, default=DEFAULT_RAMP, help="soft transition width above the threshold")
    p.add_argument("--mode", choices=MODES, default=DEFAULT_MODE, help="how the light is extracted (see the module docstring)")
    p.add_argument("--gamma", type=float, default=None, help="gamma correction, <1 brightens; default by mode")
    p.add_argument("--blur-radius", type=float, default=DEFAULT_BLUR_RADIUS, help="mask feathering, fraction of min(H,W)")
    p.add_argument("--morph-size", type=float, default=DEFAULT_MORPH_SIZE, help="opening kernel, fraction of min(H,W); 0 = off")
    p.add_argument("--no-color-correction", action="store_true", help="skip the colour shift estimate")
    p.add_argument("--color-correction-threshold", type=float, default=DEFAULT_COLOR_CORRECTION_THRESHOLD,
                   help="max luminance diff for background pixels in the shift estimate")
    p.add_argument("--no-subtract-bg", action="store_true", help="keep the raw projected colours")
    p.add_argument("--separation", type=float, default=DEFAULT_SEPARATION,
                   help="step 8, 0-1: cast light as rendered (0) to diffuse and held under the figure (1)")
    p.add_argument("--ambient-ratio", type=float, default=DEFAULT_AMBIENT_RATIO,
                   help="cast light ceiling, fraction of the figure's brightness")
    p.add_argument("--ambient-blur", type=float, default=DEFAULT_AMBIENT_BLUR,
                   help="cast light diffusion, fraction of min(H,W)")
    p.add_argument("--spill-fade", type=float, default=DEFAULT_SPILL_FADE,
                   help="cast light's fade-out past the mask edge, fraction of min(H,W); 0 = hard edge")
    p.add_argument("--preview", action="store_true", help="also save the light over the surface")
    p.add_argument("--crf", type=int, default=23, help="video: ffmpeg CRF")
    p.add_argument("--codec", default="libx264", help="video: ffmpeg codec")
    args = p.parse_args()

    start = time.time()

    def progress(frame: int, total: int) -> None:
        if frame % 30 == 0 or frame == 1:
            print(f"  Frame {frame}/{total or '?'}, {time.time() - start:.1f} s", flush=True)

    out = subtract_media(
        args.media, args.background, args.output,
        mode=args.mode, threshold=args.threshold, ramp=args.ramp, gamma=args.gamma, blur_radius=args.blur_radius,
        morph_size=args.morph_size, color_correction=not args.no_color_correction,
        color_correction_threshold=args.color_correction_threshold, subtract_bg=not args.no_subtract_bg,
        separation=args.separation, ambient_ratio=args.ambient_ratio, ambient_blur=args.ambient_blur,
        spill_fade=args.spill_fade, preview=args.preview, crf=args.crf, codec=args.codec, progress_callback=progress,
    )
    print(f"Saved: {out['path']}  (light on {out['mask_coverage']:.1f} % of the frame)")


if __name__ == "__main__":
    _cli()
