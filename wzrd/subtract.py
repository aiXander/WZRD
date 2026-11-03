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

The frame rule differs on purpose. A still is mapped into the surface's frame
(`align_to_reference`, undoing the model's crop); a video keeps its own frame and
the surface is cropped to it (`conform_to_size`). Neither ever stretches (D8).

Usage::

    python -m wzrd.subtract keyframe.png surface.png -o light.png
    python -m wzrd.subtract clip.mp4 surface.png -o light.mp4 --codec h264_videotoolbox
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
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
    conform_to_size,
    downscale_arr,
    extract_additive,
    extract_creature,
    frac_to_px,
    get_video_info,
    is_video,
    iter_video_frames,
    iter_video_frames_batched,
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

# Frames subsampled when looking for a video's most static frame
COLOR_SHIFT_SAMPLE_FRAMES = 50

PathLike = Union[str, Path]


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
                       n_samples: int = COLOR_SHIFT_SAMPLE_FRAMES) -> np.ndarray:
    """`_color_shift` on the most static of *n_samples* evenly spaced frames."""
    _, _, _, frame_count = get_video_info(video_path)
    if not frame_count:
        return np.zeros(3, dtype=np.float32)
    h, w = bg_arr.shape[:2]
    sample = set(range(0, frame_count, max(1, frame_count // n_samples)))
    bg_lum = _luminance(bg_arr)
    best, best_diff = None, float("inf")
    for fn, frame in iter_video_frames(video_path, target_size=(w, h)):
        if fn not in sample:
            continue
        frame_f = frame.astype(np.float32)[:h, :w]  # odd sizes: the output frame is even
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
    preview: bool = False,
    crf: int = 18,
    codec: str = "libx264",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """A video → its projector light, frame by frame. Same args as
    `subtract_background`, plus *crf*, *codec*, *progress_callback(frame, total)*
    and *preview* (also write the light over the surface as `<output>_preview.mp4`).
    Expensive mask work runs on a thread pool, extraction and encoding stay in order.

    Returns an info dict: `output_video`, `frames_processed`, `fps`, `video_size`,
    `color_shift`, `mask_coverage` (mean % of the frame carrying light).
    """
    gamma = _check_mode(mode, gamma)
    video_path, background_path = Path(video_path), Path(background_path)
    width, height, fps, frame_count = get_video_info(video_path)
    output_size = (width - (width % 2), height - (height % 2))  # codecs want even sizes
    output_width, output_height = output_size

    background = Image.open(background_path).convert("RGB")
    bg_orig_size = background.size
    if background.size != output_size:
        background = conform_to_size(background, output_size)
    bg_arr = np.array(background, dtype=np.float32)

    color_shift = np.zeros(3, dtype=np.float32)
    if color_correction:
        print("  Estimating color shift...", flush=True)
        color_shift = _video_color_shift(video_path, bg_arr, color_correction_threshold)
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
    }

    masker = _Masker(bg_arr, threshold, ramp, blur_radius, morph_size)

    def compute(item):
        fn, frame = item
        gen_arr = frame[:output_height, :output_width].astype(np.float32)
        return fn, gen_arr, masker(gen_arr)

    num_workers = min(cpu_count(), 8)
    frame_queue: Queue = Queue(maxsize=2)  # read ahead on a thread, to overlap I/O with compute

    def read_frames():
        for batch in iter_video_frames_batched(video_path, batch_size=num_workers * 2):
            frame_queue.put(batch)
        frame_queue.put(None)

    Thread(target=read_frames, daemon=True).start()

    frame_num, coverage = 0, 0.0
    writers = [VideoWriter(output_path, *output_size, fps, crf=crf, codec=codec)]
    if preview:
        writers.append(VideoWriter(preview_path, *output_size, fps, crf=crf, codec=codec))
    for w in writers:
        w.__enter__()
    try:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            while (batch := frame_queue.get()) is not None:
                for fn, gen_arr, mask in sorted(executor.map(compute, batch), key=lambda r: r[0]):
                    frame_num = fn
                    coverage += float(np.mean(mask > 0.5))
                    light = _extract(gen_arr, bg_arr, mask, gamma, subtract_bg, mode)
                    if progress_callback:
                        progress_callback(frame_num, frame_count or 0)
                    writers[0].write(light)
                    if preview:
                        writers[1].write(np.clip(bg_arr + light.astype(np.float32), 0, 255).astype(np.uint8))
    finally:
        for w in writers:
            w.__exit__(None, None, None)

    info["frames_processed"] = frame_num
    info["mask_coverage"] = round(coverage / max(frame_num, 1) * 100, 2)
    if preview_path:
        info["preview_video"] = str(preview_path)
    return info


def subtract_media(media: PathLike, background: PathLike, output_path: Optional[PathLike] = None, **params) -> dict:
    """A still or a video → its projector light. The one entry point: *params* are
    `subtract_background`'s (a video also takes *crf*, *codec*, *preview*, a still
    ignores them), so a caller needn't care which it has.

    Returns `{"path", "kind": "image"|"video", "mask_coverage", "color_shift"}`,
    plus `frames` and `fps` for a video.
    """
    media = Path(media)
    if is_video(media):
        info = subtract_background_video(media, background, output_path, **params)
        return {"path": info["output_video"], "kind": "video", "frames": info["frames_processed"],
                "fps": info["fps"], "mask_coverage": info["mask_coverage"],
                "color_shift": [round(c, 1) for c in info["color_shift"]]}
    for video_only in ("crf", "codec", "progress_callback"):
        params.pop(video_only, None)
    out = output_path or media.with_name(f"{media.stem}_light.png")
    _, info = subtract_background_file(media, background, out, **params)
    return {"path": str(out), "kind": "image", "mask_coverage": round(info["mask_coverage"], 2),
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
        preview=args.preview, crf=args.crf, codec=args.codec, progress_callback=progress,
    )
    print(f"Saved: {out['path']}  (light on {out['mask_coverage']:.1f} % of the frame)")


if __name__ == "__main__":
    _cli()
