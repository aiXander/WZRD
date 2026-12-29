"""
How a video behaves over time, measured on every frame, so an agent can judge
smoothness, flashing and jumps without looking at a hundred stills.

Per frame (`FEATURES`):

- **light** — the whole picture's light, % of the clip's own bright moments
  (its 95th percentile), on a square-root scale: roughly how bright it feels.
- **flash** — how far `light` swings within ~100 ms: 0 = steady, 100 = black to full.
- **flicker** — % of the lit picture whose own light flashes 3+ times in the second
  around this frame: small things blinking, which the total light never shows.
  Fast texture passing a point counts too.
- **motion** — average speed of what is lit (optical flow), % of the width per second.
- **jump** — how much of the picture is new against the frame before, after following
  its motion and matching its brightness: a pan or a fade stays near 0, a hard cut is 50-100.
- **drift** — how different the picture is from the first frame, 0-100: flat = it never
  goes anywhere, back to 0 at the end = it loops.

Optical flow rather than CLIP: on controlled cases (2026-12-29) SigLIP embeddings
scored a smooth pan like a disturbance and missed 15 dropped frames; the
motion-compensated difference told pan, cut and dropped frames apart, 20x faster.

The summary's words (steady … strobing) describe, they don't judge: Xander rates
lively clips higher. Their thresholds sit on 516 clips of his masks library, where the
ones he called too flashy measured 1.3-4 swings/s and the median clip 0.5.

Usage::

    python -m wzrd.timeline clip.mp4 --chart out.jpg --csv out.csv
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .check_frames import ANALYSIS_WIDTH, FLASH_DARK_MAX, FLASH_DELTA, linear_luminance, video_frames

FEATURES = ("light", "flash", "flicker", "motion", "jump", "drift")
UNITS = {"light": "% of its bright moments", "flash": "% light swing in 0.1 s", "flicker": "% of the lit picture blinking 3+/s",
         "motion": "% of the width per second", "jump": "% new picture vs the frame before", "drift": "% different from the first frame"}
_FLOW = {"motion", "jump"}

LIT_LUMA = 25                # above this (0-255) a pixel gives light
FLASH_EVENT = 35.0           # a swing this large within 100 ms is named with its time
JUMP_ALWAYS = 25.0           # this much new picture is a jump, whatever surrounds it
JUMP_MIN, JUMP_RATIO = 8.0, 4.0  # a smaller one must stand this far above the clip around it
BLIP_FRAMES = 3              # a jump undone within this many frames is a glitch, not a cut
STILL_STEP, STILL_AREA = 3, 0.0005  # the same picture: no more than this share of it differs by more than this (0-255)
# full light swings in the busiest second -> word (a 5 Hz strobe is 10)
PULSE_WORDS = ((0.25, "steady"), (0.9, "gentle"), (1.8, "pulsing"), (5.0, "flashy"), (np.inf, "strobing"))
GRADUAL = 35.0               # no single swing this large: at most "pulsing", however often it swells
FLICKER_PER_SWING = 12.0     # ...unless small swings come this fast (total / biggest): "flickering"
MAX_ROWS = 100               # CSV rows; more frames than this are binned, keeping peaks
MAX_EVENTS = 12


@dataclass
class Timeline:
    times: np.ndarray                 # seconds, one per analysed frame
    fps: float                        # the analysis rate
    series: Dict[str, np.ndarray]     # feature -> value per frame
    summary: Dict
    marks: Dict[str, List[float]]      # feature -> when its events are, seconds
    frames: np.ndarray                # the analysed frames (T, H, W, 3), for the filmstrip


# ──────────────────────────────────────────────────────────────────────────────
# Measuring
# ──────────────────────────────────────────────────────────────────────────────

def _new_share(a: np.ndarray, b: np.ndarray) -> float:
    """% of the light in *a* and *b* that no brightness change of one explains in the other."""
    total = max(float(a.mean() + b.mean()), 4.0)

    def left(x: np.ndarray, y: np.ndarray) -> float:
        gain = float((x * y).sum()) / max(float((x * x).sum()), 1.0)
        return float(np.abs(y - gain * x).mean())

    return 100.0 * min(left(a, b), left(b, a)) / total


class _Stepper:
    """What happened between two frames: (motion in % of the width, % new picture)."""

    def __init__(self, h: int, w: int):
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.w = w

    def __call__(self, before: np.ndarray, after: np.ndarray) -> Tuple[float, float]:
        ga, gb = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY), cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)
        f = self.flow.calc(gb, ga, None)
        a, b = before.astype(np.float32), after.astype(np.float32)
        moved = cv2.remap(a, self.grid[0] + f[..., 0], self.grid[1] + f[..., 1], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        new = min(_new_share(moved, b), _new_share(a, b))  # the flow of a light change can be nonsense
        lit = np.maximum(ga, gb) > LIT_LUMA
        if not lit.any():
            return 0.0, new
        # light switching on is not motion: a pixel's flow counts only where following it explains the change
        real = np.abs(b - moved).sum(-1) < 0.7 * np.abs(b - a).sum(-1)
        return float((np.hypot(f[..., 0], f[..., 1]) * real)[lit].mean()) / self.w * 100, new


def _flicker_series(lum: np.ndarray, fps: float) -> np.ndarray:
    """Per frame, % of the ever-lit pixels with 3+ flashes (opposing swings of FLASH_DELTA) in the second around it."""
    n = len(lum)
    ref, way = lum[0].copy(), np.zeros(lum[0].shape, np.int8)
    turns = np.zeros((n, *lum[0].shape), np.int16)
    for i in range(1, n):
        x = lum[i]
        dark = np.minimum(x, ref) < FLASH_DARK_MAX
        up, down = (x - ref >= FLASH_DELTA) & dark, (ref - x >= FLASH_DELTA) & dark
        turns[i] = (up & (way != 1)) | (down & (way != -1))
        way = np.where(up, 1, np.where(down, -1, way)).astype(np.int8)
        # the last extreme: it follows the light on, and waits for the turn back
        ref = np.where(up | down, x, np.where(way == 1, np.maximum(ref, x), np.where(way == -1, np.minimum(ref, x), ref)))
    total = np.cumsum(turns, axis=0, dtype=np.int16)
    half = max(1, round(fps / 2))
    lit = lum.max(axis=0) > 0.02
    out = np.zeros(n)
    if lit.any():
        for i in range(n):
            count = total[min(n - 1, i + half)] - total[max(0, i - half)]
            out[i] = 100.0 * (count[lit] >= 6).mean()
    return out


def _second_sum(steps: np.ndarray, fps: float) -> Tuple[float, int]:
    """The largest sum over any one second, and the index where that second starts."""
    c = np.concatenate([[0.0], np.cumsum(steps)])
    k = min(max(1, round(fps)), len(steps))
    sums = c[k:] - c[:-k]
    i = int(sums.argmax())
    return float(sums[i]), i


def _peaks(values: np.ndarray, over: np.ndarray, gap: int) -> List[int]:
    """The highest index of each run of *over*, runs closer than *gap* frames merged."""
    picks: List[int] = []
    last = -gap - 1
    for i in np.flatnonzero(over):
        if i - last > gap:
            picks.append(int(i))
        elif values[i] > values[picks[-1]]:
            picks[-1] = int(i)
        last = i
    return picks


def _tempo(series: np.ndarray, fps: float) -> Optional[float]:
    """Seconds between repeats of *series* (autocorrelation), None when nothing clearly repeats."""
    x = series - series.mean()
    n = len(x)
    if n < fps * 2 or x.std() < 2.0:
        return None
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    spec = np.abs(np.fft.rfft(x, size)) ** 2
    ac = np.fft.irfft(spec)[: n // 2] / np.arange(n, n - n // 2, -1)
    ac /= ac[0]
    below = np.flatnonzero(ac < 0)
    if not len(below):
        return None
    tail = ac[below[0]:]
    if not len(tail) or tail.max() < 0.5:
        return None
    first = next(i for i in range(len(tail)) if tail[i] >= 0.85 * tail.max()
                 and (i + 1 == len(tail) or tail[i] >= tail[i + 1]))  # the shortest period, not a multiple of it
    return float((below[0] + first) / fps)


def _jump_events(frames: np.ndarray, jump: np.ndarray, times: np.ndarray, fps: float, step: _Stepper) -> List[Dict]:
    n = len(jump)
    half = max(3, round(fps))
    hits = []
    for i in np.flatnonzero(jump >= JUMP_MIN):
        around = np.concatenate([jump[max(1, i - half):max(1, i - 1)], jump[i + 2:i + half]])
        # the 90th percentile, not the median: stepped animation holds most of its frames
        usual = float(np.percentile(around, 90)) if len(around) else 0.0
        if jump[i] >= JUMP_ALWAYS or jump[i] >= JUMP_RATIO * max(usual, 0.5):
            hits.append(int(i))
    events, skip, last = [], -1, -1
    for i in hits:
        if i <= skip:
            continue
        kind = "jump"
        for j in range(i + 1, min(n, i + BLIP_FRAMES + 1)):
            if step(frames[i - 1], frames[j])[1] < 0.3 * jump[i]:
                kind, skip = f"glitch ({j - i} odd frame{'s' if j - i > 1 else ''})", j
                break
        event = {"t": round(float(times[i]), 2), "kind": kind, "size": round(float(jump[i]))}
        if events and kind == "jump" == events[-1]["kind"] and i - last <= max(1, round(fps / 10)):
            if event["size"] > events[-1]["size"]:  # one change spread over a few frames
                events[-1] = event
        else:
            events.append(event)
        last = i
    return events


def _held(frames: np.ndarray, fps: float) -> Dict:
    """Whether the picture really changes every frame: stepped animation, doubled frames, freezes."""
    step = np.array([(np.abs(frames[i].astype(np.int16) - frames[i - 1]).max(-1) > STILL_STEP).mean() for i in range(1, len(frames))])
    fresh = np.flatnonzero(step > STILL_AREA) + 1
    out: Dict = {"new_pictures_per_s": round(len(fresh) / (len(step) / fps), 1)}
    edges = np.concatenate([[0], fresh, [len(frames)]])
    longest = int(np.diff(edges).argmax())
    hold = float(np.diff(edges)[longest] / fps)
    if hold >= 0.4:
        out["longest_freeze"] = {"t": round(float(edges[longest] / fps), 2), "seconds": round(hold, 2)}
    return out


def measure(frames: np.ndarray, fps: float, features: Optional[Sequence[str]] = None, start: float = 0.0) -> Timeline:
    """Every asked-for feature on *frames* (from `check_frames.video_frames`), plus the summary in words and numbers."""
    wanted = tuple(features or FEATURES)
    if unknown := [f for f in wanted if f not in FEATURES]:
        raise ValueError(f"unknown features {unknown}; there are {', '.join(FEATURES)}")
    if len(frames) < 2:
        raise ValueError("a timeline needs at least two frames")
    n = len(frames)
    times = start + np.arange(n) / fps
    series: Dict[str, np.ndarray] = {}
    summary: Dict = {}
    marks: Dict[str, List[float]] = {}

    if {"light", "flash", "flicker"} & set(wanted):
        lum = np.stack([linear_luminance(f).astype(np.float32) for f in frames])
        total = lum.mean(axis=(1, 2))
        light = np.sqrt(total / max(float(np.percentile(total, 95)), 1e-3))
        if "light" in wanted:
            series["light"] = 100 * light
            summary["light"] = {"low": round(float(100 * light.min())), "high": round(float(100 * light.max()))}
        if "flash" in wanted:
            k = max(1, round(fps / 10))
            swing = np.zeros(n)
            for d in range(1, min(k, n - 1) + 1):
                swing[d:] = np.maximum(swing[d:], np.abs(light[d:] - light[:-d]))
            series["flash"] = 100 * swing
            rate, at = _second_sum(np.abs(np.diff(light)), fps)
            biggest = float(100 * swing.max())
            word = next(word for limit, word in PULSE_WORDS if rate < limit)
            if word in ("flashy", "strobing") and biggest < GRADUAL:
                word = "flickering" if 100 * rate > FLICKER_PER_SWING * biggest else "pulsing"
            flash = {"character": word,
                     "swings_per_s": round(rate, 2), "busiest_second": round(float(times[at]), 2),
                     "biggest": round(biggest)}
            peaks = _peaks(series["flash"], series["flash"] >= FLASH_EVENT, k)
            if peaks:
                flash["big_swings"] = len(peaks)
                marks["flash"] = [float(times[i]) for i in peaks]
                flash["at"] = sorted(round(float(times[i]), 2) for i in sorted(peaks, key=lambda i: -swing[i])[:MAX_EVENTS])
            if period := _tempo(100 * light, fps):
                flash["repeats_every_s"] = round(period, 2)
            summary["flash"] = flash
        if "flicker" in wanted:
            series["flicker"] = _flicker_series(lum, fps)
            i = int(series["flicker"].argmax())
            summary["flicker"] = {"peak": round(float(series["flicker"][i]), 1), "at": round(float(times[i]), 2)}

    if _FLOW & set(wanted):
        step = _Stepper(*frames.shape[1:3])
        moves = np.array([(0.0, 0.0)] + [step(a, b) for a, b in zip(frames[:-1], frames[1:])])
        motion, jump = moves[:, 0] * fps, moves[:, 1]
        if "motion" in wanted:
            series["motion"] = motion
            summary["motion"] = {"typical": round(float(np.median(motion[1:])), 1),
                                 "fast": round(float(np.percentile(motion[1:], 95)), 1), **_held(frames, fps)}
        if "jump" in wanted:
            series["jump"] = jump
            events = _jump_events(frames, jump, times, fps, step)
            marks["jump"] = [e["t"] for e in events]
            summary["jumps"] = {"count": len(events), "typical_step": round(float(np.median(jump[1:])), 1),
                                "events": sorted(sorted(events, key=lambda e: -e["size"])[:MAX_EVENTS], key=lambda e: e["t"])}

    if "drift" in wanted:
        first = cv2.GaussianBlur(frames[0], (0, 0), 2).astype(np.float32)
        series["drift"] = np.array([
            100 * np.abs(first - g).mean() / max(float(first.mean() + g.mean()), 4.0)
            for g in (cv2.GaussianBlur(f, (0, 0), 2).astype(np.float32) for f in frames)])
        summary["drift"] = {"peak": round(float(series["drift"].max())), "end": round(float(series["drift"][-1]))}

    return Timeline(times, fps, {f: series[f] for f in FEATURES if f in series}, summary, marks, frames)


# ──────────────────────────────────────────────────────────────────────────────
# Showing
# ──────────────────────────────────────────────────────────────────────────────

def to_csv(tl: Timeline, max_rows: int = MAX_ROWS) -> str:
    """One row per frame, or per bin of frames past *max_rows*: flash, flicker and jump keep the bin's peak, the rest its mean."""
    n = len(tl.times)
    size = -(-n // max_rows)
    note = f"# each row = {size} frames ({size / tl.fps:.2f} s): peak of flash/flicker/jump, mean of the rest\n" if size > 1 else ""
    rows = ["t," + ",".join(tl.series)]
    for i in range(0, n, size):
        cells = [v[i:i + size].max() if f in ("flash", "flicker", "jump") else v[i:i + size].mean() for f, v in tl.series.items()]
        rows.append(f"{tl.times[i]:.2f}," + ",".join(f"{c:.1f}" for c in cells))
    return note + "\n".join(rows)


_SURFACE, _INK, _MUTED, _GRID = "#191919", "#efefef", "#9c9c9c", "#303030"
_LINE, _MARK = "#338ced", "#eb6263"
_FLOOR = {"light": 100.0, "flash": 50.0, "flicker": 20.0, "motion": 10.0, "jump": 30.0, "drift": 50.0}  # least y range: a calm clip must look calm


def chart(tl: Timeline, title: str = "", width: int = 1200) -> Image.Image:
    """A filmstrip over one row per feature, on a shared time axis; jumps and big flashes are marked."""
    pad, label, row, gap = 16, 172, 84, 14
    x0, x1 = label, width - pad
    n, h, w = tl.frames.shape[:3]
    tiles = max(4, min(12, round((x1 - x0) / (72 * w / h))))
    tw = (x1 - x0) / tiles
    th = round(tw * h / w)
    top = 40 + th + 14
    height = top + len(tl.series) * (row + gap) + 30
    img = Image.new("RGB", (width, height), _SURFACE)
    draw = ImageDraw.Draw(img)
    big, small = ImageFont.load_default(17), ImageFont.load_default(13)
    t0, t1 = float(tl.times[0]), float(tl.times[-1])

    def x_of(t: float) -> float:
        return x0 + (t - t0) / max(t1 - t0, 1e-6) * (x1 - x0)

    draw.text((pad, 10), title, fill=_INK, font=big)
    for i in range(tiles):  # each tile shows the moment at its centre
        frame = tl.frames[min(n - 1, int((i + 0.5) / tiles * n))]
        img.paste(Image.fromarray(frame).resize((int(tw) - 2, th), Image.LANCZOS), (round(x0 + i * tw), 40))

    bottom = top + len(tl.series) * (row + gap) - gap
    span = t1 - t0
    step = next((s for s in (0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300) if span / s <= 12), 600)
    for k in range(int(np.ceil(t0 / step)), int(t1 / step + 1e-6) + 1):
        x = x_of(k * step)
        draw.line([(x, top), (x, bottom)], fill=_GRID)
        draw.text((x, bottom + 6), f"{k * step:g}s", fill=_MUTED, font=small, anchor="ma")

    for r, (name, v) in enumerate(tl.series.items()):
        y0 = top + r * (row + gap)
        y1 = y0 + row
        high = max(_FLOOR[name], float(v.max()) * 1.05)
        draw.line([(x0, y1), (x1, y1)], fill=_MUTED)
        draw.text((pad, y0), name, fill=_INK, font=big)
        words, line, y = UNITS[name].split(), "", y0 + 24
        for word in [*words, None]:
            if word is None or draw.textlength(f"{line} {word}", font=small) > label - pad - 16:
                draw.text((pad, y), line, fill=_MUTED, font=small)
                line, y = word or "", y + 16
            else:
                line = f"{line} {word}".strip()
        draw.text((x0 - 6, y0), f"{high:.0f}", fill=_MUTED, font=small, anchor="ra")
        draw.text((x0 - 6, y1), "0", fill=_MUTED, font=small, anchor="rs")
        pts = [(x_of(t), y1 - min(max(val, 0) / high, 1) * row) for t, val in zip(tl.times, v)]
        draw.line(pts, fill=_LINE, width=2, joint="curve")
        for t in tl.marks.get(name, []):
            i = int(np.abs(tl.times - t).argmin())
            x, yy = pts[i]
            draw.ellipse([x - 4, yy - 4, x + 4, yy + 4], fill=_MARK, outline=_SURFACE)
    return img


def timeline(media: Union[str, Path], features: Optional[Sequence[str]] = None, *, fps: Optional[float] = None,
             width: int = ANALYSIS_WIDTH, span: Optional[Sequence[float]] = None) -> Timeline:
    """Measure a video file. *fps* thins the frames (default every frame; under ~12 a strobe slips between them),
    *width* is the resolution it is judged at, *span* = [start, end] in seconds."""
    frames, rate = video_frames(media, width, fps=fps, span=span)
    return measure(frames, rate, features, start=span[0] if span else 0.0)


def _cli() -> None:
    p = argparse.ArgumentParser(prog="python -m wzrd.timeline", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("media")
    p.add_argument("--features", nargs="+", choices=FEATURES)
    p.add_argument("--fps", type=float, help="analysis rate (default: every frame)")
    p.add_argument("--width", type=int, default=ANALYSIS_WIDTH)
    p.add_argument("--span", type=float, nargs=2, metavar=("START", "END"))
    p.add_argument("--chart", help="write the chart here (.jpg / .png)")
    p.add_argument("--csv", help="write every analysed frame here")
    a = p.parse_args()
    tl = timeline(a.media, a.features, fps=a.fps, width=a.width, span=a.span)
    if a.chart:
        chart(tl, Path(a.media).name).save(a.chart, quality=90)
    if a.csv:
        Path(a.csv).write_text(to_csv(tl, max_rows=len(tl.times)) + "\n")
    print(json.dumps(tl.summary, indent=2))


if __name__ == "__main__":
    _cli()
