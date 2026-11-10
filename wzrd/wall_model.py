"""
What the audience will see: projector light on the real wall, before it gets there.

**The physics isn't here.** It has one definition, `render-core/src/shaders/wall_model.wgsl`,
shared with the engine's Design room and `--still`, and its dials are
`render-core/src/wall_model.rs`. This module runs that shader through
`render-core --simulate` (its own windowless process: no app needed, and it can't
disturb a running show), and adds what isn't physics: fitting inputs to the frame,
placing a clip, the report on where the light went, the comparison sheet.

What each surface photo is for:

    lit      the wall under the projector's full white (or, second best, daylight):
             the albedo.
    ambient  an undarkened photo: the albedo when there is no lit photo.
    dark     the wall at night: the room light. Histogram-processed, not a
             measurement, so the albedo only as a last resort.

Any one of them is enough; the reply says which did what.

Usage::

    python -m wzrd.wall_model light.png --lit surface_lit.png --dark surface.png -o wall.jpg
    python -m wzrd.wall_model light.mp4 --lit surface_lit.png -o wall.mp4
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from .utils import (
    VideoWriter,
    conform_to_size,
    get_video_info,
    is_video,
    iter_video_frames,
    srgb_decode as decode,
    srgb_encode as encode,
    uncrop_array_to_size,
)

PathLike = Union[str, Path]

REPO = Path(__file__).resolve().parents[1]
SHADERS = [REPO / "render-core/src/shaders" / name for name in ("wall_model.wgsl", "wall_simulate.wgsl")]

LIT_LUMA = 0.01            # sent luminance (linear) above which a pixel counts as lit: sRGB ≈ 25
LOW_TRANSFER = 0.4         # a region returning less than this of what it gets reads as lost
LOSS_WARN = 0.15           # share of the light whose loss is worth saying out loud
SAME_AS_DARK = 10          # sRGB levels within which media counts as showing the dark photo
STATS_FRAMES = 16          # frames of a video the report is measured on
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def engine_binary() -> Path:
    return Path(os.environ.get("WZRD_RENDER_CORE") or REPO / "render-core" / "target" / "release" / "render-core")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def luminance(linear: np.ndarray) -> np.ndarray:
    return linear @ LUMA


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
def _rgb(path_or_array: Union[PathLike, np.ndarray, None]) -> Optional[np.ndarray]:
    if path_or_array is None:
        return None
    if isinstance(path_or_array, np.ndarray):
        return path_or_array
    return np.asarray(Image.open(path_or_array).convert("RGB"))


def _fit(rgb: Optional[np.ndarray], size: Tuple[int, int]) -> Optional[np.ndarray]:
    """A photo in the model's frame: the aspect rule for photos into a canvas."""
    if rgb is None or (rgb.shape[1], rgb.shape[0]) == size:
        return rgb
    return np.asarray(conform_to_size(Image.fromarray(rgb), size))


class WallModel:
    """One wall under one calibration: a `render-core --simulate` process, fed one frame
    at a time. `close()` ends it (or use `with`)."""

    def __init__(
        self,
        lit: Union[PathLike, np.ndarray, None] = None,
        dark: Union[PathLike, np.ndarray, None] = None,
        ambient: Union[PathLike, np.ndarray, None] = None,
        regions: Optional[Dict[str, np.ndarray]] = None,
        labels: Optional[Dict[str, str]] = None,
        calibration: Optional[dict] = None,
        size: Optional[Tuple[int, int]] = None,
        target: Optional[List[str]] = None,
        correction: float = 0.0,
    ):
        """
        Args:
            lit, dark, ambient: The surface photos, paths or RGB arrays. At least one.
            regions: {region id: mask float32 HW 0-1}. Light only lands on these, as
                in the engine; without them it lands everywhere.
            labels: {region id: the operator's name}, for reports and `region_gain`.
            calibration: The dials (`Calibration` in `render-core/src/wall_model.rs`);
                anything left out takes its default. The engine refuses bad ones: ValueError.
            size: (width, height) of the frame, default the first photo's.
            target: Region ids this media is for: light lands only on them.
            correction: The Wall correction master (0..1), as the projector applies it:
                the light divided by the wall's blurred albedo^correction. The report's
                `delta_e` still judges against the uncorrected light on a neutral wall.
        """
        if not 0.0 <= correction <= 1.0:
            raise ValueError(f"correction is {correction}, not 0..1")
        self.correction = float(correction)
        self.calibration = dict(calibration or {})
        self.labels = labels or {}
        photos = {"lit": _rgb(lit), "ambient": _rgb(ambient), "dark": _rgb(dark)}
        first = next((p for p in photos.values() if p is not None), None)
        if first is None:
            raise ValueError("the wall model needs a surface photo: lit, ambient or dark")
        self.size = tuple(size) if size else (first.shape[1], first.shape[0])
        photos = {k: _fit(p, self.size) for k, p in photos.items()}
        self.regions = {rid: self._fit_mask(m) for rid, m in (regions or {}).items()}
        self.dark_photo = photos["dark"]
        self._albedo_photo = next(photos[k] for k in ("lit", "ambient", "dark") if photos[k] is not None)
        self.notes = self._notes(photos)
        self._process = None
        self._tmp = tempfile.mkdtemp(prefix="wzrd_wall_")
        try:
            self._start(photos, target)
        except Exception:
            self.close()
            raise

    def _start(self, photos: dict, target: Optional[List[str]]) -> None:
        binary = engine_binary()
        if not binary.is_file():
            raise RuntimeError(f"no engine at {binary}: build it (cargo build --release in render-core/), "
                               f"or set WZRD_RENDER_CORE")
        if SHADERS[0].is_file() and max(p.stat().st_mtime for p in SHADERS) > binary.stat().st_mtime:
            self.notes.append("the wall model's shader is newer than the engine binary, so this ran the old "
                              "physics: rebuild (cargo build --release in render-core/)")
        tmp = Path(self._tmp)
        # The manifest's shape: render-core/src/simulate.rs module docs, the source of truth.
        manifest: dict = {"width": self.size[0], "height": self.size[1], "calibration": self.calibration,
                          "gate": target, "regions": [], "correction": self.correction}
        for key, photo in photos.items():
            if photo is not None:
                manifest[key] = str(tmp / f"{key}.png")
                Image.fromarray(photo).save(manifest[key], compress_level=0)
        for i, (rid, mask) in enumerate(self.regions.items()):
            path = tmp / f"mask_{i}.png"
            Image.fromarray(np.clip(mask * 255 + 0.5, 0, 255).astype(np.uint8)).save(path, compress_level=0)
            manifest["regions"].append({"id": rid, "label": self.labels.get(rid), "mask": str(path)})
        (tmp / "manifest.json").write_text(json.dumps(manifest))

        self._log = open(tmp / "engine.log", "w+b")
        command = [str(binary), "--simulate", "--manifest", str(tmp / "manifest.json")]
        if shutil.which("nice"):  # it may run beside a projector, and it shares that GPU
            command = ["nice", "-n", "10", *command]
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            env={**os.environ, "RUST_LOG": "error"},
        )
        header = self._process.stdout.readline()
        if not header:
            self._process.wait()
            self._log.seek(0)
            raise ValueError(self._log.read().decode(errors="replace").strip().removeprefix("Error: ") or
                             f"render-core --simulate exited with {self._process.returncode}")
        info = json.loads(header)
        self.wall_luma = info["wall_luma"]
        self.reflectance_from = info["albedo_from"]
        self.room_from = info["room_from"]
        self.room = self._read()

    def close(self) -> None:
        if self._process is not None:
            self._process.stdin.close()
            self._process.stdout.close()
            self._process.wait()
            self._process = None
            self._log.close()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def __enter__(self) -> "WallModel":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_tmp", None):
            self.close()

    def _read(self) -> np.ndarray:
        w, h = self.size
        raw = self._process.stdout.read(w * h * 8)
        if len(raw) != w * h * 8:
            self._process.wait()
            self._log.seek(0)
            raise RuntimeError(f"render-core --simulate stopped: {self._log.read().decode(errors='replace').strip()}")
        return np.frombuffer(raw, dtype="<f2").reshape(h, w, 4)[..., :3].astype(np.float32)

    def _fit_mask(self, mask: np.ndarray) -> np.ndarray:
        w, h = self.size
        mask = mask.astype(np.float32)
        return mask if mask.shape[:2] == (h, w) else uncrop_array_to_size(mask, (w, h))

    def _notes(self, photos: dict) -> List[str]:
        notes = []
        if photos["lit"] is None and photos["ambient"] is None:
            notes.append("albedo from the dark photo alone: it is histogram-processed, so material "
                         "differences are rough; pin a lit photo for a real prediction")
        elif photos["lit"] is None:
            notes.append("albedo from the ambient photo: room light, not the projector's")
        if photos["lit"] is not None and photos["ambient"] is not None and self._same_lighting(photos):
            notes.append("the lit and ambient photos have the same lighting, so the lit one isn't a "
                         "projector-white shot: sun, shade and sky reflections on glass read as albedo. "
                         "Use region_gain for glass and glossy surfaces, or shoot the wall under white")
        return notes

    def _same_lighting(self, photos: dict) -> bool:
        """The ratio of two photos of one wall in one light is flat, whatever the exposure."""
        small = (self.size[0] // 8, self.size[1] // 8)
        a, b = (cv2.resize(decode(photos[k]), small, interpolation=cv2.INTER_AREA) for k in ("lit", "ambient"))
        la, lb = luminance(a), luminance(b)
        ok = (la > 0.01) & (lb > 0.01)
        return bool(ok.mean() > 0.2 and np.std(np.log(la[ok] / lb[ok])) < 0.05)

    # -- per frame ------------------------------------------------------------
    def place(self, frame: np.ndarray, box: Optional[List[int]] = None) -> np.ndarray:
        """A frame of media in the model's frame. With *box* (a region's `source_box`,
        which may reach past the canvas) it is fitted to the box, as the engine does a
        region clip; without, the model's crop is undone (D8), never stretched."""
        w, h = self.size
        if box is None:
            return frame if frame.shape[:2] == (h, w) else uncrop_array_to_size(frame, (w, h))
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        fitted = cv2.resize(frame, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        out = np.zeros((h, w, 3), dtype=np.uint8)
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if cx1 > cx0 and cy1 > cy0:
            out[cy0:cy1, cx0:cx1] = fitted[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        return out

    def render(self, light: np.ndarray, measure: bool = True) -> "WallFrame":
        """Projector signal (RGB uint8, in the model's frame) → what the audience sees.
        *measure* also brings back what a report needs, at a few times the cost."""
        self._process.stdin.write(bytes([1 if measure else 0]) + np.ascontiguousarray(light).tobytes())
        self._process.stdin.flush()
        seen = self._read()
        frame = WallFrame(view=encode(seen), seen=seen, room=self.room)
        if measure:
            frame.ideal, frame.intended, frame.sent, frame.reflected = (self._read() for _ in range(4))
        return frame


@dataclass
class WallFrame:
    view: np.ndarray                     # what the audience sees, sRGB uint8
    seen: np.ndarray                     # the same, linear
    room: np.ndarray                     # the unlit wall, linear
    ideal: Optional[np.ndarray] = None   # the same light on a perfect neutral wall, linear
    intended: Optional[np.ndarray] = None  # the light as authored, linear
    sent: Optional[np.ndarray] = None    # after the gate: what reaches the wall, linear
    reflected: Optional[np.ndarray] = None  # the projector's part of what comes back, linear


def _half(arr: np.ndarray) -> np.ndarray:
    return cv2.resize(arr, (arr.shape[1] // 2, arr.shape[0] // 2), interpolation=cv2.INTER_AREA)


def delta_e_map(frame: WallFrame) -> np.ndarray:
    """ΔE (CIE76) per pixel between what was seen and the intent: the same light on
    a perfect neutral wall. Half resolution. So it isolates what the wall changes."""
    return np.linalg.norm(
        cv2.cvtColor(_half(np.clip(frame.ideal, 0, 1)), cv2.COLOR_LRGB2Lab)
        - cv2.cvtColor(_half(np.clip(frame.seen, 0, 1)), cv2.COLOR_LRGB2Lab), axis=-1)


class _Report:
    """Where the light went, over the frames it is shown."""

    def __init__(self, model: WallModel):
        self.model = model
        self.masks = {rid: _half(m) for rid, m in model.regions.items()}
        self.frames = 0
        self.intended = self.sent = self.returned = 0.0
        self.lit_px = self.total_px = 0.0
        self.de = 0.0
        self.rows = {rid: dict(sent=np.zeros(3), returned=np.zeros(3), returned_lit=0.0, room=0.0, de=0.0, lit=0.0) for rid in self.masks}

    def add(self, frame: WallFrame) -> None:
        intended, sent = _half(frame.intended), _half(frame.sent)
        reflected, room = _half(frame.reflected), _half(frame.room)
        de = delta_e_map(frame)
        lit = luminance(intended) > LIT_LUMA
        self.frames += 1
        self.intended += float(luminance(intended).sum())
        self.sent += float(luminance(sent).sum())
        self.returned += float(luminance(reflected).sum())
        self.lit_px += float(lit.sum())
        self.total_px += float(lit.size)
        self.de += float(de[lit].sum())
        for rid, mask in self.masks.items():
            row, weight = self.rows[rid], mask[..., None]
            row["sent"] += (sent * weight).sum(axis=(0, 1))
            row["returned"] += (reflected * weight).sum(axis=(0, 1))
            lit_here = mask * lit
            row["returned_lit"] += float((luminance(reflected) * lit_here).sum())
            row["room"] += float((luminance(room) * lit_here).sum())
            row["de"] += float((de * lit_here).sum())
            row["lit"] += float(lit_here.sum())

    def result(self) -> dict:
        if self.intended <= 0:
            return {"lit_fraction": 0.0, "note": "no light: the media is black"}
        out = {
            "lit_fraction": round(self.lit_px / max(self.total_px, 1), 3),
            "efficiency": round(self.returned / self.intended, 2),
            "delta_e": round(self.de / max(self.lit_px, 1), 1),
        }
        warnings = []
        if self.masks:
            outside = max(1 - self.sent / self.intended, 0)
            out["outside_regions"] = round(outside, 3)
            if outside >= LOSS_WARN:
                warnings.append(f"{outside:.0%} of the light falls outside the regions and never reaches the wall")
            rows = []
            for rid, row in self.rows.items():
                sent, returned = float(row["sent"] @ LUMA), float(row["returned"] @ LUMA)
                if sent / self.intended < 0.01:
                    continue
                transfer = returned / max(sent, 1e-6)
                share = sent / self.intended
                rows.append({
                    "region": rid, "label": self.model.labels.get(rid),
                    "light_share": round(share, 3),
                    "returned_share": round(returned / max(self.returned, 1e-6), 3),
                    "transfer": round(transfer, 2),
                    "rgb": [round(float(r / max(s, 1e-6)), 2) for r, s in zip(row["returned"], row["sent"], strict=True)],
                    "over_room": round(row["returned_lit"] / max(row["room"], 1e-6), 1),
                    "delta_e": round(row["de"] / max(row["lit"], 1), 1),
                })
                if transfer < LOW_TRANSFER and share >= LOSS_WARN:
                    name = self.model.labels.get(rid) or rid
                    warnings.append(f"{share:.0%} of the light lands on {name}, which returns {transfer:.2f} of it: "
                                    f"it will read much dimmer than it looks")
            out["regions"] = sorted(rows, key=lambda r: -r["light_share"])
        if warnings:
            out["warnings"] = warnings
        return out


def still_has_surface(light: np.ndarray, model: WallModel) -> bool:
    """Does this "projector light" still show the wall? Sending the wall's own picture
    lights the whole building: the wrong input, not a look. A render still matches the
    dark photo it was made on over much of the frame, where real light is black; with
    no dark photo, it correlates with the wall's albedo instead."""
    small = (160, max(2, 160 * model.size[1] // model.size[0]))
    media = cv2.resize(light, small, interpolation=cv2.INTER_AREA)
    if model.dark_photo is not None:
        dark = cv2.resize(model.dark_photo, small, interpolation=cv2.INTER_AREA)
        close = np.abs(media.astype(np.float32) - dark).mean(axis=-1) < SAME_AS_DARK
        return bool((close & (media.max(axis=-1) > SAME_AS_DARK)).mean() > 0.3)
    a = luminance(decode(media))
    b = luminance(decode(cv2.resize(model._albedo_photo, small, interpolation=cv2.INTER_AREA)))
    if (a > LIT_LUMA).mean() < 0.4 or a.std() < 1e-4 or b.std() < 1e-4:
        return False
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) > 0.6


def compare_sheet(light: np.ndarray, frame: WallFrame, panel_width: int = 768) -> np.ndarray:
    """Three panels side by side: sent light, on the wall, where the wall changed it."""
    panel_h = panel_width * light.shape[0] // light.shape[1]
    resize = lambda a: cv2.resize(a, (panel_width, panel_h), interpolation=cv2.INTER_AREA)  # noqa: E731
    de = np.clip(delta_e_map(frame) / 40.0 * 255, 0, 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(de, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    panels = [resize(light).copy(), resize(frame.view).copy(), resize(heat).copy()]
    for panel, title in zip(panels, ("sent", "on the wall", "changed by the wall (dE, 40 = white)"), strict=True):
        cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack(panels)


# ---------------------------------------------------------------------------
# Media
# ---------------------------------------------------------------------------
def simulate(
    media: PathLike,
    model: WallModel,
    output_path: PathLike,
    box: Optional[List[int]] = None,
    compare_path: Optional[PathLike] = None,
    crf: int = 18,
    codec: str = "libx264",
) -> dict:
    """Projector light (a still or a video) → what the audience sees, as a file of the
    same kind, plus the report on where the light went.

    Args:
        media: The projector light: black where nothing is sent.
        model: The wall.
        output_path: The simulated view.
        box: Where the media plays, for a region clip (see `WallModel.place`).
        compare_path: A still also writes `compare_sheet` here. Ignored for a video.
        crf, codec: Video only.

    Returns:
        {"path", "kind", "report"} plus `compare`, or `frames`.
    """
    media = Path(media)
    if is_video(media):
        return _simulate_video(media, model, output_path, box, crf, codec)
    light = model.place(np.asarray(Image.open(media).convert("RGB")), box)
    frame = model.render(light)
    Image.fromarray(frame.view).save(output_path, **_image_args(output_path))
    report = _Report(model)
    report.add(frame)
    out = {"path": str(output_path), "kind": "image", "report": report.result()}
    if still_has_surface(light, model):
        out["report"].setdefault("warnings", []).append(_SURFACE_WARNING)
    if compare_path is not None:
        Image.fromarray(compare_sheet(light, frame)).save(compare_path, **_image_args(compare_path))
        out["compare"] = str(compare_path)
    return out


_SURFACE_WARNING = "this media still shows the wall's own picture, so the whole building lights up: subtract it first"


def simulate_frames(frames: List[np.ndarray], model: WallModel, box: Optional[List[int]] = None) -> Tuple[List[np.ndarray], dict]:
    """A few frames of projector light (RGB uint8) → what the audience sees, each in the
    model's frame, plus one report over all of them: a sheet's worth, no file."""
    report, views, warned = _Report(model), [], False
    for raw in frames:
        light = model.place(raw, box)
        frame = model.render(light)
        report.add(frame)
        views.append(frame.view)
        warned = warned or still_has_surface(light, model)
    result = report.result()
    if warned:
        result.setdefault("warnings", []).append(_SURFACE_WARNING)
    return views, result


def _image_args(path: PathLike) -> dict:
    return {"quality": 92} if str(path).lower().endswith((".jpg", ".jpeg", ".webp")) else {}


def _simulate_video(media: Path, model: WallModel, output_path: PathLike, box, crf: int, codec: str) -> dict:
    _, _, fps, frame_count = get_video_info(media)
    every = max(1, (frame_count or 240) // STATS_FRAMES)
    report = _Report(model)
    frames, warned = 0, False
    w, h = model.size
    with VideoWriter(output_path, w, h, fps, crf=crf, codec=codec) as writer:
        for fn, raw in iter_video_frames(media):
            light = model.place(raw, box)
            measure = (fn - 1) % every == 0
            frame = model.render(light, measure)
            writer.write(frame.view)
            if measure:
                report.add(frame)
                warned = warned or still_has_surface(light, model)
            frames = fn
    result = report.result()
    if warned:
        result.setdefault("warnings", []).append(_SURFACE_WARNING)
    return {"path": str(output_path), "kind": "video", "frames": frames, "fps": fps, "report": result}


def _cli() -> None:
    import argparse

    p = argparse.ArgumentParser(prog="python -m wzrd.wall_model", description=__doc__.split("\n\n")[0])
    p.add_argument("media", help="projector light: a still or a video")
    p.add_argument("--lit", help="the wall under white")
    p.add_argument("--dark", help="the wall at night")
    p.add_argument("--ambient", help="an undarkened photo of the wall")
    p.add_argument("-o", "--output", required=True, help="the simulated view")
    p.add_argument("--compare", help="a still also writes a sent / wall / changed sheet here")
    p.add_argument("--calibration", help="JSON: the dials (Calibration in render-core/src/wall_model.rs)")
    p.add_argument("--correction", type=float, default=0.0, help="the Wall correction master, 0..1")
    args = p.parse_args()
    calibration = json.loads(args.calibration) if args.calibration else None
    with WallModel(lit=args.lit, dark=args.dark, ambient=args.ambient, calibration=calibration,
                   correction=args.correction) as model:
        print(json.dumps(simulate(args.media, model, args.output, compare_path=args.compare), indent=2))


if __name__ == "__main__":
    _cli()
