"""Media tools: let the agent SEE what it made, and stitch segments together.

`view_media` is the one way to look. Images come back downscaled; anything that moves
comes back as one contact sheet per item, each frame stamped with its time: a video
file, or a shader rendered offscreen by the engine (`layer:<id>` a design layer,
`effect:<id>` a generator on its own, `design` the whole design scene; `stills.py`).
`on_wall` puts the same frames through the engine's wall model on the show's surface
photos (`light_tools.show_wall`, `wzrd.wall_model.simulate_frames`): what the audience
sees, with the report on where the light went.
"""

from __future__ import annotations

import asyncio
import glob
import io
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Union

import numpy as np
from fastmcp import Context
from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image

from . import identity, jobs, library, project
from .file_io import resolve_input_async
from ._text_result import compact_json
from .server import tool

_MAX_ITEMS = 6
_MAX_FRAMES = 12
_SHADER_SPAN = 10.0     # s: a shader's default moments spread over this
_SHADER_MAX_AT = 60.0   # s: a memory shader is simulated from 0 up to its last moment
_FILM_SPAN, _FILM_FPS = 4.0, 30.0  # check_frames on a shader: seconds and rate it films by default
_FILM_MAX = 240         # its frames per call: `--still` takes ~0.15 s each, whatever their size
_LIT_SRGB = 25          # a pixel above this (any channel) gives light: wall_model.LIT_LUMA


def _jpeg(img, max_side: int) -> bytes:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return buf.getvalue()


@dataclass
class _Look:
    """One item's frames before the sheet: the light, when each frame is, how to say it."""
    caption: str
    frames: list[np.ndarray]                 # RGB uint8, projector light (or the raw file)
    times: list[Optional[float]]             # seconds, None for a still image
    box: Optional[list[float]] = None        # uv crop of the wall view (and of `frames` if shader)
    shader: bool = False                     # rendered by the engine: full canvas, already placed
    full: Optional[list[np.ndarray]] = None  # a shader's uncropped frames: the wall view needs the canvas
    lines: list[str] = field(default_factory=list)


def _moments(at: Optional[list[float]], frames: int, span: float) -> list[float]:
    if at:
        return sorted({round(float(t), 3) for t in at})[:_MAX_FRAMES]
    n = max(1, min(frames, _MAX_FRAMES))
    return [round(span * (i + 1) / n, 2) for i in range(n)]


def _video_look(path: str, at: Optional[list[float]], frames: int) -> _Look:
    """The frames at `at` (seconds), else `frames` evenly spaced from first to last."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ToolError(f"cannot open video {path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if at:
            picks = sorted({min(max(round(t * fps), 0), total - 1) for t in at})[:_MAX_FRAMES]
        else:
            n = max(1, min(frames, total, _MAX_FRAMES))
            picks = [round(i * (total - 1) / max(1, n - 1)) for i in range(n)]
        tiles, times = [], []
        for idx in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                tiles.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                times.append(idx / fps)
    finally:
        cap.release()
    if not tiles:
        raise ToolError(f"no decodable frames in {path}")
    caption = f"{path} — video {w}x{h}, {total / fps:.1f}s @ {fps:.0f} fps"
    if at and max(at) > (total - 1) / fps + 1e-3:
        caption += " (moments past its end show the last frame)"
    return _Look(caption, tiles, times)


def _image_look(path: str) -> _Look:
    from PIL import Image as PILImage

    with PILImage.open(path) as img:
        return _Look(f"{path} — image {img.width}x{img.height}", [np.asarray(img.convert("RGB"))], [None])


# -- shaders -------------------------------------------------------------------
_SHADER_REFS = ("layer:", "effect:")
_AUDIO_BANDS = ("low", "mid", "high")
_CLIP_EXTS = {".mov", ".png", ".jpg", ".jpeg"}


def _is_shader_ref(ref: str) -> bool:
    return ref == "design" or ref.startswith(_SHADER_REFS)


def _check_audio(audio: dict) -> None:
    bad = [k for k, v in audio.items() if k not in _AUDIO_BANDS or not isinstance(v, (int, float)) or not 0 <= v <= 1]
    if bad:
        raise ToolError(f"audio= takes levels 0..1 for low, mid and high, e.g. {{\"low\": 1}}; got {bad}")


def _clip_input(inputs: list[dict]) -> Optional[str]:
    """The image input a clip effect needs a clip on (an `image` with no default)."""
    return next((i.get("name") for i in inputs if i.get("type") == "image" and i.get("default") is None), None)


_OFFLINE = "the app is closed (no live engine): rendered from the open show's scene.json on disk and the effects library"


async def _design_scene() -> tuple[dict, str, bool]:
    """The design scene, its folder, and whether a live engine answered. With no engine
    (the app closed), the open show's `scene.json` from disk."""
    from .compat import normalize_scene
    from .engine_tools import _client

    try:
        state = await _client.request("scene.getState", {"leg": "design"})
        return normalize_scene(json.loads(state["json"])), state.get("scene_dir") or "", True
    except ToolError:
        show = project.active_show()
        if _client._conn is not None or not show:  # the engine refused, or there is nothing to fall back on
            raise
    folder = project.project_dir(show)
    try:
        text = (folder / "scene.json").read_text()
    except FileNotFoundError:
        text = "{}"
    try:
        return normalize_scene(json.loads(text)), str(folder), False
    except ValueError as exc:
        raise ToolError(f"the app is closed and {folder / 'scene.json'} isn't valid JSON: {exc}") from exc


async def _describe(name: str, live: bool, scene_dir: str) -> dict:
    from . import stills
    from .engine_tools import _client

    if live:
        return await _client.request("effect.describe", {"name": name})
    try:
        return await asyncio.to_thread(stills.library_descriptor, name, scene_dir)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


async def _shader_look(ref: str, moments: list[float], clip: Optional[str] = None,
                       params: Optional[dict] = None, audio: Optional[dict] = None,
                       region: Optional[str] = None, cost: bool = False) -> _Look:
    """`layer:<id>`, `effect:<id>` or `design`, rendered by `render-core --still` at
    `moments` as the projector signal (surface 0). *clip* feeds a clip effect's image;
    *params* sets an `effect:` ref's dials (a layer's `params` shape), the rest default;
    *region* puts an `effect:` ref on that target alone (else every region);
    *audio* = the band levels it hears ({low, mid, high}, a missing band 0), None = all at 1;
    *cost* reads the GPU cost window too."""
    from . import stills
    from .deck_rows import select_for
    from .engine_tools import _MEMORY_GLOSS, _is_generator

    if max(moments) > _SHADER_MAX_AT:
        raise ToolError(f"{ref}: moments go up to {_SHADER_MAX_AT:.0f} s (a memory shader is simulated from 0 up to the last one)")
    scene, scene_dir, live = await _design_scene()
    layers = scene.get("layers") or []
    post, drop, box = False, stills.FADERS, None
    if ref == "design":
        if not layers:
            raise ToolError("design: the design scene has no layers yet")
        chosen, post, drop = layers, True, ()
        what = f"the design scene ({len(layers)} layers)"
    elif ref.startswith("layer:"):
        from .engine_tools import _layer_id, _layer_labels, _no_layer

        labels = _layer_labels(scene_dir)  # the operator's names for layers: "layer:Main" works too
        lid = _layer_id(ref[len("layer:"):], layers, labels)
        layer = next((lay for lay in layers if lay.get("id") == lid), None)
        if layer is None:
            raise ToolError(f"{ref}: {_no_layer(ref[len('layer:'):], layers, labels)}")
        chosen, box = [layer], stills.target_box(layer, scene, scene_dir)
        what = f"layer '{lid}' ({layer.get('effect')} on {json.dumps(layer.get('select'))}, faders ignored)"
    else:
        name = ref[len("effect:"):]
        try:
            described = await _describe(name, live, scene_dir)
        except ToolError as exc:
            raise ToolError(f"{ref}: {exc}") from exc
        inputs = described.get("inputs") or []
        dials = f"dials {json.dumps(params)}, the rest default" if params else "default dials"
        on = f"on {region}" if region else "on every region"
        layer = {"id": f"view_{name}", "select": select_for(region) if region else {"all": True}, "effect": name}
        if _is_generator(inputs):  # it makes its own picture: a clip= is for the clip effects in the call
            layer["params"] = dict(params or {})
            what = f"generator '{name}' {on}, {dials}"
        else:
            if not clip:
                raise ToolError(f"{ref} is a clip effect: it needs a clip. Pass clip= (a HAP/DXV .mov or a PNG/JPEG "
                                f"still) to see it run over one")
            source = str(Path(await resolve_input_async(clip)).resolve())
            if Path(source).suffix.lower() not in _CLIP_EXTS:
                raise ToolError(f"clip= {clip}: the engine plays HAP/DXV .mov clips and PNG/JPEG stills; "
                                f"make_playable converts a video first")
            placed = {"clip": source, "placement": "bounds" if region else "canvas", "fit": "fill"}
            layer["params"] = {**(params or {}), _clip_input(inputs) or "image": placed}
            what = f"clip effect '{name}' over {Path(source).name} ({'its box' if region else 'whole frame'}) {on}, {dials}"
        chosen = [layer]
        box = stills.target_box(layer, scene, scene_dir) if region else None
    try:
        report = await stills.render(
            stills.piece(scene, chosen, scene_dir, drop=drop, post=post), scene_dir, moments,
            effects=stills.effects_root(scene_dir, stills.effect_names(chosen)), surface=0.0,
            audio=None if audio is None else tuple(float(audio.get(b, 0)) for b in _AUDIO_BANDS), cost=cost)
    except stills.StillFailed as exc:
        raise ToolError(f"{ref}: {exc}") from exc
    frames = [np.asarray(stills.crop(im, box)) for im in report["images"]]
    times = [s.get("at") for s in report.get("stills") or []]
    heard = ("audio pinned at its peak" if audio is None else
             "audio " + ", ".join(f"{b} {float(audio.get(b, 0)):g}" for b in _AUDIO_BANDS) + " (hits on the bands above 0)")
    look = _Look(f"{ref} — {what}, rendered offscreen at ½ res with {heard}"
                 + (", cropped to its box" if box else ""), frames, times, box=box, shader=True)
    look.full = [np.asarray(im) for im in report["images"]]
    if not live:
        look.lines.append(_OFFLINE)
    lit = [float((f.max(axis=-1) > _LIT_SRGB).mean()) for f in frames]
    look.lines.append("lit (share of the " + ("box" if box else "canvas") + " giving light): "
                      + " · ".join(f"{t:g}s {v:.0%}" for t, v in zip(times, lit)))
    if cost:
        ms = (report.get("gpu_ms") or {}).get("total")
        look.lines.append(f"gpu cost: ~{ms:g} ms a frame for what this sheet shows, at full res (median of 90 frames, "
                          "audio as above; a rough band, it drifts with the GPU's clock; a 60 fps frame has 16.7 ms)"
                          if ms is not None else "gpu cost: not measured (this GPU has no timestamp queries)")
    for lid, stats in (report.get("memory_stats") or {}).items():
        d = stats.get("diagnosis")
        if d:
            gloss = _MEMORY_GLOSS.get(d, "unknown diagnosis").replace("10 s", f"{max(moments):g} s")  # the film's span
            look.lines.append(f"memory '{lid}': {d} — {gloss}")
    look.lines += [f"warning: {w}" for w in report.get("warnings") or []]
    return look


# -- the sheet -----------------------------------------------------------------
def _sheet(tiles: list[np.ndarray], times: list[Optional[float]], width: int) -> bytes:
    """Tiles left→right, top→bottom, each stamped with its time, `width` px wide."""
    import cv2
    from PIL import Image as PILImage

    cols = 3 if len(tiles) > 4 else 2 if len(tiles) > 1 else 1
    rows = -(-len(tiles) // cols)
    tw = max(1, width // cols)
    th = max(1, round(tw * tiles[0].shape[0] / tiles[0].shape[1]))
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for i, (tile, t) in enumerate(zip(tiles, times)):
        tile = cv2.resize(np.ascontiguousarray(tile), (tw, th), interpolation=cv2.INTER_AREA)
        if t is not None:
            scale = max(0.5, th / 300)
            cv2.putText(tile, f"{t:g}s", (8, int(28 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (0, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
        r, c = divmod(i, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
    buf = io.BytesIO()
    PILImage.fromarray(sheet).save(buf, "JPEG", quality=82)
    return buf.getvalue()


def _still(frame: np.ndarray, max_side: int) -> bytes:
    from PIL import Image as PILImage

    return _jpeg(PILImage.fromarray(frame), max_side)


def _wall_lines(report: dict, wall) -> list[str]:
    numbers = {k: report[k] for k in ("lit_fraction", "efficiency", "delta_e", "outside_regions") if k in report}
    text = ", ".join(f"{k} {v}" for k, v in numbers.items()) or report.get("note", "")
    lines = [f"on the wall ({'calibrated' if wall.saved else 'uncalibrated: estimates, compare options against each other'}; "
             f"albedo from {wall.model.reflectance_from}; wall correction {wall.correction:g}): {text}"]
    for row in (report.get("regions") or [])[:4]:
        lines.append(f"  {row.get('label') or row['region']}: light_share {row['light_share']}, "
                     f"transfer {row['transfer']}, over_room {row['over_room']}")
    lines += [f"wall warning: {w}" for w in report.get("warnings") or []]
    lines += [f"wall note: {n}" for n in wall.model.notes]
    return lines


@tool(title="View images / videos / shaders", tags={"preview"}, read_only=True, idempotent=True)
async def view_media(
    paths: list[str],
    at: Optional[list[float]] = None,
    on_wall: Union[bool, Literal["both"]] = False,
    region: Optional[str] = None,
    frames: int = 6,
    max_side: int = 768,
    wall_correction: Optional[float] = None,
    clip: Optional[str] = None,
    params: Optional[dict] = None,
    audio: Optional[dict] = None,
    cost: bool = False,
    ctx: Optional[Context] = None,
) -> list:
    """Look at images, videos and shaders: one downscaled image per still, one contact sheet (each frame stamped with its time) per video or shader. No spend.

    Use it before presenting or building on anything: is the structure unmoved
    apart from intended light, the subject bright and the right size, the camera
    static, the motion plausible? For a shader: what does it actually look like,
    how does it move at each moment, does it hold up over time?

    A path is a file or URL (asset:/map: too), or a shader the engine renders
    offscreen at each moment (its own process, never the wall; it hears a fake
    audio signal, every band at its peak unless `audio` says otherwise; a memory
    shader simulated from 0 s):
    - "layer:<id>" (or the operator's name for it): a design layer as it is (target, dials, stages, clip),
      cropped to its target's box. Faders (mute/solo/opacity) are ignored.
    - "effect:<id>": an effect on its own, on every region at once (regions that
      overlap add up: a soft glow shows a light step along a region's edge; pass
      `region` to see one target), at its default dials or at `params`: a
      generator as it is, a clip effect over `clip`. Mid-set, check a shader
      this way rather than with a design layer (the draft is the operator's).
    - "design": the whole design scene.
    Shaders reply with `lit` per moment and, for a memory, its diagnosis. With
    the app closed they render from the open show's files and say so. An item
    that fails (a shader that won't compile) is an ERROR line in its place.

    Args:
        paths: Up to 6 items.
        at: Moments to show, seconds: e.g. [0.2, 0.4, 1, 3, 10] for fast and slow change. Up to 12; shaders up to 60 s. Default: `frames` evenly spaced (a video first to last, a shader over 10 s).
        on_wall: True = what the audience sees: the frames as projector light on the show's wall (its surface photos, materials, room light, saved calibration), plus where the light went. "both" = the light sheet and the wall sheet. A file must be projector light (black = no light; a keyframe or raw clip still shows the wall: check_keyframes, or subtract_background first).
        region: A region id or "group:<id>". A file is a clip for it: on the wall it plays in that box. An "effect:<id>" draws on it alone, cropped to its box. Layers and design place themselves.
        frames: How many evenly spaced frames when `at` is not given (1-12).
        max_side: Long side in pixels per image (sheets get up to 2x this). Smaller = fewer tokens.
        wall_correction: With on_wall: the Wall correction master, 0 (off) to 1 (full correction of the wall's colours, at the cost of brightness). Default the show's (the operator's slider).
        clip: For an "effect:<id>" that is a clip effect: the clip it runs over (a HAP/DXV .mov or a PNG/JPEG still, asset: too), filling the frame.
        params: For "effect:<id>": dial values to see it at instead of its defaults, in a layer's `params` shape, e.g. {"speed": 2, "tint": "#ff4000"}; dials you leave out stay at their default. To see a dial's travel, call once per setting.
        audio: For shader refs: the fake audio it hears, as band levels 0..1, e.g. {"low": 1} (bass and kicks only), {"mid": 0.4, "high": 1}, {} (silence). A band you leave out is 0; a band above 0 also gets hits, about 8 a second. Default: every band at 1 with hits, the loudest moment.
        cost: For shader refs: also measure the GPU cost of what each sheet shows (ms a frame at full res; about 2 s more per shader). A rough band: one shader has read 6.9 and 11.1 ms an hour apart, so it can't compare two variants.
    """
    from PIL import Image as PILImage

    from wzrd.utils import VIDEO_EXTS
    from wzrd.wall_model import simulate_frames

    from . import stills
    from .light_tools import show_wall

    if not paths:
        raise ToolError("paths is empty")
    if len(paths) > _MAX_ITEMS:
        raise ToolError(f"at most {_MAX_ITEMS} items per call (got {len(paths)}); split the call")
    if clip and not any(p.startswith("effect:") for p in paths):
        raise ToolError("clip= feeds an effect:<id> clip effect: none in paths")
    if audio is not None:
        if not any(_is_shader_ref(p) for p in paths):
            raise ToolError("audio= is what a shader hears: no layer:/effect:/design in paths")
        _check_audio(audio)
    if cost and not any(_is_shader_ref(p) for p in paths):
        raise ToolError("cost= measures a shader: no layer:/effect:/design in paths")
    if params and not any(p.startswith("effect:") for p in paths):
        raise ToolError("params= sets the dials of an effect:<id>: none in paths (a design layer has its own params)")
    if at is not None and (not at or min(at) < 0):
        raise ToolError("at takes seconds from 0 up, e.g. [0.5, 2, 5]")
    max_side = max(128, min(max_side, 1568))
    gpu = asyncio.Lock()  # one engine render at a time: they share the GPU with the wall

    async def look(ref: str) -> _Look:
        if _is_shader_ref(ref):
            async with gpu:
                own = ref.startswith("effect:")
                return await _shader_look(ref, _moments(at, frames, _SHADER_SPAN), clip if own else None,
                                          params if own else None, audio, region if own else None, cost)
        local = await resolve_input_async(ref)
        if Path(local).is_dir():  # a refusal, not a crash in the feedback inbox
            raise ToolError(f"{ref} is a folder: pass its images or videos, up to {_MAX_ITEMS} per call")
        if Path(local).suffix.lower() in VIDEO_EXTS:
            return await asyncio.to_thread(_video_look, local, at, frames)
        return await asyncio.to_thread(_image_look, local)

    async def look_or_error(ref: str) -> _Look:
        """One item's failure is a line in its place: the others still show."""
        try:
            return await look(ref)
        except ToolError as exc:
            if len(paths) == 1:
                raise
            why = str(exc)
            return _Look("ERROR " + (why if why.startswith(ref) else f"{ref}: {why}"), [], [])

    looks = await asyncio.gather(*(look_or_error(p) for p in paths))
    if not any(item.frames for item in looks):
        raise ToolError("\n".join(item.caption for item in looks))

    def encode(tiles: list, times: list, moving: bool) -> bytes:  # a sheet is a big JPEG: off the event loop
        return _sheet(tiles, times, max_side * 2) if moving else _still(tiles[0], max_side)

    walls: dict = {}
    try:
        out: list = []
        for item in looks:
            if not item.frames:
                out.append(item.caption)
                continue
            moving = any(t is not None for t in item.times)
            if on_wall is not True:
                caption = item.caption + (f"; sheet of {len(item.frames)} frames, left→right, top→bottom" if moving else "")
                out.append("\n".join([caption, *item.lines]))
                out.append(Image(data=await asyncio.to_thread(encode, item.frames, item.times, moving), format="jpeg"))
            if on_wall:
                key = None if item.shader else region
                if key not in walls:
                    walls[key] = await show_wall(key, wall_correction=wall_correction)
                wall = walls[key]
                views, report = await asyncio.to_thread(simulate_frames, item.full or item.frames, wall.model,
                                                        None if item.shader else wall.box)
                box = item.box if item.shader else (stills.pad_box(wall.box, *wall.model.size) if wall.box else None)
                if box:
                    views = await asyncio.to_thread(
                        lambda vs, b: [np.asarray(stills.crop(PILImage.fromarray(v), b)) for v in vs], views, box)
                lines = ([item.caption, *item.lines] if on_wall is True else []) + _wall_lines(report, wall)
                out.append("\n".join(lines))
                out.append(Image(data=await asyncio.to_thread(encode, views, item.times, moving), format="jpeg"))
        return out
    finally:
        for wall in walls.values():
            wall.model.close()


@tool(title="Concatenate videos", tags={"content", "video"}, dest_arg=True)
async def concat_videos(
    videos: list[str],
    seamless_loop: bool = False,
    drop_boundary_frames: bool = True,
    codec: str = "libx264",
    crf: int = 18,
    ctx: Optional[Context] = None,
) -> dict:
    """Stitch video segments, in order, into one clip — e.g. keyframe→keyframe segments into the full story.

    Segments are conformed to the first one's size and fps. By default the
    first frame of each later segment is dropped (it repeats the previous
    segment's end keyframe).

    Args:
        videos: Segment paths/URLs in playback order (2+).
        seamless_loop: The last segment ends on the first keyframe: also drop the final frame so the clip loops without a hitch.
        drop_boundary_frames: Drop each later segment's first frame (the shared keyframe). Turn off for unrelated clips.
        codec: ffmpeg video codec (libx264 everywhere; h264_videotoolbox on a Mac is faster).
        crf: Quality — lower is better (0-51).
    """
    from wzrd.concat import concat_videos as _concat

    if len(videos) < 2:
        raise ToolError("concat_videos needs at least 2 videos")
    local = await asyncio.gather(*(resolve_input_async(v, suffix=".mp4") for v in videos))
    out_path = library.output_path("concat_videos", ".mp4")
    info = await asyncio.to_thread(
        _concat, local, out_path,
        drop_boundary_frames=drop_boundary_frames, seamless_loop=seamless_loop, crf=crf, codec=codec,
    )
    return {"output_video": out_path, "info": info}


async def _shader_film(ref: str, span: Optional[list[float]], fps: Optional[float], width: int, clip: Optional[str],
                       params: Optional[dict], audio: dict) -> tuple[np.ndarray, float, float, list[str]]:
    """A shader ref as consecutive small frames, for measuring: (frames, fps, start, notes)."""
    import cv2

    start, end = span or (0.0, _FILM_SPAN)
    rate = fps or _FILM_FPS
    count = round((end - start) * rate)
    if not 2 <= count <= _FILM_MAX:
        raise ToolError(f"{ref}: {end - start:g} s at {rate:g} fps is {count} frames; a shader takes 2 to {_FILM_MAX} "
                        "a call (~0.15 s each): change span or fps")
    own = ref.startswith("effect:")
    look = await _shader_look(ref, [start + i / rate for i in range(count)], clip if own else None,
                              params if own else None, audio)
    h, w = look.frames[0].shape[:2]
    size = (width, max(2, round(width * h / w)))
    frames = await asyncio.to_thread(
        lambda: np.stack([cv2.resize(np.ascontiguousarray(f), size, interpolation=cv2.INTER_AREA) for f in look.frames]))
    return frames, rate, start, [look.caption, *(n for n in look.lines if not n.startswith("lit "))]


@tool(title="Check frames", tags={"preview", "qc"}, read_only=True, idempotent=True)
async def check_frames(
    media: str,
    surface: Optional[str] = None,
    max_flashes_per_s: float = 3.0,
    show: Literal["summary", "chart", "csv"] = "summary",
    features: Optional[list[str]] = None,
    span: Optional[list[float]] = None,
    fps: Optional[float] = None,
    width: int = 160,
    clip: Optional[str] = None,
    params: Optional[dict] = None,
    audio: Optional[dict] = None,
    ctx: Optional[Context] = None,
) -> Union[dict, list, str]:
    """Measure a clip or a shader instead of looking at many frames: is it safe and clean for the wall, and how does it move (flashy or gradual, smooth or jumpy, and when). Run it on every new clip.

    `checks` (`verdict` = the worst): `flash` (over max_flashes_per_s large-area
    flashes in any second; only counts against a calm piece), `loop_seam` (last →
    first jump vs the clip's big steps; ≤ ~1 = clean), `haze` (a lifted black floor
    washes the surface), `lit`. A still: haze + lit. With `surface`, the media is a
    render OF it: `shift` = misalignment in px (a video: first and last frame).

    `timeline` (video) describes, never judges:
    - light: total light, % of its bright moments. flash: `character` steady / gentle / pulsing / flickering / flashy / strobing, full light swings in the busiest second (a 5 Hz strobe = 10), when the big ones hit.
    - flicker: % of the lit picture blinking 3+/s (small things the total light hides).
    - motion: % of the width per second; `new_pictures_per_s` below the file's fps = stepped or doubled frames.
    - jump: % of the picture that is new after following motion and brightness; events are a jump (cut, dropped frames) or a glitch (1-3 odd frames).
    - drift: % different from the first frame.

    Args:
        media: Video, image, or a shader as in view_media ("effect:<id>", "layer:<id>", "design"; ~20 s for the default 4 s at 30 fps, 240 frames at most).
        surface: The surface the media was made on (enables shift).
        max_flashes_per_s: Flash limit (3 = the photosensitive standard).
        show: "chart" adds one image: a filmstrip over a curve per feature. "csv" adds the numbers, 100 rows at most (peaks kept).
        features: Only these of light, flash, flicker, motion, jump, drift.
        span: [start, end] seconds: zoom the timeline in.
        fps: Timeline analysis rate, default every frame; under ~12 it misses strobes.
        width: Timeline resolution in px; raise for thin lines.
        clip, params: For "effect:<id>", as in view_media.
        audio: What a shader hears, as in view_media, but silence by default: the fake hits (~8/s) make a reactive shader flash. Compare {} with {"low": 1}.
    """
    from wzrd import timeline as tl
    from wzrd.check_frames import check_frames as _check, check_render, video_frames
    from wzrd.utils import is_video

    if bad := [f for f in features or [] if f not in tl.FEATURES]:
        raise ToolError(f"features {bad}: there are {', '.join(tl.FEATURES)}")
    if span is not None and (len(span) != 2 or not 0 <= span[0] < span[1]):
        raise ToolError("span takes [start, end] in seconds, e.g. [2, 4.5]")
    if (fps is not None and fps <= 0) or not 32 <= width <= 640:
        raise ToolError("fps must be above 0 and width 32-640")

    def reply(result: dict, line: tl.Timeline, title: str) -> Union[dict, list, str]:
        result["timeline"] = line.summary
        if show == "csv":
            return f"{compact_json(result)}\n{tl.to_csv(line)}"
        if show == "chart":
            buf = io.BytesIO()
            tl.chart(line, title).save(buf, "JPEG", quality=88)
            return [compact_json(result), Image(data=buf.getvalue(), format="jpeg")]
        return result

    if _is_shader_ref(media):
        if surface:
            raise ToolError("surface= is for media made on it, not a shader")
        if (clip or params) and not media.startswith("effect:"):
            raise ToolError("clip= and params= are for an effect:<id> (a design layer has its own)")
        _check_audio(audio or {})
        frames, rate, start, notes = await _shader_film(media, span, fps, width, clip, params, audio or {})

        def run_shader() -> Union[dict, list, str]:
            result = {"media": media, "notes": notes, **check_render(frames, rate, max_flashes_per_s=max_flashes_per_s)}
            return reply(result, tl.measure(frames, rate, features, start=start), media)

        return await asyncio.to_thread(run_shader)
    if clip or params or audio is not None:
        raise ToolError("clip=, params= and audio= are for a shader: media is a file")
    media_path = await resolve_input_async(media)
    surface_path = await resolve_input_async(surface) if surface else None
    if not is_video(media_path):
        if show != "summary":
            raise ToolError(f"show={show!r} needs a video")
        return {"media": media_path, **await asyncio.to_thread(_check, media_path, surface_path)}

    def run() -> Union[dict, list, str]:
        frames = video_frames(media_path)
        result = _check(media_path, surface_path, max_flashes_per_s=max_flashes_per_s, frames=frames)
        if span is None and fps is None and width == frames[0].shape[2]:
            line = tl.measure(*frames, features)
        else:
            try:
                line = tl.timeline(media_path, features, fps=fps, width=width, span=span)
            except ValueError as exc:  # a span past the end
                raise ToolError(f"{exc}; the clip is {len(frames[0]) / frames[1]:.1f} s long") from exc
        return reply({"media": media_path, **result}, line, Path(media_path).name)

    return await asyncio.to_thread(run)


# ---------------------------------------------------------------------------
# Playable clips: <stem>.mp4 -> <stem>.mov (DXV by default, or a HAP codec) beside it, same render id
# ---------------------------------------------------------------------------
def _beside_ok(src: Path) -> bool:
    """A playable clip may go next to its source: a real folder we can write, not scratch."""
    import tempfile

    tmp = Path(tempfile.gettempdir()).resolve()
    return os.access(src.parent, os.W_OK) and not src.is_relative_to(tmp) and \
        not src.is_relative_to(library.wzrd_dir())


def _same_render(a: Path, b: Path) -> bool:
    """Is *a* already a file of *b*'s render (an earlier clip of it — replaced, not duplicated)?"""
    try:
        return library.resolve_id(str(a)) == library.resolve_id(str(b))
    except ValueError:
        return False


def clip_path(src: Path) -> Path:
    """Where *src*'s clip goes: beside it (same stem), else the library."""
    if _beside_ok(src):
        mov = src.with_suffix(".mov") if src.suffix.lower() != ".mov" else src.with_name(f"{src.stem}_hap.mov")
        # Only our own earlier clip of it gets replaced. A foreign file of that name stays, even one
        # linked to this render (D10): it has no embedded tag, ours always do.
        if mov.exists() and not (_same_render(mov, src) and identity.read_tag(mov)):
            mov = project.unique(src.parent, mov.stem, ".mov")
        return mov
    return Path(library.output_path("make_playable", ".mov", name=src.stem))


#: The picture check: gray thumbnails compared at these points of the clip. True
#: pairs top out at 1.96 mean difference, the closest different pair is 7.70, on
#: 300 real pairs; one frame isn't enough, since different clips open equally dark.
_CHECK_SIZE = (64, 36)
_CHECK_AT = (0.25, 0.50, 0.75)
_CHECK_MAX_DIFF = 4
#: Files a drop looks at together: a first look costs about 2 s of ffmpeg each (a
#: folder of 100 takes under a minute, and the deck waits for the whole plan).
_PLAN_WORKERS = 4


def _gray_frame(path: Path, at: float) -> Optional[bytes]:
    """The frame at *at* seconds as a tiny gray image; None if there's none to read."""
    w, h = _CHECK_SIZE
    proc = subprocess.run(
        ["nice", "-n", "10", "ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path), "-map", "0:V:0", "-frames:v", "1",
         "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
        capture_output=True,
    )
    return proc.stdout if len(proc.stdout) == w * h else None


def _same_picture(a: Path, b: Path, frames: int, fps: float, duration: float) -> bool:
    """Do two clips of equal length show the same footage? Stops at the first frame that differs."""
    times = [duration * f for f in _CHECK_AT] if frames >= len(_CHECK_AT) else [i / fps for i in range(frames)]
    for t in times:
        x, y = _gray_frame(a, t), _gray_frame(b, t)
        if x is None or y is None or sum(abs(p - q) for p, q in zip(x, y)) / len(x) > _CHECK_MAX_DIFF:
            return False
    return True


def _clip_candidates(src: Path) -> list[Path]:
    """The files in *src*'s own folder that could be its clip, best name first; never *src*."""
    numbered = []
    for f in src.parent.glob(f"{glob.escape(src.stem)}_*.mov"):
        n = f.stem[len(src.stem) + 1:]
        if n.isdigit():
            numbered.append((int(n), f))
    named = [src.with_suffix(".mov"), src.with_name(f"{src.stem}_hap.mov"), *(f for _, f in sorted(numbered))]
    return [f for f in named if f != src and f.is_file()]


def _is_clip_of(src: Path, source: dict, mov: Path, clip: dict) -> bool:
    """Can *mov* play for *src*? All of these hold, cheapest first."""
    from wzrd.clips import has_alpha

    if not clip.get("playable"):
        return False
    if clip["render_id"] == source["render_id"] and clip["mtime"] >= source["mtime"]:
        return True  # an earlier answer: made from it, or linked to it
    if has_alpha(src) and not has_alpha(mov):
        return False
    frames, fps = source.get("frames"), source.get("fps")
    if not frames or not fps or not clip.get("fps") or abs(clip["fps"] - fps) > 0.01 or clip.get("frames") != frames:
        return False
    if (clip.get("w"), clip.get("h")) != (source.get("w"), source.get("h")):
        return False  # the picture check can't see resolution
    return _same_picture(src, mov, frames, fps, source.get("duration_s") or frames / fps)


def find_existing_clip(src: Path) -> Optional[Path]:
    """A playable `.mov` in *src*'s own folder that already shows this video: use it
    instead of encoding another. It goes by content, since a foreign file's render id
    and dates say nothing, and it's linked to *src* in the library, never written to."""
    source = library.index_file(src)
    if not source or source.get("kind") != "video":
        return None
    for mov in _clip_candidates(src):
        clip = library.index_file(mov)
        if clip and _is_clip_of(src, source, mov, clip):
            library.link_variant(mov, src)
            return mov
    return None


def make_clip(video: str, codec: Optional[str] = None, out: Optional[str] = None, canvas_fit: Optional[str] = None) -> dict:
    """Transcode *video* to a `.mov` the engine plays (blocking), by default in
    `clips.clip_codec_for`'s codec.

    The clip goes beside its source with the same stem (S8: the mp4 stays the
    master, the clip is a disposable cache); a source in a temp folder (a
    downloaded URL) or an unwritable one sends it to the library instead.
    *out* overrides that with an exact path (`plan_import` reserved it).
    *canvas_fit* ("auto" | "crop" | "contain") first fits the frame to the open
    show's canvas (`wzrd.clips.canvas_fit`, never upscaled) and caps the rate at
    `MAX_CLIP_FPS`.
    """
    from wzrd import clips

    src = Path(video).resolve()
    mov = Path(out) if out else clip_path(src)
    fit = None
    if canvas_fit:
        size = project.canvas()
        if not size:
            raise ToolError("canvas_fit needs a show with a locked canvas open in the app")
        info = clips.probe_video(src, "width,height")
        fit = clips.canvas_fit((info["width"], info["height"]), size, canvas_fit)
    info = clips.encode_clip(src, mov, codec, vf=fit and fit["vf"], max_fps=fit and clips.MAX_CLIP_FPS)
    out = {"clip": str(mov), "clip_info": {k: info[k] for k in ("codec", "size", "padded", "mb", "fps")}}
    if fit:
        out["clip_info"]["fit"] = fit["mode"]
    return out


async def attach_clip(result: dict, video_key: str, playable: Union[bool, str]) -> dict:
    """After a render tool downloads its mp4: add the playable clip to *result*,
    recorded as a variant of the mp4 (same render id). `playable` = False, True
    (the default codec) or a codec name."""
    if not playable or not result.get(video_key):
        return result
    codec = playable if isinstance(playable, str) else None
    clip = await asyncio.to_thread(make_clip, result[video_key], codec)
    result.update(clip)
    prov = result.setdefault("_provenance", {})
    prov.setdefault("variant_of", {})[clip["clip"]] = str(Path(result[video_key]).resolve())
    return result


#: Conversions running at once: a dropped batch queues here instead of starting
#: an ffmpeg per file while the engine is playing.
CLIP_SLOTS = max(1, min(4, (os.cpu_count() or 4) // 3))
_clip_slots: Optional[asyncio.Semaphore] = None
_smooth_slot: Optional[asyncio.Semaphore] = None


def plan_import(paths: list[str]) -> list[dict]:
    """What dropping *paths* into a clip deck takes, one entry per file (a folder
    counts as the media files directly in it), in order:

    `{source, clip, action: "ready"|"convert"|"skip", codec, reason, item, running, reused}`.
    "ready" plays as it is (a HAP, a DXV, a still, or `reused`: a source with a clip
    beside it), "convert" needs a `make_playable` job writing exactly `clip`. Clip paths are reserved across
    the batch and against jobs already running: `a.mp4` + `a.webm` get two files,
    and a second drop of `a.mp4` joins the conversion it already started.
    """
    from wzrd.clips import clip_codec_for

    files: list[Path] = []
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.is_file() and not f.name.startswith(".")
                            and identity.media_kind(f))
        else:
            files.append(p)

    converting = {j["args"].get("out"): j["job"] for j in jobs.recent(200, "running")
                  if j["tool"] == "make_playable" and j["args"].get("out")}
    taken: set[str] = set()
    with ThreadPoolExecutor(_PLAN_WORKERS, thread_name_prefix="wzrd-plan") as pool:
        plan = list(pool.map(_plan_file, files))
    for entry in plan:
        if entry["action"] != "convert":
            continue
        src = Path(entry["source"]).resolve()
        mov = clip_path(src)
        n = 2
        base = mov
        while str(mov) in taken:
            mov = base.with_name(f"{base.stem}_{n}.mov")
            n += 1
        taken.add(str(mov))
        entry.update(clip=str(mov), running=converting.get(str(mov)), codec=clip_codec_for(src))
    return plan


def _plan_file(p: Path) -> dict:
    """What *p* takes on its own, as far as that doesn't depend on the rest of the batch."""
    from wzrd.clips import is_video

    entry: dict = {"source": str(p), "clip": None, "action": "skip", "codec": None, "reason": None,
                   "item": None, "running": None, "reused": False}
    kind = identity.media_kind(p)
    if not p.is_file():
        entry["reason"] = "file not found"
    elif kind is None:
        entry["reason"] = "not a video"
    elif kind == "image" and p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        entry["reason"] = "the engine plays stills as PNG or JPEG only"
    elif kind == "video" and not is_video(p):
        entry["reason"] = "no readable video in this file"
    else:
        src = p.resolve()
        item = library.index_file(src)
        entry["item"] = item
        if not item or item.get("playable"):
            entry.update(action="ready", clip=str(src))
        elif found := find_existing_clip(src):
            entry.update(action="ready", clip=str(found), item=library.item(str(found)) or item, reused=True)
        else:
            entry["action"] = "convert"
    return entry


@tool(title="Make video playable", tags={"content", "engine"}, idempotent=True, render=True)
async def make_playable(video: str, codec: Optional[str] = None, region: Optional[str] = None, out: Optional[str] = None,
                 canvas_fit: Optional[Literal["auto", "crop", "contain"]] = None,
                 ctx: Optional[Context] = None) -> dict:
    """Make a video playable by the engine: a DXV .mov beside the source (same stem, same render id — labels are shared).

    Generators with `playable` (texture_flow, kling, pika, walk_character)
    already do this for their own renders; add_to_deck converts on its own; use this for any other video. A DXV3 DXT1 or HAP file already
    plays as it is. With neither `codec` nor `out`, a .mov beside the source
    showing the same picture is used as it is (`reused: true`) and nothing is
    encoded. Frame size and fps are kept, unless `canvas_fit`. A clip is 5-10x bigger than H.264:
    the mp4 stays the master, the clip is a disposable cache. A URL source
    lands in the library (dest=).

    Args:
        video: Path or URL of the source video.
        codec: "dxv" (DXT1, smallest), "hap" (DXT1), "hap_q" (better colour, ~2x size) or "hap_alpha". Default: dxv, or what the source's alpha or HAP Q colour needs.
        region: Region id or "group:<group id>" the clip is for, when the source records none (a stitched or subtracted video).
        out: Exact output path, instead of beside the source.
        canvas_fit: Fit footage made elsewhere to the open show's canvas, never upscaled, fps capped at 60: "crop" centre-crops to the canvas aspect then scales down to it; "contain" keeps the whole picture, scaled down to fit inside; "auto" crops when the aspects are within 10%, else contains. Default: off (size kept).
    """
    global _clip_slots
    from .provenance import region_meta

    info = region_meta(region) if region else {}  # refuse an unknown id before transcoding
    if canvas_fit and not project.canvas():
        raise ToolError("canvas_fit needs a show with a locked canvas open in the app")
    path = await resolve_input_async(video, suffix=".mp4")
    if job := jobs.current_job.get():  # the clip lands beside its source, not in dest
        jobs.update(job, dest=str(Path(out).parent if out else clip_path(Path(path).resolve()).parent))
    jobs.submitted()  # checks passed: a wait=false caller gets its job id now
    if not codec and not out and not canvas_fit:
        found = await asyncio.to_thread(find_existing_clip, Path(path).resolve())
        if found:
            clip = library.item(str(found)) or {}
            return {"video": path, "clip": str(found), "reused": True,
                    "clip_info": {"codec": clip.get("codec"), "size": [clip.get("w"), clip.get("h")], "padded": False,
                            "mb": round((clip.get("size") or 0) / 1e6, 1)},
                    "_provenance": {"reused": [str(found)]}}
    _clip_slots = _clip_slots or asyncio.Semaphore(CLIP_SLOTS)
    async with _clip_slots:
        result = await asyncio.to_thread(make_clip, path, codec, out, canvas_fit)
    result["_provenance"] = {**info, "variant_of": {result["clip"]: path}}
    return {"video": path, **result}


def smooth_path(src: Path, factor: int) -> Path:
    """Where *src*'s smoothed clip goes: beside it when writable, else the library."""
    name = f"{src.stem}_smooth{factor}x"
    if _beside_ok(src):
        return src.with_name(f"{name}.mov")
    return Path(library.output_path("smooth_clip", ".mov", name=name))


@tool(title="Smooth clip", tags={"content", "engine"}, idempotent=True, render=True, app_only=True)
async def smooth_clip(video: str, factor: int = 4, out: Optional[str] = None, ctx: Optional[Context] = None) -> dict:
    """Bake in-between frames into a clip: a new clip at fps x factor, same duration, same render id.

    Args:
        video: Path of the clip.
        factor: Frames out per frame in: 2, 4 or 8.
        out: Exact output path, instead of beside the clip.
    """
    global _smooth_slot
    import threading

    from wzrd.interpolate import smooth_clip as run

    path = await resolve_input_async(video, suffix=".mov")
    mov = Path(out) if out else smooth_path(Path(path).resolve(), factor)
    if job := jobs.current_job.get():
        jobs.update(job, dest=str(mov.parent))
    jobs.submitted()
    _smooth_slot = _smooth_slot or asyncio.Semaphore(1)  # one at a time: each one fills the GPU's interpolator
    stop = threading.Event()
    async with _smooth_slot:
        try:
            result = await asyncio.to_thread(run, path, mov, factor, stop)
        except asyncio.CancelledError:
            stop.set()  # the thread can't be cancelled; this kills its pipeline, and nothing lands
            raise
    return {"video": path, "clip": str(mov), "fps": result["fps"], "frames": result["frames"], "mb": result["mb"],
            "_provenance": {"variant_of": {str(mov): path}}}


def make_alignment_clip(image: str, out: str, maps: Optional[list[str]] = None) -> dict:
    """The projector-alignment loop for a surface crop (blocking): the chosen
    `wzrd.align_aids` maps, each held then cross-faded, at the image's own size,
    as a DXV clip at *out*. The mp4 it encodes first is scratch and is deleted."""
    import tempfile

    import cv2

    from wzrd import align_aids

    img = cv2.imread(image, cv2.IMREAD_COLOR)
    if img is None:
        raise ToolError(f"can't read {image}")
    maps = list(maps or align_aids.DEFAULT_MAPS)
    try:
        frames = align_aids.render_maps(img, maps)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    with tempfile.TemporaryDirectory(prefix="wzrd_align_") as tmp:
        mp4 = align_aids.write_loop(frames, Path(tmp) / "aid.mp4")
        result = make_clip(str(mp4), "dxv", out)
    h, w = img.shape[:2]
    return {**result, "size": [w, h], "fps": align_aids.FPS, "maps": [m for m in align_aids.MAPS if m in set(maps)]}


@tool(title="Alignment clip", tags={"content", "engine"}, idempotent=True, render=True, app_only=True)
async def alignment_clip(image: str, out: str, maps: Optional[list[str]] = None, ctx: Optional[Context] = None) -> dict:
    """A looping projector-alignment clip from a surface crop: the chosen alignment maps (wzrd/align_aids.py), each held 3 s then cross-faded, to line the projector up with the wall. DXV, at the image's own size.

    Args:
        image: The surface crop (the show-setup's lit crop).
        out: Exact output path (.mov).
        maps: Which maps, in any order (they play in the catalogue's order). Default: wzrd.align_aids.DEFAULT_MAPS.
    """
    path = await resolve_input_async(image, suffix=".png")
    if job := jobs.current_job.get():
        jobs.update(job, dest=str(Path(out).parent))
    jobs.submitted()
    result = await asyncio.to_thread(make_alignment_clip, path, out, maps)
    return {"image": path, **result, "_provenance": {"variant_of": {result["clip"]: path}}}


@tool(title="Extract frames", tags={"content"}, dest_arg=True)
async def extract_frames(
    video: str,
    at: Optional[list[Union[float, str]]] = None,
    count: Optional[int] = None,
    ctx: Optional[Context] = None,
) -> dict:
    """Pull stills out of a video into the media library — e.g. a clip's last frame as the next keyframe or start frame.

    Default: the first and last frame. Stills are PNG (dest= picks the folder).

    Args:
        video: Path or URL of the video.
        at: Which frames: seconds (e.g. 2.5) and/or "first" / "last".
        count: Instead of `at`: N evenly spaced frames from first to last (2-24).
    """
    from wzrd.clips import _duration, extract_frame

    path = await resolve_input_async(video, suffix=".mp4")
    if count is not None:
        if not 2 <= count <= 24:
            raise ToolError("count must be 2-24")
        dur = await asyncio.to_thread(_duration, path)
        at = ["first", *[round(dur * i / (count - 1), 3) for i in range(1, count - 1)], "last"]
    at = at or ["first", "last"]
    stem = Path(path).stem

    def one(t: Union[float, str]) -> dict:
        label = t if isinstance(t, str) else f"{float(t):.2f}s".replace(".", "_")
        out = library.output_path("extract_frames", ".png", name=f"{stem}_{label}")
        return {"at": t, "path": extract_frame(path, t, out)}

    frames = [await asyncio.to_thread(one, t) for t in at]
    return {"video": path, "frames": frames}
