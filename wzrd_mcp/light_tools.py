"""From a render to projector light, and from projector light to what the audience sees.

`subtract_background` takes any render of the surface (a keyframe, a Kling clip) to
the light the projector sends. `simulate_projection` predicts how that light looks
on the real wall, using whichever surface photos the show has. Both take a still, a
video, or a list of them. The physics and its dials are `wzrd/wall_model.py`;
a show's measured values live in `<show>/wall_model.json`.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Optional, Union

import numpy as np
from fastmcp import Context
from fastmcp.exceptions import ToolError
from fastmcp.utilities.types import Image as MCPImage
from PIL import Image
from pydantic import Field

from . import assets, library, project, provenance
from ._log import log_progress
from .compat import pack_regions
from .file_io import resolve_input_async
from .media_tools import _jpeg
from .server import tool

CALIBRATION_FILE = "wall_model.json"
CALIBRATION_SCHEMA = 1

_CALIBRATION_ARG = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "projector_gain": {"type": "number", "description": "Projector brightness: full white on a typical patch vs the viewer's adapted white. Default 1."},
        "room_level": {"type": "number", "description": "How bright the unlit wall is at show time: scales the dark photo; 0 = pitch dark. Default 0.25."},
        "exposure": {"type": "number", "description": "The viewer's (or a camera's) overall adaptation. Default 1."},
        "albedo_max": {"type": "number", "description": "Cap on how much brighter than a typical patch any patch returns light. Default 2.5."},
        "projector_gamma": {"type": "number", "description": "Signal to light: 0 = the sRGB curve, else a power law. Default 0."},
        "projector_white": {"type": "array", "items": {"type": "number"}, "description": "The lamp's colour, [r, g, b] at full signal. Default [1, 1, 1]."},
        "black_level": {"type": "number", "description": "Light leaked at black, fraction of white. Default 0.001."},
        "reflectance_contrast": {"type": "number", "description": "Exponent on the albedo's luminance (hue kept): >1 widens the gap between materials. Default 1.2."},
        "region_gain": {"type": "object", "additionalProperties": True, "description": 'Per-region albedo correction, {region id or label: factor 0-1 or [r, g, b]}, e.g. {"windows": 0, "roof": 0.5}: what the photo can\'t show.'},
    },
}


def _media_list(media: Union[str, list[str]]) -> list[str]:
    items = [media] if isinstance(media, str) else list(media)
    if not items:
        raise ToolError("media is empty: pass a still, a video, or a list of them")
    return items


def _light_dest(kwargs: dict) -> str:
    """the show's video/ for a video, generated/ for stills"""
    from wzrd.utils import is_video

    return f"project/{project.VIDEO if any(is_video(m) for m in _media_list(kwargs.get('media') or [''])) else project.GENERATED}"


async def _local(media: list[str]) -> list[str]:
    return list(await asyncio.gather(*(resolve_input_async(m, suffix=Path(m).suffix) for m in media)))


# ---------------------------------------------------------------------------
# Subtraction
# ---------------------------------------------------------------------------
@tool(title="Subtract background", tags={"content"}, dest_default=_light_dest)
async def subtract_background(
    media: Union[str, list[str]],
    background: str,
    mode: Literal["mask", "additive"] = "mask",
    threshold: int = 10,
    gamma: Optional[float] = None,
    ramp: int = 20,
    blur_radius: float = 0.004,
    separation: float = 0.5,
    ambient_ratio: float = 0.35,
    codec: str = "libx264",
    crf: int = 23,
    ctx: Optional[Context] = None,
) -> dict:
    """Turn a render of the surface (still or video) into projector light: keep only what differs from the static surface photo; everything else goes black.

    Camera drift or global flicker in the source shows up as noise across the
    whole frame: a high `mask_coverage` says so. Video scales with length and
    resolution; a still is under a second, so run it on keyframes too.
    The light comes back at the background's size: media a model cover-cropped
    (Pika's 1344x768 from a 1376x768 keyframe) goes back in place, never
    stretched, the bands dark (`uncropped_from` says it happened).

    Args:
        media: Path or URL of the render, or a list of them. Stills and videos both work.
        background: Path or URL of the bare surface it was made on (`asset:surface`, or a region's `shape`). Never a frame that already holds the subject or its light: that light cancels out.
        mode: "mask" keeps the render's own pixels inside the mask, gamma brightened: the look clips so far have. "additive" sends exactly the light that, added to the wall, makes the render.
        threshold: Luminance difference cutoff (0-255). Raise it if the result is noisy; it also trims faint light cast on the wall, from the outer edge in (35 kept about a third of a torch's lit area).
        gamma: Gamma correction, < 1.0 brightens. Default by mode: mask 0.85, additive 1.
        ramp: Soft transition width above threshold.
        blur_radius: Mask feathering as fraction of image size.
        separation: 0-1. The figure always goes out sharp; this sets how the light it casts on the wall goes out: 0 = exactly as the render paints it, 1 = diffuse, the wall's own texture divided out, held under the figure. In between blends the two.
        ambient_ratio: With separation > 0: the cast light's ceiling as a fraction of the figure's own brightness (relative, so a dim figure stays dim). Raise it for a lighting event that should stay bright (a window lighting up).
        codec: Video only: ffmpeg codec (libx264 everywhere; h264_videotoolbox on a Mac is faster).
        crf: Video only: quality, lower is better (0-51).
    """
    from wzrd.subtract import subtract_media
    from wzrd.utils import is_video

    items, bg = await asyncio.gather(_local(_media_list(media)), resolve_input_async(background, suffix=".png"))
    outputs = []
    for item in items:
        out = library.output_path("subtract_background", ".mp4" if is_video(item) else ".png", name=f"{Path(item).stem}_light")
        log_progress("subtract_background", f"Subtracting {Path(item).name}...")
        outputs.append(await asyncio.to_thread(
            subtract_media, item, bg, out,
            mode=mode, threshold=threshold, ramp=ramp, gamma=gamma, blur_radius=blur_radius,
            separation=separation, ambient_ratio=ambient_ratio, codec=codec, crf=crf,
        ))
    return {"outputs": outputs}


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def _saved_calibration() -> dict:
    """The show's saved dials ({} without a show or a file)."""
    if not project.active_show():
        return {}
    try:
        return json.loads((project.project_dir() / CALIBRATION_FILE).read_text()).get("calibration") or {}
    except (OSError, ValueError):
        return {}


def _saved_wall_correction() -> float:
    """The show's Wall correction master (the app's slider, 0..1), from the engine's
    `session.json`; 0 without a show or a value. The engine is that file's only writer."""
    if not project.active_show():
        return 0.0
    try:
        value = json.loads((project.project_dir() / "session.json").read_text()).get("wallCorrection")
        return min(max(float(value), 0.0), 1.0) if value is not None else 0.0
    except (OSError, ValueError, TypeError):
        return 0.0


def _wall_correction(value: Optional[float]) -> float:
    """A call's `wall_correction`, else the show's."""
    if value is None:
        return _saved_wall_correction()
    if not 0.0 <= value <= 1.0:
        raise ToolError(f"wall_correction={value}: it runs 0 (off) to 1 (full)")
    return float(value)


def _save_calibration(values: dict) -> str:
    from wzrd.utils import write_text_atomic

    path = project.project_dir() / CALIBRATION_FILE
    write_text_atomic(path, json.dumps({"schema": CALIBRATION_SCHEMA, "calibration": values,
                                        "updated": datetime.now().isoformat(timespec="seconds")}, indent=2) + "\n",
                      path.with_name(f".{CALIBRATION_FILE}.tmp"))
    return str(path)


def _show_surfaces(lit: Optional[str], dark: Optional[str], ambient: Optional[str]) -> dict[str, str]:
    """The call's photos, else the show's named assets, else its pack's own copies."""
    chosen = {"lit": lit, "dark": dark, "ambient": ambient}
    if project.active_show():
        for role, asset in (("lit", "surface_lit"), ("dark", "surface"), ("ambient", "surface_ambient")):
            if not chosen[role]:
                try:
                    chosen[role] = assets.resolve(asset)
                except ValueError:
                    pass
        try:
            pack = provenance.pack_json()
            manifest = json.loads(pack.read_text())
            for role, key in (("lit", "surface_lit"), ("dark", "surface")):
                if not chosen[role] and manifest.get(key) and (pack.parent / manifest[key]).is_file():
                    chosen[role] = str(pack.parent / manifest[key])
        except ToolError:
            pass
    return {k: v for k, v in chosen.items() if v}


def _load_regions(canvas: tuple[int, int]) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The show's region masks + the operator's names; both empty without a pack."""
    if not project.active_show():
        return {}, {}
    try:
        pack = provenance.pack_json()
    except ToolError:
        return {}, {}
    masks, labels = {}, {}
    known = {r["id"]: r.get("label") for r in provenance.regions()}
    for region in pack_regions(json.loads(pack.read_text())):
        path = pack.parent / region["mask"]
        if path.is_file():
            with Image.open(path) as im:
                mask = im.convert("L")
                if mask.size != canvas:
                    mask = mask.resize(canvas, Image.Resampling.BILINEAR)
                masks[region["id"]] = np.asarray(mask, dtype=np.float32) / 255.0
            if known.get(region["id"]):
                labels[region["id"]] = known[region["id"]]
    return masks, labels


def _target(region: str) -> tuple[list[int], list[str]]:
    """A region clip's placement: its box, and the regions its light lands on."""
    pack = provenance.pack_json()
    members, box = provenance._target(region, pack, json.loads(pack.read_text()))
    if not box:
        raise ToolError(f"region={region!r}: the pack has no box for it")
    return box, [m["id"] for m in members]


def _build_model(surfaces: dict[str, str], calibration: dict, target: Optional[list[str]], correction: float = 0.0):
    from wzrd.wall_model import WallModel

    with Image.open(next(iter(surfaces.values()))) as im:
        size = im.size
    canvas = project.canvas() if project.active_show() else None
    if canvas:
        size = tuple(canvas)
    regions, labels = _load_regions(size)
    return WallModel(lit=surfaces.get("lit"), dark=surfaces.get("dark"), ambient=surfaces.get("ambient"),
                     regions=regions, labels=labels, calibration=calibration, size=size, target=target,
                     correction=correction)


class Wall(NamedTuple):
    model: Any                 # wzrd.wall_model.WallModel: close() it
    box: Optional[list[int]]   # a region clip's placement box, else None
    surfaces: dict[str, str]
    saved: dict                # the show's saved dials
    calibration: dict          # what this wall runs: saved + the call's
    correction: float          # the Wall correction master it runs at: the call's, else the show's


async def show_wall(region: Optional[str] = None, lit: Optional[str] = None, dark: Optional[str] = None,
                    ambient: Optional[str] = None, calibration: Optional[dict] = None,
                    wall_correction: Optional[float] = None) -> Wall:
    """The show's wall (its surface photos, regions, saved dials and Wall correction,
    any of them overridden by the call), gated to `region`'s light when given.
    ToolError when there is nothing to build it from."""
    surfaces = _show_surfaces(lit, dark, ambient)
    if not surfaces:
        raise ToolError("no surface photos: the show has no surface_lit or surface asset, and none was passed (lit=, dark=, ambient=)")
    saved = await asyncio.to_thread(_saved_calibration)
    merged = {**saved, **(calibration or {})}
    correction = await asyncio.to_thread(_wall_correction, wall_correction)
    box, target = await asyncio.to_thread(_target, region) if region else (None, None)
    try:
        model = await asyncio.to_thread(_build_model, surfaces, merged, target, correction)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc
    return Wall(model, box, surfaces, saved, merged, correction)


# ---------------------------------------------------------------------------
# Keyframes: every check in one call
# ---------------------------------------------------------------------------
_MAX_KEYFRAMES = 6
_WALL_VIEW_SIDE = 1024


def _keyframe_advice(shift: dict) -> str:
    """The one thing to do about this keyframe, so the agent needn't interpret the numbers."""
    again = ("Same prompt, with asset:surface as image_1 (never an earlier keyframe: edits compound the shift); "
             "a single redraw is random between calls. If it happens twice, open the prompt with "
             "the lock sentence from skill image-prompting.")
    if shift["shift_px"] is None:
        return f"Regenerate: too little of it matches the surface, so the model probably redrew the building. {again}"
    if shift["status"] == "fail":
        return (f"Regenerate: the building moved {shift['shift_px']} px, enough to show on the wall "
                f"(limit {shift['limit_px']}). {again}")
    return "Fine as it is."


def _check_keyframe(keyframe: str, surface: str, model, box: Optional[list[int]], folder: Path) -> tuple[dict, bytes]:
    from wzrd.check_frames import check_shift
    from wzrd.subtract import subtract_media
    from wzrd.wall_model import simulate

    light = subtract_media(keyframe, surface, folder / "light.png")
    report = simulate(light["path"], model, folder / "wall.jpg", box)["report"]
    with Image.open(keyframe) as still, Image.open(surface) as bare:
        shift = check_shift([still.convert("RGB")], bare.convert("RGB"))
    numbers = {"keyframe": keyframe, "do": _keyframe_advice(shift), "issues": report.get("warnings") or [],
               "shift_px": shift["shift_px"], "mask_coverage": light["mask_coverage"],
               "efficiency": report.get("efficiency"), "delta_e": report.get("delta_e")}
    with Image.open(folder / "wall.jpg") as wall:
        return numbers, _jpeg(wall, _WALL_VIEW_SIDE)


@tool(title="Check keyframes", tags={"preview"}, read_only=True, idempotent=True)
async def check_keyframes(
    keyframes: Union[str, list[str]],
    background: Optional[str] = None,
    region: Optional[str] = None,
    ctx: Optional[Context] = None,
) -> list:
    """See keyframes on the wall: one call instead of subtract_background, simulate_projection and check_frames. No spend.

    Per keyframe: the simulated wall and its numbers. `do` says what to do about it.
    `issues` = what the wall does to it. `shift_px` = how far the building moved against
    the surface, measured away from the subject and its light (over about 2 px at a
    1376-wide canvas shows on the wall; null = too little matches). `mask_coverage` = %
    of the frame sending light, `efficiency` = light returned vs sent, `delta_e` = how
    far the wall pulls the colours. Wall numbers are estimates until the show is
    calibrated. The wall dims the subject: to judge a pose or a likeness, view_media
    the keyframe.

    Args:
        keyframes: Up to 6 stills made on the surface.
        background: The surface they were made on. Default the show's dark surface; a region's keyframes need its `shape`.
        region: The keyframes are for this region or "group:<id>": shown in its box, on its material.
    """
    items = await _local(_media_list(keyframes))
    if len(items) > _MAX_KEYFRAMES:
        raise ToolError(f"at most {_MAX_KEYFRAMES} keyframes per call (got {len(items)}); split the call")
    surfaces = _show_surfaces(None, None, None)
    surface = background or surfaces.get("dark")
    if not surface:
        raise ToolError("no surface: the show has no surface asset, and no background= was passed")
    surface = await resolve_input_async(surface, suffix=".png")
    # The wall is the show's own photos; `background` stands in only when it has none.
    wall = await show_wall(region, dark=None if surfaces else background)
    model, box = wall.model, wall.box

    reply: list = []
    try:
        for item in items:
            log_progress("check_keyframes", f"Checking {Path(item).name}...")
            with tempfile.TemporaryDirectory(prefix="wzrd_keyframe_") as folder:
                numbers, wall = await asyncio.to_thread(_check_keyframe, item, surface, model, box, Path(folder))
            reply += [json.dumps(numbers, ensure_ascii=False), MCPImage(data=wall, format="jpeg")]
    finally:
        model.close()
    return reply


@tool(title="Simulate projection", tags={"content"}, dest_default=_light_dest)
async def simulate_projection(
    media: Union[str, list[str]],
    subtracted: bool = True,
    background: Optional[str] = None,
    mode: Literal["mask", "additive"] = "mask",
    region: Optional[str] = None,
    compare: bool = False,
    lit: Optional[str] = None,
    dark: Optional[str] = None,
    ambient: Optional[str] = None,
    calibration: Annotated[Optional[dict[str, Any]], Field(json_schema_extra=_CALIBRATION_ARG)] = None,
    save_calibration: bool = False,
    wall_correction: Optional[float] = None,
    codec: str = "libx264",
    crf: int = 18,
    ctx: Optional[Context] = None,
) -> dict:
    """Predict what the audience will see: projector light on this wall, with its materials, colours and room light. No engine, no spend. Replies with the simulated file and where the light went.

    Report: `efficiency` = light returned vs sent (1 = a typical patch); `delta_e` =
    how far the wall pulls it from the intended colours (ΔE; under ~10 close, over ~30
    a different picture); per region `light_share`, `transfer` (returned vs received),
    `rgb` (the same per channel: the wall's tint), `over_room` (how many times brighter
    than the unlit wall there), plus `warnings`. Without measurements the numbers are
    estimates: compare options against each other (`calibrated` says if any were saved).
    Runs the engine's own wall model as a separate windowless process: no app needed.
    To only look at media on the wall, view_media(on_wall=True) does it in one call
    without writing a file; use this for the simulated file, `compare` and calibrating.

    Args:
        media: Projector light (black where nothing is sent), or a render with `subtracted=false`. A still, a video, or a list of them.
        subtracted: false = the media still shows the surface (a keyframe, a raw clip): subtract it first, and the reply adds its `light` file.
        background: With subtracted=false: the surface the render was made on. Default the show's dark surface; a region's render needs its `shape`.
        mode: With subtracted=false: how to subtract, as in subtract_background.
        region: The media is a clip for this region or "group:<id>": played in its box, masked to it. Omit for media of the whole canvas.
        compare: Stills: also write a sheet of sent light, on the wall, and where the wall changed it.
        lit: The wall under projector white (default asset surface_lit): the albedo.
        dark: The wall at night (default asset surface): the room light.
        ambient: An undarkened photo (default asset surface_ambient): the albedo if there is no lit photo.
        calibration: Dials for this call, over the show's saved ones.
        save_calibration: Save the resulting dials as the show's (`wall_model.json`), for every later call.
        wall_correction: The Wall correction master, 0 (off) to 1 (full): the projector divides its light by the wall's colours, so `delta_e` drops and brightness goes. Default the show's (the operator's slider).
        codec: Video only: ffmpeg codec (libx264 everywhere; h264_videotoolbox on a Mac is faster).
        crf: Video only: quality, lower is better (0-51).
    """
    from wzrd.subtract import subtract_media
    from wzrd.utils import is_video
    from wzrd.wall_model import simulate

    wall = await show_wall(region, lit, dark, ambient, calibration, wall_correction)
    model, box, surfaces, saved, merged = wall.model, wall.box, wall.surfaces, wall.saved, wall.calibration

    try:
        items = await _local(_media_list(media))
        outputs = []
        for item in items:
            stem, entry = Path(item).stem, {}
            if not subtracted:
                bg = background or surfaces.get("dark")
                if not bg:
                    raise ToolError("subtracted=false needs the surface the render was made on: pass background=")
                light = library.output_path("subtract_background", ".mp4" if is_video(item) else ".png", name=f"{stem}_light")
                log_progress("simulate_projection", f"Subtracting {Path(item).name}...")
                entry["light"] = (await asyncio.to_thread(subtract_media, item, bg, light, mode=mode, codec=codec, crf=crf))["path"]
                item = light
            out = library.output_path("simulate_projection", ".mp4" if is_video(item) else ".jpg", name=f"{stem}_wall")
            sheet = library.output_path("simulate_projection", ".jpg", name=f"{stem}_compare") if compare and not is_video(item) else None
            log_progress("simulate_projection", f"Simulating {Path(item).name}...")
            entry.update(await asyncio.to_thread(simulate, item, model, out, box, sheet, crf, codec))
            outputs.append(entry)

    finally:
        model.close()

    reply: dict[str, Any] = {
        "outputs": outputs,
        "surfaces": surfaces,
        "albedo_from": model.reflectance_from,
        "room_from": model.room_from,
        "calibrated": bool(saved) or bool(save_calibration and merged),
        "calibration": merged,
        "wall_correction": wall.correction,
    }
    if model.notes:
        reply["notes"] = model.notes
    if save_calibration:
        reply["saved"] = await asyncio.to_thread(_save_calibration, merged)
    return reply
