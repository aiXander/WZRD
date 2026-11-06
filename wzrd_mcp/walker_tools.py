"""A character that walks the open show's wall: `walk_character`.

A walk-cycle sprite sheet + a route over the canvas + the show's depth map →
a clip of projector light (black + the character) where nearer parts of the
building hide it and, with pose "cling", it climbs and rounds edges. The
library side is `wzrd.walker` (its docstring has the how and why). Free: no spend.
"""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, Literal, Optional, Union

import numpy as np
from fastmcp import Context
from fastmcp.exceptions import ToolError
from pydantic import Field

from . import library, provenance
from .file_io import resolve_input_async
from .media_tools import attach_clip
from .server import tool

_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_ROUTE_SCHEMA = {
    "type": "array",
    "items": {
        "anyOf": [
            {**_POINT, "description": "A point [x, y] in canvas pixels."},
            {
                "type": "object",
                "description": "A point with extras, an outline stretch, or an arc.",
                "properties": {
                    "x": {"type": "number"}, "y": {"type": "number"},
                    "depth": {"type": "number", "description": "Pin the character's depth here (0..1, near = 1)."},
                    "scale": {"type": "number", "description": "Height multiplier, glides to the next point that sets one."},
                    "speed": {"type": "number", "description": "Pace multiplier, glides to the next point that sets one."},
                    "outline": {"type": "string", "description": "A region id or group:<id>: walk its outline."},
                    "from": {**_POINT, "description": "Outline start: the outline point nearest this."},
                    "to": {**_POINT, "description": "Outline end: the outline point nearest this."},
                    "via": {**_POINT, "description": "Outline: go the way that passes nearer this (default the shorter way)."},
                    "center": {**_POINT, "description": "Arc centre."},
                    "radius": {"type": "number"},
                    "start_deg": {"type": "number", "description": "Arc start, degrees counter-clockwise (0 = right, 90 = up)."},
                    "end_deg": {"type": "number"},
                },
            },
        ]
    },
}


def _show_inputs() -> tuple[np.ndarray, Any]:
    """(depth float32 at the canvas, mask_of(target) → bool canvas mask) for the open show."""
    import cv2

    from wzrd import walker

    pack_json = provenance._pack_json()
    pack = pack_json.parent
    manifest = json.loads(pack_json.read_text())
    size = tuple(manifest["projector_resolution"])
    depth_png = pack / "depth.png"
    if not depth_png.is_file():
        raise ToolError("this show has no depth map: the operator makes one in show setup (Lock in this crop)")
    depth = walker.read_depth(depth_png, size)

    def mask_of(target: str) -> np.ndarray:
        members, _ = provenance._target(target, pack_json, manifest)
        out = np.zeros((size[1], size[0]), bool)
        for r in members:
            m = cv2.imread(str(pack / r["mask"]), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            if (m.shape[1], m.shape[0]) != size:
                m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
            out |= m >= 128
        if not out.any():
            raise ToolError(f"outline {target!r}: its mask is empty")
        return out

    return depth, mask_of


@tool(title="Walk a character", tags={"content"}, dest_arg=True)
async def walk_character(
    sprite: str,
    route: Annotated[list[Union[list[float], dict[str, Any]]], Field(json_schema_extra=_ROUTE_SCHEMA)],
    frames: Optional[int] = None,
    faces: Literal["right", "left"] = "right",
    pose: Literal["upright", "cling"] = "upright",
    height: Optional[float] = None,
    speed: float = 80.0,
    hide_margin: float = 0.012,
    min_occluder: float = 0.0008,
    hidden_rush: float = 3.0,
    fade_in: float = 0.5,
    fade_out: float = 0.5,
    fps: float = 25.0,
    playable: bool = True,
    ctx: Optional[Context] = None,
) -> dict:
    """Walk a character across the show's wall: it hides behind nearer parts of the building (the show's depth map) and, with pose="cling", climbs walls and rounds arches and outlines. Free, no spend.

    Load skill `character-walk` first: it covers making the sprite sheet (from a photo or a description), picking a route the wall will show, and checking the result.

    Reply: `video` (the mp4: black + the character, the projector light); `clip` (the engine-playable
    .mov, when playable); `seconds`, `frames`, `sprite_frames` (figures cut from the sheet), `height`;
    `timeline` (once a second: t, x, y, visible = the share of the character showing, null = off the canvas)
    and `hidden` ([t0, t1] stretches spent behind something): pick view_media moments from these.

    Args:
        sprite: The walk-cycle sheet: figures side by side, the same size, feet on one line, on pure black (or transparency), with clear black gaps between figures. One figure = no cycle, it bobs.
        route: Where it walks, in canvas pixels (y down), in order. [x, y] points join by straight lines; a point may be {x, y, depth?, scale?, speed?}. {outline: <region id or group:id>, from: [x, y], to: [x, y], via?: [x, y]} follows that region's edge. {center: [x, y], radius, start_deg, end_deg} is an arc (degrees counter-clockwise, 0 = right, 90 = up). Points off the canvas walk it in or out.
        frames: How many figures the sheet holds; omit to count the gaps. Given and the figures touch: equal columns.
        faces: Which way the figures face on the sheet.
        pose: upright = stands and faces the way it walks; cling = stands on the route itself, head away from it (out of the region for an outline, away from the centre for an arc), so it climbs sideways.
        height: Character height in canvas pixels; default 1/7 of the canvas height.
        speed: Pace in canvas pixels per second.
        hide_margin: How much nearer (depth units, 0..1) a part of the wall must be to hide the character. Raise it if it vanishes behind flat wall; lower it if it walks over a step that should hide it.
        min_occluder: Smallest part that may hide it, as a share of the canvas: smaller depth blips are noise and ignored (this is what stops edge flicker).
        hidden_rush: Speed multiplier while fully hidden, so long stretches behind a building aren't dead air (1 = real time).
        fade_in: Seconds to fade in at the start.
        fade_out: Seconds to fade out at the end.
        fps: Frame rate.
        playable: Also write the engine-playable clip beside the mp4 (`clip`, same render id).
    """
    from wzrd import walker

    if frames is not None and frames < 1:
        raise ToolError("frames must be at least 1")
    sheet = await resolve_input_async(sprite)
    depth, mask_of = await asyncio.to_thread(_show_inputs)
    out = library.output_path("walk_character", ".mp4", name="walk")
    try:
        res = await asyncio.to_thread(
            walker.render_walk, sheet, route, depth, out, frames=frames, faces=faces, height=height,
            mask_of=mask_of, fps=fps, speed=speed, pose=pose, margin=hide_margin, min_area=min_occluder,
            hidden_rush=hidden_rush, fade_in=fade_in, fade_out=fade_out)
    except ValueError as exc:
        raise ToolError(str(exc))
    reply = {"video": res.pop("path"), **res, "_provenance": {"est_usd": {}}}
    return await attach_clip(reply, "video", playable)
