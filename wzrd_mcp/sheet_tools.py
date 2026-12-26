"""Drawing sheets: `rectify_drawing` squares a phone photo of a sheet onto the open show's canvas.

The library side, and how to make the sheets, is `wzrd.sheets`. Free: no spend.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastmcp import Context
from fastmcp.exceptions import ToolError

from . import library, project
from .file_io import resolve_input_async
from .server import tool


@tool(title="Square a drawing sheet", tags={"content"}, dest_arg=True)
async def rectify_drawing(photo: str, ctx: Optional[Context] = None) -> dict:
    """Square a phone photo of one of the show's drawing sheets onto its canvas, so each stroke lands on the wall where it was drawn on the paper. Free, under a second.

    Load skill `drawing-sheets` first.

    Reply (all canvas-sized PNGs): `drawing` (the sheet, squared, paper flattened to white),
    `strokes` (only what was drawn, the printed lines removed, RGBA), `light` (the strokes as
    projector light on black: dark ink turns white, colours stay); `fit` (0-1, the share of the
    printed lines found in place), `page` (which printed sheet), `ink` (share of the canvas drawn on), `warnings`.

    Args:
        photo: A photo of the sheet, any way up; a covered or cut-off corner is fine.
    """
    from wzrd import sheets

    canvas = project.canvas()
    if canvas is None:
        raise ToolError("the open show has no locked canvas: finish its show setup first")
    src = await resolve_input_async(photo)
    stem = library.output_path("rectify_drawing", "", name=f"{Path(photo).stem}_sheet")
    try:
        res = await asyncio.to_thread(sheets.rectify_drawing, src, project.project_dir(), canvas, stem)
    except ValueError as exc:
        raise ToolError(str(exc))
    return {**res, "_provenance": {"est_usd": {}}}
