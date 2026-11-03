"""The Console (D9): `console.html` at `/`, this gig's images at `/media/<path>`, a Maker's log at `/api/log/<idea>`.
The page reads `GET /api/state` and acts through `POST /api/action/<verb>`, both in `app.py`.

The port is bound to localhost and has no login. Audience text and images pass through here, so the page sends a CSP
that loads nothing from elsewhere and `/media` serves only images, only from under this gig's folder.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import TYPE_CHECKING

from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from starlette.routing import BaseRoute, Route

if TYPE_CHECKING:
    from .conductor import Conductor

PAGE = Path(__file__).with_name("console.html")
CSP = "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'"
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
LOG_TAIL_BYTES = 400_000


def inside(root: Path, wanted: str) -> Path | None:
    """`wanted` under `root`, after following every `..` and link; None if that leaves `root`."""
    real_root = os.path.realpath(root)
    real = os.path.realpath(os.path.join(real_root, wanted))
    return Path(real) if real.startswith(real_root + os.sep) else None


def _tail(path: Path) -> str:
    with open(path, "rb") as fh:
        size = fh.seek(0, os.SEEK_END)
        fh.seek(max(0, size - LOG_TAIL_BYTES))
        return fh.read().decode("utf-8", "replace")


def routes(c: Conductor) -> list[BaseRoute]:
    async def page(request: Request) -> Response:
        # Read per request, so a page edit needs a reload and not a Conductor restart.
        return HTMLResponse(PAGE.read_text(), headers={"Content-Security-Policy": CSP, "Cache-Control": "no-store"})

    async def media(request: Request) -> Response:
        path = inside(c.paths.root, request.path_params["path"])
        kind = IMAGE_TYPES.get(path.suffix.lower()) if path else None
        if path is None or kind is None or not path.is_file():
            return PlainTextResponse("not found", status_code=404)
        return FileResponse(path, media_type=kind, headers={"X-Content-Type-Options": "nosniff"})

    async def run_log(request: Request) -> Response:
        idea = request.path_params["idea"]
        if c.store.idea(idea) is None:
            return PlainTextResponse("no such idea", status_code=404)
        try:
            text = await asyncio.to_thread(_tail, c.paths.run_log(idea))
        except OSError:
            return PlainTextResponse(f"{idea} has no log yet", status_code=404)
        return PlainTextResponse(text, headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})

    return [Route("/", page), Route("/media/{path:path}", media), Route("/api/log/{idea}", run_log)]
