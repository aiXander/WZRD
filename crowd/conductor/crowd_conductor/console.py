"""The Console (D9): `console.html` at `/`, this gig's images at `/media/<path>`, the Makers' logs as a readable page at
`/log` (`logview.py`; one job's unfolded log at `/log/<idea>`) and raw at `/api/log/<idea>`.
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

from . import logview

if TYPE_CHECKING:
    from .conductor import Conductor

PAGE = Path(__file__).with_name("console.html")
CSP = "default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'"
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
LOG_TAIL_BYTES = 400_000
LOG_PAGE_BYTES = 40_000_000  # the readable page parses the whole log up to this; images make logs MBs long


def inside(root: Path, wanted: str) -> Path | None:
    """`wanted` under `root`, after following every `..` and link; None if that leaves `root`."""
    real_root = os.path.realpath(root)
    real = os.path.realpath(os.path.join(real_root, wanted))
    return Path(real) if real.startswith(real_root + os.sep) else None


def _tail(path: Path, limit: int = LOG_TAIL_BYTES) -> tuple[str, bool]:
    """The last `limit` bytes of `path`, and whether that cut anything off."""
    with open(path, "rb") as fh:
        size = fh.seek(0, os.SEEK_END)
        fh.seek(max(0, size - limit))
        return fh.read().decode("utf-8", "replace"), size > limit


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def jobs(c: Conductor) -> list[dict]:
    """Every idea that has had a Maker, the most recently started first, as `logview` folds it."""
    by_idea: dict[str, list[dict]] = {}
    for run in c.store.runs():
        by_idea.setdefault(run["idea"], []).append(run)
    seen: dict[str, int] = {}
    nth: dict[str, int] = {}
    for idea in c.store.ideas():
        seen[idea["device"]] = nth[idea["id"]] = seen.get(idea["device"], 0) + 1
    out = []
    for idea_id, runs in by_idea.items():
        idea = c.store.idea(idea_id)
        if idea is None:
            continue
        ends = [r["ended"] for r in runs]
        who = idea["nickname"] or "Someone"
        out.append({"id": idea_id, "who": who + (f" ({_ordinal(nth[idea_id])})" if nth.get(idea_id, 1) > 1 else ""),
                    "title": idea["title"], "prompt": idea["prompt"], "state": idea["state"],
                    "inputs": c._media_urls(idea["inbox"] or []), "started": min(r["started"] for r in runs),
                    "last_start": max(r["started"] for r in runs), "ended": None if None in ends else max(ends),
                    "usd": c.store.idea_usd(idea_id), "runs": len(runs), "live": idea["state"] == "making"})
    return sorted(out, key=lambda j: j["last_start"], reverse=True)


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
            text, _ = await asyncio.to_thread(_tail, c.paths.run_log(idea))
        except OSError:
            return PlainTextResponse(f"{idea} has no log yet", status_code=404)
        return PlainTextResponse(text, headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})

    async def logs_page(request: Request) -> Response:
        now, listed = c.clock.now(), jobs(c)
        if request.query_params.get("part") == "list":  # the page's 5 s poll
            return HTMLResponse(logview.job_list(listed), headers={"Cache-Control": "no-store", "X-Now": repr(now)})
        return HTMLResponse(logview.page(listed, now),
                            headers={"Content-Security-Policy": CSP, "Cache-Control": "no-store"})

    async def log_body(request: Request) -> Response:
        idea_id = request.path_params["idea"]
        if c.store.idea(idea_id) is None:
            return PlainTextResponse("no such idea", status_code=404)
        try:
            text, cut = await asyncio.to_thread(_tail, c.paths.run_log(idea_id), LOG_PAGE_BYTES)
        except OSError:
            text, cut = "", False
        if cut:  # drop the line the cut landed in
            text = text.partition("\n")[2]
        html = await asyncio.to_thread(logview.body, text, cut)
        return HTMLResponse(html, headers={"Content-Security-Policy": CSP, "Cache-Control": "no-store"})

    return [Route("/", page), Route("/media/{path:path}", media), Route("/log", logs_page),
            Route("/log/{idea}", log_body), Route("/api/log/{idea}", run_log)]
