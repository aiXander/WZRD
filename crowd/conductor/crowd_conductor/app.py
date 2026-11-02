"""The Conductor's one port, 127.0.0.1:8790: Console at `/`, its API at `/api/*`, Maker tools at `/mcp/<run token>`.

`extra_routes` is how the next lanes plug in without changing this file's shape:
- `console.py` passes a `Route("/", ...)` serving `console.html`; the API below is already what it polls.
- `maker_tools.py` passes a `Mount("/mcp", ...)` ahead of the reserved route; `store.open_run_by_token(token)` resolves
  token -> run -> idea, and only for a run still open.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import BaseRoute, Route

from .conductor import Conductor


def build_app(conductor: Conductor, extra_routes: Sequence[BaseRoute] = ()) -> Starlette:
    async def state(request: Request) -> JSONResponse:
        return JSONResponse(conductor.state())

    async def action(request: Request) -> JSONResponse:
        raw = await request.body()
        try:
            params = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return JSONResponse({"ok": False, "error": "body must be JSON"}, status_code=400)
        return JSONResponse(await conductor.actions.dispatch(request.path_params["verb"], params))

    async def mcp_reserved(request: Request) -> JSONResponse:
        if conductor.store.open_run_by_token(request.path_params["token"]) is None:
            return JSONResponse({"error": "unknown or finished run"}, status_code=404)
        return JSONResponse({"error": "Maker tools aren't mounted yet"}, status_code=503)

    async def console_placeholder(request: Request) -> PlainTextResponse:
        return PlainTextResponse(f"Conductor for {conductor.gig.slug}. The Console page isn't built yet: /api/state.")

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        await conductor.start()
        yield
        await conductor.stop()

    routes = [
        *extra_routes,
        Route("/api/state", state),
        Route("/api/action/{verb}", action, methods=["POST"]),
        Route("/mcp/{token}", mcp_reserved, methods=["GET", "POST", "DELETE"]),
        Route("/", console_placeholder),
    ]
    return Starlette(routes=routes, lifespan=lifespan)
