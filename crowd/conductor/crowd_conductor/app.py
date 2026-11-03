"""The Conductor's one port, 127.0.0.1:8790: Console at `/`, its API at `/api/*`, Maker tools at `/mcp/<run token>`.

`extra_routes` is how the next lanes plug in without changing this file's shape:
- `console.py` passes the page at `/`, `/media/*` and `/api/log/*`; the API below is what the page polls.

The Maker tools are always mounted at `/mcp` (`maker_tools.mount`): a fake Maker just never calls them.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import BaseRoute, Route

from . import maker_tools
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

    tools_route, tools_life = maker_tools.mount(conductor)

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        async with tools_life:
            await conductor.start()
            yield
            await conductor.stop()

    routes = [
        *extra_routes,
        Route("/api/state", state),
        Route("/api/action/{verb}", action, methods=["POST"]),
        tools_route,
    ]
    return Starlette(routes=routes, lifespan=lifespan)
