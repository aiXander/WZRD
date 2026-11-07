"""The `crowd_*` MCP tools a Maker calls, at `/mcp/<run token>` (D5).

The Conductor holds the draft piece, so a Maker edits one layer at a time and doesn't re-type its shaders on every look.
**The token binds a run to its one idea:** `TokenGate` resolves it from the URL on every request, and only for a run
still open, so an ended Maker's token is dead. Nothing a Maker sends can name another idea.

`MakerTools` holds the logic as plain methods; `crowd_server` wraps it in FastMCP. A failure a Maker can fix comes back as
`{"ok": false, ...}` in the reply rather than as an MCP error, and nothing changes.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastmcp import FastMCP
from fastmcp.server.dependencies import get_http_request
from fastmcp.utilities.types import Image
from starlette.responses import JSONResponse
from starlette.routing import Mount
from starlette.types import Receive, Scope, Send

from . import gate
from .clock import log
from .engine import EngineDown, EngineError
from .hub import HubDown
from .still import StillRunner, write_piece

if TYPE_CHECKING:
    from .conductor import Conductor

PREVIEW_AT = [1.0, 5.0, 9.0]
MAX_MOMENTS = 6
WAIT_CAP_S = 120.0
LONG_POLL_S = 25.0
SETTLED_NOT = ("running", "queued")
NOTE_MAX = 300
TITLE_MAX = 120
NOT_MAKING = "This idea isn't being made any more (handed in, withdrawn or stopped). Stop now."


class MakerTools:
    def __init__(self, c: Conductor, stills: StillRunner | None = None) -> None:
        self.c = c
        self.stills = stills or StillRunner()
        self.gate = gate.Gate(c, self.stills)

    def _making(self, idea: str) -> bool:
        row = self.c.store.idea(idea)
        return bool(row and row["state"] == "making")

    # -- crowd_status -----------------------------------------------------------------------------------------------
    def status(self, idea: str, phase: str, note: str = "") -> dict:
        if not self._making(idea):
            return {"ok": False, "error": NOT_MAKING}
        self.c.status(idea, (note or phase).strip()[:NOTE_MAX])
        return {"ok": True}

    # -- crowd_layer ------------------------------------------------------------------------------------------------
    async def layer(self, idea: str, id: str, layer: dict | None) -> dict:
        store = self.c.store
        if not self._making(idea):
            return {"ok": False, "error": NOT_MAKING}
        if layer is None:
            return {"ok": True, "layers": _ids(store.set_layer(idea, id, None))}
        kit = self.c.kit
        if kit is None:
            return {"ok": False, "error": "The surface isn't available right now. Try again."}
        errors = self._shape_problems(layer)
        if problem := gate.selector_problem(layer.get("select"), kit.regions, kit.groups):
            errors.append(problem)
        errors += self._bind_clips(idea, layer)
        wgsl_errors, checked = await self._check_wgsl(layer)
        if errors or wgsl_errors:
            reply: dict[str, Any] = {"ok": False, "changed": False}
            if errors:
                reply["errors"] = errors
            if wgsl_errors:
                reply["wgsl_errors"] = wgsl_errors
            return reply
        reply = {"ok": True, "layers": _ids(store.set_layer(idea, id, layer))}
        if not checked:
            reply["note"] = "The shader wasn't compile-checked just now; crowd_preview will."
        return reply

    @staticmethod
    def _shape_problems(layer: dict) -> list[str]:
        out = []
        effect = layer.get("effect")
        if not (isinstance(effect, str) and effect) and not isinstance(effect, dict):
            out.append("`effect` must be an effect id or an inline object")
        for owner in [layer, *(layer.get("stages") or [])]:
            inline = owner.get("effect")
            if not (isinstance(inline, dict) and inline.get("inline")):
                continue
            inputs = inline.get("inputs") or []
            declared = {i.get("name") for i in inputs if isinstance(i, dict)}
            extra = [k for k in (owner.get("params") or {}) if k not in declared]
            if extra:
                out.append(f"params {extra} aren't declared in the inline effect's `inputs`")
            if not isinstance(inline.get("wgsl"), str):
                out.append("an inline effect needs `wgsl`")
        return out

    def _bind_clips(self, idea: str, layer: dict) -> list[str]:
        """Clip paths land relative to the piece's folder, as `piece.json` wants them. A person's own image can be
        shown as it is: a Maker has no file tools, so it's copied in from the inbox here."""
        piece_dir = Path(self.c.store.piece(idea)["dir"])
        inbox = self.c.paths.inbox(idea)
        out = []
        for image in gate.image_params(layer):
            if "feed" in image:
                out.append("a piece can't read a feed")
                continue
            clip = image["clip"]
            if isinstance(clip, str) and os.path.isabs(clip):
                if gate.inside(Path(clip), inbox) and Path(clip).is_file():
                    shutil.copy2(clip, piece_dir / Path(clip).name)
                    clip = image["clip"] = Path(clip).name
                elif gate.inside(Path(clip), piece_dir):
                    clip = image["clip"] = os.path.relpath(os.path.realpath(clip), os.path.realpath(piece_dir))
            if problem := gate.asset_problem(clip, piece_dir):
                out.append(problem)
        return out

    async def _check_wgsl(self, layer: dict) -> tuple[list[dict], bool]:
        """Parse errors now, line-mapped to the shader's own source. (`crowd_preview` catches what parses but won't
        validate.) An engine that isn't there can't check: not the Maker's problem."""
        errors: list[dict] = []
        for owner in [layer, *(layer.get("stages") or [])]:
            effect = owner.get("effect")
            if not (isinstance(effect, dict) and isinstance(effect.get("wgsl"), str)):
                continue
            try:
                result = await self.c.engine.call("wgsl.validate", {"source": effect["wgsl"]})
            except (EngineDown, EngineError) as exc:
                log.info("wgsl.validate unavailable: %s", exc)
                return errors, False
            errors += [{**({"stage": owner["id"]} if owner is not layer and "id" in owner else {}),
                        "line": d.get("line"), "col": d.get("column"), "message": d.get("message")}
                       for d in result.get("diagnostics") or []]
        return errors, True

    # -- crowd_preview ----------------------------------------------------------------------------------------------
    async def preview(self, idea: str, at: list[float] | None = None) -> tuple[dict, list[str]]:
        """(the verdict, still paths)."""
        if not self._making(idea):
            return {"ok": False, "error": NOT_MAKING}, []
        piece = self.c.store.piece(idea)
        layers = piece["draft"]["layers"]
        kit = self.c.kit
        if not layers or kit is None:
            return {"ok": False, "error": "Nothing to show yet: the draft has no layers."}, []
        moments = at or PREVIEW_AT
        if len(moments) > MAX_MOMENTS or any(t < 0 for t in moments):
            return {"ok": False, "error": f"`at` takes up to {MAX_MOMENTS} moments in seconds from 0 up."}, []
        scene = write_piece(Path(piece["dir"]), kit.pack_dir, layers)
        report = await self.stills.run(scene, moments, Path(piece["dir"]) / "stills")
        caps = self.c.settings.current().caps
        reply = {"ok": report.ok, "at": moments, "warnings": report.warnings, "errors": report.errors,
                 "gpu_ms": report.gpu_ms, "gpu_cap_ms": caps["gpu_ms"], "layers": report.layers,
                 "layer_cap": caps["layers"], "clips": report.clips, "clip_cap": caps["clips"]}
        return reply, report.stills

    # -- crowd_submit -----------------------------------------------------------------------------------------------
    async def submit(self, idea: str, title: str, note: str, turn_s: float | None = None) -> dict:
        if not self._making(idea):
            return {"ok": False, "error": NOT_MAKING}
        c = self.c
        result = await self.gate.check(idea)
        if not result.ok:
            c.events.emit("gate_refused", id=idea, refused=result.refused)
            return {"ok": False, "refused": result.refused, "warnings": result.warnings}
        if not self._making(idea):  # withdrawn while the Gate ran
            return {"ok": False, "error": NOT_MAKING}
        c.submit_piece(idea, title.strip()[:TITLE_MAX], note.strip()[:NOTE_MAX], turn_s, result.stills)
        c.events.emit("gate_passed", id=idea, gpu_ms=result.gpu_ms, warnings=result.warnings)
        return {"ok": True, "warnings": result.warnings, "gpu_ms": result.gpu_ms,
                "message": "Handed in: your piece has joined the wall's queue. You're done, stop now."}

    # -- crowd_wait -------------------------------------------------------------------------------------------------
    async def wait(self, jobs: list[str], timeout_s: float = WAIT_CAP_S) -> dict:
        """Blocks on the hub's long poll, so a Maker spends no turns polling. A job the hub doesn't know reads as
        settled, so a typo can't hold a run for the whole wait."""
        deadline = time.monotonic() + min(max(0.0, timeout_s), WAIT_CAP_S)
        version: int | None = None
        while True:
            left = deadline - time.monotonic()
            try:
                reply = await self.c.hub.jobs(version, wait=min(LONG_POLL_S, max(0.0, left)))
            except HubDown as exc:
                return {"ok": False, "error": f"The hub isn't answering: {exc}"}
            rows = {j["job"]: j for j in reply.get("jobs") or [] if j["job"] in jobs}
            settled = all((rows[j]["status"] if j in rows else "unknown") not in SETTLED_NOT for j in jobs)
            if settled or left <= 0:
                return {"ok": True, "settled": settled, "jobs": [_job_view(rows.get(j), j) for j in jobs]}
            version = reply.get("version")


def _ids(layers: list[dict]) -> list[str]:
    return [x.get("id") for x in layers]


def _job_view(row: dict | None, job: str) -> dict:
    if row is None:
        return {"job": job, "status": "unknown"}
    keys = ("job", "tool", "status", "outputs", "error", "est_usd", "elapsed_s", "eta_s")
    view = {k: row[k] for k in keys if row.get(k) not in (None, [])}
    if phase := (row.get("progress") or {}).get("phase"):
        view["phase"] = phase
    return view


# -- the MCP surface --------------------------------------------------------------------------------------------------
def _idea() -> str:
    return get_http_request().scope["crowd_run"]["idea"]


def crowd_server(tools: MakerTools) -> FastMCP:
    mcp: FastMCP = FastMCP("crowd")

    # All async: FastMCP runs a plain `def` tool on a worker thread, and the store belongs to this one.
    @mcp.tool
    async def crowd_status(phase: str, note: str = "") -> dict:
        """Update the line on the person's phone. `note` is what they read; `phase` is used when there's no note."""
        return tools.status(_idea(), phase, note)

    @mcp.tool
    async def crowd_layer(id: str, layer: dict | None) -> dict:
        """Set one layer of the draft; `layer: null` removes it. Replies at once with selector and WGSL errors,
        line-mapped; an error means nothing changed."""
        return await tools.layer(_idea(), id, layer)

    @mcp.tool
    async def crowd_preview(at: list[float] | None = None):  # text alone, or text + images: so no return type
        """Render the draft on the wall photo at these moments (seconds), and report errors and GPU cost. One call
        renders every moment asked for (at most 6), so ask for several at once."""
        reply, stills = await tools.preview(_idea(), at)
        return [json.dumps(reply), *(Image(path=path) for path in stills)] if stills else reply

    @mcp.tool
    async def crowd_submit(title: str, note: str, turn_s: float | None = None) -> dict:
        """Hand in the draft. The Gate checks it: a refusal says what to fix, and you resubmit. On a pass the piece
        joins the wall's queue and you stop. `title` is the work's name, chosen after the last preview: evocative, not
        a description of the content. `note` goes to the person; `turn_s` is an optional length hint."""
        return await tools.submit(_idea(), title, note, turn_s)

    @mcp.tool
    async def crowd_wait(jobs: list[str], timeout_s: float = WAIT_CAP_S) -> dict:
        """Block until these render jobs settle or the timeout passes (120 s at most; call again if `settled` is
        false). Returns each job's status and outputs. Use this rather than polling `jobs`."""
        return await tools.wait(jobs, timeout_s)

    return mcp


class TokenGate:
    """Everything under `/mcp/<token>` goes to one FastMCP app, with the token's run in the ASGI scope."""

    def __init__(self, c: Conductor, app: Any) -> None:
        self.c = c
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        token = scope["path"].removeprefix(scope.get("root_path", "")).strip("/").split("/")[0]
        run = self.c.store.open_run_by_token(token) if token else None
        if run is None:
            await JSONResponse({"error": "unknown or finished run"}, status_code=404)(scope, receive, send)
            return
        await self.app({**scope, "crowd_run": run, "path": "/", "raw_path": b"/", "root_path": ""}, receive, send)


def mount(c: Conductor, stills: StillRunner | None = None) -> tuple[Mount, contextlib._AsyncGeneratorContextManager]:
    """The `/mcp` route, and the context manager that has to wrap the app's life (FastMCP's session manager)."""
    app = crowd_server(MakerTools(c, stills)).http_app(path="/", stateless_http=True, json_response=True,
                                                       transport="streamable-http")

    @contextlib.asynccontextmanager
    async def lifespan() -> AsyncIterator[None]:
        async with app.lifespan(app):
            yield

    return Mount("/mcp", app=TokenGate(c, app)), lifespan()
