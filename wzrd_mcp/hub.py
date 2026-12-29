"""The hub: one long-lived HTTP process the app and every Claude session share.

`python -m wzrd_mcp` serves `/mcp` (agents) and `/api/*` (the app's JSON)
from one Starlette app on 127.0.0.1:8787. This module owns the parts that
make it a *hub*:

- **Singleton** — `hub.lock` (`{pid, port, started}` in the library's
  `.wzrd/`). A second start finds a live hub answering `/api/hello` and
  exits 0; a stale lock is taken over.
- **Idle exit** — no request, no in-flight call and no running job for
  `idle_s` (default 1 h) → SIGTERM to itself (uvicorn shuts down cleanly).
  The long-lived `GET /mcp` stream a connected Claude session holds open
  does not count as activity.
- **Restart onto new code** — once its own code (`wzrd_mcp/`, `wzrd/`) has
  changed and stayed quiet for `CODE_SETTLE_S`, and nothing uses the hub
  (`in_use`, the same test the app runs at its start), the hub stops and
  re-executes itself in place (`__main__`): same pid, so `hub.lock` stays
  valid and the app waits on it instead of spawning a second hub.
- **`/api/*`** — JSON routes over `library.py` / `jobs.py` / `assets.py` /
  `prompts.py`, and the tool modules the app drives (render queue, clips,
  show setup). Errors are `{error}` with 400 (bad request) or
  500. Destructive operations (delete) exist only here, never as MCP tools;
  deletes are soft (the trash, flushed by a hub thread after 30 min).
- **Local only** (`LocalOnly`, outermost in `asgi_app`) — there is no key:
  the threat is a web page in a browser on this Mac (or a DNS-rebinding
  name) sending requests to 127.0.0.1:8787. Every request must name a
  loopback host on the hub's port in `Host`, and a request that carries an
  `Origin` must come from `ALLOWED_ORIGINS` (the app's webview, the Vite dev
  server). Clients that send no `Origin` — the app's Rust proxy, MCP clients,
  crowd's makers, scripts, curl — pass unchanged. The webview itself never
  calls the hub (its calls go through the shell's `hub_call`), so the hub
  sends no CORS headers.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterator, Optional

from fastmcp.exceptions import ToolError, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from . import desk, jobs, library, project
from ._log import _emit
from .server import mcp

APP_NAME = "wzrd-hub"
API_VERSION = 1
IDLE_EXIT_S = 3600.0
STOPPING = False  # set at the start of shutdown (`__main__.HubServer`)
RESTARTING = False  # set when the hub stops to re-execute onto new code: it keeps hub.lock
#: A code edit must sit this long untouched before the hub restarts onto it: an agent
#: may be mid-way through several files, and a half-written one would crash the new hub.
CODE_SETTLE_S = 60.0
#: An agent call this recent means an agent is working with the hub (the app's `AGENT_RECENT`).
AGENT_RECENT_S = 60.0
#: The hub's code. Only `.py` and `tools_config.json`: the hub writes other JSON beside them itself.
CODE_ROOTS = (Path(__file__).parent, Path(__file__).parent.parent / "wzrd")
_started = time.time()


def hello() -> dict:
    return {"app": APP_NAME, "version": mcp.version, "api": API_VERSION, "pid": os.getpid(),
            "media_root": str(library.media_root()), "db": str(library.db_path()),
            "schema": library.SCHEMA_VERSION, "started": _started}


# The app's wzrd-app/src-tauri/src/hub.rs reads these keys and hub.lock ({pid, port}); this file is their source.
def usage(own_requests: int = 0) -> dict:
    """Who is using the hub right now — the app reads it at startup and restarts an
    unused hub so it runs fresh code. `own_requests`: the caller's own in-flight
    request(s), not counted. `mcp_idle_s` is None until an agent has called."""
    return {"inflight": max(0, Activity.inflight - own_requests),
            "jobs": jobs.running_here(),
            "mcp_streams": Activity.mcp_streams,
            "mcp_idle_s": None if Activity.last_mcp is None else round(time.time() - Activity.last_mcp, 1),
            "agent_live": desk.playing()}


def in_use(u: dict) -> Optional[str]:
    """Why a hub with this `usage` counts as in use, or None. Mirrors the app's
    `hub.rs::in_use`, so the hub restarts itself exactly when the app would (which, starting
    up, has no agent on the wall to wait for)."""
    if u.get("agent_live"):
        return "an agent plays the wall"
    if u["jobs"]:
        return f"{u['jobs']} job(s) running"
    if u["inflight"]:
        return f"{u['inflight']} call(s) in flight"
    if u["mcp_streams"]:
        return f"{u['mcp_streams']} MCP client(s) connected"
    if u["mcp_idle_s"] is not None and u["mcp_idle_s"] < AGENT_RECENT_S:
        return f"an agent called {u['mcp_idle_s']:.0f} s ago"
    return None


def code_stamp(roots: tuple = CODE_ROOTS) -> float:
    """The newest modification time among the hub's code files."""
    return max((p.stat().st_mtime for root in roots for p in root.rglob("*")
                if (p.suffix == ".py" or p.name == "tools_config.json") and "__pycache__" not in p.parts),
               default=0.0)


def stale_code(started_stamp: float, now: float, roots: tuple = CODE_ROOTS) -> Optional[str]:
    """Why the hub should restart onto new code now (changed since *started_stamp*,
    quiet for `CODE_SETTLE_S`, nothing using the hub), or None."""
    stamp = code_stamp(roots)
    if stamp <= started_stamp or now - stamp < CODE_SETTLE_S or in_use(usage()):
        return None
    return f"its code changed {now - stamp:.0f} s ago"


# ---------------------------------------------------------------------------
# Singleton lock
# ---------------------------------------------------------------------------
def lock_path() -> Path:
    return library.wzrd_dir() / "hub.lock"


def _hub_answers(port: int) -> Optional[dict]:
    import httpx

    try:
        r = httpx.get(f"http://127.0.0.1:{port}/api/hello", timeout=2)
        data = r.json()
        return data if data.get("app") == APP_NAME else None
    except Exception:  # noqa: BLE001
        return None


def acquire_lock(port: int) -> Optional[dict]:
    """Take `hub.lock`. Returns the running hub's hello instead if one answers."""
    path = lock_path()
    try:
        held = json.loads(path.read_text())
    except (OSError, ValueError):
        held = None
    if held and held.get("pid") != os.getpid():
        running = _hub_answers(int(held.get("port", port)))
        if running:
            return running
    path.write_text(json.dumps({"pid": os.getpid(), "port": port, "started": _started}) + "\n")
    return None


def release_lock() -> None:
    path = lock_path()
    try:
        if json.loads(path.read_text()).get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        pass


# ---------------------------------------------------------------------------
# Activity + idle exit
# ---------------------------------------------------------------------------
class Activity:
    """ASGI middleware: stamps the last request and counts in-flight calls."""

    last = time.time()
    inflight = 0
    mcp_streams = 0  # open `GET /mcp` streams (a client listening for server events)
    last_mcp: Optional[float] = None  # last agent call on `/mcp` (Claude Code holds no stream)

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # The streaming GET a connected MCP client holds open isn't activity.
        path, get = scope.get("path", ""), scope.get("method") == "GET"
        is_mcp = path.startswith("/mcp")
        stream = get and is_mcp
        # The app keeps an `/api/jobs?wait=` long-poll open at all times: activity (the
        # idle exit waits), but not a call in flight, or the hub would never count as unused.
        # So is the desk's wait for an agent's next act.
        long_poll = get and path in ("/api/jobs", "/api/desk/next") and b"wait=" in scope.get("query_string", b"")
        if is_mcp:
            Activity.last_mcp = time.time()
        if stream:
            Activity.mcp_streams += 1
        else:
            Activity.last = time.time()
            Activity.inflight += not long_poll
        try:
            await self.app(scope, receive, send)
        finally:
            if stream:
                Activity.mcp_streams -= 1
            else:
                Activity.inflight -= not long_poll
                Activity.last = time.time()
            if is_mcp:
                Activity.last_mcp = time.time()


#: Browser origins that may call the hub: the Tauri webview (macOS `tauri://localhost`; Windows and Linux
#: `http(s)://tauri.localhost`) and the Vite dev server (`devUrl`, the browser seat).
ALLOWED_ORIGINS = frozenset({"tauri://localhost", "http://tauri.localhost", "https://tauri.localhost",
                             "http://localhost:1420", "http://127.0.0.1:1420"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})


def refusal(host: Optional[str], origin: Optional[str], port: int) -> Optional[str]:
    """Why a request with these `Host` / `Origin` headers is refused, or None when it may pass."""
    name, _, got_port = (host or "").lower().rpartition(":")
    if name not in LOOPBACK_HOSTS or got_port != str(port):
        return f"the hub answers only requests to 127.0.0.1:{port} (Host: {host!r})"
    if origin is not None and origin.lower().rstrip("/") not in ALLOWED_ORIGINS:
        return f"the hub refuses browser requests from {origin!r}"
    return None


class LocalOnly:
    """ASGI middleware: refuses (403) every request `refusal` rejects, before anything else sees it."""

    def __init__(self, app, port: int):
        self.app, self.port = app, port

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
            reason = refusal(headers.get("host"), headers.get("origin"), self.port)
            if reason:
                _emit(f"[hub] refused {scope.get('method')} {scope.get('path')}: {reason}")
                await JSONResponse({"error": reason}, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def asgi_app(port: int):
    """The hub's whole HTTP stack (`python -m wzrd_mcp`): local-only guard → activity → timing → /mcp + /api."""
    from ._log import TimingMiddleware

    return LocalOnly(Activity(TimingMiddleware(mcp.http_app(transport="streamable-http"))), port)


def start_idle_watch(idle_s: float, restart: Callable[[str], None]) -> None:
    """Every ≤ 30 s: exit after *idle_s* without use (0 = never), and call *restart*
    (why) once the hub's code is stale (`stale_code`)."""
    started_stamp = code_stamp()

    def watch() -> None:
        while True:
            time.sleep(min(30.0, max(1.0, idle_s / 4)) if idle_s > 0 else 30.0)
            now = time.time()
            idle = now - Activity.last
            if idle_s > 0 and Activity.inflight == 0 and jobs.running_here() == 0 and idle >= idle_s:
                _emit(f"[hub] idle for {idle:.0f}s with no running job — shutting down")
                release_lock()
                os.kill(os.getpid(), signal.SIGTERM)
                return
            if why := stale_code(started_stamp, now):
                restart(why)
                return

    threading.Thread(target=watch, name="wzrd-hub-idle", daemon=True).start()


# ---------------------------------------------------------------------------
# /api routes
# ---------------------------------------------------------------------------
Handler = Callable[[Request, dict], Awaitable[Any]]


def api(path: str, methods: tuple[str, ...] = ("GET",)):
    def deco(fn: Handler) -> Handler:
        async def handler(request: Request) -> Response:
            try:
                body: dict = {}
                if request.method in ("POST", "PUT"):
                    raw = await request.body()
                    body = json.loads(raw) if raw.strip() else {}
                    if not isinstance(body, dict):
                        raise ValueError("body must be a JSON object")
                out = await fn(request, body)
                return out if isinstance(out, Response) else JSONResponse(out)
            except (ValueError, KeyError, ToolError, ValidationError, FileNotFoundError) as exc:  # the request's fault
                return JSONResponse({"error": str(exc)}, status_code=400)
            except Exception as exc:  # noqa: BLE001
                _emit(f"[hub] {request.method} {path} failed: {exc!r}")
                return JSONResponse({"error": str(exc)}, status_code=500)

        mcp.custom_route(path, methods=list(methods))(handler)
        return fn

    return deco


def _q(request: Request, key: str, default: Any = None) -> Any:
    return request.query_params.get(key, default)


def _thread(fn, *args, **kwargs):
    return asyncio.to_thread(fn, *args, **kwargs)


@contextmanager
def _as_app(show: Optional[str] = None) -> Iterator[None]:
    """A route's tool calls run as the app (their jobs say `by: "app"`), on the app's
    explicit show when it names one: the setup wizard works on its own show while the
    engine plays another. Omitted = the show open in the app. Only the app reaches
    this; agents have no way to name a show."""
    by = jobs.current_by.set("app")
    pin = project.call_project.set(project.slugify(show)) if show else None
    try:
        yield
    finally:
        if pin is not None:
            project.call_project.reset(pin)
        jobs.current_by.reset(by)


async def _start_job(name: str, args: dict, show: Optional[str] = None) -> dict:
    """Start tool *name* (agent or app-only) as the app with `wait=false`, on *show*
    when the wizard works on one that isn't open: its parsed reply, which carries the `job`."""
    t = await mcp.local_provider.get_tool(name)
    with _as_app(show):
        res = await t.run({**args, "wait": False})
    return json.loads(res.content[0].text)


def _running_job(tool: str, out: str) -> Optional[str]:
    """The running *tool* job already writing *out*: a second click joins it."""
    return next((j["job"] for j in jobs.recent(200, "running")
                 if j["tool"] == tool and j["args"].get("out") == out), None)


def _trash_siblings(out: str, pattern: str) -> None:
    """Earlier crops' outputs beside *out* (`pattern`) go to the trash: only the locked crop's line up."""
    stale = [str(p) for p in Path(out).parent.glob(pattern) if str(p) != out]
    if stale:
        library.delete(stale, False)


@api("/api/hello")
async def _hello(request, body):
    # This request is itself in flight (`Activity`), hence own_requests=1.
    return {**hello(), "usage": await _thread(usage, 1)}


# -- roots ------------------------------------------------------------------
@api("/api/roots", ("GET", "POST"))
async def _roots(request, body):
    if request.method == "POST":
        return await _thread(library.add_root, body["path"])
    return {"roots": library.roots()}


@api("/api/roots/remove", ("POST",))
async def _roots_remove(request, body):
    return await _thread(library.remove_root, body["path"])


# -- library ----------------------------------------------------------------
@api("/api/library/list")
async def _list(request, body):
    return await _thread(library.list_folder, _q(request, "dir") or str(library.media_root()))


@api("/api/library/item")
async def _item(request, body):
    ref = _q(request, "id") or _q(request, "path")
    if not ref:
        raise ValueError("pass ?id= or ?path=")
    return await _thread(library.render, ref)


@api("/api/library/index", ("POST",))
async def _index(request, body):
    if "paths" in body:  # the deck grid: tiles with no picture
        return {"thumbs": await _thread(library.index_paths, body["paths"])}
    out = await _thread(library.index_tree, body.get("path") or body["dir"], bool(body.get("deep", True)))
    return {**out, "pending": library.pending_count()}


@api("/api/library/label", ("POST",))
async def _label(request, body):
    refs = list(body.get("ids") or []) + list(body.get("paths") or [])
    if not refs:
        raise ValueError("pass ids and/or paths")
    kw: dict[str, Any] = {k: body[k] for k in ("tags", "add_tags", "remove_tags") if k in body}
    for k in ("score", "notes"):
        if k in body:
            kw[k] = body[k]
    return {"renders": await _thread(library.label, refs, **kw)}


@api("/api/library/move", ("POST",))
async def _move(request, body):
    dest = body.get("dest") or body["dest_dir"]
    return {"moved": await _thread(library.move, body["paths"], dest, bool(body.get("siblings", True)))}


@api("/api/library/delete", ("POST",))
async def _delete(request, body):
    return await _thread(library.delete, body["paths"], bool(body.get("siblings", True)))


@api("/api/library/delete_scored", ("POST",))
async def _delete_scored(request, body):
    return await _thread(library.purge, body["dir"], int(body["max_score"]),
                         bool(body.get("recursive", False)), bool(body.get("dry_run", False)),
                         int(body.get("min_score") or 0))


@api("/api/library/signal", ("POST",))
async def _signal(request, body):
    return await _thread(library.add_signal, body.get("id") or body["path"], body["kind"], body.get("seconds"))


@api("/api/library/tags")
async def _tags(request, body):
    return {"tags": await _thread(library.all_tags)}


# -- selection ---------------------------------------------------------
@api("/api/selection", ("GET", "PUT", "POST"))
async def _selection(request, body):
    if request.method in ("PUT", "POST"):
        return await _thread(library.set_selection, body)
    return await _thread(library.selection)


# -- the desk: an agent's acts on the wall (desk.py) ---------------------
@api("/api/desk/next")
async def _desk_next(request, body):
    """The desk waits here for the next act (`?wait=<s>`); `live` says whether the AGENT switch is on."""
    return {"act": await desk.next_act(min(float(_q(request, "wait", 0) or 0), 30.0), _q(request, "live") == "1",
                                        lambda: STOPPING)}


@api("/api/desk/done", ("POST",))
async def _desk_done(request, body):
    desk.done(body["id"], bool(body["ok"]), str(body["text"]))
    return {"ok": True}


# -- jobs + spend -----------------------------------------------------------
@api("/api/jobs")
async def _jobs(request, body):
    """Long-poll: `?version=<v>&wait=<s>` returns when the job set changed
    (or after `wait` s, max 30). `?since=<epoch>` keeps running jobs plus
    those started or ended since then."""
    seen = _q(request, "version")
    wait = min(float(_q(request, "wait", 0) or 0), 30.0)
    deadline = time.time() + wait
    while seen is not None and str(jobs.version()) == seen and time.time() < deadline and not STOPPING:
        await asyncio.sleep(0.25)
    rows = await _thread(jobs.recent, int(_q(request, "limit", 50) or 50))
    since = _q(request, "since")
    if since is not None:
        t = float(since)
        rows = [j for j in rows if j["status"] in jobs.ACTIVE or j["started"] >= t or (j["ended"] or 0) >= t]
    return {"version": jobs.version(), "now": time.time(), "jobs": rows, "spend": await _thread(jobs.spend)}


@api("/api/jobs/cancel", ("POST",))
async def _jobs_cancel(request, body):
    return await jobs.cancel(body["job"])


# -- TextureFlow render queue (docs/TODO/textureflow-render-queue.md, hub API contract) --
@api("/api/tf/backends")
async def _tf_backends(request, body):
    from . import tf_queue

    return await tf_queue.backends()


@api("/api/tf/queue")
async def _tf_queue_view(request, body):
    from . import tf_queue

    return await tf_queue.queue_view()


@api("/api/tf/modal", ("POST",))
async def _tf_modal(request, body):
    from . import tf_queue

    return tf_queue.set_modal_slots(body.get("slots"))


@api("/api/tf/local", ("POST",))
async def _tf_local(request, body):
    from . import tf_queue

    return await tf_queue.local_action(str(body.get("action") or ""))


@api("/api/jobs/reorder", ("POST",))
async def _jobs_reorder(request, body):
    from . import tf_queue

    return await tf_queue.reorder(body["backend"], [str(j) for j in body.get("order") or []])


@api("/api/jobs/move", ("POST",))
async def _jobs_move(request, body):
    from . import tf_queue

    await tf_queue.move(body["job"], body["backend"])
    return await _thread(jobs.get, body["job"])


@api("/api/estimate", ("POST",))
async def _estimate(request, body):
    tool = body["tool"]
    if tool not in jobs.ESTIMATORS:
        raise ValueError(f"no estimate for {tool!r} (free, or not a render tool)")
    usd = await _thread(jobs.estimate, tool, body.get("args") or {}, int(body.get("count", 1)))
    return {"tool": tool, "usd": usd, "spend": await _thread(jobs.spend)}


#: Where the app's TextureFlow renders land, under the show folder (not the Studio
#: target folder, which tends to be the style images' own folder).
_APP_TF_DIR = (project.GENERATED, "textureflow")


def _app_dest(tool: str, args: dict) -> dict:
    """An app-started `texture_flow` with no `dest` → the show's
    `generated/textureflow/`; no show open → unchanged (the Studio target folder).
    Other tools take `library.dest_dir`'s default (the show's `generated/`)."""
    if tool != "texture_flow" or args.get("dest"):
        return args
    show = project.active_show()
    if not show:
        return args
    return {**args, "dest": str(project.project_dir(show).joinpath(*_APP_TF_DIR))}


@api("/api/render", ("POST",))
async def _render(request, body):
    """Start `count` render jobs from the app: each is the MCP tool
    called with `wait=false`, recorded `by: "app"`, on the top-level `project`
    if given. Errors before submit (bad args, spend cap, unknown region) come
    back as 400."""
    name, args, count = body["tool"], dict(body.get("args") or {}), int(body.get("count", 1))
    t = await mcp.get_tool(name)
    if t is None or "render" not in (t.tags or set()):
        raise ValueError(f"{name!r} is not a render tool")
    if not 1 <= count <= 12:
        raise ValueError("count must be 1-12")
    started = []
    with _as_app(body.get("project")):
        args = _app_dest(name, args)
        for _ in range(count):
            res = await t.run({**args, "wait": False})
            started.append(json.loads(res.content[0].text))
    return {"jobs": started}


@api("/api/render/rebase", ("POST",))
async def _render_rebase(request, body):
    """A render's recorded args for a re-run in the open show (or `project`): another
    show's surface, maps, pack files and growth masks swapped for this show's own
    (`assets.rebase_args`: `{args, swapped, missing}`). Nothing starts."""
    from . import assets

    return await _thread(assets.rebase_args, dict(body.get("args") or {}), _show(body.get("project")))


@api("/api/clips/import", ("POST",))
async def _clips_import(request, body):
    """Video files dropped on a clip deck → playable clips: see what each needs
    (`media_tools.plan_import`) and start the conversions. Replies with the plan
    + each converting entry's `job`; the deck points its slots at `clip` now,
    and a slot lights up when its file lands."""
    from .media_tools import plan_import

    plan = await _thread(plan_import, [str(p) for p in body["paths"]])
    for entry in plan:
        if entry["action"] != "convert":
            continue
        if entry["running"]:
            entry["job"] = entry["running"]
            continue
        try:
            started = await _start_job("make_playable", {"video": entry["source"], "codec": entry["codec"],
                                                         "out": entry["clip"]})
            entry["job"] = started.get("job")
        except Exception as exc:  # one bad file must not lose the rest of the batch
            entry.update(action="skip", clip=None, reason=str(exc))
    return {"clips": plan}


@api("/api/clips/smooth", ("GET", "POST"))
async def _clips_smooth(request, body):
    """Frame interpolation for a clip. GET: can this machine do it (the app hides
    the action if not). POST {path, factor}: a smoothed clip for it, `ready` if the
    file exists, else its job. The deck swaps its slot over when the file lands."""
    from wzrd.interpolate import available

    from .media_tools import smooth_path

    if request.method == "GET":
        ok, why = await _thread(available)
        return {"available": ok, "reason": why}
    src = Path(body["path"]).resolve()
    factor = int(body["factor"])
    clip = await _thread(smooth_path, src, factor)
    return await _derived_clip("smooth_clip", clip, {"video": str(src), "factor": factor})


async def _derived_clip(tool: str, clip: Path, args: dict) -> dict:
    """A clip baked from another by *tool* at *clip*: `ready` when the file is there,
    else the job writing it (a second click joins the running one)."""
    if clip.exists():
        return {"clip": str(clip), "action": "ready", "job": None}
    running = await _thread(_running_job, tool, str(clip))
    if running:
        return {"clip": str(clip), "action": "running", "job": running}
    started = await _start_job(tool, {**args, "out": str(clip)})
    return {"clip": str(clip), "action": "running", "job": started.get("job")}


@api("/api/surface/alignment", ("GET", "POST"))
async def _surface_alignment(request, body):
    """GET: the alignment maps the wizard offers (`wzrd.align_aids.catalog`).
    POST, show setup's "Lock in this crop": start the projector-alignment clip for
    the locked crop {image, out, maps?}. Replies {clip, job} at once; the deck slot
    points at `clip` and lights up when the job lands it. Earlier runs'
    alignment clips beside it go to the trash: ~100 MB each, and only the
    locked crop's lines up with the wall."""
    if request.method == "GET":
        from wzrd.align_aids import catalog

        return {"maps": catalog()}
    out = str(Path(body["out"]).resolve())
    await _thread(_trash_siblings, out, "*_alignment.mov")
    running = await _thread(_running_job, "alignment_clip", out)
    if running:
        return {"clip": out, "job": running}
    args = {"image": body["image"], "out": out, **({"maps": list(body["maps"])} if body.get("maps") else {})}
    # The clip belongs to the show whose folder it lands in, not the one open in the app.
    try:
        show = Path(out).relative_to(project.projects_root().resolve()).parts[0]
    except ValueError:
        show = None
    return {"clip": out, "job": (await _start_job("alignment_clip", args, show)).get("job")}


@api("/api/surface/depth", ("POST",))
async def _surface_depth(request, body):
    """Show setup's "Lock in this crop": start the crop's depth map {image, project, out?}
    (`estimate_depth`, a background job). Replies {depth, job} at once, or
    {depth: null, unavailable} on a machine that can't run the model. Earlier crops'
    depth maps beside it (the model's and the tuned pair) go to the trash: only the
    locked crop's line up."""
    from wzrd import depth as wdepth
    from wzrd.depth_tune import outputs_for

    ok, why = await _thread(wdepth.available)
    if not ok:
        return {"depth": None, "job": None, "unavailable": why}
    image = str(Path(body["image"]).resolve())
    out = str(Path(body.get("out") or wdepth.depth_path_for(image)).resolve())
    tuned = outputs_for(out)
    for keep, pattern in ((out, "*_depth.png"), (str(tuned["depth"]), "*_depth_tuned.png"), (str(tuned["relief"]), "*_relief.png")):
        await _thread(_trash_siblings, keep, pattern)
    running = await _thread(_running_job, "estimate_depth", out)
    if running:
        return {"depth": out, "job": running}
    started = await _start_job("estimate_depth", {"image": image, "out": out, "project": body["project"]})
    return {"depth": out, "job": started.get("job")}


#: The depth-tuning modal's working copy: the last show's model map, fitted once
#: (`wzrd.depth_tune.Tuner`), keyed by file + mtime + width.
_DEPTH_TUNER: dict = {}
DEPTH_PREVIEW_WIDTH = 640


def _depth_preview(show: str, dials: Optional[dict], relief_view: str) -> dict:
    import base64

    import cv2

    from wzrd import depth_tune as dt

    show_dir = project.project_dir(show)
    running = next((j["job"] for j in jobs.recent(200, "running") if j["tool"] == "estimate_depth"
                    and Path(str(j["args"].get("out") or "/")).is_relative_to(show_dir)), None)
    base = dt.show_base(show_dir)
    if running or base is None:
        return {"ready": False, "job": running}
    key = (str(base), base.stat().st_mtime_ns, DEPTH_PREVIEW_WIDTH)
    if _DEPTH_TUNER.get("key") != key:
        _DEPTH_TUNER.update(key=key, tuner=dt.Tuner(dt.read_base(base), DEPTH_PREVIEW_WIDTH))
    tuner = _DEPTH_TUNER["tuner"]
    saved = dt.saved_dials(show_dir, base)
    dials = saved if dials is None else dt.clean_dials(dials)
    maps = tuner.maps(dials)

    def url(img) -> str:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

    relief = dt.picture_signed(maps) if relief_view == "signed" else dt.shade_relief(maps["relief"], maps["kept"])
    return {
        "ready": True, "job": None, "dials": dials, "saved": saved, "defaults": dt.DEFAULTS, "limits": dt.LIMITS,
        "tuned": dt.outputs_for(base)["depth"].is_file(),
        "domain": list(tuner.domain), "histogram": tuner.histogram(),
        "near_cut": round(float(maps["near"].mean()), 4), "far_cut": round(float(maps["far"].mean()), 4),
        "depth": url(dt.picture_depth(maps)), "relief": url(relief),
    }


@api("/api/surface/depth/preview", ("POST",))
async def _surface_depth_preview(request, body):
    """Show setup's depth-tuning modal {project, dials?, relief?: "light" | "signed"}: the
    show's depth and relief maps as *dials* would make them (omitted: its saved dials),
    on a small copy of the depth model's map, as data-URL pictures, with what the range
    slider needs (`domain`, `histogram`, the shares `near_cut` / `far_cut` take). Tens
    of ms. `{ready: false, job}` while the crop's depth job runs or before there is one.
    Saving is the app-only `tune_depth` tool."""
    return await _thread(_depth_preview, _show(body.get("project")), body.get("dials"), body.get("relief") or "light")


PREVIEW_KEEP = 12  # crops whose alignment previews stay cached


def _alignment_previews(lit: str, dark: Optional[str]) -> dict:
    """The map previews of a crop, simulated on its wall, cached by the crops'
    paths + mtimes under the library's `.wzrd/align_previews/` (newest
    `PREVIEW_KEEP` kept)."""
    import hashlib
    import shutil

    from wzrd.align_aids import MAPS, simulate_previews

    files = [Path(p).resolve() for p in (lit, dark) if p]
    key = hashlib.sha1("|".join(f"{f}:{f.stat().st_mtime_ns}" for f in files).encode()).hexdigest()[:16]
    home = library.wzrd_dir() / "align_previews"
    out = home / key
    paths = {m: out / f"{m}.jpg" for m in MAPS}
    if not all(p.exists() for p in paths.values()):
        paths = simulate_previews(files[0], out, files[1] if len(files) > 1 else None)
        for old in sorted((d for d in home.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)[:-PREVIEW_KEEP]:
            shutil.rmtree(old, ignore_errors=True)
    return {"maps": [{"id": m, "path": str(p)} for m, p in paths.items()]}


@api("/api/surface/alignment/previews", ("POST",))
async def _surface_alignment_previews(request, body):
    """Show setup's map picker: each alignment map of the crop {lit, dark?} as the
    wall model predicts it on the facade. A few seconds the first time, cached after."""
    return await _thread(_alignment_previews, body["lit"], body.get("dark"))


@api("/api/jobs/item")
async def _job(request, body):
    return await _thread(jobs.get, _q(request, "job") or "")


@api("/api/spend", ("GET", "POST"))
async def _spend(request, body):
    if request.method == "POST":
        await _thread(jobs.set_daily_cap, float(body["cap_usd"]))
    return await _thread(jobs.spend)


@api("/api/recipes")
async def _recipes(request, body):
    from .recipe_tools import recipes_table

    return await _thread(recipes_table, _q(request, "name"))


@api("/api/textureflow/spec")
async def _textureflow_spec(request, body):
    """The TextureFlow arg spec texture_flow was built from (tf_spec: cache or
    snapshot) — the Render panel reads its knobs' ranges and defaults here."""
    from . import tf_spec

    return tf_spec.public()


# -- show setup: project info + named assets ----------------------------
def _show(name: Optional[str]) -> str:
    return project.slugify(name) if name else project.active_project()


def project_info(name: Optional[str] = None) -> dict:
    from wzrd.utils import NANO_BANANA_SIZES

    from . import assets

    catalog = {
        "roles": assets.ROLES,
        "canvases": [{"name": k, "w": w, "h": h} for k, (w, h) in NANO_BANANA_SIZES.items()],
        "existing_projects": project.list_projects(),
    }
    show = project.slugify(name) if name else project.active_show()
    if not show:  # the wizard's show picker still needs the list and the canvas choices
        return {"project": None, "project_dir": None, "exists": False, "canvas": None, "layout": {},
                "assets": {}, "has_scene": False, "scene_path": None, "scene_pack": None, **catalog}
    from wzrd.pack import scene_pack

    root = project.project_dir(show)
    scene = root / "scene.json"
    try:
        pack = scene_pack(root)
    except (OSError, ValueError):
        pack = None
    return {**project.describe(show), **catalog, "has_scene": scene.is_file(), "scene_path": str(scene),
            "scene_pack": pack.name if pack else None}


@api("/api/project")
async def _project(request, body):
    return await _thread(project_info, _q(request, "project"))


@api("/api/project/assets", ("POST",))
async def _project_assets(request, body):
    from . import assets

    show, name = _show(body.get("project")), body["name"]
    if body.get("path") is None:
        out = await _thread(assets.unpin, name, name=show)
    else:
        out = await _thread(assets.pin, name, body["path"], note=body.get("note"), by="app", name=show)
    return {"assets": out}


@api("/api/project/decks", ("GET", "POST"))
async def _project_decks(request, body):
    """GET: what each show's decks hold (`{shows: {name: {decks, clips, generators}}}`), for
    show setup's "Decks from" picker. POST {project, from, scene?}: bring show `from`'s decks,
    tiles and layers into `project`, fitted to its wall (`deck_import.import_decks`)."""
    from . import deck_import

    if request.method == "GET":
        return {"shows": await _thread(deck_import.counts)}
    return await _thread(deck_import.import_decks, body["from"], _show(body.get("project")), body.get("scene", True))


@api("/api/project/region_inputs")
async def _region_inputs(request, body):
    """A region's mask + surface cut to its box — the Render panel's auto-fill."""
    from . import provenance

    return await _thread(provenance.region_inputs, request.query_params["region"], _show(_q(request, "project")))


# -- any non-render tool, synchronously ---------------------------------
@api("/api/tool", ("POST",))
async def _tool(request, body):
    return await run_tool(body["tool"], dict(body.get("args") or {}), body.get("project"))


async def run_tool(name: str, args: dict, show: Optional[str] = None):
    """Run one tool as the app and return its JSON — agent tools and the
    app-only ones (`tool(app_only=True)`: the show-setup steps, hidden from
    /mcp), hence the provider lookup. `show` is the app's explicit show, for
    any tool; an app-only tool's own `project` arg wins. Render tools go through
    /api/render (jobs); destructive tools are never run from here."""
    t = await mcp.local_provider.get_tool(name)
    if t is None:
        raise ValueError(f"no tool {name!r} (or it is disabled)")
    if "render" in (t.tags or set()):
        raise ValueError(f"{name!r} is a render tool — use /api/render")
    if t.annotations is not None and t.annotations.destructive_hint:
        raise ValueError(f"{name!r} is destructive — not callable from /api/tool")
    with _as_app(show):
        res = await t.run(args)
    texts = [c.text for c in res.content if getattr(c, "type", None) == "text"]
    if len(texts) == 1 and len(res.content) == 1:
        try:
            return json.loads(texts[0])
        except ValueError:
            pass
    return {"content": texts}


# -- prompt templates ---------------------------------------------------
@api("/api/prompts", ("GET", "POST"))
async def _prompts(request, body):
    from . import prompts

    if request.method == "POST":
        return await _thread(prompts.save_prompt, body["kind"], body["name"], body["prompt"],
                             body.get("scope") or "project", _show(body.get("project")),
                             body.get("notes"), body.get("from"))
    return {"prompts": await _thread(prompts.list_prompts, _q(request, "kind") or None,
                                     _show(_q(request, "project")))}


# -- trash --------------------------------------------------------------
@api("/api/trash")
async def _trash(request, body):
    return await _thread(library.trash_list)


@api("/api/trash/restore", ("POST",))
async def _trash_restore(request, body):
    return await _thread(library.trash_restore, list(body["ids"]))


@api("/api/trash/flush", ("POST",))
async def _trash_flush(request, body):
    ids = body.get("ids")
    return await _thread(library.trash_flush, list(ids) if ids is not None else None)


TRASH_SWEEP_S = 60.0


def start_trash_flusher() -> None:
    """Flush trash older than `library.TRASH_TTL_S`: overdue entries now, then
    every `TRASH_SWEEP_S`."""
    def sweep() -> None:
        while True:
            try:
                n = library.trash_flush(older_than_s=library.TRASH_TTL_S)["flushed"]
                if n:
                    _emit(f"[hub] trash: flushed {n} file(s) older than {library.TRASH_TTL_S:.0f}s")
            except Exception as exc:  # noqa: BLE001 — keep sweeping
                _emit(f"[hub] trash flush failed: {exc!r}")
            time.sleep(TRASH_SWEEP_S)

    threading.Thread(target=sweep, name="wzrd-hub-trash", daemon=True).start()
