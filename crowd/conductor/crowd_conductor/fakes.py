"""Stand-ins for the engine, the cloud and the hub, speaking the real protocols over real sockets.

Shapes come from `render-core/src/ws.rs` + `rpc.rs` + D7 (engine), D11 (cloud), `wzrd_mcp/hub.py` + `jobs.py` (hub).
`simulate` and the tests run against these; nothing here is in the production path.
"""

from __future__ import annotations

import asyncio
import json
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from PIL import Image, ImageDraw
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .actions import GIG_START
from .store import WITHDRAWABLE


def _free_socket() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    return sock


class HttpFake:
    """A Starlette app on an ephemeral loopback port."""

    def __init__(self) -> None:
        self.url = ""
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task | None = None

    def routes(self) -> list[Route]:
        raise NotImplementedError

    async def start(self) -> None:
        sock = _free_socket()
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        config = uvicorn.Config(Starlette(routes=self.routes()), log_level="critical", lifespan="off")
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None
        self._task = asyncio.create_task(self._server.serve(sockets=[sock]))
        while not self._server.started:
            await asyncio.sleep(0.005)

    async def stop(self) -> None:
        if self._server and self._task:
            self._server.should_exit = True
            self._server.force_exit = True
            await asyncio.gather(self._task, return_exceptions=True)


# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class FeedState:
    playing: str | None = None
    cued: str | None = None


class FakeEngine:
    """`hello`, `telemetry.subscribe`, `feed.*`, `overlay.set`, `scene.getState`, `scene.load` with `base_rev`.

    `reading` follows the live leg: a reader in the live scene with its fader up. A clip whose name holds "missing"
    makes `feed.cue` warn, as a clip that fails to open does. `log` records every call that reached it.
    """

    def __init__(self, scene: dict | None = None, clock: Any = None) -> None:
        self.url = ""
        self.port = 0
        self.clock = clock
        self.feed = FeedState()
        self.overlay: dict | None = None
        self.design = scene or {"version": 1, "pack": "packs/p", "layers": []}
        self.live = json.loads(json.dumps(self.design))
        self.rev = 1
        self.fader = 1.0
        self.feeds_supported = True
        self.audio_state = "down"  # the sticky `audio_freshness` channel
        self.audio_level = 0.0  # what one `audio` frame reads
        self.go_delay_s = 0.0
        self.log: list[dict] = []
        self._server: Any = None
        self._clients: set[Any] = set()
        self._subscribed: set[Any] = set()

    @property
    def reading(self) -> bool:
        return self.fader > 0 and _scene_reads(self.live)

    def payload(self) -> dict:
        return {"crowd": {"playing": self.feed.playing, "cued": self.feed.cued, "reading": self.reading}}

    async def start(self) -> None:
        if not self.port:
            sock = _free_socket()
            self.port = sock.getsockname()[1]
            self.url = f"ws://127.0.0.1:{self.port}"
            self._server = await serve(self._conn, sock=sock, max_size=None)
        else:
            self._server = await serve(self._conn, "127.0.0.1", self.port, max_size=None, reuse_address=True)

    async def stop(self) -> None:
        """The engine going away: sockets close, and feeds + overlay are runtime-only, so they're gone."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self._subscribed.clear()
        self.feed = FeedState()
        self.overlay = None
        self.log.append({"t": self._now(), "method": "<stopped>"})

    def _now(self) -> float | None:
        return self.clock.now() if self.clock else None

    async def _conn(self, ws: Any) -> None:
        self._clients.add(ws)
        try:
            async for raw in ws:
                await self._handle(ws, json.loads(raw))
        except ConnectionClosed:
            pass
        finally:
            self._clients.discard(ws)
            self._subscribed.discard(ws)

    async def _handle(self, ws: Any, req: dict) -> None:
        rid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
        self.log.append({"t": self._now(), "method": method, "params": params, "reading": self.reading})
        if method == "feed.go" and params.get("id") is not None and self.go_delay_s:
            await asyncio.sleep(self.go_delay_s)
        try:
            result = self._call(ws, method, params)
        except ValueError as exc:
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": str(exc)}}))
            return
        await ws.send(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}))
        if method == "telemetry.subscribe":
            await self._emit_audio(ws, params.get("channels", []))
        if method == "telemetry.subscribe" or method in ("feed.cue", "feed.go"):
            await self.emit()

    def _call(self, ws: Any, method: str, p: dict) -> Any:
        if method == "hello":
            return {"ok": True, "actor": p["actor"], "epoch": 1, "rev": self.rev}
        if method == "telemetry.subscribe":
            if "feeds" in p.get("channels", []):
                self._subscribed.add(ws)
            return {"ok": True, "subscription_id": 1, "channels": p.get("channels", [])}
        if method.startswith("feed.") and not self.feeds_supported:
            raise ValueError(f"unknown method: {method}")
        if method == "feed.get":
            return self.payload()
        if method == "feed.cue":
            warnings = [f"clip {c} failed to open" for c in _clips(p.get("layers") or []) if "missing" in c]
            if p["id"] and "broken" in p["id"]:
                raise ValueError("cue: bad plan")
            self.feed.cued = p["id"]
            return {"ok": True, "warnings": warnings}
        if method == "feed.go":
            if p["id"] is None:
                self.feed = FeedState()
                return {"ok": True}
            if p["id"] != self.feed.cued:
                raise ValueError(f"{p['id']} isn't cued (cued: {self.feed.cued})")
            self.feed = FeedState(playing=p["id"])
            return {"ok": True}
        if method == "overlay.set":
            self.overlay = p
            return {"ok": True}
        if method == "scene.getState":
            scene = self.live if p.get("leg") == "live" else self.design
            return {"json": json.dumps(scene), "leg": p.get("leg", "design"), "scene_dir": "/show", "epoch": 1,
                    "rev": self.rev}
        if method == "scene.load":
            base = p.get("base_rev")
            if base is not None and base != self.rev:
                raise ValueError(f"design moved to rev {self.rev}; re-read and retry")
            self.design = json.loads(p["json"])
            self.rev += 1
            return {"ok": True, "epoch": 1, "rev": self.rev}
        if method == "wgsl.validate":  # a line holding BROKEN doesn't parse
            bad = [n for n, line in enumerate(p["source"].splitlines(), 1) if "BROKEN" in line]
            return {"ok": not bad, "diagnostics": [{"severity": "error", "line": n, "column": 3, "end_line": n,
                                                    "end_column": 4, "message": "expected expression"} for n in bad]}
        raise ValueError(f"unknown method: {method}")

    async def _emit_audio(self, ws: Any, channels: list[str]) -> None:
        for channel, payload in (("audio_freshness", {"state": self.audio_state, "last_packet_ms": 0}),
                                 ("audio", {"band_low": self.audio_level, "band_mid": 0.0, "band_high": 0.0})):
            if channel in channels:
                await ws.send(json.dumps({"jsonrpc": "2.0", "method": "telemetry.event",
                                          "params": {"channel": channel, "payload": payload}}))

    async def emit(self) -> None:
        msg = json.dumps({"jsonrpc": "2.0", "method": "telemetry.event",
                          "params": {"channel": "feeds", "payload": self.payload()}})
        for ws in list(self._subscribed):
            try:
                await ws.send(msg)
            except ConnectionClosed:
                self._subscribed.discard(ws)

    # -- the operator's hands in the app ----------------------------------------------------------------------------
    async def take(self) -> None:
        self.live = json.loads(json.dumps(self.design))
        await self.emit()

    async def take_look_without_reader(self) -> None:
        self.live = {**self.live, "layers": [ly for ly in self.live.get("layers", []) if not _layer_reads(ly)]}
        await self.emit()

    async def bump_design(self) -> None:
        """Someone else edits the draft."""
        self.rev += 1

    def calls(self, method: str) -> list[dict]:
        return [entry for entry in self.log if entry["method"] == method]


def _layer_reads(layer: dict) -> bool:
    image = (layer.get("params") or {}).get("image")
    return isinstance(image, dict) and "feed" in image


def _scene_reads(scene: dict) -> bool:
    return any(_layer_reads(ly) for ly in scene.get("layers") or [])


def _clips(layers: list[dict]) -> list[str]:
    out = []
    for layer in layers:
        image = (layer.get("params") or {}).get("image")
        if isinstance(image, dict) and image.get("clip"):
            out.append(image["clip"])
    return out


# ---------------------------------------------------------------------------------------------------------------------
class FakeCloud(HttpFake):
    """D11's sync contract: an idea with no state row is sent again until the Conductor returns a state for it."""

    def __init__(self, token: str = "test-token", slug: str = "sim") -> None:
        super().__init__()
        self.token = token
        self.slug = slug
        self.ideas: dict[str, dict] = {}
        self.states: dict[str, dict] = {}
        self.withdrawn: set[str] = set()
        self.gig: dict[str, Any] = {"state": GIG_START}
        self.banned: list[str] = []
        self.snapshot: dict | None = None
        self.offline = False
        self.drop_replies = 0  # apply the POST, lose the response
        self.syncs = 0
        self.purged: list[str] = []
        self.gig_pushes: list[dict] = []
        self.assets: list[str] = []
        self.images: dict[str, bytes] = {}

    def add_idea(self, id: str, device: str, prompt: str, created_at: float, *, nickname: str | None = None,
                 images: list[str] | None = None) -> dict:
        idea = {"id": id, "device": device, "nickname": nickname or f"Nick {device}", "prompt": prompt,
                "images": images or [], "created_at": created_at}
        self.ideas[id] = idea
        return idea

    def image_url(self, name: str, data: bytes) -> str:
        self.images[name] = data
        return f"{self.url}/img/{name}"

    def routes(self) -> list[Route]:
        return [Route("/api/conductor/sync", self._sync, methods=["POST"]),
                Route("/api/conductor/gig", self._gig, methods=["POST"]),
                Route("/api/conductor/asset", self._asset, methods=["POST"]),
                Route("/api/conductor/purge", self._purge, methods=["POST"]),
                Route("/img/{name}", self._img)]

    def _authorized(self, request: Request) -> bool:
        return request.headers.get("authorization") == f"Bearer {self.token}"

    async def _sync(self, request: Request) -> Response:
        if self.offline:
            return JSONResponse({"error": "offline"}, status_code=503)
        if not self._authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        body = await request.json()
        self.syncs += 1
        for update in body.get("updates", []):
            self.states[update["id"]] = update
        self.snapshot = body.get("snapshot")
        if "gig_state" in body:
            self.gig["state"] = body["gig_state"]
        if "banned" in body:
            self.banned = body["banned"]
        reply = {"new_ideas": [i for k, i in self.ideas.items() if k not in self.states and k not in self.withdrawn],
                 # Until the Conductor answers: `withdrawn`, or a state past `ready` (too late, the piece stays).
                 "withdrawn": [k for k in self.withdrawn if k not in self.states
                               or self.states[k]["state"] in WITHDRAWABLE],
                 "gig": {"state": self.gig["state"]}}
        if self.drop_replies > 0:
            self.drop_replies -= 1
            return JSONResponse({"error": "lost"}, status_code=502)
        return JSONResponse(reply)

    async def _gig(self, request: Request) -> Response:
        if not self._authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        self.gig_pushes.append(await request.json())
        return JSONResponse({"ok": True})

    async def _asset(self, request: Request) -> Response:
        if self.offline:
            return JSONResponse({"error": "offline"}, status_code=503)
        form = await request.form()
        name = form["file"].filename
        self.assets.append(name)
        return JSONResponse({"url": f"{self.url}/assets/{len(self.assets)}-{name}"})

    async def _purge(self, request: Request) -> Response:
        self.purged.append((await request.json())["gig"])
        return JSONResponse({"ok": True})

    async def _img(self, request: Request) -> Response:
        data = self.images.get(request.path_params["name"])
        return Response(data, media_type="application/octet-stream") if data else Response(status_code=404)


# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class FakeJob:
    job: str
    tool: str
    dest: str
    est_usd: float
    started: float
    status: str = "running"
    progress: dict | None = None
    ended: float | None = None

    def to_dict(self) -> dict:
        # `wzrd_mcp/jobs.py::_job_dict`
        return {"job": self.job, "tool": self.tool, "status": self.status, "by": "agent", "args": {},
                "started": self.started, "ended": self.ended, "duration_s": None, "est_usd": self.est_usd,
                "error": None, "outputs": [], "dest": self.dest, "project": "show", "session": None,
                "progress": self.progress}


@dataclass
class FakeHub(HttpFake):
    show: str = "show"
    show_dir: str = ""
    tf_local_state: str = "ready"
    cap_usd: float = 200.0
    down: bool = False
    jobs: dict[str, FakeJob] = field(default_factory=dict)
    cancelled: list[str] = field(default_factory=list)
    version: int = 0
    frames: dict[str, dict] = field(default_factory=dict)  # clip file name -> what check_frames finds in it
    not_sheets: set[str] = field(default_factory=set)  # photo file names rectify_drawing refuses
    rectified: list[dict] = field(default_factory=list)  # each rectify_drawing call's body

    def __post_init__(self) -> None:
        super().__init__()
        self._changed = asyncio.Event()

    def add_job(self, job: str, tool: str, dest: str, est_usd: float, started: float,
                progress: dict | None = None) -> FakeJob:
        self.jobs[job] = FakeJob(job, tool, dest, est_usd, started, progress=progress)
        self._bump()
        return self.jobs[job]

    def finish_job(self, job: str, status: str = "done") -> None:
        self.jobs[job].status = status
        self._bump()

    def _bump(self) -> None:
        self.version += 1
        self._changed.set()
        self._changed = asyncio.Event()

    def routes(self) -> list[Route]:
        return [Route("/api/hello", self._hello), Route("/api/project", self._project),
                Route("/api/jobs", self._jobs), Route("/api/jobs/cancel", self._cancel, methods=["POST"]),
                Route("/api/tf/backends", self._backends), Route("/api/spend", self._spend),
                Route("/api/tool", self._tool, methods=["POST"])]

    def _gone(self) -> Response | None:
        return Response(status_code=503) if self.down else None

    async def _hello(self, request: Request) -> Response:
        return self._gone() or JSONResponse({"app": "wzrd-hub", "api": 1, "pid": 1})

    async def _project(self, request: Request) -> Response:
        name = request.query_params.get("project") or self.show
        return self._gone() or JSONResponse({"project": name, "project_dir": self.show_dir, "exists": True})

    async def _jobs(self, request: Request) -> Response:
        if gone := self._gone():
            return gone
        seen, wait = request.query_params.get("version"), float(request.query_params.get("wait", 0) or 0)
        if seen is not None and str(self.version) == seen and wait > 0:
            try:
                await asyncio.wait_for(self._changed.wait(), min(wait, 30.0))
            except TimeoutError:
                pass
        rows = [j.to_dict() for j in self.jobs.values()]
        since = request.query_params.get("since")
        if since is not None:
            rows = [j for j in rows if j["status"] in ("running", "queued") or j["started"] >= float(since)]
        return JSONResponse({"version": self.version, "now": 0, "jobs": rows, "spend": {}})

    async def _cancel(self, request: Request) -> Response:
        if gone := self._gone():
            return gone
        job = (await request.json())["job"]
        self.cancelled.append(job)
        if job in self.jobs:
            self.jobs[job].status = "cancelled"
            self._bump()
        return JSONResponse({"job": job, "status": "cancelled"})

    async def _backends(self, request: Request) -> Response:
        return self._gone() or JSONResponse({"modal": {}, "local": {"state": self.tf_local_state}})

    async def _tool(self, request: Request) -> Response:
        """`wzrd_mcp/hub.py::run_tool`, for the tools the Conductor calls: `check_frames` (clean unless `frames` says
        otherwise) and `rectify_drawing` (squares every photo but `not_sheets`, writing nothing)."""
        if gone := self._gone():
            return gone
        body = await request.json()
        if body["tool"] == "rectify_drawing":
            self.rectified.append(body)
            photo, dest = Path(body["args"]["photo"]), Path(body["args"]["dest"])
            if photo.name in self.not_sheets:
                return JSONResponse({"error": "couldn't find the sheet's four corner squares"}, status_code=400)
            stem = dest / f"{photo.stem}_sheet"
            return JSONResponse({**{k: f"{stem}.{k}.png" for k in ("drawing", "strokes", "light")},
                                 "fit": 0.97, "page": "1_simple", "ink": 0.02, "warnings": []})
        media = Path(body["args"]["media"])
        clean = {"flash": {"status": "pass"}, "loop_seam": {"status": "pass"}, "haze": {"status": "pass"}}
        return JSONResponse({"media": str(media), "verdict": "pass",
                             "checks": {**clean, **self.frames.get(media.name, {})}})

    async def _spend(self, request: Request) -> Response:
        return self._gone() or JSONResponse({"today_usd": 0.0, "cap_usd": self.cap_usd, "running_usd": 0.0})


# ---------------------------------------------------------------------------------------------------------------------
def write_fixture_show(folder: Path, regions: list[dict] | None = None, *, identity: dict | None = None,
                       groups: list[dict] | None = None, size: tuple[int, int] = (320, 180)) -> Path:
    """A small show folder with a real pack on disk: `scene.json`, `packs/p/{pack.json, masks, surface*}`."""
    w, h = size
    regions = regions or [
        {"id": "tower_l", "label": "Left tower", "bbox": [0, 0, w // 3, h]},
        {"id": "clock", "label": "Clock", "bbox": [w // 3, 0, 2 * w // 3, h // 2]},
        {"id": "door", "label": "Door", "bbox": [w // 3, h // 2, 2 * w // 3, h]},
        {"id": "tower_r", "label": "Right tower", "bbox": [2 * w // 3, 0, w, h]},
    ]
    pack = folder / "packs" / "p"
    (pack / "masks").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (40, 40, 50)).save(pack / "surface.png")
    Image.new("RGB", size, (200, 190, 170)).save(pack / "surface_lit.png")
    entries = []
    for n, region in enumerate(regions):
        mask = Image.new("L", size, 0)
        x0, y0, x1, y1 = region["bbox"]
        ImageDraw.Draw(mask).rectangle([x0, y0, x1 - 1, y1 - 1], fill=255)
        name = f"masks/{n:03d}_{region['id']}.png"
        mask.save(pack / name)
        entries.append({**region, "mask": name, "centroid": [(x0 + x1) / 2, (y0 + y1) / 2], "z": n})
    (pack / "pack.json").write_text(json.dumps({
        "version": 1, "projector_resolution": list(size), "surface": "surface.png", "surface_lit": "surface_lit.png",
        "regions": entries, "region_count": len(entries), "groups": groups or []}))
    if identity is not None:
        (pack / "identity.json").write_text(json.dumps(identity))
    (folder / "scene.json").write_text(json.dumps({"version": 1, "pack": "packs/p", "layers": []}))
    return folder
