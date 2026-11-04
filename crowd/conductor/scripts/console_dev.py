"""The real Conductor and Console on fakes, for looking at the page. Nothing is spent or written outside a temp folder.

    uv run python scripts/console_dev.py [--port 8791] [--make-s 25] [--engine ws://127.0.0.1:<port> --show-dir <dir>]
                                         [--page <draft console.html>]

Fake hub, cloud and `FakeMaker`; a fake engine unless `--engine` points at a throwaway real one (never :9123). The
`/dev/*` routes play the room's and the operator's side:

    POST /dev/idea {prompt?, device?, nickname?, image?: bool}    someone sends an idea
    POST /dev/ready {id?, layers?, title?, note?, prompt?}         a finished piece, without a Maker
    POST /dev/still {idea?}                                       a running Maker's preview still (the first one's)
    POST /dev/take | /dev/no_reader                               TAKE the draft | TAKE a look with no reader (fake engine)
    POST /dev/fader {value}                                       the reader's fader (fake engine)
    POST /dev/hub {down?, show?, cap_usd?, local?}                 stop the hub, open another show, ...
    POST /dev/engine {up: bool}                                   the fake engine goes away or returns
    POST /dev/audio {state?, level?}                              the fake engine's audio
    POST /dev/pause {reason}                                      a Maker paused the Dispatcher (auth, bad init)
    POST /dev/limit {seconds}                                     Claude at its usage limit for a while
    POST /dev/usage {window, utilization, resetsAt?, status?}      a `rate_limit_event`
    POST /dev/alert {key, message}                                a Maker's alert
    POST /dev/spend {idea, tool, usd} | /dev/claude {idea, usd}   book money
    GET  /dev/log                                                 what reached the fake engine, overlay state too
    POST /dev/promote                                             TAKE on the --engine one (throwaway only)
    GET  /dev/snapshot                                            `preview.snapshot` on the --engine one, as a JPEG
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import itertools
import json
import shutil
import tempfile
from pathlib import Path

import uvicorn
from PIL import Image, ImageDraw
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from crowd_conductor import console, preflight
from crowd_conductor.app import build_app
from crowd_conductor.clock import Clock
from crowd_conductor.conductor import Conductor
from crowd_conductor.fakes import FakeCloud, FakeEngine, FakeHub, write_fixture_show
from crowd_conductor.paths import GigPaths
from crowd_conductor.settings import Gig
from crowd_conductor.simulate import SIM_AGENT, FakeMaker
from crowd_conductor.sync import CloudClient

SLUG = "dev"
WEB_URL = "https://wzrd-crowd.vercel.app"
NAMES = ["Violet Moth", "Quiet Otter", "Brass Heron", "Night Lynx", "Salt Fox", "Paper Crane"]
PROMPTS = ["a tiger walks along the east tower and stops to look at us", "the clock melts slowly, in time with the kick",
           "every window is a different moon", "<b>forest fire</b> climbing the walls, then rain puts it out",
           "the whole building breathes", "my dog, huge, asleep on the roof"]


def still(path: Path, label: str, hue: int) -> None:
    """A stand-in still that reads as one in a screenshot: a lit shape on black, labelled."""
    img = Image.new("RGB", (480, 270), (6, 6, 10))
    draw = ImageDraw.Draw(img)
    rgb = [(255, 190, 90), (120, 200, 255), (230, 120, 255), (140, 255, 170)][hue % 4]
    for r in range(90, 0, -6):
        k = 1 - r / 90
        draw.ellipse((240 - r, 135 - r, 240 + r, 135 + r), fill=tuple(int(c * (0.15 + 0.85 * k)) for c in rgb))
    draw.text((12, 246), label, fill=(230, 230, 230))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def png(rgb: tuple[int, int, int]) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (320, 240), rgb).save(out, "PNG")
    return out.getvalue()


async def run(args: argparse.Namespace) -> None:
    root = Path(tempfile.mkdtemp(prefix="crowd-console-dev-"))
    clock = Clock()
    engine = None if args.engine else FakeEngine(clock=clock)
    cloud = FakeCloud(slug=SLUG)
    show_dir = args.show_dir or str(write_fixture_show(root / "show"))
    hub = FakeHub(show="show", show_dir=show_dir)
    if engine:
        await engine.start()
    await cloud.start()
    await hub.start()
    jobs = itertools.count(1)

    def add_job(piece_dir: str, tool: str, usd: float) -> None:
        hub.add_job(f"j{next(jobs)}", tool, piece_dir, usd, clock.now())

    gig = Gig(slug=SLUG, public={"title": "Dev"}, agent=dict(SIM_AGENT, model="fake", tools=[*SIM_AGENT["tools"], "kling_v25_image_to_video"]),
              folder=root)
    c = Conductor(gig, GigPaths(root / "data" / SLUG), maker_factory=lambda c: FakeMaker(c, args.make_s, add_job),
                  engine_url=args.engine or engine.url, hub_url=hub.url,
                  cloud=CloudClient(cloud.url, cloud.token), web_url=WEB_URL, port=args.port)
    preflight.register(c, real_claude=False)
    numbers = itertools.count(1)

    async def body(request: Request) -> dict:
        raw = await request.body()
        return json.loads(raw) if raw.strip() else {}

    async def idea(request: Request) -> JSONResponse:
        b = await body(request)
        n = next(numbers)
        images = [cloud.image_url(f"i{n}.png", png((60 + n * 25 % 180, 90, 160)))] if b.get("image") else []
        cloud.add_idea(f"idea-{n:03d}", b.get("device") or f"d{n}", b.get("prompt") or PROMPTS[n % len(PROMPTS)], clock.now(),
                       nickname=b.get("nickname") or NAMES[n % len(NAMES)], images=images)
        return JSONResponse({"ok": True, "id": f"idea-{n:03d}"})

    async def ready(request: Request) -> JSONResponse:
        """A finished piece, for the real engine: its files and layers are the caller's."""
        b = await body(request)
        n = next(numbers)
        id = b.get("id") or f"piece-{n:03d}"
        c.store.add_idea(id, b.get("device") or f"d{n}", NAMES[n % len(NAMES)], b.get("prompt") or PROMPTS[n % len(PROMPTS)], [],
                         clock.now())
        c.store.lock_place(id)
        c.store.transition(id, "making")
        piece = c.paths.piece(id)
        piece.mkdir(parents=True, exist_ok=True)
        c.store.ensure_piece(id, str(piece))
        for src in b.get("files") or []:
            shutil.copy(src, piece)
        for k in range(3):
            still(piece / "stills" / f"still_{k:02d}.jpg", f"{id} still {k + 1}", n + k)
        for layer in b.get("layers") or [{"id": "hero", "select": {"all": True, "merge": True}, "effect": "videoClip",
                                          "params": {"image": {"clip": "clip.mov", "placement": "canvas"}}}]:
            c.store.set_layer(id, layer["id"], layer)
        c.submit_piece(id, b.get("title") or f"Piece {id}", b.get("note") or "A note from the agent about this piece.", b.get("turn_s"))
        return JSONResponse({"ok": True, "id": id})

    async def preview(request: Request) -> JSONResponse:
        """A running Maker's preview still, as a real one writes them under `stills/` while it works."""
        b = await body(request)
        making = [row["id"] for row in c.dispatcher.making()]
        id = b.get("idea") or (making[0] if making else None)
        if id is None:
            return JSONResponse({"ok": False, "error": "no Maker is running"}, status_code=400)
        k = len(list((c.paths.piece(id) / "stills").glob("*.jpg")))
        still(c.paths.piece(id) / "stills" / f"at_{k:02d}.jpg", f"{id} preview {k + 1}", k + 1)
        return JSONResponse({"ok": True, "id": id})

    async def take(request: Request) -> JSONResponse:
        await engine.take()
        return JSONResponse({"ok": True})

    async def no_reader(request: Request) -> JSONResponse:
        await engine.take_look_without_reader()
        return JSONResponse({"ok": True})

    async def fader(request: Request) -> JSONResponse:
        engine.fader = float((await body(request))["value"])
        await engine.emit()
        return JSONResponse({"ok": True})

    async def hub_ctl(request: Request) -> JSONResponse:
        b = await body(request)
        if "down" in b:
            hub.down = bool(b["down"])
        if "show" in b:
            hub.show = b["show"]
        if "cap_usd" in b:
            hub.cap_usd = float(b["cap_usd"])
        if "local" in b:
            hub.tf_local_state = b["local"]
        return JSONResponse({"ok": True})

    async def engine_ctl(request: Request) -> JSONResponse:
        await (engine.start() if (await body(request))["up"] else engine.stop())
        return JSONResponse({"ok": True})

    async def audio(request: Request) -> JSONResponse:
        b = await body(request)
        engine.audio_state = b.get("state", engine.audio_state)
        engine.audio_level = float(b.get("level", engine.audio_level))
        for ws in list(engine._subscribed):
            await engine._emit_audio(ws, ["audio_freshness"])
        return JSONResponse({"ok": True})

    async def pause(request: Request) -> JSONResponse:
        c.dispatcher.pause((await body(request))["reason"])
        return JSONResponse({"ok": True})

    async def limit(request: Request) -> JSONResponse:
        c.store.set("infra_until", clock.now() + float((await body(request))["seconds"]))
        return JSONResponse({"ok": True})

    async def usage(request: Request) -> JSONResponse:
        b = await body(request)
        c.note_rate_limit(b.pop("window"), b)
        return JSONResponse({"ok": True})

    async def alert(request: Request) -> JSONResponse:
        b = await body(request)
        c.alert(b["key"], b["message"])
        return JSONResponse({"ok": True})

    async def spend(request: Request) -> JSONResponse:
        b = await body(request)
        c.store.upsert_spend(f"manual{next(jobs)}", b["idea"], b["tool"], float(b["usd"]), "done")
        return JSONResponse({"ok": True})

    async def claude(request: Request) -> JSONResponse:
        b = await body(request)
        run_id = c.store.start_run(b["idea"], 1, f"t{next(jobs)}", clock.now())
        c.store.end_run(run_id, "submitted", clock.now(), float(b["usd"]), 10)
        return JSONResponse({"ok": True})

    async def engine_log(request: Request) -> JSONResponse:
        if engine is None:
            return JSONResponse({"error": "real engine"}, status_code=404)
        return JSONResponse({"overlay": engine.overlay, "feed": vars(engine.feed), "reading": engine.reading,
                             "log": engine.log[-60:], "design_layers": [ly.get("id") for ly in engine.design.get("layers", [])]})

    async def promote(request: Request) -> JSONResponse:
        return JSONResponse(await c.engine.call("promote", {"fade_ms": 0, "quantize": "now"}))

    async def snapshot(request: Request) -> Response:
        shot = await c.engine.call("preview.snapshot", {"width": int(request.query_params.get("width", 640))})
        return Response(base64.b64decode(shot["data_b64"]), media_type="image/jpeg")

    dev = [Route("/dev/promote", promote, methods=["POST"]), Route("/dev/snapshot", snapshot),
           Route("/dev/idea", idea, methods=["POST"]), Route("/dev/ready", ready, methods=["POST"]),
           Route("/dev/still", preview, methods=["POST"]),
           Route("/dev/take", take, methods=["POST"]), Route("/dev/no_reader", no_reader, methods=["POST"]),
           Route("/dev/fader", fader, methods=["POST"]), Route("/dev/hub", hub_ctl, methods=["POST"]),
           Route("/dev/engine", engine_ctl, methods=["POST"]), Route("/dev/audio", audio, methods=["POST"]),
           Route("/dev/pause", pause, methods=["POST"]), Route("/dev/limit", limit, methods=["POST"]),
           Route("/dev/usage", usage, methods=["POST"]), Route("/dev/alert", alert, methods=["POST"]),
           Route("/dev/spend", spend, methods=["POST"]), Route("/dev/claude", claude, methods=["POST"]),
           Route("/dev/log", engine_log)]
    config = uvicorn.Config(build_app(c, [*console.routes(c), *dev]), host="127.0.0.1", port=args.port, log_level="warning")
    print(f"Console: http://127.0.0.1:{args.port}/   data: {root}", flush=True)
    try:
        await uvicorn.Server(config).serve()
    finally:
        await cloud.stop()
        await hub.stop()
        if engine:
            await engine.stop()
        shutil.rmtree(root, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--make-s", type=float, default=25.0, help="how long a fake Maker takes")
    ap.add_argument("--engine", help="a throwaway engine's ws:// URL instead of the fake one (never :9123)")
    ap.add_argument("--show-dir", help="with --engine: the show folder the fake hub reports")
    ap.add_argument("--page", type=Path, help="serve this console.html instead of the package's (a draft of the page)")
    args = ap.parse_args()
    if args.page:
        console.PAGE = args.page
    if args.engine and args.engine.rstrip("/").endswith(":9123"):
        raise SystemExit("not :9123: that's the running app")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
