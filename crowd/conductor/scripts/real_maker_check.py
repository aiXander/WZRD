"""One real idea through `crowd conduct`'s whole path: real `claude -p`, real hub, real Gate, then the piece played through
a feed on a windowless engine and judged on rendered pixels. **Spends the shared Max window; ask first.** Shader-only: the
render tools are off, so no render money. Never touches the app or :9123. Needs the gig's show (`agent.show` in its `gig.yaml`) open in the app.

    uv run python ../../scripts/perf_lock.py run --label "crowd maker" -- uv run python scripts/real_maker_check.py --idea "..." --out <folder>
"""

import argparse
import asyncio
import base64
import collections
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import uvicorn
from PIL import Image, ImageChops, ImageStat
from windowless import free_port, windowless

from crowd_conductor.app import build_app
from crowd_conductor.clock import Clock, Events
from crowd_conductor.conductor import HUB_URL, Conductor
from crowd_conductor.maker import build_maker
from crowd_conductor.paths import GigPaths
from crowd_conductor.settings import load_gig

GIG = "chateau-2026-11"

PAID = {"nano_banana", "pika_h3_image_to_video", "kling_v25_image_to_video", "texture_flow"}
fails: list[str] = []


def check(ok, what, detail=""):
    print(("ok   " if ok else "FAIL ") + what, str(detail)[:600] if detail != "" else "", flush=True)
    if not ok:
        fails.append(what)


def read_stream(path: Path) -> dict:
    """What actually happened, from the tee. `windows` holds each reading of the usage meter, in order."""
    tools, denied, windows, result, init = collections.Counter(), [], [], None, None
    for line in path.read_text().splitlines():
        event = json.loads(line)
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            init = event
        elif kind == "assistant":
            for block in event["message"].get("content") or []:
                if block.get("type") == "tool_use":
                    tools[block["name"]] += 1
        elif kind == "user":
            for block in (event.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("is_error"):
                    denied.append(str(block.get("content"))[:160])
        elif kind == "rate_limit_event":
            info = event["rate_limit_info"]
            windows.append({w: v.get("utilization") for w, v in (info.get("unifiedWindows") or {}).items()})
        elif kind == "result":
            result = event
    return {"tools": dict(tools), "errors": denied, "windows": windows, "result": result, "init": init}


async def wall(c) -> Image.Image:
    shot = await c.engine.call("preview.snapshot", {"width": 688})
    return Image.open(io.BytesIO(base64.b64decode(shot["data_b64"]))).convert("RGB")


async def play(c, idea: str, out: Path) -> None:
    """Through the scheduler's own Start, then again straight from `piece.json`."""
    black = await wall(c)
    assert (await c.actions.dispatch("add_reader"))["ok"]
    await c.engine.call("promote", {"fade_ms": 0, "quantize": "now"})
    for _ in range(40):
        if c.scheduler.reading:
            break
        await asyncio.sleep(0.25)
    check(c.scheduler.reading, "reader on the windowless wall")
    check((await c.actions.dispatch("arm", {"override": True}))["ok"], "armed (windowless engine)")
    started = await c.actions.dispatch("start")
    check(started.get("ok"), "the scheduler's Start cued and sent it", started)
    await asyncio.sleep(4.0)
    first = await wall(c)
    first.save(out / "wall_scheduler_a.png")
    await asyncio.sleep(1.5)
    second = await wall(c)
    second.save(out / "wall_scheduler_b.png")
    lit = sum(ImageStat.Stat(first).mean)
    moved = sum(ImageStat.Stat(ImageChops.difference(first, second)).mean)
    check(lit > sum(ImageStat.Stat(black).mean) + 2, "the piece is on the wall, in pixels", f"mean sum {lit:.1f}")
    check(moved > 0.05, "and it moves, in pixels", f"mean abs difference over 1.5 s: {moved:.2f}")
    piece = c.store.piece(idea)
    layers = json.loads((Path(piece["dir"]) / "piece.json").read_text())["layers"]
    check(layers == piece["draft"]["layers"], "piece.json holds the draft")
    cue = await c.engine.feed_cue("from_json", piece["dir"], layers)
    check(cue.get("ok") and not cue.get("warnings"), "piece.json cues with no warnings", cue)
    await c.engine.feed_go("from_json", 0.1, quantize="now")
    await asyncio.sleep(3.0)
    again = await wall(c)
    again.save(out / "wall_piece_json.png")
    check(sum(ImageStat.Stat(again).mean) > sum(ImageStat.Stat(black).mean) + 2, "piece.json on the wall, in pixels")


async def run(args, url: str, out: Path) -> None:
    gig = load_gig(GIG)
    port = free_port()
    clock = Clock()
    events = Events(clock, lambda e: print(f"{time.strftime('%H:%M:%S')} {e['kind']}",
                                           {k: v for k, v in e.items() if k not in ("t", "kind")}, flush=True))
    c = Conductor(gig, GigPaths(out / "data"), maker_factory=build_maker, engine_url=url, hub_url=HUB_URL, port=port,
                  events=events, clock=clock)
    c.settings.set("tools", [t for t in gig.agent["tools"] if t not in PAID])
    server = uvicorn.Server(uvicorn.Config(build_app(c), host="127.0.0.1", port=port, log_level="warning"))
    server.install_signal_handlers = lambda: None
    serving = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)
    idea = "real-1"
    started = time.time()
    c.store.add_idea(idea, "tester", "Tester", args.idea, [], started)
    limit = started + args.max_min * 60 + 90
    while time.time() < limit:
        row = c.store.idea(idea)
        if c.store.runs(idea) and not c.store.open_runs(idea) and row["state"] != "making":
            break
        await asyncio.sleep(0.5)
    took = time.time() - started
    row, runs = c.store.idea(idea), c.store.runs(idea)
    print(f"\n=== {row['state']} after {took:.0f} s; attempts {row['attempts']}; title {row['title']!r}; note {row['note']!r}")
    print("runs:", [{k: r[k] for k in ("outcome", "turns", "claude_usd", "init_ok")} for r in runs])
    print("rate_limits:", c.store.get("rate_limits"))
    stream = read_stream(c.paths.run_log(idea))
    print("tools:", stream["tools"])
    print("tool errors:", stream["errors"])
    print("meter readings:", stream["windows"])
    print("system/init servers:", stream["init"] and stream["init"]["mcp_servers"])
    print("spend rows:", c.store.spend_rows())
    piece = c.store.piece(idea)
    print("layers:", json.dumps(piece["draft"]["layers"])[:3000] if piece else None)
    print("run log:", c.paths.run_log(idea))
    check(row["state"] == "ready", "the piece reached ready", row["error"])
    check(bool(runs) and runs[-1]["init_ok"] == 1, "system/init passed")
    check(c.scheduler.next_id() == idea, "it's next in the wall's queue")
    if row["state"] == "ready":
        await play(c, idea, out)
    server.should_exit = True
    await serving


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idea", required=True)
    parser.add_argument("--out", required=True, type=Path, help="kept: stills, stream, wall PNGs")
    parser.add_argument("--max-min", type=float, default=15.0)
    args = parser.parse_args()
    info = json.load(urllib.request.urlopen("http://127.0.0.1:8787/api/project"))
    show = load_gig(GIG).agent["show"]
    if info["project"] != show:
        print(f"The app has {info['project']} open, not {show}. Not switching it.")
        return 2
    pack = str(Path(info["project_dir"]) / "packs" / "main")
    manifest = json.loads((Path(pack) / "pack.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    with windowless(args.out / "engine", pack, tuple(manifest["projector_resolution"])) as url:
        asyncio.run(run(args, url, args.out))
    print("PASS" if not fails else f"FAILS: {fails}")
    return 1 if fails else 0


sys.exit(main())
