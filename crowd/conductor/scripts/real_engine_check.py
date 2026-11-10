"""The Conductor's real EngineClient + add_reader against a real windowless engine, judged on rendered pixels.

The unit tests and `crowd simulate` only ever meet the fake engine; this is what keeps the two honest. Needs a release
build of render-core. From crowd/conductor:
    uv run python ../../scripts/perf_lock.py run --label "crowd engine" -- uv run python scripts/real_engine_check.py
"""

import asyncio
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

I = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(I / "scripts"))
import feed_ws_check as F
import segno
from PIL import Image

from crowd_conductor import actions as A
from crowd_conductor.clock import Clock
from crowd_conductor.engine import EngineClient, EngineError

fails = []


def check(ok, what, detail=""):
    print(("ok   " if ok else "FAIL ") + what, detail if detail != "" else "", flush=True)
    if not ok:
        fails.append(what)


async def run(url, root):
    opened = asyncio.Event()
    feeds = []
    first = {}

    async def on_open(feed):
        first["feed"] = feed
        opened.set()

    c = EngineClient(url, Clock(), on_open, feeds.append, lambda: None)
    task = asyncio.create_task(c.run())
    await asyncio.wait_for(opened.wait(), 10)
    check(c.feeds_ok, "handshake: hello + telemetry.subscribe + feed.get", first["feed"])
    wall = lambda: F.Rpc.wall(SimpleNamespace(call=lambda m, **p: c.call(m, p)))

    async def until(test, s=4.0):
        t = time.monotonic()
        while time.monotonic() - t < s:
            w = await wall()
            if test(w):
                return True
            await asyncio.sleep(0.1)
        return False

    # add_reader's exact call sequence, on a scene with no reader
    Act = next(v for k, v in vars(A).items() if isinstance(v, type) and "add_reader" in vars(v))
    act = Act(SimpleNamespace(engine=c, events=SimpleNamespace(emit=lambda *a, **k: None)))
    r = await act.add_reader()
    check(r.get("ok") and not r.get("already"), "add_reader on the real engine", r)
    r = await act.add_reader()
    check(r.get("already"), "add_reader again: already there", r)
    await c.call("promote", {"fade_ms": 0, "quantize": "now"})
    await asyncio.sleep(0.5)
    g = await c.call("feed.get")
    check(g.get("crowd", {}).get("reading") is True, "reader TAKEn: reading is true", g)
    # A piece, relative paths in its own folder, like a Maker's
    piece = root / "pieces" / "a"
    piece.mkdir(parents=True)
    Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(piece / "red.png")
    layer = {
        "id": "hero",
        "select": {"region": "left"},
        "effect": "videoClip",
        "params": {"image": {"clip": "red.png", "placement": "canvas", "fit": "stretch"}},
    }
    reply = await c.feed_cue("a", str(piece), [layer])
    check(reply.get("ok") and not reply.get("warnings"), "feed_cue reply", reply)
    check(await until(F.is_black, 1), "cued is not on the wall")
    reply = await c.feed_go("a", 0.2, quantize="now")
    check(reply.get("ok"), "feed_go", reply)
    check(await until(F.red_on(F.LEFT)), "piece on the wall, seen in pixels")
    await asyncio.sleep(0.2)
    check(
        any(f["playing"] == "a" for f in feeds),
        "on_feeds saw playing=a through parse_feed",
        feeds[-1] if feeds else None,
    )
    # What the scheduler treats as a failed cue
    bad = dict(layer, params={"image": {"clip": "missing.mov", "placement": "canvas"}})
    try:
        reply = await c.feed_cue("b", str(piece), [bad])
        check(
            bool(reply.get("warnings")) or reply.get("ok") is False, "missing clip: scheduler sees a failed cue", reply
        )
    except EngineError as e:
        check(True, "missing clip: refused", e)
    broken = dict(layer, effect={"inline": True, "wgsl": "fn nope(", "inputs": []}, params={})
    try:
        reply = await c.feed_cue("c", str(piece), [broken])
        check(
            bool(reply.get("warnings")) or reply.get("ok") is False, "broken shader: scheduler sees a failed cue", reply
        )
    except EngineError as e:
        check(True, "broken shader: refused", e)
    check(F.red_on(F.LEFT)(await wall()), "failed cues left the piece playing")
    # QR through overlay_set, as a Conductor would generate it
    qr = root / "qr.png"
    from crowd_conductor.sync import PRODUCTION_WEB_URL

    segno.make(f"{PRODUCTION_WEB_URL}/g/test", error="m").save(qr, scale=10, border=4)
    r = await c.overlay_set(on=True, image=str(qr), x=0.55, y=0.1, size=0.3, opacity=1.0)
    check(r is not None, "overlay_set accepted", r)
    # KILL, exact call
    await c.feed_go(None, 0, quantize="now")
    check(await until(lambda w: F.is_dark(w, F.LEFT)), "KILL clears the left region")
    await c.overlay_set(on=False)
    await asyncio.sleep(0.2)
    check(feeds[-1]["playing"] is None, "on_feeds saw the clear", feeds[-1])
    task.cancel()


def main():
    with tempfile.TemporaryDirectory(prefix="wzrd-crowd-e2e-") as tmp:
        root = Path(tmp)
        scenario = F.write_fixture(root)
        (root / "scene.json").write_text(
            json.dumps({"version": 1, "pack": str(root / "pack"), "transport": {"bpm": 240}, "layers": []})
        )
        port = F.free_port()
        log = open(root / "e.log", "w")  # noqa: SIM115  the engine holds it for its whole life
        e = subprocess.Popen(
            [
                str(F.ENGINE),
                "--bench",
                str(scenario),
                "--bench-out",
                str(root / "r.json"),
                "--ws-addr",
                f"127.0.0.1:{port}",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(200):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    time.sleep(0.05)
            asyncio.run(run(f"ws://127.0.0.1:{port}", root))
        except Exception as ex:  # noqa: BLE001  anything at all fails this check, with the engine log
            fails.append(repr(ex))
            print("EXC", repr(ex))
            print((root / "e.log").read_text()[-1500:])
        finally:
            e.terminate()
            e.wait(timeout=30)
    print("PASS" if not fails else f"FAILS: {fails}")
    return 1 if fails else 0


sys.exit(main())
