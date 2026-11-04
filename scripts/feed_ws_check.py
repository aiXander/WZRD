# /// script
# requires-python = ">=3.10"
# dependencies = ["websockets", "pillow"]
# ///
"""Drive a windowless engine's feeds over a raw WebSocket and judge what it actually renders.

    uv run scripts/perf_lock.py run --label "feed ws" -- uv run scripts/feed_ws_check.py

Boots `render-core --bench --ws-addr` on a free port (never :9123 if the app holds it) with a reader on a small
synthetic pack, then speaks plain JSON-RPC: cue, go, swap on the bar, the reader's fader, an effect over the
whole piece through a real TAKE, one layer's dial, fader and mute inside a piece, a playing clip, KILL. Each step is checked on `preview.snapshot`, a JPEG of the
live composite, not on the replies. Exit 0 = every check passed. Needs `cargo build --release` first.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import websockets
from PIL import Image, ImageDraw, ImageStat

REPO = Path(__file__).resolve().parent.parent
ENGINE = REPO / "render-core" / "target" / "release" / "render-core"
CLIP = REPO / "render-core" / "tests" / "fixtures" / "hap_long.mov"
W, H = 640, 360
LEFT, RIGHT = (20, 20, W // 2 - 20, H - 20), (W // 2 + 20, 20, W - 20, H - 20)
DARK, LIT = 12, 90  # JPEG 8-bit means: nothing there / clearly there

failures: list[str] = []


def check(ok: bool, what: str, detail: object = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({detail})" if detail != "" else ""), flush=True)
    if not ok:
        failures.append(what)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_fixture(root: Path) -> Path:
    pack = root / "pack"
    (pack / "masks").mkdir(parents=True)
    regions = []
    for name, box in (("left", LEFT), ("right", RIGHT)):
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).rectangle(box, fill=255)
        mask.save(pack / "masks" / f"{name}.png")
        regions.append({"id": name, "mask": f"masks/{name}.png"})
    (pack / "pack.json").write_text(json.dumps({"version": 1, "projector_resolution": [W, H], "regions": regions}))
    for name, rgb in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
        Image.new("RGBA", (32, 32), (*rgb, 255)).save(root / f"{name}.png")
    (root / "scene.json").write_text(json.dumps(scene(root)))
    (root / "scenario.json").write_text(json.dumps({
        "description": "feed_ws_check", "scene": "scene.json", "size": [W, H], "warmup_frames": 1, "frames": 20000,
        "paced": True, "preview": {"size": [W, H], "params": {"source": "live"}},
    }))
    return root / "scenario.json"


def reader(effect: str = "videoClip", **params) -> dict:
    return {"id": "feed_crowd", "select": {"all": True, "merge": True}, "effect": effect,
            "params": {"image": {"feed": "crowd"}, **params}}


def scene(root: Path, *layers: dict) -> dict:
    return {"version": 1, "pack": str(root / "pack"), "transport": {"bpm": 240}, "layers": list(layers or [reader()])}


def still(region: str, file: str) -> dict:
    return {"id": f"{region}_{file}", "select": {"region": region}, "effect": "videoClip",
            "params": {"image": {"clip": file, "placement": "canvas", "fit": "stretch"}}}


class Rpc:
    def __init__(self, ws):
        self.ws, self.next_id, self.events = ws, 0, []

    async def call(self, method: str, **params) -> dict:
        self.next_id += 1
        await self.ws.send(json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}))
        while True:
            msg = json.loads(await asyncio.wait_for(self.ws.recv(), 20))
            if msg.get("method") == "telemetry.event":
                self.events.append(msg["params"])
            elif msg.get("id") == self.next_id:
                if "error" in msg:
                    raise RuntimeError(msg["error"]["message"])
                return msg["result"]

    async def wall(self) -> Image.Image:
        shot = await self.call("preview.snapshot", width=W)
        return Image.open(io.BytesIO(base64.b64decode(shot["data_b64"]))).convert("RGB").resize((W, H))

    async def until(self, what: str, test, seconds: float = 3.0) -> Image.Image:
        """Snapshots until `test(wall)`. The render is the only witness."""
        t0, wall = time.monotonic(), None
        while time.monotonic() - t0 < seconds:
            wall = await self.wall()
            if test(wall):
                check(True, what, f"{(time.monotonic() - t0) * 1000:.0f} ms")
                return wall
            await asyncio.sleep(0.03)
        check(False, what, f"left {mean(wall, LEFT)}, right {mean(wall, RIGHT)} after {seconds} s")
        return wall


def mean(img: Image.Image, box) -> tuple[int, int, int]:
    return tuple(round(v) for v in ImageStat.Stat(img.crop(box)).mean)


def is_dark(img: Image.Image, box) -> bool:
    return max(mean(img, box)) < DARK


def is_black(img: Image.Image) -> bool:
    return is_dark(img, LEFT) and is_dark(img, RIGHT)


def red_on(box):
    return lambda img: mean(img, box)[0] > LIT and mean(img, box)[2] < DARK * 3


def blue_on(box):
    return lambda img: mean(img, box)[2] > LIT and mean(img, box)[0] < DARK * 3


async def run(url: str, root: Path) -> None:
    async with websockets.connect(url, max_size=None) as ws:
        rpc = Rpc(ws)
        await rpc.call("hello", actor="system")
        await rpc.call("telemetry.subscribe", channels=["feeds"])

        print("A reader with no feed", flush=True)
        check(is_black(await rpc.wall()), "reads transparent: the wall is black")
        got = await rpc.call("feed.get")
        check(got.get("crowd", {}).get("reading") is True, "feed.get: the reader counts as reading", got)

        print("Cue is not go", flush=True)
        cued = await rpc.call("feed.cue", name="crowd", id="red", dir=str(root), layers=[still("left", "red.png")])
        check(cued["ok"] and cued["warnings"] == [], "feed.cue: ok, no warnings", cued)
        check(is_black(await rpc.wall()), "a cued piece isn't on the wall")
        got = await rpc.call("feed.get")
        check(got["crowd"]["cued"] == "red" and got["crowd"]["playing"] is None, "feed.get says cued", got)

        print("Go, a cut", flush=True)
        await rpc.call("feed.go", name="crowd", id="red", fade_s=0, quantize="now")
        wall = await rpc.until("the piece lights its own region", red_on(LEFT))
        check(is_dark(wall, RIGHT), "and only that one", mean(wall, RIGHT))

        print("Go on the bar, with a fade", flush=True)
        await rpc.call("feed.cue", name="crowd", id="blue", dir=str(root), layers=[still("right", "blue.png")])
        reply = await rpc.call("feed.go", name="crowd", id="blue", fade_s=0.3)
        check(reply["state"] == "pending", "bar quantize is the default", reply)
        await rpc.until("the next piece arrives", blue_on(RIGHT))
        await rpc.until("the old one has faded out", lambda img: is_dark(img, LEFT))

        print("Go through black (mode black)", flush=True)
        await rpc.call("feed.cue", name="crowd", id="red", dir=str(root), layers=[still("left", "red.png")])
        try:
            await rpc.call("feed.go", name="crowd", id="red", fade_s=1.0, mode="wipe", quantize="now")
            check(False, "an unknown mode is refused")
        except Exception as exc:
            check("unknown mode" in str(exc), "an unknown mode is refused", exc)
        await rpc.call("feed.go", name="crowd", id="red", fade_s=2.0, mode="black", quantize="now")
        await rpc.until("the old piece dims first", lambda img: 30 < mean(img, RIGHT)[2] < 200 and is_dark(img, LEFT))
        await rpc.until("the wall goes black between the pieces", is_black)
        await rpc.until("the next one fades in", lambda img: 30 < mean(img, LEFT)[0] < 200 and is_dark(img, RIGHT))
        await rpc.until("then it's up", red_on(LEFT))
        await rpc.call("feed.cue", name="crowd", id="blue", dir=str(root), layers=[still("right", "blue.png")])
        await rpc.call("feed.go", name="crowd", id="blue", fade_s=0, quantize="now")
        await rpc.until("back to blue for what follows", lambda img: blue_on(RIGHT)(img) and is_dark(img, LEFT))

        print("The reader is the whole piece's fader", flush=True)
        await rpc.call("param.set", layer="feed_crowd", param="@opacity", value=0.0, leg="live")
        await rpc.until("fader down: dark", is_black)
        got = await rpc.call("feed.get")
        check((got["crowd"]["playing"], got["crowd"]["cued"], got["crowd"]["reading"]) == ("blue", None, False),
              "reading goes false, the piece holds", got)
        await rpc.call("param.set", layer="feed_crowd", param="@opacity", value=None, leg="live")
        await rpc.until("fader up: back, same piece", blue_on(RIGHT))
        check((await rpc.call("feed.get"))["crowd"]["reading"] is True, "reading goes true")

        print("One effect over the whole piece, through a real TAKE", flush=True)
        await rpc.call("master.set", name="clipFade", value=0.0)
        state = await rpc.call("scene.getState", leg="design")
        await rpc.call("scene.load", json=json.dumps(scene(root, reader(gain=0.4))), base_rev=state["rev"])
        await rpc.call("promote", fade_ms=0, quantize="now")
        await rpc.until("the reader's dial dims the piece", lambda img: 30 < mean(img, RIGHT)[2] < 190)
        got = await rpc.call("feed.get")
        check(got["crowd"]["playing"] == "blue", "TAKE left the feed alone", got)
        state = await rpc.call("scene.getState", leg="design")
        await rpc.call("scene.load", json=json.dumps(scene(root)), base_rev=state["rev"])
        await rpc.call("promote", fade_ms=0, quantize="now")
        await rpc.until("and back", blue_on(RIGHT))

        print("One layer inside a piece", flush=True)
        await rpc.call("feed.cue", name="crowd", id="two", dir=str(root),
                       layers=[still("left", "red.png"), still("right", "blue.png")])
        await rpc.call("feed.go", name="crowd", id="two", fade_s=0, quantize="now")
        wall = await rpc.until("both layers up", lambda img: red_on(LEFT)(img) and blue_on(RIGHT)(img))
        right_before = mean(wall, RIGHT)
        got = await rpc.call("feed.get")
        layers = got["crowd"]["layers"]
        left_layer = next(layer for layer in layers if layer["id"] == "left_red.png")
        gain = next((i for i in left_layer["inputs"] if i["name"] == "gain"), None)
        check(len(layers) == 2 and gain is not None and left_layer["select"] == {"region": "left"},
              "feed.get carries the piece's layers, with their inputs", [layer["id"] for layer in layers])

        async def feed_knob(layer: str, param: str, value: float | None) -> dict:
            return await rpc.call("param.set", feed="crowd", layer=layer, param=param, value=value)

        async def only_left_moved(wall: Image.Image, what: str) -> None:
            moved = max(abs(x - y) for x, y in zip(mean(wall, RIGHT), right_before))
            check(moved <= 2, f"{what}: the other layer didn't move", f"right {mean(wall, RIGHT)} vs {right_before}")

        await feed_knob("left_red.png", "gain", 0.4)
        wall = await rpc.until("a dial on one layer dims it", lambda img: 30 < mean(img, LEFT)[0] < 190)
        await only_left_moved(wall, "the dial")
        await feed_knob("left_red.png", "gain", None)
        await rpc.until("null lets go of it", red_on(LEFT))
        await feed_knob("left_red.png", "@opacity", 0.4)
        wall = await rpc.until("that layer's fader dims it", lambda img: 30 < mean(img, LEFT)[0] < 190)
        await only_left_moved(wall, "the fader")
        await feed_knob("left_red.png", "@mute", 1)
        wall = await rpc.until("that layer's mute darkens it", lambda img: is_dark(img, LEFT))
        await only_left_moved(wall, "the mute")
        await asyncio.sleep(0.3)
        await rpc.call("feed.get")  # events are read while waiting for a reply
        last = [e["payload"] for e in rpc.events if e["channel"] == "feeds"][-1]
        held = last["crowd"]["overrides"].get("left_red.png", {})
        check(held.get("@mute") == 1 and abs(held.get("@opacity", 0) - 0.4) < 1e-3,
              "the `feeds` channel carries the current values", held)

        for what, kwargs, needle in (
            ("an unknown feed", {"feed": "nope", "layer": "left_red.png", "param": "gain"}, "no piece playing"),
            ("an unknown layer", {"feed": "crowd", "layer": "nope", "param": "gain"}, "no layer"),
            ("an unknown dial", {"feed": "crowd", "layer": "left_red.png", "param": "nope"}, "no dial"),
        ):
            try:
                await rpc.call("param.set", value=0.5, **kwargs)
                check(False, f"{what} is refused")
            except RuntimeError as e:
                check(needle in str(e), f"{what} is refused", str(e)[:100])

        state = await rpc.call("scene.getState", leg="design")
        await rpc.call("scene.load", json=json.dumps(scene(root, reader(gain=1.0))), base_rev=state["rev"])
        await rpc.call("promote", fade_ms=0, quantize="now")
        await asyncio.sleep(0.3)
        wall = await rpc.wall()
        check(is_dark(wall, LEFT) and blue_on(RIGHT)(wall), "a TAKE leaves them alone", mean(wall, LEFT))

        await rpc.call("feed.cue", name="crowd", id="two", dir=str(root),
                       layers=[still("left", "red.png"), still("right", "blue.png")])
        await rpc.call("feed.go", name="crowd", id="two", fade_s=0, quantize="now")
        await rpc.until("the next go starts clean", red_on(LEFT))
        check((await rpc.call("feed.get"))["crowd"]["overrides"] == {}, "with nothing held over")

        print("A clip plays, and a piece with a broken shader is refused", flush=True)
        bad = {"id": "x", "select": {"all": True},
               "effect": {"inline": True, "wgsl": "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> { return nope; }\n"}}
        try:
            await rpc.call("feed.cue", name="crowd", id="bad", dir=str(root), layers=[bad])
            check(False, "a broken shader is refused")
        except RuntimeError as e:
            check("bad" in str(e), "a broken shader is refused, by name", str(e)[:120])
        clip = {"id": "clip", "select": {"region": "left"}, "effect": "videoClip",
                "params": {"image": {"clip": str(CLIP), "placement": "canvas", "fit": "stretch"}}}
        await rpc.call("feed.cue", name="crowd", id="clip", dir=str(root), layers=[clip])
        await rpc.call("feed.go", name="crowd", id="clip", fade_s=0, quantize="now")
        a = await rpc.until("the clip shows", lambda img: max(mean(img, LEFT)) > DARK)
        await asyncio.sleep(0.5)
        b = await rpc.wall()
        moved = max(abs(x - y) for x, y in zip(mean(a, LEFT), mean(b, LEFT)))
        changed = sum(abs(x - y) for x, y in zip(a.crop(LEFT).tobytes()[::97], b.crop(LEFT).tobytes()[::97]))
        check(changed > 200, "and moves", f"mean moved {moved}, sampled pixel difference {changed}")

        print("KILL", flush=True)
        await rpc.call("feed.go", name="crowd", id=None, fade_s=0, quantize="now")
        await rpc.until("dark at once: the last frame didn't freeze", is_black, seconds=0.5)
        got = await rpc.call("feed.get")
        check(got["crowd"]["playing"] is None, "nothing plays", got)
        await asyncio.sleep(0.3)
        check(is_black(await rpc.wall()), "and it stays dark")

        print("The sticky channel", flush=True)
        await asyncio.sleep(0.1)
        last = [e["payload"] for e in rpc.events if e["channel"] == "feeds"]
        check(bool(last) and last[-1]["crowd"]["playing"] is None, "`feeds` followed all of it", f"{len(last)} events")
        check(any(p.get("crowd", {}).get("playing") == "red" for p in last), "including the first go")


def main() -> int:
    if not ENGINE.exists():
        print(f"no engine at {ENGINE}: cargo build --release first")
        return 2
    with tempfile.TemporaryDirectory(prefix="wzrd-feed-ws-") as tmp:
        root = Path(tmp)
        scenario = write_fixture(root)
        port = free_port()
        log = open(root / "engine.log", "w")
        engine = subprocess.Popen(
            [str(ENGINE), "--bench", str(scenario), "--bench-out", str(root / "report.json"),
             "--ws-addr", f"127.0.0.1:{port}"],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            url = f"ws://127.0.0.1:{port}"
            print(f"engine on {url}", flush=True)
            for _ in range(200):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    time.sleep(0.05)
            asyncio.run(run(url, root))
        except Exception as e:
            failures.append(f"{type(e).__name__}: {e}")
            print(f"  FAIL {e}\n--- engine log\n{(root / 'engine.log').read_text()[-2000:]}")
        finally:
            engine.terminate()
            engine.wait(timeout=30)
    print(f"\n{'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
