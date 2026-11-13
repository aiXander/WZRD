# /// script
# requires-python = ">=3.10"
# dependencies = ["websockets", "pillow"]
# ///
"""Prove the LED link end to end on a windowless engine: what leaves over UDP, judged against contract C-LED v2.

    uv run scripts/perf_lock.py run --label "led link" -- uv run scripts/led_link_check.py

Boots `render-core --bench --ws-addr` on a free port (never the app's engine on :9123) with a full-canvas red
still, listens on a free UDP port, switches the link on with `led.set` and checks the datagrams themselves:
both addresses at 57 or more a second, the contract's argument counts and the picture's numbers, master
brightness 0 zeroing `/wzrd/masters[0]` while `level` holds, a white test pattern not reaching the colours, and a
`promote` with a 2 s fade to a blue still moving the weights across the fade instead of in one step at its end.
Its `promote` goes to its own engine only. Exit 0 = every check passed. Needs `cargo build --release` first.

Not covered here (the bench drives `Core::redraw`): the app's path while the OUTPUT switch is off, which is
screen-bound (docs/TODO/afk-test-session.md).
"""
from __future__ import annotations

import asyncio
import json
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import websockets
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
ENGINE = REPO / "render-core" / "target" / "release" / "render-core"
W, H = 640, 360
BINS = 12
RED, BLUE = 0, 8  # hue bins: bin i is centred on hue i/12

failures: list[str] = []


def check(ok: bool, what: str, detail: object = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  ({detail})" if detail != "" else ""), flush=True)
    if not ok:
        failures.append(what)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def decode_osc(data: bytes) -> tuple[str, list[float]]:
    """One OSC message of float arguments: padded address, padded `,fff…` tags, big-endian floats."""
    def padded(at: int) -> tuple[str, int]:
        end = data.index(b"\0", at)
        return data[at:end].decode(), (end + 4) & ~3

    addr, at = padded(0)
    tags, at = padded(at)
    if set(tags[1:]) - {"f"}:
        raise ValueError(f"{addr}: non-float type tags {tags!r}")
    return addr, list(struct.unpack_from(f">{len(tags) - 1}f", data, at))


class Listener:
    """Every datagram, with its arrival time."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.packets: list[tuple[float, str, list[float]]] = []
        self.bad: list[str] = []
        self.stop = False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while not self.stop:
            try:
                data, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            try:
                addr, args = decode_osc(data)
                self.packets.append((time.monotonic(), addr, args))
            except Exception as e:  # a datagram the contract doesn't allow
                self.bad.append(str(e))

    def since(self, t0: float, addr: str) -> list[tuple[float, list[float]]]:
        return [(t, args) for t, a, args in list(self.packets) if a == addr and t >= t0]

    def last(self, addr: str) -> list[float]:
        return next(args for _, a, args in reversed(list(self.packets)) if a == addr)


def weights(colors: list[float]) -> list[float]:
    return [colors[2 + i * 4 + 3] for i in range(BINS)]


def write_fixture(root: Path) -> Path:
    pack = root / "pack"
    (pack / "masks").mkdir(parents=True)
    Image.new("L", (W, H), 255).save(pack / "masks" / "all.png")
    (pack / "pack.json").write_text(json.dumps({
        "version": 1, "projector_resolution": [W, H], "regions": [{"id": "all", "mask": "masks/all.png"}]}))
    for name, rgb in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
        Image.new("RGBA", (32, 32), (*rgb, 255)).save(root / f"{name}.png")
    (root / "scene.json").write_text(json.dumps(scene(root, "red")))
    (root / "scenario.json").write_text(json.dumps({
        "description": "led_link_check", "scene": "scene.json", "size": [W, H], "warmup_frames": 1, "frames": 20000,
        "paced": True,
    }))
    return root / "scenario.json"


def scene(root: Path, colour: str) -> dict:
    # Absolute clip paths: the bench stages the scene in a folder of its own.
    return {"version": 1, "pack": str(root / "pack"), "transport": {"bpm": 120}, "layers": [{
        "id": colour, "select": {"region": "all"}, "effect": "videoClip",
        "params": {"image": {"clip": str(root / f"{colour}.png"), "placement": "canvas", "fit": "stretch"}}}]}


class Rpc:
    def __init__(self, ws):
        self.ws, self.next_id = ws, 0

    async def call(self, method: str, **params) -> dict:
        self.next_id += 1
        await self.ws.send(json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params}))
        while True:
            msg = json.loads(await asyncio.wait_for(self.ws.recv(), 20))
            if msg.get("id") == self.next_id:
                if "error" in msg:
                    raise RuntimeError(msg["error"]["message"])
                return msg["result"]


async def until(what: str, test, udp: Listener, seconds: float = 3.0) -> None:
    """Wait until the newest `/wzrd/colors` and `/wzrd/masters` pass `test(colors, masters)`."""
    t0, got = time.monotonic(), None
    while time.monotonic() - t0 < seconds:
        try:
            got = (udp.last("/wzrd/colors"), udp.last("/wzrd/masters"))
        except StopIteration:
            got = None
        if got and test(*got):
            check(True, what, f"{(time.monotonic() - t0) * 1000:.0f} ms")
            return
        await asyncio.sleep(0.02)
    check(False, what, f"last {got and ([round(v, 3) for v in got[0][:2]], got[1])} after {seconds} s")


async def run(url: str, root: Path, udp: Listener) -> None:
    async with websockets.connect(url, max_size=None) as ws:
        rpc = Rpc(ws)
        await rpc.call("hello", actor="system")
        target = f"127.0.0.1:{udp.port}"

        print("Link off", flush=True)
        check(await rpc.call("led.get") == {"enabled": False, "target": ""}, "led.get: off, no target")
        await asyncio.sleep(0.4)
        check(not udp.packets, "nothing leaves", len(udp.packets))
        try:
            await rpc.call("led.set", enabled=True, target="127.0.0.1:notaport")
            check(False, "a target with a bad port is refused")
        except RuntimeError as e:
            check("port" in str(e), "a target with a bad port is refused", e)

        print("Link on: a red wall", flush=True)
        check(await rpc.call("led.set", enabled=True, target=target) == {"enabled": True, "target": target},
              "led.set answers the setting")
        await until("packets arrive, the wall reads red",
                    lambda c, m: abs(c[0] - 1) < 0.02 and weights(c)[RED] > 0.98, udp)
        t0 = time.monotonic()
        await asyncio.sleep(2.0)
        span = time.monotonic() - t0
        colors, masters = udp.since(t0, "/wzrd/colors"), udp.since(t0, "/wzrd/masters")
        check(len(colors) / span >= 57 and len(masters) / span >= 57, "both addresses at 57 or more a second",
              f"colors {len(colors) / span:.1f}/s, masters {len(masters) / span:.1f}/s")
        check(len(colors) / span <= 62, "and no more than one pair a frame (paced at 60 Hz)", f"{len(colors) / span:.1f}/s")
        gaps = [b[0] - a[0] for a, b in zip(colors, colors[1:])]
        check(max(gaps) < 0.1, "with no hole in the stream", f"largest gap {max(gaps) * 1000:.0f} ms")
        c = colors[-1][1]
        check(len(c) == 50 and all(len(m) == 2 for _, m in masters), "50 floats and 2 floats")
        check(abs(c[1]) < 0.01 and max(abs(a - b) for a, b in zip(c[2:6], (1, 0, 0, 1))) < 0.01,
              "white 0, bin 0 = (1, 0, 0) at weight 1", [round(v, 3) for v in c[:6]])
        check(masters[-1][1] == [1.0, 1.0], "masters at their defaults", masters[-1][1])

        print("Master brightness travels on its own", flush=True)
        await rpc.call("master.set", name="brightness", value=0.0, leg="live")
        await until("brightness 0 zeroes /wzrd/masters[0], level holds",
                    lambda c, m: m[0] == 0.0 and abs(c[0] - 1) < 0.02, udp)
        await rpc.call("master.set", name="saturation", value=1.5, leg="live")
        await rpc.call("master.set", name="brightness", value=1.0, leg="live")
        await until("saturation rides the same message, the colours don't move",
                    lambda c, m: m == [1.0, 1.5] and weights(c)[RED] > 0.98, udp)
        await rpc.call("master.set", name="saturation", value=1.0, leg="live")

        print("An alignment test pattern stays off the LEDs", flush=True)
        await rpc.call("alignment.setTestPattern", pattern="white")
        await asyncio.sleep(0.4)
        c = udp.last("/wzrd/colors")
        check(abs(c[1]) < 0.01 and weights(c)[RED] > 0.98, "white pattern up, the colours are still the wall's",
              [round(v, 3) for v in c[:6]])
        await rpc.call("alignment.setTestPattern", pattern="none")

        print("A TAKE with a 2 s fade, red to blue", flush=True)
        state = await rpc.call("scene.getState", leg="design")
        loaded = await rpc.call("scene.load", json=json.dumps(scene(root, "blue")), base_rev=state["rev"])
        check(not loaded.get("warnings"), "the blue scene loads on the draft", loaded.get("warnings"))
        await asyncio.sleep(0.3)
        check(weights(udp.last("/wzrd/colors"))[RED] > 0.98, "a draft edit doesn't reach the LEDs")
        t0 = time.monotonic()
        await rpc.call("promote", fade_ms=2000, quantize="now")
        await until("the wall ends blue", lambda c, m: weights(c)[BLUE] > 0.98, udp, seconds=5.0)
        fade = udp.since(t0, "/wzrd/colors")
        between = [(t - t0, weights(c)) for t, c in fade
                   if weights(c)[RED] < 0.9 and weights(c)[BLUE] < 0.9 and sum(weights(c)) > 0.99]
        spread = between[-1][0] - between[0][0] if between else 0.0
        check(len(between) >= 40 and spread > 1.0, "the weights move across the fade, not in one step at its end",
              f"{len(between)} in-between packets over {spread:.2f} s")
        # Red to blue in linear light passes through magenta: bins 11, 10, 9, in that order.
        firsts = [next((t for t, w in between if w[b] > 0.3), None) for b in (11, 10, 9)]
        check(None not in firsts and firsts == sorted(firsts), "through the hues between them, in order",
              [f and round(f, 2) for f in firsts])
        # A linear mix of pure red and pure blue is (1-m, 0, m): its largest channel dips to 0.5 mid-fade.
        low = min(c[0] for _, c in fade)
        check(0.45 < low < 0.6, "level is the mix's, never black on the way", f"lowest {low:.3f}")

        print("Every packet", flush=True)
        every = udp.since(0, "/wzrd/colors")
        sums = [sum(weights(c)) for _, c in every]
        check(all(abs(s - 1) < 0.01 or s == 0 for s in sums), "weights sum to 1 or are all 0", f"{len(every)} packets")
        check(all(max(c[2 + i * 4:5 + i * 4]) > 0.99 for _, c in every for i in range(BINS)), "no bin is black")
        check(not udp.bad and {a for _, a, _ in udp.packets} == {"/wzrd/colors", "/wzrd/masters"},
              "only the contract's two addresses, all floats", udp.bad[:2])

        print("Link off again", flush=True)
        await rpc.call("led.set", enabled=False)
        await asyncio.sleep(0.3)
        n = len(udp.packets)
        await asyncio.sleep(0.4)
        check(len(udp.packets) == n, "the stream stops", len(udp.packets) - n)
        check(await rpc.call("led.get") == {"enabled": False, "target": target}, "the target is kept")


def main() -> int:
    if not ENGINE.exists():
        print(f"no engine at {ENGINE}: cargo build --release first")
        return 2
    with tempfile.TemporaryDirectory(prefix="wzrd-led-link-") as tmp:
        root = Path(tmp)
        scenario = write_fixture(root)
        port = free_port()
        udp = Listener()
        log = open(root / "engine.log", "w")
        engine = subprocess.Popen(
            [str(ENGINE), "--bench", str(scenario), "--bench-out", str(root / "report.json"),
             "--ws-addr", f"127.0.0.1:{port}"],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            url = f"ws://127.0.0.1:{port}"
            print(f"engine on {url}, listening on udp 127.0.0.1:{udp.port}", flush=True)
            for _ in range(200):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    time.sleep(0.05)
            asyncio.run(run(url, root, udp))
        except Exception as e:
            failures.append(f"{type(e).__name__}: {e}")
            print(f"  FAIL {e}\n--- engine log\n{(root / 'engine.log').read_text()[-2000:]}")
        finally:
            udp.stop = True
            engine.terminate()
            engine.wait(timeout=30)
    print(f"\n{'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
