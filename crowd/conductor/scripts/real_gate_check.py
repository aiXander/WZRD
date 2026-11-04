"""The Gate, `--still`, `wgsl.validate` and `piece.json` against the real hub, the real binary and a real windowless
engine with the real show's pack. No Claude, no render money. Judged on real `check_frames` verdicts and rendered pixels.

    uv run python ../../scripts/perf_lock.py run --label "crowd gate" -- uv run python scripts/real_gate_check.py
"""

import asyncio
import base64
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from PIL import Image, ImageStat
from windowless import REPO, windowless

from crowd_conductor.conductor import HUB_URL, Conductor
from crowd_conductor.dispatcher import MakerResult
from crowd_conductor.engine import EngineError
from crowd_conductor.maker_tools import MakerTools
from crowd_conductor.paths import GigPaths
from crowd_conductor.settings import load_gig

GIG = "chateau-2026-11"

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
GOOD_SHADER = """fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0) * mask;
}"""
fails: list[str] = []


def check(ok, what, detail=""):
    print(("ok   " if ok else "FAIL ") + what, str(detail)[:400] if detail != "" else "", flush=True)
    if not ok:
        fails.append(what)


def hap(folder: Path, name: str, source: str) -> Path:
    """A real HAP clip from a lavfi source."""
    out = folder / name
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", source, "-c:v", "hap", "-format", "hap", str(out)],
                   check=True)
    return out


class NoMaker:
    async def run(self, job):
        await asyncio.sleep(3600)
        return MakerResult("maker_failure")


async def wall(c) -> Image.Image:
    shot = await c.engine.call("preview.snapshot", {"width": 688})
    return Image.open(io.BytesIO(base64.b64decode(shot["data_b64"]))).convert("RGB")


def making(c, id: str) -> None:
    c.store.add_idea(id, f"d-{id}", "Tester", "test", [], c.clock.now())
    c.store.lock_place(id)
    c.store.transition(id, "making")
    c.paths.piece(id).mkdir(parents=True, exist_ok=True)
    c.store.ensure_piece(id, str(c.paths.piece(id)))


async def run(root: Path, engine_url: str) -> None:
    gig = load_gig(GIG)
    c = Conductor(gig, GigPaths(root / "data"), maker_factory=lambda c: NoMaker(), engine_url=engine_url, hub_url=HUB_URL)
    await c.check_hub()
    check(c.show_ok is True, "hub's active show is the gig's", c.show_dir)
    check(c.kit is not None and c.kit.pack_dir, "surface kit from the real pack", c.kit and [r["id"] for r in c.kit.regions])
    task = asyncio.create_task(c.engine.run())
    for _ in range(200):
        if c.engine.connected:
            break
        await asyncio.sleep(0.05)
    check(c.engine.connected, "connected to the windowless engine")
    await asyncio.sleep(1.5)  # a 1 Hz heartbeat
    check(c.engine.audio_state == "down" and c.audio_field() == "none", "no audio server reads as AUDIO: none", c.engine.audio_state)
    tools = MakerTools(c)
    region = c.kit.regions[0]["id"]

    # wgsl.validate against the real naga, line-mapped to the shader's own source
    making(c, "shader")
    bad = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    let a = 1.0;\n    let b = ;\n    return vec4<f32>(a);\n}"
    reply = await tools.layer("shader", "eyes", {"select": {"region": region}, "effect": {"inline": True, "wgsl": bad, "inputs": []}})
    check(not reply["ok"] and reply["wgsl_errors"][0]["line"] == 3, "broken shader: real line number", reply)
    reply = await tools.layer("shader", "eyes", {"select": {"region": "the_moon"}, "effect": "tint"})
    check(not reply["ok"] and 'region_6 ("clock")' in reply["errors"][0], "unknown region lists real names", reply)
    layer = {"select": {"region": region}, "effect": {"inline": True, "wgsl": GOOD_SHADER, "inputs": []}}
    reply = await tools.layer("shader", "eyes", layer)
    check(reply["ok"] and "note" not in reply, "good shader accepted and checked", reply)

    # what `wgsl.validate` lets through (it only parses) is `--still`'s to catch
    making(c, "invalid")
    wrong = "fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {\n    if (mask > 0.0) { return vec4<f32>(1.0); }\n}"
    layer = {"select": {"region": region}, "effect": {"inline": True, "wgsl": wrong, "inputs": []}}
    reply = await tools.layer("invalid", "eyes", layer)
    print("     parse-clean but invalid shader, crowd_layer said:", reply)
    c.store.set_layer("invalid", "eyes", layer)
    report, _ = await tools.preview("invalid")
    check(not report["ok"] and report["errors"], "preview: an invalid shader reports an error", report.get("errors"))
    result = await tools.gate.check("invalid")
    check(not result.ok, "Gate refuses an invalid shader", result.refused)

    # a real preview: stills on disk, a real number
    report, stills = await tools.preview("shader", [0, 2.5])
    check(report["ok"] and len(stills) == 2 and all(Path(p).is_file() for p in stills), "preview renders real stills", report)
    check(report["gpu_ms"] is not None, "gpu_ms is measured on this machine", report["gpu_ms"])

    # relative clip paths through the real parser, Gate and engine
    making(c, "clip")
    folder = c.paths.piece("clip")
    clip = hap(folder, "breath.mov", "color=black:s=344x192:r=30:d=4,geq=lum='128+100*sin(2*PI*T/4)':cb=128:cr=128")
    still = folder / "key.png"
    Image.new("RGB", (64, 36), (0, 0, 255)).save(still)
    reply = await tools.layer("clip", "hero", {"select": {"all": True, "merge": True}, "effect": "videoClip",
                                               "params": {"image": {"clip": str(clip), "placement": "canvas"}}})
    check(reply["ok"], "absolute clip accepted", reply)
    stored = c.store.piece("clip")["draft"]["layers"][0]["params"]["image"]["clip"]
    check(stored == "breath.mov", "stored relative", stored)
    result = await tools.gate.check("clip")
    check(result.ok, "a clean real HAP clip passes the Gate", result)
    piece = json.loads((folder / "piece.json").read_text())
    check(piece["pack"] == c.kit.pack_dir and piece["layers"][0]["params"]["image"]["clip"] == "breath.mov",
          "piece.json: absolute pack, relative clip", piece["pack"])

    # the real flash check
    making(c, "flash")
    flash = hap(c.paths.piece("flash"), "strobe.mov", "color=black:s=344x192:r=30:d=4,geq=lum='255*mod(floor(T*12),2)':cb=128:cr=128")
    await tools.layer("flash", "hero", {"select": {"all": True, "merge": True}, "effect": "videoClip",
                                        "params": {"image": {"clip": str(flash), "placement": "canvas"}}})
    result = await tools.gate.check("flash")
    check(not result.ok and "flash fail" in result.refused[0], "a real strobing clip is refused", result.refused)

    # the real seam check, and its free fix
    making(c, "seam")
    pop = hap(c.paths.piece("seam"), "ramp.mov", "color=black:s=344x192:r=30:d=4,geq=lum='255*min(1,T/4)':cb=128:cr=128")
    await tools.layer("seam", "hero", {"select": {"all": True, "merge": True}, "effect": "videoClip",
                                       "params": {"image": {"clip": str(pop), "placement": "canvas"}}})
    result = await tools.gate.check("seam")
    check(not result.ok and "pops the whole wall" in result.refused[0], "a real hard restart is refused", result.refused)
    await tools.layer("seam", "hero", {"select": {"all": True, "merge": True}, "effect": "videoClip",
                                       "params": {"image": {"clip": "ramp.mov", "placement": "canvas", "loop": "bounce"}}})
    result = await tools.gate.check("seam")
    check(result.ok, "the same clip on bounce passes", result)

    # a clip that won't play: the engine's own fixture
    making(c, "h264")
    shutil.copy(REPO / "render-core" / "tests" / "fixtures" / "h264.mov", c.paths.piece("h264") / "h264.mov")
    reply = await tools.layer("h264", "hero", {"select": {"all": True}, "effect": "videoClip", "params": {"image": {"clip": "h264.mov"}}})
    check(not reply["ok"] and "not a HAP or DXV" in reply["errors"][0], "a real H.264 .mov is refused", reply)

    # piece.json through feed.cue with the piece's folder: its relative paths resolve, seen in pixels
    act = c.actions
    reply = await act.dispatch("add_reader")
    check(reply["ok"], "reader added", reply)
    await c.engine.call("promote", {"fade_ms": 0, "quantize": "now"})
    await asyncio.sleep(0.5)
    check((await c.engine.call("feed.get")).get("crowd", {}).get("reading") is True, "reader on the wall")
    black = ImageStat.Stat(await wall(c)).mean
    for id in ("clip",):
        layers = json.loads((c.paths.piece(id) / "piece.json").read_text())["layers"]
        cue = await c.engine.feed_cue(id, str(c.paths.piece(id)), layers)
        check(cue.get("ok") and not cue.get("warnings"), "piece.json cues with no warnings", cue)
        await c.engine.feed_go(id, 0.1, quantize="now")
        await asyncio.sleep(1.5)
        lit = ImageStat.Stat(await wall(c)).mean
        check(sum(lit) > sum(black) + 10, "the relative clip reached the wall, in pixels", (black, lit))
    try:
        await c.engine.feed_go(None, 0, quantize="now")
    except EngineError as exc:
        check(False, "clear", exc)
    task.cancel()
    await c.stop()


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="crowd-gate-check-") as tmp:
        root = Path(tmp)
        info = json.load(__import__("urllib.request").request.urlopen("http://127.0.0.1:8787/api/project"))
        show = load_gig(GIG).agent["show"]
        if info["project"] != show:
            print(f"The app has {info['project']} open, not {show}.")
            return 2
        pack = str(Path(info["project_dir"]) / "packs" / "main")
        manifest = json.loads((Path(pack) / "pack.json").read_text())
        with windowless(root / "engine", pack, tuple(manifest["projector_resolution"])) as url:
            asyncio.run(run(root, url))
    print("PASS" if not fails else f"FAILS: {fails}")
    return 1 if fails else 0


sys.exit(main())
