# /// script
# requires-python = ">=3.10"
# ///
"""Simulate a VJ gig on the running app (`pnpm tauri dev`), phase by phase.

Drives the operator's own actions (fire, cue, TAKE, new layers, FX stacks,
master FX, room/deck switches, dial rides) through the dev port's
`webview_eval` and `scripts/gig_sim.js`, so every step takes the same path a
click does. Each phase adds load on top of the previous ones; the current
phase name is the last line of `<out>/marks`, which `scripts/frame_watch.py
--marks` reads to split its numbers per phase.

    uv run scripts/gig_sim.py --out test_results/gig        # all phases
    uv run scripts/gig_sim.py --out … --phases idle,live --scale 0.5
    # in parallel, the instrument:
    uv run scripts/frame_watch.py --marks test_results/gig/marks --out test_results/gig/frames.jsonl

Needs a debug build (the dev port, :9124). It edits the open show (adds
layers, stages, master FX): run it on a scratch show.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.request
from pathlib import Path

DEVPORT = "http://127.0.0.1:9124/cmd/webview_eval"
HERE = Path(__file__).resolve().parent

# Heavier stage / master effects a VJ stacks mid-set (all ship in library/effects).
STAGE_FX = ["kaleido", "rgbSplit", "lightTrails", "pixelate", "waveWarp", "echo", "glyphs", "heat"]
MASTER_FX = ["rgbSplit", "filmGrade", "vignette"]
REGIONS = ["region_1", "region_2", "region_3", "region_5", "region_6", "region_7"]


def ev(js: str) -> None:
    req = urllib.request.Request(DEVPORT, data=json.dumps({"js": js}).encode(), method="POST")
    urllib.request.urlopen(req, timeout=5).read()


def gig(call: str) -> None:
    ev(f"window.__gig && window.__gig.{call}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phases", default="idle,live,cue,take,layers,chains,masterfx,ui,knobs,soak")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every phase's duration")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--canvas-rows", default="layer:fx__canvas,layer:fx__canvas_2")
    ap.add_argument("--app-log", help="the app's log (to read new layer ids back); default <out>/app.log")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    marks, actions = out / "marks", (out / "actions.jsonl").open("a")
    rng = random.Random(a.seed)
    canvas = a.canvas_rows.split(",")
    rows = list(canvas)  # rows that get clips; new layers append theirs
    new_layers: list[str] = []

    ev((HERE / "gig_sim.js").read_text())
    time.sleep(2)

    def act(call: str) -> None:
        gig(call)
        actions.write(json.dumps({"t": time.time(), "phase": phase, "call": call}) + "\n")
        actions.flush()

    durations = {"idle": 30, "live": 60, "cue": 60, "take": 60, "layers": 90, "chains": 60,
                 "masterfx": 60, "ui": 60, "knobs": 60, "soak": 300}
    active: set[str] = set()
    for phase in a.phases.split(","):
        marks.open("a").write(phase + "\n")
        print(f"== {phase}", flush=True)
        active.add(phase)
        if phase == "layers":
            # Region layers from the layers row ids the app picks: read them back after.
            for reg in REGIONS:
                act(f"newLayer('{reg}')")
                time.sleep(0.4)
            time.sleep(1.5)
            ev("fetch('/__shell/cmd/debug_log',{method:'POST',headers:{'content-type':'application/json'},"
               "body:JSON.stringify({msg:'gig layers '+JSON.stringify(window.__gig.layers())})})")
            time.sleep(1.5)
            new_layers = _layers_from_log(Path(a.app_log) if a.app_log else out / "app.log")
            rows += [f"layer:{lid}" for lid in new_layers]
            for r in rows[len(canvas):]:
                act(f"fire('{r}', {rng.random():.3f}, 'clip')")
                time.sleep(0.3)
        if phase == "chains":
            for row in canvas:
                for fx in rng.sample(STAGE_FX, 2):
                    act(f"chain('{row.split(':', 1)[1]}', '{fx}')")
                    time.sleep(0.5)
        if phase == "masterfx":
            for fx in MASTER_FX[:2]:
                act(f"masterFx('{fx}')")
                time.sleep(0.5)
        end = time.time() + durations.get(phase, 60) * a.scale
        last = {k: 0.0 for k in ("fire", "cue", "take", "room", "deck", "raf", "knob")}
        while time.time() < end:
            now = time.time()
            if now - last["raf"] >= 2:
                gig("rafReport()")
                last["raf"] = now
            if active & {"live", "soak"} and now - last["fire"] >= 6:
                act(f"fire('{rng.choice(rows)}', {rng.random():.3f})")
                last["fire"] = now
            if active & {"cue", "soak"} and now - last["cue"] >= 3:
                act(f"cue('{rng.choice(rows)}', {rng.random():.3f})")
                last["cue"] = now
            if active & {"take", "soak"} and now - last["take"] >= 12:
                act("take(true)")
                last["take"] = now
            if active & {"ui", "soak"} and now - last["deck"] >= 4:
                act(f"deckAt({rng.random():.3f})")
                last["deck"] = now
            if "ui" in active and phase == "ui" and now - last["room"] >= 7:
                act(f"room('{rng.choice(['studio', 'live', 'live'])}')")
                last["room"] = now
            if active & {"knobs", "soak"} and now - last["knob"] >= 0.05:
                v = 0.85 + 0.15 * (0.5 + 0.5 * math.sin(now * 3))
                gig(f"master('saturation', {v:.3f})")
                last["knob"] = now
            time.sleep(0.02)
        if phase == "ui":
            act("room('live')")
    marks.open("a").write("done\n")
    print("done", flush=True)


def _layers_from_log(log: Path) -> list[str]:
    if not log.exists():
        return []
    ids: list[str] = []
    for line in log.read_text(errors="replace").splitlines():
        if "[webview] gig layers " in line:
            ids = json.loads(line.split("gig layers ", 1)[1])
    keep = {"fx__canvas", "fx__canvas_2", "clip_region_4", "feed_crowd"}
    return [i for i in ids if i not in keep and not i.startswith("gen_")]


if __name__ == "__main__":
    main()
