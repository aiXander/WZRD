# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Perf check and perf gate: run the windowless bench scenarios, compare to this machine's baseline.

    uv run scripts/perf_gate.py                       # QUICK CHECK, the default: build, then smoke + clips-7 +
                                                      # knob-latency (seconds, not minutes)
    uv run scripts/perf_gate.py warp-64 clips-7       # quick check of the scenarios your change touches
    uv run scripts/perf_gate.py --full smoke          # those scenarios at full length, 3 runs (a closer look)
    uv run scripts/perf_gate.py --full --why "…"      # the WHOLE suite: see FULL_RULE below, run in the background
    uv run scripts/perf_gate.py --update-baseline --reason "clip effects add a pass"   # record a deliberate cost
    uv run scripts/perf_gate.py --status              # who is measuring, who waits, how loaded the machine is

Which scenarios to add to a quick check, by what you changed:
    video.rs, clip layers, HAP          clips-7 fabric-7 take-crossfade clip-fade
    compositor, effects, pass plan      layers-heavy fabric-7
    telemetry, preview                  preview-remote preview-clips studio-preview prepare-preview ui-rate
    warp, alignment, final pass         warp-64 overlay
    two legs, promote, TAKE             take-crossfade
    feeds, a reader, feed.cue / feed.go feed-cue feed-go feed-fx
    RPC, hot reload, scene rebuilds     edit-churn effect-clicks
    frame pacing, render-rate caps      knob-latency ui-rate
    surface reads, conditioning maps    surface-reads surface-reads-control surface-bake
    the @wall layer override (fs_main)  surface-reads-wall

Agents share this machine, so the gate coordinates by itself (state in ~/.cache/wzrd-perf/, see perf_lock.py):
- Every scenario runs under one machine-wide GPU lock; a full gate yields it between scenarios.
- Whole-suite gates queue on a second lock. A waiter builds the tree as it is once its turn comes, so a pile-up
  costs one extra gate at most, and it covers everyone's edits.
- A pass is stored per (binary hash, scenario, assets). The same binary is never measured twice: asking again
  reuses it, also across agents.
- The gate measures a private copy of the binary, so another agent's cargo build can't swap it mid-run.
- A FAIL gets a second look: the binary and the last binary that passed this scenario run interleaved (ABBA), so
  both eat the same load. Still worse: FAIL, confirmed. Not worse: NOISE, which does not fail the gate. Nothing
  to investigate. (No comparable binary, or the assets changed: a plain re-run, as before.)

Each scenario runs `render-core --bench` (no window, offscreen final pass, uncapped unless the scenario is
paced); per metric the best run (CPU stage / GPU pass costs — noise only adds time) or the median (latency,
counts) is compared with `render-core/perf/baselines/<machine-key>.json` (machine key = GPU adapter + hostname).
Quick: 2 runs (paced: 1 run, at most 300 frames). Full: 3 runs. Verdicts:

- FAIL (regression): a GPU pass p95 rises > 15 % AND > 0.5 ms (CPU stage: > 15 % AND > 1 ms — shared-machine
  noise), or a latency p95 rises > 2 ms, or stale clip frames rise (tracked scenarios).
- FAIL (absolute budget, regardless of baseline): see BUDGETS below.
- > 10 % spread across the runs (and > 0.3 ms) prints NOISY.
- No baseline for this machine → budgets only.

Exit: 0 pass, 1 FAIL, 3 no verdict (BUSY: gave up waiting for the GPU; UNSURE: read high on a busy machine with
nothing to compare against). Exit 3 says nothing about your change.

Clip scenarios need 1080p HAP and DXV clips: generated once into `render-core/perf/.media/` (gitignored; ffmpeg
with the `hap` and `dxv` encoders). Reports + logs land in `render-core/perf/.work/`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import perf_lock

REPO = Path(__file__).resolve().parent.parent
RC = REPO / "render-core"
PERF = RC / "perf"
SCENARIOS = PERF / "scenarios"
BASELINES = PERF / "baselines"
MEDIA = PERF / ".media"
WORK = PERF / ".work"
ENGINE = RC / "target" / "release" / "render-core"
# The engine's own default filter (render-core/src/main.rs). Never plain `info`: wgpu-core logs "Device::maintain:
# waiting for submission index N" at INFO on every maintain (~180 lines/s), all of it written to stdout and fanned
# into the `log` telemetry channel — noise that perturbs the very timings a gate measures.
ENGINE_RUST_LOG = "info,wgpu_core=warn,wgpu_hal=warn,naga=warn"
PACK = REPO / "test_results" / "layerpack" / "pack"

# --- Budgets (absolute; FAIL regardless of baseline). Proposals pending Xander's confirmation — ----------
# --- perf-monitor plan "Open questions". One place, on purpose. ------------------------------------------
BUDGET_GPU_TOTAL_P95_MS = 8.0    # uncapped bench, 1080p output: half a 60 Hz frame. Never judged at 60 Hz
                                 # (the Apple GPU downclocks when lightly loaded — paced scenarios skip it).
BUDGET_CPU_WORK_P95_MS = 4.0     # render-thread work (Σ stages − acquire − pace).
BUDGET_FRAME_MAX_MS = 33.0       # no frame's render-thread work > 2 vsyncs in a steady scenario. Work, not
                                 # interval: uncapped, the interval's `acquire` is GPU backpressure, and on
                                 # this shared desktop the GPU stalls ~45 ms now and then for other apps'
                                 # compositing (seen in ~1 run in 5) — GPU cost is judged by gpu.total.
BUDGET_STALE_FRAMES = 0          # clip frames wanted but not decoded in time ("stale": "zero" scenarios).
BUDGET_KNOB_SUBMIT_P95_MS = 22.0 # knob→submit. Legs tick *after* the vsync wait in acquire (reference §4 #9),
                                 # so a knob write waits for the next tick (≤ 1 frame; the stamp is the
                                 # *oldest* pending write) and then only tick → submit (~1 ms): ceiling
                                 # 16.7 + ~1.5 ms. The bench measures 17.8–18.5 ms p95 (4 runs, 2026-10-12;
                                 # 33.3 before the tick moved). 22 = ceiling + jitter margin; 36 would hide a
                                 # tick drifting back before acquire. The +2 ms regression rule catches
                                 # growth below the budget.
BUDGET_RESOURCE_GROWTH = 0       # wgpu live objects (excl. command buffers) gained over edit-churn's window.
BUDGET_MONITOR_P95_MS = 0.1      # the frame profiler's own cost per frame.

# --- Regression + noise rules (plan §3.3) -------------------------------------------------------------------
REG_REL = 0.15        # stage/pass p95 must rise > 15 % …
REG_ABS_MS = 0.5      # … and > 0.5 ms (GPU passes), both, so tiny numbers never flap. The plan said 0.3;
                      # light scenes (clips-7, ~1 ms GPU) sit in two clock states 0.4 ms apart.
REG_ABS_CPU_MS = 1.0  # CPU stages need > 1 ms: render-thread p95s on a machine shared with other agents,
                      # Chrome and cargo swing 0.3–0.9 ms run to run even on the best of 3 (2026-10-12).
REG_LATENCY_MS = 2.0  # latency p95 rise that fails.
NOISE_SPREAD = 0.10   # (max − min) / median across runs above this prints NOISY …
NOISE_ABS_MS = 0.3    # … when the range is also big enough to flip a verdict (sub-ms CPU p95s jitter
                      # by 20–40 % on a shared machine without meaning anything).
STALE_TRACK_SLACK = (1.5, 10)  # tracked stale counts fail when > baseline × 1.5 AND > baseline + 10.
CAPACITY_BUDGET_MS = 1000.0 / 60.0

CLIP_FILES = 4
CLIP_SETS = {
    "clips": {"name": "clip_{i}.mov", "encoder": ["-c:v", "hap", "-format", "hap"]},
    "clips-dxv": {"name": "clip_dxv_{i}.mov", "encoder": ["-c:v", "dxv", "-format", "dxt1"]},
}
CLIP_ENCODE = "testsrc2=size=1920x1080:rate=30:duration=3,hue=h={hue},noise=alls=12:allf=t"


# --- Tiers + coordination -----------------------------------------------------------------------------------
QUICK_SCENARIOS = ("smoke", "clips-7", "knob-latency")  # GPU cost, clip decode, knob latency: the three paths
                                                        # a change most often hurts. Uncapped ones cost ~2 s a run.
QUICK_RUNS, FULL_RUNS = 2, 3
QUICK_PACED_FRAMES = 300     # paced scenarios run in real time (900 frames = 15 s) and dominate the suite's cost.
QUICK_MAX_WAIT_S = 300.0     # a full gate yields between scenarios, so a quick check rarely waits a minute.
FULL_MAX_WAIT_S = 3600.0
GPU_YIELD_S = 1.2            # a full gate's pause between scenarios when someone waits; quick checks poll faster.
QUIET_LOAD = 8.0             # above this median 1-min load (or GPU %, sampled between benches) a baseline
QUIET_GPU = 50               # would be written from noise, so --update-baseline refuses.
# What a bench run reads that isn't in the binary. A change here makes a stored pass (and A/B) meaningless.
ASSET_DIRS = ("render-core/perf/scenes", "render-core/perf/packs", "render-core/examples", "library/effects",
              "test_results/layerpack/pack")
FULL_RULE = """The whole suite needs --why "…". It takes minutes and blocks the GPU for everyone. Run it only when:
  - you are refreshing the whole baseline (--update-baseline does this by itself),
  - you are closing a batch of merged engine changes (an AFK session's merge step), or
  - Xander asks.
One agent finishing one task never needs it: the quick check, plus the scenarios your change touches
(uv run scripts/perf_gate.py --help has the table), is the done criterion. For a closer look at one
scenario: --full <scenario>, no --why needed."""


# ------------------------------------------------------------------------------------------------- helpers

def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def get(d, path: str):
    for k in path.split("/"):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def fmt(v, unit: str = "ms") -> str:
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if unit == "n":
        return f"{v:.0f}"
    return f"{v:.2f}"


# ------------------------------------------------------------------------------------------------- prepare

def build() -> None:
    # rustup's cargo honours the repo's rust-toolchain.toml; a non-rustup cargo earlier on PATH (Homebrew) would
    # build with another compiler and invalidate every dependency in the shared target/.
    rustup_cargo = Path.home() / ".cargo" / "bin" / "cargo"
    cargo = str(rustup_cargo) if rustup_cargo.exists() else "cargo"
    print(f"· cargo build --release (render-core, {cargo})", flush=True)
    # Niced: another agent may be measuring right now.
    sh(["nice", "-n", "10", cargo, "build", "--release", "--quiet"], cwd=RC)


def ensure_pack() -> None:
    if (PACK / "surface_lit.png").exists():  # also rebuilds packs that predate prepare-preview's lit photo
        return
    print("· building the example pack (test.py pack)", flush=True)
    sh(["uv", "run", "python", "test.py", "pack"], cwd=REPO)


def clip_file(media: str, i: int) -> Path:
    """Clip `i` of a media set (a scenario's `gate.media`)."""
    return MEDIA / CLIP_SETS[media]["name"].format(i=i)


def ensure_clips(media: str) -> None:
    """1080p 30 fps clips with grain (≈1 MB/frame, so the decoder does real work), 3 s each."""
    MEDIA.mkdir(parents=True, exist_ok=True)
    for i in range(CLIP_FILES):
        out = clip_file(media, i)
        if out.exists() and out.stat().st_size > 0:
            continue
        print(f"· encoding {out.relative_to(REPO)}", flush=True)
        tmp = out.with_suffix(".tmp.mov")
        sh(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", CLIP_ENCODE.format(hue=i * 90),
            *CLIP_SETS[media]["encoder"], str(tmp)])
        tmp.rename(out)


# ------------------------------------------------------------------------------------------------- running

class BenchFailed(RuntimeError):
    """One bench run crashed, timed out or wrote no report — the scenario FAILs, the gate carries on."""


def bench_timeout_s(scenario: Path) -> float:
    """Wall-clock cap for one run: `gate.timeout_s`, else 60 s + the run's frames at a pessimistic 20 fps
    (paced scenarios run at 60, uncapped ones far faster). A hung bench (a teardown deadlock left one sitting
    at 0 % CPU for 1 h 43 m on 2026-10-12) is killed and FAILs instead of stalling the gate forever."""
    sc = json.loads(scenario.read_text())
    if (sc.get("gate") or {}).get("timeout_s"):
        return float(sc["gate"]["timeout_s"])
    return 60.0 + (sc.get("warmup_frames", 120) + sc.get("frames", 0)) / 20.0


def run_bench(scenario: Path, tag: str, extra: list[str] | None = None, engine: Path | None = None) -> dict:
    out = WORK / "reports" / f"{tag}.json"
    log = WORK / "logs" / f"{tag}.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    timeout = bench_timeout_s(scenario)
    with open(log, "w") as fh:
        try:
            # subprocess.run SIGKILLs the child on timeout, so a hung bench never outlives the gate.
            proc = subprocess.run([str(engine or ENGINE), "--bench", str(scenario), "--bench-out", str(out), *(extra or [])],
                                  stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "RUST_LOG": ENGINE_RUST_LOG},
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            raise BenchFailed(f"bench {tag} hung: killed after {timeout:.0f} s (set gate.timeout_s to raise the cap); "
                              f"log {log}") from None
    if proc.returncode != 0 or not out.exists():
        tail = log.read_text().splitlines()[-5:]
        raise BenchFailed(f"bench {tag} failed (exit {proc.returncode}); log {log}:\n  " + "\n  ".join(tail))
    return json.loads(out.read_text())


def metrics(report: dict) -> dict[str, float | None]:
    """Flatten one report into the gated metrics (ms unless named otherwise)."""
    p = report["perf"]
    m: dict[str, float | None] = {
        "gpu.total": get(p, "gpu/total/p95"),
        "cpu.work": get(p, "frame/work/p95"),
        "frame.max": get(p, "frame/work/max"),
        "monitor": get(p, "frame/monitor/p95"),
        "knob→submit": get(p, "latency/knob_submit/p95"),
        "stale": get(p, "clips/stale"),
        "decode": get(p, "clips/decode_p95"),
        "fps": p.get("fps"),
        "composite_hz.live": get(report, "composite_hz/live"),
        "composite_hz.design": get(report, "composite_hz/design"),
    }
    for stage, row in (p.get("cpu") or {}).items():
        m[f"cpu.{stage}"] = row.get("p95")
    for pas, row in (get(p, "gpu/passes") or {}).items():
        m[f"gpu.{pas}"] = row.get("p95")
    start, end = get(report, "resources/start"), get(report, "resources/end")
    if isinstance(start, dict) and isinstance(end, dict):
        m["resources.growth"] = sum(max(0, end.get(k, 0) - v) for k, v in start.items() if k != "command_buffers")
    errors = sum(a.get("errors", 0) for a in (report.get("actions") or {}).values())
    m["actions.errors"] = errors
    for method, a in (report.get("actions") or {}).items():
        m[f"rpc.{method}"] = a.get("p95_ms")
    return m


def best_cost(metric: str) -> bool:
    """CPU stage / GPU pass costs: noise from other processes only ever *adds* time, so the best run is
    the steadiest estimate of what the code costs (measured 2026-10-12: smoke cpu.work p95 0.15–0.39 ms
    run to run with other agents building; a median of 3 still flapped the +15 %/+0.3 ms rule)."""
    return metric.startswith(("cpu.", "gpu."))


def median_metrics(reports: list[dict]) -> tuple[dict, dict]:
    """Per metric: the best run for CPU/GPU costs, else the median; spread = (range / value, range)."""
    keys = {k for r in reports for k in metrics(r)}
    med, spread = {}, {}
    per = [metrics(r) for r in reports]
    for k in keys:
        vals = [m[k] for m in per if m.get(k) is not None]
        if not vals:
            med[k] = None
            continue
        med[k] = min(vals) if best_cost(k) else statistics.median(vals)
        rng = max(vals) - min(vals)
        spread[k] = (rng / med[k] if med[k] else 0.0, rng)
    return med, spread


# ------------------------------------------------------------------------------------------------- verdicts

def teardown_rows(name: str, reports: list[dict]) -> list[Row]:
    """FAIL if any run left a timeline RPC without its reply after the 10 s drain, or a side thread stuck in
    `rpc::dispatch` at teardown (the bench detaches it and still exits) — either is a lost engine reply."""
    rows = []
    unfinished = max((r.get("actions_unfinished") or 0) for r in reports)
    stuck = max((get(r, "teardown/stuck_threads") or 0) for r in reports)
    if unfinished:
        rows.append(Row(name, "rpc without reply", 0, unfinished, "FAIL",
                        "a queued RPC never got its reply (worst run) — see the log", unit="n"))
    if stuck:
        rows.append(Row(name, "stuck bench threads", 0, stuck, "FAIL",
                        "a bench thread was still blocked at teardown (worst run)", unit="n"))
    return rows


class Row:
    def __init__(self, scenario, metric, base, now, verdict, note="", unit="ms", shown=True, key=None):
        self.scenario, self.metric, self.base, self.now = scenario, metric, base, now
        self.verdict, self.note, self.unit, self.shown = verdict, note, unit, shown
        self.key = key  # the metric to compare in a second look; None: load can't explain this row

    @property
    def delta(self) -> str:
        if not isinstance(self.base, (int, float)) or not isinstance(self.now, (int, float)):
            return ""
        d = self.now - self.base
        if self.unit == "n":
            return f"{d:+.0f}"
        rel = f" ({d / self.base:+.0%})" if self.base else ""
        return f"{d:+.2f}{rel}"


def regressed(base, now, floor: float = REG_ABS_MS) -> bool:
    return base is not None and now is not None and now - base > floor and now > base * (1 + REG_REL)


def judge(name: str, sc: dict, med: dict, spread: dict, base: dict | None) -> list[Row]:
    gate = sc.get("gate") or {}
    paced = bool(sc.get("paced"))
    b = base or {}
    rows: list[Row] = []

    def headline(metric, label, budget=None, kind="cost", unit="ms", show=True):
        now, was = med.get(metric), b.get(metric)
        if now is None:
            return
        verdict, notes = "PASS" if base is not None else "NEW", []
        if budget is not None and now > budget:
            verdict = "FAIL"
            notes.append(f"budget {fmt(budget, unit)}")
        if base is not None and was is not None:
            floor = REG_ABS_CPU_MS if metric.startswith("cpu.") else REG_ABS_MS
            if kind == "cost" and regressed(was, now, floor):
                verdict = "FAIL"
                notes.append(f"> +{REG_REL:.0%} and > +{floor} ms")
            elif kind == "latency" and now - was > REG_LATENCY_MS:
                verdict = "FAIL"
                notes.append(f"> +{REG_LATENCY_MS:.0f} ms")
            elif kind == "count" and now > max(was * STALE_TRACK_SLACK[0], was + STALE_TRACK_SLACK[1]):
                verdict = "FAIL"
                notes.append("stale rose")
        rel, rng = spread.get(metric, (0.0, 0.0))
        if kind in ("cost", "latency") and rel > NOISE_SPREAD and rng > NOISE_ABS_MS:
            notes.append(f"NOISY (runs spread {rel:.0%})")
        rows.append(Row(name, label, was, now, verdict, ", ".join(notes), unit, show or verdict == "FAIL",
                        key=None if metric == "resources.growth" else metric))

    if gate.get("gpu", True) and not paced:
        headline("gpu.total", "gpu.total p95", BUDGET_GPU_TOTAL_P95_MS)
    if gate.get("cpu", True):
        headline("cpu.work", "cpu.work p95", BUDGET_CPU_WORK_P95_MS)
    if gate.get("steady"):
        headline("frame.max", "worst frame work", BUDGET_FRAME_MAX_MS, kind="info")
    if gate.get("latency"):
        headline("knob→submit", "knob→submit p95", BUDGET_KNOB_SUBMIT_P95_MS, kind="latency")
    if gate.get("stale"):
        zero = gate["stale"] in (True, "zero")
        headline("stale", "stale clip frames", BUDGET_STALE_FRAMES if zero else None,
                 kind="info" if zero else "count", unit="n")
        # Decode p95 swings with disk cache + core contention (±100 % run to run); the stale count is
        # what the audience sees, so decode is shown, never judged.
        headline("decode", "clip decode p95", kind="info")
    if gate.get("resources_flat"):
        headline("resources.growth", "wgpu objects gained", BUDGET_RESOURCE_GROWTH, kind="info", unit="n")
        for k in sorted(med):
            if k.startswith("rpc."):
                headline(k, f"{k[4:]} round-trip p95", kind="info")
    if gate.get("stale") == "track":
        for k in sorted(med):
            if k.startswith("rpc."):
                headline(k, f"{k[4:]} round-trip p95", kind="info")
    # `gate.composite_hz: {"live": [lo, hi], "design": [lo, hi]}`: a rate cap must actually hold.
    for leg, (lo, hi) in (gate.get("composite_hz") or {}).items():
        now = med.get(f"composite_hz.{leg}")
        ok = isinstance(now, (int, float)) and lo <= now <= hi
        rows.append(Row(name, f"{leg} composites/s", b.get(f"composite_hz.{leg}"), now,
                        "PASS" if ok else "FAIL", "" if ok else f"want {lo}–{hi}", "Hz"))
    headline("monitor", "perf monitor p95", BUDGET_MONITOR_P95_MS, kind="info", show=False)
    if med.get("actions.errors"):
        rows.append(Row(name, "rpc errors", b.get("actions.errors"), med["actions.errors"], "FAIL",
                        "timeline actions failed — see the log", unit="n"))
    # Every CPU stage / GPU pass is regression-checked; only failures are shown.
    if base is not None:
        for k in sorted(med):
            if not (k.startswith("cpu.") or k.startswith("gpu.")) or k in ("cpu.work", "gpu.total"):
                continue
            if (k.startswith("gpu.") and (paced or not gate.get("gpu", True))) or \
               (k.startswith("cpu.") and (not gate.get("cpu", True) or k in ("cpu.acquire", "cpu.pace"))):
                continue
            floor = REG_ABS_CPU_MS if k.startswith("cpu.") else REG_ABS_MS
            if regressed(b.get(k), med[k], floor):
                rows.append(Row(name, f"{k} p95", b[k], med[k], "FAIL", f"> +{REG_REL:.0%} and > +{floor} ms", key=k))
    return rows


# ------------------------------------------------------------------------------------------------- second look

def worse_than_green(metric: str, green: float, now: float) -> bool:
    """Is `now` a real rise over the last-green binary measured under the same load? The gate's own rules."""
    if metric.startswith(("knob→submit", "rpc.")):
        return now - green > REG_LATENCY_MS
    if metric == "stale":
        return now > max(green * STALE_TRACK_SLACK[0], green + STALE_TRACK_SLACK[1])
    if metric == "monitor":
        return regressed(green, now, BUDGET_MONITOR_P95_MS / 2)
    return regressed(green, now, REG_ABS_MS if metric.startswith("gpu.") else REG_ABS_CPU_MS)


def second_look(name: str, path: Path, sc: dict, runs: int, tag: str, green: tuple[Path, str] | None,
                base: dict | None) -> tuple[list[Row], dict, dict]:
    """A scenario failed. Measure again; with a comparable last-green binary, interleaved with it (ABBA), and
    downgrade what the green binary reads just as high to NOISE. Called holding the GPU lock."""
    now_runs: list[dict] = []
    green_runs: list[dict] = []
    if green:
        print(f"  · interleaving with last-green binary {green[1]}", flush=True)
        for i, which in enumerate(("now", "green", "green", "now")):
            if which == "now":
                now_runs.append(run_bench(path, f"{tag}-look{i}"))
                continue
            try:
                green_runs.append(run_bench(path, f"{tag}-look{i}", engine=green[0]))
            except BenchFailed as e:  # an older binary may not understand a newer scenario
                print(f"  ! last-green binary can't run this scenario: {str(e).splitlines()[0]}", flush=True)
                green_runs = []
                break
    while len(now_runs) < (2 if green_runs else runs):
        now_runs.append(run_bench(path, f"{tag}-look{len(now_runs) + 4}"))
    med, spread = median_metrics(now_runs)
    rows = judge(name, sc, med, spread, base) + teardown_rows(name, now_runs)
    if green_runs:
        green_med, _ = median_metrics(green_runs)
        for r in rows:
            was = green_med.get(r.key) if (r.verdict == "FAIL" and r.key) else None
            if was is None:
                continue
            if worse_than_green(r.key, was, med[r.key]):
                r.note += f"; confirmed: last-green binary {green[1]} reads {fmt(was, r.unit)} under the same load"
            else:
                r.verdict = "NOISE"
                r.note = (f"last-green binary {green[1]} reads {fmt(was, r.unit)} under the same load: "
                          f"the machine, not this change")
    return rows, med, spread


# ------------------------------------------------------------------------------------------------- stored runs

def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def assets_hash() -> str:
    h = hashlib.sha256()
    for d in ASSET_DIRS:
        for f in sorted((REPO / d).rglob("*")):
            if f.is_file():
                st = f.stat()
                h.update(f"{f.relative_to(REPO)}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:12]


def snapshot_engine(src: Path) -> tuple[Path, str]:
    """A private copy of the binary, named by its hash, kept for later A/B runs; prunes all but the newest few."""
    h = file_hash(src)
    bins = perf_lock.STATE / "bin"
    dst = bins / h / "render-core"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        shutil.copy2(src, tmp)
        tmp.rename(dst)
    os.utime(dst.parent)
    keep = {h} | {(perf_lock.read_json(g) or {}).get("binary") for g in (perf_lock.STATE / "green").glob("*.json")}
    old = sorted((d for d in bins.iterdir() if d.name not in keep), key=lambda d: d.stat().st_mtime, reverse=True)
    for d in old[8:]:
        shutil.rmtree(d, ignore_errors=True)
    return dst, h


def result_path(binary: str, scenario: str, assets: str, tier: str, runs: int) -> Path:
    return perf_lock.STATE / "results" / f"{binary}-{scenario}-{assets}-{tier}{runs}.json"


def store_result(path: Path, med: dict, spread: dict, report: dict, key: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"med": med, "spread": spread, "machine": report.get("machine"), "key": key,
                               "t": time.time(), "surface": os.environ.get("C11_SURFACE_NUM")}))
    tmp.rename(path)


def load_green(name: str, scenario: str, assets: str) -> tuple[Path, str] | None:
    g = perf_lock.read_json(perf_lock.STATE / "green" / f"{name}.json")
    if not g or g.get("scenario") != scenario or g.get("assets") != assets:
        return None
    binary = perf_lock.STATE / "bin" / g["binary"] / "render-core"
    return (binary, g["binary"]) if binary.exists() else None


def store_green(name: str, binary: str, scenario: str, assets: str) -> None:
    d = perf_lock.STATE / "green"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps({"binary": binary, "scenario": scenario, "assets": assets}))


def settled_pressure() -> dict:
    """Machine pressure before a scenario, read once the GPU has settled. ioreg's utilisation trails real work by
    a second or more, so a reading taken right after this gate's own previous bench sees that bench (it read
    96 % on an idle M2) and refused every multi-scenario baseline. The GPU lock is held here, so anything still
    busy after a few seconds is someone else."""
    p = perf_lock.pressure()
    for _ in range(8):
        if p["gpu"] is None or p["gpu"] <= QUIET_GPU:
            break
        time.sleep(0.5)
        p = perf_lock.pressure()
    return p


def machine_noisy(samples: list[dict]) -> bool:
    """A stray bench, or a busy GPU between benches. An idle app counts for nothing: its real use shows in `gpu`."""
    loads = [s["load"] for s in samples]
    busy = [s["gpu"] for s in samples if s["gpu"] is not None]
    return (any("--bench" in r for s in samples for r in s["renderers"])
            or (bool(loads) and statistics.median(loads) > QUIET_LOAD)
            or (bool(busy) and statistics.median(busy) > QUIET_GPU))


def quick_scenario(path: Path, sc: dict) -> Path:
    """Paced scenarios run in real time: cap their window, keeping every timeline action inside it. The copy
    sits one level under perf/, like scenarios/, so the scenario's relative paths still resolve."""
    if not sc.get("paced"):
        return path
    last = max((a.get("at_frame", 0) for a in sc.get("timeline") or []), default=0)
    frames = max(QUICK_PACED_FRAMES, last + 60)
    if frames >= sc.get("frames", 0):
        return path
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / f"quick-{os.getpid()}-{path.name}"
    out.write_text(json.dumps({**sc, "frames": frames}, indent=1))
    return out


# ------------------------------------------------------------------------------------------------- capacity

def capacity(sc_path: Path, sc: dict, runs_tag: str) -> tuple[int, str]:
    """Largest N clip layers with headroom ≥ 0 and no stale frames (doubling, then bisect)."""
    template = json.loads((sc_path.parent / sc["scene"]).read_text())
    scene_dir = (sc_path.parent / sc["scene"]).resolve().parent
    # perf/ scenes keep the old `bindings` on purpose: they pin the read aliases.
    proto = template.pop("bindings", template.get("layers"))[0]
    regions = ["main_facade", "left_tower", "right_wing", "base_wall"]
    cap_dir = WORK / "capacity"
    cap_dir.mkdir(parents=True, exist_ok=True)
    limit = (sc.get("gate") or {}).get("capacity", {}).get("max", 64)
    tried: dict[int, tuple[bool, str]] = {}

    def ok(n: int) -> bool:
        if n in tried:
            return tried[n][0]
        layers = []
        for i in range(n):
            layer = json.loads(json.dumps(proto))
            layer["id"] = f"clip_{i:02d}"
            layer["select"] = {"region": regions[i % len(regions)]}
            layer["params"]["image"]["clip"] = str(clip_file(sc["gate"]["media"], i % CLIP_FILES).resolve())
            layers.append(layer)
        scene = {**template, "pack": str((scene_dir / template["pack"]).resolve()), "layers": layers}
        (cap_dir / f"clips-{n}.scene.json").write_text(json.dumps(scene, indent=1))
        scen = {k: v for k, v in sc.items() if k != "gate"}
        scen["scene"] = f"clips-{n}.scene.json"
        path = cap_dir / f"capacity-{n}.json"
        path.write_text(json.dumps(scen, indent=1))
        try:
            r = run_bench(path, f"{runs_tag}-capacity-{n}")
        except BenchFailed as e:  # a load that hangs or crashes the engine is past capacity, not a gate error
            tried[n] = (False, f"{n} clips: {str(e).splitlines()[0]}")
            return False
        m = metrics(r)
        busiest = max(m.get("gpu.total") or 0, m.get("cpu.work") or 0)
        good = busiest <= CAPACITY_BUDGET_MS and not m.get("stale")
        tried[n] = (good, f"{n} clips: gpu {fmt(m.get('gpu.total'))} / cpu {fmt(m.get('cpu.work'))} ms, stale {m.get('stale')}")
        return good

    n, last_ok = 1, 0
    while n <= limit and ok(n):
        last_ok, n = n, n * 2
    hi = min(n, limit + 1)
    lo = last_ok
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    first_bad = tried.get(hi, (None, ""))[1]
    return lo, first_bad


# ------------------------------------------------------------------------------------------------- baseline

def host_name() -> str:
    # macOS: gethostname() follows the network (a DHCP/reverse-DNS name like 78-23-35-112.access.telenet.be),
    # which would silently orphan the baseline; LocalHostName is the stable one set in System Settings.
    if sys.platform == "darwin":
        try:
            return subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return socket.gethostname().split(".")[0]


def machine_key(report: dict) -> str:
    adapter = get(report, "machine/adapter") or "unknown-gpu"
    return f"{slug(adapter)}__{slug(host_name())}"


def load_baseline(key: str) -> dict | None:
    path = BASELINES / f"{key}.json"
    return json.loads(path.read_text()) if path.exists() else None


def write_baseline(key: str, results: dict, first: dict, reason: str, old: dict | None) -> Path:
    BASELINES.mkdir(parents=True, exist_ok=True)
    path = BASELINES / f"{key}.json"
    sha = git("rev-parse", "--short=12", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    doc = {
        "schema": 1,
        "machine": {**(first.get("machine") or {}), "hostname": socket.gethostname().split(".")[0]},
        "updated": dt.datetime.now().isoformat(timespec="seconds"),
        "git": {"sha": sha, "dirty": dirty},
        "reason": reason,
        "scenarios": {},
    }
    if old:  # keep scenarios this run didn't touch
        doc["scenarios"].update(old.get("scenarios", {}))
    for name, (med, _spread, _sc) in results.items():
        doc["scenarios"][name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sorted(med.items())}
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    deltas = {}
    for name, (med, _s, _sc) in results.items():
        was = (old or {}).get("scenarios", {}).get(name, {})
        for k in ("gpu.total", "cpu.work", "knob→submit", "stale", "decode", "resources.growth"):
            if med.get(k) is not None and was.get(k) != med.get(k):
                deltas.setdefault(name, {})[k] = [was.get(k), round(med[k], 4)]
    with open(BASELINES / "history.jsonl", "a") as fh:
        fh.write(json.dumps({"date": dt.date.today().isoformat(), "machine": key, "sha": sha, "dirty": dirty,
                             "reason": reason, "deltas": deltas}, ensure_ascii=False) + "\n")
    return path


# ------------------------------------------------------------------------------------------------- main

def print_table(rows: list[Row], header: str, footer: str) -> None:
    shown = [r for r in rows if r.shown]
    cols = ["scenario", "metric", "baseline", "now", "Δ", "verdict"]
    data = [[r.scenario, r.metric, fmt(r.base, r.unit), fmt(r.now, r.unit), r.delta,
             r.verdict + (f" — {r.note}" if r.note else "")] for r in shown]
    widths = [max(len(c), *(len(d[i]) for d in data)) if data else len(c) for i, c in enumerate(cols)]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"
    print("\n" + header)
    print(line(cols))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    prev = None
    for d in data:
        print(line([d[0] if d[0] != prev else ""] + d[1:]))
        prev = d[0]
    print(footer)


def main() -> int:
    global ENGINE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenarios", nargs="*", help="scenario names, or a path to a scratch scenario file (judged "
                                                 "against the baseline of its file stem, never stored)")
    ap.add_argument("--full", action="store_true", help="full-length runs; without scenarios the whole suite (needs --why)")
    ap.add_argument("--why", default="", help="why the whole suite must run (logged, see perf_lock.py status)")
    ap.add_argument("--status", action="store_true", help="who is measuring, who waits, machine load; then exit")
    ap.add_argument("--fresh", action="store_true", help="measure even if this exact binary already passed")
    ap.add_argument("--engine", type=Path, help="measure this binary instead of building the tree")
    ap.add_argument("--max-wait", type=float, help="seconds to wait for the GPU before exit 3 (BUSY)")
    ap.add_argument("--runs", type=int, help=f"runs per scenario (default: quick {QUICK_RUNS}, full {FULL_RUNS}; a "
                                             "baseline and its check must use the same count: costs take the best run)")
    ap.add_argument("--no-build", action="store_true", help="skip cargo build --release")
    ap.add_argument("--no-capacity", action="store_true", help="skip the informational capacity-clips search")
    ap.add_argument("--update-baseline", action="store_true", help="write this run as the machine's baseline")
    ap.add_argument("--reason", default="", help="why the baseline moves (required with --update-baseline)")
    ap.add_argument("--allow-noisy", action="store_true", help="write a baseline from a loaded machine (only when Xander says so)")
    ap.add_argument("--json", type=Path, help="also write the verdict rows here")
    args = ap.parse_args()
    if args.status:
        perf_lock.print_status()
        return 0
    if args.update_baseline and not args.reason.strip():
        ap.error("--update-baseline needs --reason \"…\" (it lands in perf/baselines/history.jsonl)")
    full = args.full or args.update_baseline
    whole_suite = full and not args.scenarios
    if args.full and whole_suite and not args.update_baseline and not args.why.strip():
        ap.error(FULL_RULE)
    tier = "full" if full else "quick"
    label = "baseline" if args.update_baseline else "full gate" if whole_suite else f"{tier} check"
    max_wait = args.max_wait or (FULL_MAX_WAIT_S if full else QUICK_MAX_WAIT_S)
    t0 = time.monotonic()

    full_lock = perf_lock.Lock("full")
    gpu = perf_lock.Lock("gpu")
    try:
        if whole_suite:
            # Before the build: once it's this gate's turn it builds the tree as it is then, and whatever the gate
            # ahead of it already measured on that same binary is reused.
            full_lock.acquire(args.why.strip() or label, max_wait, poll=2.0, label_kind=label,
                              waiting_for="the running full gate (this one then reuses what it measured)")
        if args.engine:
            source = args.engine.resolve()
        else:
            if not args.no_build:
                build()
            source = ENGINE
        ENGINE, binary = snapshot_engine(source)
        ensure_pack()
        files = sorted(SCENARIOS.glob("*.json"))
        if args.scenarios:
            paths = [Path(a).resolve() for a in args.scenarios if a.endswith(".json") and Path(a).exists()]
            wanted = {a for a in args.scenarios if not a.endswith(".json")}
            files = [f for f in files if f.stem in wanted] + paths
            missing = wanted - {f.stem for f in files}
            if missing:
                ap.error(f"unknown scenario(s): {', '.join(sorted(missing))}")
        elif not full:
            files = [f for f in files if f.stem in QUICK_SCENARIOS]
        scen = {f.stem: (f, json.loads(f.read_text())) for f in files}
        for media in {(sc.get("gate") or {}).get("media") for _, sc in scen.values()} - {None}:
            ensure_clips(media)
        assets = assets_hash()
        stamp = f"{dt.datetime.now().strftime('%H%M%S')}-{os.getpid()}"

        results: dict[str, tuple[dict, dict, dict]] = {}
        first_report: dict = {}
        key, base_doc = None, None
        rows: list[Row] = []
        info: list[str] = []
        bench_failed: list[str] = []
        reused: list[str] = []
        samples: list[dict] = []
        sc_hashes: dict[str, str] = {}

        def adopt(report: dict, machine: str | None = None) -> None:
            nonlocal first_report, key, base_doc
            if not first_report:
                first_report = report
                key = machine or machine_key(report)
                base_doc = load_baseline(key)

        def try_reuse(name: str, sc: dict, stored: list[Path]) -> bool:
            """A pass stored for this exact binary and scenario, still passing the current baseline?"""
            for p in stored:
                hit = perf_lock.read_json(p)
                if not hit:
                    continue
                adopt({"machine": hit["machine"]}, hit["key"])
                base = (base_doc or {}).get("scenarios", {}).get(name)
                srows = judge(name, sc, hit["med"], hit["spread"], base)
                if all(r.verdict != "FAIL" for r in srows):
                    rows.extend(srows)
                    results[name] = (hit["med"], hit["spread"], sc)
                    who = f"surface:{hit['surface']}, " if hit.get("surface") else ""
                    reused.append(f"{name} ({who}{(time.time() - hit['t']) / 60:.0f} min ago)")
                    print(f"· {name}: reusing the pass of this exact binary", flush=True)
                    return True
            return False

        for k, (name, (path, sc)) in enumerate(scen.items(), 1):
            gate = sc.get("gate") or {}
            step = {"scenario": name, "k": k, "n": len(scen), "binary": binary}
            if "capacity" in gate:
                if args.no_capacity:
                    continue
                print(f"· {name} (search)", flush=True)
                with gpu.held(label, max_wait, poll=2.0 if full else 0.5, **step):
                    n, why = capacity(path, sc, f"{stamp}-{name}")
                limit = gate["capacity"].get("max", 64)
                held = f"≥ {n} (the search cap)" if n >= limit else str(n)
                info.append(f"{name} (info): this machine holds {held} 1080p {'DXV' if gate.get('media') == 'clips-dxv' else 'HAP'} clip layers with headroom ≥ 0 "
                            f"and no stale frames ({CLIP_FILES} files reused, so mostly page-cache I/O)"
                            + (f" — first miss: {why}" if why and n < limit else ""))
                continue

            scratch = path.parent != SCENARIOS
            sc_hash = sc_hashes[name] = file_hash(path)
            paced_or_single = bool(sc.get("paced")) or gate.get("runs") == 1
            full_runs = int(gate.get("runs", args.runs or FULL_RUNS))
            runs = full_runs if full else (args.runs or (1 if paced_or_single else QUICK_RUNS))
            run_path = path if (full or scratch) else quick_scenario(path, sc)
            # A full-length pass also answers a quick check; never the other way round.
            stored = [result_path(binary, sc_hash, assets, "full", full_runs)]
            if not full:
                stored.append(result_path(binary, sc_hash, assets, "quick", runs))
            if args.fresh or args.update_baseline or scratch:
                stored = []
            if try_reuse(name, sc, stored):
                continue

            with gpu.held(label, max_wait, poll=2.0 if full else 0.5, **step):
                # Someone on this same binary may have measured it while this run waited for the GPU.
                if try_reuse(name, sc, stored):
                    continue
                samples.append(settled_pressure())
                print(f"· {name} ×{runs}", flush=True)
                tag = f"{stamp}-{name}"
                try:
                    reports = [run_bench(run_path, f"{tag}-{i}") for i in range(runs)]
                    adopt(reports[0])
                    base = (base_doc or {}).get("scenarios", {}).get(name)
                    med, spread = median_metrics(reports)
                    srows = judge(name, sc, med, spread, base) + teardown_rows(name, reports)
                    if any(r.verdict == "FAIL" for r in srows) and not args.update_baseline:
                        failed = ", ".join(f"{r.metric} {fmt(r.base, r.unit)}→{fmt(r.now, r.unit)}"
                                           for r in srows if r.verdict == "FAIL")
                        print(f"  ! {failed} — taking a second look", flush=True)
                        green = None if scratch else load_green(name, sc_hash, assets)
                        srows, med, spread = second_look(name, run_path, sc, runs, tag, green, base)
                        # Nothing to compare with and something else was rendering: a FAIL here means nothing.
                        if not green and machine_noisy([samples[-1], perf_lock.pressure()]):
                            for r in srows:
                                if r.verdict == "FAIL" and r.key:
                                    r.verdict = "UNSURE"
                except BenchFailed as e:
                    print(f"  ! {e}", flush=True)
                    srows = [Row(name, "bench run", None, "failed", "FAIL", str(e).splitlines()[0], unit="n")]
                    bench_failed.append(name)
            if perf_lock.waiters("gpu"):
                time.sleep(GPU_YIELD_S)
            rows.extend(srows)
            if name in bench_failed:
                continue
            results[name] = (med, spread, sc)
            if not scratch and all(r.verdict in ("PASS", "NEW") for r in srows):
                store_result(result_path(binary, sc_hash, assets, tier, runs), med, spread, first_report, key)
                store_green(name, binary, sc_hash, assets)
    except perf_lock.Busy as e:
        print(f"BUSY — no verdict, says nothing about your change: {e}", flush=True)
        return perf_lock.BUSY_EXIT
    finally:
        full_lock.release()
        for leftover in WORK.glob(f"quick-{os.getpid()}-*"):
            leftover.unlink(missing_ok=True)

    wall = time.monotonic() - t0
    fails = [r for r in rows if r.verdict == "FAIL"]
    noise = [r for r in rows if r.verdict == "NOISE"]
    unsure = [r for r in rows if r.verdict == "UNSURE"]
    sha = git("rev-parse", "--short=12", "HEAD")
    dirty = " (dirty)" if git("status", "--porcelain", "--untracked-files=no") else ""
    adapter = get(first_report, "machine/adapter") or "?"
    base_note = (f"baseline {key}.json @ {base_doc.get('git', {}).get('sha', '?')}" if base_doc
                 else f"no baseline for {key} — absolute budgets only")
    title = "perf gate" if whole_suite else f"perf {tier} check"
    header = (f"**{title}** — {adapter}, {sha}{dirty}, binary {binary}, {base_note}; "
              f"costs: best run; latency/counts: median; uncapped unless paced, GPU timed 1 frame in 4 (isolated on the GPU)")
    loads = [s["load"] for s in samples]
    busy = [s["gpu"] for s in samples if s["gpu"] is not None]
    rogue = sorted({r for s in samples for r in s["renderers"]})
    noisy_machine = machine_noisy(samples)
    footer = list(info)
    if loads:
        footer.append(f"machine before each scenario: load {min(loads)}–{max(loads)}"
                      + (f", GPU {min(busy)}–{max(busy)} %" if busy else ""))
    if rogue:
        footer.append("renderers running outside the lock (numbers less trustworthy):\n  " + "\n  ".join(rogue))
    if reused:
        footer.append(f"reused, not re-measured: {', '.join(reused)}")
    if noise:
        footer.append(f"NOISE: {len(noise)} row(s) read high, but so does the last-green binary under the same load. "
                      "Not a regression. Do not investigate.")
    if unsure:
        footer.append(f"UNSURE: {len(unsure)} row(s) read high while something else was rendering, and no last-green binary "
                      "exists to compare with. No verdict: re-run when the machine is quieter (--status). Do not investigate.")
    if fails:
        edits = [line.split(None, 1)[1] for line in git("status", "--porcelain", "--untracked-files=no", "--", "render-core",
                                                         "wzrd-app/src-tauri").splitlines() if "/perf/" not in line]
        if edits:
            names = ", ".join(e.removeprefix("render-core/") for e in edits[:8]) + (" …" if len(edits) > 8 else "")
            footer.append(f"this binary holds uncommitted edits in {len(edits)} file(s), possibly another agent's: {names}")
    verdict = "FAIL" if fails else "UNSURE" if unsure else "PASS"
    footer.append(f"{verdict}: {len(fails)} failing row(s); wall time {wall:.0f} s")
    print_table(rows, header, "\n".join(footer))
    if args.json:
        args.json.write_text(json.dumps([r.__dict__ for r in rows], indent=1, default=str))
    perf_lock.RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(perf_lock.RUNS_LOG, "a") as fh:
        fh.write(json.dumps({"t": time.time(), "tier": "whole" if whole_suite else tier, "verdict": verdict,
                             "binary": binary, "wall": wall, "reused": len(reused), "total": len(scen),
                             "surface": os.environ.get("C11_SURFACE_NUM"), "why": args.why.strip() or args.reason.strip()},
                            ensure_ascii=False) + "\n")
    if args.update_baseline and bench_failed:
        print(f"baseline NOT written: bench run(s) failed for {', '.join(bench_failed)}")
        return 1
    if args.update_baseline and noisy_machine and not args.allow_noisy:
        print(f"baseline NOT written: the machine was busy during the run (median load > {QUIET_LOAD:.0f}, GPU > {QUIET_GPU} %, "
              "or another renderer). A baseline from noise hides later regressions. Re-run when it is quiet.")
        return 1
    if args.update_baseline and key:
        path = write_baseline(key, results, first_report, args.reason.strip(), load_baseline(key))
        print(f"baseline written: {path.relative_to(REPO)} (+ history.jsonl)")
        # The new baseline's binary is the new reference: a deliberate cost must not read as a regression over
        # the cheaper binary that passed before it.
        for name in results:
            if scen[name][0].parent == SCENARIOS:
                store_green(name, binary, sc_hashes[name], assets)
        return 0
    return 1 if fails else perf_lock.BUSY_EXIT if unsure else 0


if __name__ == "__main__":
    sys.exit(main())
