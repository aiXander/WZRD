# /// script
# requires-python = ">=3.10"
# dependencies = ["websockets"]
# ///
"""Watch what the operator sees: output, native-preview and webview frame stats, 1 Hz.

    uv run scripts/frame_watch.py --seconds 120 --out /tmp/fw.jsonl --marks /tmp/fw.marks
    echo "studio-idle" > /tmp/fw.marks      # a driver script marks phases as it goes
    uv run scripts/frame_watch.py --summary /tmp/fw.jsonl

Polls `perf.snapshot` (render-engine.md §2.9) on the engine's WS, writes one JSONL row per
poll and prints a compact line. At exit (or `--seconds` elapsed, or Ctrl-C) prints a
per-phase summary: the median of each column, the worst of the `*max*` / stall columns, the
sum of the per-poll deltas (drops, spikes, preview late / presents). The phase is the last
non-empty line of `--marks` (else `--label`). Read-only: never writes to the engine.

Columns: out_* = output-window frame interval (ms, ~5 s window); drops = presented frames
> 1.5x budget since the previous poll; gpu_* = gpu.total; work_p95 = cpu frame work;
pv_* = native preview presents (interval ms over the last <= 150, late = interval > 1.5x
the 30 Hz gate, both deltas); wv_* = the webview's own 1 s report (fps, rAF interval p95,
frames > 50 ms, worst main-thread stall ms); cpu/rss/gpu_mb = the engine process.
The webview reports at 1 Hz too, so a poll may re-read or skip one report.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import websockets

COLS = [
    "out_p50", "out_p95", "out_max", "drops", "gpu_p50", "gpu_p95", "work_p95", "spikes",
    "pv_p50", "pv_p95", "pv_max", "pv_hz", "pv_presents", "pv_late",
    "wv_fps", "wv_p95", "wv_over50", "wv_stall", "cpu_pct", "rss_mb", "gpu_mb",
]
SUM = {"drops", "spikes", "pv_presents", "pv_late", "wv_over50"}
WORST = {"out_max", "pv_max", "wv_stall"}
LIVE = ["out_p95", "drops", "gpu_p95", "pv_p95", "pv_hz", "pv_late", "wv_fps", "wv_p95", "wv_stall", "cpu_pct"]


def dig(d: object, *path: str) -> object:
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


class Deltas:
    """Per-poll increments of the engine's monotonic totals (None on the first poll / a reset)."""

    def __init__(self) -> None:
        self.prev: dict[str, float] = {}

    def __call__(self, key: str, total: object) -> float | None:
        if not isinstance(total, (int, float)):
            self.prev.pop(key, None)
            return None
        prev = self.prev.get(key)
        self.prev[key] = total
        return None if prev is None or total < prev else total - prev


def row_of(snap: dict, deltas: Deltas) -> dict:
    pv = snap.get("preview") or {}
    wv = dig(snap, "ui", "webview") or {}
    spikes = dig(snap, "spikes")
    spike_total = None if not isinstance(spikes, dict) else (spikes.get("total") or 0) + (spikes.get("suppressed") or 0)
    return {
        "out_p50": dig(snap, "frame", "interval", "p50"),
        "out_p95": dig(snap, "frame", "interval", "p95"),
        "out_max": dig(snap, "frame", "interval", "max"),
        "presenting": snap.get("presenting"),
        "drops": deltas("drops", dig(snap, "dropped", "total")),
        "gpu_p50": dig(snap, "gpu", "total", "p50"),
        "gpu_p95": dig(snap, "gpu", "total", "p95"),
        "work_p95": dig(snap, "frame", "work", "p95"),
        "spikes": deltas("spikes", spike_total),
        "pv_p50": dig(pv, "interval", "p50"),
        "pv_p95": dig(pv, "interval", "p95"),
        "pv_max": dig(pv, "interval", "max"),
        "pv_hz": pv.get("hz"),
        "pv_presents": deltas("pv_presents", pv.get("presents_total")),
        "pv_late": deltas("pv_late", pv.get("late_total")),
        "wv_fps": wv.get("fps"),
        "wv_p95": dig(wv, "interval", "p95"),
        "wv_over50": wv.get("over_50ms"),
        "wv_stall": wv.get("stall_max_ms"),
        "wv_visible": wv.get("visible"),
        "cpu_pct": dig(snap, "process", "cpu_pct"),
        "rss_mb": dig(snap, "process", "rss_mb"),
        "gpu_mb": dig(snap, "process", "gpu_mb"),
    }


def fmt(v: object) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.0f}" if abs(v) >= 100 else f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def phase_now(marks: Path | None, label: str) -> str:
    if marks is None or not marks.exists():
        return label
    lines = [ln.strip() for ln in marks.read_text(errors="replace").splitlines() if ln.strip()]
    return lines[-1] if lines else label


def summarize(rows: list[dict]) -> None:
    phases: dict[str, list[dict]] = {}
    for r in rows:
        phases.setdefault(r.get("phase") or "-", []).append(r)
    if not phases:
        print("no rows")
        return
    names = list(phases)
    table = [["metric", *names], ["polls", *(str(len(phases[p])) for p in names)]]
    for col in COLS:
        cells = []
        for p in names:
            vals = [r[col] for r in phases[p] if isinstance(r.get(col), (int, float))]
            if not vals:
                cells.append("-")
            elif col in SUM:
                cells.append(fmt(sum(vals)))
            elif col in WORST:
                cells.append(fmt(max(vals)))
            else:
                cells.append(fmt(statistics.median(vals)))
        tag = " (sum)" if col in SUM else " (worst)" if col in WORST else ""
        table.append([col + tag, *cells])
    widths = [max(len(row[i]) for row in table) for i in range(len(table[0]))]
    for i, row in enumerate(table):
        print("  ".join(c.ljust(w) if j == 0 else c.rjust(w) for j, (c, w) in enumerate(zip(row, widths))))
        if i == 0:
            print("  ".join("-" * w for w in widths))


async def snapshot(ws, req_id: int) -> dict:
    await ws.send(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "perf.snapshot", "params": {}}))
    while True:  # skip any notification until our reply
        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
        if msg.get("id") == req_id:
            if "error" in msg:
                raise RuntimeError(dig(msg, "error", "message") or msg["error"])
            return msg["result"]


async def watch(args: argparse.Namespace, rows: list[dict]) -> None:
    deltas = Deltas()
    out = args.out.open("a") if args.out else None
    start = time.monotonic()
    req_id = 0
    ws = None
    try:
        while args.seconds is None or time.monotonic() - start < args.seconds:
            tick = time.monotonic()
            req_id += 1
            phase = phase_now(args.marks, args.label)
            try:
                if ws is None:
                    ws = await websockets.connect(args.url, max_size=None, open_timeout=2)
                row = row_of(await snapshot(ws, req_id), deltas)
            except Exception as e:  # engine down / restarting / perf off: keep polling
                print(f"{tick - start:6.1f}  {phase}  no snapshot: {e}", flush=True)
                if ws is not None:
                    await ws.close()
                ws = None
                deltas.prev.clear()
            else:
                row = {"t": round(tick - start, 2), "ts": round(time.time(), 3), "phase": phase, **row}
                rows.append(row)
                if out:
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                print("  ".join([f"{row['t']:6.1f}", phase, *(f"{c}={fmt(row[c])}" for c in LIVE)]), flush=True)
            await asyncio.sleep(max(0.0, args.every - (time.monotonic() - tick)))
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        if ws is not None:
            await ws.close()
        if out:
            out.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="ws://127.0.0.1:9123")
    ap.add_argument("--seconds", type=float, help="stop after N seconds (default: until Ctrl-C)")
    ap.add_argument("--every", type=float, default=1.0, help="poll period in seconds")
    ap.add_argument("--out", type=Path, help="append one JSONL row per poll here")
    ap.add_argument("--marks", type=Path, help="file whose last line is the current phase label")
    ap.add_argument("--label", default="-", help="phase label when --marks is absent or empty")
    ap.add_argument("--summary", type=Path, metavar="JSONL", help="re-print the summary of an existing file")
    args = ap.parse_args()
    if args.summary:
        summarize([json.loads(ln) for ln in args.summary.read_text().splitlines() if ln.strip()])
        return 0
    rows: list[dict] = []  # filled as it goes, so Ctrl-C keeps them
    try:
        asyncio.run(watch(args, rows))
    except KeyboardInterrupt:
        pass
    print()
    summarize(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
