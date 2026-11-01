# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""The machine-wide GPU lock: one thing renders at a time, across every agent and worktree.

    uv run scripts/perf_lock.py status                      # who is measuring, who waits, how loaded is the machine
    uv run scripts/perf_lock.py run --label "fx gate" -- <cmd …>   # run anything that renders under the lock

`perf_gate.py` takes it itself (per scenario, so a quick check slips in between a full gate's scenarios).
Anything else that needs clean numbers or a quiet GPU wraps itself in `run`: a direct `render-core --bench`,
`fx_gate.py`, an AFK session's screen tests (`run --label afk -- sleep 10800`, kill it to release).

A `flock` in `~/.cache/wzrd-perf/` (`WZRD_PERF_STATE` moves it), outside the repo so worktrees share it. The
kernel drops it when its holder dies, however it dies, so there is no stale lock to clean up.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

STATE = Path(os.environ.get("WZRD_PERF_STATE") or Path.home() / ".cache" / "wzrd-perf")
RUNS_LOG = STATE / "runs.jsonl"
BUSY_EXIT = 3  # "no verdict": gave up waiting for the GPU. Never a regression.

# A renderer running outside the lock: a bench or engine started by hand, or the app itself.
RENDERER_RE = re.compile(r"/render-core (--bench|--scene)|/wzrd-app( |$)")


class Busy(RuntimeError):
    """Waited `max_wait` seconds without getting the lock."""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _who() -> dict:
    return {"pid": os.getpid(), "surface": os.environ.get("C11_SURFACE_NUM"), "cwd": os.getcwd(), "since": time.time()}


def describe(info: dict | None) -> str:
    if not info:
        return "another process"
    where = f"surface:{info['surface']} " if info.get("surface") else ""
    parts = [f"{info.get('label', '?')} ({where}pid {info.get('pid', '?')})"]
    if info.get("scenario"):
        step = f" {info['k']}/{info['n']}" if info.get("n") else ""
        parts.append(f"on {info['scenario']}{step}")
    return ", ".join(parts)


class Lock:
    """`gpu` is held while something renders; `full` for a whole full-suite gate, so full gates queue up."""

    def __init__(self, name: str):
        self.name = name
        STATE.mkdir(parents=True, exist_ok=True)
        self.path = STATE / f"{name}.lock"
        self.info_path = STATE / f"{name}.json"
        self.fd: int | None = None
        self.info: dict = {}

    def _waiter_path(self) -> Path:
        return STATE / "waiting" / f"{self.name}-{os.getpid()}.json"

    def _try(self) -> bool:
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self.fd = fd
        return True

    def acquire(self, label: str, max_wait: float, poll: float = 1.0, waiting_for: str = "the GPU", **meta) -> None:
        self.info = {**_who(), "label": label, **meta}
        if not self._try():
            waiter = self._waiter_path()
            waiter.parent.mkdir(parents=True, exist_ok=True)
            waiter.write_text(json.dumps(self.info))
            deadline, seen = time.monotonic() + max_wait, None
            try:
                while not self._try():
                    now = describe(read_json(self.info_path))
                    if now != seen:
                        print(f"· waiting for {waiting_for}: {now}", flush=True)
                        seen = now
                    if time.monotonic() > deadline:
                        raise Busy(f"gave up after {max_wait:.0f} s waiting for {waiting_for}: {now}")
                    time.sleep(poll)
            finally:
                waiter.unlink(missing_ok=True)
        self.update()

    def update(self, **meta) -> None:
        self.info.update(meta)
        tmp = self.info_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.info))
        tmp.rename(self.info_path)

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)  # closing the descriptor drops the flock
            self.fd = None

    @contextlib.contextmanager
    def held(self, label: str, max_wait: float, poll: float = 1.0, **meta):
        self.acquire(label, max_wait, poll, **meta)
        try:
            yield self
        finally:
            self.release()


def holder(name: str) -> dict | None:
    """The live holder's info, or None when the lock is free."""
    probe = Lock(name)
    if probe._try():
        probe.release()
        return None
    return read_json(probe.info_path) or {}


def waiters(name: str | None = None) -> list[dict]:
    out = []
    for f in (STATE / "waiting").glob(f"{name or '*'}-*.json"):
        info = read_json(f)
        if info and _alive(info.get("pid", -1)):
            out.append(info)
        else:
            f.unlink(missing_ok=True)
    return out


# --------------------------------------------------------------------------------------------- machine pressure

def gpu_busy() -> int | None:
    """GPU utilisation right now, in %. Apple Silicon only (no sudo needed); None elsewhere."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'"Device Utilization %"\s*=\s*(\d+)', out)
    return int(m.group(1)) if m else None


def other_renderers() -> list[str]:
    """Engine, bench or app processes alive right now, as "pid command" lines."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip()[:120] for line in out.splitlines() if RENDERER_RE.search(line)]


def pressure() -> dict:
    return {"load": round(os.getloadavg()[0], 1), "gpu": gpu_busy(), "renderers": other_renderers()}


# ------------------------------------------------------------------------------------------------------ the CLI

def _age(info: dict) -> str:
    return f"{time.time() - info.get('since', time.time()):.0f} s"


def print_status() -> None:
    gpu, full = holder("gpu"), holder("full")
    print(f"GPU:        {'held by ' + describe(gpu) + ', ' + _age(gpu) if gpu is not None else 'free'}")
    print(f"Full gate:  {'running: ' + describe(full) + ', ' + _age(full) if full is not None else 'none running'}")
    queued = waiters()
    print("Waiting:    " + ("; ".join(f"{describe(w)}, {_age(w)}" for w in queued) if queued else "nobody"))
    p = pressure()
    gpu_note = "n/a" if p["gpu"] is None else f"{p['gpu']} %"
    print(f"Machine:    load {p['load']}, GPU {gpu_note}")
    if p["renderers"]:
        print("Renderers:  " + "\n            ".join(p["renderers"]))
    if RUNS_LOG.exists():
        recent = RUNS_LOG.read_text().splitlines()[-5:]
        print("Recent runs:")
        for line in recent:
            with contextlib.suppress(ValueError):
                r = json.loads(line)
                print(f"  {time.strftime('%H:%M', time.localtime(r['t']))} {r['tier']:5} {r['verdict']:5} "
                      f"binary {r['binary']} {r['wall']:.0f} s, {r['reused']}/{r['total']} scenarios reused, "
                      f"{'surface:' + r['surface'] + ' ' if r.get('surface') else ''}{r.get('why', '')}".rstrip())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="who holds the GPU, who waits, machine load")
    run = sub.add_parser("run", help="run a command while holding the GPU lock")
    run.add_argument("--label", default="perf_lock run")
    run.add_argument("--max-wait", type=float, default=1800.0, help="seconds; exit 3 when the GPU stays busy")
    run.add_argument("command", nargs=argparse.REMAINDER, help="-- cmd args…")
    args = ap.parse_args()
    if args.cmd == "status":
        print_status()
        return 0
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        ap.error("run needs a command: perf_lock.py run -- <cmd …>")
    try:
        with Lock("gpu").held(args.label, args.max_wait, scenario=" ".join(cmd)[:60]):
            child = subprocess.Popen(cmd)
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, lambda *_: child.terminate())
            return child.wait()
    except Busy as e:
        print(f"BUSY: {e}", file=sys.stderr)
        return BUSY_EXIT


if __name__ == "__main__":
    sys.exit(main())
