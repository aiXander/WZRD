"""Runs `render-core --still` on a piece (D8; contract: render-engine.md §2.12). One at a time, under `nice`, since it
shares the GPU with the projector.

`still.json` is the verdict. A crash can't read as an old verdict because the engine deletes it first; a process that
leaves none at all reports as an error here. `gpu_ms` is null without `TIMESTAMP_QUERY`: that means unmeasured, and
it's the Gate's call what to do with it.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .clock import log

NICE = "/usr/bin/nice"
LIMIT_S = 120.0
REPO = Path(__file__).resolve().parents[3]


def engine_binary() -> Path:
    """`CROWD_RENDER_CORE`, else the repo's release build."""
    return Path(os.environ.get("CROWD_RENDER_CORE") or REPO / "render-core" / "target" / "release" / "render-core")


def effects_dir() -> Path:
    """The folder every show runs on: `CROWD_EFFECTS_DIR`, else `~/WZRD/effects`."""
    return Path(os.environ.get("CROWD_EFFECTS_DIR") or Path.home() / "WZRD" / "effects")


@dataclass
class StillReport:
    ok: bool
    stills: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)  # {layer, line, col, message}
    gpu_ms: float | None = None  # the median; None = unmeasured
    layers: int = 0
    clips: int = 0


def write_piece(piece_dir: Path, pack: str, layers: list[dict]) -> Path:
    """`piece.json` is a plain scene file (D6). Clip paths stay relative to this folder."""
    path = Path(piece_dir) / "piece.json"
    path.write_text(json.dumps({"version": 1, "pack": pack, "layers": layers}, indent=1))
    return path


def parse_report(data: dict) -> StillReport:
    gpu = data.get("gpu_ms")
    return StillReport(
        ok=bool(data.get("ok")) and not data.get("errors"),
        stills=[s["path"] for s in data.get("stills") or []],
        warnings=[str(w) for w in data.get("warnings") or []],
        errors=list(data.get("errors") or []),
        gpu_ms=float(gpu["total"]) if gpu and gpu.get("total") is not None else None,
        layers=int(data.get("layers") or 0),
        clips=int(data.get("clips") or 0))


def _failed(message: str) -> StillReport:
    return StillReport(ok=False, errors=[{"layer": None, "line": None, "col": None, "message": message}])


class StillRunner:
    def __init__(self, binary: Path | None = None, effects: Path | None = None) -> None:
        self.binary = binary or engine_binary()
        self.effects = effects or effects_dir()
        self._lock = asyncio.Lock()

    async def run(self, scene: Path, at: list[float], out: Path) -> StillReport:
        """Never raises for a broken scene or engine: that's a report with errors."""
        async with self._lock:
            return await self._run(Path(scene), at, Path(out))

    async def _run(self, scene: Path, at: list[float], out: Path) -> StillReport:
        argv = [str(self.binary), "--still", "--scene", str(scene), "--effects", str(self.effects),
                "--at", ",".join(f"{t:g}" for t in at), "--out", str(out)]
        if not Path(self.binary).is_file():  # under `nice` this would read as a crash
            return _failed(f"no engine at {self.binary}: build it, or set CROWD_RENDER_CORE")
        if Path(NICE).exists():
            argv = [NICE, "-n", "10", *argv]
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE, env={**os.environ, "RUST_LOG": "error"})
        except OSError as exc:
            return _failed(f"can't start the engine at {self.binary}: {exc}")
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), LIMIT_S)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return _failed(f"the still render took over {LIMIT_S:.0f} s and was stopped")
        except asyncio.CancelledError:
            proc.kill()
            await proc.wait()
            raise
        try:
            report = parse_report(json.loads((out / "still.json").read_text()))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("no usable still.json (exit %s): %s; %s", proc.returncode, exc, stderr[-400:])
            return _failed(f"the still render died (exit {proc.returncode}) without a report")
        if proc.returncode != 0:
            report.ok = False
        return report
