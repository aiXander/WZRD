"""A piece's loop: the period of its longest clip, so a turn can be whole loops (`wall.turn_length`).

A clip's period follows its binding as the engine plays it (`render-engine.md` §2.2, clip params): the trim
(`in`..`out`, fractions of the clip), `rate`, and `loop: "bounce"` playing it forward then back. Clips of different
lengths don't share a period; the longest one sets the turn, the shorter ones loop inside it. A piece with no clip
(shaders only, stills) has no loop: 0.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

from .clock import log
from .gate import image_params

PROBE_LIMIT_S = 10.0


def ffprobe() -> str | None:
    return shutil.which("ffprobe") or next(
        (p for p in ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe", "/usr/bin/ffprobe") if os.path.exists(p)),
        None)


async def clip_duration(path: Path) -> float | None:
    exe = ffprobe()
    if exe is None:
        return None
    proc = await asyncio.create_subprocess_exec(
        exe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path),
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), PROBE_LIMIT_S)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return None
    try:
        return float(out.decode().strip())
    except ValueError:
        return None


def period(duration_s: float, binding: dict) -> float:
    """One loop of a clip as bound: trimmed, at its rate, twice for a bounce. 0 for a frozen clip."""
    rate = abs(float(binding.get("rate", 1.0) or 0.0))
    if rate == 0:
        return 0.0
    span = max(0.0, float(binding.get("out", 1.0)) - float(binding.get("in", 0.0)))
    once = duration_s * span / rate
    return 2 * once if binding.get("loop") == "bounce" else once


async def piece_loop_s(layers: list[dict], piece_dir: Path) -> float | None:
    """The piece's loop in seconds, 0 when it has no clip, None when a clip couldn't be measured (try again later)."""
    longest = 0.0
    for layer in layers:
        for binding in image_params(layer):
            clip = binding.get("clip")
            if not isinstance(clip, str) or not clip.lower().endswith(".mov"):
                continue
            path = Path(clip) if os.path.isabs(clip) else Path(piece_dir) / clip
            duration = await clip_duration(path)
            if duration is None:
                log.warning("couldn't measure %s", path)
                return None
            longest = max(longest, period(duration, binding))
    return round(longest, 3)
