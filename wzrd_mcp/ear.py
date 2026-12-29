"""The room's music for an agent that can't hear it: a standing listener on the engine's audio
channel while an agent has the wall, and what the last half minute and ten minutes say.

The audio server's own tempo is a median of the last few low onsets, which jumps on anything
but a bare kick. Here 30 s of the low band's hits are matched against every tempo at once
(the hits' energy at that rate and its two overtones), so a steady kick stands out and
music without one honestly reads as unsteady.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Optional

from . import desk
from .engine_tools import _client

_TEMPO_S = 30.0
_KEEP_S = 60.0
_IDLE_S = 180.0  # nobody asked and no agent on the wall for this long: stop listening
#: Below this the best tempo is no better than chance (1 = a pure pulse).
_STEADY = 0.45

_frames: deque[tuple[float, dict]] = deque()
_minutes: deque[tuple[int, float, int]] = deque(maxlen=12)  # (minute, sum of low, frames)
_asked = 0.0
_task: Optional[asyncio.Task] = None


def tempo(times: list[float], hits: list[float]) -> tuple[float, float]:
    """(bpm, confidence 0..1) of a hit envelope: 80–160 bpm, to about half a beat a minute."""
    import numpy as np

    t, x = np.asarray(times), np.asarray(hits, dtype=float)
    x = x - x.mean()
    if len(t) < 60 or x.std() < 1e-3:
        return 0.0, 0.0
    x = x * np.hanning(len(x))
    bpm = np.arange(80, 160.01, 0.25)
    def at(k: int):
        return np.abs(np.exp(-2j * np.pi * np.outer(bpm * k / 60, t - t[0])) @ x)
    power = at(1) + 0.5 * at(2) + 0.25 * at(3)
    best = int(power.argmax())
    return float(bpm[best]), float(min(1.0, at(1)[best] * 2 / np.abs(x).sum()))


def _hear(_: str, frame: dict) -> None:
    now = time.monotonic()
    _frames.append((now, frame))
    while _frames and now - _frames[0][0] > _KEEP_S:
        _frames.popleft()
    minute, low = int(now // 60), float(frame.get("band_low") or 0)
    if _minutes and _minutes[-1][0] == minute:
        _, total, n = _minutes[-1]
        _minutes[-1] = (minute, total + low, n + 1)
    else:
        _minutes.append((minute, low, 1))


async def _listen() -> None:
    while desk.live() or time.monotonic() - _asked < _IDLE_S:
        try:
            async with _client.listen("audio", on=_hear):
                while _client.connected and (desk.live() or time.monotonic() - _asked < _IDLE_S):
                    await asyncio.sleep(2)
        except Exception:  # noqa: BLE001 — the engine is away: try again
            await asyncio.sleep(5)


async def report() -> str:
    """The music in one line; starts listening on the first call."""
    global _asked, _task
    _asked = time.monotonic()
    if _task is None or _task.done():
        _frames.clear()
        _task = asyncio.create_task(_listen(), name="wzrd-ear")
        await asyncio.sleep(1.5)
    now = time.monotonic()
    recent = [f for t, f in _frames if now - t <= 5]
    if not recent:
        return "music: not heard (no engine, or no audio frames)"
    def band(name: str) -> str:
        v = [f.get(f"band_{name}") or 0 for f in recent]
        return f"{name} {sum(v) / len(v):.2f} (peak {max(v):.2f})"
    window = [(t, f.get("onset_low") or 0) for t, f in _frames if now - t <= _TEMPO_S]
    heard = window[-1][0] - window[0][0] if window else 0
    if heard < 12:
        beat = f"tempo: listening for {12 - heard:.0f} s more"
    else:
        bpm, sure = await asyncio.to_thread(tempo, [t for t, _ in window], [h for _, h in window])
        beat = f"tempo {bpm:.1f} bpm, steady" if sure >= _STEADY else "no steady beat"
    line = f"music, last 5s: {band('low')} · {band('mid')} · {band('high')} · {beat}"
    past = [total / n for minute, total, n in list(_minutes)[:-1] if n > 300]
    if len(past) >= 3:
        line += " · low per minute, oldest first: " + " ".join(f"{v:.2f}" for v in past[-10:])
    return line
