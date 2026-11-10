"""Time and the event log. The Conductor's turn and loop waits go through a Clock, so a night can run compressed.

These use real time, on purpose or by habit: the Maker's init deadline, check timeout and kill grace
(`maker.py`), the `wait` tool (`maker_tools.py`), the engine's RPC and cue timeouts (`engine.py`), preflight's pass
timing and audio listen window, the still and probe subprocess timeouts, and the HTTP and websocket connect timeouts.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Any

log = logging.getLogger("crowd")


class Clock:
    """Wall-clock time."""

    def now(self) -> float:
        return time.time()

    def real(self, seconds: float) -> float:
        """How long `seconds` of this clock's time lasts in real time."""
        return seconds

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(self.real(seconds))


class SimClock(Clock):
    """A clock running `speed` times too fast: `crowd simulate` plays a night in under a minute."""

    def __init__(self, speed: float) -> None:
        self.speed = speed
        self._base = time.time()
        self._t0 = time.monotonic()

    def now(self) -> float:
        return self._base + (time.monotonic() - self._t0) * self.speed

    def real(self, seconds: float) -> float:
        return seconds / self.speed


class Events:
    """The last few things that happened: for the Console, the log and `simulate`'s timeline."""

    def __init__(self, clock: Clock, sink: Callable[[dict], None] | None = None) -> None:
        self.clock = clock
        self.sink = sink
        self.recent: deque[dict] = deque(maxlen=200)

    def emit(self, kind: str, /, **fields: Any) -> None:
        event = {"t": self.clock.now(), "kind": kind, **fields}
        self.recent.append(event)
        log.info("%s %s", kind, fields or "")
        if self.sink:
            self.sink(event)
