"""The link to the WZRD desk: an act an agent asks for, run by the app, answered in words.

The desk (`wzrd-app/src/state/agentDesk.ts`) long-polls `/api/desk/next`, runs one act at a
time through the operator's own actions, and posts the answer to `/api/desk/done`. The hub
only queues and waits, so every rule about the wall (the AGENT switch above all) lives in
the desk. Everything here runs on the hub's event loop.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from typing import Any, Callable, Optional

from fastmcp.exceptions import ToolError

_queue: deque[dict] = deque()
_waiting: dict[str, asyncio.Future] = {}
_seen = 0.0  # when the desk last asked for an act
_live = False  # the AGENT switch, as the desk last said
#: The desk polls at least every 20 s; after this much silence it is gone (closed, or its page hangs).
_GONE_S = 30.0
#: An agent that hasn't acted or read for this long isn't playing, though the switch stays on for 24 h.
_IDLE_S = 45 * 60.0
_asked = 0.0  # when an agent last asked something of the desk


def live() -> bool:
    """Is the AGENT switch on, at a desk that still answers?"""
    return _live and time.time() - _seen < _GONE_S


def playing() -> bool:
    """Is an agent at the wall now? Then the hub must not restart itself onto new code."""
    return live() and time.time() - _asked < _IDLE_S


async def next_act(wait: float, switch: bool, stopping: Callable[[], bool]) -> Optional[dict]:
    global _seen, _live
    _seen, _live = time.time(), switch
    deadline = time.time() + wait
    while not _queue and time.time() < deadline and not stopping():
        await asyncio.sleep(0.03)
    _seen = time.time()
    return _queue.popleft() if _queue else None


def done(act: str, ok: bool, text: str) -> None:
    global _seen
    _seen = time.time()
    fut = _waiting.pop(act, None)
    if fut and not fut.done():
        fut.set_result((ok, text))


async def ask(verb: str, args: dict[str, Any], timeout: float = 45.0) -> str:
    """Have the desk run *verb*; its answer, or a ToolError with why not."""
    global _asked
    _asked = time.time()
    act = {"id": uuid.uuid4().hex[:12], "verb": verb, "args": args}
    fut = _waiting[act["id"]] = asyncio.get_running_loop().create_future()
    _queue.append(act)
    if time.time() - _seen > _GONE_S:
        timeout = 8.0  # nobody at the desk: long enough for an app that is just starting
    try:
        ok, text = await asyncio.wait_for(fut, timeout)
    except asyncio.TimeoutError:
        if act in _queue:
            raise ToolError("the WZRD desk isn't answering (the app is closed, or its page hangs), so nothing "
                            "happened. The wall keeps playing on its own; tell the operator.") from None
        raise ToolError(f"the desk took this up but hasn't answered in {timeout:.0f} s: it may still land. "
                        "Read vj_status before trying again.") from None
    finally:
        _waiting.pop(act["id"], None)
        if act in _queue:  # never picked up (timed out, or the call was cancelled): it must not run later
            _queue.remove(act)
    if not ok:
        raise ToolError(text)
    return text
