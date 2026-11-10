"""WS JSON-RPC client for the engine on :9123 (D5a, D7: docs/reference/crowd.md).

`hello {actor: "system"}`, `telemetry.subscribe` to `feeds`, reconnect forever. Replies are correlated by id; the
one notification we want is `telemetry.event` on channel `feeds`.

**The engine's shape** (render-core `feeds.rs`): the `feeds` payload and the `feed.get` reply are
both `{"<feed name>": {"playing": id|null, "cued": id|null, "reading": bool}}`; `feed.cue` replies
`{"ok": true, "name", "id", "warnings": [...], "ms"}`. `parse_feed` is the one place that reads it.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from .clock import Clock, log

FEED = "crowd"
CUE_TIMEOUT_S = 30.0


class EngineDown(Exception):
    """Not connected, or no reply in time. Says nothing about what was asked."""


class EngineError(Exception):
    """The engine answered with an error."""


def parse_feed(payload: Any, name: str = FEED) -> dict:
    entry = payload.get(name) if isinstance(payload, dict) else None
    entry = entry if isinstance(entry, dict) else {}
    return {"playing": entry.get("playing"), "cued": entry.get("cued"), "reading": bool(entry.get("reading"))}


class EngineClient:
    def __init__(self, url: str, clock: Clock,
                 on_open: Callable[[dict | None], Awaitable[None]],
                 on_feeds: Callable[[dict], None],
                 on_close: Callable[[], None]) -> None:
        self.url = url
        self.clock = clock
        self.on_open, self.on_feeds, self.on_close = on_open, on_feeds, on_close
        self.connected = False
        self.feeds_ok = False  # an engine without feed.* would otherwise fail every cue and burn the queue
        self.audio_state: str | None = None  # fresh | stale | down, from the sticky `audio_freshness` channel
        self._ws: Any = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future] = {}

    async def run(self) -> None:
        while True:
            try:
                # No pings: on localhost a dead engine closes the socket, and a stalled one must not read as dead.
                async with connect(self.url, open_timeout=3, ping_interval=None, max_size=None) as ws:
                    self._ws = ws
                    opener = asyncio.create_task(self._open(ws))
                    try:
                        async for raw in ws:
                            try:
                                self._receive(raw)
                            except Exception:  # noqa: BLE001 - one odd message must not end the client
                                log.exception("engine: couldn't handle a message")
                    finally:
                        opener.cancel()
                        self._drop()
            except (OSError, TimeoutError, WebSocketException) as exc:
                log.debug("engine: %s", exc)
            except Exception:  # noqa: BLE001 - the client reconnects forever, whatever broke
                log.exception("engine client failed; reconnecting")
            await self.clock.sleep(1.0)

    async def _open(self, ws: Any) -> None:
        try:
            await self.call("hello", {"actor": "system"})
            await self.call("telemetry.subscribe", {"channels": ["feeds", "audio_freshness"]})
            try:
                feed = parse_feed(await self.call("feed.get"))
                self.feeds_ok = True
            except EngineError as exc:
                log.warning("engine has no feeds: %s", exc)
                feed, self.feeds_ok = None, False
        except (EngineDown, EngineError) as exc:
            # Close, so `run` connects again: an open socket that never finished its handshake would read as
            # "engine down" until the engine itself closed it.
            log.warning("engine handshake failed: %s", exc)
            await ws.close()
            return
        self.connected = True
        await self.on_open(feed)

    def _drop(self) -> None:
        was_connected = self.connected
        self.connected = self.feeds_ok = False
        self.audio_state = None
        self._ws = None
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(EngineDown("connection lost"))
        self._pending.clear()
        if was_connected:
            self.on_close()

    def _receive(self, raw: Any) -> None:
        msg = json.loads(raw)
        if msg.get("method") == "telemetry.event":
            params = msg.get("params") or {}
            if params.get("channel") == "feeds":
                self.on_feeds(parse_feed(params.get("payload")))
            elif params.get("channel") == "audio_freshness":
                self.audio_state = (params.get("payload") or {}).get("state")
            return
        fut = self._pending.pop(msg.get("id"), None)
        if fut is None or fut.done():
            return
        if "error" in msg:
            fut.set_exception(EngineError((msg["error"] or {}).get("message", "engine error")))
        else:
            fut.set_result(msg.get("result"))

    async def call(self, method: str, params: dict | None = None, timeout: float = 10.0) -> Any:
        ws = self._ws
        if ws is None:
            raise EngineDown("not connected")
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        try:
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}))
            return await asyncio.wait_for(fut, timeout)
        except WebSocketException as exc:
            raise EngineDown(str(exc)) from exc
        except TimeoutError as exc:
            raise EngineDown(f"{method}: no reply in {timeout:.0f} s") from exc
        finally:
            self._pending.pop(rid, None)

    # -- the verbs (D7) ---------------------------------------------------------------------------------------------
    async def feed_cue(self, id: str, dir: str, layers: list[dict]) -> dict:
        return await self.call("feed.cue", {"name": FEED, "id": id, "dir": dir, "layers": layers},
                               timeout=CUE_TIMEOUT_S)

    async def feed_go(self, id: str | None, fade_s: float, quantize: str | None = None,
                      mode: str | None = None) -> dict:
        params: dict[str, Any] = {"name": FEED, "id": id, "fade_s": fade_s}
        if mode:
            params["mode"] = mode
        if quantize:
            params["quantize"] = quantize
        return await self.call("feed.go", params)

    async def overlay_set(self, **overlay: Any) -> dict:
        return await self.call("overlay.set", overlay)
