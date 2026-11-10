"""Ties `wall` to `engine` (D5a, D7): cue at `turn end - cue_lead_s`, `feed.go` at turn end, KILL, reconnect.

State that must survive a crash is in `gig.sqlite` (`armed`, `started`, `hold`, the turn clock, the open turn). What
the engine is doing right now comes from the engine: its sticky `feeds` channel is the truth for `playing`, `cued`
and `reading`.

`tick`, `start` and `skip` share a lock so a turn change can't race itself. `kill` doesn't take it: KILL never waits
for a cue to finish compiling. A `go` that was in flight when KILL landed is discarded by the generation check.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from . import wall
from .clock import log
from .engine import EngineDown, EngineError

if TYPE_CHECKING:
    from .conductor import Conductor

# A turn change dips through black (the engine's `black` clip fade: the curve is in render-core's effect_prelude.wgsl, the
# new piece's start at 60% in compositor/fades.rs): the old piece is gone at 40% of fade_s, the
# new one starts (its clips at their in point, its shaders' time at 0) and fades in from 60%. A turn change lands on
# the frame (`quantize: "now"`), not the next bar, so a turn of whole loops ends where its last loop does.
TURN_FADE = "black"
OLD_GONE_AT = 0.4
NEW_STARTS_AT = 0.6


def turn_tail_s(fade_s: float) -> float:
    """Go to go, a turn of n loops is n loops plus this: the piece starts NEW_STARTS_AT into its own go, and the next
    go comes OLD_GONE_AT before its last loop ends, so it is gone just as that loop ends."""
    return (NEW_STARTS_AT - OLD_GONE_AT) * fade_s


class Scheduler:
    def __init__(self, c: Conductor) -> None:
        self.c = c
        self.playing: str | None = None
        self.cued: str | None = None
        self.reading = False
        self._last = c.clock.now()
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._cue_pending: str | None = None
        self._cue_task: asyncio.Task | None = None
        self._generation = 0  # bumped by KILL
        self._overlay_due = False
        self._feeds_due = False
        # How far into the turn on the wall (its clock) a new piece first stood waiting behind it; None: none waits.
        # Memory only: after a restart it counts from the restart, a few seconds later at most.
        self._contested_at: float | None = None
        self.overlay_error: str | None = None  # the engine refused the last overlay.set

    # -- what the engine tells us -----------------------------------------------------------------------------------
    async def engine_opened(self, feed: dict | None) -> None:
        if feed:
            self.playing, self.cued, self.reading = feed["playing"], feed["cued"], feed["reading"]
        self._overlay_due = self._feeds_due = True
        self.c.events.emit("engine_up", playing=self.playing, feeds=feed is not None)
        self._wake.set()

    def engine_feeds(self, feed: dict) -> None:
        reading_changed = feed["reading"] != self.reading
        self.playing, self.cued, self.reading = feed["playing"], feed["cued"], feed["reading"]
        if reading_changed:
            self.c.events.emit("reading", reading=self.reading)
        self._wake.set()

    def engine_closed(self) -> None:
        self.reading = False
        self.playing = self.cued = None
        self.c.events.emit("engine_down")

    # -- the store's view -------------------------------------------------------------------------------------------
    @property
    def armed(self) -> bool:
        return bool(self.c.store.get("armed", False))

    @property
    def started(self) -> bool:
        return bool(self.c.store.get("started", False))

    @property
    def hold(self) -> bool:
        return bool(self.c.store.get("hold", False))

    @property
    def elapsed(self) -> float:
        return float(self.c.store.get("turn_elapsed", 0.0))

    def on_wall(self) -> str | None:
        turn = self.c.store.open_turn()
        return turn["piece"] if turn else None

    def pieces(self) -> list[wall.Piece]:
        return [wall.Piece(idea=p["idea"], state=p["state"], started_seq=p["started_seq"], turn_s=p["turn_s"],
                           replays=p["replays"], last_played_at=p["last_played_at"],
                           deprioritized=p["deprioritized"], removed=p["removed"],
                           first_played_at=p["first_played_at"])
                for p in self.c.store.wall_pieces()]

    def play_next(self) -> list[str]:
        return list(self.c.store.get("play_next", []))

    def next_id(self) -> str | None:
        return wall.next_piece(self.pieces(), self.on_wall(), self.play_next(), now=self.c.clock.now(),
                               fresh=self.c.settings.current().fresh)

    def new_waiting(self) -> bool:
        """A new piece is ready and hasn't been on the wall: someone is probably standing there for it."""
        return bool(wall.unplayed_order(self.pieces()))

    def turn_len(self, idea: str | None) -> float:
        """A piece's normal turn; for the piece on the wall, this turn's: a new piece lingers while nothing else
        new waits, and a turn with a new piece waiting behind it ends early, at a loop's end."""
        s = self.c.settings.current()
        piece = self.c.store.piece(idea) if idea else None
        if piece is None:
            return wall.turn_length(None, s.turn_s, s.turn_range_s)

        def length(stretch: float = 1.0) -> float:
            return wall.turn_length(piece["turn_s"], s.turn_s, s.turn_range_s, piece["operator_turn_s"],
                                    loop_s=piece["loop_s"], operator_loops=piece["operator_loops"],
                                    tail_s=turn_tail_s(s.fade_s), stretch=stretch)

        normal = length()
        turn = self.c.store.open_turn()
        if not turn or turn["piece"] != idea:
            return normal
        tail = turn_tail_s(s.fade_s) if piece["loop_s"] else 0.0
        if turn["kind"] == "new":
            full = length(s.fresh.linger_x)
            if self._contested_at is None or full <= normal:
                return full
            # Lingering, and another new piece landed: back to a normal turn, or the next loop end past it.
            return wall.contested_length(full, normal, self._contested_at, s.cue_lead_s, loop_s=piece["loop_s"],
                                         tail_s=tail)
        if self._contested_at is None or s.fresh.cut_in_s <= 0:
            return normal
        return wall.contested_length(normal, s.fresh.cut_in_s, self._contested_at, s.cue_lead_s,
                                     loop_s=piece["loop_s"], tail_s=tail)

    def turn_note(self) -> str | None:
        """Why the turn on the wall isn't its normal length, for the Console: "linger" or "cut"."""
        on = self.on_wall()
        if not on:
            return None
        piece = self.c.store.piece(on)
        if piece is None:
            return None
        now_len = self.turn_len(on)
        s = self.c.settings.current()
        normal = wall.turn_length(piece["turn_s"], s.turn_s, s.turn_range_s, piece["operator_turn_s"],
                                  loop_s=piece["loop_s"], operator_loops=piece["operator_loops"],
                                  tail_s=turn_tail_s(s.fade_s))
        return "linger" if now_len > normal + 1e-6 else "cut" if now_len < normal - 1e-6 else None

    def time_left(self) -> float | None:
        on = self.on_wall()
        return max(0.0, self.turn_len(on) - self.elapsed) if on else None

    def first_piece_ready(self) -> bool:
        return not self.started and self.next_id() is not None

    # -- the loop ---------------------------------------------------------------------------------------------------
    async def run(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), self.c.clock.real(1.0))
            except TimeoutError:
                pass
            self._wake.clear()
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001 - one bad tick must not stop the wall
                log.exception("scheduler tick failed")
                self.c.events.emit("scheduler_error", error=repr(exc))

    async def tick(self) -> None:
        async with self._lock:
            now = self.c.clock.now()
            dt, self._last = now - self._last, now
            engine = self.c.engine
            if not engine.connected:
                return
            if self._overlay_due:
                await self._send_overlay()
            # A different show open: its engine has its own feeds and the wrong regions. Nothing goes out until the
            # right one returns, and that boots a new engine, so a reconnect brings the piece back.
            if not engine.feeds_ok or self.c.show_ok is False:
                return
            if self._feeds_due:
                await self._resync()
            on = self.on_wall()
            armed, hold = self.armed, self.hold
            elapsed = self.elapsed
            if on:
                advanced = wall.advance(elapsed, dt, armed=armed, hold=hold, reading=self.reading)
                if advanced != elapsed:
                    self.c.store.set("turn_elapsed", advanced)
                    elapsed = advanced
            if not (on and self.new_waiting()):
                self._contested_at = None
            elif self._contested_at is None:
                self._contested_at = elapsed
                self.c.events.emit("new_waiting", on_wall=on, at_s=round(elapsed, 1))
            decision = wall.decide(wall.WallState(
                armed=armed, started=self.started, hold=hold, reading=self.reading, on_wall=on, elapsed_s=elapsed,
                turn_s=self.turn_len(on), cue_lead_s=self.c.settings.current().cue_lead_s, next_id=self.next_id(),
                cued=self.cued, cue_pending=self._cue_pending))
            if isinstance(decision, wall.Cue):
                self._cue_pending = decision.id
                self._cue_task = asyncio.create_task(self._cue_in_background(decision.id))
            elif isinstance(decision, wall.Go):
                await self._go(decision.id, "next")

    # -- cue --------------------------------------------------------------------------------------------------------
    async def _cue_in_background(self, id: str) -> None:
        try:
            await self._cue(id)
        finally:
            self._wake.set()

    async def _cue(self, id: str) -> bool:
        """Cue one piece. A warning or an error from the engine skips the piece and tells its owner; an engine that
        isn't there says nothing about the piece, so it stays and is cued again later."""
        self._cue_pending = id
        piece = self.c.store.piece(id)
        try:
            reply = await self.c.engine.feed_cue(id, piece["dir"], piece["draft"]["layers"])
        except EngineDown as exc:
            self.c.events.emit("cue_deferred", id=id, why=str(exc))
            return False
        except EngineError as exc:
            self._cue_failed(id, str(exc))
            return False
        finally:
            self._cue_pending = None
        warnings = reply.get("warnings") or []
        if warnings or reply.get("ok") is False:
            self._cue_failed(id, "; ".join(map(str, warnings)) or "cue refused")
            return False
        self.cued = id
        self.c.events.emit("cue", id=id)
        return True

    def _cue_failed(self, id: str, why: str) -> None:
        store = self.c.store
        self.c.events.emit("cue_failed", id=id, why=why)
        store.flag_piece(id, removed=True)
        self._drop_play_next(id)
        if self.on_wall() == id:
            store.end_turn(self.c.clock.now(), "skip")
            store.set("turn_elapsed", 0.0)
        idea = store.idea(id)
        if idea and idea["state"] == "ready":
            store.transition(id, "failed", note="Your piece couldn't be loaded on the wall, sorry.", error=why)

    def _drop_play_next(self, id: str) -> None:
        picks = self.play_next()
        if id in picks:
            self.c.store.set("play_next", [i for i in picks if i != id])

    # -- go ---------------------------------------------------------------------------------------------------------
    async def _go(self, id: str, ended_by: str) -> bool:
        generation = self._generation
        fade_s = self.c.settings.current().fade_s
        try:
            await self.c.engine.feed_go(id, fade_s, quantize="now", mode=TURN_FADE)
        except EngineDown as exc:
            self.c.events.emit("go_deferred", id=id, why=str(exc))
            return False
        except EngineError as exc:
            # The engine's cue is not what we thought: cue again, the piece on the wall keeps looping.
            self.c.events.emit("go_refused", id=id, why=str(exc))
            self.cued = None
            return False
        if generation != self._generation:
            return False
        store = self.c.store
        now = self.c.clock.now()
        kind = store.begin_turn(id, now, ended_by)
        store.set("turn_elapsed", 0.0)
        self._contested_at = None
        self._last = now
        self._drop_play_next(id)
        self.playing, self.cued = id, None
        self.c.events.emit("go", id=id, turn=kind, ended_by=ended_by)
        return True

    # -- reconnect --------------------------------------------------------------------------------------------------
    async def _send_overlay(self) -> None:
        overlay = self.c.overlay_message()
        try:
            await self.c.engine.overlay_set(**overlay)
            self._overlay_due = False
            self.overlay_error = None
            self.c.events.emit("overlay", on=overlay["on"])
        except EngineDown:
            pass
        except EngineError as exc:
            self._overlay_due = False
            self.overlay_error = str(exc)
            self.c.events.emit("overlay_refused", why=str(exc))

    async def overlay_changed(self) -> None:
        """A Console change: send now, or on the next connect if the engine is away."""
        self._overlay_due = True
        if self.c.engine.connected:
            await self._send_overlay()

    async def _resync(self) -> None:
        """Bring the engine back to what the store says. An engine that kept running needs nothing: holding the
        last piece is its failure mode. One that restarted has empty feeds, so the piece goes back on the wall
        and its turn clock carries on where it was."""
        on, started = self.on_wall(), self.started
        try:
            if started and on and self.playing != on:
                if await self._cue(on):
                    await self.c.engine.feed_go(on, self.c.settings.current().fade_s, quantize="now", mode=TURN_FADE)
                    self.playing, self.cued = on, None
                    self.c.events.emit("resent", id=on)
                elif not self.c.engine.connected:
                    return
            elif not started and self.playing:
                # A KILL the engine never heard (the socket dropped under it).
                await self.c.engine.feed_go(None, 0, quantize="now")
            self._feeds_due = False
        except EngineDown:
            pass
        except EngineError as exc:
            self.c.events.emit("resync_refused", why=str(exc))
            self._feeds_due = False

    # -- operator moves ---------------------------------------------------------------------------------------------
    async def start(self) -> dict:
        async with self._lock:
            if not self.armed:
                return {"ok": False, "error": "not armed"}
            if self.started:
                return {"ok": False, "error": "already started"}
            target = self.next_id()
            if target is None:
                return {"ok": False, "error": "no piece is ready"}
            if not await self._ensure_cued(target):
                return {"ok": False, "error": f"couldn't cue {target}"}
            if not await self._go(target, "next"):
                return {"ok": False, "error": f"the engine didn't take {target}"}
            self.c.store.set("started", True)
            return {"ok": True, "id": target}

    async def skip(self) -> dict:
        """The operator's own move, so it works with auto-play (`armed`) off too: auto-play only says whether turns
        change by themselves."""
        async with self._lock:
            if not self.started:
                return {"ok": False, "error": "not started"}
            on, target = self.on_wall(), self.next_id()
            if target is None or target == on:
                return {"ok": False, "error": "nothing different to play"}
            if not await self._ensure_cued(target):
                return {"ok": False, "error": f"couldn't cue {target}"}
            if not await self._go(target, "skip"):
                return {"ok": False, "error": f"the engine didn't take {target}"}
            return {"ok": True, "id": target}

    async def _ensure_cued(self, id: str) -> bool:
        if self._cue_task and not self._cue_task.done():
            await asyncio.wait({self._cue_task})
        return self.cued == id or await self._cue(id)

    async def kill(self) -> dict:
        """The wall goes dark now and only comes back through a new arm + Start. State first: it holds even if the
        engine is away, and a reconnect then repeats the clear."""
        self._generation += 1
        store = self.c.store
        store.end_turn(self.c.clock.now(), "kill")
        store.set("armed", False)
        store.set("started", False)
        store.set("hold", False)
        store.set("turn_elapsed", 0.0)
        self.cued = None
        self.c.events.emit("kill")
        try:
            await self.c.engine.feed_go(None, 0, quantize="now")
        except (EngineDown, EngineError) as exc:
            self._feeds_due = True
            return {"ok": True, "engine": f"not delivered yet: {exc}"}
        self.playing = None
        return {"ok": True}
