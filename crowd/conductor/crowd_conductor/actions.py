"""The Console's verbs (D9) as plain functions. `POST /api/action/<verb>` is a thin wrapper over `Actions.dispatch`,
which is also how tests and `simulate` drive them. Each returns `{ok, ...}`; a refused action says why in `error`."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from . import wall
from .dispatcher import MAKER_FAILURE
from .engine import FEED, EngineDown, EngineError

if TYPE_CHECKING:
    from .conductor import Conductor

GIG_STATES = ("before", "open", "paused", "closed")  # twin: GIG_STATES in crowd/web/src/lib/contract.ts
# A gig's state until the operator opens it: phones can look but not send. Twin: the `state` column's default in
# crowd/web/src/db/schema.ts, which sets it for a gig the web creates.
GIG_START = "before"
READER_ID = "feed_crowd"
_BEFORE_WALL = ("waiting", "making", "ready")
_MADE = ("ready", "on_wall", "played")  # what the Console's piece library lists
TURN_LIMITS_S = (5.0, 3600.0)  # an operator's turn length for one piece


def reader_layer() -> dict:
    return {"id": READER_ID, "select": {"all": True, "merge": True}, "effect": "videoClip",
            "params": {"image": {"feed": FEED}}}


def scene_has_reader(scene: dict) -> bool:
    """A reader holds the feed itself, or on stage 0 of a chain (D7)."""
    def reads(params: Any) -> bool:
        image = params.get("image") if isinstance(params, dict) else None
        return isinstance(image, dict) and image.get("feed") == FEED

    for layer in scene.get("layers") or []:
        if reads(layer.get("params")) or any(reads(st.get("params")) for st in layer.get("stages") or []):
            return True
    return False


class Refused(Exception):
    pass


class Actions:
    def __init__(self, c: Conductor) -> None:
        self.c = c
        self.verbs: dict[str, Callable[..., Awaitable[dict]]] = {
            "arm": self.arm, "disarm": self.disarm, "start": self.start, "hold": self.hold, "skip": self.skip,
            "kill": self.kill, "play_next": self.play_next, "remove": self.remove, "deprioritize": self.deprioritize,
            "ban": self.ban, "stop_run": self.stop_run, "add_reader": self.add_reader, "set": self.set,
            "overlay": self.overlay, "gig_state": self.gig_state, "preflight": self.preflight, "resume": self.resume,
            "refresh_surface": self.refresh_surface, "set_active": self.set_active, "set_turn": self.set_turn, "set_loops": self.set_loops,
        }

    async def dispatch(self, verb: str, params: dict | None = None) -> dict:
        fn = self.verbs.get(verb)
        if fn is None:
            return {"ok": False, "error": f"no verb {verb!r}"}
        try:
            return await fn(**(params or {}))
        except Refused as exc:
            return {"ok": False, "error": str(exc)}
        except (TypeError, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

    def _idea(self, id: str) -> dict:
        idea = self.c.store.idea(id)
        if idea is None:
            raise Refused(f"no idea {id!r}")
        return idea

    # -- the wall ---------------------------------------------------------------------------------------------------
    async def arm(self, override: bool = False) -> dict:
        checks = await self.c.run_preflight()
        failed = [check for check in checks if not check["ok"]]
        if failed and not override:
            return {"ok": False, "error": "preflight failed", "checks": checks}
        self.c.store.set("armed", True)
        self.c.events.emit("arm", override=bool(failed))
        return {"ok": True, "checks": checks}

    async def disarm(self) -> dict:
        self.c.store.set("armed", False)
        self.c.events.emit("disarm")
        return {"ok": True}

    async def start(self) -> dict:
        result = await self.c.scheduler.start()
        if result.get("ok"):
            self.c.store.delete("killed_at")
        return result

    async def hold(self, on: bool | None = None) -> dict:
        value = (not self.c.scheduler.hold) if on is None else bool(on)
        self.c.store.set("hold", value)
        self.c.events.emit("hold", on=value)
        return {"ok": True, "hold": value}

    async def skip(self) -> dict:
        return await self.c.scheduler.skip()

    async def kill(self) -> dict:
        self.c.store.set("killed_at", self.c.clock.now())
        return await self.c.scheduler.kill()

    # -- the queue --------------------------------------------------------------------------------------------------
    async def play_next(self, idea: str) -> dict:
        row = self._idea(idea)
        if row["state"] not in ("waiting", "ready", "played"):
            raise Refused(f"{idea} is {row['state']}")
        piece = self.c.store.piece(idea)
        if piece and piece["removed"]:
            raise Refused(f"{idea} is disabled")
        picks = [i for i in self.c.store.get("play_next", []) if i != idea]
        self.c.store.set("play_next", [idea, *picks])
        return {"ok": True}

    async def remove(self, idea: str) -> dict:
        """Before the wall: stops its run, cancels its jobs, tells the person. After: out of the replay list."""
        row = self._idea(idea)
        store = self.c.store
        if row["state"] in _BEFORE_WALL:
            store.transition(idea, "failed", note="This idea was removed.")
            self.c.dispatcher.stop(idea)
            await self.c.ledger.cancel_jobs(idea)
        elif row["state"] not in ("on_wall", "played"):
            raise Refused(f"{idea} is {row['state']}")
        if store.piece(idea):
            store.flag_piece(idea, removed=True)
        store.set("play_next", [i for i in store.get("play_next", []) if i != idea])
        self.c.events.emit("remove", id=idea)
        return {"ok": True}

    async def deprioritize(self, idea: str, on: bool = True) -> dict:
        row = self._idea(idea)
        if row["state"] not in ("on_wall", "played"):
            raise Refused("the replay list only holds pieces already shown")
        self.c.store.flag_piece(idea, deprioritized=bool(on))
        return {"ok": True}

    # -- the piece library ------------------------------------------------------------------------------------------
    def _made(self, idea: str) -> dict:
        row = self._idea(idea)
        piece = self.c.store.piece(idea)
        if row["state"] not in _MADE or not piece or piece["submitted_at"] is None:
            raise Refused(f"{idea} isn't a finished piece")
        return piece

    async def set_active(self, idea: str, on: bool) -> dict:
        """The library's switch. Off: never picked for a turn or a replay, with the idea's state and the person's phone
        untouched, so it can come back. Off on the wall: the piece plays out its turn (or Skip), then never again."""
        self._made(idea)
        store = self.c.store
        store.flag_piece(idea, removed=not on)
        if not on:
            store.set("play_next", [i for i in store.get("play_next", []) if i != idea])
        self.c.events.emit("active", id=idea, on=bool(on))
        return {"ok": True, "active": bool(on)}

    async def set_turn(self, idea: str, seconds: float | str | None = None) -> dict:
        """The library's per-piece time on the wall, beating the piece's own hint. Empty or None: the normal rule.
        Applies to the turn on the wall at once."""
        self._made(idea)
        value = None if seconds is None or (isinstance(seconds, str) and not seconds.strip()) else float(seconds)
        lo, hi = TURN_LIMITS_S
        if value is not None and not lo <= value <= hi:
            raise Refused(f"a piece's time must be {lo:g} to {hi:g} s")
        self.c.store.set_operator_turn(idea, value)
        self.c.events.emit("turn_set", id=idea, seconds=value)
        return {"ok": True, "seconds": value}

    async def set_loops(self, idea: str, loops: int | str | None = None) -> dict:
        """The library's per-piece count of whole loops, for a piece with a clip. Empty or None: the normal rule (the
        count nearest the target). Replaces any seconds set on it before turns came in loops."""
        piece = self._made(idea)
        if not piece["loop_s"]:
            raise Refused(f"{idea} has no clip loop: set its seconds")
        value = None if loops is None or (isinstance(loops, str) and not loops.strip()) else int(float(loops))
        if value is not None and not 1 <= value <= wall.MAX_LOOPS:
            raise Refused(f"a piece plays 1 to {wall.MAX_LOOPS} loops")
        self.c.store.set_operator_loops(idea, value)
        self.c.store.set_operator_turn(idea, None)
        self.c.events.emit("loops_set", id=idea, loops=value)
        return {"ok": True, "loops": value}

    async def ban(self, device: str) -> dict:
        """Pushed to the cloud on the next sync; that device's waiting ideas are removed."""
        store = self.c.store
        banned = store.get("banned", [])
        if device not in banned:
            store.set("banned", [*banned, device])
            store.set("pending_banned", True)
        removed = [i["id"] for i in store.ideas(("waiting",)) if i["device"] == device]
        for idea in removed:
            await self.remove(idea)
        self.c.events.emit("ban", device=device, removed=removed)
        return {"ok": True, "removed": removed}

    async def stop_run(self, idea: str) -> dict:
        """Stops a Maker; counts as a Maker failure, so the first stop gets a fresh run."""
        if not self.c.dispatcher.stop(idea, MAKER_FAILURE):
            raise Refused(f"{idea} has no run going")
        return {"ok": True}

    async def resume(self) -> dict:
        """Clears a Dispatcher pause (not logged in, a bad `system/init`) once the operator fixed the cause, and the
        wait after a usage limit: that signal has never been seen for real, so the operator can overrule it. Under a
        real limit the next run hits it again and sets the wait anew; its idea keeps its place, no attempt charged."""
        self.c.store.delete("dispatcher_paused")
        self.c.store.delete("infra_until")
        self.c.alerts.pop("maker", None)
        self.c.events.emit("dispatcher_resumed")
        return {"ok": True}

    # -- the draft --------------------------------------------------------------------------------------------------
    async def add_reader(self) -> dict:
        """`scene.getState` + `scene.load {base_rev}` with the reader appended last. Appended, so positional mixer
        mappings don't shift. On a stale rev, re-read and retry once. TAKE stays in the app."""
        for attempt in (1, 2):
            try:
                state = await self.c.engine.call("scene.getState", {"leg": "design"})
            except (EngineDown, EngineError) as exc:
                raise Refused(f"engine: {exc}") from exc
            scene = json.loads(state["json"])
            if scene_has_reader(scene):
                return {"ok": True, "already": True}
            scene["layers"] = [*(scene.get("layers") or []), reader_layer()]
            try:
                await self.c.engine.call("scene.load", {"json": json.dumps(scene), "base_rev": state["rev"]},
                                         timeout=30.0)
                self.c.events.emit("reader_added")
                return {"ok": True}
            except EngineError as exc:
                if attempt == 2 or "re-read" not in str(exc):
                    raise Refused(f"engine: {exc}") from exc
            except EngineDown as exc:
                raise Refused(f"engine: {exc}") from exc
        raise Refused("the draft kept moving")

    # -- settings ---------------------------------------------------------------------------------------------------
    async def set(self, key: str, value: Any) -> dict:
        return {"ok": True, "key": key, "value": self.c.settings.set(key, value)}

    async def overlay(self, **fields: Any) -> dict:
        """`on`, `x`, `y`, `size`, `opacity`, kept in `kv` and re-sent on every engine connect. Works before arming."""
        unknown = set(fields) - {"on", "x", "y", "size", "opacity"}
        if unknown:
            raise Refused(f"overlay doesn't take {', '.join(sorted(unknown))}")
        overlay = {**self.c.overlay_settings(), **fields}
        overlay["on"] = bool(overlay["on"])
        for key in ("x", "y", "size", "opacity"):
            value = float(overlay[key])
            if not 0 <= value <= 1 or (key == "size" and value == 0):
                raise Refused(f"{key} must be between 0 and 1")
            overlay[key] = value
        if overlay["on"] and not self.c.qr_url():
            raise Refused("no gig URL to encode: set CROWD_WEB_URL")
        self.c.store.set("overlay", overlay)
        await self.c.scheduler.overlay_changed()
        return {"ok": True, "overlay": overlay}

    async def gig_state(self, state: str) -> dict:
        """Pushed to the cloud on the next sync. Closing marks ideas never made `expired` now."""
        if state not in GIG_STATES:
            raise Refused(f"state must be one of {', '.join(GIG_STATES)}")
        self.c.store.set("pending_gig_state", state)
        await self.c.adopt_gig_state(state)
        return {"ok": True, "state": state}

    async def preflight(self) -> dict:
        return {"ok": True, "checks": await self.c.run_preflight()}

    async def refresh_surface(self) -> dict:
        """Rebuild the kit from the pack after regions are redone: Makers and phones get the new names."""
        await self.c.build_surface()
        return {"ok": self.c.kit is not None, "regions": len(self.c.kit.regions) if self.c.kit else 0}
