"""Starts Makers: applies `fairness`, `makers`, `horizon`, budgets and the pause states (D5a, D10).

**The Maker seam.** A Maker is anything with `async def run(job: MakerJob) -> MakerResult`. `maker.py` (real
`claude -p`) and `simulate.FakeMaker` are interchangeable. While running it reports through `MakerHost` methods on the
Conductor (`run_pid`, `run_init`, `status`, `submit_piece`, `note_rate_limit`, `alert`).

- Stopping a run is `task.cancel()`: the real Maker catches `CancelledError`, does SIGINT then SIGTERM, and re-raises.
- `max_maker_min` is enforced here, so every Maker gets it.
- **Submitted is success, whatever the rest says:** an idea that reached `ready` during the run stays there however
  the run ends.

**One restart path.** A `making` row with no live run gets a fresh one: a retry after a Maker failure and the recovery
after a Conductor restart are the same code; only the failure charges an attempt.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import signal
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from . import archive, fairness, notes
from .clock import log
from .hub import HubDown
from .settings import DEFAULT_RENDERS

if TYPE_CHECKING:
    from .conductor import Conductor
    from .surface import SurfaceKit

MAX_ATTEMPTS = 2
INFRA_BACKOFF_S = 60.0  # when a usage limit came with no resetsAt

SUBMITTED = "submitted"
MAKER_FAILURE = "maker_failure"
INFRASTRUCTURE = "infrastructure"
STOPPED = "stopped"  # withdrawn, removed, over budget: the idea has already moved on


@dataclass(frozen=True)
class MakerJob:
    """Everything one run needs. The Maker composes its own prompt and `mcp.json` from this."""

    run_id: int
    idea: dict  # the `ideas` row: id, nickname, prompt, inbox (re-encoded image paths) ...
    attempt: int
    token: str
    mcp_url: str  # http://127.0.0.1:8790/mcp/<token>
    piece_dir: Path  # `dest=` on every render
    run_dir: Path  # empty cwd
    log_path: Path  # runs/<idea>.jsonl
    surface: SurfaceKit
    tools: list[str]  # this run's allowed hub tools, bare names
    unavailable: dict[str, str]  # tool -> why, for the first prompt's UNAVAILABLE line
    model: str
    piece_usd: float
    max_maker_min: float
    turn_s: float
    turn_range_s: tuple[float, float]
    audio: str = "none"  # the first prompt's `AUDIO:` line: live | none
    effort: str | None = None  # `claude --effort`; None: the CLI's default
    renders: dict = field(default_factory=lambda: dict(DEFAULT_RENDERS))  # the LIMITS line's render counts
    drawings: dict | None = None  # image name -> its squared sheet (`sync.square_drawings`); None: not a drawings gig


@dataclass
class MakerResult:
    outcome: str  # SUBMITTED | MAKER_FAILURE | INFRASTRUCTURE
    error: str | None = None
    claude_usd: float | None = None
    turns: int | None = None
    resets_at: float | None = None  # INFRASTRUCTURE: when the usage limit lifts
    pause: str | None = None  # not logged in, bad `system/init`: stop the Dispatcher, turn the Console red
    extra: dict[str, Any] = field(default_factory=dict)


class Maker(Protocol):
    async def run(self, job: MakerJob) -> MakerResult: ...


class Dispatcher:
    def __init__(self, c: Conductor, maker: Maker) -> None:
        self.c = c
        self.maker = maker
        self._tasks: dict[str, asyncio.Task] = {}
        self._runs: dict[str, int] = {}  # idea -> its open run
        self._stopping: dict[str, str] = {}  # idea -> how its cancelled run should be booked
        self._orphans: dict[str, int] = {}  # idea -> pid of a run that outlived the last Conductor
        self.blocked: str | None = None

    # -- the loop ---------------------------------------------------------------------------------------------------
    async def run(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001 - keep dispatching
                log.exception("dispatcher tick failed")
                self.c.events.emit("dispatcher_error", error=repr(exc))
            await self.c.clock.sleep(1.0)

    async def tick(self) -> None:
        now = self.c.clock.now()
        self._reap(now)
        self._enforce_time_limit(now)
        self._watch_orphans(now)
        self.blocked = self.blocked_reason(now)
        if self.blocked:
            return
        store = self.c.store
        s = self.c.settings.current()
        for idea in store.ideas(("making",)):
            if not self.has_run(idea["id"]):
                await self._launch(idea)
        while True:
            making = len(store.ideas(("making",)))
            ahead = making + len(store.ideas(("ready",)))
            if making >= s.makers or ahead >= s.horizon:
                return
            order = self.fair_order(ready_only=True)
            if not order:
                return
            store.lock_place(order[0])
            store.transition(order[0], "making", note=notes.MAKING)
            self._drop_play_next(order[0])
            await self._launch(store.idea(order[0]))

    def blocked_reason(self, now: float) -> str | None:
        """Why no Maker may start now, or None. Reported to the Console as is."""
        store = self.c.store
        if paused := store.get("dispatcher_paused"):
            return f"paused: {paused}"
        if self.c.gig_state() == "closed":
            return "the gig is closed"
        if not self.c.hub_ok:
            return "waiting for the hub"
        if self.c.show_ok is False:
            if self.c.follows():
                return "the app has no show open"
            return f"the app has another show open (gig show: {self.c.settings.current().show})"
        if self.c.kit is None:
            return "no surface kit: the show has no pack yet"
        if now < float(store.get("infra_until", 0.0)):
            return "Claude is unavailable or at its usage limit; ideas keep their place"
        limit = float(self.c.settings.current().budget["gig_usd"])
        if store.gig_usd() >= limit:
            return "the night's budget is spent: last call"
        return None

    def fair_order(self, ready_only: bool = False) -> list[str]:
        """Waiting ideas in start order. `ready_only` leaves out ideas whose images aren't downloaded yet."""
        store = self.c.store
        waiting = [i for i in store.ideas(("waiting",)) if not ready_only or i["inbox"] is not None]
        candidates = [fairness.Candidate(i["id"], i["device"], i["created_at"], i["started_seq"]) for i in waiting]
        return fairness.start_order(candidates, store.started_counts(), store.get("play_next", []))

    def _drop_play_next(self, idea: str) -> None:
        picks = self.c.store.get("play_next", [])
        if idea in picks:
            self.c.store.set("play_next", [i for i in picks if i != idea])

    # -- starting ---------------------------------------------------------------------------------------------------
    async def _launch(self, idea: dict) -> None:
        store, paths = self.c.store, self.c.paths
        s = self.c.settings.current()
        piece_dir = paths.piece(idea["id"])
        piece_dir.mkdir(parents=True, exist_ok=True)
        store.ensure_piece(idea["id"], str(piece_dir))
        tools, unavailable = await self._tools_for_run(s.tools)
        token = secrets.token_urlsafe(24)
        run_id = store.start_run(idea["id"], idea["attempts"] + 1, token, self.c.clock.now())
        run_dir = paths.run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        job = MakerJob(
            run_id=run_id, idea=idea, attempt=idea["attempts"] + 1, token=token,
            mcp_url=f"{self.c.mcp_base}/{token}", piece_dir=piece_dir, run_dir=run_dir,
            log_path=paths.run_log(idea["id"]), surface=self.c.kit, tools=tools, unavailable=unavailable,
            model=s.model, piece_usd=float(s.budget["piece_usd"]), max_maker_min=s.max_maker_min, turn_s=s.turn_s,
            turn_range_s=s.turn_range_s, audio=self.c.audio_field(), effort=s.effort,
            renders=s.renders, drawings=_sheets(paths.inbox(idea["id"])))
        self._runs[idea["id"]] = run_id
        self._tasks[idea["id"]] = asyncio.create_task(self.maker.run(job), name=f"maker-{idea['id']}")
        self.c.events.emit("maker_start", id=idea["id"], run=run_id, attempt=job.attempt,
                           seq=store.idea(idea["id"])["started_seq"])

    async def _tools_for_run(self, tools: list[str]) -> tuple[list[str], dict[str, str]]:
        """A dead desktop doesn't fail, it waits: leave `texture_flow` out while the home GPU is off (D6)."""
        if "texture_flow" not in tools:
            return list(tools), {}
        try:
            up = await self.c.hub.local_textureflow_up()
        except HubDown:
            up = False
        if up:
            return list(tools), {}
        return [t for t in tools if t != "texture_flow"], {"texture_flow": "home GPU is off"}

    # -- ending -----------------------------------------------------------------------------------------------------
    def _reap(self, now: float) -> None:
        for idea, task in list(self._tasks.items()):
            if task.done():
                del self._tasks[idea]
                self._settle(idea, self._result_of(idea, task), now)

    def _result_of(self, idea: str, task: asyncio.Task) -> MakerResult:
        stopping = self._stopping.pop(idea, None)
        if task.cancelled():
            return MakerResult(stopping or STOPPED)
        if (exc := task.exception()) is not None:
            log.error("maker for %s crashed: %r", idea, exc)
            return MakerResult(MAKER_FAILURE, error=repr(exc))
        result = task.result()
        if stopping:  # the Maker caught the cancel and reported back
            result.outcome = stopping
        return result

    def _settle(self, idea_id: str, result: MakerResult, now: float) -> None:
        store = self.c.store
        run_id = self._runs.pop(idea_id, None)
        idea = store.idea(idea_id)
        submitted = idea["state"] in ("ready", "on_wall", "played")
        outcome = SUBMITTED if submitted else result.outcome
        if run_id is not None:
            store.end_run(run_id, outcome, now, result.claude_usd, result.turns)
        self.c.events.emit("maker_end", id=idea_id, outcome=outcome, error=result.error)
        self.c.spawn(archive.archive(self.c, idea_id))  # a no-op until the idea is settled (archive.SKIP_STATES)
        if result.pause:
            self.pause(result.pause)
        if submitted or idea["state"] != "making":
            return
        self._cancel_jobs_soon(idea_id)
        if outcome == INFRASTRUCTURE:
            # The idea waits with its place; no attempt charged.
            until = max(float(store.get("infra_until", 0.0)), result.resets_at or now + INFRA_BACKOFF_S)
            store.set("infra_until", until)
            store.transition(idea_id, "waiting", note=notes.AGENT_AWAY)
            return
        attempts = store.charge_attempt(idea_id)
        if attempts >= MAX_ATTEMPTS:
            store.transition(idea_id, "failed", note=notes.FAILED,
                             error=result.error)
        # else: still `making` with no run, so the next tick starts a fresh one in the same piece folder.

    def stop(self, idea: str, outcome: str = STOPPED) -> bool:
        """Stop a run; booked as `outcome` when it ends. Returns whether there was one."""
        task = self._tasks.get(idea)
        if task is None or task.done():
            return False
        self._stopping[idea] = outcome
        task.cancel()
        return True

    def _enforce_time_limit(self, now: float) -> None:
        limit = self.c.settings.current().max_maker_min * 60
        for idea in list(self._tasks):
            run_id = self._runs.get(idea)
            started = next((r["started"] for r in self.c.store.open_runs(idea) if r["id"] == run_id), now)
            if now - started > limit and idea not in self._stopping:
                self.c.events.emit("maker_timeout", id=idea)
                self.stop(idea, MAKER_FAILURE)

    async def over_budget(self, idea: str, spent: float, limit: float) -> None:
        self.c.events.emit("over_budget", id=idea, usd=round(spent, 2), limit=limit)
        self.c.store.transition(idea, "failed", note=notes.TOO_EXPENSIVE,
                                error=f"${spent:.2f} is over the ${limit:.2f} limit per piece")
        self.stop(idea)
        await self.c.ledger.cancel_jobs(idea)

    def pause(self, reason: str) -> None:
        self.c.store.set("dispatcher_paused", reason)
        self.c.events.emit("dispatcher_paused", reason=reason)

    def _cancel_jobs_soon(self, idea: str) -> None:
        self.c.spawn(self.c.ledger.cancel_jobs(idea))

    # -- restart ----------------------------------------------------------------------------------------------------
    async def reconcile(self) -> None:
        """After a Conductor restart: runs the last process left open. A dead one is closed without charging an
        attempt, and its jobs are cancelled; the next tick starts it fresh. A `claude -p` still alive can still hand
        in (its token and the draft are in the store), so it finishes first; the time limit still applies."""
        store = self.c.store
        for run in store.open_runs():
            idea = store.idea(run["idea"])
            if idea["state"] == "making" and _alive(run["pid"]):
                self._orphans[run["idea"]] = run["pid"]
                self._runs[run["idea"]] = run["id"]
                continue
            store.end_run(run["id"], "restart", self.c.clock.now())
            if idea["state"] == "making":
                self.c.events.emit("maker_restart", id=run["idea"])
                await self.c.ledger.cancel_jobs(run["idea"])

    def _watch_orphans(self, now: float) -> None:
        limit = self.c.settings.current().max_maker_min * 60
        store = self.c.store
        for idea, pid in list(self._orphans.items()):
            run_id = self._runs[idea]
            started = next((r["started"] for r in store.open_runs(idea) if r["id"] == run_id), now)
            if not _alive(pid):
                del self._orphans[idea]
                del self._runs[idea]
                state = store.idea(idea)["state"]
                store.end_run(run_id, SUBMITTED if state in ("ready", "on_wall", "played") else "restart", now)
                if state == "making":
                    self._cancel_jobs_soon(idea)
            elif now - started > limit:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass

    def has_run(self, idea: str) -> bool:
        return idea in self._tasks or idea in self._orphans

    def running_tasks(self) -> list[asyncio.Task]:
        return list(self._tasks.values())

    def making(self) -> list[dict]:
        """The Console's "being made" column."""
        out = []
        now = self.c.clock.now()
        for idea in self.c.store.ideas(("making",)):
            runs = self.c.store.open_runs(idea["id"])
            out.append({"id": idea["id"], "nickname": idea["nickname"], "note": idea["note"],
                        "seq": idea["started_seq"], "attempts": idea["attempts"],
                        "running_s": now - runs[-1]["started"] if runs else None,
                        "usd": self.c.store.idea_usd(idea["id"]), "log": str(self.c.paths.run_log(idea["id"]))})
        return out


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _sheets(inbox: Path) -> dict | None:
    """What squaring the idea's photos gave, when the gig squares drawings."""
    index = inbox / "sheets.json"
    try:
        return json.loads(index.read_text()) if index.is_file() else None
    except (OSError, ValueError):
        return None
