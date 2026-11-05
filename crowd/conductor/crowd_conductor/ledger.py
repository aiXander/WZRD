"""The money (D5a, D9): long-polls the hub's jobs and books each one to an idea.

A job belongs to an idea when its `dest` is under that idea's piece folder. Real money is the hub's `est_usd`; running
jobs count with their pre-estimate. A piece over `piece_usd` has its run stopped and its jobs cancelled, and a job held
waiting for a dead desktop more than a minute is cancelled so the Maker gets an error and uses a shader (D6).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from .clock import log
from .hub import HubDown

if TYPE_CHECKING:
    from .conductor import Conductor

HELD_LIMIT_S = 60.0


class Ledger:
    def __init__(self, c: Conductor) -> None:
        self.c = c
        self.version: int | None = None
        self._held_since: dict[str, float] = {}

    def _idea_of(self, dest: str | None) -> str | None:
        if not dest:
            return None
        pieces = Path(os.path.realpath(self.c.paths.pieces))
        try:
            parts = Path(os.path.realpath(dest)).relative_to(pieces).parts
        except ValueError:
            return None
        return parts[0] if parts else None

    async def run(self) -> None:
        while True:
            try:
                await self.poll_once(wait=25.0)
            except HubDown:
                await self.c.clock.sleep(2.0)
            except Exception as exc:  # noqa: BLE001 - a dead Ledger would stop every budget for the night
                log.exception("ledger poll failed")
                self.c.events.emit("ledger_error", error=repr(exc))
                await self.c.clock.sleep(2.0)

    async def poll_once(self, wait: float = 0.0) -> None:
        reply = await self.c.hub.jobs(self.version if wait else None, wait=wait, since=self.c.night_started())
        self.version = reply.get("version")
        await self.ingest(reply.get("jobs") or [])

    async def ingest(self, jobs: list[dict]) -> None:
        store, now = self.c.store, self.c.clock.now()
        touched: set[str] = set()
        for job in jobs:
            idea = self._idea_of(job.get("dest"))
            if idea is None or store.idea(idea) is None:
                continue
            store.upsert_spend(job["job"], idea, job.get("tool"), float(job.get("est_usd") or 0.0), job.get("status"))
            touched.add(idea)
            await self._watch_held(job, now)
        limit = float(self.c.settings.current().budget["piece_usd"])
        for idea in touched:
            row = store.idea(idea)
            if row["state"] == "making" and store.idea_usd(idea) > limit:
                await self.c.dispatcher.over_budget(idea, store.idea_usd(idea), limit)

    async def _watch_held(self, job: dict, now: float) -> None:
        held = (job.get("progress") or {}).get("phase") == "waiting_backend" and job.get("status") in (
            "queued", "running")
        if not held:
            self._held_since.pop(job["job"], None)
            return
        since = self._held_since.setdefault(job["job"], now)
        if now - since > HELD_LIMIT_S:
            self._held_since.pop(job["job"], None)
            self.c.events.emit("job_held_cancelled", job=job["job"])
            await self._cancel(job["job"])

    async def cancel_jobs(self, idea: str) -> list[str]:
        """Stop every job of this piece. Reads the hub first so a just-started job isn't missed. Best-effort: a
        hub that's down can't be spending through us, and a restart cancels again."""
        try:
            await self.poll_once()
        except HubDown:
            pass
        jobs = self.c.store.active_jobs(idea)
        for job in jobs:
            await self._cancel(job)
        return jobs

    async def _cancel(self, job: str) -> None:
        try:
            await self.c.hub.cancel(job)
        except HubDown as exc:
            log.warning("couldn't cancel %s: %s", job, exc)

    def summary(self) -> dict:
        """Render money per piece, per tool and for the night: the hub's jobs. Claude runs on a Max login, so its cost
        isn't money and isn't summed here (each run's own `claude_usd` stays in `runs`)."""
        per_piece: dict[str, float] = {}
        per_tool: dict[str, float] = {}
        for row in self.c.store.spend_rows():
            per_piece[row["idea"]] = per_piece.get(row["idea"], 0.0) + (row["usd"] or 0.0)
            tool = row["tool"] or "?"
            per_tool[tool] = per_tool.get(tool, 0.0) + (row["usd"] or 0.0)
        budget = self.c.settings.current().budget
        pieces = []
        for idea in sorted(per_piece):
            row = self.c.store.idea(idea) or {}
            pieces.append({"id": idea, "title": row.get("title"), "nickname": row.get("nickname"), "usd": per_piece[idea]})
        return {"per_piece": per_piece, "per_tool": per_tool, "pieces": pieces, "night_usd": self.c.store.gig_usd(),
                "gig_usd": budget["gig_usd"], "piece_usd": budget["piece_usd"]}
