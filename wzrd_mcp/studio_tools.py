"""MCP tools for the Studio side of the hub: render jobs (H2) and the
operator's selection (H3).

The app reaches the same state over `/api/*` (`hub.py`); these are the
agent's read-only view. Labels, scores, housekeeping (cancel, move, rename,
delete) and deck curation are the operator's, in the app only.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastmcp import Context
from fastmcp.exceptions import ToolError

from . import jobs as _jobs
from . import library, project
from .server import tool

_COMPACT = ("job", "tool", "status", "by", "project", "elapsed_s", "eta_s", "duration_s",
            "est_usd", "outputs", "error", "filing")


@tool(title="Render jobs", tags={"studio", "jobs"}, read_only=True, idempotent=True)
async def jobs(
    job: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 10,
    ctx: Optional[Context] = None,
) -> dict:
    """Render jobs in the hub — yours, other chats' and the app's: status, elapsed / ETA, cost, outputs.

    A render started with wait=false returns a job id at once; poll here
    until it reads done (outputs listed) or failed. Statuses: queued (waiting
    in a TextureFlow lane), running, done, failed, cancelled, lost (the process
    running it died mid-render).

    Args:
        job: One job id for its full row (args included). Omit for the newest jobs.
        status: Only jobs with this status (queued, running, done, failed, cancelled, lost).
        limit: How many of the newest jobs (1-50).
    """
    def read() -> dict:  # agents poll this: the database reads stay off the hub's event loop
        if job:
            return _jobs.get(job)
        rows = _jobs.recent(max(1, min(limit, 50)), status)
        return {"jobs": [{k: j.get(k) for k in _COMPACT if j.get(k) not in (None, [])} for j in rows],
                "spend": _jobs.spend()}

    return await asyncio.to_thread(read)


# ---------------------------------------------------------------------------
# H3: the Studio selection
# ---------------------------------------------------------------------------
@tool(title="Studio selection", tags={"studio"}, read_only=True, idempotent=True)
async def studio_selection(ctx: Optional[Context] = None) -> dict:
    """What the operator has picked in the app: the Studio room's style tray, selected items and target folder, the deck tiles they picked in the show room, and the open show.

    "These styles" / "these clips" / "put them here" mean the Studio fields.
    Pass `styles` as a render's style images (texture_flow images=, nano_banana
    image_urls=); renders land in `target` by default (no dest= needed);
    `show` is the show your other tools work on (null: none open).
    "This one" / "more like this" in the show room means `deck.this`: the
    selected tiles, else the last tile clicked. Each tile carries its `path`,
    render `id`, the `job` that made it and its `tool` (`jobs(job)` has its
    args, a re-run's starting point), or `generator` + its `params` (the dials
    it holds) for a shader tile, and its deck `row` (add_to_deck row= files a
    variation beside it).
    """
    def describe(path: str) -> dict:
        row = library.query_one("SELECT f.render_id, r.job, r.tool, r.region FROM files f "
                                "LEFT JOIN renders r ON r.id = f.render_id WHERE f.path=?", (path,))
        return {"path": path, "exists": Path(path).is_file(),
                **({k: v for k, v in {"id": row["render_id"], "job": row["job"], "tool": row["tool"],
                                      "region": row["region"]}.items() if v} if row else {})}

    def generator_dials() -> dict[str, dict]:
        """Each generator tile's dials as its slot keeps them (they follow the operator's tuning)."""
        try:
            doc = json.loads((project.project_dir(project.active_project()) / "decks.json").read_text())
        except (OSError, ValueError, ToolError):
            return {}
        return {s["path"]: s.get("params") or {} for d in doc.get("decks") or [] for slots in (d.get("rows") or {}).values()
                for s in slots if isinstance(s, dict) and s.get("generator")}

    def tile(t: dict, dials: dict[str, dict]) -> dict:
        if t.get("generator"):
            return {"path": t["path"], "row": t.get("row"), "generator": t["generator"],
                    "params": dials.get(t["path"], {})}
        return {**describe(t["path"]), "row": t.get("row")}

    def deck_pick(pick: Optional[dict]) -> Optional[dict]:
        if not pick or pick.get("project") != project.active_show():
            return None  # nothing picked, or a pick in another show
        dials = generator_dials()
        tiles = [tile(t, dials) for t in pick.get("tiles") or [] if t.get("path")]
        cursor = tile(pick["cursor"], dials) if (pick.get("cursor") or {}).get("path") else None
        return {"deck": pick.get("deck"), "tiles": tiles, "cursor": cursor,
                "this": tiles or ([cursor] if cursor else [])}

    def read() -> dict:  # database reads + a stat per file: off the hub's event loop
        sel, target = library.selection(), library.target_dir()
        return {
            "styles": [describe(p) for p in sel.get("styles") or []],
            "items": [describe(p) for p in sel.get("items") or []],
            "target": str(target),
            "target_is_inbox": target == library.inbox(),
            "deck": deck_pick(sel.get("deck")),
            "show": project.active_show(),
        }

    return await asyncio.to_thread(read)
