"""The agent feedback inbox: one growing markdown file the stack gets fixed from.

Agents using the MCP hit errors, misleading docs, missing tools and dead ends;
`report_feedback` lets them write that down where it happens, and
`logged_tool` adds every unexpected crash (a non-`ToolError` exception, i.e. a
bug, never a refusal) on its own, so nothing depends on the agent noticing.

One file per machine, outside the repo so worktrees and every client (the hub,
`--stdio` Claude Desktop, crowd agents) share it: `~/WZRD/agent-feedback.md`,
`WZRD_FEEDBACK_FILE` moves it. Appends only; the triage pass (repo skill
`.claude/skills/agent-feedback`) renames the file before reading it, so an
entry landing mid-triage starts a fresh inbox instead of being lost.
"""

from __future__ import annotations

import asyncio
import os
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from fastmcp import Context

from .server import tool

_LOCK = threading.Lock()
_HEADER = """\
# WZRD agent feedback

Written by agents using the WZRD MCP (`report_feedback`) and by the hub itself
(`crash` entries: a tool raised an unexpected exception). Newest at the bottom.
To fix the stack from it, open Claude Code in the WZRD repo and say
"triage the agent feedback" (repo skill `agent-feedback`).
"""

Kind = Literal["bug", "unclear", "friction", "idea", "learning"]


def path() -> Path:
    env = os.getenv("WZRD_FEEDBACK_FILE")
    return Path(env).expanduser() if env else Path.home() / "WZRD" / "agent-feedback.md"


def _client(ctx: Optional[Context]) -> Optional[str]:
    """The MCP client's self-reported name + version, when it sent one."""
    try:
        info = ctx.session.client_params.clientInfo  # type: ignore[union-attr]
        return f"{info.name} {info.version}".strip()
    except Exception:  # noqa: BLE001 — sessionless or in-process client
        return None


def _append(heading: str, meta: dict[str, Optional[str]], body: str) -> Path:
    from . import project

    meta = {"show": project.active_show(), **meta}
    line = " · ".join(f"**{k}:** {v}" for k, v in meta.items() if v)
    entry = f"\n## {datetime.now():%Y-%m-%d %H:%M} · {heading}\n{line}\n\n{body.strip()}\n"
    p = path()
    with _LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        with p.open("a", encoding="utf-8") as f:
            f.write((_HEADER if new else "") + entry)
    return p


def record_crash(tool_name: str, args: dict, exc: BaseException) -> None:
    """Append a `crash` entry for an unexpected exception in a tool body. Never raises."""
    try:
        shown = {k: (repr(v) if len(repr(v)) <= 200 else repr(v)[:197] + "...") for k, v in args.items()}
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-6:])
        body = ("Args: " + ", ".join(f"`{k}={v}`" for k, v in shown.items()) + "\n\n"
                f"```\n{tb.rstrip()}\n```")
        _append(f"crash · {tool_name} — {type(exc).__name__}: {str(exc)[:160]}", {"tools": tool_name}, body)
    except Exception:  # noqa: BLE001 — the inbox must never break a tool call
        pass


@tool(title="Report feedback", tags={"feedback"}, idempotent=False)
async def report_feedback(
    kind: Kind,
    summary: str,
    details: str,
    tools: Optional[list[str]] = None,
    ctx: Optional[Context] = None,
) -> dict:
    """Tell the WZRD developers what went wrong or could be better: one entry per issue, the moment you hit it (an error, a retry, a result that wasn't what the docs promised, a doc or skill that misled you, code you had to read to get unstuck, a missing tool or argument), and what you learned about the craft from looking at your own results. Never fixes anything for you now; it is how the stack and its skills get better. Don't report the same issue twice in one task, nor a one-off taste call on a result (a preference the user states as a rule is a learning).

    Args:
        kind: bug = a tool errored or did something wrong; unclear = a doc, skill or error message misled you or left you guessing; friction = it worked but took detours, retries or extra calls; idea = a tool, argument or workflow that would have helped; learning = a craft finding from a result you looked at (it came out differently than expected, or a choice clearly worked or failed), meant to improve a skill.
        summary: One line, specific: "texture_flow ignores `recipe` when `width` is set", not "texture_flow issue". For a learning, the lesson itself: "4 style images from unrelated palettes render as mud; 2 matched ones read clean".
        details: What you were doing, the call (key args), what came back (exact error text), what you expected, what you did instead or how you worked around it, and the fix you'd suggest. For a learning: the args that matter, what you expected and what you saw (per render, if you compared several), why you think it happened, and the line you'd put in the skill; be generous with context, it is consolidated later. Plain markdown.
        tools: The tools or skills involved, e.g. ["texture_flow", "skill:textureflow"].
    """
    p = await asyncio.to_thread(_append, f"{kind} — {summary.strip()}",
                         {"tools": ", ".join(tools) if tools else None, "client": _client(ctx)}, details)
    return {"logged": str(p)}
