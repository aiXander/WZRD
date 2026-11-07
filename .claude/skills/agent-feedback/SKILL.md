---
name: agent-feedback
description: "Triage the WZRD agent feedback inbox (~/WZRD/agent-feedback.md): agents' bug / unclear / friction / idea reports, their craft learnings and the hub's crash entries → fixes in the stack, learnings folded into the skills, backlog items, or dropped with a reason. Use when Xander says to triage, process or work through the agent feedback (or hands over that file)."
---

# Triage the agent feedback inbox

Agents using the WZRD MCP write `report_feedback` entries, and the hub appends a
`crash` entry (args + traceback) whenever a tool raises an unexpected
exception. Each entry is a `## <time> · <kind> — <summary>` block with the
show, tools and client on the line under it. Your job: turn the inbox into a
smoother stack, and leave every entry with a recorded outcome.

The inbox is `$WZRD_FEEDBACK_FILE`, default `~/WZRD/agent-feedback.md`. Writer:
`wzrd_mcp/feedback.py`; map: `docs/reference/mcp-server.md` ("Agent feedback").

## Steps

1. **Claim the inbox**: `mv ~/WZRD/agent-feedback.md ~/WZRD/agent-feedback.triage-$(date +%Y%m%d-%H%M).md`.
   The hub keeps appending; the rename means new entries start a fresh inbox
   instead of landing in a file you're rewriting. Also pick up any older
   `agent-feedback.triage-*.md` a previous pass left unfinished. Done when the
   files you'll work from are claimed and the live inbox is untouched.
2. **Cluster by root cause**, not by entry: five agents tripping on one
   misleading sentence are one cluster. Check `~/WZRD/agent-feedback.archive.md`
   too: a cluster already marked fixed is a **regression**, and ranks first.
   Rank: regressions, crashes, bugs, then unclear, friction, ideas, learnings;
   within a rank, by how many entries hit it. Cluster learnings by the skill
   they name.
3. **Root-cause each cluster in the code** before deciding: reproduce with the
   free paths (`test.py`, headless engine, the free MCP tools in `CLAUDE.md` §2).
   A cluster that needs a paid generator to reproduce: reason from the code and
   the entry's args, and ask Xander before spending.
4. **Decide one outcome per cluster** and act on it:
   - **fix**: at the layer that misled. A crash becomes a fix, or an actionable
     `ToolError` when the input really was wrong. *unclear* goes to the source
     the agent read: craft in the skill (`wzrd_mcp/skills/`), the contract in
     the tool docstring, the routing in `server.py` (`_PREAMBLE`, `_JOB_MAP`),
     or the error text itself. *friction* usually means a better default, a
     clearer error, or one call where there were three.
   - **plan**: bigger than this pass, or a product call (a new tool, a changed
     contract): one line in `docs/TODO/backlog.md` or the plan that owns the
     area, with the entry's evidence.
   - **fold** (learnings): consolidate a skill's learnings into the skill
     itself, as an edit or a rewrite of the passages they touch, never as an
     appended log. The skill must come out as condensed as it went in or
     tighter: merge with what it already says, cut what a learning supersedes,
     keep only the most salient lessons a future agent needs to succeed, and
     credit Xander where he stated the preference ("Xander rated…"). Fold a
     learning that generalises (several entries, Xander's stated preference,
     or clear evidence in the entry); a single surprise from one render is a
     drop. A learning that contradicts the skill: check the evidence, and ask
     Xander when it overturns one of his stated preferences.
   - **drop**: the agent misused something the docs already state plainly, or
     it's a taste judgement on a result. Say why.
   Several clusters on disjoint subsystems can go to parallel subagents, one
   cluster each, briefed with the entries verbatim.
5. **Meet the repo's definition of done** (`CLAUDE.md` §7) for what you changed:
   tests for the modules touched, the perf gate for engine changes, the doc pass.
6. **Archive**: append one block per cluster to `~/WZRD/agent-feedback.archive.md`
   (`## <date> · <outcome> — <cluster>`, the entry headings it covered, and one
   line on what changed where, or why it was planned or dropped), then delete
   the triage file. Done when every entry heading in the triage file appears in
   the archive.
7. **Report to Xander** as a table: cluster (in plain words) · entries · outcome
   · what changed. Lead with regressions and anything that needs his call.
