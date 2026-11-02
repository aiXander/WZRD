# Active show: agents only ever see the show open in the app

> **Status: agreed in principle with Xander, not built. Needed before the first Crowd test**
> ([crowd-live-gigs.md](crowd-live-gigs.md)), and useful on its own. Current behaviour:
> [mcp-server.md](../reference/mcp-server.md) "Which project a call uses".

## The problem

An agent can aim at any show by name, and is told to. The tools publish a `project=` argument, the server instructions
say "pass project=<name> on every project tool", and skills `run-sheet` and `textureflow` repeat it. Meanwhile the
engine tools have no such argument and read whatever the app has open. So one agent can read regions from `glitch`
and scene state from `kasbah_test2` in the same run, with nothing to warn it.

## The mechanism mostly exists

Xander suggested the app saving the live project name to a file. It already does: `state/hub.ts::useHubWire` writes
`selection.project` into `library.db` on every show switch and whenever the hub comes up, and
`project.active_project()` already falls back to it. **So no new file**: `library.db` is that file, shared by the HTTP
hub and a `--stdio` server, and it survives restarts. What's missing is taking away the alternatives.

## Decisions

**A1. `project=` leaves the agent surface.** No tool visible on `/mcp` takes it: `show_info`, `nano_banana`,
`kling_*`, `texture_flow`, `to_hap`, `subtract_background_video`. There is nothing to guess and nothing to get wrong.
No tool lists other shows (already true).

**A2. The app keeps explicit shows.** The setup wizard deliberately works on its own show while the engine plays another,
and Studio passes one too. So `/api/render` and `/api/tool` still accept a top-level `project`, set on the call's scope
(`call_project`) by the route, and `app_only` tools keep their argument. Only the `/mcp` schema changes.

**A3. Only the operator's app sets it.** This amends the 2026-10-15 decision "no sticky project", whose reason was that
one chat could redirect another's output. That can't happen here: no agent can write the value. The app does, when a
human switches shows.

**A4. Every project-touching reply names the show** (`show: "glitch"`, added by `logged_tool`), and the `get_scene_context`
status line does too. So an agent notices a switch mid-run. Skills get one line: if the show changes under you, stop
and tell the operator.

**A5. One read order, no silent fallback.** `selection.project`, else `WZRD_PROJECT` (headless). With neither, or a name
with no folder (`WZRD_SCENE=../render-core/examples` opens a scene dir that isn't a show), project tools refuse with
"no show open: ask the operator to open one in the app". Today's fallback to `"default"` quietly creates or reads
`projects/default`. Generators still work without a show when they need no region: they write to the library, with no
`project` in the record.

## Traps to fix as part of this

- **Pin the show at call start.** `logged_tool` does `call_project.set(call_project.get())`, which pins nothing when
  `project=` was omitted. A `wait=false` render that finishes after a show switch could then record or resolve against
  the new show. It should pin `active_project()` once, as `library.current_dest` already does for the destination.
- **A failed write is silent.** `useHubWire` only logs a failed `putSelection`, which would leave agents on the old
  show. Re-assert it from the hub status refresh when it differs.
- **Engine vs selection can disagree** with a standalone `render-core` on :9123. `scene.getState` returns `scene_dir`, so
  the `get_scene_context` status line can warn on a mismatch. A warning only: refusing writes is more than this realistic
  case needs.

## The trade-off accepted

An agent can no longer prepare a show that isn't open. To work on `glitch`, open `glitch` in the app. Two agents share
the one active show, and a switch mid-run redirects its next call, which is why replies name the show (A4) and running
renders stay pinned.

## Touch list

`wzrd_mcp/_log.py` (injected param + pin + reply field), `server.py` (instructions, `_JOB_MAP` wording),
`project.py` (read order, `_DEFAULT_PROJECT`), `hub.py` (route scope), `engine_tools.py` (status line),
`skills/run-sheet`, `skills/textureflow`, `wzrd-app/src/state/hub.ts`, `test.py mcp`. On landing: `mcp-server.md` "Which
project a call uses" and the `CLAUDE.md` line "No per-chat project".
