# The WZRD MCP server (`wzrd_mcp/`)

FastMCP server exposing the `wzrd` toolkit, the hosted generation models,
TextureFlow and (locally) the engine authoring slice to an agent — Claude Code
over streamable HTTP (`127.0.0.1:8787/mcp`), Claude Desktop over stdio. The
HTTP process is also the **Studio hub** (next section): it owns the media
library database, the render jobs and the spend cap, and serves the app's
JSON API (`/api/*`) beside `/mcp`. Pins:
**FastMCP 4 / MCP SDK 2.x** (`pyproject.toml` `mcp` extra). Same patterns as the motherbrain
MCP (`~/Documents/GitHub/agent_frameworks/motherbrain/docs/reference/mcp_server.md`),
minus everything multi-tenant: no identity, no key; the hub only guards against other
web pages on this Mac (next section).

## Context budget: three levels of disclosure

The agent carries about 30 tools (31 agent-visible today), so craft knowledge stays out of the always-on
context and loads on demand. This replaced the old Mastra agent's 250-line
system prompt (`~/Documents/GitHub/mastra/src/mastra/agents/wzrd.ts`), whose
persona, workflow and prompt formulas now live in the skills.

| Level | Where | Cost |
|---|---|---|
| 1. Always on | `server.py` instructions — what WZRD is, the projection physics, the call contract, and the **job map** (`_JOB_MAP`: each job → its tools + the skill to load first), rendered after the config gate so disabled and app-only tools drop out | ~900 tokens (2026-11-07: 671 words) |
| 2. On demand | `skills/<name>/SKILL.md` — one workflow or craft guide | loaded per job |
| 3. Deeper | `skills/<name>/references/*.md` — named by the SKILL.md body | loaded per branch |

Why a job map rather than a skills index: Claude Code defers MCP tool schemas (tool search), so the model sees only the bare tool **names** until it loads one — the map is what tells it which tool and skill a job needs. Every agent-visible tool and every skill must appear in `_JOB_MAP` (boot warns on stderr, `test.py mcp` fails); a skill name it doesn't know is a boot failure. A tool the preamble itself introduces (`report_feedback`, `view_media`, `check_frames`, `show_info`) counts as mapped and needs no job line of its own. Each tool is named once, under its main job; a job's skill names the tools it borrows.

**The instructions must fit in 4,096 characters.** Claude Code shows the model only that much of a server's instructions and drops the rest silently, from the bottom: with a longer text the last job lines (engine edits, shader writing, deck delivery) never reached the agent, and nothing errored. `server.INSTRUCTIONS_LIMIT` holds the number, boot warns on stderr and `test.py mcp` fails past it. To make room, shorten a job line or move craft into its skill; tool descriptions are not cut.

**One home per fact.** A rule stated in the always-on preamble (the show changing under you, report_feedback, where generators write) is not restated in skills; a tool's reply fields and arg semantics live in its docstring, and skills point there instead of re-explaining them (e.g. `check_frames`'s flash/haze/loop_seam); the WGSL prelude API lives in skill `live-engine` alone (`upsert_effect`'s docstring points to it). Skills are served over MCP to agents outside the repo, so they never point into `docs/` and name repo-only scripts as such.

**The effect library is searched, never listed.** It only grows, so no default read carries it
(Xander's rule; at ~100 effects the old full catalog was 32k characters of every first read).
`get_scene_context()` (orient) carries the full spec of the effects the design plays now and one line
on the library: its size, its picker sections, how to search. `find="fire smoke"` returns the shaders
matching any of the words as catalog entries (`engine_tools.py::_find_effects`: brief plus every dial
with range, choices and default, so one result is enough to pick an effect and set it), best first, 20
at most. It is a plain substring match over ids, the operator's names, briefs, descriptions, audio lines
and section names, so an effect is only as findable as its `brief` and `description`; a real search rung
is deferred until that stops being enough. A library-only read (`scope=["effects"]`) lists bare ids by
section, the fallback when words find nothing. Prose (`description`, `audio`) waits for `ids=[…]`, and
WGSL for `ids` + `depth="full"`, which refuses without ids (the whole library's source is ~140k tokens).
The surface-map list is printed once per section, and the drivers section lists only dials that move
or are held. The in-use specs ride only with the `layers` scope, so a crowd Maker's
`scope=["effects"]` read gets the library without the operator's design. Dial-only edits go through
`set_params` (merge into one layer's params, names checked, the operator's mixer holds reported), not a
full `upsert_layer`. The scene read ends on the `since_rev` call to make next (~0.4k characters instead
of ~8k). Writes take the operator's words: their name for a layer (`_layer_id`; `upsert_layer` refuses a
name rather than guess replace-or-create) and a region's label in `select` (`_select_ids`). Library-only
reads fall back to the effects folder with the app closed (`_library_offline`). Pinned by `test.py engine_reads`.

Tool descriptions carry only the **contract** (args, ranges, traps, cost) and
point at a skill for craft ("load skill `image-prompting` before writing a
prompt"). Recipes, use-case lists and prompt formulas belong in skills, never
in a docstring.

## Skills

Agent Skills format: `skills/<name>/SKILL.md` with YAML frontmatter `name`
(must equal the folder), `description` (**quote it** — a `: ` inside an
unquoted value breaks YAML and the fallback parser silently drops
`metadata`), and `metadata.kind: workflow | guide`. Served three ways from
one source (`skill_catalog.py` scans, `skill_tools.py` serves):

- **`load_skill(name, file?)` tool** — works on every client. The skills index
  is appended to its description too, for clients that hide server
  instructions.
- **Resources** `skill://<name>/SKILL.md`, `skill://<name>/_manifest`,
  `skill://<name>/{path*}` — FastMCP's `SkillsDirectoryProvider`, the standard
  skills-over-MCP shape.
- **Prompts** — one per `kind: workflow` skill (`run_sheet`,
  `projection_story`, `surface_prep`, `region_animation`, `live_engine`);
  Claude Code lists them as `/mcp__wzrd__<name>`. They only tell the agent
  to load the skill and start.

Current skills: `shader-craft` (guide: an open, iterative way of designing a WGSL shader, plus the facts that are fixed: the light model, the frame budget, the contracts every library shader keeps, compile traps; API stays in `live-engine`; + `references/surface.md` (the wall reads, the map table, growth orders) and `references/state.md` (memory, sims, slots, bakes), whose `fn effect` blocks must compile on the engine's naga as they stand: `gpu/tests.rs::skill_reference_blocks_compile` checks both, so re-run it when wgpu moves. It deliberately carries no catalogue of looks, helper code or done criteria: the engine facts are fixed, the look and the route to it are the agent's); workflows `run-sheet` (gig S1, from a show the operator set
up in the app's wizard: `show_info` → clip library from recipes per region →
show checklist; the entry point for a venue day, delegating to the others),
`projection-story` (the old Mastra agent's keyframe → video → loop flow),
`region-animation` (per-region TextureFlow on the operator's regions, inputs
from `show_info(region=)`; + "A story on one region": keyframes from the
region's `shape` crop with `aspect_ratio="auto"`, `region=` on every call,
`make_playable(region=)` after stitching), `live-engine` (+ C5 clip layers and
the effects library); guides `image-prompting` (+ `references/anti-slop.md`),
`video-prompting`, `textureflow` (+ style recipes, `region=`,
`check_frames`), `character-walk` (workflow: a photo → a cartoon walk-cycle
sheet in one `nano_banana` call → `walk_character` route → check on the wall), `preprocess-custom-requests` (workflow: outside footage → `make_playable(canvas_fit="auto")` into the show's `generated/custom-requests/` → the `custom-requests` deck), `drawing-sheets` (workflow: printed sheets of the wall → a phone photo of a drawing → `rectify_drawing` → the drawing on the wall where it was drawn), `h3-local` (workflow: MiniMax H3 and Krea 2 on Xander's GPU box, free: building-locked keyframes, beat-driven morph loops, upscaling; needs a shell, because its tool is `scripts/h3_local/h3.py`, not an MCP tool: the box is Xander's own machine and the queue must outlive a session). Skills name tools directly, so **renaming or
swapping a tool means grepping `skills/` too** — except video models: only
the "Video models" section of `video-prompting` names them
([hosted-models.md](hosted-models.md)).

## The tool registration stack

Every tool goes through `server.tool(title=, tags=, read_only=, destructive=,
idempotent=, open_world=)` — never `@mcp.tool` by hand:

`mcp.tool(name=fn.__name__, output_schema=None, timeout=<tools_config>, annotations=ToolAnnotations(...))`
→ `_text_result.jsonify_result` → `_log.logged_tool` → body.

- **Text-only results.** A dict result becomes ONE compact JSON text block;
  without this FastMCP ships text + `structuredContent` (the payload twice).
  List results (engine replies, `view_media`) pass through as content blocks
  (`fastmcp.utilities.types.Image` for images). `test.py mcp` fails any tool
  that advertises an output schema.
- **`logged_tool` owns logging, errors, scope and records**: call/result/error
  lines on stderr (never stdout — stdio transport), request timing, any
  non-`ToolError` exception re-raised as `ToolError(str(exc))`, the
  `asset:<name>` expansion (next section), the call's
  scope (contextvars: `project.call_project`, `library.current_dest`,
  `jobs.current_job`), a `jobs` row for render tools, and the render record
  of every output of a dict result (below). Tool bodies carry no
  try/except/log boilerplate; raise `ToolError` for an actionable refusal.
- **Injected params.** `tool(project_arg=True)` adds `project=` (app-only
  tools only: no agent tool may publish it); `tool(render=True)` adds `dest=`, `wait=`,
  the tag `render` and a job row per call (`nano_banana`, `texture_flow`,
  `kling_*`, `make_playable`); `dest_arg=True` adds `dest=` alone (`extract_frames`,
  `concat_videos`); `dest_default=` also changes where an omitted `dest=` goes
  (a string, or a function of the call's args: `subtract_background` and `simulate_projection` pick the show's `video/` or `generated/` by what the media is, not the library). They are
  spliced into the published signature and stripped before the body runs, so
  bodies never see them. `uses_show=True` (implied by the others) pins the show
  and names it in the reply, with no param (`show_info`).
- **Annotations** are MCP behaviour hints: `open_world` = paid/remote call
  (nano_banana, kling, texture_flow), `destructive` = deletes or overwrites
  user-visible state (engine `remove_layer`), `read_only` = no side
  effects.
- **Structured args must be sayable.** A bare `dict` param publishes an
  object schema with no properties, and a grammar-constrained decoder can only
  emit `{}`. Declare the keys: `Annotated[dict[str, Any], Field(json_schema_extra=SCHEMA)]`
  (see `_LAYER_SCHEMA` in `engine_tools.py`, `_PACK_TAGS_SCHEMA` in
  `tools.py`).
- **Optional inputs are `Optional[...] = None`**, not `""` sentinels.
  FastMCP 4 publishes `additionalProperties: false` on every input schema.
- **Docstring `Args:`** are lifted by FastMCP into per-parameter schema
  descriptions; keep them one line, contract only.
- **Generated tools.** `texture_flow` is the one tool whose signature and
  docstring are built at import from data (the endpoint's arg spec,
  `tf_spec.py`): a `**kwargs` wrapper with a generated `__signature__`,
  `__annotations__` and `__doc__`, passed through `tool()` like any other.
  FastMCP 4.1 rejects a `**kwargs` *signature*, but reads `__signature__`,
  so the override is all it sees. [textureflow.md](textureflow.md) "The
  spec-driven tool".

## Operator gate: `tools_config.json`

The single source of per-tool `{enabled, timeout}`. A registered tool without
an entry runs enabled at 120 s and warns at boot. Disabled tools are removed
after import; one that survives removal **fails the boot**. Engine tools only
Engine tools always register: `websockets` arrives with the `mcp` extra's
dependencies (the `engine` extra only pins it).

**Engine tools wait out an app restart.** The app goes away for ~35 s each time the operator
relaunches it or `tauri dev` rebuilds (20 times on a working day), and every engine call in
that gap used to fail with "engine unreachable", which agents then worked around.
`engine_tools.py::EngineClient.ensure_connected` now retries for `_RESTART_WAIT` (45 s, counted
from when the engine went away, so once per outage) when the hub has talked to an engine before
or `_app_running` finds the app or its dev shell; with no app it fails at once as before, and
the error says which case it is. The engine tools' timeouts in `tools_config.json` are ≥ 60 s
so the wait never becomes a tool timeout: keep a new engine tool's above the wait. Pinned by
`test.py mcp` (`_engine_restart`).

## Looking: one tool

An agent decides only *what* to look at, never *which* look tool to use. `view_media` takes files,
URLs, `asset:` / `map:` refs, and the shader refs `layer:<id>`, `effect:<id>` (a generator on
its own; a clip effect runs over `clip=`, a HAP/DXV .mov or PNG/JPEG filling the frame, and
`params=` sets its dials for that look, so a shader and its dials' travel are checked without
a design layer; `region=` puts it on one target, because on every region at once overlapping
regions add up and a soft glow shows a light step along a region's box, which agents chased as a
shader bug) and `design`. `audio={low, mid, high}` sets what a shader ref hears (default: every
band at its peak; `{}` = silence). It returns one contact
sheet per moving item at the moments in `at`; uneven spacing is the point, e.g. close moments
for flicker and far ones for a memory that builds. With `on_wall` the same frames go on the show's
wall, at the show's Wall correction (`wall_correction=` overrides; read from `session.json`). The other tools each produce something different: `check_*` give verdicts with numbers,
and `simulate_projection` writes the wall file and saves calibration.

- **Shaders render as the projector signal** (`--still --surface 0`, ½ res, `--no-cost` unless `cost=`), and the
  wall view goes through `WallModel` (`--simulate`, via `wall_model.simulate_frames`), the same
  path a file takes. So shaders and files get one wall report (efficiency, ΔE, per-region
  transfer). This is equivalent to `--still --surface 1`: `test.py wall_model` fails if the two diverge.
- **Shader refs read the design scene over the engine WS** (`scene.getState`, `effect.describe`).
  With no engine (the app closed, the WS refusing: `_client._conn` still None after the failed
  call) they fall back to the open show's `scene.json` on disk and descriptors from the effects
  library (`stills.library_descriptor`; a built-in can't be described there), and each sheet says
  so. An engine that answers with an error is not an outage and is never papered over. A `layer:`
  ref drops the operator's faders and crops to its target's padded box. `design` keeps the scene
  as it is, post chain included.
- **`cost=` is opt-in** because the `--still` cost window (30 warm-up + 90 timed frames, clock
  running, preview off) took a 6-moment sheet from ~1.4 s to ~3.8 s on the M2. Its `gpu_ms.total`
  is the composite at canvas size whatever `--scale` (only the cheap final pass shrinks), the
  median of 90 frames. Present it as a rough band, never an A/B: at its 60 fps pace the Apple GPU
  clocks down by a drifting factor ([effects-library.md](effects-library.md) has a shader reading
  6.9 and 11.1 ms an hour apart); compare variants with `render-core --bench` under
  `scripts/perf_lock.py`.
- **One failing item doesn't fail the call:** a shader that won't compile (or any item's
  ToolError) becomes an `ERROR <ref>: …` line in its place; only a call where every item fails,
  or a single-item call, raises.
- **`check_frames` films the same shader refs** (`_shader_film` → `_shader_look` at consecutive moments, default 4 s at
  30 fps) and measures them like a clip, without a loop seam. Silent by default, unlike `view_media`: the pinned audio's
  hits (~8/s) would be what it measures. ~0.15 s a frame at any size, because `--still` settles several 60 fps-paced
  frames per moment; a film mode that steps once per frame would be the speed-up.
- **One engine render at a time per call** (a lock in `view_media`): the renders share the GPU with the wall.
- Pinned by `test.py mcp` (`_view_media` on a fake binary; `_active_show` runs `on_wall` on the real one).

## Writing a shader: `upsert_effect`

The engine owns the contract (`effect.upsert`, [render-engine.md](render-engine.md) §5.10): a
shader, descriptor or dropped dial it refuses writes nothing, and it re-applies the operator's
draft only when a design layer runs the effect. The hub turns `applied: false` into "saved to the
library; the design was not touched" with any `warnings` as `WARNING:` lines; a reply that reads as
an error means nothing was written. `path=` (a folder with `shader.wgsl` + `descriptor.json`, or a
`.wgsl` file; relative = the open show) replaces `wgsl`/`descriptor`, because agents iterating
resent a 4–5 KB body through every call.

- **With the app closed** (the same outage rule as `view_media`: `_client._conn` still None after the
  failed `effect.describe`) the hub does it itself: the name-clash catalog comes from the effects
  library folder + `library.json` labels (`_library_catalog`), the shader compiles through
  `render-core --still` on the open show (`media_tools._design_scene` reads its `scene.json`;
  `stills.piece` builds the piece) against a scratch effects folder that links every other library
  effect beside the new one, so the show's own layers that run it are checked and a dropped dial
  fails there. Only a pass writes `shader.wgsl` + `descriptor.json` into the library. The reply says
  the app is closed and no probe band was measured; no memory film runs. Pinned by `test.py mcp`
  (`_upsert_offline`, on the real binary).

## Agent surface vs the app: app-only tools

The app is the operator's hands (show setup, browsing, scoring, curating
decks, playing, tuning); the agent is the imagination (prompts, shaders,
batches, learning from scores, naming regions in surface language). So a
hands-on act the UI already does is not an agent tool (decided with Xander
2026-10-26; that cut the agent surface roughly in half).

- **App-only** — `tool(app_only=True)`: `smooth_clip` (the clip panel's Smooth), `alignment_clip` + `estimate_depth` (show setup's lock-in),
  `set_project`, `import_photos`,
  `rectify_surface`, `estimate_tilt`, `snap_to_light`, `extract_color_regions`, `load_pack_regions`, `edit_regions`, `preview_fill_holes`, `region_pieces`, `setup_state`, `tidy_setup`,
  `build_pack`, the wizard's steps (corners, sliders and region ids are tuned by eye). The
  `app` tag + `mcp.disable(tags={"app"})` hides them from `/mcp` and refuses
  them there; `hub.run_tool` (`/api/tool`) looks them up on
  `mcp.local_provider`, which ignores visibility. Not a `tools_config.json`
  disable: that removes the tool and would break the wizard.
- **Removed outright** (the app does it through its own `/api` route):
  `pin_asset`, `list_prompts`/`save_prompt`, `move_render`/`rename_render`,
  `cancel_job`, `remove_effect`, `set_scene` (escape hatch),
  `validate_wgsl` (`upsert_effect` validates first anyway), `get_preview`
  (one live frame: `view_media(["design"])` renders the moments asked for). Not needed now:
  `find_renders` (score-aware search of past renders), `label_render`
  (agent tags), `textureflow_warm` (a cold start is ~1 min). Removed as
  obsolete, with their `wzrd/` modules: `prepare_surface` (→
  `rectify_surface`), `reproject_video` (the engine places region clips),
  and the disabled `detect_projection_surface` /
  `align_images` / `darken_surface` wrappers.
- **Agent shelves: how agents hand work over** (`shelf_tools.py`). `add_to_deck`
  files clips, generators (`effect:<id>`) and **job ids** into any deck of the
  show's `decks.json`: the one the operator named (matched ignoring case, made if
  missing), else `agent_<topic>`, else `agent_<tool of the first item>`, made at
  the end of the tabs. **Rows are layers**: an item goes to the row of the layer
  lighting exactly its render's region (among several, the one this deck already fills; else a new dormant row), by the rule
  `deck_rows.py` shares with the app, over **both legs** read from the engine when it
  plays this show (draft order, wall-only layers slotted in, as `decks.ts::mergeLegs`;
  else the draft on disk: a wall-only generator row read from disk alone took clips) ([operator-ui.md](operator-ui.md) "Clip decks");
  `row` may name a `layer:<id>` row, or the operator's name for it (`_named_row`). **Delivery, not curation** (show-room decision 13): each
  slot goes after its row's last filled slot (columns never move) and is marked
  `new: true`; a path already in that deck, or a second card of one generator *at
  the same dials* on a row, is skipped. **Tuned generators** are how a cue-mode agent
  hands over "the same but slower" mid-set: an item `{"effect", "params"}` files a
  slot with those dials (names checked against the descriptor), so variations sit
  side by side, and the hub renders each one's tile picture at its dials
  (`_variation_picture`: `view_media`'s offscreen render, ~4 s in, into
  `<show>/.wzrd/thumbs/` *before* `decks.json` names it, because the app marks a
  missing picture gone and never re-asks); without it every variation shows the
  shader's one `preview.jpg`. `studio_selection` returns a picked generator tile's
  `params` from its slot (they follow the operator's tuning). Pinned by `test.py`
  `_agent_shelves`; nothing is removed, reordered, renamed, played, and `active`
  never changes. A job id that is still running gets a hub task polling `jobs`
  until it ends, then files the job's videos (else its stills); a failed or
  cancelled job files nothing. The `jobs.filing` column (migration v5) records
  `{deck, row, state: waiting|filed|nothing|failed}` so `jobs(<id>)` tells the
  agent; the task lives in the hub process, as the job itself does, and a waiting
  filing records its `show` so a new hub resumes the last 24 h of them at start
  (`shelf_tools.resume_filings`). The
  `decks.json` write is the app's own CAS (temp file, rename only if the mtime is
  still the one read; `_edit_json` re-reads and re-applies up to 3×), and the app
  does the same, so either side that loses re-reads. `file_effects` files shaders
  into `<effects>/agent_groups.json`, which only the hub writes; an effect the
  operator files in their own group leaves the agent's section (their filing wins).
  Why not `library.json`: it is read once per show open and rewritten whole, so a
  second writer's edit gets silently dropped. An mp4 goes through `plan_import` +
  a `make_playable` job, and the slot points at the clip it will write, like a
  Finder drop. A show with no `decks.json` but an old clip grid is refused: only
  the app runs that one-time migration. Invariants (`test.py mcp`,
  `_agent_shelves`): append position, NEW, skip-duplicates, `active` and operator
  slots untouched, job filing incl. a failed job, an app write landing between the
  hub's read and rename kept.
- **The operator's pick reaches agents** (show-room D12): the app mirrors the
  deck's selected tiles + the last tile clicked into the hub selection's `deck`
  field (`decks.ts::mirrorPick`, with the show's name); `studio_selection` returns
  it as `deck.this` (selected, else the last clicked), each tile with its render
  `id`, `job` and `tool`, or `generator`, and its `row` (`layer:<id>`, which
  `add_to_deck(row=…)` takes back). A pick from another show reads null.
  `get_scene_context` adds a read-only "on the wall" section (`_wall_section`: the
  live leg's layers as one-liners, from `scene.getState {leg: "live"}`; "same
  layers as the design" when nothing is cued), each layer tagged with that leg's
  own mixer and held knobs from `param.list {leg}` (`_fmt_overrides`: `[MUTED;
  SOLO; opacity=0.4; knobs held: speed=2]`), so an agent judging "too dark" sees
  the operator's fader. The scene header names the post chain's effects rather
  than counting them, and one read-only line gives the wall's masters
  (`_masters_line`, from `master.list`: brightness, speed, saturation, listen,
  wall correction, clip fade). No agent tool writes the wall, its mixer or its
  masters (the cue-mode rule, render-engine.md "Two seats"). `show_info` lists the decks
  (slots, NEW, shown).
- **The agent reads a show with `show_info`**: canvas, regions (id, label,
  `source_box`), groups (each with its box), named assets, conditioning
  maps, folder map;
  `region=` adds that target's render inputs.

## The VJ's seat: an agent plays the wall

For a night when Xander is in the room and not at the desk (decided 2026-12-29), an agent
plays live, steered by a few words from his phone. Nine tools: `vj_status`, `vj_look`,
`vj_tiles`, `vj_measure`, `vj_effects`, `vj_play`, `vj_mix`, `vj_fx`, `vj_draft`; everything an agent must
know in skill `vj-night` (the repo's `CLAUDE.md` sends "start live VJ'ing" there).

- **The desk does the work.** A tool queues an act (`desk.py`), the app long-polls
  `/api/desk/next`, runs it through the operator's own actions (`state/agentDesk.ts`) and
  answers on `/api/desk/done`. So firing, FX chains, pins, undo, saving and auto-play keep their
  one implementation, and the desk is never out of step with the wall. The price: the app must be
  open. Writing the live leg from the hub was rejected: `live.load` would work, but the desk
  would hold an old wall and undo the agent's work with its next edit.
- **The gate is the AGENT switch** (the MCP lamp's popover, `state/agentLive.ts`), checked in the
  desk before each act: this show, 24 h, off = read only. It applies to every agent on `/mcp`, not
  one session. While it is on, auto-play also plays NEW tiles. The hub won't restart itself onto new
  code while an agent plays (`desk.playing`: switch on and an act or read in the last 45 min).
- **A lost act is lost:** one the desk never picked up is taken off the queue when the tool gives
  up, so nothing fires minutes later when the app is back.
- **A hated tile stays away** through the slot's own "auto-play skips it" flag (`vj_mix(skip=)`, every
  deck that holds it): nothing is removed, and `unskip` or the tile's menu takes it back.
- **Made for a context that lasts eight hours.** Replies carry the present state in full and
  briefly (a status is a few hundred tokens, a deck with its contact sheet about 1k), tiles go by name
  instead of path, and what must survive a compaction is in the show's `vj_notes.md` and in `vj_status`
  (which ends with the last eight acts).

- **Its eyes and ears measure, because stills and one instant misled it** (a live rehearsal,
  2026-12-29). `vj_look` draws the wall from the engine in whatever room the desk is
  (`preview.snapshot {wall: true}`), and beside the frames gives the projected light of every frame
  (the `light` channel) with flashes counted, and the range each driven dial moved through. `ear.py`
  listens while the switch is on and matches 30 s of low-band hits against all tempos; the audio
  server's own figure jumped between 72 and 129 bpm on real music. Below `_STEADY` it says "no steady beat".

- **Tiles are measured before the night** (`vj_measure`, `tile_measures.py`): clips through
  `check_frames`' engine (`wzrd.timeline`), generators through the same offline render in silence.
  Kept in `<show>/.wzrd/tile_measures.json` by file + mtime (shader + dials), shown and searched by
  `vj_tiles`. Not on demand during a show: a clip costs ~3 s of CPU, a generator ~10 s of render.

## The project folder and its locked canvas

`project.py`: a project (a **show**) is one folder under `projects/` that
doubles as a render-core scene directory (`scene.json`, `packs/<pack>/`). Venue tools reserve their destination first
(`output_path`/`output_dir`) so libraries write straight into it;
generators write to the open show's `generated/` by default (or the Studio
target folder when it is inside the show; next section), `dest="project/<folder>"`
to that folder (one slug segment — e.g. segmentation renders), `dest="library"`
to the media library.

**The folder map** (`project.LAYOUT`, show-setup G4) is fixed so the UI can
list folders and whoever wrote a file, it shows up in the right place:
`captures/` raw photos · `surfaces/` rectify runs · `segmentation/` colour
maps · `regions/<run>/` mask runs · `styles/` · `generated/` · `video/` ·
`packs/` · `prompts/` · `conditioning/`. `project.describe(name)` returns it
(abs path + what) with the show's assets; `set_project`, `show_info` and
`/api/project` all reply with it. `project.set_project` creates every
folder of the map up front (empty dirs don't count as content for the
canvas lock), so Finder, Studio and the wizard see the same slots. Effects
aren't in the map: every show shares one library
([effects-library.md](effects-library.md)), which `upsert_effect` writes to
through the engine (itself, with the app closed). The
UI's `MediaGallery` still treats a missing folder (an older show) as empty.

**Surface reading** (`<show>/surface_reading.md`, `save_surface_reading`, `show_info`): the wall's named features, materials and depth, written once per show and confirmed by the operator, because every keyframe brief names real features. A plain file so the operator can edit it.

**Named assets** (`assets.py`, `<project>/assets.json`, contract A1): a show
names its key files once — `ROLES` are the well-known ones the setup wizard
pins: `photo_lit`, `photo_ambient`, `surface_lit` (rectified lit crop:
segmentation + ControlNet input), `surface` (dark surface: Nano Banana
`image_1`, subtraction background), `surface_ambient`, `segmentation`. One
name → one file; the hub is the only writer (`/api/project/assets` — the
app's pins; agents only read them; temp + rename under a lock). Pinning indexes the file and
stores its render id + fingerprint, so resolution follows a moved file:
stored path on disk → the id's / fingerprint's current file in
`library.db` → `exists: false`. A "Save as" copy keeps the source show's
absolute paths, so resolution first tries the same relative path inside
*this* show. A relative stored path is relative to the show: the shipped
example show (`library/shows/fey`, written by `scripts/example_show.py`) pins
that way, and `wzrd/conditioning.py` + `wzrd/depth_tune.py`, which read
`assets.json` directly, join it the same way. **`asset:<name>` works as any media argument of any tool**:
`logged_tool` expands every str arg (and str in a list arg) that starts with
`asset:` against the call's project *before* the body runs and before the
args are captured, so bodies and render records only ever see real paths;
an unknown name is a `ToolError` listing the show's assets. Unpinning never
touches the file — an agent still can't delete.

**Conditioning maps** (`wzrd/conditioning.py`, `<show>/conditioning/<id>.png`):
canvas-sized pictures of the wall's shape for agents to hand to generators
(TextureFlow shape input / masks / `map_shape_input_to_ip_masks`); live effects read
the same folder through the engine (`conditioning(MAP_<ID>, uv, blur)`,
render-engine.md §2.4 "Surface reads"): edges, line art, a softened lit crop, surface and pale-material masks,
region colour / outline / edge-distance, depth normals and contours, and
`surface_reflectance`. White = the
feature. `surface_reflectance` (added 2026-11-04) is for *placing* content where
it reads: how much light each spot returns, smoothed, normalised to the palest
material, black outside every region and off the depth map's surface. Its photo
is picked like the wall model's albedo — lit crop, else the show's
`surface_ambient` asset, else the darkened surface — and from a daylight photo,
shade and sunlit ground read as material (no shading correction, on purpose).
`surface_pale` is its brighter part (Otsu, but ≥ 40 % of the palest always
counts, so a uniform wall isn't split at random). Agents place content by
reading `surface_lit` and naming the spot in the prompt (`image-prompting`); the
map is a fallback for ambiguous materials. Passed to `nano_banana` as a
placement-guide reference it moved no subject and shifted the background's overall
brightness, which subtraction kept as light (fey, 2026-11-04), so it is never a
reference image. The set is what Xander kept from a visual review of candidates on real
shows. **The catalog is one file, `library/conditioning_maps.json`** (`[{id, index,
what}]`, indices frozen and append-only, a retired map keeps its index): render-core
`include_str!`s it for its `MAP_*` constants and texture layers, `conditioning.MAPS`
reads ids + lines from it and keeps only the functions, so a new map is a catalog
entry + a function (`test.py conditioning` checks both ways, and that skills
`shader-craft` (the shader read, in its `references/surface.md`) and `textureflow` (the generator use) each carry a map table listing every live map). `show_info` → `maps`
lists the ones on disk, each with its catalog `index` (the value an effect's `map` dial
takes, so an agent can set the surface-map trio on a layer). No pins: the file name is the name,
and **`map:<id>`** expands exactly like `asset:` (same `expand_args`, so top-level
and list args only: a path nested in a dict, e.g. `upsert_layer`'s
`image.clip`, must be the absolute path). The hub remakes the whole set from the
pack in `build_pack`, and again in `estimate_depth` when the scene plays a pack
built from that crop (`tools._refresh_maps`); `conditioning.refresh` deletes maps
the new pack can't make so a stale one never mislines. A failure there never
fails the pack (`conditioning_error` in the reply). The files are deliberately
not recorded in `library.db`: they are a by-product remade with every pack. A
map whose input is missing isn't written (no depth → no `surface_mask` /
`depth_*`; no regions → no `regions_*`; an all-white `surface_mask` is skipped).
**`conditioning/maps.json` is the folder's index** (`{"pack": "<the scene's pack
path form>", "maps": [ids]}`), written by `conditioning.refresh` last and atomically:
the engine loads a set only through it and only for the pack it plays, so a hub
refresh must always end with it (the CLI without `--maps`/`-o` does too, which is
how an old show folder is fixed by hand).

**Shape photo** (`<run>_shape.png` beside `<run>_lit.png`, optional, made by hand or with `nano_banana`; `conditioning.shape_photo`): the lit crop without what hangs in front of the wall. The maps and the depth model read it instead of the crop; the crop stays the surface. Pannenhuis (2026-12-24): bare branches became edge lines H3 would have drawn over the facade, and the depth tuning's near cut only turned them into holes. Pin it as `surface_shape`, or the wizard's tidy trashes it as an unused trial.

**A show's own maps** (`growth_show_1…8`, catalog entries with `"source": "show"`): slots
with no function that a show fills with curated PNGs, e.g. growth orders the operator
picked from a `growth_mask_batch` round. `conditioning.set_show_maps` (front end:
`scripts/growth_mask_batch.py --install slug=label …`) copies them in and writes
`conditioning/show_maps.json` (`{maps: {slot: {label, from, …}}, skip: [computed ids
the show drops]}`); `refresh` honours it on every remake: skipped maps are neither made
nor kept, slot PNGs are never remade or deleted, and they are listed (with `labels` for
the app's picker) only while their PNG matches the canvas. `show_info` names them by
label, `map:growth_show_<n>` resolves, and `growth_mask(order=…)` renders one as a
TextureFlow mask. Why slots and not per-show catalog entries: the engine and the app
compile the catalog in and bind one texture layer per index, so a show can't add ids;
the slots cost every show ≈ 5 MB GPU each, hence only 8. When to use them (deliberately;
never on keyframe + AI-video clips) lives in skills `shader-craft` / `textureflow` /
`projection-story`. Trap: a show that skips `growth_wall` reads nothing on
`growthBloom` / `growthReveal`'s default `field` (13) until `field` is set. Pinned by
`test.py conditioning` (set, relabel, shrink, wrong-size slot) and `test.py growth` (`order=`).

**Growth maps and `growth_mask`** (`wzrd/growth.py`, `growth_tools.py`). Three maps are
arrival times of an organic fill (`growth_regions` per region from each island's deepest
point, `growth_wall` from five seeds on the palest stone, `growth_rise` from the ground up;
the decode is render-engine.md §2.4). They are solved by Dijkstra over a noisy cost field
(scipy, a core dependency now), ≈ 0.4 s each at the canvas, and are deterministic: every
random draw is seeded from a hash of the pack's `pack.json` bytes, so a remade set is byte
for byte the same (`test.py conditioning`). Their seeds and costs are frozen in the map
functions; there is no config. `growth_mask` is the free tool that renders the same kind
of field as a looping video for TextureFlow (`diffusion_mask`, territories, front):
recipes in skill `textureflow` "Setups". Its traps: a mask must start and end empty (both
cycles do; a fill that ends grown cuts the whole wall at the loop's wrap), `seconds` must
equal `texture_flow`'s `n_seconds` and `fps` stay 8 (TextureFlow resamples to 8 fps and
loops the mask to the clip), territory greys rise with the seed index because TextureFlow
sorts its style clusters dark → light, and `mask`/`front` outputs seed every island the
counted seeds can't reach (`growth.seed_islands`) while `territories` never do (an extra
seed would need its own style image). `region=` cuts to `provenance.region_inputs`' box.
`hold` is symmetric (held full and held empty, each); `hold_full` / `hold_empty`
(`growth.frames`, the tool's args) set them apart, e.g. 0.5 / 0.02 = fill a quarter, full
white half the loop, wipe a quarter. Keep `hold_empty` > 0: with 0 the last frame is still
mid-clear and the loop wraps on lit pixels. Old calls stay byte-identical (only `hold` given
→ the old clip to 0..0.45). Pinned by `test.py growth`.

`scripts/growth_mask_batch.py` renders a curation batch of full-screen fills for a show
(`--batch v1`: Dijkstra seeds, conditioning maps ranked directly as the order, combos;
`--batch v2`, built on v1's scores: regions or their islands filled one after another or as
an overlapping cascade, lines/outlines conducting the front, palest/depth orders) into
`<show>/generated/growth_masks[_v2]/` with arrival PNGs, 8-bit maps, sheets, `index.json`
recipes and labeling-page sidecars; `--only <slug>` remakes one. A map ranked as the order breaks
its ties by smooth noise (`rank`), never raster order (an 8-bit map is mostly ties, and a
stable sort turns each level into a top-to-bottom scan). A clean circle needs Euclidean
distance: Dijkstra's 8-neighbour grid grows an octagon.

**Prompt templates** (`prompts.py`, contract P1): `<kind>/<name>.json`
(`{schema, kind, name, prompt, notes, updated, from}`) in two scopes — WZRD
(`library/prompts/`, `WZRD_PROMPTS_ROOT` overrides, resolved like
`WZRD_RECIPES_ROOT`) and the show (`<project>/prompts/`). Listing puts the
show's first, `default` first per scope. Shipped: `segmentation/default`
(the old `prompts.yaml` text, region count as `{n_regions}`) and
`mask/default` (skill `image-prompting`'s non-reflective mask). `{n_regions}`
is the one placeholder and the *caller* fills it with a plain replace —
prompts may hold other braces. Only the app reads and saves them
(`/api/prompts`, the wizard's segmentation step); there is no MCP tool.

**`rectify_surface`** (app-only `tools.py` wrapper → `wzrd/prepare_surface.py::rectify_surface`,
portable): lit photo (projector full white, whole frame) + optional ambient
photo + optional manual `corners` → one **run** in `surfaces/`:
`<run>_lit.png` (rectified lit crop), `<run>_surface.png` (darkened ambient
aligned to the lit crop, else the darkened lit crop), `<run>_ambient.png`
(aligned, undarkened; absent without ambient), `run` =
`YYYYmmdd-HHMMSS[-n]`. Always exactly the canvas (legacy show: 1920x1080),
the whole quad rectified. Manual corners (normalised TL, TR, BR, BL in the
lit photo — `wzrd/detect.py`'s `corners=` override) skip detection and are
used as given, no margin; the reply's `corners` is the quad actually
rectified, so auto → nudge → manual round-trips, and may lie a little outside
0–1 (a corner the light runs past the photo; the crop is black there). An
auto run also replies `detection` (confidence, operator-worded warnings).

**Finding the light** (`wzrd/throw.py::find_throw`, behind auto-detect and the
app-only, read-only **`snap_to_light`**, which snaps the operator's rough quad
onto the light without running anything). The pipeline is in the module
docstring; the why: seen from the projector the throw is a 4-sided shape even
on a bumpy facade, so it fits four straight sides (RANSAC on the blob
outline, then a snap onto the steepest bright→dark step along each side's
normal at ≤ 4096 px) — never `minAreaRect` (a rectangle can't fit a keystoned
throw: 169 px off). Point lights (moon, lamps, glints) are defended at every
stage, not by one filter: isolated clipped hot spots + bloom are masked,
maps scale by percentiles, an opening cuts lamp bridges, RANSAC outvotes a
bulge. With an ambient photo the log-ratio lit/ambient (aligned) is one more
candidate map; exposure and wall albedo cancel in it, and the ambient
candidate snaps on the ratio image, where a building edge next to the throw
cancels too. Candidates compete on one score (per-side edge support × the
light really dropping across each side × contrast × fill), so a bad ambient
can't make things worse. Margin defaults to 0: the edge is found to the
pixel. Traps: from a **single photo** a straight building edge parallel to
the throw's edge is indistinguishable from it (a seeded snap can land on it,
~50 px); only the ambient photo fixes that, so the finder must say it's
unsure rather than guess — `test.py throw` pins the error ≤ 4 px cases and the
must-be-unsure ones (ambiguous dusk photo, a daytime photo with no throw).
Synthetic test throws must *multiply* the wall (light × albedo); an additive
throw makes the ratio map albedo-dependent and the ambient path look broken.
The 0.4 "unsure" line lives twice: `throw.LOW_CONFIDENCE` and the app's
`LIGHT_UNSURE`. A photo with no throw in it
goes through the same path: the wizard's crop rectangle is just manual corners
of the canvas's shape — or, levelled, a *turned* rectangle of that shape (the
wizard does the rotation maths, `QuadEditor.tsx::viewToPhoto`; the tool is
unchanged). **`estimate_tilt`** (app-only, read-only → `wzrd/level.py`) gives
the wizard's Auto-level its suggestion: the length-weighted mode of the
near-horizontal LSD segments (verticals join only when horizontals are few or
scattered: keystone skews them), `angle` = degrees CCW to level, `confidence`
0 = no estimate. Expect a few tenths of a degree off on a real facade (line
families disagree that much); the slider + grid are the final word. Why three files, not one:
the lit crop and the dark surface are different pins with different jobs.
`extract_color_regions` entries
also carry `color` (the map's hex) and `area_fraction`, so a UI can show a
swatch per region.

**Which project a call uses — agents only ever see the show open in the app.**
`project.active_show()`: the call's pin, else `selection.project` in `library.db`
(the app writes it on a show switch and re-asserts it, `state/hub.ts`), else
`WZRD_PROJECT` (headless). No fallback past that: nothing set, or a name with no
folder in the projects root (`WZRD_SCENE=../render-core/examples`), means project
tools refuse with "no show open: ask the operator to open one in the app"
(`active_project()`; `test.py mcp`, `_active_show`), and no `projects/default` ever
appears. Generators still run with no show unless they need a region or `dest="project"`; their
record then has no `project`.

- **Why.** With a `project=` on agent tools, one agent could read regions from one show and
  scene state from another (engine tools read what the app has open), with nothing to warn it.
  No agent can write the value, so the old objection to a shared one (one chat redirecting
  another's output) doesn't apply: only a human switching shows changes it. Accepted: an agent
  can't prepare a show that isn't open, and two agents share the one show.
- **The app keeps explicit shows.** The wizard works on its own show while the engine plays
  another: `/api/render` and `/api/tool` take a top-level `project` (`hub._as_app`, set on the
  call's scope), and app-only tools keep their `project=`. Only the `/mcp` schema lost it.
- **Pinned once, at call start** (`logged_tool`, for `uses_show` tools): a `wait=false` job's task
  copies the pin, so it records and resolves against the show it started on across a switch. Without
  the pin the switch silently files the render under the new show. `NO_SHOW_PIN` pins "none" the same way.
- **Replies name it** (`show`, added by `logged_tool`; absent with no show), and the
  `get_scene_context` status line does too, with a warning when the engine's `scene_dir` isn't that
  show's folder (a standalone `render-core` on :9123). Warning only: writes still go through. Engine
  write replies don't name it; they act on what the engine plays, not on the selection.

`set_project(name)` (app-only: the wizard's Show step) creates/opens a show
and locks its canvas for that call only.

**`project.json`** (gig contract C1, written by the MCP, read by the app):
`{ "schema": 1, "canvas": [w, h], "clip_fill"?: … }` (an old `spend_cap_usd` key is ignored;
`clip_fill` is the app's default for deck clips not made for this wall, `project.CLIP_FILLS`,
set through `set_project(clip_fill=…)` any time; meaning: operator-ui.md "Clip settings"). Absent = a
**legacy project**: tools size outputs from their own args as before.

- **The canvas** is the one pixel frame every surface, segmentation map, mask
  and pack in the project is authored in. `set_project(canvas=…)` sets it
  once — an aspect name (→ its 1K size) or an exact Nano Banana native size
  (`project.native_canvases()`; 2K/4K allowed). Same value again is a no-op;
  a different one, or a canvas for a folder that already holds files, is an
  error. Why Nano Banana's sizes: its surface edits then come back at
  exactly the canvas, so nothing is ever cropped or rescaled ("no drift by
  construction"). The engine scales canvas → projector raster and the
  4-corner alignment absorbs the residual (1.792 vs 1.778 for 16:9).
- **With a canvas**, the sizing args of `build_pack` are refused (`_canvas()` in `tools.py` names the
  offending args); outputs are the canvas exactly. Detection rectifies the
  whole lit quad to the canvas (`detect(output_size=…)`, corners untouched —
  the quad *is* the projector raster). `extract_color_regions` /
  `build_pack` refuse a `surface_image` that isn't canvas-sized.
  `nano_banana` takes its default resolution tier and t2i aspect from it.
- **The aspect rule (D8), everywhere:** an image a model made from a
  reference is mapped back into the reference's frame by **undoing the
  model's crop** — `wzrd.utils.uncrop_to_size` / `uncrop_array_to_size` /
  `uncrop_box`: uniform scale to fit, centred, bands filled from the
  reference or black. Used by `align_to_reference` (subtraction), islands
  (seg map → surface/canvas), pack (masks → surface frame). Photos *into* a canvas are the other direction:
  `conform_to_size` (cover-crop + resize). Plain resizes remain only where
  the mapping really is a raster scale (surface/canvas → pack/projector
  resolution). Measured on real keyframes: residual 4.1 px → 0.12–0.19 px.
  Nano Banana 3 squeezes a reference instead of cropping it at an explicit
  aspect, so `nano_banana` sends one image_1 already has as `"auto"`
  ([hosted-models.md](hosted-models.md), "Output size").
- **Region boxes** (`source_box` from `extract_color_regions`) are padded to
  a Nano Banana native aspect (`islands.STANDARD_ASPECT_RATIOS` =
  `NANO_BANANA_SIZES`), and the `region_surface_image` crop has the box's
  aspect. A story or texture for one region (a tall pillar) is rendered from
  that crop with `aspect_ratio="auto"` → it fits its box back within ~1 px.
  An agent gets a region's crop + mask from `show_info(region=<id>)`
  (`provenance.region_inputs`, the Render panel's auto-fill: cut to the
  padded `source_box`, black outside the region).
- **Photos arrive upright.** `file_io.resolve_input` — the input side of
  every tool — swaps a HEIC, or any photo with an EXIF rotation tag, for a
  decoded, rotated temp copy (`wzrd.utils.upright_copy`; `pillow-heif` is a
  core dependency). PIL ignores EXIF rotation and OpenCV can't read HEIC, so
  without this an iPhone portrait reached tools sideways. TextureFlow's
  byte packer and Kling's aspect pick apply it too (they read files
  directly). `import_photos` brings photos into `captures/`: the newest in
  `~/Downloads` (AirDrop; arrival = birthtime) or given paths, upright, and
  `conform=True` cover-crops them to the canvas — `conform=False` for
  the lit/ambient pair going into `rectify_surface`, which needs the whole frame.
- **Fresh projects boot.** The engine refuses to start without a scene +
  pack, so `build_pack` writes a starter `<project>/scene.json`
  (`pack` → this pack, bpm 120, no layers) when none exists. An existing
  scene and its `.wzrd/design.scene.json` are repointed at the new pack, since
  the scene's `pack` alone decides what the engine loads at boot and a rebuild
  would otherwise silently show the old regions, and the conditioning maps
  (remade for the new pack) would all read absent: the engine binds them only
  when `maps.json` names the pack it plays. A layer whose selector names a
  region or group the new pack lacks moves to the whole wall (`{all, merge}`,
  as a deck import does) and `note` names it (`tools.py::_repoint_scene`,
  pinned by `test.py region_edits`). Map dials need no fixing: they hold
  catalog indices, which every pack's maps share. It also carries each mask's `source_box`
  (from the `islands.json` beside it) into `pack.json` (contract:
  [render-engine.md](render-engine.md) §2.2).
- **`extract_color_regions` outputs:** `region_mask` is the full-canvas mask
  (what `build_pack` takes); `region_crop_mask` / `region_surface_image`
  are cut to the region's box (TextureFlow `diffusion_mask`, Nano Banana
  reference). Before 2026-10-10 `region_mask` pointed at the crop, so packs
  built from it stretched crops over the whole canvas.
- **`load_pack_regions`** turns the show's current pack back into a run, because
  the pack is the only durable record of a show's final regions (runs carry no
  ids or labels, and nothing links a pack to its run). Rebuilding from it must not
  drift: masks are thresholded back to hard edges (a build feathers them) and each
  region keeps the pack's `source_box`, or its clips stop fitting (`test.py
  region_edits`). The pack holds no colours, so they're read from the segmentation map.
- **`edit_regions`** fixes a run by hand (`merge`, `fill_holes`, `split`,
  `remove`, `restore`, `assign`, `paint`). `assign` moves *pieces* (seed points) into a
  region or a new one; `paint` moves every pixel of a `stroke` mask (the app's
  brush, a PNG data URL, scaled to the canvas if it isn't), black included, through
  the same write path (`islands.py::_painted` → `_assign`). A piece is a connected blob of a region or of
  *unclaimed* colour (`quantized.webp` minus every region, opened 5 px so the
  slivers the extraction's own opening left along every edge don't chain into one
  giant piece; runs from a saved pack have no `quantized.webp`, so no unclaimed
  pieces). `region_pieces` (app-only) labels them with the same function
  (`islands.region_blobs`), so the app's ids and the server's agree. A rewritten
  region names its source mask in `was`, which is how the app carries ids and
  labels across an edit. `islands.json` always lists the current regions, because
  the build reads each mask's `source_box` from it; replaced entries go to its
  `retired` list and their files stay, so `restore` undoes any edit, and new file
  names mean a webview never shows a cached mask. A fill never takes pixels
  another region holds, or the additive overlap would double the light there.
  "Hole" means an unclaimed patch this region makes up at least half the outline
  of: holes at the canvas edge count (the kasbah test map has them), which
  `binary_fill_holes`-style filling misses, and the sky doesn't. A hole joined to
  the outside by a thin crack is one patch with the outside, so it fails that test
  whatever its size (why the fill's dial is `seal_gap`, closing cracks first, and a
  minimum hole size isn't offered); `max_hole_fraction` keeps a window's panes open.
  `preview_fill_holes` (app-only) answers with a data URL rather than a file, so
  dragging a dial leaves no files or render records behind.
- **`tidy_setup`** (app-only) runs after a wizard lock-in so a show's folders hold only the final assets: `surface` / `segmentation` trash every file in that folder not pinned in `assets.json` or used by a `decks.json` slot (a folder with no pin in it is left alone); `regions` (after a build the scene took) copies the built run's current regions into `regions/<pack>/` via `wzrd.islands.compact_run` (renumbered `region_mask_NNN_…` names, because `edit_regions` parses the number) and trashes the other runs, `regions/auto/` cut-outs of other packs, and packs the scene doesn't use. Everything goes through `library.delete`, so it is the 30-minute restorable trash. Pinned by `test.py mcp` (show setup) and `test.py region_edits`.
- **`setup_state`** (app-only) keeps the setup wizard's drafts in
  `<project>/.wzrd/setup.json`, paths inside the show stored as `@show/<rel>` so
  a Save-as copy points at its own files, and reports the paths that are gone.
- **Groups ride a rebuild, labels don't.** Groups live in the pack's
  `identity.json` (a rebuild rewrites `pack.json`, into a fresh timestamped
  folder; `build_pack` puts only the machine-made groups from region tags there,
  and identity groups lay over them, same id replacing). `build_pack` copies the show's current groups into the
  new pack (`_carry_groups`, members that no longer exist dropped) but not
  labels: the wizard's new ones must win. A manifest group removed in the UI
  is stored as a `[]` tombstone so it stays gone. The engine refuses
  `identity.setGroups` removal of a group a design or live scene still names
  (a scene naming a missing group fails to load, at the next boot too).
- **Old shows load forever** through `compat.py` (pack `layers` = regions, scene
  `bindings` = layers, selector `id`/`tag` = `region`/`group`, a tags file's
  per-mask `layers` key = `regions`): every Python reader of a pack or scene goes
  through it; everything that writes a scene writes the new keys.

## The hub, the media library and render records (Studio H1)

**Another show's decks into a show** (`deck_import.py`, `/api/project/decks`: GET = what each
show's decks hold, POST `{project, from, scene?}` = import; show setup's "Decks from"). A row
is a layer, so the source draft's layers come too, dark (generator stages and `image` clips
dropped), and the copy is fitted to the new wall: a target the pack lacks becomes the whole
surface, a map dial on the source's own `growth_show_<n>` order becomes `growth_wall`, clips
stay in place and get `wallOk`. Additive and idempotent (a same-name deck gains the tiles it
lacks). **The scene has one writer:** for the show open in the app the caller passes
`scene: false` and adds the reply's `scene_layers` through sceneCommit; the hub writes
`scene.json` + the draft only for a closed show. Master effects (`post`) and `session.json`
are not imported. Pinned by `test.py mcp` (retarget, dark layer, `wallOk`, second run adds nothing).

**A record's args are another show's files once the show changes.** `asset:` / `map:` refs are
expanded before the job row and the record are written, so both hold real paths. Re-running
them in another show ("More like this" on a copied tile, a re-draft) would render that show's
wall with the first show's surface, maps and growth masks. `assets.rebase_args` (the app's
`/api/render/rebase`, called by every re-run: `wallBound.ts::forThisWall`) swaps exactly the
wall-bound files for the open show's own: a conditioning map by id, a pinned asset by role
(also by a crop file's suffix), a pack file by its path in the pack, a `growth_mask` output by
an equal-args render here. What this show lacks comes back in `missing` (a growth mask with
the free `fix` call that grows it here; one grown from a show's own `growth_show_<n>` order
has none) and the operator decides. Style images, keyframes and other clips are never
touched. A new wall-bound kind of file needs a branch in `assets._counterpart`. Pinned by
`test.py mcp` (map swapped, missing reported, style image left alone).

**The hub** (`hub.py`, `python -m wzrd_mcp`): one HTTP process per machine,
bound to `127.0.0.1:8787`, standalone from the engine. `hub.lock`
(`{pid, port, started}` in the library's `.wzrd/`) makes it a singleton —
a second start that finds a hub answering `/api/hello` exits 0, so the
app's spawn race is harmless; a stale lock is taken over. The lock is
released inside uvicorn's graceful shutdown (`__main__.HubServer`):
uvicorn ≥ 0.29 re-raises the SIGTERM it caught once done, so nothing after
`run()` (nor `atexit`) runs on a signal. Shutdown also ends open
`/api/jobs` long-polls at once (`hub.STOPPING`), so a restart takes ~1 s.
**A Python edit reaches a running hub by itself.** "In use" is one test on
`/api/hello`'s `usage` (no running job, no call in flight, no open `GET /mcp`
stream, no agent call in the last 60 s), kept twice: `hub.py::in_use` and the
app's `hub.rs::in_use`. The app's start restarts an unused hub. The hub's
watcher thread (`start_idle_watch`, every ≤ 30 s) also restarts it once its code
(`.py` + `tools_config.json` under `wzrd_mcp/` and `wzrd/`, `hub.code_stamp`) is
newer than at its start, untouched for `CODE_SETTLE_S` (60 s, so an agent's
multi-file edit lands whole), and the hub is unused: `server.should_exit`, then
`os.execv` of the same command (`hub.RESTARTING` keeps `hub.lock`: same pid, so
the app's monitor waits for it instead of spawning a second hub; works headless
and with `--idle-exit 0` too). Other JSON beside the code is not watched: the hub
writes its TextureFlow spec cache there itself, which would loop. **The app's
`/api/jobs?wait=` long-poll is always open:** it stamps activity (the idle exit
waits) but is not a call in flight; counted as one until 2026-11-20, it made every
hub "in use" whenever the app ran, so neither restart ever fired. A Claude Code
session survives a hub restart: its next call re-initialises transparently. It exits after
`--idle-exit` s (default 3600) with no request, no in-flight call and no
running job; the long-lived `GET /mcp` stream a connected client holds open
doesn't count (`hub.Activity`). The app spawns it detached
(`<abs uv> run --directory <repo> --extra mcp --extra engine python -m
wzrd_mcp`); Claude Code attaches with
`claude mcp add --transport http wzrd http://127.0.0.1:8787/mcp`. A
`--stdio` server shares the database (WAL) but its jobs die with it.
**Local only, no key** (`hub.LocalOnly`, outermost in `hub.asgi_app`): the threat
is a web page open in a browser on this Mac, or a DNS-rebinding name, posting to
127.0.0.1:8787 (a `text/plain` POST needs no CORS preflight, and every `/api`
route parses any body as JSON). So a request is refused (403) unless `Host` is a
loopback name on the hub's port, and, when it carries an `Origin`, that origin is
the app's webview or the Vite dev server (`hub.ALLOWED_ORIGINS`). Clients that send
no `Origin` (the shell's `hub_call`, MCP clients, crowd's makers, scripts) pass
unchanged; the webview never calls the hub directly, so there are no CORS
headers. A `--host 0.0.0.0` bind is still refused from other machines. Pinned
by `test.py mcp` (`_hub_local_only`).

**`/api/*`** (`hub.py`, Starlette `custom_route`s on the same app): JSON
over `library.py` / `jobs.py` and the tool modules, errors `{error}` with 400/500.
`hello`, `roots` (+`/remove`), `library/{list, item, index, label, move,
delete, delete_scored, signal, tags}`, `selection`,
`jobs` (long-poll on `version`, or `since`), `jobs/item`, `jobs/cancel`,
`render` (`{tool, args, count, project?}` → each a `wait=false` call of the render
tool, `by: "app"`), `clips/import` (see "Playable clips"), `clips/smooth`, `surface/{alignment,
alignment/previews, depth}` (show setup's lock-in jobs), `estimate`, `spend`, `recipes`,
`textureflow/spec`, the TextureFlow render
queue (`tf/backends`, `tf/queue`, `tf/modal`, `tf/local`, `jobs/reorder`,
`jobs/move` — [textureflow.md](textureflow.md) "The render queue"), and for show setup:
`project` (`?project=` → folder map, assets, roles, canvas choices,
`has_scene`, existing shows; with no show open, only the catalog), `project/assets` (pin / `path: null`
unpins), `project/region_inputs`, `tool` (`{tool, args, project?}` → any non-render tool run synchronously,
its JSON back — refuses `render`-tagged tools ("use /api/render") and
`destructiveHint` ones, so the app never needs a route per setup tool),
`prompts` (GET/POST), `trash`, `trash/restore`, `trash/flush`. The exact
shapes are the route functions — read `hub.py`; the webview's typed client
for the show-setup routes is `wzrd-app/src/api/project.ts`. A route that
starts a job goes through `_start_job` (`wait=false`, `by: "app"`) and joins
a running one for the same `out` (`_running_job`). **Routes and agent tools
run on the hub's one event loop**, so a database read, file scan or image
encode in a handler or tool body goes through `asyncio.to_thread` (`_thread`
in `hub.py`): inline it stalls every other call, `/api/jobs` long-polls included.
Two handlers still run their small SQLite work inline: `jobs/cancel` and `tf/modal`.
Destructive operations (delete) exist **only** here, never as MCP tools: an
agent can't delete by construction.

**Deletes are soft** (show-setup T1/G6): `library.delete` (and
`delete_scored`/`purge`, which go through it) moves each file to
`<media_root>/.wzrd/trash/<t_id>/<name>` — a rename on the media root's
device, else a hidden `.wzrd-trash/` beside the file — marks its `files`
row `missing`, and logs a `trash` row; the reply adds `trashed: [{id,
path}]`. A hub thread (`hub.start_trash_flusher`) flushes entries older
than `library.TRASH_TTL_S` (30 min) every 60 s, overdue ones at start.
Flush unlinks and sets `purged` once the render has no file left; restore
moves the file back (`_restored` before the extension if the path is
taken) and re-indexes it — the embedded tag brings the same render id, and
thumbnails were never deleted (they're keyed by render id). Why: Xander
wanted accidental deletes recoverable; records were already kept (S7).

**The library** (`library.py`): home `~/WZRD/media` (`WZRD_MEDIA_ROOT`),
new renders with no show open (or `dest="library"`) in the Studio *target folder* (selection `target`) else
`inbox/`. With a show open, an omitted `dest` means the show's `generated/`, or the target folder
when it lies inside the show (`library.dest_dir`; Xander 2026-11-12: a show's renders stay with the
show, which overrides the Studio plan's S1). Also the app's own `texture_flow` renders, which `/api/render`
(`hub.py::_app_dest`) sends to the open show's `generated/textureflow/` when the call
sets no `dest` (the target is usually the style images' own folder) — extra **roots** indexed in place (never moved). `.wzrd/` holds
`library.db`, `thumbs/<render id>.jpg` and `intermediates/<job>/`
(TextureFlow's preview videos — scratch, not library items). Generators
reserve paths with `library.output_path` (`project.unique` holds each name in-process, so
parallel jobs finishing in the same second get `_2`, `_3`); `dest="project"` sends one call's
outputs to the project's `generated/`, `dest="project/<folder>"` to that
project folder, an absolute folder sends them there.
`logged_tool` resolves the folder **once, at call start** and pins it as an
absolute path (`library.current_dest`): a `wait=false` render that finishes
after the operator opened another Studio folder still lands where it was
started (S1).

**`library.db`** (SQLite, WAL; the migrations at the top of `library.py`
are the schema — v1 Studio, v2 the trash, v3 the jobs' `backend` / `lane_rank` / `progress`
(TextureFlow queue), v4 the `hap` → `playable` variant rename, v5 the jobs' `filing`
(`add_to_deck` with job ids); version in `PRAGMA user_version`,
migrations run on open). The hub writes; the app reads it `mode=ro` to
browse while the hub is down (the Rust reader ignores `user_version`).

| Table | Key | Holds |
|---|---|---|
| `renders` | `r_<ulid>` (a WZRD render) or `fp_<fingerprint>` (a foreign file) | the creation record (JSON), denormalised `tool/created/project/region/job/parent`, labels `score` (0–9, Xander only) / `tags` / `agent_tags` / `notes`, `signals` (deck adds, plays, live seconds), `purged`, `thumb` (abs path) |
| `files` | absolute `path` | `dir` (abs), `render_id`, `variant` (`master`/`playable` = the clip the engine plays, whatever its codec; schema v4 renamed the old `hap`, and a file tagged before that still says `hap`, read as `playable`), `fp`, size/mtime, probe (`kind`, `codec`: a DXV is `dxv` = DXT1, plays, or `dxv_other`, `w/h/frames/fps/duration_s`), `last_seen`, `missing` |
| `jobs` | `j_<ulid>` | render-tool calls: args, `by`, `pid`, `started`/`ended` (epoch s), `ok`, `error`, `outputs`, `est_usd`, `duration_s`, `cancelled`, `dest`, `size_key`, `remote`, `project`; v3 `backend`, `lane_rank`, `progress`; v5 `filing` |
| `roots`, `selection`, `settings` | | extra roots (home row `home=1`; the projects root is always a row too — show-setup G9, so Studio's tree and the Rust reader show every show's folders; `remove_root` refuses it); the Studio selection `{styles, items, target, project}`; `daily_cap_usd` |
| `trash` (v2) | `t_<ulid>` | soft-deleted files: `path` (where it lived), `trash_path`, `render_id`, `size`, `deleted`, `flushed` (NULL while restorable) |

**Identity lives in the file** (`identity.py`): a render's creation record
is embedded once at creation as the `wzrd` tag — mp4/mov: format metadata
via `ffmpeg -map 0 -c copy -movflags use_metadata_tags` (+~350 bytes, no
re-encode, but a remux into a temp copy, so tagging rewrites the whole file; render-core's MOV reader opens tagged clips, checked by bench);
png: an iTXt chunk; jpg: a COM segment `wzrd=<json>`. webp/gif/webm/heic
carry no tag and are linked by fingerprint. **Fingerprint** =
`<size>-<sha1(first + last 1 MiB)[:20]>`. A path is never an identity:
labels are keyed by render id, so a Finder rename/move keeps them, and the
record outlives a deleted file.

- **Record** (the tag JSON): `{schema: 1, id, variant, tool, args, inputs:
  [{name, path, fp}], parent: <render id>|null, created, est_usd,
  duration_s, job, project, canvas, region, source_box}`.
- **Written by `logged_tool` → `provenance.record_outputs`** after the body
  returns: an output = an absolute media path in the result, modified
  during the call, not an input, not under `.wzrd/`. Never written by tool
  bodies; `save_recipe` is exempt (recipe files aren't renders). A tool
  that knows more returns a private `_provenance` dict: `est_usd` keyed per
  output path, `args` extras, `region`/`source_box`, `parent` (a path, or a
  render id — a TextureFlow finish names its draft's), `paid`,
  `variant_of: {clip path: source path}` — that clip shares the source's id —
  and `record` (extra top-level record fields: `rectify_surface` stores the
  rectified quad as `corners` + `manual_corners`, so the UI can reload a
  trial's quad and slider args from its record; `texture_flow` stores
  `textureflow` = the server's `request_id`, backend, stage and draft bundle,
  [textureflow.md](textureflow.md)).
- **Indexing on open** (`library.list_folder`): unchanged files (same
  size + mtime) are free; new/changed ones are probed on a 4-thread pool
  and show as `pending` until the next listing. Identity order: embedded
  tag → a known fingerprint (a moved untagged file) → a legacy `.meta.json`
  sidecar (absorbed, left on disk, never written into the file) → foreign
  (`fp_…`). A row whose path vanished but whose fingerprint reappears
  elsewhere follows the file. Vanished files get `missing = 1`; a trash
  flush sets `purged` once a render has no file left.

**Jobs** (`jobs.py`, MCP tool `jobs` in `studio_tools.py`; cancelling is the app's, `/api/jobs/cancel`):
every render-tool call is a `jobs` row. `wait=false` runs the body as an
asyncio task in the hub (`jobs.detach`) and replies `{job, status:
"running", dest, eta_s}` once the call is *submitted* — it passed its
checks (`check_spend` signals it; `make_playable` calls `jobs.submitted()`) — or
straight away with the error/result if it ends first, so a cap refusal or
bad `region=` still fails synchronously. Remote calls register with
`jobs.set_remote` (`modal|<call id>` via `.spawn` + `.get`; `fal|<endpoint>|<request id>`
via `fal_client.submit` + `handle.get`) so `cancel` stops the billing side
first, then the task; Nano Banana has no remote handle. A job whose process
died without `ended` reads **lost** (pid check on read); cancelling a lost
job still cancels its recorded remote call. A `texture_flow` job waiting in a
lane reads **queued** (`lane_rank` set; cancellable, no remote side) and its
ETA + progress come from `tf_queue` / `tf_eta` ([textureflow.md](textureflow.md)
"The render queue"); for other tools ETA = median `duration_s` of
the last 20 successful jobs with the same tool + size args (`SIZE_ARGS`).
Queued jobs count for the idle exit and (Modal, with their pre-estimate) the spend cap.
Pre-call estimates live in `jobs.ESTIMATORS` (registered by the tool
modules; shared by `check_spend` and `/api/estimate`). A job's `dest` is
the folder its outputs land in — `make_playable` records its source's folder.

**The agent's Studio tools** (`studio_tools.py`, S18 permissions): it may
read the selection (`studio_selection` — "these styles" = its `styles`,
renders land in its `target`, "this one" = its `deck` pick) and watch jobs
(`jobs`); delivery into decks is `add_to_deck` (above). Scores, labels, moving,
renaming, deleting, cancelling and curating decks are the operator's, on `/api` only (2026-10-26: the agent tools for
them — and `find_renders`, the score-aware render search — were removed;
`agent_tags` keeps what agents wrote before, shown read-only ✦). Skills
`textureflow` and `run-sheet` teach the loop: selection → `wait=false` +
`jobs` → `check_frames`.

**Network outages** (`netwait.py`): a render whose connection drops stays a running job, shows "waiting for internet" (`net_wait_s` on the job, in memory, so only the process running it reports it) and resumes by itself. What "resume" means depends on the backend, and that is the point of the module. FAL, Modal and the desktop server hold a remote job, so re-asking is free and the result is still there: a 60 min budget. Google has no job (`generate_content` is one request/response; the Batch API can poll but runs on a 24 h window), so a reply lost mid-flight is gone and the request is sent again: a 15 min budget, at most 3 re-sends once it may have been billed (the SDK adds one internal retry per attempt), while connect failures with the network down are free and uncounted. Traps: FAL must never re-submit on a connection error, that buys a second video; the Google client needs its per-attempt timeout, or a silently dead socket hangs the job forever (per resolution, 120 s at 1K, see hosted-models.md). A job stuck remotely is not an outage: Pika and FAL give up on one after their own stall cap and submit again (hosted-models.md). Pinned by `test.py netwait`.

**Spend cap** (`jobs.py`): daily and global, default $20/day
(`settings.daily_cap_usd`; set in the app through `/api/spend`). Today = local midnight on, the sum of `est_usd` over
`jobs` — a running job counts with its pre-estimate (`check_spend` writes
it onto the job), so a parallel batch can't overshoot. A failed or cancelled
job counts $0 if no remote call was registered (refused, still queued), else
its pre-estimate, since the provider may have billed (the rule:
`jobs.py`'s docstring; pinned by `test.py mcp`). Paid tools call
`provenance.check_spend(<pre-estimate>, allow_over_cap)` before the remote
call; their result carries `spend: "$x of $cap today"` and a warning from
80 %. Pre-estimates vs recorded cost: Nano Banana tier price × images
(recorded: token usage), Kling list price × seconds, TextureFlow $0.20 /
$0.03 without upscales (recorded: billed container seconds × the endpoint GPU's list price, `_TF_USD_PER_S`: $3.03/h RTX PRO 6000;
`backend="local"` — the desktop GPU — is $0 and unpaid, [textureflow.md](textureflow.md)).
Prices: [hosted-models.md](hosted-models.md). `project.json`'s old
`spend_cap_usd` is ignored.

**`region=<target>`** on `nano_banana`, `kling_*`, `texture_flow`,
`make_playable`, where a target is `<region id>` or `group:<group id>` (the same string
in render records and `decks.json` row keys; region ids can't contain `:`):
`provenance.region_meta` looks it up in the pack the call's show's
`scene.json` points at (else the newest `packs/*/pack.json`) and records the
box: a region's `source_box` (else `bbox`), or a group's union of its members'
boxes padded to the closest Nano Banana native aspect (`provenance.group_box`;
render-core's `pack::native_aspect_box` is the same rule, both assert the same
test vectors, so change them together). `region_inputs` for a group cuts the
union of member masks and the surface (black outside it) to that box. Unknown
target or no pack → refused before any spend. Changing a group's members moves
its box, so clips already rendered for it no longer line up: re-render.

## Playable clips (Studio S8)

The engine plays DXV3 DXT1 and HAP, so a render that should reach the wall
gets a playable `.mov` **beside its source, same stem, same render id**
(`variant: "playable"` — labels are shared; the mp4 stays the master, the clip is a
disposable cache). The tool is `make_playable` (the library side
`wzrd.clips.encode_clip`); a reply describes the clip under `clip_info`. **What it
writes** is `clips.clip_codec_for`: `hap_alpha` for alpha (a DXT1 has none, and
a DXV goes by its header tag since ffmpeg reports every DXV as `rgba`),
`hap_q` for a HAP Q or `YCG6` source, else `default_clip_codec()`: `dxv` on an
ffmpeg ≥ 9.0 that has the encoder (about 23 % smaller than HAP, same BC1
compressor, Resolume plays it), else `hap` with a logged warning; that one
function is the switch to undo. DXV gets no pad filter: the encoder pads its
own texture and the file keeps its true size. Writing DXV from a script,
set frame timestamps: at pts 0 Resolume shows one frame or black with no error,
which looks like a format failure. `media_tools.make_clip`: a source in a temp
dir (a downloaded URL), under `.wzrd/` or in an unwritable folder sends the clip
to the library instead; re-running replaces the render's own `.mov` (written
temp + rename, so the engine playing the old one keeps its inode). A `.mov`
source's clip is `<stem>_hap.mov`, even holding DXV. **Only a file with our
embedded tag is ever replaced:** a foreign file of that name stays, including
one linked to this render (below), or `make_playable(codec=)` would overwrite
Resolume's original.
**Outside footage** (`make_playable(canvas_fit=)`, `clips.canvas_fit`): never bigger than the show's canvas, since every extra pixel is disk and decode time the wall can't show; fps capped at `MAX_CLIP_FPS` (60). `auto` crops to the canvas aspect only within `CANVAS_CROP_TOLERANCE` (10 %), because a bigger crop cuts off what someone sent (a face, a title); further off it keeps the whole picture and the tile's Fit decides. It skips reuse: a same-stem `.mov` beside the source is its original size.
**Reuse on drop:** `find_existing_clip` runs first in `plan_import`, and in
`make_playable` with neither `codec` nor `out` (an explicit codec always encodes:
asking for `hap_q` mustn't return a DXT1). It looks only in the source's own
folder at `<stem>.mov`, `<stem>_hap.mov`, `<stem>_<n>.mov`, and matches by content,
since a foreign file's render id and dates say nothing: playable, keeps alpha,
equal size, frame count and fps, then 64×36 gray frames at 25/50/75 % of the
length with mean difference ≤ 4 at each. On 300 real pairs true ones top out at
1.96 and the closest different pair is 7.70; one frame isn't enough, since
different clips open equally dark. **ffmpeg below 9.0 misses true pairs** on
sheared frames. Accepted by Xander: a lightly re-graded `.mp4` of the same length
may keep playing the old `.mov` (the toast names it; rename it to force an encode),
and a match elsewhere costs one encode. A match is **linked in `library.db` only and never written**
(`library.link_variant`, `reused` in `record_outputs`, whose age test would
tag a file made seconds ago): a tag would rewrite Resolume's original. The link
gives the next drop its answer with no ffmpeg. A clip with its own embedded
tag isn't linked, as the tag would win on re-index. A first look costs about 2 s
of ffmpeg a file (mostly seeking in the mp4), so `_PLAN_WORKERS` runs four and the
deck waits for the plan: 97 unindexed 1080p files took 158 s on a loaded machine, 1.8 s on the second drop.
`texture_flow` and `kling_*` run it after download (`playable=True`;
`attach_clip` sets `variant_of`); `make_playable` does it for any video
(`region=` files a source that records none). **Files dropped on a clip deck**
go through `/api/clips/import` → `media_tools.plan_import`: each file is
ready as it is (a HAP, a DXV, a still, or a source with a clip beside it),
converts, or skips with a reason, and one bad file only skips itself. Clip
paths are reserved up front and passed as `make_playable(out=)`, because two sources
can share a stem (`a.mp4`, `a.mkv`) and the deck must know the path before the
file exists; `out` is left out of a call's inputs in `record_outputs`, or the
file it just wrote would read as an input and never get its record (and a
re-drop would convert again). Conversions
queue on `CLIP_SLOTS` and run niced, since a batch may land during a show. **Smoothing** (`smooth_clip`, app-only,
`/api/clips/smooth`) bakes in-between frames: `wzrd/interpolate.py` pipes ffmpeg → `wzrd/native/vt_interpolate.swift`
(Apple's `VTFrameRateConversion`, built on first use into `~/.cache/wzrd/`, macOS 15.4+ and the Xcode tools) → the clip
encoder (the default codec; HAP Q stays HAP Q; a clip with alpha is refused), to `<stem>_smooth<N>x.mov`: n × N frames, same duration, same render id, different stem, so a delete never
takes the original along. Everything is raw RGBA with no colour management on purpose: Core Image darkened tagged
clips. The last in-betweens lead back to the first frame so a loop stays seamless; a cut holds instead of morphing.
Smoothing reads a HAP / DXV from its `.mp4` master when one sits beside it (`clips.py::clip_master`). A seamless loop
is not baked here: the engine cross-fades it live ([render-engine.md](render-engine.md), "Seamless loop").
**Depth map** (`estimate_depth`, app-only render job, `tools.py`; `/api/surface/depth {image, project}` starts it, or replies `unavailable`): show setup's "Lock in this crop" runs the depth model (`wzrd/depth.py`; Depth Pro 2 L by default) on the run's ambient photo, else its lit crop, writes the model's map `<surfaces>/<run>_depth.png` (16-bit, inverse depth, near = bright, 0 = sky/void), then tunes it (next paragraph). A crop that is no longer the show's `surface_lit` when the model finishes pins nothing (`superseded`). `build_pack` takes the crop's tuned pair by name when it exists, else the model's map (`_crop_depth`). The endpoint trashes other runs' `*_depth.png`, `*_depth_tuned.png` and `*_relief.png` beside it, as the alignment clip does. **The model runs in a throwaway uv environment** (`wzrd/depth_worker.py`, `uv run --no-project --with <the backend's package>`): torch and mlx-vlm are gigabytes (mlx-vlm also needs OpenCV ≥ 4.12 against this repo's < 4.11 pin), and a multi-GB model must not live on in the long-running hub. **Backends:** `depthpro2` (default; Apple's Depth Pro 2, size L, PyTorch on MPS or CUDA, bf16, at the crop's size, no Triton) and MoGe-3 Large (`moge3-mlx` on Apple Silicon via the `mlx-community/moge-3-vitl-mlx-fp32` port, `moge3-torch` on Linux, which needs Triton). First run per machine downloads packages + weights (Depth Pro 2 L ~1.4 GB into the torch hub cache, minutes); then ~8 s per crop on an M2. **Depth Pro 2's weights are licensed for research use only** (Apple ML Research Model License; Xander accepted it for his own shows on 2026-11-23); a product or a public release switches `default_backend` back to MoGe-3 (MIT). Depth Pro 2 has no validity mask, so the worker calls everything past `DEPTHPRO2_SKY_M` (1 km) sky: on the pannenhuis crop that masks the same 3 % MoGe's mask did, gaps between branches included. Side by side on three shows (fey, pannenhuis, stadsmakers) it is as good or sharper everywhere: lanterns, branches, railings. L over H+ (Xander's call): half the time (~8 s vs ~17 s) and a third of the disk, near-identical maps; H+ alone also read window glass as deeper than the wall. Flip viewer (MoGe / H+ / L, arrow keys) in `test_results/depth_test/depthpro2/index.html`. Its predecessor Depth Pro v1 lost the first comparison (noisy sky; `test_results/depth_test/`). Old shows keep the map they were made with until their crop is locked in again or their depth is tuned.

**Depth tuning** (`wzrd/depth_tune.py`, whose docstring is the contract; app-only `tune_depth`; `tools.py::_apply_tuning`): the model's map spends its range on whatever is in frame (a tree, the street, the wall's tilt: pannenhuis's facade got 9.5 % of it), while a show wants depth relative to its surface. One trimmed plane fit finds the wall (a plane's inverse depth is affine in pixel coordinates), and four dials refit the map to it: **near / far** (offsets from that plane; nearer = foreground, flattened into the wall around it; farther = background, 0 = no surface), **flatten** (how much of the wall's tilt comes out; default all of it), **detail** (the size that splits relief from the rest), **smooth**. Out come `<run>_depth_tuned.png` (the same contract as the model's map, so every reader of `depth.png` is unchanged) and `<run>_relief.png` (16-bit, signed, 32768 = flat). `_apply_tuning` pins them as `depth` + `relief` (the model's map as `depth_model`, which also keeps it out of `tidy_setup`'s trash), copies both into the crop's packs (`attach_depth`; `relief.png` before `maps.json`, the file the engine watches) and remakes the conditioning maps. Dials persist in `<show>/depth_tuning.json` with the model map's name: a new crop keeps flatten / detail / smooth and opens the range again (its offsets are measured on one map). No file = `DEFAULTS` (range open). **Why these choices:** there is no separate "massing" map, because the depth map with flatten at 1 is it, and the existing `surface_depth` effects get it for free; cut foreground is flattened rather than voided so it stays a lit surface (`surface_mask` unchanged) and Parallax doesn't tear at it, while cut background joins the sky; the range defaults open because foreground can be the subject (stadsmakers' boxes stand in front of its curtain). `depth_normals` scales its slopes per show (`NORMALS_P90_LEAN`), so `conditioning_field`'s calibration holds however a map is tuned. The Depth step's pictures come from `/api/surface/depth/preview {project, dials?, relief?}`: the same `Tuner` on a 640 px copy, cached per model map (`hub.py::_DEPTH_TUNER`), ~20 ms; computing them in the webview was rejected, since a second implementation would drift from what Save writes. `test.py depth_tune` pins the cuts, flatten, the relief's sign and the dials' round trip. Trap: `wzrd/walker.py`'s `hide_margin` is in depth-map units, and a tuned map spreads the building over the whole range, so the same step is a larger number than on an untuned map.

**Alignment clip** (`alignment_clip`, app-only render job; `/api/surface/alignment`: GET = the map catalogue for the wizard, POST `{image, out, maps?}` = start; `/api/surface/alignment/previews {lit, dark?}` = every map simulated on the wall via `align_aids.simulate_previews` → the wall model, ~1.3 s, cached under the library's `.wzrd/align_previews/<sha1 of the crops' paths + mtimes>/`, newest 12 kept): show setup's "Lock in this crop" turns the lit crop into a loop of the chosen `wzrd/align_aids.py` maps (9 to pick from, default `DEFAULT_MAPS` = edges by direction, all edges on grey, structural lines, colour flatten; each 3 s hold + 1 s fade, played in the catalogue's order), at the crop's own size and 12 fps, encoded straight to DXV at `<surfaces>/<run>_alignment.mov` (the mp4 is scratch). ~11 MB per map at 1376×768 (line maps compress well, photo-like ones less). The endpoint trashes (soft delete) the other `*_alignment.mov` beside it, since only the locked crop lines up. Why these maps: they were picked by simulating 16 candidates through the wall model at 0 / 3 / 6 / 24 px off (the module's docstring has the one-line role of each). The app files the slot (operator-ui.md, Clip decks).
A cold start waits ~10 s for Apple's model. Elsewhere `available()` is false and the app hides the action. No `.thumb.jpg` is written
any more — thumbnails live in the library cache. **ffmpeg must be ≥ 9.0 with `hap` + `dxv` encoders:** below 9.0 its decoder
shears DXV clips whose width isn't a multiple of 16, with no error, and Homebrew's plain `ffmpeg` has no `hap` (so a Mac runs
`ffmpeg-full`; any `brew upgrade` touching plain `ffmpeg` re-links it on top: `brew unlink ffmpeg && brew link --overwrite --force ffmpeg-full`).
The hub logs what's wrong at start (`clips.ffmpeg_problems`) and a conversion refuses with that fix; `hub.rs` adds Homebrew's folders
to the spawned `PATH`, since a Finder-launched app has none. The ffmpeg side is
`wzrd/clips.py`: HAP's sides padded (centred, black) to multiples of 4, fps and
frame count kept, the first audio track kept as PCM (what the engine
plays: [render-engine.md](render-engine.md) §2.16); codec is a parameter. The pad is an expression on
the frame it receives, not on probed sizes: ffmpeg applies a phone video's
rotation first, and sizes probed from the stream made the encode fail. `extract_frames`
pulls stills (`"first"`, `"last"`, seconds, or `count` evenly spaced) into
the library. A clip is 5–10× an H.264's size: move mp4s, make clips where they
play.

**Legacy (pre-Studio) clips** in `<project>/generated/` with C2
`.meta.json` sidecars still work everywhere a record is read: recipes walk
the sidecar chain, `get_scene_context` lists them, indexing absorbs them.

## Style recipes (gig P7, contract C6)

The global TextureFlow look library: `library/recipes/<name>/{recipe.json,
style_N.jpg, preview.jpg}` in this repo (`WZRD_RECIPES_ROOT` overrides —
D16: the default is what a Finder-launched app sees). Code:
`recipe_tools.py`. Hand-curated and agent-saved recipes share the folder.

- **`recipe.json`**: `{schema: 1, name, when_to_use, notes, prompt, images:
  [file names beside it, or URLs], args: {…}, source: {clip, project, seed,
  size, region, rendered, saved} | null}`. `args` is the look plus the output
  size (the owner's call: a recipe renders at the size it was saved with unless
  the caller passes one): `_TARGET_ARGS` strips media (`images` sits beside it;
  `control_input` / `diffusion_mask` belong to the region), `seed` (kept in
  `source`) and WZRD-local args. Recipes saved under the pre-v2 spec hold their
  size only in `source.size` (as `width`/`height`); `apply_recipe` fills it in as
  the default (snapped down onto the spec's `step`, with a warning, when it's off
  it; a size outside the spec's range is left out, with a warning). The size names live once in `tf_spec.OUTPUT_SIZE` (recipes and
  the ETA's `jobs.SIZE_ARGS` read them; `test.py textureflow` checks them
  against the spec snapshot). `prompt` = the image prompt the style
  images were made with, lifted from their own sidecars when known.
- **`save_recipe(name, from_clip, when_to_use, …)`** walks the clip's
  render record (the library database, else a legacy sidecar chain;
  `parent` links to the `texture_flow` call — a playable clip shares its mp4's
  record directly), copies the style
  images downscaled to 768 px JPEG (IP-Adapter sees 224 px; ~100 kB each,
  so they're committed) plus a 640 px preview frame. Folder names are
  slugified lowercase; written via a temp dir + rename; an existing name
  needs `overwrite=true`.
- **`texture_flow(recipe=…)`**: `apply_recipe` merges recipe args as
  defaults under the caller's non-null args (`images` too), drops recipe
  args the TextureFlow spec doesn't know (renamed/removed since the recipe
  was saved; a `warnings` entry in the reply + a log line; the hub also
  logs every such recipe arg at start, `tf_spec.check_recipes`) and refuses a
  shaped recipe (`use_controlnet1` / `denoise < 1`) without a
  `control_input` — that would render near-black. `images` is optional
  only with a recipe. The *merged* args go into the record (`_provenance`
  `args`), so a clip rendered from a recipe can be saved as a recipe again.
- **`list_recipes(name?)`**: a compact row per recipe (`look` = a one-line
  summary of the args), or one recipe in full with absolute paths.
- `library/recipes/.gitignore` keeps video out of git. Seeded with one
  example, `tree-of-life` (the TextureFlow smoke render's Eden style images
  and args — a demo look, not venue-tuned); `projects/` held no real
  `texture_flow` sidecars to seed from on 2026-10-12.

## Agent feedback

One growing markdown inbox the stack gets fixed from: `~/WZRD/agent-feedback.md`
(`WZRD_FEEDBACK_FILE` moves it; `test.py` points it at a temp file). It sits
outside the repo so every worktree and every client (the hub, `--stdio`, crowd
agents) writes the same file, and agents need no filesystem access: they call
`report_feedback(kind, summary, details, tools?)`, which stamps the time, show
and MCP client. The instructions' preamble tells agents to report the moment
something goes wrong or is unclear, and to file a `learning` when a result
they looked at taught them something about the craft: that is the skills'
self-improvement loop. Learnings are never appended to skills by the agent
that has them; the triage pass folds them into the named skill as a
condensing edit, so skills stay short. `logged_tool` also appends a `crash` entry
(args + traceback tail) for every non-`ToolError` exception, so bugs land even
when the agent doesn't report; refusals (`ToolError`) don't, being the
expected path. Appends only: the triage pass (repo skill
`.claude/skills/agent-feedback`) renames the inbox before reading it, records
an outcome per entry in `agent-feedback.archive.md`, and that archive is how a
returning issue shows up as a regression.

## File map

| File | Role |
|---|---|
| `server.py` | FastMCP instance, `tool()` stack, config gate, module imports, instructions (preamble + `_JOB_MAP`) |
| `skill_catalog.py` / `skill_tools.py` | skills scan + index / `load_skill`, resources provider, prompts |
| `light_tools.py` | `check_keyframes` (one call: subtraction, misalignment and the wall view, with a `do` line per keyframe), `subtract_background`, `simulate_projection` (runs `render-core --simulate`, so it needs a built engine, not the app), `<show>/wall_model.json`, the show's Wall correction (`_saved_wall_correction`, read-only from the engine's `session.json`) — [wall-model.md](wall-model.md) |
| `tools.py` | wzrd wrappers: the app-only setup steps (`rectify_surface`, `estimate_tilt`, `snap_to_light`, `extract_color_regions`, `build_pack`, `estimate_depth`), the wizard's `setup_state` + `tidy_setup`, region editing (`load_pack_regions`, `edit_regions`, `region_pieces`, `preview_fill_holes`), and `texture_flow` with its client (submit, poll, `adopt_local`) |
| `media_tools.py` | `view_media` (the one look tool, below), `concat_videos` (→ `wzrd/concat.py`), `make_playable` / `extract_frames` + the C3 clip helpers (→ `wzrd/clips.py`), `check_frames` (→ `wzrd/check_frames.py`: numeric clip QC — flash rate, loop seam, haze, lit share, still-vs-surface shift; + `wzrd/timeline.py`: how a video moves, in words, a chart (`show="chart"`) or CSV; it describes, only `checks` judge, because Xander rates lively clips higher; metrics, thresholds and their reasons in the module docstrings) |
| `google_tools.py`, `fal_tools.py`, `pika_tools.py` | hosted models — [hosted-models.md](hosted-models.md) |
| `engine_tools.py` | engine authoring slice — [render-engine.md](render-engine.md) §2.7 |
| `vj_tools.py`, `desk.py` | the VJ's seat: `vj_*` tools and their link to the app ("The VJ's seat" above) |
| `stills.py` | a piece of the design scene (a layer, a generator alone, the whole scene) rendered offscreen by `render-core --still` from a temp folder with the show's maps + calibration; used by `view_media`, `upsert_effect`'s memory film and its app-closed compile |
| `project.py`, `project_tools.py` | the local project folder (a render-core scene dir), `LAYOUT`, `project.json` + canvas, which project a call uses; tools `set_project`, `import_photos` (app-only), `show_info` (the agent's read of a show: canvas, regions, assets, a region's inputs) |
| `assets.py`, `prompts.py` | named project assets (`assets.json`, `asset:` / `map:` expansion, resolution); prompt templates (WZRD + show scope) |
| `_text_result.py`, `_log.py`, `_keepalive.py` | result encoding; logging/errors/timing + call scope, injected params, job rows, record hook; 15 s progress pings during remote calls (all paid tools, TextureFlow included) |
| `hub.py` | the hub: `hub.lock`, idle exit, restart onto new code, trash flusher, `/api/*` routes |
| `library.py` | media root + roots + selection, `library.db` schema/migrations, indexing, labels, move/rename, soft delete + trash, generator output routing (`dest`) |
| `compat.py` | read old packs and scenes under the new words (see above) |
| `identity.py` | fingerprint, the embedded `wzrd` tag (read/write), probe, thumbnails, ULIDs |
| `netwait.py` | keep a render alive through a network outage (`through_outages`) |
| `jobs.py` | job rows, status (lost = no `ended` + dead pid), ETA, estimators, `wait=false` detach + cancel, the daily spend cap |
| `studio_tools.py` | the agent's view of the Studio: `jobs`, `studio_selection` |
| `shelf_tools.py`, `deck_rows.py` | agents' deliveries: `add_to_deck` (append-only into `decks.json`, with its own compare-and-swap write) and `file_effects`; `deck_rows.py` is the hub's twin of the app's `deckRows.ts` (which row a clip files into) |
| `provenance.py` | render records for every output (`record_outputs`), legacy sidecar reads, `region=` → region/group box |
| `growth_tools.py` | `growth_mask`: growth fields (`wzrd/growth.py`) on the open show as mask / territories / front videos for TextureFlow |
| `walker_tools.py` | `walk_character`: a sprite sheet walks a route over the open show's canvas, hidden by nearer parts of its `packs/<pack>/depth.png`, as projector light + a DXV clip (`wzrd/walker.py`; the how and why are its docstring). Refuses a show with no depth map. The sprite is **one** sheet from one `nano_banana` call, never a call per frame: separate calls drift and the character flickers (skill `character-walk`) |
| `sheet_tools.py` | `rectify_drawing`: a phone photo of one of the show's drawing sheets squared onto its canvas (`wzrd/sheets.py`, whose docstring has the how and why: the photo matched to the show's own `print/` pages and bent until the printed lines coincide, then those lines removed and faint pencil brought up). Free. A photo that isn't a sheet is a ToolError (the hub's 400), which the Crowd Conductor reads as "use it as a picture" |
| `recipe_tools.py` | style recipe library: `list_recipes`, `save_recipe`, `apply_recipe` (the `texture_flow(recipe=)` merge) |
| `deck_import.py` | another show's decks, tiles and layers into a show, fitted to its wall (`counts`, `import_decks`; the hub's `/api/project/decks`) |
| `tf_spec.py`, `textureflow_spec.json` | TextureFlow's published arg spec: cache → committed snapshot, background refresh from the app's `spec()`, the generated `texture_flow` params/docs, unknown-arg checks — [textureflow.md](textureflow.md) |
| `textureflow_local.py`, `tf_queue.py`, `tf_eta.py`, `tf_eta_3090_samples.json` | TextureFlow's desktop client (wire contract v1 + the additive queue routes), the render queue (Modal lane, local view, moves, SSH start, re-adoption, progress) and the stage-time ETA model + its 3090 priors — [textureflow.md](textureflow.md) |
| `feedback.py` | the agent feedback inbox: `report_feedback`, `record_crash` (called from `_log.py`) |
| `local_tools.py` | `capture_camera_snapshot` (off by default) |
| `file_io.py` | input resolution (URL / path → a local file, photos upright) |
| `__init__.py`, `__main__.py` | the env load on import (process env, then `.env`, then `~/.eve`); the entry point (hub or `--stdio`) |

## Adding things

- **A tool**: write the async body in the fitting module, decorate with
  `@tool(...)`, add a `tools_config.json` entry, add it to its job row in
  `server.py::_JOB_MAP`, mention it in the skill whose workflow uses it. A new module is imported in `server.py`.
- **A skill**: a folder with a quoted-description `SKILL.md`; it appears in
  `load_skill`'s index, resources and (if `kind: workflow`) prompts with no code
  change — name it on its job row in `server.py::_JOB_MAP` so the instructions
  route to it. Restart the server; clients re-read instructions on connect.
- Verify: `uv run python test.py mcp` (boot, text-only results, all three skill
  surfaces, prompts match workflows). Point `WZRD_MEDIA_ROOT` at a temp dir in
  tests so they don't write into the real library.

## Considered, not done

- **Session-scoped tool visibility** (FastMCP `ctx.enable_components`: a skill
  load unhides its tool group via `tools/list_changed`). Hidden tools the
  agent can't see are a discoverability risk, client support for the
  notification varies, and Claude Code already defers MCP tool schemas.
- **MCP Tasks** (`task=True`, spec background tasks) for the multi-minute
  renders: progress keepalives cover today's clients; revisit when Claude
  clients poll tasks.
- **Search transforms** (`BM25SearchTransform`): replaces the catalog with
  search + call proxies — worse UX at about 30 tools.
