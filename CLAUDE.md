# CLAUDE.md

## 1. Mission

WZRD is an **AI-native VJ tool for projection mapping**: a Resolume-style realtime engine with full operator control, plus an MCP server through which an agent sees the show and works in it (hosted generators, shader authoring, scene edits), on a show built from one photo of the surface (regions, depth, conditioning maps). Three cooperating parts:

- **Python toolkit** (`wzrd/` + `wzrd_mcp/`) — turns photos of a surface into a show (crop, segment, regions, pack) and, through the MCP server, gives agents the generators (images, video, textures) and the engine-authoring tools.
- **Rust engine** (`render-core/`) — a wgpu compositor that plays a show on a projector: headless from `scene.json` with WGSL hot-reload, or in-process inside the app.
- **Tauri app** (`wzrd-app/`) — the operator's Resolume-style VJ desk around the engine.

`crowd/` (own `CLAUDE.md`) is an add-on: an audience sends ideas from phones and agents turn them into pieces on the wall. WZRD never imports it and runs unchanged without it.

**Who it's for and where it's heading.** First, Xander himself: WZRD is the instrument he performs with, at the booth as a performer with one hand on a knob, never as a programmer mid-show. It is also the visual half of his own show, whose audio half is the AI music studio in `~/Documents/GitHub/AI_Audio` (the show: vault `Events/own_performance.md`; "vault" is `~/Documents/me`). The first scope is built and works: WZRD runs a whole show without anyone touching code. So the work now is the next level: what, after many gigs, real audiences and operator feedback, would make it click, and which features that needs. The next live gig still sets the order of work (its plan is in `docs/TODO/`), and for any product trade-off the north star is `docs/reference/user_design_spec.md`. Second, perhaps a product: nights sold to events and festivals, where the crowd writes the story and the artist owns the look. Xander hasn't decided that (vault `WZRD/CLAUDE.md`; what it would need from the code is the proposal in `docs/TODO/commercial-readiness.md`), so build for it only when he asks.

Nothing deploys from this repo.

**This codebase is yours:** how it's built is your call, and you'll keep building on it.

## 2. Blast radius

**Costs money or reaches beyond this Mac:**
- **Paid generators** — `nano_banana` (Google), `kling_*` (FAL), `pika_h3_image_to_video` (Pika), `texture_flow` on Modal. Each call counts against a daily, global spend cap. Run them when the task is making content; ask Xander before a speculative batch or a model-comparison sweep.
- **The live leg** — `promote` (design → wall) is the operator's act in the UI. Agents reach live only through the `vj_*` tools, which the app refuses unless the operator's AGENT switch is on; never flip that switch yourself.
- **The TextureFlow endpoint** (Modal apps `textureflow` + fallback `wzrd-textureflow`, env `wzrd`) is built and deployed from the separate `textureflow-lab` repo (`~/Documents/GitHub/Gigabrain/VJ/textureflow-lab`, every push to its `main` redeploys). Change it there, never from here.

**Free to run and iterate on without asking:** `test.py` (Modal and hosted APIs are faked), `cargo build`/`run`, headless engine runs, `render-core --still` / `--simulate`, the perf gate's quick check, `pnpm build`, the free MCP tools (`simulate_projection`, `subtract_background`, `check_frames`, `view_media`, `make_playable`, `show_info`), and design-leg authoring (`get_scene_context`, `upsert_layer`, `upsert_effect`).

## 3. Documentation map

| Doc (`docs/reference/`) | Open when |
| --- | --- |
| `render-engine.md` | touching `render-core/` or the engine glue in `wzrd-app/`: the contracts (`scene.json` + stages, pack, RPC + telemetry, WGSL inputs, `#import` modules, blurred reads, design/live legs, agent authoring, alignment warp, feeds, `--still`, overlay, the LED link's OSC contract), perf, staying up (GPU errors, crash restart, `~/WZRD/logs`), module map, portability lines + native preview (§1b), rejected approaches. |
| `operator-ui.md` | touching `wzrd-app/src/` or the shell's `src-tauri/` modules: rooms (Studio/Show/Align/Debug), the aim (fire/cue), FX stack + effect picker, mixer, decks, show-setup wizard, OUTPUT switch, project switcher, hub client, browser bridge, traps. |
| `mcp-server.md` | touching `wzrd_mcp/` or its skills: registration stack, skills + job map, the hub, media library + render records, projects + locked canvas, named assets + conditioning maps, recipes, prompt templates, trash, how to add a tool or skill. |
| `textureflow.md` | the `texture_flow` tool, a TextureFlow arg, the render queue (`tf_queue.py`, `/api/tf/*`), the Modal/local backend switch, swapping the Modal app. |
| `hosted-models.md` | touching `google_tools.py` / `fal_tools.py` / `pika_tools.py`, swapping a model, re-running a shootout. |
| `wall-model.md` | subtraction, the projection simulator, the wall physics (`wall_model.wgsl`) and its inverse (the **Wall correction** master), or a prediction that disagrees with the real wall. |
| `effects-library.md` | writing or changing a clip effect or generator: catalog, authoring conventions, looking (`view_media`) vs the numeric `fx_still` / `fx_video` / `fx_gate` gates. |
| `crowd.md` | touching `crowd/`. |
| `midi.md` | a hardware controller: the MIDI bridge, the mapping file and its modes, the control registry (target ids), setup mode, the mapping window, pad LEDs, the LEDs mode that forwards the controller to ledctl, a new controller template. |
| `user_design_spec.md` | a product trade-off: the north star every engine choice answers to. |
| `resources.md` | adding or looking for an external link (repo, paper, tool). |

**Plans live in `docs/TODO/`**: agreed-but-unbuilt designs, open gates, holds. Grep it for the area you touch; a decision settled in a plan is binding (if a build finding contradicts one, ask Xander). Small leftovers go in `docs/TODO/backlog.md`. Before designing an operator-UI or control feature, check `docs/TODO/vj-tool-feature-survey.md` (what Resolume, TouchDesigner, MadMapper… do) so we borrow instead of reinventing.

**Agent feedback** (agents' bug / unclear / friction / idea reports and the hub's crash entries) collects in `~/WZRD/agent-feedback.md` through the `report_feedback` tool. To triage it, Claude loads the repo skill `agent-feedback`; any other agent reads `.claude/skills/agent-feedback/SKILL.md`.

**Once a day, nudge Xander about it.** At session start, skip this if `~/WZRD/agent-feedback.nagged` already holds today's date. Otherwise, if `~/WZRD/agent-feedback.md` (or a leftover `agent-feedback.triage-*.md`) has `## ` entries, open your first reply with one line (entry count, oldest date, "say *triage the agent feedback*") and write today's date to the `.nagged` file. Never triage unasked.

**Desk performance is watched by agents, not by Xander.** The app logs every desk freeze (`ui-stall:` lines, `operator-ui.md` "Stall recorder"), and Xander clicks **⚑ Lag** in the top bar when he sees one. At session start run `uv run scripts/ui_stalls.py --daily`: it prints nothing when it already ran today or nothing is new. When it prints, open your first reply with one line (operator marks, the worst stall and what it names), copy each operator mark with its context into `docs/TODO/backlog.md` "UI freeze hunt" (logs are kept ten days), then run `uv run scripts/ui_stalls.py --seen`. Fix a finding in the same session when it names its cause (a command, a press) and the fix is small; otherwise it waits in the backlog for a performance session, and your own task comes first. Stalls from a DEBUG build count for less than a release build's.

**"Start live VJ'ing"** (or "be the VJ", "VJ for me"): you play the wall live, steered by Xander's short messages. The full instructions are the skill `vj-night`: load it first with the MCP tool `load_skill("vj-night")`; without the `wzrd` tools, read `wzrd_mcp/skills/vj-night/SKILL.md`, whose first step says how to get them. Skip the session-start chores above. It is the one home for how a VJ agent works: what a night or a rehearsal teaches goes in there, what is true of one show in that show's `projects/<show>/vj_notes.md`.

**"Render the queue"** (drawings parents sent in for a show on a later day → one film each on the GPU box, scored by Xander, into a deck): Claude loads the repo skill `render-drawings`; any other agent reads `.claude/skills/render-drawings/SKILL.md`. Its script, `scripts/drawings.py`, works on any folder of drawings.

**Prepping a show before the projector is on site** (choosing a projector spot, how big the light box lands, cropping a daylight photo to it): Claude loads the repo skill `show-prep`; any other agent reads `.claude/skills/show-prep/SKILL.md`. It holds the phone + projector calibration.

## 4. Debugging priors

- **The desk stutters or freezes while the wall holds 60 Hz** → first the build: an amber-tinted top bar means `tauri dev` (shows run `wzrd-show`). Then `uv run scripts/ui_stalls.py --all` names what held the main thread or the page.
- **The app runs old engine code after a `render-core/`-only edit** → `pnpm tauri dev` only rebuilds on `src-tauri/` changes; `touch wzrd-app/src-tauri/src/lib.rs`.
- **Cargo rebuilds the whole shared `target/`** → that's Homebrew cargo. Use rustup's (`export PATH=$HOME/.cargo/bin:$PATH`; `rust-toolchain.toml` pins 1.99.1 for both crates).
- **The `wzrd` MCP tools are missing in Claude Code** → the hub wasn't up at session start (`.mcp.json` points at `127.0.0.1:8787/mcp`). Start the app or `uv run python -m wzrd_mcp`, then `/mcp` → reconnect.
- **A layer stays dark and its tile fires never reach the engine (only a restart fixes it)** → open bug, unsolved; capture state *before* restarting. What's known and how to capture: `docs/TODO/backlog.md` "a layer goes dark".
- **A new hub route 404s, or a hub change doesn't show** → the hub restarts itself onto new code once its code has been untouched for 60 s and nothing uses it (`mcp-server.md` "The hub"), so give it ~1.5 min. If it still runs old code, `curl -s 127.0.0.1:8787/api/hello` → `usage` says what keeps it busy (your own curl isn't counted); another agent's synchronous tool call shows only there, not in `/api/jobs`. Kill it only when `usage` is all zero; the app respawns it.
- **A stdio MCP client chokes** → something printed to stdout, which carries JSON-RPC. Log through `_log._emit` (stderr).
- **`make_playable` or the perf gate can't encode HAP** → a `brew upgrade` re-linked plain ffmpeg over `ffmpeg-full`: `brew unlink ffmpeg && brew link --overwrite --force ffmpeg-full`.
- **A clip looks right on screen but wrong on the wall** → run it through `simulate_projection` / `wall-model.md` before touching the clip.

## 5. Repo layout

| Path | Role, and its trap |
| --- | --- |
| `wzrd/` | Python image/video library (modules below). `__init__` eagerly imports only `subtract` + `utils`; everything else is lazy via `__getattr__`, so heavy modules stay out of import time. **No central config**: each module owns its `DEFAULT_*` constants; keep it that way. |
| `wzrd_mcp/` | The FastMCP server, run as the long-lived **Studio hub**. Tools, `skills/<name>/SKILL.md`, `tools_config.json`, the media library + jobs. Map: `mcp-server.md`. |
| `render-core/` | The engine, a `[lib] + [[bin]]` crate. `src/shaders/` holds the WGSL (`modules/` = the helpers a shader `#import`s); `perf/` holds bench scenarios + baselines. |
| `wzrd-app/` | Tauri shell: `src/` React + TS + Zustand UI, `src-tauri/` Rust host (engine thread, native preview underlay, hub spawn, decks, projects, autosave, relink, output). |
| `crowd/` | The audience add-on; own `CLAUDE.md`. |
| `library/` | Shipped content: `midi/` (controller templates, compiled into the app), `effects/` (seeds `~/WZRD/effects`; on Xander's Mac that folder is a symlink to `library/effects`, so effects saved in the app edit tracked files), `shows/fey/` (the example show, copied into the projects root on first run; never hand-edit: curate the working copy `projects/fey-example` in the app, then `uv run scripts/example_show.py` exports it back), `prompts/` (templates), `recipes/`, `conditioning_maps.json`. |
| `scripts/` | Perf gate + GPU lock, effect gates (`fx_*`), the GPU box's render queue (`h3_local/`), sent-in drawings (`drawings.py`), model shootouts and probes. |
| `projects/` | Show folders, gitignored (`WZRD_PROJECTS_ROOT` moves the root). |
| `test.py`, `test_imgs/`, `test_results/` | Smoke tests (custom runner, no pytest), their inputs and outputs. |

**`wzrd/` modules** (each runs standalone, `python -m wzrd.<module> --help`, except `utils` and `throw`, which have no CLI, and `depth_worker`, which `depth` runs with bare argv):

| Module | Does |
| --- | --- |
| `utils` | shared primitives: aspect ratios, light extraction, sRGB ↔ linear, video/image I/O, `uncrop_*` |
| `subtract` | background subtraction for stills and video (`subtract_media`), modes `mask` / `additive` |
| `wall_model` | what the audience sees, via `render-core --simulate` (needs a built binary) |
| `detect` + `throw` | surface crop from corners; `find_throw` finds the projector's light in a lit photo (point-light-proof) |
| `align` | SIFT/AKAZE + RANSAC, template fallback, ECC refinement |
| `darken` | gradient-weighted histogram equalisation in CIELAB |
| `islands` | colour regions (greedy clustering in CIELAB) + connected components; region extract / edit / compact / from-pack |
| `prepare_surface` | `rectify_surface`: lit (+ ambient) photo → rectified crop, dark surface, aligned ambient |
| `level` | a photo's roll from its straight lines (the wizard's Auto-level) |
| `depth` (+ `depth_worker`) | depth map of a surface crop in a throwaway uv env: Depth Pro 2 L (PyTorch, MPS or CUDA; weights research-only) by default, MoGe-3 (MIT) selectable |
| `depth_tune` | the model's depth map refitted to the wall by show setup's four dials: the show's depth map (range cut, tilt out) + its signed relief map |
| `align_aids` | projector-alignment maps + the alignment clip |
| `pack` | authors the pack (`pack.json` + `masks/` + `references/`) the engine plays |
| `conditioning` | a show's conditioning maps (edges, regions, depth normals, growth…), passed to tools as `map:<id>` |
| `growth` | growth fields: when each pixel lights in a fill growing from seeds, as maps and mask videos |
| `walker` | a sprite-sheet character walks a route over the canvas, occluded by nearer depth |
| `sheets` | drawing sheets: printable pages of the wall's outline in the light box (`make`), and a phone photo of one squared back onto the canvas (`rectify`) |
| `clips`, `concat`, `check_frames` | playable clips, joining videos, frame checks |
| `timeline` | how a video moves over time (light, flash, flicker, motion, jump, drift): summary, chart or CSV; part of the `check_frames` tool |
| `interpolate` | in-between frames (Smooth); macOS only, `available()` is false elsewhere |

## 6. Load-bearing rules

1. **`render-core/` and the Python toolkit stay Linux/NVIDIA-portable** (a Linux-native UI is planned on top of them). wgpu stays on `Backends::PRIMARY` with `Features::empty()` / `Limits::default()`, except two features requested only when the adapter offers them: `TEXTURE_COMPRESSION_BC` (clip playback; without it clips refuse per layer) and `TIMESTAMP_QUERY` (perf GPU timing; without it `perf.gpu` is null). Platform calls sit behind `#[cfg]` with a working non-macOS branch, ffmpeg codecs are parameters (never a hardcoded `*_videotoolbox`), and the headless path never assumes AppKit. `wzrd-app/` is exempt and may be fully Mac-native. Where the lines fall: `render-engine.md` §1b.
2. **UI state has one path each.** Operator actions live in `wzrd-app/src/state/`: the desk's in `actions.ts` (control-leg writes are throttled; masters write both legs), the rest beside their state (`decks.ts`, `clips.ts`, `effectLibrary.ts`, `studio.ts`, `setup.ts`, `output.ts`, `ledOut.ts`, `renderQueue.ts`, `alignment.ts`; an agent's acts come in through `agentDesk.ts`, which only calls these). Every scene edit commits through `state/sceneCommit.ts` (optimistic, engine push debounced, disk only after the engine accepts); alignment commits through `state/alignment.ts`, because it isn't scene content. Known side doors, so you don't copy them: re-reads from the engine overwrite the store's scene without a commit (`App.tsx` boot, `telemetry.ts` changes, `actions.ts::resyncDesign`); at boot `App.tsx::lockLegs` copies the wall's masters onto the draft and syncs the transport through `api/ipc`, outside `actions.ts`; `actions.ts::writeLiveMod` writes the wall's copy and calls the engine directly; the scene editor (`MonacoPanel.tsx`) keeps unsaved text in the store and commits only on Save; a few components call `api/ipc` for settings that aren't scene state (`Debug.tsx` probe thresholds, `ProjectMenu.tsx` autosave, `MonacoPanel.tsx` effect source).
3. **Register every MCP tool with `server.tool(title=, tags=, …)`**, never a bare `@mcp.tool`, and give it a `tools_config.json` entry (a missing entry only prints a stderr warning at boot and gets the default 120 s timeout, so nothing catches it for you): the wrapper supplies the timeout, text-only results, annotations, logging and error wrapping, so tool bodies carry no try/except/log boilerplate.
4. **The agent gets imagination, the app gets hands.** A hands-on act the UI already does (show setup, pins, moving files, decks, cancelling) is `tool(app_only=True)`: hidden from `/mcp`, run by the app via `/api/tool`. Agents deliver, never curate: `add_to_deck` appends into any deck (the one the operator named, else a new `agent_<topic>` tab) marked NEW, never removing, reordering, switching the shown deck or playing (playing is the `vj_*` tools' job, behind the AGENT switch: `mcp-server.md` "The VJ's seat"); `file_effects` → their own picker groups, never `library.json`.
5. **Craft goes in skills, contracts in docstrings.** Workflows and prompt formulas live in `wzrd_mcp/skills/<name>/SKILL.md`; server `instructions` carry only physics, the call contract and the job map (`server.py::_JOB_MAP`), which must list every agent-visible tool and skill and fit in 4,096 characters, because Claude Code silently drops the rest (`test.py mcp` checks both). Renaming a tool means grepping `skills/` and `_JOB_MAP` too.
6. **Agents only ever see the show open in the app** (`selection.project`, written only by the app; `WZRD_PROJECT` is the fallback when no show is selected, headless and in the hub alike, so a `WZRD_PROJECT` left in `.env` shows agents that show while the app has none open). No agent tool takes `project=`; with no show open, project tools refuse. The app passes explicit shows (`project` on `/api/render` + `/api/tool`).
7. **Generators write into the open show's `generated/`** (the Studio target folder instead when it is inside the show; no show open, or `dest="library"`: the media library `~/WZRD/media`, its target folder else `inbox/`; `dest=` overrides). `subtract_background` and `simulate_projection` with no `dest=` write to the show's `video/` (video) or `generated/` (still).
8. **Render records are automatic** for a tool that returns a dict (every generator does; string results get no record, job or `show` key). `logged_tool` embeds a render id + creation record in each output file (the `wzrd` metadata tag) and in `library.db`. Tool bodies only return a private `_provenance` dict (cost, region, `variant_of`). Paid tools call `provenance.check_spend` first. Tests point `WZRD_MEDIA_ROOT` at a temp dir.
9. **Never hand-write a TextureFlow arg.** `texture_flow`'s args and docs are generated from the endpoint's published spec (cache → committed `wzrd_mcp/textureflow_spec.json`).
10. **A show's canvas is locked once** (`project.json`, a Nano Banana native size). Surface/region/pack tools refuse sizing args after that, and every model-output → surface mapping undoes the model's crop (`wzrd.utils.uncrop_*`), never a stretch.
11. **Old files load forever**: `wzrd_mcp/compat.py`, `state/scene.ts::parseScene`, `pack.rs`. A format change adds a read path; it never drops one. Three places break it today; don't copy them: a pre-OSC `audio.rms` driver is refused with a hint (`drivers.rs`), `session.json`'s old cost-threshold keys are ignored (the new `gpuCostThresholds` starts fresh because the units changed, `session.rs`), and the pack loader's legacy `scene.json` manifest fallback logs that it "will be removed" (`pack.rs`; it must stay).
12. **Perf gate after any change under `render-core/` or `wzrd-app/src-tauri/`** (or a UI change that subscribes to a high-rate telemetry channel): the quick check plus the scenarios your change touches; paste its table in your summary. The gate queues on one GPU lock and compares a FAIL against the last passing binary under the same load, so trust its verdict: **FAIL** is confirmed (check it's your code; the footer lists other agents' uncommitted edits in the binary); **NOISE** or exit 3 (BUSY/UNSURE) is not a finding, re-run when `--status` is quiet. The whole suite (`--full --why`) is only for a baseline refresh, closing a batch of merged engine changes, or when Xander asks. A cost added on purpose gets a scenario in `render-core/perf/scenarios/` plus `--update-baseline --reason "…"`. A new cost path adds a `perf::Stage` (CPU) or `perf::GpuPass`. Details: `render-engine.md` §2.10.
13. **Holds — don't start until Xander lifts them:** the post-swap probation window (E2); the post-gig VJ toolbox (`docs/TODO/vj-toolbox.md`) waits for the gig plan to finish; live growth seeds (phase 4 of `docs/TODO/growth-fields.md`).
14. **Screen-bound tests** (fps gates, 60 fps flash recordings, window screenshots) go as a block in `docs/TODO/afk-test-session.md` (template at its bottom) for Xander's next AFK window; don't ask for a session of your own. Running one: the `afk-session` skill (`.claude/skills/afk-session/SKILL.md`).
15. **Screen space on the desk is precious: fit a feature into the layout that exists before giving it space of its own.** The desk has to show a lot at once, so every new row, column, title bar, toolbar, caption or always-open panel takes room from something the operator performs with. Before adding one, ask "does this feature truly need a new row or column?" and "how could it fit cleanly inside the current layout?". Look for a home in what is already there: a chip or icon in an existing header or row, a tint or state on an existing control (the FX stack's scope colours say whose dials show "with no extra UI row"), a ⋮ menu, popover or tooltip, something shown only on hover or for the picked item, or the place of whatever it replaces. The same goes inside a modal or popover: no title bar, padding or helper text it can do without. When a feature does need permanent space, say in your recap what it takes and which tighter options you ruled out.
16. **A dial that tunes something perceptual gets a taper, chosen on purpose.** Time, speed, size, blur, brightness and frequency are felt in ratios: on a linear bar their useful low end gets a sliver of travel. For every such dial you add or touch, decide how log-like it should be and set it: a fader's `curve` (value = min + span · position^curve, `ui/faderScale.ts::taper`; 1 = linear, 2 slightly log, 3 strongly, and it reaches 0, which a true log can't), or an effect input's descriptor `ui.curve` (same formula, [effects-library.md](docs/reference/effects-library.md)). A count, an angle, a mix fraction or a signed offset usually stays linear. Xander has had to ask for this many times; don't wait for him to.

## 7. Definition of done

- `uv run python test.py <modules you touched>` passes (`mcp` for anything in `wzrd_mcp/`).
- Rust changes build with rustup cargo; engine or `src-tauri/` changes carry the perf gate table (rule 12).
- UI changes pass `pnpm build` (`tsc -b`) in `wzrd-app/`.
- An effect, shader, clip or piece you made or changed was **looked at**, not only compiled: `view_media` with `on_wall` (or `render-core --still`) at several moments, beside the reference or sketch where there is one. Fix the worst and look again. Your summary says what is still weak and what only Xander can judge on the wall, in motion.
- Checks you couldn't run (screen-bound, paid, on the wall) are named in your summary, and screen-bound ones are appended to the AFK runbook (rule 14).
- The doc pass is done: what shipped is in the right `docs/reference/` doc, the plan you worked from is drained.

## 8. Cross-cutting invariants

**Vocabulary** (the same words in code, UI, tools and docs):
- **Region** — one masked shape of the surface (a pack entry). **Group** — a named set of regions. `build_pack` writes the machine-made ones (from region tags) into `pack.json`; the operator's and agents' groups live in the pack's `identity.json`, laid over them (same id replaces). Edit groups only through `identity.json`. A target is `<region id>` or `group:<group id>` everywhere; a selector with `merge: true` makes a group one surface, so one clip spans its regions.
- **Layer** — one instruction in `scene.json`: a target + an effect + dials. **Stage** — an effect upstream of a layer's own, rendered offscreen; its output is the next one's `image`.
- **Effect** — a card: shader + dials ("shader" means only its code). Its id (folder name) is fixed; the operator renames a display name (`labels` in `library.json`). **Generator** — an effect with no clip-needing `image` input; derived from the descriptor (`needsClip`), never stored.
- **Clip** — a playable HAP or DXV file bound to a layer's `image` input. **Deck** — a tab of clips, one row per layer (`decks.json`). **Pack** — a show's regions on disk.
- **Design / Live** — the engine's two legs: design is the draft every author (UI or agent) writes (the operator's **cues**), live is the wall. One **Show** room plays both: a tile's top **fires** (wall), its bottom strip **cues** (draft), TAKE sends the cues. Headless runs one leg.
- Older names still appear in old plans and compat code: tag = group, binding = layer, layer pack = pack, pack layer = region, Prepare/Perform = Design/Live. wgpu's `binding`/`BindGroup` and the mixer's `layer_opacity` keep their names.

**Process shape:** the app runs the engine **in-process** on a render thread (one process: webview with a native preview underneath, plus the engine's output window). The engine's WS server on `127.0.0.1:9123` serves the same JSON-RPC surface to external clients that Tauri commands call directly. The hub is a separate Python process on `127.0.0.1:8787` (`/mcp` + `/api`), one per machine (`hub.lock`), spawned by the app, exiting after 1 h idle.

**A show folder is a render-core scene directory** (`scene.json` + `packs/<pack>/`), which is why `build_pack` output loads as-is. Effects live in `~/WZRD/effects` in the app, `<scene_dir>/effects/` headless. Media identity rides in the file's embedded `wzrd` tag (old `.meta.json` sidecars are still read as a fallback).

## 9. Commands

```bash
# Python
uv sync --all-extras
uv run python test.py --all               # or: uv run python test.py subtract darken
uv run python -m wzrd_mcp                 # the hub (normally the app spawns it); --stdio for Claude Desktop

# Engine, headless (no render-core on PATH: cargo run, or render-core/target/release/render-core)
export PATH=$HOME/.cargo/bin:$PATH        # rustup cargo, in a shell that predates rustup
cd render-core
cargo run -- --scene ../projects/fey/scene.json --effects ../library/effects --windowed --no-osc
#   the example show: the app copies library/shows/fey there on first launch (or cp -R it); never play the tracked folder, the engine writes beside the scene
#   --no-osc: no audio server (audio.* drivers → 0)
./target/release/render-core --still --scene piece.json --effects ~/WZRD/effects --at 0,2.5,5 --out out/
#   look at a scene without the wall: stills + still.json, exit != 0 on errors

# Perf (repo root; windowless; rule 12)
uv run scripts/perf_gate.py [scenarios]          # quick check; --help maps a change to its scenarios
uv run scripts/perf_lock.py run --label "..." -- <cmd>   # anything else that renders, under the GPU lock

# App (the shell links render-core as a library; no separate engine build)
uv run python wzrd-app/scripts/fixture_projects.py   # repo root: test projects with HAP clips
cd wzrd-app && pnpm install
pnpm tauri dev
#   opens WZRD_SCENE=<scene.json> if set, else the most recent show, else (first run) the example show. Same UI in a browser at localhost:1420 for scripted tests.
#   Output window starts OFF: WZRD_OUTPUT=window | display:<idx> turns it on at boot (AFK/fps runs need it).
#   The audio server starts at boot, no page (WZRD_AUDIO=0 opts out); the TopBar Audio lamp opens its page. WZRD_PREVIEW=window: old preview fallback.
wzrd-show                                 # a show/gig: the built app (= scripts/wzrd show), rebuilt only when its sources changed; args + env pass through. Never play a show on tauri dev.
wzrd                                      # = pnpm tauri dev. Both are on the PATH after `scripts/wzrd setup` (the README's install); `wzrd stalls` = scripts/ui_stalls.py

# Audio feature server (separate repo, OSC → :9000). The app starts it itself (Rust binary, no page); by hand, for a bare engine:
cd ~/Documents/GitHub/Realtime_PyAudio_FFT && make start   # builds + runs the Rust engine, opens its page
```

**Environment:** `.env`, loaded when `wzrd_mcp` is imported; `.env.example` documents the keys a session sets (API keys, TextureFlow backend, headless show). Precedence (`wzrd_mcp/__init__.py`): the shell's environment, then `.env`, then `~/.eve` (an Eden-era secrets file); none overrides a key already set. Overrides and tuning keys it omits are read where they're used (grep `getenv`): `WZRD_MEDIA_ROOT` (the media library), `WZRD_RENDER_CORE` (the binary `simulate_projection` runs), `WZRD_EFFECTS_ROOT`, `WZRD_RECIPES_ROOT`, `WZRD_PROMPTS_ROOT`, `WZRD_ENGINE_WS`, `WZRD_MODAL_ENV`, `TEXTUREFLOW_MODAL_SLOTS`, `TEXTUREFLOW_LOCAL_CTL`.
