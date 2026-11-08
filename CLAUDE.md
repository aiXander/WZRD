# CLAUDE.md

The map for agents landing in this repo cold (`AGENTS.md` is a symlink to it). It routes; depth lives in `docs/reference/`.

## 1. Mission

WZRD is an **additive** projection-mapping system: only the regions that change get light; everything else stays dark and merges with the physical surface. Three cooperating parts:

- **Python toolkit** (`wzrd/` + `wzrd_mcp/`) — turns photos of a surface into a show (crop, segment, regions, pack) and, through the MCP server, gives agents the generators (images, video, textures) and the engine-authoring tools.
- **Rust engine** (`render-core/`) — a wgpu compositor that plays a show on a projector: headless from `scene.json` with WGSL hot-reload, or in-process inside the app.
- **Tauri app** (`wzrd-app/`) — the operator's Resolume-style VJ desk around the engine.

`crowd/` (own `CLAUDE.md`) is an add-on: an audience sends ideas from phones and agents turn them into pieces on the wall. WZRD never imports it and runs unchanged without it.

Nothing deploys from this repo. Priorities are set by the live gigs of November 2026; their plans are in `docs/TODO/`.

## 2. Blast radius

**Costs money or reaches beyond this Mac:**
- **Paid generators** — `nano_banana` (Google), `kling_*` (FAL), `pika_h3_image_to_video` (Pika), `texture_flow` on Modal. Each call counts against a daily, global spend cap. Run them when the task is making content; ask Xander before a speculative batch or a model-comparison sweep.
- **The live leg** — `promote` (design → wall) is the operator's act in the UI. No agent tool touches live.
- **The TextureFlow endpoint** (Modal apps `textureflow` + fallback `wzrd-textureflow`, env `wzrd`) is built and deployed from the separate `textureflow-lab` repo (`~/Documents/GitHub/Gigabrain/VJ/textureflow-lab`, every push to its `main` redeploys). Change it there, never from here.

**Free to run and iterate on without asking:** `test.py` (Modal and hosted APIs are faked), `cargo build`/`run`, headless engine runs, `render-core --still` / `--simulate`, the perf gate's quick check, `pnpm build`, the free MCP tools (`simulate_projection`, `subtract_background`, `check_frames`, `view_media`, `make_playable`, `show_info`), and design-leg authoring (`get_scene_context`, `upsert_layer`, `upsert_effect`).

## 3. Documentation map

| Doc (`docs/reference/`) | Open when |
| --- | --- |
| `render-engine.md` | touching `render-core/` or the engine glue in `wzrd-app/`. Contracts: `scene.json` + stages (§2.1), pack (§2.2), RPC + telemetry (§2.3), WGSL inputs incl. clips, surface reads, memory, slots and bakes (§2.4), design/live legs (§2.6), agent authoring (§2.7), alignment warp (§2.8), perf (§2.9–2.10), feeds (§2.11), `--still` (§2.12), overlay (§2.13), staying up: GPU errors, crash restart, `~/WZRD/logs` (§2.14); module map (§1); macOS/portability lines + native preview (§1b); rejected approaches (§7). |
| `operator-ui.md` | touching `wzrd-app/src/` or the shell's `src-tauri/` modules: rooms (Studio/Show/Align/Debug), the aim (fire/cue), FX stack + effect picker, mixer, decks, show-setup wizard, OUTPUT switch, project switcher, hub client, browser bridge, traps. |
| `mcp-server.md` | touching `wzrd_mcp/` or its skills: registration stack, skills + job map, the hub, media library + render records, projects + locked canvas, named assets + conditioning maps, recipes, prompt templates, trash, how to add a tool or skill. |
| `textureflow.md` | the `texture_flow` tool, a TextureFlow arg, the render queue (`tf_queue.py`, `/api/tf/*`), the Modal/local backend switch, swapping the Modal app. |
| `hosted-models.md` | touching `google_tools.py` / `fal_tools.py` / `pika_tools.py`, swapping a model, re-running a shootout. |
| `wall-model.md` | subtraction, the projection simulator, the wall physics (`wall_model.wgsl`) and its inverse (the **Wall correction** master), or a prediction that disagrees with the real wall. |
| `effects-library.md` | writing or changing a clip effect or generator: catalog, authoring conventions, looking (`view_media`) vs the numeric `fx_still` / `fx_video` / `fx_gate` gates. |
| `crowd.md` | touching `crowd/`. |
| `user_design_spec.md` | a product trade-off: the north star every engine choice answers to. |
| `resources.md` | adding or looking for an external link (repo, paper, tool). |

**Plans live in `docs/TODO/`**: agreed-but-unbuilt designs, open gates, holds. Before changing a subsystem, grep it for the area you touch; a decision settled in a plan is binding (if a build finding contradicts one, ask Xander). Small leftovers go in `docs/TODO/backlog.md`. Before designing an operator-UI or control feature, check `docs/TODO/vj-tool-feature-survey.md` (what Resolume, TouchDesigner, MadMapper… do) so we borrow instead of reinventing.

**Agent feedback** (agents' bug / unclear / friction / idea reports and the hub's crash entries) collects in `~/WZRD/agent-feedback.md` through the `report_feedback` tool. To triage it, Claude loads the repo skill `agent-feedback`; any other agent reads `.claude/skills/agent-feedback/SKILL.md`.

**Once a day, nudge Xander about it.** At session start, skip this if `~/WZRD/agent-feedback.nagged` already holds today's date. Otherwise, if `~/WZRD/agent-feedback.md` (or a leftover `agent-feedback.triage-*.md`) has `## ` entries, open your first reply with one line (entry count, oldest date, "say *triage the agent feedback*") and write today's date to the `.nagged` file. Never triage unasked.

## 4. Debugging priors

- **The app runs old engine code after a `render-core/`-only edit** → `pnpm tauri dev` only rebuilds on `src-tauri/` changes; `touch wzrd-app/src-tauri/src/lib.rs`.
- **Cargo rebuilds the whole shared `target/`** → that's Homebrew cargo. Use rustup's (`export PATH=$HOME/.cargo/bin:$PATH`; `rust-toolchain.toml` pins 1.99.1 for both crates).
- **The `wzrd` MCP tools are missing in Claude Code** → the hub wasn't up at session start (`.mcp.json` points at `127.0.0.1:8787/mcp`). Start the app or `uv run python -m wzrd_mcp`, then `/mcp` → reconnect.
- **A layer stays dark and its tile fires never reach the engine (only a restart fixes it)** → open bug, unsolved; capture state *before* restarting. What's known and how to capture: `docs/TODO/backlog.md` "a layer goes dark".
- **A stdio MCP client chokes** → something printed to stdout, which carries JSON-RPC. Log through `_log._emit` (stderr).
- **`make_playable` or the perf gate can't encode HAP** → a `brew upgrade` re-linked plain ffmpeg over `ffmpeg-full`: `brew unlink ffmpeg && brew link --overwrite --force ffmpeg-full`.
- **A clip looks right on screen but wrong on the wall** → run it through `simulate_projection` / `wall-model.md` before touching the clip.

## 5. Repo layout

| Path | Role, and its trap |
| --- | --- |
| `wzrd/` | Python image/video library (modules below). `__init__` eagerly imports only `subtract` + `utils`; everything else is lazy via `__getattr__`, so heavy deps (scikit-learn…) stay out of import time. **No central config**: each module owns its `DEFAULT_*` constants; don't add a config system. `deprecated/` is not part of the package. |
| `wzrd_mcp/` | The FastMCP server, run as the long-lived **Studio hub**. Tools, `skills/<name>/SKILL.md`, `tools_config.json`, the media library + jobs. Map: `mcp-server.md`. |
| `render-core/` | The engine, a `[lib] + [[bin]]` crate. `src/shaders/` holds the WGSL; `perf/` holds bench scenarios + baselines. |
| `wzrd-app/` | Tauri shell: `src/` React + TS + Zustand UI, `src-tauri/` Rust host (engine thread, native preview underlay, hub spawn, decks, projects, autosave, relink, output). |
| `crowd/` | The audience add-on; own `CLAUDE.md`. |
| `library/` | Shipped content: `effects/` (seeds `~/WZRD/effects`), `prompts/` (templates), `recipes/`, `prototypes/`, `conditioning_maps.json`. |
| `scripts/` | Perf gate + GPU lock, effect gates (`fx_*`), model shootouts and probes. |
| `projects/` | Show folders, gitignored (`WZRD_PROJECTS_ROOT` moves the root). |
| `test.py`, `test_imgs/`, `test_results/` | Smoke tests (custom runner, no pytest), their inputs and outputs. |
| `prompts.yaml` | Pre-refactor leftover; nothing uses it. |

**`wzrd/` modules** (each runs standalone: `python -m wzrd.<module> --help`):

| Module | Does |
| --- | --- |
| `utils` | shared primitives: aspect ratios, light extraction, sRGB ↔ linear, video/image I/O, `uncrop_*` |
| `subtract` | background subtraction for stills and video (`subtract_media`), modes `mask` / `additive` |
| `wall_model` | what the audience sees, via `render-core --simulate` (needs a built binary) |
| `detect` + `throw` | surface crop from corners; `find_throw` finds the projector's light in a lit photo (point-light-proof) |
| `align` | SIFT/AKAZE + RANSAC, template fallback, ECC refinement |
| `darken` | gradient-weighted histogram equalisation in CIELAB |
| `islands` | KMeans colour regions + connected components (scikit-learn) |
| `prepare_surface` | `rectify_surface`: lit (+ ambient) photo → rectified crop, dark surface, aligned ambient |
| `level` | a photo's roll from its straight lines (the wizard's Auto-level) |
| `depth` (+ `depth_worker`) | MoGe-3 depth of a surface crop in a throwaway uv env (MLX on Apple, PyTorch on Linux) |
| `align_aids` | projector-alignment maps + the alignment clip |
| `pack` | authors the pack (`pack.json` + `masks/` + `references/`) the engine plays |
| `conditioning` | a show's conditioning maps (edges, regions, depth normals, growth…), passed to tools as `map:<id>` |
| `growth` | growth fields: when each pixel lights in a fill growing from seeds (Dijkstra over a noisy cost), as maps and mask videos |
| `walker` | a sprite-sheet character walks a route over the canvas, hidden by nearer parts of the depth map (noise-filtered occluders), standing or clinging to edges |
| `clips`, `concat`, `check_frames` | playable clips, joining videos, frame checks |
| `interpolate` | in-between frames (Smooth); macOS only, `available()` is false elsewhere |

## 6. Load-bearing rules

1. **`render-core/` and the Python toolkit stay Linux/NVIDIA-portable** (a Linux-native UI is planned on top of them). wgpu stays on `Backends::PRIMARY` with `Features::empty()` / `Limits::default()`, except two features requested only when the adapter offers them: `TEXTURE_COMPRESSION_BC` (clip playback; without it clips refuse per layer) and `TIMESTAMP_QUERY` (perf GPU timing; without it `perf.gpu` is null). Platform calls sit behind `#[cfg]` with a working non-macOS branch, ffmpeg codecs are parameters (never a hardcoded `*_videotoolbox`), and the headless path never assumes AppKit. `wzrd-app/` is exempt and may be fully Mac-native. Where the lines fall: `render-engine.md` §1b.
2. **UI state has one path each.** Every operator action lives in `wzrd-app/src/state/actions.ts` (control-leg writes are throttled; masters write both legs). Every scene mutation goes through `state/sceneCommit.ts` (optimistic, engine push debounced, disk only after the engine accepts); alignment commits through `state/alignment.ts`, because it isn't scene content.
3. **Register every MCP tool with `server.tool(title=, tags=, …)`**, never a bare `@mcp.tool`, and give it a `tools_config.json` entry: the wrapper supplies the timeout, text-only results, annotations, logging and error wrapping, so tool bodies carry no try/except/log boilerplate.
4. **The agent gets imagination, the app gets hands.** A hands-on act the UI already does (show setup, pins, moving files, decks, cancelling) is `tool(app_only=True)`: hidden from `/mcp`, run by the app via `/api/tool`. Agents deliver, never curate: `add_to_deck` appends into any deck (the one the operator named, else a new `agent_<topic>` tab) marked NEW, never removing, reordering, switching the shown deck or playing; `file_effects` → their own picker groups, never `library.json`.
5. **Craft goes in skills, contracts in docstrings.** Workflows and prompt formulas live in `wzrd_mcp/skills/<name>/SKILL.md`; server `instructions` carry only physics, the call contract and the job map (`server.py::_JOB_MAP`), which must list every agent-visible tool and skill (`test.py mcp` checks). Renaming a tool means grepping `skills/` and `_JOB_MAP` too.
6. **Agents only ever see the show open in the app** (`selection.project`, written only by the app; `WZRD_PROJECT` headless). No agent tool takes `project=`; with no show open, project tools refuse. The app passes explicit shows (`project` on `/api/render` + `/api/tool`).
7. **Generators write to the media library** (`~/WZRD/media`, the Studio target folder else `inbox/`; `dest=` overrides). `subtract_background` and `simulate_projection` with no `dest=` write to the show's `video/` (video) or `generated/` (still).
8. **Render records are automatic.** `logged_tool` embeds a render id + creation record in each output file (the `wzrd` metadata tag) and in `library.db`. Tool bodies only return a private `_provenance` dict (cost, region, `variant_of`). Paid tools call `provenance.check_spend` first. Tests point `WZRD_MEDIA_ROOT` at a temp dir.
9. **Never hand-write a TextureFlow arg.** `texture_flow`'s args and docs are generated from the endpoint's published spec (cache → committed `wzrd_mcp/textureflow_spec.json`).
10. **A show's canvas is locked once** (`project.json`, a Nano Banana native size). Surface/region/pack tools refuse sizing args after that, and every model-output → surface mapping undoes the model's crop (`wzrd.utils.uncrop_*`), never a stretch.
11. **Old files load forever**: `wzrd_mcp/compat.py`, `state/scene.ts::parseScene`, `pack.rs`. A format change adds a read path; it never drops one.
12. **Perf gate after any change under `render-core/` or `wzrd-app/src-tauri/`** (or a UI change that subscribes to a high-rate telemetry channel): the quick check plus the scenarios your change touches; paste its table in your summary. The gate queues on one GPU lock and compares a FAIL against the last passing binary under the same load, so trust its verdict: **FAIL** is confirmed (check it's your code; the footer lists other agents' uncommitted edits in the binary); **NOISE** or exit 3 (BUSY/UNSURE) is not a finding, re-run when `--status` is quiet. The whole suite (`--full --why`) is only for a baseline refresh, closing a batch of merged engine changes, or when Xander asks. A cost added on purpose gets a scenario in `render-core/perf/scenarios/` plus `--update-baseline --reason "…"`. A new cost path adds a `perf::Stage` (CPU) or `perf::GpuPass`. Details: `render-engine.md` §2.10.
13. **Holds — don't start until Xander lifts them:** the post-swap probation window (E2) and the MIDI controller (`docs/TODO/midi-controller.md`); the post-gig VJ toolbox (`docs/TODO/vj-toolbox.md`) waits for the gig plan to finish; live growth seeds (phase 4 of `docs/TODO/growth-fields.md`).
14. **Screen-bound tests** (fps gates, 60 fps flash recordings, window screenshots) go as a block in `docs/TODO/afk-test-session.md` (template at its bottom) for Xander's next AFK window; don't ask for a session of your own. Running one: the `afk-session` skill (`.claude/skills/afk-session/SKILL.md`).

## 7. Definition of done

- `uv run python test.py <modules you touched>` passes (`mcp` for anything in `wzrd_mcp/`; module names are the `TESTS` dict in `test.py`).
- Rust changes build with rustup cargo; engine or `src-tauri/` changes carry the perf gate table (rule 12).
- UI changes pass `pnpm build` (`tsc -b`) in `wzrd-app/`.
- Checks you couldn't run (screen-bound, paid, on the wall) are named in your summary, and screen-bound ones are appended to the AFK runbook (rule 14).
- The doc pass is done: what shipped is in the right `docs/reference/` doc, the plan you worked from is drained.

## 8. Cross-cutting invariants

**Vocabulary** (the same words in code, UI, tools and docs):
- **Region** — one masked shape of the surface (a pack entry). **Group** — a named set of regions, stored in the pack's `identity.json`, never `pack.json`. A target is `<region id>` or `group:<group id>` everywhere; a selector with `merge: true` makes a group one surface, so one clip spans its regions.
- **Layer** — one instruction in `scene.json`: a target + an effect + dials. **Stage** — an effect upstream of a layer's own, rendered offscreen; its output is the next one's `image`.
- **Effect** — a card: shader + dials ("shader" means only its code). Its id (folder name) is fixed; the operator renames a display name (`labels` in `library.json`). **Generator** — an effect with no clip-needing `image` input; derived from the descriptor (`needsClip`), never stored.
- **Clip** — a playable HAP or DXV file bound to a layer's `image` input. **Deck** — a tab of clips, one row per layer (`decks.json`). **Pack** — a show's regions on disk.
- **Design / Live** — the engine's two legs: design is the draft every author (UI or agent) writes (the operator's **cues**), live is the wall. One **Show** room plays both: a tile's top **fires** (wall), its bottom strip **cues** (draft), TAKE sends the cues. Headless runs one leg.
- Older names still appear in old plans and compat code: tag = group, binding = layer, layer pack = pack, pack layer = region, Prepare/Perform = Design/Live. wgpu's `binding`/`BindGroup` and the mixer's `layer_opacity` keep their names.

**Process shape:** the app runs the engine **in-process** on a render thread (one process: webview with a native preview underneath, plus the engine's output window). The engine's WS server on `127.0.0.1:9123` serves the same JSON-RPC surface to external clients that Tauri commands call directly. The hub is a separate Python process on `127.0.0.1:8787` (`/mcp` + `/api`), one per machine (`hub.lock`), spawned by the app, exiting after 1 h idle.

**A show folder is a render-core scene directory** (`scene.json` + `packs/<pack>/`), which is why `build_pack` output loads as-is. Effects live in `~/WZRD/effects` in the app, `<scene_dir>/effects/` headless. Media identity rides in the file's embedded `wzrd` tag (old `.meta.json` sidecars are still read as a fallback).

## 9. Commands

```bash
# Python (uv everywhere)
uv sync --all-extras                      # extras: islands (scikit-learn), mcp
uv run python test.py --all               # or: uv run python test.py subtract darken
uv run python -m wzrd_mcp                 # the hub (normally the app spawns it); --stdio for Claude Desktop, --no-debug for quiet logs

# Engine, headless (no render-core on PATH: cargo run, or render-core/target/release/render-core)
export PATH=$HOME/.cargo/bin:$PATH        # rustup cargo, in a shell that predates rustup
cd render-core
uv run python ../test.py pack             # one-off: build the example pack the sample scene uses
cargo run -- --scene examples/phase3_smoke.scene.json --windowed --no-osc
#   --no-osc: no audio server (audio.* drivers → 0). Drop --windowed for borderless fullscreen; --display 1 picks a monitor.
./target/release/render-core --still --scene piece.json --effects ~/WZRD/effects --at 0,2.5,5 --out out/
#   look at a scene without the wall: stills + still.json, exit != 0 on errors

# Perf (repo root; windowless; rule 12)
uv run scripts/perf_gate.py                       # quick check: smoke + clips-7 + knob-latency vs baseline
uv run scripts/perf_gate.py warp-64 clips-7       # the scenarios you touched (--help lists them)
uv run scripts/perf_gate.py --status              # who is measuring, how loaded the machine is
uv run scripts/perf_lock.py run --label "..." -- <cmd>   # anything else that renders, under the GPU lock

# App (the shell links render-core as a library; no separate engine build)
uv run python wzrd-app/scripts/fixture_projects.py   # repo root: test projects with HAP clips
cd wzrd-app && pnpm install
WZRD_SCENE=../render-core/examples/phase3_smoke.scene.json pnpm tauri dev
#   WZRD_SCENE optional (else the most recent project). Same UI in a browser at localhost:1420 for scripted tests.
#   Output window starts OFF: WZRD_OUTPUT=window | display:<idx> turns it on at boot (AFK/fps runs need it).
#   The audio server starts at boot, no page (WZRD_AUDIO=0 opts out); the TopBar Audio lamp opens its page. WZRD_PREVIEW=window: old preview fallback.
pnpm show                                 # a show/gig: release build (no bundle), then runs it; args + env pass through. Never play a show on tauri dev.

# Audio feature server (separate repo, OSC → :9000)
cd ~/Documents/GitHub/Realtime_PyAudio_FFT && uv run audio-server --open
```

**Environment** (`.env`, loaded automatically; `.env.example` lists the keys): `GEMINI_API_KEY` (`nano_banana`; `VERTEX_API_KEY` is the fallback), `FAL_KEY` (kling), `PIKA_API_KEY`. Path overrides: `WZRD_PROJECTS_ROOT`, `WZRD_PROJECT`, `WZRD_MEDIA_ROOT`, `WZRD_RENDER_CORE` (the binary `simulate_projection` runs). TextureFlow: `TEXTUREFLOW_BACKEND` (`modal` | `local`), `TEXTUREFLOW_LOCAL_URL`/`_TOKEN`, `TEXTUREFLOW_APP`. `AWS_*`, `WZRD_API_KEY`, `WZRD_MODAL_SECRET` only wake the parked cloud deploy.

`opencv-python` is pinned below 4.11 (no macOS wheels above it).
