# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

WZRD is an additive projection-mapping system: only changing regions get projected — unchanged areas stay dark and merge with physical reality. Three cooperating parts:

- **Python offline toolkit** (`wzrd/` + `wzrd_mcp/`) — extracts/segments surfaces from photos and authors packs.
- **Rust realtime engine** (`render-core/`) — wgpu compositor that plays packs on a projector; headless-agent-drivable via `scene.json` + WGSL hot-reload.
- **Tauri control shell** (`wzrd-app/`) — React UI wrapping the engine for humans.

**An add-on sits beside them:** `crowd/` (own `CLAUDE.md`) lets an audience send ideas from phones that AI agents turn into pieces on the wall. WZRD never imports it and works unchanged with it off.

**Keep the Python toolkit and `render-core/` Linux/NVIDIA-portable.** A future Linux-native UI is planned on top of those two, so new work in them must not acquire a macOS dependency: wgpu stays on `Backends::PRIMARY` with `Features::empty()`/`Limits::default()` (no Metal-only features or formats) — **two capability-gated exceptions**, each requested only when the adapter offers it: `TEXTURE_COMPRESSION_BC` for clip playback (HAP, DXV; Apple Silicon and desktop NVIDIA/AMD/Intel all have it; without it clips refuse per layer and everything else runs), and `TIMESTAMP_QUERY` for the perf monitor's per-pass GPU timing (also only when `--perf on` and `--gpu-timing` ≠ 0; without it `perf.gpu` is null) — platform calls stay `#[cfg]`-gated behind a working non-macOS branch, ffmpeg codecs stay parameters (never hardcoded `*_videotoolbox`), and the headless path must not assume AppKit. `wzrd-app/` is exempt — it may be fully Mac-native (AppKit child windows, `NSWindow.occlusionState`, App Nap opt-out); its non-macOS fallbacks are untested sketches, so don't treat them as a portability guarantee. Detail on where the current lines fall: `docs/reference/render-engine.md` §1b.

## Docs (`docs/`)

- `docs/reference/render-engine.md` — **primary engine context doc**: current system state, contracts (scene.json incl. clip layers, pack incl. `source_box` + groups, RPC/telemetry, WGSL incl. the `image` input / `sample_image` / HAP + DXV decode and the surface reads (`surface_*`, `conditioning(MAP_*)`, `region_sdf`, `surface.rs`, the conditioning `maps.json` index) in §2.4; the native preview underlay + the Studio monitor's `preview.file` in §1b; `render-core --still` + `still.json` in §2.12; the `overlay.set` image in §2.13; feeds + `image: { feed }` in §2.11), invariants from the 2026-07 performance pass, working agreements, rejected approaches. Read before touching `render-core/` or `wzrd-app/`.
- `docs/reference/user_design_spec.md` — the product north star; every engine trade-off answers to it.
- `docs/reference/operator-ui.md` — the `wzrd-app` webview: rooms (incl. **Studio** + the hub client: spawn/attach, lamp, jobs pill, read-only `library.db`, media URLs), the room/masters/structure rules, the show frame (Design + Live as one layout where shared elements hold their place), the effect picker (groups, thumbnails, rename/delete, drag and drop), layer mixer (`@opacity`/`@mute`/`@solo` overrides), modulation ranges, looks + auto-pilot, project switcher + engine restart + Save as / Relink missing, the projector OUTPUT switch (output window hidden at launch, display targets, flips/fit), clip decks (`decks.json`), the Studio Render panel, the show-setup wizard (`components/setup/`, `state/setup.ts`), browser bridge (debug shell port), traps. Open when touching anything in `wzrd-app/src/` or the shell's `projects.rs` / `autosave.rs` / `output.rs` / `decks.rs` / `fork.rs` / `relink.rs` / `devport.rs` / `hub.rs` / `library.rs`.
- `docs/reference/textureflow.md` — the WZRD side of the TextureFlow GPU endpoint: which Modal app the MCP calls (live `textureflow`, fallback `wzrd-textureflow`, env `wzrd` — both deployed from the separate `textureflow-lab` repo, which owns all endpoint code, contract and traps), the MCP client incl. the per-call `backend="modal"|"local"` switch (Xander's desktop GPU, $0, no fallback), the render queue (`tf_queue.py`: hub-owned Modal lane + Parallel GPUs setting, the desktop server's own queue, moves, SSH start, re-adoption; `tf_eta.py` stage-time ETA), the spec-driven tool (`texture_flow`'s args + docs generated from the endpoint's published `spec()`: cache → committed snapshot `wzrd_mcp/textureflow_spec.json`, `tf_spec.py`), draft → pick → finish (the server's `request_id` in each render record + filename, finishes routed to the draft's backend, Studio's Upscale). Open when touching the `texture_flow` MCP tool, a TextureFlow arg, the render queue / `/api/tf/*`, or switching apps.
- `docs/reference/mcp-server.md` — the MCP server: progressive disclosure (instructions → skills → references), the `server.tool()` registration stack, skills format and how they're served (tool / resources / prompts), `tools_config.json` gate, the project folder + locked canvas (`project.json`) and which show a call uses (agents: only the one open in the app), the Studio hub (`hub.lock`, idle exit, the app's `/api/*`), the media library (`~/WZRD/media`, `library.db`, the embedded `wzrd` tag, render records, indexing), jobs + the daily spend cap, playable clips (DXV by default) beside their source, reuse on drop, the style recipe library (`library/recipes/`, `WZRD_RECIPES_ROOT`), the show folder map + named assets (`assets.json`, `asset:<name>` args) + conditioning maps (`map:<id>`), prompt templates (`library/prompts/`), soft delete (trash, 30 min), `rectify_surface`, file map, how to add a tool or skill. Open when touching anything in `wzrd_mcp/` or its skills.
- `docs/reference/hosted-models.md` — which hosted models the MCP's `nano_banana` (Google direct) / `kling_*` (FAL) / `pika_h3_image_to_video` (Pika API) tools call and why (the 2026-10 blind shootout that put Nano Banana 2.1 in), Google backend traps (Vertex draft images, client config), prices, and how to re-run the comparisons (`scripts/fal_shootout.py`, `scripts/google_nb_probe.py`). Open when touching `wzrd_mcp/google_tools.py` / `fal_tools.py` / `pika_tools.py` or swapping a model.
  - **Open before the 7 Nov 2026 gig — Pika is untested on a wall.** `pika_h3_image_to_video` (added 2026-11-03) has had one render. Two A/B tests are owed, each on the same keyframes + prompts, judged on the wall (or `simulate_projection`) and after `subtract_background`: (1) `rewrite=true` vs `false` — does Pika's prompt rewriter add camera moves or background drift, or does it improve motion? (default is `false` until this says otherwise); (2) Pika H3 Flex vs `kling_v25_image_to_video` — locked camera, background stability, cast light, motion quality, at roughly 1/3 of Kling's price. Record the results in `docs/reference/hosted-models.md`, set the default in the one place that picks the video model (the "Video models" section of `wzrd_mcp/skills/video-prompting/SKILL.md`), then delete this note.
- `docs/reference/wall-model.md` — predicting projected light on a real wall: one physics function (`render-core/src/shaders/wall_model.wgsl`) behind the Design room, `--still` and `render-core --simulate` / the `simulate_projection` tool, its dials (`<show>/wall_model.json`), and `subtract_background`'s two modes. Open when touching subtraction, the simulator or the wall physics, or when a prediction disagrees with the wall. Calibration from photos and light compensation are planned in `docs/TODO/wall-compensation.md`.
- `docs/reference/effects-library.md` — the clip-effects library: one folder every show runs on (`~/WZRD/effects`, `src-tauri/src/effects_home.rs`, seeded from `library/effects/<name>/{shader.wgsl, descriptor.json, preview.jpg}`; a `.local` file keeps a test scene on its own), the 48-effect catalog (15 clip FX + 15 stylize-footage + 9 "Style lock" house looks for AI clips (light accents, materials, marks) + 2 surface effects: `surfaceWarp`, the wall's own photo warped back onto it, and `grainLight`, light running along the wall's grain, + 7 generators: `phoenixFire`, `caustics`, `aurora`, `warpStars`, `edgeRunner`, `traces`, `asciiWorld`) with each one's audio dial, authoring conventions (one `fx_in` sampling site, additive-safe premultiplied output, clip-box space, the strobe safety cap), and how to re-run the gates (`scripts/fx_still.py` offscreen while writing, `scripts/fx_video.py` the same over a real clip (+ `--feedback` for `library/prototypes/`), `scripts/fx_gate.py` on screen; why not the 15 fps `preview` channel). Open before writing or changing a clip effect.
- `docs/reference/resources.md` — running index of external links (repos, papers, tools) worth knowing about, each with a short "why we'd care" note. Nothing in it is a dependency; drop new links here.
- `docs/TODO/render-engine-roadmap.md` — engine **designs** keyed §5.x (§5.11 reliability/probation, §5.5 WGSL `#import`, §5.15 effect chains, §5.16 feedback + `post`, §5.17 TAKE transitions, §5.7 layer object…). It does not schedule them — the gig plan and the toolbox plan do. Landed sections are drained to pointers into the reference doc.
- `docs/TODO/shader-memory.md` — **agreed 2026-11-04; built in four phases, each with its own gate** (1 surface reads — **landed 2026-11-04**, contract in `render-engine.md` §2.4, two gate items open; 2 `@wall` + integrated dials, 3 memory, 4 bakes/slots/sim steps): what an effect can know and keep, as one four-function shape (`prepare` / `tick` / `update` / `effect`), W1 the `@wall` layer override (light only where the wall returns it, applied by the engine after `effect()`), D1 integrated dials (`i_param`, seconds or bars), M1 `fn update` + `sample_feedback` (+ `state.dt`, clear rules, per-region memory draws, a 10 s film verdict), P1 `fn prepare` (pure, cached, tiled bakes), M2 slots via `fn tick`, M3 sim steps under `steps × scale² ≤ 1`; compute/atomics deferred. Replaces §5.16's feedback half. Open it before touching surface reads (`sample_depth`, `sample_image_alt`, the mask atlas format), feedback, `state.dt`, `library/prototypes/lightTrails/` or a library effect's dials.
- `docs/TODO/gig-2026-11-live-video.md` — **the current priority**: six-week build plan for a Nov 2026 live gig (engine video, aspect fix + locked project canvas, provenance sidecars, `check_frames`, project switcher, region × clip-slot grid, seed clip effects, style recipes; the probation window E2 and MIDI are **on hold** since 2026-10-12): settled decisions D1–D16, cross-lane contracts C1–C6 (project file, sidecars, clip files, `source_box`, clip binding, `library/` layout) and hand-off work packages (P*/E*/A*/F1/S1) with lanes and gates. Its sidecars (C2), clip files (C3), per-project cap and grid file are being replaced by the Studio plan below. Open it before starting any of those.
- `docs/reference/crowd.md` — the Crowd add-on as built (`crowd/`, which has its own `CLAUDE.md`): phone page, Conductor, Maker, their contracts and traps. Open when touching `crowd/`.
- `docs/TODO/crowd-live-gigs.md` — **the Crowd add-on's next steps and open work, for its first show on a chateau facade on 7 Nov 2026**: the code is built and untested on the wall; rehearsal tooling, keys, tuning and on-site checks remain. Open it first when picking Crowd back up.
- `docs/TODO/studio-content-library.md` — **agreed 2026-10-15, building now, all of it by 7 Nov (H1 by ≈ 24 Oct)**: the content side of the app. The MCP server becomes a long-lived **hub** (app-spawned, `127.0.0.1:8787`, owns `~/WZRD/media/.wzrd/library.db` + render jobs + spend), renders land in a media library (`~/WZRD/media` + extra roots indexed in place), each file carries its identity in an embedded `wzrd` metadata tag (sidecars retired), opt-in 0–9 scores + tags, a **Studio** room (browser, preview monitor, Render panel, jobs), and Resolume-style clip **decks** per show (`decks.json` replacing `clipgrid.json`, library files referenced in place, Relink by fingerprint). Every package has landed (pointers into the reference docs); open: A2's on-screen check (AFK block B9). Open it before touching render outputs, sidecars, `provenance.py`, the active project, the spend cap or the clip decks.
- `docs/TODO/textureflow-render-queue.md` — **building (2026-10-24)**: a render queue over both TextureFlow backends (a hub-owned Modal lane; the desktop job server owns its own queue), Modal/Local toggle, the hub starting a dead desktop service over SSH (`textureflow-ctl start`), GPU hand-off with lab batches (`gpu.want`), live progress (Modal Dict side channel) + stage-aware ETA, queue panel with reorder/move, one-click Upscale. Holds the decisions Q1–Q8 and the hub API contract lanes H/U build against. Open it before touching `texture_flow` dispatch, `jobs.py`, `/api/jobs*`, `/api/tf/*`, `JobsPill`, the Render panel's backend, or the queue panel.
- `docs/TODO/show-setup.md` — **landed 2026-10-16**: the show-setup wizard (photos → surface → segmentation → regions → pack), named project assets, prompt templates, soft delete. Holds its decisions G1–G11 and the open on-site checks (Project white on a real projector, Finder drops, detection on a real night photo). Open it before changing the wizard, assets, the trash or the folder map.
- `docs/TODO/vj-tool-feature-survey.md` — **research survey, awaiting Xander's review (2026-10-12)**: UI/UX/control features of Resolume, TouchDesigner, MadMapper, HeavyM, Millumin, VDMX, Synesthesia, each tagged with WZRD status (have / planned / gap / rejected) and relevance, plus 14 top picks. Input for future build specs — check it before designing an operator-UI or control feature, so we borrow instead of reinventing.
- `docs/TODO/vj-toolbox.md` — the **post-gig** build order toward a full VJ instrument: global effects library, effect chains + feedback + post, TAKE transitions, the Site setup room, MIDI (in-app generation moved to the Studio plan) — as packages T0–T6 with dependencies, plus a phase-7 sketch of the in-app agent chat (host the Claude Code session in Foreman, `~/Documents/GitHub/agent_frameworks/foreman`; build only the WZRD panel). Don't start it before the gig plan is done.
- `docs/TODO/perf-monitor.md` — systematic perf measurement. **PM1–PM3 shipped** (the always-on CPU frame profiler `render-core/src/perf.rs`, sampled per-pass GPU timestamps `render-core/src/gpu_timing.rs`, `perf` / `perf_spike` channels — `docs/reference/render-engine.md` §2.9; the windowless `render-core --bench` + `scripts/perf_gate.py` regression gate, scenarios in `render-core/perf/scenarios/`, baselines in `render-core/perf/baselines/` — §2.10); still design: per-layer `perf.profile` + the graphed panel (PM4); open: the gate's budgets to confirm. Open it before touching frame timing, telemetry `fps`/`frame_stats`, or the E2 probation window; a new cost path adds a `perf::Stage` (CPU) or `perf::GpuPass` (a new render pass) **and** adds or extends a bench scenario.
- `docs/TODO/native-preview-underlay.md` — the native preview **underlay landed 2026-10-12** (a Metal view beneath a transparent webview in Live/Design/Align; current state in `render-engine.md` §1b and `operator-ui.md`); what's left is U7: soak it through a gig, then delete the `WZRD_PREVIEW=window` child-window fallback. Open it before removing that fallback.
- `docs/TODO/afk-test-session.md` — the **one-sitting screen-test runbook**: every test that needs the engine window in front with nobody at the Mac (fps gates, 60 fps screen-recorded flash checks, window screenshots), as self-contained blocks run in order when Xander announces an AFK window. Append a block there (template at the bottom) instead of asking for your own session; open it when you're the runner.
- `.claude/skills/afk-session/` — **how to run an unattended session** (Xander AFK / "the screen is yours" / a perf sweep): hold the screen, auditor + worktree-implementer fan-out with a build gate and GPU lock, interleaved A/B instead of a gate run on a loaded machine, on-screen measurement recipes + traps, helper scripts (`ab.py`, `appcpu.sh`, `spikes.py`). Claude loads the `afk-session` skill; any other agent reads its `SKILL.md`.
- `docs/TODO/backlog.md` — small low-priority leftovers with no plan of their own (own `FAL_KEY`, image draft tier, reviving the parked cloud MCP deploy). Check it before adding a one-off TODO elsewhere.
- `docs/TODO/midi-controller.md` — hardware MIDI controller spec: **map mode** (⚙ Setup → Map controls: click any UI control, touch the hardware, mapped), a control registry whose stable ids every mappable primitive carries (`data-control`), reusable profiles in `~/WZRD/midi` + per-show overlay, warn-don't-crash resolution, `midir` bridge. App-only. **On hold (2026-10-12)** — don't start it until Xander lifts the hold.
- `docs/finished/` — retired plans (v1 build plan lives here). Write-only; never read from it.

## Setup & Commands

```bash
# Install (editable, with all optional deps)
pip install -e ".[islands,mcp]"

# Run any module standalone
python -m wzrd.detect photo.jpg -o cropped.png
python -m wzrd.darken surface.jpg -o dark.png
python -m wzrd.align source.png target.png -o aligned.png
python -m wzrd.subtract generated.png background.png -o light.png    # a still or a video
python -m wzrd.wall_model light.png --lit surface_lit.png --dark surface.png -o wall.jpg    # what the audience will see
python -m wzrd.islands input.png -o regions/
python -m wzrd.prepare_surface lit.jpg ambient.jpg --size 1376x768 -o surfaces/

# Run smoke tests (all or specific modules)
python test.py --all
python test.py subtract darken

# Run MCP server locally
python -m wzrd_mcp            # the Studio hub: HTTP on 127.0.0.1:8787 (/mcp + /api), one per machine (hub.lock), exits after 1 h idle
                              # (normally the app spawns it; Claude Code picks it up via the repo's .mcp.json — only if the hub is up at session start, else /mcp → reconnect)
python -m wzrd_mcp --no-debug # disable verbose tool logging
python -m wzrd_mcp --stdio    # stdio transport (Claude Desktop spawns this itself)

# TextureFlow GPU endpoint: code, deploys and tests live in the textureflow-lab repo (pushing its main redeploys it).

# Realtime engine (headless agent path — no UI process)
# Toolchain: rust-toolchain.toml pins rustup 1.99.1 for both crates (Homebrew cargo ignores it and would
# rebuild the whole shared target/). In a shell that predates rustup: export PATH=$HOME/.cargo/bin:$PATH
# NOTE: there is NO `render-core` on PATH. `cargo build` only writes the binary
# into render-core/target/. Launch via `cargo run --` or ./target/release/render-core.
cd render-core
python ../test.py pack   # one-off: build the example pack the sample scene points at
cargo run -- --scene examples/phase3_smoke.scene.json --windowed --no-osc
# --no-osc runs without the audio server (clocks tick, audio.* drivers → 0).
# Drop it and start the audio server to make audio-reactive layers (flash/drift) respond.
# --windowed → drop for borderless fullscreen; add `--display 1` to pick a monitor.

# Perf check (repo root; windowless, runs from any shell; see the rule below)
cd ..
uv run scripts/perf_gate.py                         # quick check: build, smoke + clips-7 + knob-latency, table vs baseline (~20 s)
uv run scripts/perf_gate.py warp-64 clips-7         # quick check of the scenarios your change touches (--help has the table)
uv run scripts/perf_gate.py --full smoke            # one scenario at full length, 3 runs
uv run scripts/perf_gate.py --status                # who is measuring, who waits, how loaded the machine is
uv run scripts/perf_gate.py --update-baseline --reason "..." <scenarios>   # a cost you added on purpose (+ a scenario that covers it)
uv run scripts/perf_gate.py --full --why "..."      # the whole suite, minutes: only per the rule below, with run_in_background
uv run scripts/perf_lock.py run --label "..." -- <cmd>   # anything else that renders (direct --bench, fx_gate.py) under the GPU lock

# Look at a scene without touching the wall (windowless, its own process; writes stills + still.json, exit != 0 on errors)
./render-core/target/release/render-core --still --scene piece.json --effects ~/WZRD/effects --at 0,2.5,5 --out out/

# Realtime Audio Feature Server (separate repo — feeds audio.* drivers over OSC :9000)
cd ~/Documents/GitHub/Realtime_PyAudio_FFT
uv run audio-server --open    # auto-connects to a running engine mid-flight

# Tauri control shell (single-process since 2026-07-12 — engine runs in-process)
# No separate render-core build needed: the shell links render-core as a library.
cd wzrd-app
pnpm install                  # one-off
WZRD_SCENE=../render-core/examples/phase3_smoke.scene.json pnpm tauri dev
# One process, two windows: webview UI (native preview view underneath) + engine output.
# WZRD_PREVIEW=window restores the old preview child window (stage fallback until soaked).
# WZRD_SCENE is optional: without it the app opens the most recent project; switch
# projects / restart the engine from the TopBar project menu.
# Test projects with HAP clips: uv run python wzrd-app/scripts/fixture_projects.py
# `pnpm tauri dev` only rebuilds on src-tauri/ edits: after a render-core-only change the app keeps the old engine
# (silent until a scene hits the difference). `touch wzrd-app/src-tauri/src/lib.rs` rebuilds + restarts it.
# Output window starts OFF (TopBar OUTPUT pill turns it on). WZRD_OUTPUT=window | display:<idx>
# (or WZRD_DISPLAY=<idx>) turns it on at boot — AFK/fps runs need this.
# Runs the engine WITH OSC enabled; audio.* layers stay at defaults until the audio server is up.
# The TopBar Audio lamp starts the audio server on click (Rust binary, FFT off, its page in a new tab of the default browser;
# src-tauri/src/audio.rs). WZRD_AUDIO=1 (or `pnpm tauri dev -- -- --audio`) does the same at boot.
# Checkout: WZRD_AUDIO_DIR, else `audio_server_dir` in settings.json (linked from the lamp's popover), else the usual
# code folders. Killed on shell close; a failed start is non-fatal.
```

**Perf rule:** after any change under `render-core/` or `wzrd-app/src-tauri/` — or a UI change that subscribes to a high-rate telemetry channel — run the quick check plus the scenarios your change touches, and paste its table into your summary. **Several agents share this machine and the gate handles that itself: it queues on one GPU lock, reuses a pass of the same binary, and compares any FAIL with the last passing binary under the same load. So read the verdict and trust it:**
- **FAIL** is confirmed: not done. Check it's your code first; the shared tree's binary also holds other agents' uncommitted edits (the footer lists them).
- **NOISE** or **exit 3** (BUSY, UNSURE) is not a finding. Do not investigate. On exit 3, re-run when `--status` shows it quiet.
- **The whole suite (`--full --why`) is never a routine step of one task.** Only for a whole-baseline refresh, for closing a batch of merged engine changes, or when Xander asks.
- A cost you added on purpose: add/extend a scenario in `render-core/perf/scenarios/` that covers it, then `--update-baseline --reason "…"` for that scenario (it refuses to write from a busy machine).
Details: `docs/reference/render-engine.md` §2.10.

No linting, formatting, or CI pipelines are configured. No pytest — tests use a custom `test.py` with assertions on file existence and return types. Test assets live in `test_imgs/`, outputs go to `test_results/`.

## Architecture

**Vocabulary** (same words in code, UI, tools and docs):
- **Region** — one masked shape of the surface (a pack entry).
- **Group** — a named set of regions (the old "tag"); stored in the pack's `identity.json`, never `pack.json`. A target is `<region id>` or `group:<group id>` everywhere (`region=` args, render records, `decks.json` rows); a selector with `merge: true` makes one group one surface, so one clip spans its regions.
- **Layer** — one instruction in `scene.json`: a target + an effect + dials (the old "binding"; `upsert_layer`).
- **Stage** — an effect upstream of a layer's own, rendered offscreen; its output is the next one's `image` (`stages` in `scene.json`; a generator through a clip effect is one). Contract: `docs/reference/render-engine.md` §2.1.
- **Effect** — a card: shader + dials. "Shader" means only its code. Its id (folder name) is fixed; the name the operator sees and renames is a display name (`labels` in `library.json`).
- **Generator** — an effect with no clip-needing `image` input: it makes its own picture, so it plays from a deck slot and lives on the Generators tab. Derived from the descriptor (`needsClip`), never stored.
- **Clip** — a playable (HAP or DXV3 DXT1) file, bound to a layer's `image` input.
- **Deck** — a shelf of clips per target (`decks.json`).
- **Pack** — a show's regions on disk (`wzrd.pack`, `build_pack`; the old "layer pack").
- **Design room / Live room** — the two show rooms, touching the design leg (the draft) and the live leg (the wall). There is no leg switch; the old names are Prepare (= Design) and Perform (= Live), still in older plans in `docs/TODO/`.

Old files load forever (`wzrd_mcp/compat.py`, `state/scene.ts::parseScene`, `pack.rs`). Older plans in `docs/TODO/` may still say binding (= layer) and pack layer (= region). wgpu's own `binding`/`BindGroup` and the mixer's `layer_opacity` keep their names.

**Two Python packages** defined in `pyproject.toml`:
- `wzrd/` — Core image/video processing library
- `wzrd_mcp/` — FastMCP server layer wrapping wzrd functions as tools

**One Rust crate** at the repo root:
- `render-core/` — Realtime additive projection-mapping engine (wgpu + winit). Now a `[lib] + [[bin]]` crate. The standalone binary (`render-core --scene scene.json`) consumes a pack produced by `wzrd.pack` and is the headless agent deployment target. **Primary engine context doc: `docs/reference/render-engine.md`** (contracts, current state; roadmap in `docs/TODO/render-engine-roadmap.md`). Phases 0–4.2 are landed, plus the 2026-07 performance/telemetry pass (occlusion-aware rendering, live `param.set` knob path, all telemetry channels emitting), roadmap §5.2–§5.5 (per-layer identity + `pick` selectors; engine-written `session.json` sidecar for operator state; operator masters brightness/speed/saturation/audioListen via `master.set`; descriptor-driven param metadata + live per-layer overrides via `param.set {layer, param}`), roadmap **§5.6 two-deck** (landed 2026-07-12 — design/live legs, `promote`/`pull` with bar-quantized crossfade, LIVE⇄DESIGN toggle as a **full control switch** (per-leg transport/masters/knobs/overrides; promote copies design's tuning live), shader pre-flight probe gating the design leg, design-draft autosave; full contract in `docs/reference/render-engine.md` §2.6. With a control surface the engine runs two legs and all authoring targets **design**; headless stays single-leg), and roadmap **§5.10 authoring MCP + §5.13 identity-sidecar engine slice** (landed 2026-07-22 — `wzrd_mcp/engine_tools.py` exposes the authoring slice (scoped `get_scene_context`, facet-bound writes, probe verdict + thumbnail in every author reply) to a local Claude Code session; engine side: design rev/epoch + sticky `changes` ring, per-connection actor (`hello`), `base_rev` CAS on `scene.load`, probe-deferred `effect.upsert`, `identity.json` groups/labels via `identity.setGroups`, webview reverse-sync + ADOPT button, agent mirror file; contract in `docs/reference/render-engine.md` §2.7/§2.2. The agent never touches live — `promote` stays a human UI act), and roadmap **§5.14 alignment layer** (landed 2026-08-12 — the final pass is an n-point output warp whose base is the 4-corner homography, baked into an offset LUT so per-frame cost is one texel read; engine-written `alignment.json` per project directory, `alignment.get/set/reset/setTestPattern` + a sticky `alignment` channel, and the Align route. Engine-wide, never per leg, never scene content — no MCP verb touches it; contract in `docs/reference/render-engine.md` §2.8), and roadmap **§5.9 video** (landed 2026-10-10 as gig package E1 — HAP clips as an effect `image` input read via `sample_image(uv)`, decoded in `video.rs` on a thread per stream, placed by the pack's `source_box`; contract `docs/reference/render-engine.md` §2.1/§2.4):
  - **Phases 0–3:** pack loader, scene-aware compositor, homography pass, driver bus (clock + audio via OSC + ui-slider stub), built-in effect catalog (`tint`, `hueCycle`, `flash`, `wobble`), **inline + project-local user-WGSL effects with `naga`-validated swap-on-success hot-reload (D15)**. User effects live in an effects dir, `<effects>/<name>/{shader.wgsl, descriptor.json}`: `<scene_dir>/effects/` headless, the shared `~/WZRD/effects` in the app. Audio features (`audio.band`, `audio.onset`) arrive over OSC from the standalone Realtime Audio Feature Server (separate Python repo at `~/Documents/GitHub/Realtime_PyAudio_FFT`) — bind defaults to `127.0.0.1:9000`, override with `--osc-addr`, skip with `--no-osc`. No `audio.rms`/`audio.bpm`/`audio.fft` in v1.
  - **Phase 4 (Tauri shell) + single-process collapse (landed 2026-07-12):** `wzrd-app/` wraps the engine for humans, running `render-core` **as an in-process library** on a dedicated render thread (one process; the old subprocess split is retired). Tauri commands call `rpc::dispatch` directly; the engine's WS server still binds `127.0.0.1:9123` serving the identical §3.11 method set to external MCP / remote clients. Engine modules: `lib.rs` (`pub fn run(cli)` + `hold_latency_critical_assertion`), `core.rs` (host-agnostic `Core` — GPU/plan/drivers/telemetry/WS, takes any `wgpu::SurfaceTarget`; `control_channel()` for embedding hosts; native-preview attach), `app.rs` (thin `WinitHost` for the standalone binary), `gpu.rs` (device/pipelines + `PreviewTarget` second swapchain), `rpc.rs` (JSON-RPC dispatch + EngineCommand queue + `wgsl.validate`), `ws.rs` (tungstenite accept-loop + per-conn IO thread), `telemetry.rs` (sticky bus + FPS percentiles + demand-gated, GPU-downscaled JPEG preview + `preview.snapshot` readbacks).
  - **Headless agent path is unchanged** — the standalone `render-core` binary (winit-hosted); omit `--ws-addr` and the engine has no control surface, only file-watcher hot-reload.
  See `docs/reference/render-engine.md` (primary), `render-core/README.md`, and `wzrd-app/README.md`. Audio-server internals are documented in the `Realtime_PyAudio_FFT` repo itself.

**One Tauri app** at the repo root:
- `wzrd-app/` — single-process control shell (engine in-process; TauriHost residue in `docs/reference/render-engine.md` §1b). React + TypeScript + Vite + Tailwind, a Resolume-style VJ desk: rooms **Studio** (⌘0: browse/label/render content against the hub, Render panel — `hub.rs` spawns/attaches it, `library.rs` reads `library.db` read-only), **Design** (⌘1: edit the draft: surface map, effect picker, Monaco code in a modal) and **Live** (⌘2: play the wall: monitor, masters) as tabs — one component, `routes/Show.tsx`, whose stage, looks, Clips|Layers panel, TAKE deck and dials hold the same place in both, and the room decides which leg the controls touch —  with **Align** (⌘3, §2.8 warp) and **Debug** (⌘4) one click down in the ⚙ Setup menu, which also holds the per-project panel-layout lock (`ui/layoutSplit.tsx`, saved in `<project>/ui_layout.json`); a TopBar project menu switches projects / restarts the engine. Map, rules and traps: **`docs/reference/operator-ui.md`**. Two rules bite most: every operator action lives in `src/state/actions.ts` (control-leg writes are *throttled*, masters write both legs), and every scene mutation funnels through `src/state/sceneCommit.ts` (optimistic, engine push debounced, disk only after engine accept) — don't add a second commit path. Alignment commits via `state/alignment.ts`, never `sceneCommit` (not scene content). Backend in `src-tauri/`: `engine.rs` (TauriHost: `EngineWindows` created once + one `EngineHandle` per engine instance, render thread with `NSWindow.occlusionState` polling, telemetry fan-in (streaming channels only on webview demand, batched emits), preview host), `underlay.rs` (the native preview `NSView` under the transparent webview), `projects.rs` (project list, per-machine `settings.json` recents, re-root = shutdown + boot on the same windows), `decks.rs` (per-show clip decks `decks.json`: read + one-time migration, CAS write, fingerprints), `fork.rs` (project "Save as…"), `autosave.rs` (120 s rollback snapshot `.wzrd/autosave.json` + Restore), `relink.rs` ("Relink missing": moved clips by render id → fingerprint → size walk), `hub.rs` (hub spawn/attach + lamp + `/api` proxy), `audio.rs` (the Audio lamp's click: find/build/run the audio server), `library.rs` (read-only `library.db` + media URL scope), `layout.rs` (`ui_layout.json` read/write), `rpc.rs` (Tauri commands proxying engine methods + looks file I/O), `devport.rs` (debug-only HTTP twin of the shell commands for the browser bridge, plus `webview_eval`/`debug_log` so agents can drive the app's own webview), `lib.rs` (tee logger, App Nap opt-out, scene-path resolution, swappable `Session`, teardown in `RunEvent::ExitRequested`). Scene path via `WZRD_SCENE` env or `--scene`, else the most recent project. The same UI also runs in a plain browser at `localhost:1420` during `pnpm tauri dev` (engine WS + the shell's debug port behind Vite's `/__shell` proxy) — use it for scripted UI testing.

**No Modal deploy lives here.** The TextureFlow GPU endpoint (live app `textureflow` + the ComfyUI-graph fallback `wzrd-textureflow`, env `wzrd`) is built and deployed from the `textureflow-lab` repo (`~/Documents/GitHub/Gigabrain/VJ/textureflow-lab`); WZRD only calls it by name. Details: `docs/reference/textureflow.md`.

### wzrd/ package

**Import strategy** (`__init__.py`): Eagerly imports `subtract` and `utils`. All other modules (`darken`, `detect`, `align`, `islands`, `wall_model`, `prepare_surface`) are lazy-imported via `__getattr__` to avoid loading heavy deps (scikit-learn, etc.) when not needed.

**No centralized config.** Each module defines its own `DEFAULT_*` constants. Do not introduce a config system.

**Key modules and their relationships:**
- `utils.py` — Shared primitives: aspect ratio handling, light extraction, sRGB ↔ linear, video I/O, image I/O helpers
- `subtract.py` — Background subtraction, one pipeline for stills and video (`subtract_media`), two extraction modes (`mask`, `additive`)
- `wall_model.py` — Predicts what the audience sees by running the engine's wall model (`render-core --simulate`, needs a built binary); the report and comparison sheet
- `darken.py` — Gradient-weighted histogram equalization in CIELAB space
- `detect.py` — Projection surface crop: corners → perspective crop, preview, I/O; the finding is `throw.py`
- `throw.py` — `find_throw`: the projector's light in a lit photo (+ optional ambient photo or a rough seed quad) → 4 straight-sided corners, confidence, warnings; point-light-proof. Behind auto-detect and the wizard's Snap to the light
- `align.py` — Feature matching (SIFT/AKAZE + RANSAC) with template matching fallback, ECC sub-pixel refinement
- `islands.py` — KMeans color clustering + connected components (requires scikit-learn)
- `align_aids.py` — projector-alignment maps of a surface crop (9, picked by wall-model simulation) and the cross-faded loop of a chosen set: behind show setup's alignment clip (`alignment_clip`). CLI: `python -m wzrd.align_aids crop.png -o aid.mp4 [--maps …] [--stills]`
- `prepare_surface.py` — `rectify_surface`: lit (+ ambient) photo → rectified lit crop, dark surface, aligned ambient at the canvas (detect → align → darken)
- `depth.py` — `estimate_depth`: MoGe-3 Large depth map of a surface crop (16-bit PNG, near = bright, 0 = sky), run in a throwaway uv env by `depth_worker.py` (MLX on Apple Silicon, PyTorch on Linux/NVIDIA). Show setup makes one per show; the engine reads it as `surface_depth` (old name `sample_depth`). CLI: `python -m wzrd.depth crop.png [-o depth.png]`
- `level.py` — `estimate_tilt`: a photo's roll from its straight lines (the wizard's Auto-level); `level_image` rotates + crops. CLI: `python -m wzrd.level photo.jpg [-o out.jpg]`
- `pack.py` — Authors the offline ↔ runtime pack (`pack.json` + `masks/` + `references/`) consumed by the realtime `render-core` engine. CLI: `python -m wzrd.pack <masks_dir> --surface ... --tags tags.json -o pack/`
- `conditioning.py` — a show's conditioning maps (`<show>/conditioning/<id>.png`: edges, line art, masks, region colour/outline/distance, depth normals/contours), remade from the pack by `build_pack` / `estimate_depth`; agents pass them as `map:<id>`. CLI: `python -m wzrd.conditioning projects/<show>`
- `interpolate.py` — bakes in-between frames into a clip (the panel's Smooth). macOS only for now: `available()` is false elsewhere and the app hides it; Swift pipe in `native/`

### wzrd_mcp/ package

MCP server that wraps wzrd functions as tools. **Local-first:** tool outputs
land in a project folder on this machine and every tool returns absolute local
paths (and accepts them as inputs), so steps chain path-to-path and a project
folder is directly loadable by the engine.

FastMCP 4 / MCP SDK 2.x. **Server map, registration stack, skills and the
operator gate: `docs/reference/mcp-server.md`.** What bites in most sessions:

- **Register every tool with `server.tool(title=, tags=, …hints)`**, never a bare `@mcp.tool` — it applies the timeout from `tools_config.json`, text-only results, MCP annotations and `logged_tool` (logging + error wrapping), so tool bodies have no try/except/log boilerplate. Every tool needs a `tools_config.json` entry. **The agent gets imagination, the app gets hands:** a hands-on act the UI already does (show setup, pins, moving files, decks, cancelling) is not an agent tool; the wizard's steps are `tool(app_only=True)` — hidden from `/mcp`, run by the app via `/api/tool` (`docs/reference/mcp-server.md` "Agent surface vs the app").
- **Craft goes in skills, contracts in docstrings.** Workflows, prompt formulas and recipes live in `wzrd_mcp/skills/<name>/SKILL.md` (loaded on demand via `load_skill` / `skill://` resources / prompts); the server `instructions` carry only physics, the call contract and the job map (`server.py::_JOB_MAP`: job → tools + skill to load; every agent-visible tool and skill must be on it, `test.py mcp` checks). Skills and the map name tools, so renaming a tool means grepping `skills/` and `_JOB_MAP` too.
- **Generators write to the media library, venue tools to the project.** `nano_banana`, `texture_flow`, `kling_*`, `make_playable`, `extract_frames`, `concat_videos` land in `~/WZRD/media` (`WZRD_MEDIA_ROOT`; the Studio target folder, else `inbox/`; `dest=` overrides) via `library.output_path`. `subtract_background` and `simulate_projection` too, but an omitted `dest=` means the show's `video/` for a video, `generated/` for a still. **Agents only ever see the show open in the app** (`selection.project`, which only the app writes; `WZRD_PROJECT` headless): no agent tool takes `project=`, replies name the `show`, and with none open project tools refuse. The app keeps explicit shows (a top-level `project` on `/api/render` + `/api/tool`, the arg on app-only tools); `set_project` (app-only) creates/opens a show and locks its canvas; agents read a show with `show_info`.
- `project.py` — Project folders under `projects/` (gitignored; `WZRD_PROJECTS_ROOT` moves the root, `WZRD_PROJECT` is the last-resort default). Reserve destinations with `output_path`/`output_dir` *before* running work so libraries write straight into the project (sidecar files like alignment-aid videos follow for free); `store`/`download_async` bring in files produced elsewhere. **The layout is a render-core scene directory on purpose** — `scene.json` + `packs/<pack>/` — which is why `build_pack` output loads as-is. A new project locks a **canvas** once (`project.json`, a Nano Banana native size): surface/region/pack tools refuse their own sizing args then, and every model-output → surface mapping undoes the model's crop (`wzrd.utils.uncrop_*`) — never a stretch.
- **Render records are automatic:** `logged_tool` gives every media file a call creates a render id + creation record, embedded in the file as the `wzrd` tag and stored in `library.db` (`provenance.record_outputs`); `.meta.json` sidecars are retired (still read as a fallback). Tool bodies never write records; they return a private `_provenance` dict (cost per output, region, `variant_of` for a playable clip). Paid tools check the **daily, global** spend cap first (`provenance.check_spend`, summed from the `jobs` table). Tests: point `WZRD_MEDIA_ROOT` at a temp dir.
- **All logging goes to stderr via `_log._emit`** — under the `--stdio` transport stdout carries JSON-RPC, so a `print()` to stdout anywhere in a tool breaks the protocol.
- `fal_tools.py` uploads local inputs to FAL's own CDN just in time (FAL's workers can't read this disk); `google_tools.py` sends refs inline. `file_io.py`'s S3 half, `auth.py` and `modal_app.py` are **parked** (a container's project folder is ephemeral scratch).

**Flow:** local paths (or URLs) in → call wzrd function → write into the active project → return local paths.

**`texture_flow` renders on our own Modal app** `textureflow` (env `wzrd`), deployed from the `textureflow-lab` repo (`deploy.py`; its CI redeploys on every push to its `main`, so WZRD always runs the lab's latest pipeline; the old ComfyUI-graph app `wzrd-textureflow`, now in the lab's `comfyui_app/`, stays deployed as the fallback via `TEXTUREFLOW_APP=wzrd-textureflow`): local paths are sent as bytes, URLs pass through, only caller-set args go over the wire (the server owns defaults + validation; the tool's args and their docs are generated from the endpoint's published spec — never hand-write a TextureFlow arg), mp4s land in the media library (previews in `.wzrd/intermediates/`). No Eden, no S3. A redeploy discards the app's GPU snapshot, so the next 1–2 cold starts take 2–3 min — prime it with a draft render before a show. Contract: `docs/reference/textureflow.md`.

**Environment variables (`.env` loaded automatically, see `.env.example`):**
- `GEMINI_API_KEY` — Required for `nano_banana` (Google Gemini API). `VERTEX_API_KEY` (+ optional `GOOGLE_CLOUD_PROJECT`) is the fallback when it's unset
- `FAL_KEY` — Required for the kling tools
- `PIKA_API_KEY` — Required for `pika_h3_image_to_video`
- `WZRD_PROJECT`, `WZRD_PROJECTS_ROOT` — fallback project name / root folder for projects
- `WZRD_MEDIA_ROOT` — the media library home (default `~/WZRD/media`)
- `WZRD_RENDER_CORE` — the engine binary `simulate_projection` runs (default `render-core/target/release/render-core`)
- `TEXTUREFLOW_BACKEND` (`modal` default | `local`), `TEXTUREFLOW_LOCAL_URL`, `TEXTUREFLOW_LOCAL_TOKEN` — `texture_flow`'s default backend and the desktop GPU job server (`docs/reference/textureflow.md`); `TEXTUREFLOW_APP` picks the Modal app
- `WZRD_API_KEY`, `WZRD_MODAL_SECRET` — remote deployment only
- `AWS_*`, `CLOUDFRONT_URL` — read by nothing on the local path; they only wake the dormant S3 code

## Extras

- **opencv-python pinned** to <4.11.0 (missing macOS wheels above that).
- `wzrd/deprecated/` contains old implementations — not part of the package.
- `archive/` folder contains pre-engine planning docs — historical only.
