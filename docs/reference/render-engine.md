# Render engine — architecture reference

> **Primary context doc for coding agents working on the realtime engine**
> (`render-core/` + `wzrd-app/`). It describes the system as it exists after
> the 2026-07 performance/UX pass and the contracts you must not break. The
> structural roadmap lives in
> [../TODO/render-engine-roadmap.md](../TODO/render-engine-roadmap.md) —
> references of the form **§5.x** in this file point there. The north star
> for every trade-off is [user_design_spec.md](user_design_spec.md) — read it
> first. The one-sentence thesis: *the segmentation of a physical surface is
> the central scene primitive; light is added to named regions; the dark
> stays dark.*
>
> Parenthetical references of the form *(v1 §x)* point at the retired
> original build plan (phases 0–4.2, all landed; now in `docs/finished/`).
> They are historical rationale only — nothing in v1 is needed to work on
> the engine; everything load-bearing is inlined here.

### Target scenes (the effect model's north star)

Three scenes define what the engine must express **without writing per-scene
shader code** — the litmus test for the effect/driver/selector model:

- **Tree at night.** ~20 leaf clusters, 1 trunk, 1 ground, 1 sky. Leaves:
  slow per-cluster hue cycle through a palette; all-leaves white flash on
  bass kick; one random leaf "blooms" (radial gradient from centroid) every
  4 bars. Trunk: vertical scroll like sap flow. Ground: green ripple
  flood-fill from trunk base on kick.
- **Rock formation.** ~8 segmented rocks + background. Each rock independent
  low-frequency Perlin color drift. A specific rock "wakes up" on a MIDI note
  (bright pulse propagating across that rock's mask). Background plays a
  pre-rendered cloud HAP clip masked to its region.
- **Building facade.** Pillars, windows, doors, roof. Building motion
  (ripples, sway), characters appearing and walking across mask regions,
  story beats triggered by MIDI/OSC cues.

Same engine, same primitives — only the pack and layers change. When
a proposed feature can't be justified against one of these, it's probably out
of scope.

---

## 1. System shape (as built)

**Single-process collapse landed 2026-07-12** (Steps 2–3; the plan doc is
retired to `docs/finished/` — everything durable is in §1b below). The operator app is **one process, three native windows**;
the engine runs as a library on an in-process render thread. The standalone
`render-core` binary remains a separate deployment target for headless
agents.

```
┌────────────────────────────┐   pack/ (pack.json + masks/)
│ OFFLINE — Python           │ ──────────────────────────────────────────┐
│ wzrd/ + wzrd_mcp/          │                                           ▼
│ photo→detect→align→darken  │      ┌──────────────────────────────────────────────────┐
│ →islands→pack             │      │ wzrd-app (Tauri, ONE process)                    │
└────────────────────────────┘      │  main thread: webview window (React UI) +        │
                                    │    native preview NSView *under* the webview     │
┌────────────────────────────┐      │  engine-render thread: render-core::Core         │
│ Audio Feature Server       │      │    - engine output window (wgpu, tao handle)     │
│ (~/GitHub/Realtime_PyAudio │ ────▶│    - mask atlas + pass plan + driver bus         │
│ _FFT, separate repo)       │ OSC  │    - file watcher hot-reload                     │
└────────────────────────────┘ :9000│    - native preview blit (same device/composite) │
                                    │  ws threads: JSON-RPC server ws://127.0.0.1:9123 │
┌────────────────────────────┐      │    for external MCP / remote operators           │
│ render-core binary         │      └──────────────────────────────────────────────────┘
│ (headless agent path,      │      Tauri commands → rpc::dispatch directly (no WS hop);
│ winit-hosted, unchanged)   │      the WS server runs the same dispatch for externals.
└────────────────────────────┘
```

### 1b. Collapse residue (Step 2–3, landed + spike-verified 2026-07-12)

- **`wzrd-app/src-tauri/src/engine.rs` is the TauriHost.**
  `EngineHandle::start_in_process` builds `Core::new`, creates the engine
  output window (tauri `WindowBuilder`, needs the `unstable` tauri
  feature), hands the window into `Core::init_gpu` (tauri windows are
  rwh-0.6, exactly as the 2026-07-10 spike predicted), and drives Core
  from an `engine-render` thread with the same per-frame contract
  `WinitHost` uses. `Core::control_channel()` exposes the WS server's own
  `RpcContext` + `EngineCommand` sender, so Tauri commands run
  `rpc::dispatch` directly — one dispatch path for local UI, remote WS,
  and the future MCP wrapper.
- **Occlusion is polled, not evented** — tao has no `Occluded` event. The
  render thread reads `NSWindow.occlusionState` (one objc msg_send) per
  frame for *both* the engine window and the window hosting the preview
  (the main window for the underlay), upholding §3.1 for both swapchains.
- **Render-thread rule (deadlock):** the render thread must never call a
  tauri window method that dispatches to the main thread (`inner_size`,
  `set_*`…) — sync Tauri commands run *on* the main thread and block on
  render-thread replies, so that's a deadlock. Sizes flow in via `Resized`
  events through shared state (`SizeState`).
- **Native preview — the underlay (2026-10-12, replacing the Step-3 child
  window).** `wzrd-app/src-tauri/src/underlay.rs` inserts a plain `NSView`
  with our own `CAMetalLayer` into the main window *directly below the
  `WKWebView`* (both are subviews of wry's `WryWebViewParent`) and turns
  the webview's background off (`drawsBackground` KVC — private, so no Mac
  App Store; the window background is set to the app `--bg`). The render
  thread blits `gpu::PreviewTarget` into it; every bit of HTML composites
  *over* the image, and clicks always reach the webview (in-window
  `NSView` hit-testing ignores alpha). React's `<NativeSlot>` measures its
  rect and pushes `preview_set_slot {x,y,width,height,visible,params}`;
  the backend places the view via `NSWindow.contentLayoutRect` (the
  webview's own frame spans the title bar under the full-size-content
  style — measuring from it lands the image one title bar too high) and
  forwards physical size + `PreviewParams` to the render thread, which
  caps the drawable at composite resolution (the layer's resize gravity
  scales it). Rooms differ only in `PreviewParams` (`core/preview.rs`): Live =
  the deck-toggle leg, each with its own leg's brightness/saturation masters;
  Design = design + the pack's surface photo; any view may set
  `surface` (0..1), which replaces the legacy additive `photo_weight` /
  `light_weight` with the wall model, `shaders/wall_model.wgsl` (the one definition,
  shared with `--still` and `--simulate`; [wall-model.md](wall-model.md)):
  `min(light, 1) × mix(1, reflectance ÷ wall luma, surface) + room × surface`, then
  a hue-keeping roll-off, with the show's dials (`<show>/wall_model.json`, read at attach). The light it starts from has already been through the Wall correction master in `shade()`, so the preview shows the corrected wall. **Why each piece:** the projector clips overdrive before it
  reaches the wall. Reflectance is always the bright crop, because the darkened
  surface is histogram-processed, not a measurement; it is normalised by the crop's
  luma *under the region masks* (`LoadedPack::coverage`, `Gpu::wall_luma`), because a
  whole-frame mean is ruled by a daylit sky (kasbah: 0.24 against 0.08 on the wall).
  So `surface_lit` (0..1) moves only the room term and the projected light reflects
  identically at every value: the two sliders are independent. The room photo is
  `dark^(1-t) · lit^t` × gain `0.25^(1-t)`: geometric, because the photos sit stops
  apart (20× on kasbah) and a linear mix is almost all lit by 10%. Per-channel
  clipping is rejected: it turned saturated light pale on bright patches, the old
  model's visible flaw. At `surface` 0 the shader reads no photo, so Live's default
  costs less than Design. **The room photo is cached:** `photo_blend.wgsl` bakes it
  into one texture, only when the value changes and the slot presents
  (`GpuPass::PhotoBake`, bench `prepare-preview`), so a resting slider costs two photo
  reads and no bake; 0 draws the dark photo with no bake. One cache is enough because
  one slot presents at a time; Design and Live keep separate values, so changing
  room rebakes once. Both photos are uploaded
  at attach, because decoding on a slider move would hitch the render thread that
  also feeds the projector. Align = `program: true`, the
  exact projector final pass incl. the real §2.8 warp (LUT indexed by
  **uv**, `fs_preview`) and test pattern, `dim` 0.55. Same device,
  full-rate, zero readback. Ordering upholds §3.1: on show the view is
  unhidden before the engine presents; on hide the engine stops first.
  **Fallback:** `WZRD_PREVIEW=window` restores the old borderless child
  window ordered *above* the webview (Live only; Design/Align then
  draw the JPEG channel) — the stage escape hatch until the underlay has
  soaked through a gig, then it is deleted
  ([native-preview-underlay.md](../TODO/native-preview-underlay.md) U7).
  HTML rules for the hole: [operator-ui.md](operator-ui.md) trap list.
- **Studio file preview.** A third kind of
  view on the same underlay: `PreviewParams.file` (set by the shell for a
  slot with **id `"studio"`** — rooms are exclusive, so it shares the one
  `NSView`) shows the file opened by `preview.file {path|null}` instead of
  any leg: one clip or PNG/JPEG still, opened with the same
  `video::ImageSource` the compositor uses (its own decode thread +
  staging ring, playhead = wall clock since open × the file's rate, looping, or held / moved by `preview.seek`), blitted
  contain-fit over black by `shaders/file_preview.wgsl` (`fs_file`, HAP Q
  YCoCg handled like `sample_image`). **It never touches a leg:**
  `design_demand` / `live_demand_occluded` ignore a file-mode slot, so the
  Studio monitor alone renders no composite. The source is dropped (decode
  thread exits on channel disconnect — `video::tests::
  dropping_a_clip_ends_its_decode_thread`) on `preview.file null` **and**
  whenever a *visible* non-file slot takes over (`Core::set_preview_visible`),
  so a webview that forgets to close it can't leak a thread. Not on a
  hidden non-file config: those arrive transiently (React StrictMode's dev
  double-mount, a page reload) on the preview-cfg channel, which the render
  thread drains *after* the command queue — dropping there closed a file
  `preview.file` had just opened. **The open runs off the render thread**
  (`ImageSource::spawn_open_many`, the feeds pattern: first-frame decode, a
  whole PNG decode, staging alloc): the reply goes out from
  `Core::poll_file_preview` in a later `poll_inbound`, the previous file
  shows until then, and latest wins — a newer `preview.file`, a close, or a
  leg view taking the slot answers a pending open with an error (the
  Studio monitor ignores replies it no longer waits for). Cost is charged to `Stage::PreviewPresent` /
  `GpuPass::Preview`; bench: `studio-preview` (§2.10), which attaches an
  **offscreen preview target** (`GpuContext::attach_preview_offscreen`) so
  a windowless run pays the same upload + blit. Code: `core/preview.rs`
  (`FilePreview`, `FileOpening`, `cmd_preview_file`, `poll_file_preview`, `present_file_preview`), `gpu/preview.rs`
  (`PreviewOut`, `PreviewDraw`, `render_preview_file`,
  `FilePreviewUniforms::contain`).
- **Crash containment:** GPU errors don't panic any more (§2.14). The
  render loop still runs under `catch_unwind`; a render-thread panic or a
  lost GPU device ends that engine but not the webview, emits
  `engine:status {running:false, last_error}`, and the shell **restarts it
  by itself** (`recovery.rs`, crash-loop guard in §2.14). Session sidecar +
  scene file stay byte-identical (atomic writes). Measured
  relaunch-to-first-presented-frame: **~160–290 ms** (dev build) — the
  ≤20 s contract has ~two orders of magnitude of margin.
- **Clean teardown:** every exit path funnels through
  `RunEvent::ExitRequested` → `EngineHandle::shutdown()` → stop flag →
  join render thread (Core saves the session and drops the GPU context on
  that thread, *before* tauri destroys windows) → audio child killed.
- **Re-rooting:** the engine window + preview host live
  in `EngineWindows` (created once, event handlers registered once); an
  `EngineHandle` is one engine on one scene path. A project switch or
  "Restart engine" is `shutdown()` (the teardown above) + a fresh
  `start_in_process` on the same windows: ~150–250 ms, measured. This
  needs every Core-owned listener to release its port on drop —
  `osc.rs::OscListener` and `ws.rs::ServerHandle` stop + join (WS
  connections are closed, so remote clients reconnect to the new
  engine). The shell's tee logger follows the current engine's bus itself
  (`telemetry::global_bus` is set-once). Project list, settings and the UI
  side: [operator-ui.md](operator-ui.md) "Projects + engine restart".
- **Output window is a manual switch:** created hidden,
  pre-sized to the first pack, shown/placed by `output.rs` from the TopBar
  OUTPUT pill — see [operator-ui.md](operator-ui.md) "Projector output".
  Hidden = occluded = offscreen frames, so nothing here changed.
- **Env knobs:** `WZRD_OUTPUT=window|display:<idx>` (or the older
  `WZRD_DISPLAY=<idx>`) → output on at boot; `WZRD_SPIKE=panic|device_loss|validation|validation_design`
  → a deliberate fault ~5 s after launch, once per process (test hook,
  never in a show; what each should do: §2.14).
- **Known warts:** (1) after an engine crash, SIGTERM is a no-op (the
  signal-hook flag's poller is dead) — quit via Cmd+Q/window close, which
  still works; (2) the `Stage.tsx` slot assumes a
  height-constrained slot when honouring pack aspect; (3) `engine.rs`
  spawns one short-lived helper thread per *queued* RPC so the request
  timeout holds even if the render thread wedges — inline methods dispatch
  on the caller.

- **The two GPU-feature exceptions, both capability-gated.**
  (1) `TEXTURE_COMPRESSION_BC` is requested **iff the
  adapter offers it** (`gpu::GpuContext::bc_supported`) — HAP and DXV clips upload
  as BC1/BC3. Apple Silicon and desktop NVIDIA/AMD/Intel all offer it;
  without it the engine runs unchanged and every clip fails to open
  with a named per-layer warning (stills still work). (2) `TIMESTAMP_QUERY` (`gpu_timing::GpuTimer::FEATURES`) iff the perf
  monitor wants GPU timing (`--perf on` and `--gpu-timing` ≠ 0) **and** the
  adapter offers it (`GpuContext::timestamps_supported`); without it
  `perf.gpu` is `null` and nothing else changes. `_INSIDE_ENCODERS` /
  `_INSIDE_PASSES` are deliberately not requested (§2.9 says why). Everything
  else stays `Features::empty()` / `Limits::default()`. Video decode is pure Rust (hand-written MOV reader +
  the `snap` crate) — no ffmpeg link, no VideoToolbox.

**The headless agent path is sacred.** `render-core --scene foo.json` with no
`--ws-addr` runs with no control surface at all: an agent writes `scene.json`
+ `effects/*.wgsl`, the file watcher hot-reloads, the projector updates.
Every feature must keep working on this path; the GUI is ergonomic sugar,
never load-bearing (design spec: "if an authoring path requires the GUI to
exist — find the headless path first").

### Load-bearing decisions carried forward from v1

Still committed, condensed (historical rationale in the retired v1 plan):

| # | Decision |
|---|---|
| D1 | Native Rust + wgpu render core; the browser never renders the projector output. |
| D3/D4 | The pack is the offline↔runtime contract; masks live in one `Texture2DArray<R8>` (256-slice cap). |
| D7 | Selectors (`region`/`group`/`all`) over hard-coded indices; region ids are semantic and survive re-segmentation. |
| D9 | Calibration = an in-engine **n-point warp** as the final pass, whose base is the 4-corner homography (§2.8, 2026-08-12). Lives in `alignment.json`; both legacy matrix fields (`session.projectorCalibration`, `scene.projectorCalibration`) are boot-time migration sources only — read once, never updated (`save_session` carries `session.json`'s copy through unchanged; `scene.json`'s is never written). |
| D13 | `scene.json` is canonical on disk and on the wire. No TS DSL on any critical path. |
| D14 | Python stays Python (offline segmentation, content generation via `wzrd_mcp`). |
| D15 | Effects are user-authored WGSL (inline or `effects/<name>/`), naga-validated, swap-on-success hot-reload. Built-ins are reference implementations, not a ceiling. |
| P4 | The Tauri shell hosts the engine **in-process** (Core on a render thread; §1b): Tauri commands call `rpc::dispatch` directly, the WS server on `127.0.0.1:9123` serves the identical §3.11 surface to external MCP / remote clients, and the headless `render-core` binary (winit-hosted) is unchanged. It replaced a subprocess split once crash containment and relaunch-with-restore measured ≪ 20 s. |

Additive blending (`One + One` into an `Rgba16Float` composite, premultiplied
RGBA out of every effect) is the pixel-level embodiment of the thesis and the
default; never change the default. A layer may opt out with `"blend"`
(`scene.rs::BlendMode`): `lighten` (max), `screen`, `multiply` (gates what is under
it; where it draws nothing, nothing changes), `alpha` (premultiplied over) or `luma`
(the same over, with α = the picture's luma: Resolume's "luma is alpha"). Each is a
fixed-function blend state (`gpu::effect_shader::blend_state`), so no shader reads
the composite. The modes that read alpha need it sane, and effects don't agree on
it (a clip's is its own alpha, opaque HAP = 1; many generators return
`max(r, g, b)`; some return 0 or data), so `fs_main` fixes it per layer through
`LayerParams.blend_alpha` (`BlendMode::alpha_code`): clamped to 0..1 for `alpha` and
`multiply` (a clip's gain above 1 would otherwise make `1 − α` negative and darken
what is under), replaced by luma for `luma`. The non-`add` pipelines are built lazily per effect
(`EffectPipeline::composite`, warmed at plan build; same module, so the OS shader
cache makes each ~0.5 ms). Only a layer's own pass blends: stages, master effects
and thumbnails always add into cleared targets. **Layers draw in scene (row) order**
(stages first, master effects last, a layer's own passes by region `z`); a
`canvas` layer is no longer forced last. Order only shows once a layer blends
another way, which is why the UI's `legKey` arms TAKE on a reorder only then.
Pinned by `compositor::tests::layer_blend_modes_combine_in_row_order`. Screen
assumes values ≤ 1: an HDR source above 1 subtracts.

### Module map

**`render-core/src/`**

| File | Owns |
|---|---|
| `lib.rs` | `Cli` + `run()` — shared entry for the binary and any embedder. |
| `main.rs` | CLI parse + **tee logger** (stderr + `log` telemetry channel via `telemetry::global_bus`). |
| `core.rs` | **Host-agnostic `Core`**: owns GPU context, pass plan, driver bus, OSC, effect registry, watcher, telemetry, WS server, session persistence (§5.3, incl. the SIGTERM snapshot), plus the policies every host must share: the §3.1 occlusion invariant and frame pacing. Init in two stages (`Core::new` pre-window, `init_gpu` once the host has a window); per frame the host calls `poll_inbound()` → `pace_frame()` → `redraw()` \| `render_offscreen_frame()` (both through `encode_leg`). `control_channel()` hands an embedding host the `RpcContext` + command sender: one dispatch path for every consumer. |
| `core/design_apply.rs` | §2.6 probe-gated design apply (every refusal goes through `refuse_design_apply`) and the background warm-up (`EffectWarm`, `step_warm`). |
| `core/legs.rs` | Promote / pull, `live.*`, the per-leg runtime verbs (`layer.clearMemory`, `clip.transport`, `transport.set`), the `deck` channel. |
| `core/gpu_frame.rs` | The frame guard (§2.14): a frame's GPU work under error scopes, normal vs isolating frames, per-part submits. |
| `core/preview.rs` | Native preview (§1b): `PreviewParams` (what a slot shows), the attach/resize/visible/params setters (the host owns §3.1 for the preview), leg demand, present, Studio file preview, JPEG capture, `preview.snapshot`. |
| `app.rs` | Thin `WinitHost` — window creation/fullscreen/display selection, winit event delegation into `Core`, exit decisions. The only winit-aware file besides `lib.rs`. |
| `gpu.rs` | wgpu device + output target (a window surface from any `SurfaceTarget`, no windowing-crate dependency, or the §2.10 bench's offscreen texture), mask atlas, per-leg composite targets (§2.6), pipeline cache, final pass (`encode_final`: live×design lerp by the promote mix → masters → Wall correction → §2.8 warp) and `WarpTarget` (the alignment LUT + its bake). **Shared wgpu builders** (`fullscreen_pipeline`, `clear_pass`, `texture_entry`/`sampler_entry`/`uniform_entry`, `uniform_buffer`): new GPU code uses them rather than hand-writing descriptors (`prepare.rs` and `simulate.rs` still hand-write some passes and pipelines). |
| `gpu/preview.rs` | `PreviewTarget` (second swapchain, attached at runtime, or the bench's offscreen stand-in): `fs_preview` (projector math + a preview-only photo group; a bind group per leg with the warp off, plus a **program** group on the real LUT), `fs_file` (Studio file preview), the surface photos + cached dark↔lit blend, `preview.snapshot`'s offscreen render, `Downscaler` (the JPEG thumbnail on the GPU). |
| `gpu/effect_shader.rs` | The WGSL composer (`compose_shader`, `#import` resolution and its error mapping), the one naga parse per body (`parse_effect` → `EffectSource`), effect pipelines. |
| `mips.rs` | Mip chains the engine renders (§2.4 "Blurred reads"): the shared halving pipeline, `MipChain` (a bake's, a memory's), `SoftImage`. |
| `gpu/tests.rs` | GPU-backed guards (skipped with no adapter): warp bake = CPU model, final pass + program preview sample through the warp, §2.8 flip/fit, naga validation of the output shaders (a WGSL typo fails on the desk, not at device creation), `skill_reference_blocks_compile`. |
| `alignment.rs` | §2.8 alignment layer: `AlignmentDoc` (the `alignment.json` schema), the corner homography + the Wendland C² warp solve, `AlignmentState` (solved doc + dirty stamps, shared with the render thread and the RPC surface), `TestPattern`, bake-uniform packing, the boot migration from the legacy calibration matrix. Talks to no GPU. |
| `perf.rs` | §2.9 always-on frame profiler: the fixed `Stage` enum, the `Perf` recorder (300-frame ring, spike capture, 2 Hz aggregate), its cross-thread `Shared` half in `RpcContext`, the process-global lock-free side probes (`ThreadCpu`, `ClipStats`, …), and PM2's `GpuPass` taxonomy + `gpu` aggregate. |
| `bench.rs` | §2.10 PM3 windowless bench host (`render-core --bench`): `BenchArgs`, the scenario format, scene staging, the timeline RPC worker + rate threads, OSC audio pin, telemetry subscribers, the report + machine info. |
| `still.rs` | §2.12 `render-core --still`: a scene's moments → JPEGs + `still.json`, its own windowless process. |
| `wall_model.rs`, `simulate.rs` | The wall model's dials + `<show>/wall_model.json`, and `correction_photo` (the blurred photo the Wall correction divides by); `render-core --simulate`: the wall model over frames from stdin, its own windowless process ([wall-model.md](wall-model.md)). |
| `overlay.rs` | §2.13 `overlay.set`: settings, patching, image decode, the rect (`final_pass.wgsl` `over_overlay` draws it). |
| `clip_sound.rs` | §2.16 clip sound: which clip on the wall is heard, its levelling, the mixer and the speaker thread. |
| `led_out.rs` | §2.15 the LED link: `LedLink` (state, `led.get` / `led.set`), `LedTap` (the two-pass colour tap + pooled readback), `extract` (picture → C-LED's 50 floats), the `led-out` sender and `led-resolve` threads. |
| `gpu_guard.rs` | GPU errors that must not take the wall down (§2.14): the uncaptured-error handler (`install`), scoped errors, device loss. |
| `gpu_timing.rs` | §2.9 PM2 `GpuTimer`: per-slot timestamp query sets, a 4-slot resolve/readback ring (resolved in the *next* frame's encoder, collected once `map_async` fired), sampling stride, pass-charging math (`collect_frame`). `MapFlag` is the non-blocking map flag it shares with `prepare.rs`'s tile timer. Tests: a real-device round trip and the `Rig` that `perf_overhead` drives. |
| `warm.rs` | Compiling off the render thread on a shadow device (`Precompiler`) + saved probe results (`VerdictStore`); §2.6 "Preparing effects". The warm-up state machine is `Core::step_warm`. |
| `probe.rs` | §5.6 shader pre-flight probe: `ProbeThresholds` (A/B atomics + the frame-budget limit, sidecar-persisted), `ProbeSession` (half-res interleaved probe frames on GPU timestamps or the wall clock, overhead-calibrated full-res prediction, pessimistic driver values, capped waits), three-band verdict + non-blocking JPEG thumbnail. |
| `memory.rs` | A layer's memory (§2.4 "Memory"): the `Rgba16Float` ping-pong pair (`texture_pair` / `clear_pair`), and the rect math (layer box → texture at a scale, region box → update scissor); also a layer's slots (`Slots`, §2.4 "Slots"). `color_pass` is a one-target stored render-pass helper (`gpu.rs::clear_pass` is the other). Who owns, carries and clears them is `PassPlan`'s. |
| `prepare.rs` | Bakes (§2.4 "Bakes"): the engine-wide cache of `fn prepare` results (`Bakes`, weak refs keyed by `BakeKey`), one GPU-timed tile per frame, the mip chain, and the purity check on naga's call graph (`impurities`). |
| `compositor/mod.rs` | `PassPlan`, scene → ordered layer passes: the types, per-frame `tick` (driver eval → uniforms, §5.2 pick re-rolls), `PlanUniforms` (the one uniform buffer and the stage/canvas/atlas bind-group branch; `prepare.rs` also calls `gpu::white_mask_bind_group` directly), the layer flags (`@opacity`/`@mute`/`@solo`/`@bypass`, plus `RETIRED_LAYER_PINS`), `driver_rows()`, and the stable hashes (`fnv1a`/`seed01`/`pick_choice`) behind region_seed + pick determinism. |
| `compositor/build.rs` | Scene → passes, `ensure_pipeline`. |
| `compositor/images.rs` | C5 image inputs (`layer_image`), playheads, uploads, `clip.energy` follows, `clip_transport`, `drawn_feeds`. |
| `compositor/fades.rs` | Clip fades, retiring layers, the feed swap (`take_over`). |
| `compositor/shader_memory.rs` | Integrated dials (`Integrator`), memory, slots, bakes, TAKE seeding, readbacks. |
| `compositor/encode.rs` | Stages (`encode_stages`, §2.1), ticks, updates, `encode_composite`, the master effects (`encode_picture` → `encode_post`, §2.1 `post`), thumbnail. |
| `compositor/placement.rs` | Scissors, canvas / merged surface, image fit. |
| `clip_envelope.rs` | `clip.energy`'s per-file brightness + warmth curves, scanned once off-thread from the BC blocks' endpoint colours (0.3 s for 600 frames at 1080p), cached per process, normalized to the clip's own 97th-percentile peak. Read as a lookup at the source layer's playhead inside `PassPlan::tick` (playheads are per plan), so it can't drift from the layer it follows and keeps moving while that layer is muted; no curve yet or nothing on the target reads 0. Trap: a full-clip loop's playhead keeps counting past the clip's end, so anything reading it must wrap. |
| `drivers.rs` | Driver bus: `const`, `clock.*`, `audio.band/onset/feature`, `ui.slider`, `clip.energy`; `SliderBank` (knob values); `Masters` (§5.4 operator globals, atomics written inline); `ClipFade` (clip fades and the default promote fade, one clamp `FadeSeconds`, 0–30 s; the separate `Crossfade` master merged into it 2026-11-20); `WallCorrection` (the Wall correction master, 0–1, [wall-model.md](wall-model.md)); `RateGate` (native preview rate, §2.5); `ParamOverrides` (§5.5); `Transport` (BPM clock: integrates `time += dt·speed` so the speed master bends time instead of jumping it); `PickRate` (§5.2 pick cadence). |
| `session.rs` | §5.3 session sidecar: `SessionFile` load/save, `session_path` (`session.json` next to the scene), the shared dirty stamp the debounced write keys off. `write_atomic` is the shared temp+rename writer (session, design autosave, agent mirror, effect thumbnail). |
| `effects.rs` | Effect registry: built-ins (`tint`, `hueCycle`, `flash`, `wobble`, `videoClip`), project-local + inline WGSL, mtime-based rescan; the `image` input slot + the C5 `ImageParam` parse (§2.4). |
| `dxv.rs` | DXV3 DXT1 frame → raw BC1 blocks (no new crates). A port of FFmpeg's `dxv.c`, so this one file stays LGPL 2.1+ with its attribution: if WZRD ever goes closed-source, rewrite this file alone against its tests. Layout rule and traps: §2.4. |
| `video.rs` | Image inputs (§2.4): `ImageSource` = a still (PNG/JPEG → `Rgba8UnormSrgb`), a chain stage's output (§2.1) or a clip stream — MOV sample-table reader, HAP frame decode (snappy / raw / chunked), `decode_frame` routing HAP / DXV, per-stream decode thread + 4-slot `MAP_WRITE` staging ring, stateless playhead. `read_frame` + `check_decoded` are the frame path for open, the decode thread and tests; `clip_envelope.rs` reads frames itself (`read_at` + `decode_frame`), so a change to frame reading goes there too. **Nothing is allocated from an unchecked file field** (a failed allocation aborts the process, past any thread guard; agents drop half-written clips into decks): every table count is bounded by its box, a uniform `stsz` by the file, samples must lie inside the file and fit `max_sample_bytes` (2 B/px + 1 MB), clips cap at 16384 px, `moov` at 256 MB, and a snappy length above the frame's blocks is refused before `resize` — all errors (crafted-file tests: `video::tests::a_*`). Fixtures + decode tests: `render-core/tests/fixtures/*.mov`. |
| `scene.rs` | `scene.json` parser + selector resolution. |
| `feeds.rs` | Feeds (§2.11): named pictures rendered outside either leg, `feed.cue` / `feed.go` / `feed.get`, the `feeds` channel. The target table is on `GpuContext` (`feed_target`); the swap is `PassPlan::take_over`. |
| `surface.rs` | Surface reads (§2.4 "Surface reads"): the wall bundle and the other per-process surface textures every layer binds, their bake and mips. |
| `feather.rs` | Edge fade (§2.2): atlas slice layout, the fade ramp, the background bake; `closed_depth` (seam closing) also feeds `surface.rs`'s region distance. |
| `pack.rs` | Pack loader; per-slice uv geometry (`RegionGeom`) from the manifest or the mask bytes (§5.2); §2.2 identity sidecar (`IdentityFile` lenient load/merge, strict `apply_identity_delta`, atomic `save_identity`). |
| `osc.rs` | UDP OSC sink for `/audio/lmh` + `/audio/onset/*` → lock-free `AudioFeatures` atomics, plus the table of every feature heard on the wire (`audio.feature`, `audio_features`, §2.1). `OscListener` drop stops + joins the thread, so the port is free on return (an in-process re-root rebinds it, §1b). |
| `rpc.rs` | JSON-RPC dispatch: inline read-only + live-tuning methods (`param.set`, `master.set`, …) + queued `EngineCommand`s for mutations, in an envelope `{cmd, queued_at}` so the render thread can time `rpc.queue`. A queued method is `params`/`params_or_default` + `queue(…)`, legs parse through `parse_leg`, so error shapes live in one place. Also `wgsl.validate` (user-source line remapping), §2.7 `Actor` (per-connection identity), `PackInfoCell` (swappable `pack.info`). |
| `ws.rs` | tungstenite server, thread-per-connection, telemetry fan-out. `ServerHandle` drop joins the accept loop and closes every connection — port free on return, clients reconnect to the next engine (§1b re-rooting). Connection sockets are non-blocking, so a message bigger than the kernel send buffer (the whole effect catalog, ~360 kB) comes back `WouldBlock` with the rest queued in tungstenite: every send goes through `send_queued`, which treats that as success, and the loop's flush drains it. Taking it for a failure closes the connection with nothing in the log (test `a_reply_larger_than_the_socket_buffer_arrives_whole`). |
| `telemetry.rs` | `Bus` (bounded per-subscriber channels + sticky replay + `subscriber_count`), `FpsAccumulator` (honest fps + percentiles), `PreviewSampler` (the `preview` channel + `preview.snapshot` readbacks: GPU downscale to a 320-px thumbnail, non-blocking map, JPEG-encoded on a `preview-encode` worker that drops frames when busy; demand-gated on a `preview` subscriber, so the render thread pays ≈ a memcpy), §2.7 `ChangeLog` (design rev + boot epoch + change ring), payload types. |
| `watch.rs` | notify-based watcher over the scene file + effects dir. |

**`wzrd-app/`** — `src-tauri/src/{lib,engine,rpc}.rs` (in-process TauriHost,
§1b: engine window + render thread + telemetry fan-in + native preview) and
`src/` (React + Zustand; `state/sceneCommit.ts` debounced commit path,
`state/actions.ts` every operator action, `WarpCanvas` + `state/alignment.ts`
(§2.8 — its own commit path, deliberately not `sceneCommit`) +
`state/warpMath.ts`). **The UI's structure, rules and traps are mapped in
[operator-ui.md](operator-ui.md)** (rooms, deck/masters/structure rules,
layer mixer, modulation, auto-pilot, browser bridge). §2.7 reverse-sync:
`App.tsx` handles the `changes` channel (non-`ui` actor → re-pull the
affected facet into the store only), and the TopBar's **ADOPT AGENT SCENE**
button (`sceneCommit.adoptAgentScene`) is the one path that persists
agent-authored scenes to `scene.json`.

---

## 2. Contracts (do not break)

### 2.1 `scene.json` (control contract)

```jsonc
{
  "version": 1,
  "pack": "../../test_results/layerpack/pack",   // resolved relative to the scene file
  "transport": { "bpm": 120 },                   // static tempo for clock.* phase — no live BPM tracking (dropped, §5.1)
  "layers": [
    {
      "id": "primary_flash",                     // stable — the hot-reload diff key
      "select": { "group": "leaves" },           // or { "region": ... } | { "all": true }; read aliases, kept forever: `id` of `region`, `tag` of `group`, and `layers` of this list's `layers` (`scene.rs::old_scene_keys_read_as_the_new_ones`); optional "pick" narrows to one member, "merge" makes the set one surface (below)
      "effect": "flash",                         // built-in | project-local name | { "inline": true, "wgsl": "...", "inputs": [...] }
      "blend": "add",                            // optional: add (default) | lighten | screen | multiply | alpha | luma (below)
      "params": {
        "envelope": { "driver": "audio.onset", "band": "low", "decay": 0.15 },
        "base":     { "driver": "ui.slider", "name": "flash_base", "default": 0.1 },
        "color":    "#ffffff"                    // hex string or [r,g,b(,a)] floats
      }
    }
  ]
}
```

`projectorCalibration` in scene.json is **dead** (§2.8, 2026-08-12):
alignment lives in `alignment.json`. A scene-level value is read once at
boot as a migration source, warned about, and ignored thereafter.

Drivers: `const(value)`, `clock.bars(n)`, `clock.beats(n)`, `clock.phase(rate)`,
`clock.time`, `audio.band(low|mid|high)`, `audio.onset(band, decay)`,
`audio.feature(addr, index?, decay?)`, `ui.slider(name, default)`, `clip.energy(target, feature)`. Any driver object may add **`"range": [from,
to]`** (2026-10-09): the param then sweeps `from → to` as the driver moves
0 → 1 (`ScalarValue::Mapped` in `drivers.rs`) — the modulation depth the
operator UI's MOD routing writes ("bright 0.3 → 1.5 on the kick"); without
it the raw driver value goes straight in. The probe treats a mapped param
pessimistically as `max(from, to)`.

**Audio features are learned from the wire.** `osc.rs` records every
`/audio/*` address except `/audio/meta` and anything over 8 values (a spectrum,
`/audio/fft`), and the sticky `audio_features` channel lists them, so a feature
added to the audio server is routable with no engine or UI change. Wire contract:
floats are a **level** (one per value, read by `index`); no args or one integer is
an **event**, read as a decaying envelope (`decay`). A level that leaves 0..1 (a
BPM, a frequency) is scaled by the range it has shown so far, because `range` assumes
a 0..1 driver. The cost of no manifest: an event isn't listed until it first
fires, which is why the UI always offers its six built-in sources. Pinned by
`osc::tests::features_are_learned_from_the_wire`.

**Where audio→wall latency lives** (a kick to light, measured 2026-11 at 60 Hz):
the MacBook's built-in mic reports ~31 ms of CoreAudio stream latency (its own
DSP; a USB interface on a line feed is ~2 ms, BlackHole 0); the audio server's
filter + attack smoother + onset detector take ~15 ms to `/audio/onset/low`
(~10 ms to half of an `/audio/lmh` rise); OSC → `AudioFeatures` is < 0.2 ms; the
tick samples the latest value ≤ 1 frame later (right after `acquire`, §4 #9);
the projector swapchain shows it one vsync after that (§4 #9); then the
projector's own input lag. The engine adds no smoothing (§7), so latency work
belongs to the input device, the audio server's taus, and the swapchain depth.

**Clock shapes — `"shape"` (2026-10-14).** The three periodic clocks
(`clock.bars`/`clock.beats`/`clock.phase`) take an optional `"shape"`
applied to their 0..1 cycle before `range` mapping (`drivers::Shape`):
`saw` (0→1 then jump; **the default** — no `shape` = pre-2026-10-14
behaviour, telemetry label unchanged), `ramp_down`, `pingpong` (triangle
0→1→0), `sine` (`0.5−0.5·cos 2πx`, 0→1→0 eased — the smoothest),
`square` (1 for the first half-cycle), `random` (a new random target per
cycle, smoothstep-eased between them; optional integer `"seed"`, default
0). One cycle = the whole shape (a 4-bar `pingpong` goes up for 2 bars and
down for 2), and every shape starts at 0 = `range[0]` on the cycle line.
Shapes are a pure function of transport position (random = hash of cycle
index + seed), so both legs, a TAKE and a re-run trace the same curve —
the `PickRate::cycle` rule. All stay in [0,1], so the probe's
`max(from, to)` holds. `shape` on any other driver is a parse error
(invert audio by swapping the `range` ends); an unknown name is a parse
error listing the valid ones. Labels append the shape (`clock.bars(4)
pingpong`). **Pause — `"hold"` / `"offset"` (2026-11-20).** A clock may
also take `offset` (cycles added to its position, default 0) or `hold` (the
clock stands still at that cycle position; label gets ` paused`):
`drivers.rs::ClockAt`. The operator's pause writes `hold` = the position now,
play swaps it for `offset` = hold − now, so it continues from the same spot;
both stay pure functions of the transport. `transport_json` (the `transport`
channel and `transport.set`'s reply) carries each leg's `sec` beside `beats`
for this. The operator UI writes `pingpong` for new clock modulations
(`wzrd-app/src/components/ModEditor.tsx`). No `audio.rms`/`audio.fft` scene drivers in v1
(the server emits `/audio/fft` but the engine doesn't consume it; rms doesn't
exist). The server also streams `/audio/bpm`, which **never moves the clock**
(live BPM tracking dropped 2026-07-11, roadmap §5.1; it's only routable as a
level like any other feature): `transport.bpm` is a
static scene value, and live musical energy reaches scenes through
`audio.onset`/`audio.band`, not tempo — but the tempo itself is live-tunable
via `transport.set` (tap tempo, below). Duplicate/empty layer ids are load
errors.

**Clip layers — `image` params (gig plan C5, landed 2026-10-10).** An
effect input of type `image` takes an object, never a driver:

```jsonc
{ "id": "clip_fabric_left", "select": { "region": "fabric_left" },
  "effect": "videoClip",                       // or any effect declaring an `image` input
  "params": { "image": { "clip": "generated/tf_0412.mov",  // relative to the scene dir
                         "placement": "region",            // "region" (default) | "bounds" | "canvas"
                         "fit": "contain",                 // "contain" (default) | "fill" | "mirror" | "stretch" | "original"
                         "rotate": 0,                      // 0 | 90 | -90 | 180, degrees clockwise, before the fit
                         "rate": 1.0,                      // playhead rate; negative = reverse
                         "beats": 16,                      // beat sync: one pass lasts this many beats, `rate` gives only the direction
                         "loop": "loop", "in": 0.0, "out": 1.0,   // "loop" | "bounce" | "seamless"; trim, fractions of the clip
                         "seam": 2.0,                      // "seamless" only: seconds the end cross-fades into the start
                         "restart": false,                 // a newly bound clip starts at its in point
                         "zoom": 1.0, "pan": [0, 0], "flip_h": false, "flip_v": false,
                         "mirror_blend": 0.0 },            // under "mirror": copies' overlap, 0..0.4 of the clip width
              "gain": 1.0 } }
```

- **`fit: "mirror"`** is `fill` for a clip of the wrong shape: when the box and
  the clip differ in aspect by more than √2 (a 9:16 clip on a 16:9 box), the
  clip shows twice, mirrored about the box's centre line, and the pair covers
  the box; closer than that it is a plain `fill` (below √2, one copy cuts less).
  The rect the pass carries is one copy; the shader mirror-repeats past it, so a
  zoom below 1 keeps tiling instead of going dark. `rotate` turns the picture
  before the fit; `"rotate_auto": true` (the app's show-wide default writes it)
  makes a quarter turn apply only when clip and box have opposite orientations.
  **`mirror_blend`** replaces the hard centre seam with a cross-fade: the two
  copies overlap by `blend` of the image there, so the pair narrows to `2 − blend`
  images (the cover zooms in; the √2 threshold becomes √(2 − blend)) and the rect
  is one whole copy. Within `blend / 2`
  of the seam a pixel mixes linearly with its reflection across it: both copies
  read the same strip, so the seam is continuous, and the weights sum to one in
  linear light (no brightness dip). Only the centre seam blends: past the pair's
  outer edges it mirrors hard, so the frame's edges stay the clip's own (an
  endless blended tiling smeared them). Only band pixels pay the second tap. The
  blend rides in the fractional part of `image_meta.x` (`u32()` drops it).
  All of it rides in `image_meta.x` beside the bound flag (`gpu.rs::ImageRect`,
  `IMAGE_*` bits, read in `effect_prelude.wgsl::_clip_tap`): no uniform grew.
  Geometry pinned by `mirror_and_rotate_fill_a_box_of_the_other_orientation`.
- **`{ "feed": "<name>" }`** in place of all of this reads a feed's picture
  (§2.11). It stands alone: no `clip`, no placement. A separate key on purpose,
  because `fork.rs` and `relink.rs` rewrite every `clip` as a file path.
- `clip` is a HAP `.mov` (Hap1 / Hap5 / HapY; dimensions multiples of 4), a
  DXV3 DXT1 `.mov` (fourcc `DXD3`, any size) or a `.png`/`.jpg` still. Unknown
  keys / bad placement are load errors.
- **DXV layout, one rule with no probing:** a frame stores a texture of
  `ceil16(w) × ceil16(h)`, whatever it shows (every first and last frame of
  1,003 Resolume files, and FFmpeg ≥ 8.0's encoder), and doesn't state its
  size. The GPU texture is its top-left `ceil4(w) × ceil4(h)`, so `Layout`
  carries a source stride and row count apart from the texture's, and the
  `≤ 3 px` remainder (1186 shown as 1188) is the error HAP padding already
  accepts. `slot_copies` keeps HAP's single whole-frame copy; a 1080p DXV has
  rows at the copy pitch but 272 stored rows for a 270-row slot, so sharing
  that path would overrun the slot and freeze the clip on its decode thread
  (`staging_crops_a_dxv_and_leaves_a_hap_whole`). A frame may be raw (a header
  flag, per frame). `DXT5`, `YCG6`, `YG10`, old headers and ffmpeg ≤ 7.x's
  layout fail by name; import converts the first four.
- **Trap: ffmpeg ≤ 8.1's decoder shears DXV with no error** on the widths that aren't
  a multiple of 16 (`coded_width` rounded to 4): it's not a valid reference.
  Compare decodes and build fixtures only with ≥ 9.0.
- **Placement:** `"region"` targets each resolved region's `source_box`
  (§2.2; `bbox` fallback), `"bounds"` its tight `bbox` (a merged group: the
  union), `"canvas"` the whole frame. One layer over N regions opens the clip
  once and places it in each region's own box.
- **Fit:** the default is **uniform, centred, "contain"**, transparent outside
  (gig plan D8: a model's native-aspect render is close to, not exactly, its
  box; contain is the inverse of the model's cover-crop, so it lines up with the
  wall). `region` + `contain` is for renders made for this surface;
  `bounds` + `fill` is what the decks give any other footage, since padding to a
  native aspect would waste it. Fit, zoom, pan and flips are all
  `compositor::image_box`: a rect computed at plan build, with no shader or
  per-frame cost. A flip is an inverted rect, which `sample_image` handles because
  `with_image` keeps its scale signed. Along a mirror's axis it can't be: the pair is
  symmetric, so inverting it looks the same (Flip ↔ went dead that way, 2026-11-21).
  There the rect stays and an `IMAGE_READ_FLIP_X/Y` mode bit reads the clip backwards
  inside each copy (flip, then mirror: the clip's flipped edge meets the seam).
- **Playhead:** `(leg transport seconds × rate + offset) rem_euclid
  duration` — the speed master bends it, promote's clock copy keeps it
  continuous across TAKE, and the stream itself moves into live with the
  plan (it never reopens at TAKE). `offset` is 0 for a newly bound clip
  (stateless) and only moves when a rebuild changes `rate` or the window
  (trim, loop mode, seamless fade: `ClipWindow::raw_continuing` keeps the
  shown clip time), so a rate slider bends playback and a window dial never
  jumps it (`rebuilds_carry_clips_without_reopening_or_jumping`).
  `video::ClipWindow` (trim + bounce) maps that raw playhead into the clip;
  a full-clip loop passes it through untouched. Frame arithmetic (staleness,
  prefetch, the ready ring) wraps inside the window, so a trimmed loop's seam
  behaves like a clip's end. Measure against the whole clip instead and every
  seam reads as stale, which unbinds the clip and blinks it transparent
  (`a_window_seam_does_not_read_as_stale`). A trim or fit edit keeps the stream.
- **Beat sync** (`"beats": N`): the playhead runs on the leg's beats instead of
  its seconds (`images.rs::ClipClock`), so the clip follows a tap or a typed BPM and
  the speed master isn't needed for tempo. **Viewers must never see the matching**
  (Xander): nothing jumps, waits or holds a frame. Two eases do that, both a
  `drivers.rs::Glide` (starts at the speed of now, at least 8 beats long, catching up
  costs at most 10 % speed): the `Transport` eases the beats themselves to a new tempo
  or tapped beat, over the clip-fade time if that is longer, so `clock.beats` drivers
  and shaders glide along; and a clip that is off the grid by itself (fired, sought,
  resumed, sync switched on) starts exactly where asked and eases onto the nearest beat
  (`LayerImage::play_from`). Only whole beats may jump (`resync` renumbering the bar);
  a synced clip rides over those (`ride_over`). The speed master still scales the
  beats, so off 1× a tapped 120 doesn't run at 120. **Not blended:** frames still hold
  whole refreshes, so a 24 fps clip at an odd tempo is uneven; make beat clips at 60 fps
  where it shows. Pinned by `a_beat_synced_clip_eases_onto_the_beat_and_never_jumps`
  and `a_tap_a_tempo_and_a_downbeat_ease_the_beats_and_never_jump`.
- **Seamless loop** (`"loop": "seamless"`, `ClipWindow::seam`): a clip made
  without a loop in mind loops with no jump, live, at no disk cost. The playhead
  plays `[in + seam, out)`; over its last `seam` seconds a **second stream on the
  same file** (`video.rs` `SourceKind::Clip`'s `seam`, opened with the clip or by
  `ensure_seam` when a carried clip turns seamless, kept until the clip leaves)
  plays `[in, in + seam)`, reaching the in point's successor exactly at the wrap.
  `sample_image` mixes the two in linear light (`_clip_to` / `_clip_from`,
  bindings 7 / 16, weights in `LayerParams.seam`, the old padding, so the struct
  stays 512 bytes), with an eased weight that is exactly one picture at both ends
  (the baked version this replaced found a linear weight left a visible seam).
  Cost: between fades the second stream holds its first frame, prefetched along
  a window that wraps back to the in point (`ClipWindow::head_frames`), and the
  shader branches on a uniform 0, so nothing extra runs; during a fade, one
  extra decode, upload and tap per clip. `seamless-4` (four clips blending every
  frame) measures about the same GPU time as seven plain clips. **Why live, not
  baked:** the old Seamless re-encoded a `_seamless.mov` per clip (minutes, disk,
  a fixed 1 s fade, no trim); old baked files still play. **Trap:** a clip binds
  mid-fade only once both frames are up (`LayerImage::shows`), else it would pop
  into the blend; once bound, a late seam frame only holds the weight at 0.
  Pinned by `a_seamless_loop_blends_its_end_into_its_start` (GPU, end to end) and
  `a_window_trims_and_bounces_the_playhead` (the window math, seek inverse).
  The operator's pause / scrub (`clip.transport`, §3) sits on top: a paused
  clip's raw playhead is frozen instead of computed from the clock.
  `restart` only sets the offset of a clip that has no predecessor, so a rebuild
  or TAKE never restarts it. On the design leg the wall's plan is the **phase
  source** (`BuildExtras::phase`): a clip new to design that live already plays
  (same layer + file) starts at live's position, not its in point. A fire's draft
  copy lands ≥150 ms after the wall's (`sceneCommit.ts` debounce); without this
  it trailed the wall and the next TAKE stepped the wall back
  (`compositor::tests::a_fires_draft_copy_runs_in_phase_with_the_wall`). Live
  never takes design's phase, so a fire still restarts.
- **Clip continuity (2026-10-12) — no edit restarts a playing clip.**
  Every plan build says what it inherits (`compositor::Carry`):
  `Replace(old)` for a same-leg rebuild (any design `scene.load`, effect
  save/upsert, `identity.setGroups`, headless hot-reload) hands the very
  stream on for each (layer id, resolved file) the old plan played, or the
  same file one step along the same layer's chain (`RunLayer::chain`: an FX
  added or removed in front of a clip moves it between the layer and a stage)
  — no reopen, no texture swap, no black frame. A carried clip that was bound
  stays bound: a frame the decoder still owes after a window change holds the
  old one (`LayerImage::seeking`, as a scrub), never blinks the layer dark; `Mirror(other leg)` (pull,
  design's rebuild after promote) opens own streams (never shared across
  legs) at the other leg's playhead; `Fresh` only at boot. Streams are
  `Arc<Mutex<ImageSource>>`, shared only between a plan and the one
  replacing it (dropped right after the swap). A new `Carry` call site
  must pick the right variant — `Fresh` on a rebuild reintroduces the
  flicker.
- **A clip that fails to open is a warning, not a load error:** missing
  file, unsupported codec, no BC on this GPU → that layer draws nothing, the plan
  still swaps in, and the reply carries `warnings: [...]` (also the
  `hot_reload` message, which stays `ok: true`).

**`pick` selectors (§5.2, landed 2026-07-11).** Any selector may add
`"pick": { "mode": "random_each" | "random_static", "rate": { "driver":
"clock.bars", "n": 4 } }`. The layer still resolves (and builds passes
for) the full member set, but only one member draws: `random_each` re-picks
each time the rate clock wraps; `random_static` picks once at scene load. A
re-pick is an `active`-flag flip on the pass plan — zero rebuild, zero GPU
work. Rate drivers are restricted to `clock.bars`/`clock.beats`/
`clock.phase`, and the choice is a pure hash of (layer id, cycle count) —
no RNG state — so runs are deterministic and the §2.6 design leg
picks the same region its promote will. Strictness: `random_each` without
`rate`, `random_static` with `rate`, and selectors setting more or fewer
than one of `all`/`id`/`group` are all load errors.

**`canvas` selector (2026-11-03).** `{ "canvas": true }` is the whole frame with no region mask: one pass, unscissored, through the chain stage's 1×1 white mask (`gpu::white_mask_bind_group`), identity = the full frame (`compositor::canvas_surface`), `z = i32::MAX`, skipped by feather bakes. It resolves to a stand-in member (slice 0, so pass counts and probes need no special case; none with zero regions) and stands alone: with `all`/`region`/`group`/`pick`/`merge` it's a load error. The target string for it is `_canvas` (`deck_target`); in the app a layer on it is a deck row like any other ("Full frame"), for calibration content like the alignment clip. Pinned by `a_canvas_layer_lights_the_whole_frame`.

**`merge` selectors.** `"merge": true` (with `group` or `all`) makes the
layer one surface, so a shader or clip spans the members instead of
restarting in each. Still one pass per member, so the pass count and cost are
unchanged and each member keeps its own mask, scissor and `z`; only what the
passes read is shared (`compositor::merged_surface`): union `bbox_uv`,
mask-weighted `centroid_uv`, `region_seed` of the sorted ids, index 0 of 1, and
the group box as the `placement: "region"` target. A no-op on one member;
`merge` + `pick` and `merge` + `id` are load errors. Membership is a plan-build
input, so editing a group moves its box: clips already rendered for it no
longer line up (accepted, re-render). Pinned by
`a_merged_clip_shows_one_image_across_the_union` (bit-identical to the clip on
the whole canvas when the box is the canvas).

**`stages`: what a layer's effect reads (§5.15's first slice).** A layer may carry
`"stages": [{ "id", "effect", "params" }, …]`. Each stage renders offscreen and its
output is the next one's `image`, ending in the layer's own `effect`, which is the last
stage and the only one that lights the wall; a scene `image` on a fed effect is ignored.
A stage is an effect, so a generator is the usual first one. Why this shape and how it
runs:

- **The layer's `effect` + `params` stay top level**, not `effect: [...]` as the roadmap
  first sketched: every reader (UI, MCP, probe, TAKE diff) keeps seeing a normal layer,
  no scene migrates, and an old engine just ignores the field (and draws the effect dark).
- **Stage ids share the layer id space**, unique across the scene
  (`stage_ids_are_unique_across_layers_and_stages`), and each stage's passes use its id
  as their layer id: `param.set`, `live.setParam`, pins, the session sidecar and `drivers`
  telemetry all work unchanged, and a generator's pins stay with its slot (`gen_<id>`)
  whether it plays as a layer or a stage.
- **One pass, one surface:** a stage renders once per plan into a canvas-sized
  `Rgba16Float` texture (`ImageSource::stage_output`, `ImageEncoding::Premultiplied`), over
  the layer's whole box (merged identity, scissored to `box_scissor`), with a white
  one-slice mask bound instead of the atlas, so masks cut only once, at the last effect.
  So "each" and "random" don't reach a stage: every member reads one source.
  Pinned by `a_stage_feeds_the_layers_effect`.
- **Runs on demand:** `tick` walks stages last to first and a stage runs only if its
  reader draws, so a muted or picked-out layer costs nothing upstream. Stage passes sort
  first in `layer_passes` (`z = i32::MIN`) and `encode_stages` runs after uploads, before
  the composite; `draw_passes` never admits them. GPU pass `stages`, bench `stage-source`.
  `encode_stages` also runs the memory updates (§2.4 "Memory"): a stage's just before its
  own pass, every layer's after the last stage, all before the composite.
- **Output handed on through `Carry::Replace`** like a clip stream, so a scene edit
  allocates nothing (`stages_run_only_for_a_reader_and_through_a_fade`).
- **Fades:** a stage that stays fades its own `image` changing (the clip a chain's
  first effect reads: a deck click or auto-play step on a row with FX), inside its
  `sample_image` like a layer. A stage coming or going has no fade of its own: its
  output is an image path (`stage:<id>`), so changing source is an ordinary clip fade
  on the reader. The outgoing stage keeps moving for the fade on a `stages_only`
  `RetiringLayers` plan, which draws nothing into the composite and holds only the
  old chain up to the last stage that left: never a stage the new chain still runs
  after it, which would draw into the same output and memory (and, at `@bypass` 1,
  hand the old generator past its own output, freezing the fade). A stage's output
  carries by its id alone (`stage:<id>`, whoever reads it), so a stage added or a
  chain reordered retires nothing. A stage in the middle
  of a chain changing its effect cuts. A layer that loses stages **and** changes its own
  effect (the FX stack's last effect removed: the stage before it now runs under the
  layer's id) can't fade at its input, since its new effect may be the stage that left;
  it fades like a layer whose regions moved, the whole old version out and the new one in.
  Every plan `begin_clip_fades` retires plays out under a **copy of the leg's pins at the
  edit** (taken before the load's own pins land): the app moves an effect's pins to its
  new id and clears the old one, so under the live table a stage at 40 % played out at
  full (`removing_the_last_effect_keeps_the_one_before_it_at_its_strength`).

- **`@bypass`: one effect out of a chain, no rebuild.** A reserved override, the dry
  amount 0..1 (the UI's strength slider writes 1 − strength; old 0/1 pins mean the same
  as before), on a stage's id, or the layer's for its own effect. At 1, `fs_main` returns
  `sample_image(uv) * mask` instead of calling `effect()` (a uniform branch on `LayerParams.bypass`), so the pass hands on what it reads: the stage
  before it, or the layer's clip. Its memory and slots wait like a mute. Like every pin
  it is per leg and copied by TAKE/PULL; feeds accept it on a layer or stage.
  **At 1 the effect costs no GPU pass of its own** (measured: a chain or master chain
  with an effect at strength 0 reads the same GPU total as without it). Bind groups are
  fixed, so the *write* side moves: a stage at 1 that reads another stage is skipped and
  the stage before it renders into the picture the skipped one's reader reads
  (`LayerPass::stage_out`, set in `tick`); a master effect at 1 is skipped and each
  running one renders into the picture the next running one reads, the composite into
  the first's (`encode.rs::post_running`). So a skipped effect's own output texture is
  stale: nothing may read it outside that chain. Textures and memory stay allocated, so
  riding the fader up from 0 is instant. Two passes remain by design: the layer's own
  effect at 1 is the layer's draw (the uniform branch, one sample), and the chain's
  **first** stage at 1 still runs, because its pass is what places the clip in the
  layer's box (≈ 0.1 ms on a whole-wall layer). Rejected for that last case: rebinding
  the reader to the clip (a second set of bind groups per reader, plus the stage's
  placement, encoding and clip fade moved onto it). A fading stage is never skipped. Pinned by
  `a_bypassed_stage_hands_its_input_on`; bench `stage-bypass` (toggled at 4 Hz). Between
  0 and 1 the effect runs and `fs_main` mixes `sample_image(uv) * mask` back in by the dry
  amount (one extra sample; memory runs as normal); a master effect's input is the
  composite. Pinned by the half-dry case in `master_effects_run_over_the_composite…`.

The operator's stack UI over this is the FX stack (operator-ui.md). `layerRef` stays
unbuilt: it would use this same texture path.

**`post`: the master effects.** `"post": [{ "id", "effect", "params" }, …]` at the top
level: filters over the leg's whole composite, first to last, each reading the previous
one's output as its `image`, before the final pass (so masters, warp and blackout still
sit on top). Built as stages are, with three differences:

- **Mask = the union of every region** (`gpu.rs::create_region_union`: the raw masks
  summed into a one-slice R8 array, bound by `post_bind_group`), so a glow or blur a
  master effect spreads is cut back to the surface: the dark stays dark. It is **white**
  when the scene has a `canvas` layer (calibration lights the whole frame on purpose). It
  only cuts effects that multiply by `mask`, as every library filter does; one that
  ignores it lights the gaps. No `"spill"` opt-out exists yet (the roadmap's idea): add it
  when an effect needs to light the gaps.
- **Where it renders:** with any master effect, the layers (and retiring ones) composite
  into a plan-owned `post:input` texture, each master effect renders the whole canvas into
  the next one's input, and the last into the leg's own composite view. So the final pass,
  preview and readback bind nothing new (`PassPlan::encode_picture`, `encode_post`). One
  at `@bypass` 1 has no pass (above), so the picture is the chain without it, its mask
  cut included. All bypassed (or one's pipeline gone): no post pass runs and the layers composite straight
  into the view, bit for bit the bare picture.
- **Always runs, no fader:** opacity 1, solo ignores it, and a pending bake bypasses it
  rather than darkening the wall. Post passes sort last in `layer_passes`; `draw_passes`,
  fades and the layers' own tick/update loops skip them (`encode_post` runs their ticks
  and updates just before each pass). A retiring plan never carries the post chain.
- Ids share the layer id space (parse refuses a clash), so `param.set`, `live.setParam`,
  `@bypass`, `drivers` and the probe (`layers_and_stages` yields them) work unchanged.

Cost: GPU pass `post`, bench `post-2`; +1 canvas `Rgba16Float` texture per master effect.
Pinned by `master_effects_run_over_the_composite_and_keep_the_gaps_dark`. Feeds' pieces
don't run `post`. The app writes `post` to both legs at once (operator-ui.md "Master effects").

**Timed/authored cues are external in v1 (v1 §3.7).** The driver bus is
signal-driven (reactive). Repeatable narrative timing — "at bar 128 start the
reveal" — leans on an external sequencer (Ableton/Bitwig/Reaper) firing
MIDI/OSC that the engine reacts to deterministically. An in-engine
cue/timeline editor is a Phase 6+ feature; because it's just another
`Driver<Event>` source, adding it later is not a re-plumb. External clock
sync (Link/MTC) is explicitly out of v1.

### 2.2 Pack (`pack.json` + `masks/` + `references/`)

Authored by `python -m wzrd.pack`. Region ids and group ids are
semantic and stable across re-segmentation; mask paths are not. Loader
refuses unknown major versions. Optional `surface_lit` (`surface_lit.png`, the
bright crop `surface` was darkened from, frame-for-frame with it) is preview
only; `pack.info` reports it as `has_surface_lit`.

**`source_box` (gig contract C4, landed 2026-10-10).** Optional per region:
`"source_box": [x0, y0, x1, y1]`, pack pixel space, max-exclusive like
`bbox` — the region's box **padded to a Nano Banana native aspect** by
`extract_color_regions`, i.e. the frame that region's clips are rendered for
(from its `region_surface_image` crop). `build_pack` copies it from the
`islands.json` next to the masks, through the same uncrop/scale mapping as
the mask. It **may extend past the canvas** (negative or > size): the
padding is real clip frame that falls off-surface, not an error. Absent →
region placement falls back to `bbox`; empty/inverted → warned, `bbox`
(lenient on purpose: never refuse a show over it). `pack.info` serves it
per region when present; how clips are placed in it: §2.1.

**Old packs load forever:** a manifest's `layers` reads as `regions` (`pack.rs::old_and_new_pack_keys_load_the_same_regions`).

**Groups are the only multi-region primitive.** An old pack's per-region `tags`
fold into groups at load (tag `x` = group `x`, unioned with a pack group of that
id), and `pack.info` has no `tags`. Each served group carries a `source_box`: the
union of its members' placement boxes (`source_box`, else `bbox`) padded to the
closest generator-native aspect (`pack::native_aspect_box`). **That rule is
implemented twice:** the hub's Python must agree, and both languages assert the
same vectors (`native_aspect_box_matches_the_shared_vectors`).

**Requirement this puts on the authoring tool (v1 §4.1):** stable ids are
only real if `wzrd.pack` can *re-import a new SAM2 segmentation onto an
existing pack's identity table* — overlap-match new blobs to existing ids,
surface splits/merges/new regions for human review — rather than emitting a
fresh pack each time. Without reconciliation, every re-shoot silently
invalidates every scene that targets the pack. Optional sidecar
`identity.json` can hold the map; the runtime contract stays "pack ids are
stable, period."

**Identity sidecar — engine slice landed (§5.13, 2026-07-22).**
`<pack_dir>/identity.json` (gitignored; written by the engine, and also by `build_pack`'s `_carry_groups` when it starts a new pack's file and by the app's autosave restore) holds human-authored
`groups` (group id → member region ids; same id as a pack group *replaces*
its membership; `[]` is a tombstone, because removing a group the manifest or
a folded tag declares would otherwise bring it back on reload, and empty groups
are never served) and `labels` (region id → human label, overrides the
manifest's). `pack.rs` merges it over the manifest at load — leniently
(stale ids after a re-shoot warn and drop, never refuse boot) — and
`pack.info` + selector resolution serve the merged view. Writes go through
the queued `identity.setGroups` RPC (strict: unknown region ids are
prescriptive errors), which persists atomically, refreshes the served
`pack.info` snapshot, and re-applies the design scene so group-targeting
layers re-resolve. This is what lets surface-language commands ("the
*trunk*") resolve for the §2.7 authoring MCP. The UI multi-select half of
§5.13 still trails.

**Edge fade (`crate::feather`).** `identity.json` also holds `edge_fade` (region
id → size) and `group_edge_fade` (group id → size), as a fraction of
`mean(width, height)` so a pack rebuilt at another size keeps its look; set
through the same RPC (same names; `null`/0 clears; a value above 1 is refused, it
can only be a caller still sending pixels) and served on `pack.info`. Older files'
pixel `feather` / `group_feather` convert at load and are dropped on the next
write (`pack::tests::pixel_fades_in_old_identity_files_become_fractions`). The
bake still works in pack pixels (`feather::fade_px`). Soft edges are
**baked into the mask atlas**, not computed in a shader, so every effect gets
them through `mask` / `sample_mask` at no per-frame cost and no shader changes.
Rules an edit must keep:
- **Inward only:** a baked slice never exceeds the raw mask, so no light lands
  outside the shape and `support_uv` scissors stay valid. `support_uv`,
  `mask_weights` and `coverage` stay measured from the raw masks. The canvas
  border counts as an edge (the projected image stops there).
- **Regions bake in place; a group fades its union**, so seams between members
  stay lit. A member can be in several groups and also lit alone, so a faded
  group gets one extra atlas slice per member, past `region_count` (grown on
  demand, capped at `MAX_REGIONS`; over the cap the group warns and uses its
  members' own fades). Group at 0 = each member's own fade. `LayerPass::slice`
  is the slice drawn from; `region_slice` is the region lit.
- **Not scene content, and not per leg:** like alignment, a landed bake reaches
  both legs at once. It patches running plans (`PassPlan::feather_landed`)
  rather than rebuilding them, because a live rebuild would also re-resolve group
  members, which must wait for TAKE. A fade-only write records no design rev.
- **Why a blurred distance ramp:** a plain distance ramp spikes at corners and
  shows every bump of a segmented edge. Real neighbouring masks also leave
  hairline cracks that a union would fade into dark blobs, so a group's union is
  closed first (`feather::closed_depth`). Pinned by `feather::tests` and
  `compositor::tests::edge_fades_reach_running_plans`.
- **Off the render thread:** decoding + distance transforms take tens of ms per
  slice, so edits bake on a worker (`spawn_bake`) that coalesces and lands in
  `poll_inbound`; only boot bakes inline, in `LoadedPack::load`.

### 2.3 JSON-RPC surface (WS `--ws-addr`, mirrored 1:1 as Tauri commands)

| Method | Kind | Notes |
|---|---|---|
| `pack.info` | inline | Pack snapshot (`regions`, `region_count`, groups, bbox, centroid, z; no old keys) with the §2.2 identity sidecar merged in. Refreshed by `identity.setGroups` (served through a swappable `PackInfoCell`). |
| `hello {actor}` | inline | §2.7 — declare this connection's actor (`ui` \| `agent` \| `system`), once per session, never per call. WS connections default `agent`; Tauri direct dispatch is `ui`. Returns `{epoch, rev}`. |
| `changes.list {since_rev?, epoch?}` | inline | §2.7 — change-ring backfill (`{epoch, rev, entries}`). Epoch mismatch or ring wrap → full ring + explicit `note`, never a silently-partial diff. |
| `identity.setGroups {groups?, labels?, edge_fade?, group_edge_fade?}` | queued | §2.2/§5.13 — per-key delta into the identity sidecar (`null` removes); strict unknown-id errors listing valid ids. Persists, refreshes `pack.info`, re-resolves design selectors. Reply carries the new `pack` + `{epoch, rev}`. |
| `scene.getState {leg?}` | inline | Last-good scene JSON. §5.6: `leg: "design"` (default — reads follow design) \| `"live"`. Reply carries `{epoch, rev}` so read-modify-write callers can CAS, plus `scene_dir` (what clip paths resolve against — the MCP lists `<scene_dir>/generated/*.mov` from it). |
| `scene.load {json, base_rev?}` | queued | Parse + plan rebuild **on the design leg** (§2.6); new pipelines are probe-gated, so the reply can carry a `probe` report. `base_rev` (§2.7): rejected with "design moved to rev N … re-read and retry" when the design rev moved since the caller's read. On error the previous design plan keeps rendering; live is never touched. A clip that fails to open doesn't fail the load: the reply adds `warnings` (§2.1). Headless single-leg: applies to live as before. |
| `live.load {json, pins?}` | queued | A wall edit (a fired clip, any edit aimed at the wall): rebuild the **live** plan from this scene now, no promote. Same carry as a design edit (kept clips don't blink), but a changed one fades over the clip-fade master where design cuts; the wall's tempo is kept. New clips open off the render thread: the wall plays on and the reply comes when the plan lands (a newer `live.load` supersedes a pending one; one that lands after a TAKE fade started is refused). Refused while a TAKE ramps, and with `needs_probe: …` when it needs a pipeline the cache hasn't cleared: it never compiles on the projector leg, so the caller probes the same edit on design first (`sceneCommit.ts::commitToWall`). A pending bar-quantized promote still lands design over it, which is why the app mirrors every wall edit onto the draft. `pins` (`[layer, param, value \| null]`) are wall overrides written in the same step as the plan swap, so an effect the edit adds can arrive bypassed with no frame at full strength; a superseded load hands its pins to the newer one. Two-leg only. No MCP verb. |
| `live.setParam {layer, param, value}` | queued | The modulation editor aimed at the wall: swap one scalar (a number or driver object) on the live plan in place (`PassPlan::set_scalar`), and in the live scene JSON so `scene.getState` and `pull` see it. No rebuild, so clips and frame time don't notice; the uniform slot is the same whatever drives it. Two-leg only. No MCP verb: the agent never touches live. |
| `promote {fade_ms?, quantize?}` | queued | §2.6 — crossfade projector live→design over `fade_ms` (default: the clip-fade master, ms), then live adopts design's plan (pointer swap). `quantize: "bar"` (default) starts the fade on the next bar boundary; `"now"` immediately. Sends design as it stood at the first press (§2.6: later design edits stay on design). Pending promote replaced by a newer one; **rejected while a fade is ramping**. |
| `pull` | queued | §2.6 — hard-copy live's scene back into design. Rejected mid-ramp; cancels a pending promote + any in-flight probe apply. |
| `preview.setSource {source}` | queued | §2.6 — `"live"` \| `"design"`: which composite the native preview blits (when the slot doesn't pin one). |
| `preview.seek {t, play?, rate?}` | queued | The Studio monitor's scrub bar: the open file's playhead to `t` seconds, held there (`play` false, the default) or playing on from it; `rate` (clamped 0.1–16) sets its play speed, kept until the file closes. A new `preview.file` starts playing from 0 at 1× again. Error with no file open. Reply `{t, playing, rate}`. |
| `preview.file {path \| null}` | queued | Studio monitor (§1b "Studio file preview"): open one clip `.mov` or PNG/JPEG still (absolute, or relative to the scene dir) for a slot whose params set `file`; `null` closes it. Never touches a leg. Reply `{path, kind: clip\|still, width, height, fps?, frames?, duration_s?, open_ms}`; a non-HAP / unreadable file is an error naming why. |
| `preview.snapshot {width?, wall?}` | queued | JPEG of **exactly what the native preview slot shows** (its `PreviewParams`: program view, photo blend, dim — or the file preview), rendered offscreen; default width = slot drawable capped at 1024. Reply `{encoding, width, height, data_b64, params, leg (`file` in Studio), file?, slot_px}`. Errors when no slot is visible. `wall: true` = the live leg whatever the slot shows or hides (`vj_look`); hold a `light` subscription meanwhile. The agent's way to verify the underlay — webview screenshots can't see it. |
| `probe.setThresholds {a_ms, b_ms, limit_ms?}` | inline | §2.6 cost bands, A < B < limit, ms of predicted full-res GPU time. No `limit_ms` (or the automatic one echoed back) keeps the limit automatic (two output frames). Sidecar-persisted (venue state). |
| `sound.clips {paths}` | inline | §2.16 — the clip files that may be heard on the wall; replaces the whole set. |
| `led.get` / `led.set` | inline | §2.15 the LED link: `{enabled, target}`; `led.set` takes either field, refuses a target that doesn't parse, re-arms a failed tap. |
| `probe.getThresholds` | inline | Current `{a_ms, b_ms, limit_ms, limit_auto}`. |
| `effect.upsert {name, wgsl, descriptor?}` | queued | Refuses a name outside `[A-Za-z0-9_-]` (1–64 chars), like every command that turns an effect id into a path (`effect.remove`, `effect.thumbnail`, the shell's `read_effect`: `rpc::check_effect_name`; the hub's `file_effects` / `add_to_deck` use its Python twin `wzrd_mcp/stills.py::is_effect_name`). §2.7 verdict-in-reply. **Nothing touches disk until all of this passes:** naga parse + validation (a type error such as `vec2 * vec4` is refused too, line-mapped), the definition the files would load as (`EffectRegistry::candidate`: a descriptor the loader would skip is refused here, not logged after the write), and every layer, stage or master on either leg that runs the effect still binding its dials on it (`Core::check_upsert_fits`: a dropped or renamed dial a layer passes is refused naming the layer and dial; retire a dial with `"widget": "hidden"` instead, since a deleted input makes every show that saved it fail). Then it writes `effects/<name>/`, rescans (the watcher echo of the self-write dedupes to nothing), and re-applies the design **only when a design layer runs the effect** — the reply then defers through the §2.6 probe and carries verdict + thumbnail + `{epoch, rev}`. Otherwise the draft is left alone (an agent iterating mid-set rebuilt the operator's whole draft on every save): `{ok, applied: false, note}`, plus `warnings` when the design runs it but other layers fail on their own, so a re-apply would be refused — their failure is a warning, never this upsert's error. Pinned by `core::tests::an_upsert_refuses_what_would_break_and_never_borrows_another_layers_error`. |
| `effect.remove {name}` | queued | Deletes `effects/<name>/` (name must be `[A-Za-z0-9_-]`). The registry **keeps the old definition resolvable until restart** (a scene still naming it keeps building, the live leg never goes dark) but drops it from the `effect.describe` catalog (`EffectRegistry::gone`, recomputed on every rescan from the folder names actually listed — not `Path::exists`, which a case-insensitive disk fools). |
| `effect.thumbnail {layer, effect?, width?}` | queued | The effect library's thumbnail (the layer's own effect, or `effect` when it names one of its chain stages): renders that **design** layer's passes alone (current params, last tick's uniforms) into a scratch composite (`PassPlan::render_layer_alone`), crops to the union of its scissors, JPEG (≤ 320 px default) → `effects/<effect>/preview.jpg` (tmp + rename; the watcher's echo is a no-op — mtimes cover only shader + descriptor). Raw light: no surface photo, masters or warp. Errors for an inline effect, a built-in, or a layer drawing nothing (muted / faded / picked out). One blocking readback on the render thread, like the probe thumbnail (`probe::read_jpeg`, shared). |
| `layer.snapshot {layer, width?, leg?, bypass?}` | queued | The same layer-alone render as `effect.thumbnail` (shared `Core::layer_jpeg`), from `leg` (default design; headless: the single leg), returned as `{jpeg_b64, width, height}` and written nowhere: the shell's `tile_thumbnail` files it as a deck tile's picture. `bypass` (ids of the layer's stages, or its own) leaves those effects and the layer's fader out of this one picture (`PassPlan::render_layer_raw`: their uniforms are patched, the named stages redrawn, then both put back and redrawn before the next frame, so neither leg ever shows it; pinned by `a_bypassed_stage_hands_its_input_on`). A clip shows its last decoded frame, so ask a leg that is rendering (an idle design leg reads black). A black picture (no channel over `BLACK_THUMB_MAX`, 8/255) is refused for both `layer.snapshot` and `effect.thumbnail`, so a retake on a clip's dark gap between shots keeps the old picture. |
| `effect.describe {name?}` | queued | §5.5 — input descriptors (type, default, `min`/`max`/`step`/`unit`/`widget`) + `bounds` (§2.4) + `memory` (the effect defines `fn update`, §2.4), `memory_shape` (steps + scale), `slots` (`fn tick`), `prepare` (`fn prepare`) + the descriptor's `description`, `brief` and `audio` (passed through, never read by the engine) for one effect, or the whole catalog (built-ins included) when `name` is omitted. |
| `wgsl.validate {source}` | inline | naga diagnostics remapped to user-source lines (drives Monaco squiggles). |
| `feed.cue {name, id, dir, layers}` | queued | §2.11. Compile new shaders and open clips off-thread, build the plan; `dir` is what relative clip paths resolve against. The reply waits for all that: `{ok, name, id, warnings, ms}`. A clip that won't open is a `warnings` entry; a bad selector, effect or shader is an error and the feed is untouched. A newer cue on the feed answers the older one with an error. |
| `feed.go {name, id, fade_s?, mode?, quantize?}` | queued | §2.11. Swap in the cued piece: `quantize` `"bar"` (default) or `"now"`, `fade_s` defaulting to the clip-fade master, `mode` a clip-fade mode by name (`alpha` \| `add` \| `luma` \| `black` \| `lighten` \| `screen` \| `multiply`, default the master's; unknown = error). `id: null` clears (KILL: `fade_s: 0, quantize: "now"`); `id` is required, leaving it out is an error, not a clear. `{ok, state: pending\|now\|playing}`, `playing` = that id already plays and isn't cued (a retry). A newer go replaces a waiting one. An id that isn't cued is an error. |
| `feed.get` | queued | Every feed, as the channel. |
| `telemetry.channels` | inline | The list of live channel names (`telemetry::ALL_CHANNELS`). |
| `perf.snapshot` | inline | §2.9 — the latest `perf` aggregate (same object as the channel). Errors when started with `--perf off` or before the first aggregate (~0.5 s). |
| `perf.ui_report {webview: {...}}` | inline | §2.9 frame-watch — the webview's 1 Hz frame stats (`wzrd-app/src/api/frameMonitor.ts`); stored with its arrival time and echoed by `perf.snapshot` as `ui.webview` (+ `age_ms`; `null` after 3 s). Loose check: `webview` must be an object of ≤ 32 keys / 4 KB, fields uninterpreted. Returns `{ok}`. |
| `perf.setTrigger {ms}` | inline | §2.9 — spike-capture threshold in ms of frame interval, (0, 10000]; default 2× budget = 33.3. Runtime-only. Returns `{ok, trigger_ms}`. |
| `param.set {name, value, leg?}` | **inline** | Writes the target leg's `SliderBank` (§2.6 — `leg` default `"design"`; the UI passes the room's leg); bound `ui.slider` params update next frame. **No rebuild, no disk write — this is the live knob path.** |
| `param.set {layer, param, value, leg?}` | **inline** | §5.5 override form — pins any *scalar* param on a layer (const or driver output alike) in the target leg's override table; `value: null` clears. Same zero-rebuild property; survives plan rebuilds as long as a scalar param with that name exists (the carry-forward rule). |
| `param.set {feed, layer, param, value}` | **inline** | §2.11. One layer inside the piece playing on a feed: a scalar (a stage's too, by its id), or `@opacity` / `@mute` on a layer (`@bypass` on a layer or stage). `value: null` clears. A retired pin (`@wall`) is accepted and ignored. No leg, no sidecar. An unknown feed, layer or dial, or a feed with nothing playing, is an error. |
| `param.list {leg?}` | inline | `{ sliders, overrides, leg }` — the target leg's knob values + override table (design default). |
| `layer.clearMemory {layer, leg?}` | queued | §2.4 "Memory": the layer's memory (and its stages') on one leg (`leg` omitted = live) goes to 0 the next frame it draws, `feedback_age()` restarts. Runtime only: no scene write, no rev. Errors when the layer keeps no memory there. The app's Clear button (operator-ui.md). No MCP verb. |
| `clip.transport {layer, leg?, pause?, seek?}` | queued | Pause / resume / seek the clip one layer plays on one leg (`leg` omitted = live), then report `{position_s, duration_s, fps, frames, rate, paused, in, out, bounce}`; no `pause`/`seek` = just read (the panel polls it at ~12 Hz while showing a clip). `pause` applies before `seek` (clip seconds, clamped into the trim). Runtime only, never in scene.json: `LayerImage::paused` freezes the raw playhead, and a rebuild or TAKE carries it with the position; binding another file drops it. A seek sets `LayerImage::seeking`, which keeps the old frame bound until the decoder lands, so a scrub never blinks the clip transparent. Errors when the layer plays no clip there (a still, a feed, missing). |
| `transport.set {bpm?, beat_ago_ms?, resync?, sync?, leg?}` | queued | Live tempo (20–400); `beat_ago_ms` (what TAP sends) puts the nearest beat that long ago; `resync` puts a bar line at "now" (nearest bar). All eased (Beat sync, §2.1): the reply's `bpm` is the one set, `beats` may still be on its way there; `sync` snaps the design clock onto live's. `leg` omitted = both legs. Not persisted — scene.json's `transport.bpm` stays the cold-boot truth (the UI writes the tapped tempo there too). |
| `master.set {name, value, leg?}` | **inline** | §5.4 — `brightness` \| `speed` \| `saturation` \| `audioListen`, per leg since §2.6 (design default); plus `clipFade` / `clipFadeMode` (engine-wide clip-fade master, also the default TAKE fade; `crossfade` is an alias of `clipFade`, seconds 0–30 / mode index 0 alpha, 1 add, 2 luma, 3 black = dip: out over the first 40 %, black 20 %, in over the last 40 %; §2.4) and `wallCorrection` (engine-wide, 0–1: [wall-model.md](wall-model.md) "The inverse") and `clipSound` (engine-wide, 0–1, 0 = off: §2.16) — `leg` ignored for those. Clamped, applied next frame, echoed on the sticky `masters` channel. Not reachable from scene.json by design. |
| `master.list` | inline | Both legs' masters: `{ live: {...}, design: {...} }`. |
| `session.save` | queued | §5.3 — write the session sidecar now (also happens debounced after master/knob changes and on SIGTERM/SIGINT/window close). |
| `overlay.set {on?, image?, x?, y?, size?, opacity?}` | queued | §2.13 — an image over everything in the final pass, replacing pixels. Partial; a refused call changes nothing. Runtime-only, engine-wide. No MCP verb. |
| `alignment.get` | inline | §2.8 — the full document plus `{output: [w,h], points_max, test_pattern}` and the solved `weights` (read-only derived state, so a client can draw the real field without re-solving; never persisted, ignored on input). |
| `alignment.set {enabled?, background?, corners?, points?, flip_h?, flip_v?, fit?, edge_fade?}` | **inline** | §2.8 partial merge, validated (exactly 4 corners; ≤64 points; finite coords; radius > 0; `fit` ∈ `stretch` \| `fit` \| `fill`; `edge_fade` 0–0.5). Rejects with a prescriptive message and the previous alignment keeps rendering. Two behaviours worth knowing: sending `corners` **alone** carries the extra handles with the content (the engine recomputes their dest positions), and a point with **no `anchor`** is anchored at the current field, so adding a handle doesn't move the image. No `base_rev` CAS — one human editor at a time, last-write-wins is right for a drag. |
| `alignment.reset` | inline | §2.8 — identity corners, no handles, black background. Leaves `enabled` and the output transform (`flip_h`/`flip_v`/`fit`/`edge_fade`) alone. |
| `alignment.setTestPattern {pattern}` | inline | §2.8 — `none` \| `grid` \| `border` \| `corners`, generated in **source** space so it warps with the content, or `white` / `black` (the whole raster, unwarped — show setup's lit and ambient photos). Runtime-only, never persisted. |
| `telemetry.subscribe {channels}` / `.unsubscribe` | per-conn | |

Telemetry channels (all emitted by the engine as of the 2026-07 pass):

| Channel | Rate | Payload |
|---|---|---|
| `preview` | ~15 fps | 320px JPEG of a composite, base64 — the **design** composite in two-leg mode (§2.6 blanket leg rule), live headless. **Demand-gated**: captured only while ≥1 subscriber listens. GPU-downscaled (smooth, not point-sampled), encoded off the render thread. Consumers: the browser build, remote operators, and in the app only a one-shot grab for a saved look's thumbnail (and the browser seat's picture). The shell subscribes only on webview demand (`telemetry_demand`), never by default. Every in-app room view uses the native underlay (§1b). |
| `fps` | 2 Hz | Honest throughput (frames/wall-second) + p50 frame time. |
| `frame_stats` | 2 Hz | p50/p95/p99 + mask-slice / pipeline / pass counts (counts follow the **design** plan in two-leg mode — §2.6). |
| `drivers` | 10 Hz | Per layer·param: name, source description, live value, affects-count, `overridden` (§5.5 — value then reports the override). Rows come from the **design** plan in two-leg mode. Built only while ≥1 subscriber listens. |
| `audio` | 30 Hz | L/M/H bands + onset envelopes + `bpm`, the tempo the audio server hears (0 = none). Built only while ≥1 subscriber listens. The app no longer subscribes (it shows no levels); kept for external clients. |
| `light` | per frame | `{level}`: the live picture's mean light × master brightness, linear 0–1, from the §2.15 tap. The tap runs for it without the LED link, only while ≥1 subscriber listens, and keeps the live leg rendering meanwhile. |
| `audio_features` | on change | `{features: [{addr, kind: level\|event, count}]}`: everything the audio server has broadcast this session (§2.1; sticky). The modulation picker's list. |
| `transport` | 30 Hz | `{live: {bpm, beats}, design: {bpm, beats}}` — musical position for the UI's beat lamps and the auto-pilot's bar boundaries. Not sticky; built only while ≥1 subscriber listens. |
| `audio_freshness` | 1 Hz + edges | fresh/stale/down (sticky). |
| `connectivity` | 1 Hz | osc / file_watcher / ws status cells (sticky). |
| `hot_reload` | on event | target, ok, elapsed, message, **`probe`** (§2.6 — `{compiled, predicted_p95_ms, band, thumbnail_b64, verdicts[]}` when a pre-flight probe ran; sticky), plus the §2.7 correlation stamp `{epoch, rev, actor}` (for push consumers — author verdicts arrive in the RPC reply, never via sticky replay). |
| `changes` | on design mutation | §2.7 — one `ChangeEntry` `{epoch, rev, ts_ms, actor, facet, summary}` per design mutation (sticky; ring depth 32, backfill via `changes.list`). Facet map is static in the emit sites: scene applies → `layers`, effect upserts/removes → `effects`, `identity.setGroups` → `regions`. The webview re-pulls the affected facet on any entry with `actor != "ui"`. |
| `log` | on event | Info+ engine log lines (via the tee logger). |
| `masters` | on `master.set`, promote/pull control copies + startup | §5.4/§2.6 — both legs plus the engine-wide fade masters: `{live: {brightness, speed, saturation, audioListen}, design: {...}, clipFade, clipFadeMode, wallCorrection, clipSound, clipSpeaker, clipSpeakerOpen}` (sticky; also emitted when the speaker comes or goes). |
| `deck` | on promote/pull/preview transitions + ~10 Hz while ramping | §2.6 snapshot `{promote: idle\|pending\|ramping, mix, fade_ms, quantize, preview_source, two_leg}` (sticky). |
| `perf` | 2 Hz | §2.9 — the frame-profiler aggregate (headroom, per-stage p50/p95/max, per-pass GPU p50/p95 (`gpu`, null when GPU timing is off/unsupported), threads, clips, latency, process, telemetry bytes/s). Not sticky. |
| `perf_spike` | on a frame over the trigger (≤ 1 per 2 s) | §2.9 — that frame ± 5 neighbours with per-stage ms and what ran in each (sticky). |
| `feeds` | on change | §2.11: `{<name>: {playing, cued, reading, layers, overrides}}` (sticky; `{}` until a feed exists). `playing`, `cued`: ids or null. `reading` = the **live** leg has a reader drawing it. `layers`, `overrides`: the playing piece's, empty when nothing plays. |
| `bakes` | on change (checked 2 Hz) | shader-memory P2: `{live: [..], design: [..]}`, each a layer whose bake was refused: `{layer, effect, ms, limit_ms, dark, why}` (`compositor::BakeRefusal`; `layer` is the engine id, a stage's for a fired generator; `dark` = nothing draws, else the pre-edit bake stays). Sticky. The desk's TOO HEAVY row tag and the hub's status header read it; without it a refused bake was a log line and a dark layer. `probe.getThresholds` carries the fixed limit as `bake_limit_ms`. |
| `alignment` | at boot, on every accepted mutation, on output resize | §2.8 — the whole document (incl. `flip_h`, `flip_v`, `fit`, `edge_fade`) plus `weights` and `{output, points_max, test_pattern, solve_ok}` (sticky, so the Align tab hydrates from `lastPayload` and an external camera script sees the UI's edits). |

### 2.4 Effect WGSL contract

User code implements `fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32>`
(premultiplied RGBA, additive) with access to `state.*` (time, beats, bar/beat
phase, bpm, audio bands/onsets, resolution), `f_param(N)` / `c_param(N)`
(32 scalar + 4 colour slots), and `sample_mask(uv)`. `fs_main` returns
`_layer_fade(effect(uv, mask)) × layer.opacity` (the operator's fader, §2.5): user
code never honours it. **There is no per-layer wall gate:** a per-layer `@wall` pin
(× `mix(1, wall_weight(uv), wall)` after `effect()`) was built and removed, because
the wall already returns light only where it can; an old `@wall` in a sidecar or a
feed write is dropped silently (`compositor::RETIRED_LAYER_PINS`, pinned by
`session::tests::retired_pins_load_and_drop` and the feeds knob test). The Wall
correction master (`wall-model.md`) is a different feature.
`wall_weight(uv)` stays a prelude helper for effects that *move* light onto the
stone: a soft material gate (coverage × smoothstep on the albedo's luma at one mip
level), not albedo itself, because the wall already multiplies the light by its
albedo. Its constants (`_WALL_*`) were tuned once on two real shows and are never per
effect; `_WALL_BLUR` is also the correction photo's blur (`wall_model::CORRECTION_BLUR`).
**Integrated dials:** a float input with `"integrate": true` or `{"clock":
"seconds" | "bars", "wrap": p}` also gets `i_param(N)` = ∫ value · d(clock),
accumulated in f64 per layer and dial on the CPU (`compositor::Integrator`)
from the final per-frame value (drivers + pins), every tick whether drawn or not,
sent modulo `wrap` (`LayerParams.params_i`). A rebuild (`Carry::Replace`) and
the other leg (`Carry::Mirror`: pull, the rebuild after TAKE) carry it for the
same layer + effect + dial; promote hands live the plan itself. Anything else
starts over: **at 0 in a running show** (a layer or generator stage that arrives,
or a change of effect on a layer), so firing a cycle-based generator (`snowfall`)
plays it from the top of its cycle, not mid-cycle; at the closed form value × clock
in a cold build (`Carry::Fresh`: boot, `--still`, `--bench`, `fx_still`), so
offscreen renders keep their moments. Pinned by
`integrated_dial_starts_over_on_a_new_layer_or_effect`. `bars` = transport beats ÷ 4,
so a tap or new tempo eases it and a downbeat resync moves it like
`bar_phase`. `i_param(<literal>)` on a dial without `integrate` is a load error
naming the dial (`effects.rs::check_i_params`). Pinned by
`integrated_dial_rides_smoothly_and_carries` and
`bars_integral_survives_a_bpm_change`. The probe leaves integrals at 0: it
prices cost, which the phase doesn't change. The engine composes
the catalog's `MAP_*` constants + `shaders/effect_prelude.wgsl` +
`shaders/wall_model.wgsl` + body + `shaders/effect_main.wgsl` + the modules the body
`#import`s (`gpu/effect_shader.rs::compose_shader`), plus each optional entry the body defines
(`fs_update`, `fs_tick`, `fs_prepare`, `fs_soften`), and naga-validates before pipeline creation;
a bad save never blanks the projector. **One parse per body** (`parse_effect`
→ `ParsedEffect`, held by `EffectSource` in `EffectKind::User`): validation, bounds
inference, entry detection, the `prepare` purity check and wgpu itself
(`ShaderSource::Naga`, wgpu feature `naga-ir`) all read it; `effect.upsert` hands its
validation parse to the registry (`EffectRegistry::prime`). The composed source is
~30 KB and naga's front end dominates an edit's cost, so a new analysis reads
`EffectSource::parsed()`, never `parse_str` again. `parse_effect` validates as well as parses
(`Capabilities::empty()`: the device's `Features::empty()` adds only the downlevel cube-array and
per-sample-shading capabilities, which no effect uses), so a body it passes is one wgpu accepts, and
its `ShaderRefusal::locate` is the one place a naga error becomes the author's line for
`wgsl.validate`, `effect.upsert` and `--still` alike. A folder whose descriptor fails to load is
skipped, and a scene naming it hears why (`EffectRegistry::load_errors`), not "unknown effect".
Don't memoize by content to win
`edit-churn`: it alternates two bodies, so a cache would hide the per-edit cost
(pinned by `an_upserted_body_is_parsed_once`). Every name in that prelude is reserved: a body that
redefines one fails to parse, and the error says so (`prelude_names_are_reserved`).
Tools that turn a naga line back into the author's line use
`gpu::prelude_newlines()`, never a count of `effect_prelude.wgsl` alone.

**Memory (`fn update`, shader-memory decisions K1–K15).** An
effect that also defines `fn update(uv: vec2<f32>) -> vec4<f32>` keeps a picture between
frames: the engine runs `update` into the layer's memory, then `effect()` draws the wall.
Both read it with `sample_feedback(uv)`: inside `update` it is last frame's, inside
`effect` this frame's; 0 outside the layer's box. `feedback_age()` = updates since the last
clear (0 on the first, to seed). `state.dt` = transport seconds this frame advanced (speed
master applied, ≤ 1/15). Code: `memory.rs` (the pair), `PassPlan::tick_memories` /
`encode_stages` / `encode_update`, `shaders/effect_update.wgsl` (`fs_update`, appended only
to a body defining `update`, so `EffectPipeline` holds `draw` + optional `update`).
- **Memory is apart from the output, never the layer's own previous frame:** that model fed
  the clip under a trail back and smeared the lit wall. `effect()` composes clip + memory.
- **Shape:** one `Rgba16Float` pair per (plan, layer), texel-for-texel with the canvas over
  the layer's box (union of its regions' boxes + a texel; the canvas for a canvas layer),
  made on its first drawn frame. Written by **one scissored draw per region pass**, each
  with that region's `LayerParams`, so `sample_image` / `region_*` in `update` read what
  `effect()` reads there (`each_region_writes_its_own_clip_placement_into_memory`). The
  update sees no mask: the mask cuts once, in `effect()`. Memory is box-bounded: light
  that must trail outside the regions' boxes needs a canvas layer.
- **Ping-pong:** each memory pass has two bind groups (binding 8 = one texture or the
  other), swapped in `tick` when the update runs; the update renders into the front
  texture through the one reading the back. `LoadOp::Load`, so what no region drew keeps
  its picture.
- **Runs only when it matters (K8, K10):** the layer draws (muted, faded to 0, picked out,
  an unrendered leg: nothing runs, memory waits), and `dt` > 0 (paused = frozen, byte for
  byte: `memory_persists_and_holds_still_when_paused`). Operator dials (opacity, mute,
  bypass, fades, masters) never reach it (`faders_and_mute_leave_memory_waiting`). A
  retiring layer keeps updating while it fades.
- **Clears and carries (K9):** a same-leg rebuild (`Carry::Replace`) hands the pair on when
  layer id + effect **name** + box + canvas match, so dials, clips and hot-reloads keep it;
  a new effect name or box starts at 0, as does `layer.clearMemory`. `Carry::Mirror` never
  shares it (`memory_survives_dials_and_clips_and_clears_on_effect_change`). **Only the new
  plan takes the pair:** a retiring `stages_only` plan built for a clip fade (a memory stage
  upstream of a stage that left, or the layer's own effect) gets its own copy (`PassPlan::own_state_apart_from`, one texture copy at
  fade start). Sharing the `Arc` ticked it twice a frame, so an update pass read the texture
  it drew into: a fatal wgpu RESOURCE + COLOR_TARGET conflict, only with the clip-fade
  master above 0 (`a_memory_stage_upstream_of_a_leaving_stage_keeps_both_memories_apart`).
- **TAKE (K10) seeds at the ramp's start, not its end:** `Core::update_promote` calls
  `PassPlan::seed_memory_from(live)` on the design plan when the fade begins: each memory
  copies live's for the same layer + effect + box, else clears. Promote then hands live that
  plan as usual. Doing it at completion would show design's own memory through the fade and
  then pop to live's (or to empty) at the end. Cost: TAKE restarts a draft's memory of a
  layer new to live, on the design monitor too. Pinned by
  `take_keeps_lives_memory_for_the_same_effect_and_starts_new_ones_at_zero`.
- **Sanitizer (K6):** `fs_update` writes `_memory_sanitize(update(uv))`: NaN/Inf → 0 (tested
  on the bits; Metal's fast math may assume `x != x` false), ±65 000 clamp
  (`a_nan_update_leaves_zero`). Under `--still`'s diagnosis (`memory_meta` bit 2) NaN/Inf
  mark the clamp instead, so they read as "blew up".
- **Load errors (K3, `effects::check_memory`, also in `wgsl.validate` / `effect.upsert`):**
  `sample_feedback` / `feedback_age` without `update`, or an `update` of another shape.
  `update`, `sample_feedback`, `feedback_age` are reserved.
- **Cost:** GPU pass `memory` (the layers' updates; a stage's counts under `stages`),
  benches `memory-trails` (lightTrails per region, 0.56 ms median on the M2) and
  `memory-canvas` (a canvas-sized 3×3 update, 0.43 ms). The probe runs `update` once per
  draw over the whole probe canvas before the effect. Memory bytes count in perf's GPU-MB.
- Known edge, accepted: a stage both in a fading-out chain and in the new chain updates
  its shared memory twice a frame for the fade's length.
- **Steps + scale (K13, for simulations):** descriptor / inline `"memory": {"steps": 1–4,
  "scale": 1 | 0.5 | 0.25}` (default 1, 1), refused at load and by `effect.upsert` unless
  **`steps × scale² ≤ 1` (K7)**, so a sim never costs more than one full-res update;
  a block without `update` is a load error (`effects::MemoryShape`, describe
  `memory_shape`). `encode_update` runs one render pass per step, back to back, each
  with K4's one draw per region, alternating the pair. At reduced scale the pair is
  `memory::memory_rect(box, canvas, div)`: padded one memory texel and grown to whole
  texels (it may pass the canvas edge by < `div` px, so `layer_box` may exceed 1) so
  that `feedback_texel()` (one memory texel in canvas uv, `div / resolution`) is exact;
  `memory_meta.w` = scale code. `load_feedback(texel)` reads exactly (0 outside) for
  automata. **`feedback_age()` counts steps:** each update draw's instance index is the
  steps still to run (`vs_update` → `_memory_back`), so the four updates of a 4-step
  first frame read 0–3 and `effect()` reads the last. A steps/scale change is a new
  shape: starts at 0, also on TAKE. Trap: rendering one tick twice repeats its steps
  (tests call `render_composite` once per tick). Bench `memory-steps` (4 steps at ½ on a
  canvas layer, ≈ 0.49 ms vs `memory-canvas`' 0.44: the gap is the extra passes, not
  pixels). f16 was enough for Gray–Scott (`reactionDiffusion` films `steady`), so K5
  holds. Pinned by `memory_block_parses_and_k7_caps_it`,
  `steps_run_in_order_and_age_counts_them`,
  `scale_code_reaches_memory_meta_and_feedback_texel`, `load_feedback_is_exact`,
  `a_memory_shape_change_clears`, `still_cli::a_memory_scene_simulates_every_step`.

**Slots (`fn tick`, shader-memory K12).** An effect that defines `fn tick(i: u32) -> vec4<f32>`
keeps 64 `vec4` per layer: a 64×1 `Rgba32Float` ping-pong (`memory.rs::Slots`, binding 10,
`textureLoad` only, so core formats hold: not filterable, not blended), rendered by
`fs_tick` (`shaders/effect_tick.wgsl`) once per layer per frame **before** the layer's
update steps (a stage's just before its own). `slot(i)` is exact (counters don't drift;
0 past 63): last frame's inside `tick`, this frame's elsewhere; inside `tick`,
`sample_feedback` is last frame's memory too. `slots_age()` = `memory_meta.y`. `tick` has
no uv and no mask and runs with the `LayerParams` of the layer's first **drawing** region
(the picked one under a `pick`); per-region state indexes by `region_index()`.
- Runs, clears, carries and TAKE exactly as memory (K8–K10): only when the layer draws and
  `dt` > 0; operator dials never reach it; `Carry::Replace` keeps it on layer id + effect
  name (box and canvas don't matter: slots have no shape); `layer.clearMemory` clears
  slots too; `seed_memory_from` seeds them at the ramp's start.
- **Sanitizer:** NaN/Inf → 0, clamp ±1e30, not memory's ±65 000, which would cap counters
  and positions. A whole-number counter stays exact to 2²⁴ ticks (≈ 77 h at 60 fps).
- Front flips swap two prepared bind-group sets (`LayerPass::slots_alt`), never a copy:
  a render-then-copy design cost ≈ 0.14 ms in the pass-boundary gap.
- Load errors (`effects::check_slots`): `slot` / `slots_age` without `tick`, a misshapen
  `tick`. Reserved: `tick`, `slot`, `slots_age`.
- **Cost:** GPU pass `slots` (a stage's under `stages`), bench `slots`: ≈ 0.05 ms p50,
  flat in slot count (a pass's latency, not its maths), but ≈ +0.1 ms of frame per slots
  layer on the M2 (half of it a gap before the composite). Batching every layer's ticks
  into one texture is the lever if many slots layers ever matter. The probe runs one tick
  per draw; `--still` simulates slots scenes from 0. No `upsert_effect` film for a
  slots-only effect (the film is memory's).
- Pinned by `slots_count_exactly_over_ten_thousand_frames`,
  `slots_survive_dials_and_clips_and_clear_on_effect_change`,
  `take_keeps_lives_slots_for_the_same_effect_and_starts_new_ones_at_zero`,
  `a_tick_runs_once_a_frame_before_the_updates`, `a_nan_tick_leaves_zero_and_big_values_pass`.

**Bakes (`fn prepare`, shader-memory P1–P3).** An effect that defines `fn prepare(uv: vec2<f32>) ->
vec4<f32>` gets its own analysis of the wall computed once and read every frame with
`sample_prepared(uv, blur)` (binding 9; canvas uv mapped into `layer_box`, `blur` in canvas
heights at the nearest whole mip like the surface reads, 0 outside the box). One bake per
(shader text, layer box + target shape, surface version), shared by both legs, every
matching layer, TAKE and feeds; it lives engine-wide in `GpuContext::bakes`
(`prepare.rs`), not in a plan. Its box is the very rect of the layer's memory (same
divisor), so `layer_box` means one thing to `sample_feedback` and `sample_prepared`.
- **`prepare` is a pure function of the wall**, checked on naga's call graph from it
  (`prepare::impurities`, on the body's one parse; `effects::check_prepare` in every loader
  and in `wgsl.validate` / `effect.upsert`). It may read the surface readers,
  `region_sdf` (the whole target's shape), the region identity and `state.resolution`
  (+ the surface flags / wall fields); reaching a dial (`f_param`/`c_param`/`i_param`),
  `sample_image`, memory or slot readers, `sample_prepared`, or time/audio is a load error
  naming it. **Why so strict:** a pure bake is cacheable and shared; a dial read once
  would be a dial that does nothing until someone re-bakes. Authors bake the field and
  decide in `effect()` (skill `shader-craft`). Rejected: dials read once + re-bake on change.
- **Never hitches the wall (P2):** one tile per frame, early in the frame, through a
  grow-only scratch texture copied into level 0 (a whole-texture load/store per tile
  swamped small tiles); sized from the last GPU-timed tile toward 1 ms (¼×–2× steps, never
  under 1024 px); mips (binomial, `prepare_mips.wgsl`) after the last tile; skipped while
  a surface load lands. A new layer is held dark until its bake lands, then fades in
  (`_layer_fade`); a re-bake (shader edit, surface change) keeps the old bake drawing and
  swaps on landing (`LayerBake { want, shown }`). A box or target change is a new key,
  so that layer goes dark until it lands. The probe prices `prepare` in growing tiles
  with **GPU timestamps** (`prepare_ms`, `prepare_tiles`): wall-clock pricing of a small
  tile swung one shader 60 ms ↔ 2.4 s. Over 1 s is refused ("belongs offline").
  **A price comes only from a tile that fills the GPU** (`THROUGHPUT_PX`, shared by the
  probe and the runtime refusal): a latency-bound tile reads ~1.3 ms at any size, so the
  first readable one priced snowfall's 22 ms bake at ~6 s and refused it — a silent
  black layer (pinned by `probe::tests::prepare_prices_on_a_tile_that_fills_the_gpu`).
- **Tile cost floor (accepted):** a shader with a long serial loop per pixel costs
  ≈ 1.3 ms per tile whatever its size (one pixel's latency), and an idle 60 Hz GPU clocks
  down, so heavy bakes' tiles read p95 2–3.7 ms against P2's ≤ 2 ms; live's frame-interval
  p95 is unchanged (bench `prepare-tiles`). For the same reason a bake runs 4–5× the
  probe's price at idle clocks: "200 ms" lands in ~13 s.
- **Surface version** = bundle / conditioning landing (`surface.version()`) + wall-dial
  edits (`wall_version`); plans re-key in `tick_bakes`. TAKE never re-bakes.
- **Dropped once no plan uses it (P3):** the cache holds `Weak`, plans the `Arc`, so the
  last plan (design, live, retiring, feed) to let go frees it; live coding makes a new bake
  per edit (≈ 11 MB canvas-sized), so a cache that held them would grow without bound.
- `--still` blocks on `Core::finish_bakes` (a refused bake becomes a warning). It prices
  on wall clock, from the better of two slivers: the first draw pays the pipeline's first
  use (~90 ms on a 2 ms sliver).
- Pinned by `a_bake_lands_tile_by_tile_and_reads_at_canvas_uv`,
  `a_wide_box_bakes_in_row_spans_to_the_right_texels`,
  `an_edit_keeps_the_old_bake_drawing_until_the_new_one_lands`,
  `a_new_layer_fades_in_once_its_bake_lands`, `fifty_edits_leave_one_bake_alive`,
  `a_bake_over_a_second_is_refused`, `a_prepare_must_be_a_pure_function_of_the_wall`,
  `tiles_follow_their_measured_time`.

**Shared modules (`#import <name>`).** A line of its own in a body pulls in one of the
engine's helper modules (`shaders/modules/*.wgsl`, embedded: `hash`, `noise`, `color`,
`light`, `clip`, `space`, `sdf`, `time`, `maps`, `glyphs`; each file's header lists what it
defines). `compose_shader` blanks the line and appends the module **after**
`effect_main.wgsl`, each once, a module's own imports with it (WGSL module scope has no
order), so a body's line numbers never move and a shader that imports nothing composes
byte for byte as before.
- **Every name a module defines is taken** in a shader that imports it, like a prelude
  name. A clash is a "redefinition" parse error; `explain_error` names the module and
  `line_origin` puts an error inside a module on the body's `#import` line
  (`rpc::tests::import_errors_land_on_the_authors_lines`).
- **An unknown module** stays in the text, so naga fails on that very line and the message
  lists the modules.
- **Modules are plain helpers**: none defines a writer (`update`, `tick`, `prepare`,
  `blur_source`) or reads the mask, memory, slots, bake or a blurred image. The text
  checks on a body (`check_memory`, `Bounds`, `SoftReads`) therefore never look inside
  one; `gpu::tests::shader_modules_compile_and_stay_plain_helpers` holds every module to
  it and compiles them alone and all together.
- **The probe verdict stamp** (`warm.rs`) hashes the module texts, so editing a module
  re-probes its dependents.
- **Regenerated files:** `modules/glyphs.wgsl` comes from `scripts/glyph_font.py` (a 5×5
  pixel font, ASCII 32–95), `shaders/blue_noise_64.rgba8` from `scripts/blue_noise.py`
  (`--check` verifies the committed file). The modules folder is not `shaders/lib/`
  because `.gitignore` ignores every `lib/`.
- **Not built:** project-local modules (`<effects_dir>/_lib/`, shadowing the built-ins)
  and writing a module through the MCP; `docs/TODO/render-engine-roadmap.md` §5.5.
- `scripts/fx_still.py::resolve_imports` is the Python twin.

**Blurred reads and blue noise.** `sample_image_blur(uv, blur)` reads the layer's `image`
blurred, `sample_feedback_blur(uv, blur)` the layer's memory; `blur` is a feature size in
canvas heights, as on the surface readers. Both mix the B-spline reads of the two mip
levels around the size (`_soft_sweep`, eight taps), so a size sweeps without steps; the
surface readers and `sample_prepared` keep whole levels (`_soft_read`). `blue_noise(px)`
reads a 64×64 four-channel void-and-cluster tile (binding 15, engine-global).
- **Soft image** (`mips.rs::SoftImage`, binding 14): per (plan, layer / stage / master
  effect) a canvas-sized `Rgba16Float` with at most 8 mip levels (`FRAME_MIP_LEVELS`: the
  blur tops out at 128 px), created only when the effect text calls `sample_image_blur`
  (`effects::SoftReads`) and the layer has an image or a `blur_source`. Each frame the
  layer draws, one pass copies what `sample_image` returns into level 0
  (`effect_soften.wgsl`, one scissored draw per region pass through its `soften` bind
  group, which binds the dummy at 14), then the mip passes. One mechanism serves a clip,
  a still, a stage's output, a feed and the composite. Never carried between plans: a
  retiring plan and its successor would write one texture in the same frame.
- **`fn blur_source(uv) -> vec4<f32>`** (optional writer, like `update`): the effect's own
  `fs_soften` (`effect_blur_source.wgsl`) fills the soft image with what it returns, so
  the read blurs any function of the image (light over a threshold: a real bloom) or a
  generator's own shapes. Without an image it draws over the pass's scissor.
- **Memory mips:** a memory whose effect calls `sample_feedback_blur` has a chain on both
  ping-pong textures (`LayerMemory.mips`, part of `same_memory`: a change starts the
  memory over). Updates render into level 0 (`Memory::target`); the written texture's
  mips are remade after every step. `mips_stale` (a clear, a TAKE seed, a retiring copy)
  remakes both chains before the next updates.
- **The mip pass** (`prepare_mips.wgsl`, shared with bakes) is the binomial `[1 3 3 1]`
  kernel as four bilinear taps. A box filter's blocks show through the B-spline.
- **Cost (M2, 1080p):** a soft image ≈ 0.42 ms a frame (GPU pass `soft` for a layer; a
  stage's counts under `stages`, a master effect's under `post`, a memory's mips under
  `memory`), then ≈ 0.1 ms per blurred read. A loop of 15 wide sharp reads costs ≈ 0.95 ms,
  so a blurred read pays off from about eight taps. Bench `soft-reads`.
- **`"gates_blur": true` on a float input** (`ScalarMeta::gates_blur`) is how a glow dial
  at 0 costs nothing. The engine decides from the shader's text and can't see a branch,
  so the descriptor names the dials that switch the blur on: `PassPlan::tick` skips the
  soft image while every one of them reads 0 (final value: scene, drivers, knob) and
  draws it again the frame one leaves 0. The read then returns an old or empty picture,
  so the shader scales it by the dial. On a shader with no `sample_image_blur` the flag
  is a load error. Pinned by `a_gated_blur_is_skipped_while_its_dial_rests_at_zero`.
  Memory mips are not gated (the update that reads them runs regardless).
- **Traps:** without a `gates_blur` dial the soft image is paid whenever the effect text
  calls the read, on a taken branch or not. The pre-flight probe does not price a soft image or memory
  mips (it binds the dummy at 14). On a layer whose regions each place the image in
  their own box, overlapping boxes share the picture and the later region wins there.
  At `dt` 0 no update runs, so a memory used as a blur source goes stale while the
  transport is paused; `blur_source` has no such gap.
- Pinned by `a_blurred_image_read_spreads_the_picture_past_its_edge` (still, stage,
  composite, own source) and `a_blurred_memory_read_follows_every_update` (steps, clear).

**Silent output traps.** The composite is a linear `Rgba16Float`: a negative
colour stays there and subtracts from the layers beneath it, and a NaN poisons
the pixel. A hex colour reaches `c_param` as raw byte/255 with no sRGB decode
(`drivers.rs::parse_hex_color`), so `#808080` displays as `#bcbcbc`. Naga
doesn't enforce derivative uniformity, so `fwidth` after a non-uniform return
compiles and misbehaves; the spec makes that an error. Authoring craft on top
of this: skill `shader-craft`.

**Output bounds — light outside the region is clipped (perf P1,
2026-10-12).** The contract was always "scale your output by `mask`"; the
compositor now cashes it in: every pass of a **region-bounded** effect is
`set_scissor_rect`-ed to its region's **mask support** — the box of every
*non-zero* mask texel (`RegionGeom::support_uv`, measured from the mask bytes
at pack load, never the manifest's `bbox`, which is thresholded at 128 and
misses soft edges), padded by one mask texel + one composite pixel for the
linear mask filter (`compositor::region_scissor`). Outside that box `mask`
is exactly 0, so a mask-scaled effect is **bit-identical** to the full-canvas
draw — pinned on all built-ins, the 15 library effects (stills + HAP Q) and
the 8 example effects by `region_scissor_is_bit_identical_for_every_shipped_effect`.
An all-zero mask draws nothing. The win is fragments: the gig layout (seven
small regions) shades ~0.7 M instead of 7.4 M pixels per leg. Which effects
are bounded (`EffectDef::bounds`, reported by `effect.describe` as
`"bounds"`):
- **Declared** wins: descriptor.json / inline spec `"bounds": "canvas"`
  (opt out — e.g. an effect that deliberately glows past its region) or
  `"region"` (opt in despite the inference below).
- **Inferred** otherwise (`Bounds::infer`, conservative): `canvas` when the
  body calls `sample_mask(…)` or touches `mask_atlas` (a displaced mask read
  lights pixels whose own mask is 0 — built-in `wobble` is canvas for this
  reason), or never uses its `mask` argument (naga ref count — a
  deliberate full-canvas effect); `region` otherwise. Comments don't count.
- An effect that *uses* `mask` but still emits light where it is 0 (e.g.
  `max(mask, 0.2)`) breaks the contract and is clipped — declare `canvas`.
- The §5.6 probe still shades the full canvas (a pessimistic cost
  estimate); TAKE fades never re-run layer passes, so they inherit the clip.

`sample_mask` samples with an explicit LOD (the atlas has one mip — same
result), so it is legal in non-uniform control flow and an effect may
early-out on `mask == 0` as long as it uses no derivatives
(`textureSample`, `dpdx`/`fwidth`) after the branch.

**Per-region identity (§5.2, landed 2026-07-11).** When one layer resolves
to N regions, each pass carries its own identity, exposed as prelude
accessors: `region_seed()` (stable [0,1) hash of the region *id* — survives
re-segmentation because ids do, D7), `region_index()` / `region_count()`
(position within the layer's resolved selection, ascending slice order),
`region_centroid()` (vec2, uv) and `region_bbox()` (vec4 `(min_x, min_y,
max_x, max_y)`, uv, max-exclusive). `phase += region_seed()` desynchronizes
N copies of any cycle (the old `layer_*` names stay as prelude aliases: shows' shaders call them, compiled in `gpu/tests.rs::builtin_effect_shader_parses_and_validates`); centroid/bbox anchor radial blooms and per-region uv
normalization. Geometry comes from the pack manifest's pixel-space
`bbox`/`centroid` (converted to uv at load) or is computed from the mask
bytes when the manifest omits them (`pack::geom_from_mask`, mirroring
`wzrd.pack._bbox_and_centroid`).

Note: `state.audio_*` / `state.onset_*` arrive **pre-scaled by the
audio-listen master** (§5.4) — user WGSL and drivers see the same values.

**The `image` input (gig plan E1, landed 2026-10-10).** A descriptor may
declare **one** input `{ "name": "image", "type": "image" }` (two is a load
error — the prelude has one image slot). It takes no `f_param` slot; the
layer's C5 param (§2.1) supplies the texture. WGSL reads it with
**`sample_image(uv) -> vec4<f32>`**: canvas uv in, premultiplied RGBA out,
transparent outside the placement rect and when nothing is bound. It
samples with an explicit LOD, so it is legal in non-uniform control flow and
at displaced uvs (the library clip effects lean on that — their catalog and
authoring conventions: [effects-library.md](effects-library.md)). Plumbing, for anyone
touching it:

- **Slot:** group 0, binding 4 (`texture_2d<f32>`) + 5 (sampler), in the
  one layer layout every pass and probe item uses (`gpu::layer_bind_group`
  is the only constructor); unbound passes get a 1×1 transparent dummy.
  `LayerParams` carries `image_box` (uv rect, already contain-fitted) and
  `image_meta` (bound flag, encoding, 1/box width, 1/box height — the
  reciprocals spare each `sample_image` tap a divide; the mode bits say how it
  reads, e.g. mirror-tiled along x / y, which `image_extent()` turns into the span
  that has picture); the layout is pinned by
  `layer_params_layout_matches_wgsl`.
- **Clip fades:** what a clip click changes **on the wall** (`live.load`, and the
  single-leg headless path) fades over the `clipFade` master. On the design leg a
  cue cuts (the draft is the operator's PREVIEW, `design_apply.rs`), but a change
  that leaves a layer playing what the wall plays (a fire or an auto-play step,
  which the app mirrors onto the draft) fades too, so PREVIEW shows the wall's
  transition (`begin_clip_fades`'s `follow`; pinned by
  `core::tests::a_cue_cuts_and_a_wall_change_fades_on_both_legs`). The master is
  the wall's (`drivers::ClipFade`, in `session.json`). Set up by
  `PassPlan::begin_clip_fades`, which `Core` calls after a `Carry::Replace`
  build. Three cases, because a shader clip is not an image but its own
  `gen_<id>` layer that enters or leaves the scene:
  - a layer's `image` changes (or it gains or loses one): blended **inside
    `sample_image`** (`_clip_fade`, binding 6 + `image_from_*`), under the
    effect, so every effect gets it with no code of its own;
  - a new layer: its output fades in, in `fs_main` (`_layer_fade`);
  - a removed layer: keeps drawing on a small plan of its own
    (`RetiringLayers`, built from the scene it left, so its drivers and clips
    run untouched) while its output fades out;
  - a layer that stays but lights other regions (its `select` changed, a group's
    members changed, `merge` toggled): both of the above at once, its old version
    leaves while the new one enters. Whole layer, not region by region: one more
    region changes `region_count` for every pass, so no pass is provably the same
    picture. Light adds up, so under the plain dissolve a region in both holds
    steady; the add and black modes bloom or dip it like a clip change
    (`a_layers_regions_changing_fade_in_and_out`).
- **Surface reads (`surface.rs`; shader-memory decisions S1–S6):**
  every layer pass, whatever its `image`, can read the wall. Three textures, once per
  process, bound in slots 11–13 by the `layer_bind_group` family (so the probe, feeds,
  `--still` and the bench get them too): **11** the wall bundle (`Rgba16Float` array,
  canvas size, binomial mips: the lit crop and the dark photo level-matched to it, both
  linear and stored weighted `(v·w, w)` with `w = 0.02 + 0.98 × region union` so a
  blurred read is normalized and sky never bleeds into a wall's tone; depth + the lit
  crop's log-luma structure tensor in doubled-angle form, whose mips *are* the smoothed
  tensor at every scale; layer 3 the relief map in `.r`, other channels 0 for now);
  **12** the conditioning maps (`Rgba8Unorm`, one layer per
  catalog index); **13** region distance (`R16Float`, half canvas, one slice per shape:
  a region, or a merged layer's / canvas layer's / stage's whole target, seams closed).
  Accessors and conventions are in the prelude's comments; the authoring guide is skill
  `shader-craft`, `references/surface.md`. A blurred read is a 4-tap B-spline at the
  **nearest whole mip level**, sized in the texture's own texels, so blur steps by
  octaves and means the same at any output resolution. A fractional level would make
  every tap trilinear on a lattice the weights don't fit. A read costs its taps,
  linearly. Binding 7 (the old depth map) folded into 11; binding 5's sampler has a
  linear mip filter (the reads pick whole levels anyway); `FrameState` carries the present bits + the wall
  model's `wall_luma`/`albedo_max`/`reflectance_contrast` (`surface_albedo` = the wall
  model's own `wall_albedo`, so a `wall_model.json` edit reaches shaders live), and
  `LayerParams.sdf` the pass's shape slice. Old names stay forever as aliases:
  `sample_depth` = `surface_depth(uv, 0)`, `sample_image_alt`/`image_alt_bound` =
  `surface_dark`, now on every layer (the fade-slot borrow is gone).
  - **Loading.** Decoding and baking are CPU work on worker threads (one downsample
    serves both mipped textures; a GPU bake pass would cost the wall frames for no
    gain); a finished job lands **one texture layer per frame** into a fresh texture
    that swaps in whole, then every plan, retiring plan and feed re-points
    (`PassPlan::surface_landed`, like an edge fade). The bundle re-checks its inputs
    (path + mtime of lit, dark, `depth.png`, `relief.png`) at every plan build and when the index
    moves; the conditioning set loads **only through `<show>/conditioning/maps.json`**,
    written last by the hub (`{pack, maps}`), and only when its `pack` resolves to
    the pack playing — else every map reads absent with a warning. The watcher
    (`watch.rs`, `ChangeKind::Surface`) follows that file, so a remade set or a depth
    map landing mid-show arrives without a plan rebuild. Why not "mtime at the next
    rebuild": that read half-written sets and another pack's maps. Until a load lands,
    reads see zeros (photos 0, maps absent, `region_sdf` +1 = deep inside).
    `GpuContext::surface.async_loads` is off in a bare context (tests building plans
    by hand load inline) and on in `Core`; `--still` blocks on
    `Core::finish_surface_loads` so a still shows the wall the scene reads. Pinned by
    `surface_reads_match_their_sources` (blur beside an edge, albedo = `wall_albedo`,
    every catalog map at texel centres, region distance, an index naming another pack,
    a live landing without rebuild), `pack_depth_map_reaches_sample_depth` (depth and
    relief arriving and leaving),
    `surface_photos_blend_at_matched_brightness` and `frame_state_layout_matches_wgsl`.
  - **`surface_relief(uv, blur)`**: the wall's fine relief against a local smooth base,
    **signed** −1..1 (+ proud of the wall: cornice, sill, lettering; − recessed: window
    reveal, joint; 0 flat wall, off the surface, cropped foreground), normalised over the
    wall so it spans the whole range. From `<pack>/relief.png` by convention like
    `depth.png` (no `pack.json` field; may land after the pack): 16-bit grey at the canvas
    size (resized like depth otherwise), decoded `u16 / 65535 · 2 − 1`, so 32768 is flat.
    Kept at 16-bit float in the bundle, never the 8-bit conditioning texture, so its
    gradient holds for raking light and cast shadows. `relief_bound()` (`surface_flags.w`)
    says whether the pack has one; without it the read is 0 and layer 3 is never written.
  - **`conditioning_field(map, uv, blur)`** reads any catalog map as one 0..1 field, for a
    map index that arrives on a dial (the library's surface-map trio, effects-library.md):
    colour-coded maps fold to a scalar there (`edges_direction` → strength above its indigo
    floor, `depth_normals` → relief `sqrt(8·(1 − n.z))`, `regions_color` → luma). A new
    colour-coded map needs its fold added there, or it reads as its red channel.
    **A show-filled growth slot the show lacks reads `growth_wall`** (`conditioning`,
    keyed on `MAP_SHOW_SLOTS`, the catalog's `"source": "show"` bits), not 0: a growth
    effect whose `field` was saved on fey's curated orders (mossBloom 15, scanBloom and
    outlineRelay 20) otherwise never grows anywhere else, and the stored dial travels
    with every layer and stage. A show that lacks `growth_wall` too still reads 0.
  - **Growth maps** (`growth_regions`, `growth_wall`, `growth_rise`; made by `wzrd/growth.py`)
    are *arrival times*: each pixel's moment in a fill that grows from seeds along the
    architecture, rank-equalised so the lit area grows at a constant rate. Greyscale like
    every single-feature map: white = lights first (255 first … 1 last), **0 = never lit**.
    Decode `t = (1 − r)·255/254` for `r ≥ 0.5/255` and light `t < phase`. **Read at blur 0**:
    a blurred read mixes the never-lit zeros in at the domain's edge and makes it late. Keep
    the threshold's soft edge **≥ 1/255** of the timeline: 8 bits then grow the lit area
    evenly (1.8 % frame-to-frame variation over an 8 s fill at 60 fps; a 1/512 edge steps,
    53 %). Recipe: skill `shader-craft`, `references/surface.md` "Growth orders"; the library's
    `growthBloom` / `growthReveal` are the timed versions; on any effect, the trio's Reveal
    with `map` = a growth map and `map_amount` ridden 1 → 0 grows that effect.
  - **Traps.** The catalog file `library/conditioning_maps.json` is the only list of
    maps (render-core `include_str!`s it; indices are frozen, append-only): a map added
    in Python without a catalog entry never reaches a shader. `region_sdf` counts like
    `sample_mask` in `Bounds::infer` (an outer glow reads away from the pixel);
    `region_inset` doesn't. A show folder made before the index exists reads every map
    absent until the hub remakes it (`python -m wzrd.conditioning projects/<show>` by
    hand). GPU memory ≈ 45 MB bundle (4 layers) + ≈ 120 MB maps (23 catalog layers, 8 of them a show's own growth slots, mcp-server.md) at 1376×768, per process. The present bits are a `u32`: 32 catalog indices at most.

  All three share one set of weights, so a clip and a shader clip crossfade
  alike. Modes by persisted index: 0 alpha, 1 add, 2 luma, 3 black, 4 lighten,
  5 screen, 6 multiply (new ones go at the end; an unknown index reads as alpha).
  **Add, lighten, screen and multiply fade through the layer blend of the same
  name** (`_blend_over`, mirroring `blend_state`; the desk's mode menu is the layer
  blend list, black only while a session holds it): the first half fades the old
  picture into the two combined, the second half that into the new one, so add is
  the bloom it always was. Multiply's middle is the plain product, so it dips where
  a picture is empty (a layer entering or leaving, an image going out) rather than
  holding the old one: a dip through black, `shows_from` 0.5. **Luma is brightness-neutral**: a
  dissolve scheduled by light, bright pixels crossing first. On a clip change each
  pixel is one `mix(old, new, w)` keyed on the brighter of the two; a layer entering
  or leaving keys on its own light, highlights first in both directions, so two
  layers trade light in step. Rejected: the first version (new picture's highlights
  in first, old one's shadows out first) left only both pictures' highlights
  mid-fade: on two dark textures the wall fell to ~11 % of its light. Left over:
  layers keyed on absolute luma, so a bright shader clip fading to a dark one dips
  to ~0.7 of the dark one's level mid-fade (normalising needs per-picture stats). Why not two passes for a change of
  clip: luma needs each picture's own brightness under the effect. Rejected on
  taste: wipe and push (the operator hates them; they travelled across the
  region's box). When nothing fades the cost is one uniform branch per tap +
  per fragment.

  Rules: the outgoing stream keeps playing on its own playhead; a fade starts
  when the incoming clip has its first frame (and what's leaving waits for
  that too), so a click never blanks; it runs on the wall clock, so speed 0
  can't hang it; a rebuild that leaves the layer alone continues it. Any layer
  added or removed by any edit fades, including a layer deleted by hand. Two
  images at most on one layer: a third click mid-fade keeps whichever of the
  two shows more, and the other pops off. No fade on boot or `Carry::Mirror`.
  The wall gets these only through TAKE: a TAKE mid-fade carries the fade
  across with the plan, and TAKE fades over the same clip-fade seconds. Pinned by
  `every_clip_fade_mode_goes_from_the_old_clip_to_the_new`,
  `a_shader_clip_crossfades_with_a_clip_in_every_mode`,
  `a_clip_fade_survives_edits_then_retires`.
- **Colour:** stills, DXV and plain HAP/HAP Alpha use sRGB texture formats
  (decode to linear on sample); HAP Q's scaled YCoCg sits in a non-sRGB
  BC3 texture and `sample_image` converts + sRGB-decodes. Measured against
  the PNG path: all three within ~1/255. A chain stage's output (§2.1) is already
  linear and premultiplied, and `sample_image` raises its alpha to its brightest
  channel: a generator may return light with alpha 0, which an effect reading alpha
  would take for nothing.
- **A clip binds only while current:** `ImageSource::open` decodes the
  *playhead* frame synchronously into staging slot 0, and the stream's
  first `encode_upload` (which precedes every composite that samples it)
  copies it in, so a fresh clip is right from its first frame (no black,
  no frame-0 flash). `PassPlan::build` opens every clip it doesn't carry
  over **in parallel** before its layer loop (`open_new_images` →
  `ImageSource::open_many`, workers ≤ core count; warnings stay in layer
  order) — seven 1080p clips ≈ 3–5 ms instead of ≈ 8 ms serial. **The show
  paths never open on the render thread:** a fire (`live.load`), a design apply
  that brings in a clip or still, design's copy after a TAKE and a pull list
  their opens (`image_jobs_for`, under the carry the build will land with), open
  them on a worker (`ImageOpens` → `spawn_open_many`) at the playhead each
  stream will have when the build lands (a running estimate of the open
  latency, `Core::open_lead_sec`; opened at the job's playhead instead, every
  fired clip started a frame or two stale in `fire-draft`), and build with them
  (`PassPlan::build_with`) in a later `poll_inbound`, before acquire. The leg
  keeps playing its old plan meanwhile; the reply goes out at the landing; latest
  wins per leg (a newer fire / apply drops a pending one and its opens). A slot
  the landing carry hands on, or one missing, falls back to the carry or an
  inline open, so a carry that changed in between costs time, never a wrong
  image. An edit that opens nothing (a dial) still builds at once. The floor
  is the four `mapped_at_creation` staging buffers per clip (~1.3 ms,
  fresh-memory faults); a staging pool would remove it. Each tick
  the plan checks `is_current` — the texture is within
  max(4 frames, 4 render-frames of playhead advance) of the playhead
  (`video::near_playhead`). A stream that sat idle (muted, picked out,
  unrendered design leg) fails it and stays unbound (transparent) for the
  frame or two the decoder needs — never a flash of the old frame; normal
  decode lag at high rates stays inside the tolerance and never blinks.
  The tick judges before that frame's upload, so `encode_uploads`
  re-checks after its copy: a clip the upload just made current gets its
  passes' bind flag patched into the plan's uniform slots (one
  `write_buffer`, transition frames only) and binds **that** frame — an
  unmute or TAKE shows the clip one frame sooner, never a stale one.
- **Built-in `videoClip`** = `sample_image(uv) × mask × gain` (gain 0–2).
- **Descriptor `"default": "surface"`** binds the pack's photo with nothing in the scene
  (`compositor/images.rs::layer_image`; [effects-library.md](effects-library.md)).
- **Decode — the staging-ring invariant (canonical here since §5.9 landed):** one
  decode thread per (plan, layer) stream does all disk I/O + snappy +
  row padding straight into a mapped slot of a 4-slot `MAP_WRITE` ring; the
  render thread only encodes one `copy_buffer_to_texture` per new frame
  (`PassPlan::encode_uploads`, before `encode_composite`) and re-maps used
  slots after submit (`PassPlan::after_submit`). Decode is demand-driven:
  a leg that doesn't render (idle design, muted/picked-out layers) asks
  for nothing and decodes nothing. **A frame is decoded once:** the
  decoder remembers it has served the current want's frame (sent, or in
  flight when the want arrived) and never re-decodes it when its slot
  comes back — the render thread only re-asks on a frame change, so a
  30 fps clip on a 60 Hz output used to decode every frame twice.
  Prefetch strides by the median of the last three observed
  frames-per-render-frame, so 8× speed still lands. Falling a little behind
  (inside `near_playhead`'s tolerance) keeps the previous frame up; further
  behind, the clip reads as not current and the layer samples transparent until
  the decoder catches up (a seek keeps the old frame instead). No stream sharing between legs (playheads are
  per leg); dropping a plan drops its streams and their threads exit on
  channel disconnect (never joined on the render thread).
- **Measured (M2, release, 1376×768 @ 30 fps, incl. two incompressible
  528 KB/frame clips and one HAP Q):** seven clips 60.0 fps p95 17.0 ms; a
  5 s TAKE swapping all seven (14 streams) 60.0 fps p95 ≤ 17.2 ms; six
  fabric + one ceiling clip in their regions 60.0 fps p95 17.1 ms, engine
  ≈ 17 % of one core. 120 design reloads: every old decode thread exits,
  RSS plateaus ~170 MB.

### 2.5 Session sidecar + masters (§5.3/§5.4, landed 2026-07-11)

`session.json`, engine-written, next to the scene file (deliberately per
*directory*, not per scene — calibration and masters describe the venue,
and every scene played from that directory shares the physical setup):

```jsonc
{
  "version": 1,
  "projectorCalibration": null,      // 3×3 row-major or null — moved out of scene.json
  "masters": { "brightness": 1.0, "speed": 1.0, "saturation": 1.0, "audioListen": 1.0 },
  "clipFade": 0.5, "clipFadeMode": 0,  // the clip-fade master (seconds, mode), engine-wide; also the default promote fade. An old "crossfade" key is ignored
  "wallCorrection": 0.0,             // the Wall correction master (0..1), engine-wide; Python reads it as the show's default
  "params": { "flash_base": 0.35 },  // SliderBank snapshot, by slider name
  "overrides": { "wobble_demo": { "amp": 0.05 } },  // §5.5 per-layer scalar overrides
  "gpuCostThresholds": { "a_ms": 1.2, "b_ms": 4.0, "limit_ms": 33.3, "limit_auto": true }  // §2.6 probe bands — venue state
}
```

- **Scope rule (two sidecars now):** `scene.json` = what the surface *does*
  (AI + human authored); `session.json` = how *this venue, this night* is set
  (operator only); `alignment.json` (§2.8) = where the light physically
  lands. Both sidecars are engine-written, per-directory venue state, and
  gitignored; no authoring RPC and no scene reload path ever writes either.
  They are separate files because they have different writers (a camera
  script owns alignment content in a way it never owns knob state),
  different size classes (a dense correspondence field lands in alignment
  later) and different lifecycles (alignment is rewritten on every drag).
- **Write policy (engine-owned):** explicit `session.save`, debounced
  ~1.5 s after any `master.set`/`param.set`, and on SIGTERM/SIGINT/window
  close (`signal-hook` flag → `Core::poll_inbound` snapshots and requests a
  host exit — the §5.11 power-blink snapshot). Writes are atomic
  (temp + rename). `session.json` is gitignored.
- **Only a show's own `scene.json` writes back.** The headless runner
  (`app.rs::WinitHost::new`) calls `Core::set_persist(false)` when `--scene` is
  any other file name: then no session, alignment, design draft (nor its restore
  at boot) or agent mirror touches the folder. A scratch scene put beside a
  show's `scene.json` (so `packs/` resolves) used to replace that show's design
  draft on exit. The app always persists, whatever its scene file is called.
- **`projectorCalibration` is dead** as of §2.8: the field survives in
  `SessionFile` purely as a boot-time migration source into
  `alignment.json`, is never written by the engine, and can be deleted from
  the struct once no project in the wild still carries one.
- **Masters application (per leg since §2.6):** the *live* leg's
  brightness/saturation ride the final pass uniform (composites
  stay un-mastered; the native preview applies the selected leg's values);
  each leg's speed multiplies **its own** transport's per-frame time
  integration (`time += dt·speed` — bends time, never jumps it, so picks
  and phases stay continuous); each leg's audioListen scales its `audio.*`
  reads (drivers *and* the `state.audio_*` uniform) toward 0. Master values
  are clamped: brightness/saturation 0–2, speed 0–8, audioListen 0–1. The
  sidecar persists the **live** leg's masters/knobs/overrides; both legs
  restore from it at boot.
- **One fade time (engine-wide — *not* per leg):** the clip-fade master
  (§2.4) is also the **default `promote` fade**: a `promote` with no explicit
  `fade_ms` uses its seconds (clamped 0–30 s, 0 = CUT). It was a separate
  `crossfade` master with its own FADE fader on the deck until 2026-11-20,
  when Xander collapsed the two; `master.set {name:"crossfade"}` is kept as
  an alias of `clipFade`, and an old sidecar's `crossfade` key is ignored.
  Neither duplicated per leg nor copied on promote/pull; the Masters panel's
  Clip fader drives it. The Wall correction master follows the same rules:
  engine-wide, in the sidecar.
- **Layer mixer (2026-10-09):** the reserved override params `@opacity`
  (0–1), `@mute` and `@solo` (> 0.5 = on) on a layer are folded by
  `PassPlan::tick` into one per-pass `opacity` (`compositor::layer_opacity`; any soloed layer silences the un-soloed ones) and
  written into `LayerParams.opacity` (the old `_pad0` slot); 0 skips the
  draw. Riding the override table makes them per leg, zero-rebuild,
  sidecar-persisted and promote/pull-copied with no new RPC. The `@` prefix
  can't collide with a WGSL input name. This is the runtime half of roadmap
  §5.7 (scene.json has no per-layer mixer block yet). A pin the engine retires
  goes in `compositor::RETIRED_LAYER_PINS` (today `@wall`, §2.4): `session::load`
  drops it and a feed's `param.set` accepts and ignores it, so old sidecars and
  clients never error (rule 11).
- The eventual "show file" (playlist + scenes + session) composes these;
  don't build the umbrella before the §5.6 auto-pilot playlist exists.

**UI rate.** In the app a native preview of the **design** leg runs at 30 Hz
(`Core::set_preview_max_hz`, via `drivers::RateGate`) and telemetry batches at the
same rate (`UI_REFRESH_HZ` in `engine.rs`); a view of the **wall** (live leg or
program pass) presents every projector frame (`Core::preview_is_due`): one blit of
a leg that renders anyway, measured free in the gig's topology, while a 30 Hz cap
stepped a 24 fps clip 67/33/33/33 ms on the operator's monitor. 30 rather than 24: it lands on every
second refresh of a 60 Hz display (24 alternates 2 and 3) and a 30 fps clip shows
each frame once. A design leg only the preview consumes renders at the preview's
rate, clips or not (a clip leg is fed between renders, §2.6). That is the real saving: GPU busy fell from 36 to 26 %
at 24 Hz on the smoke scene with a DESIGN monitor. A LIVE monitor saves
about nothing on the GPU, since its blit is ~0.3 % (bench; WindowServer's share
isn't visible there). The Studio file monitor is exempt: a clip judged there must
play at its own rate. Occluded, a leg preview's rate paces the loop.

**No operator FPS target (tried and removed).** Holding frames at a lower target
only helps when a frame costs roughly 17–26 ms of GPU (30 silk layers, 17.5 ms: 60
target gives 45.6/s with composite gaps p10/p90 15/34 ms, 30 target gives 30.0/s at
31/36 ms, but the median knob→submit goes from 14 to 29 ms). At ≥ 30 ms every
target lands on the same rate. Not worth a hold path in `redraw`; don't re-add it
without a real show that sits in that band. If one does: hold by re-presenting on
the display refresh, because sleeping to a cap drifts across the refresh grid and
stutters.

**`prefetch_step` biases its stride down** (pinned by
`prefetch_step_ignores_one_outlier`): a fractional advance such as 1, 1.5, 1, 1.5
needs consecutive frames, and stride 2 skips the one it needs next.

### 2.6 Two-deck architecture: design/live legs + promote/pull (§5.6, landed 2026-07-12)

The spec's "two legs, one deck". The engine holds **two `PassPlan` slots**
with per-leg composite targets: `live` drives the projector; `design` is the
AI/operator scratchpad, rendered offscreen only. Two-leg mode is on whenever
a control surface exists (`--ws-addr` — the Tauri host always sets it);
**headless-only runs collapse to a single live leg exactly as pre-two-deck**
(watcher binds live, no design composite allocated, no probe).

- **Blanket leg rule: every authoring and observability surface follows
  design.** `scene.load`, the file watcher, effect changes,
  the JPEG `preview` channel, `scene.getState` (default), the `drivers`
  channel and `frame_stats` counts all target/read the design leg. Only the
  projector, the preview toggle's LIVE position and Align's program view
  show live. Live changes only through `promote` and, for one dial at a
  time, the human-only `live.setParam` (§2.3).
- **Both legs tick every frame** (shared transport/audio bus — bar-quantized
  promotes land in sync; §5.2 picks are stateless hashes, so the legs pick
  identically). Design's **render passes are demand-gated** (`Core::
  design_demand`, evaluated *before* the tick): every frame while a promote
  is pending/ramping (the final pass lerps both composites); otherwise only
  on the frames a consumer samples it — the native preview showing design
  (the stage's PREVIEW view pinning `source: design`, never the program
  view) on its `preview_due` frames (the app's 30 Hz), and a `preview`
  subscriber on JPEG capture frames (`PreviewSampler::capture_due`:
  interval up, nothing in flight, ~15 Hz). **Between those frames a
  clip-drawing design leg is fed, not rendered** (`DesignDemand::feed` →
  `PassPlan::feed_clips` → `ImageSource::feed`): each drawn clip gets the
  frame's playhead exactly as `encode_upload` would — the `Want` goes out,
  so the stride `prefetch_step` learns stays the per-frame one (a sparse,
  ~4-frame render stride made the prefetch miss → stale frames, which is
  why a clip leg used to render every frame) — ready frames that can't
  show any more are recycled, the best one stays queued, and nothing is
  copied or composited; `after_submit_legs` re-maps what it recycled.
  Decode work is today's (it follows the playhead, not the render rate);
  the copy, the stages and the composite run at the consumer's rate. A
  design plan **reading a feed** (`PassPlan::draws_feeds`) still renders
  every frame while consumed: the feed's own clips aren't fed. A
  stream capture only kicks off on a frame whose source composite was
  rendered (`capture_preview_jpeg(subscribed, fresh)`). An unrendered leg
  still ticks (clock, picks, faders, clip readiness) but skips its uniform
  upload (shader memories step only on rendered frames, as on a clip-free
  leg). Bench: `preview-design-clips` (four DXV clips, DESIGN monitor at
  30 Hz: design 30/s). An idle design leg costs zero GPU — in the app
  too, since the shell stopped subscribing to `preview` by default
  (2026-10-12).
- **Per-plan uniform buffer.** A `PassPlan` owns one uniform buffer: slot 0
  = `FrameStateGpu`, slot `1+k` = pass k's `LayerParamsGpu`, slots
  `min_uniform_buffer_offset_alignment` (256) apart; each pass's bind group
  points at its slot (built once at plan build). `tick` fills a reused CPU
  `Vec<u8>` (drawing passes only — picked-out / opacity-0 passes are
  skipped and rewritten the tick they draw again) and uploads it with
  **one `write_buffer` per rendered leg**: wgpu-core allocates a staging
  buffer per `write_buffer` call, so per-pass writes cost O(passes)
  allocations (40-pass `layers-heavy`: `tick.live` 0.28 → 0.05 ms p95).
  The final-pass and native-preview uniforms are likewise re-uploaded only
  when they change (`Core::last_final_uniforms` / `last_preview_uniforms`).
- **The native preview's LIVE view shows the TAKE.** Its bind group pairs
  the live composite with design as the mix partner and `preview_uniforms`
  passes the promote `mix`, so Live's monitor crossfades with the wall
  (mix 0 outside a promote → live only; same shader, no extra pass).
- **Promote = crossfade, then pointer swap.** The final pass
  samples both composites and lerps by a `mix` uniform ramped over
  `fade_ms` (wall time). On completion live **adopts design's already-built
  plan** (zero rebuild on the projector leg) and design rebuilds a copy from the
  same scene JSON on its own streams (`Carry::Mirror` at live's playheads;
  `legs.rs::DesignMirror`). Its clips start opening when the fade starts, at the
  playheads they'll have when it lands, and the build runs in the next
  `poll_inbound`, never in the landing frame (the build used to reopen every
  clip there, ≈13 ms after acquire: a dropped wall frame at the end of every
  TAKE). Until it lands design has no plan: a TAKE meanwhile is refused as
  "preparing", and a draft edit builds as a `Mirror` of live. Sharing the open
  streams across legs was rejected: one texture, two playheads (a design-only
  speed, a design `clip.transport` pause) would fight over it. **Clip gate:** every
  ramp starts `gated` — `mix` holds at 0 until `PassPlan::clips_ready()`
  (every clip design draws is current), bounded by `PROMOTE_CLIP_GATE`
  (250 ms, then it takes anyway with a warning). Normally 1–2 frames after
  an idle design leg wakes; it is what keeps a cut TAKE from projecting a
  stale or unbound clip frame.
  Semantically a **copy, not an exchange**: design keeps its content, so
  "promote, push further, promote again" needs no `pull` between rounds.
  Re-entrancy (deterministic — the auto-pilot playlist will drive it):
  pending quantized promote → *replaced* by a newer promote (its timing; the
  content stays the first press's); actively ramping → `promote`/`pull`
  *rejected*. `pull` also cancels a pending promote and any in-flight probe
  apply.
- **A TAKE sends design as it stood at the press, and design never freezes**
  (Xander's rules: nothing after the press may reach the wall; design stays
  editable and previewing live throughout). `cmd_promote` takes a
  `legs.rs::TakeSnapshot` of design's knobs, masters and pins, plus live's to
  compare against (µs: no plan build at the press). The plan stays design's own
  until the first draft apply after the press: `land_design_apply` then parks
  design's plan, scene and raw as the TAKE's `candidate` and builds the edit
  with `Carry::Mirror` from it (never `Replace`: that shares clip streams,
  memories and slots with the plan it replaces, which must then be dropped). So
  an edit during the wait costs only its own build, and the landing then skips
  design's rebuild. While the fade runs, the design composite shows
  `legs::design_slot` (the candidate, else design's unedited plan) under the
  press's controls; the clip gate, memory seeding, feeds, GC, feather and
  surface reloads all follow the slot or include the candidate. At the swap live
  adopts the slot plan and the snapshot's controls, except an entry live itself
  changed during the wait (a wall pin, which the UI also writes to the draft; a
  master, which the panel writes to both legs): that keeps its live value
  (`adopt_take` in `drivers.rs`), or a BLACKOUT during the wait would be undone at
  the landing. Pinned by `core::tests::a_take_sends_the_draft_as_it_was_at_the_press`
  (incl. an edit mid-fade, checked on the projector's pixels). Costs while a
  forked TAKE waits: a second set of clip streams, memory/slot textures and
  stage outputs; the candidate is ticked and drawn only during the fade.
  Accepted: during the fade (FADE master, default 0.5 s) the design monitor
  shows the candidate, since both share the one design composite; the first
  edit after a press reopens design's clips (off the render thread, like any
  apply's opens) and restarts its memories (`Mirror`). Not covered: runtime verbs on design (`clip.transport`,
  `layer.clearMemory`) act on design's own plan, so before the first edit they
  reach the candidate; a design-only `transport.set` reaches live through the
  clock adoption; a Live-room `live.load` during a pending TAKE is overwritten
  by the landing.
- **Pipeline cache is GC'd, never evicted by key.** User pipeline keys are
  **content-derived** (`file:<path>#<hash>`, `inline:<hash>`), so an edited
  shader gets a fresh cache slot while live keeps drawing the old one.
  After every plan swap the cache retains only keys referenced by *either*
  leg (+ built-ins, the probe calibration shader, in-flight probe keys) —
  this closes the old evict-by-key failure mode where a design edit could
  silently stop live layers drawing (passes skip on cache miss). The GC also
  retains the current version of every catalog effect that's compiled, so
  clicking back to one is instant. **A pipeline under its real key means
  "cleared to enter design"**: one still under test sits under a holding key
  (`probing:` / `warm:`), or a dial turned mid-probe would skip the gate.
- **Preparing effects never stalls the output (`warm.rs`).** wgpu's Metal
  backend holds one device-wide lock for a whole shader compile, and the render
  thread takes that lock every frame (`queue.write_buffer` allocates a staging
  buffer). So **a compile on another thread using the render device still
  freezes the projector** (measured 11–63 ms on a small shader; 130–280 ms for
  a library effect compiled inline). Every two-leg compile therefore runs first
  on a **shadow device**, a second `wgpu::Instance` with its own lock; that
  fills the OS shader cache, so the real compile takes ~0.5 ms (a `warn` names
  any that took > 5 ms: a cache miss). It needs identical source, layout and
  formats. The headless single leg still compiles inline.
- **Warm-up + saved verdicts.** At boot and when effects change on disk,
  `Core::step_warm` prepares every catalog effect, one at a time, so a click
  applies in about a frame (≤ 21 ms, no probe; `effect-clicks` bench scenario).
  Compiles run whatever the output is doing. **Test frames only run while the
  output isn't on screen** (`EffectWarm::WhileOutputOff`, hidden reads as
  occluded): a test must never cost the audience a frame. A cold effect clicked
  with the output on still takes the ~1 s probe, interleaved, UI responsive.
  Results live in `<scene_dir>/.wzrd/probe_verdicts.json`, stamped with GPU,
  canvas, probe clock (`gpu` / `wall`: they read ~3× apart) and the shader
  wrapper's *code* (comments and layout stripped, `warm.rs::wgsl_code`; any code
  edit to the prelude still clears every verdict). **Each shader's cost is stored
  apart from the floor**, the floor as the lowest ever seen: on the wall clock it
  swings with load (1.4 ms quiet, 8.4 ms during a build), and storing their sum
  flagged every effect yellow for good. Only passes are saved; a red is
  re-measured, so one noisy reading can't block an effect permanently. A saved
  verdict reaches `hot_reload`/the reply as a `probe` with no thumbnail.
  Agent-authored shaders (`effect.upsert`) are deliberately not warmed: binding
  one must run the probe so the author gets its thumbnail.
- **Pre-flight probe** (`probe.rs`): any pipeline *new to the cache*
  entering design — via `scene.load`, watcher reload, or upsert — is first
  rendered ~60 frames at **half** pack resolution to a scratch target,
  interleaved with live frames. Predicted full-res cost =
  `overhead + (measured − overhead) × 4`, where `overhead` is a calibration run
  of a trivial shader (naive scaling multiplies fixed per-frame cost by the
  pixel ratio and flags fine shaders red). **It never costs the wall a frame**
  (`probe-load` bench: `inbound.probe` p95 ≪ 1 ms, nothing dropped):
  - **GPU clock** where the device has `TIMESTAMP_QUERY` (the app, NVIDIA): the
    session's own query pairs, read back by `map_async` on later iterations; the
    render thread never waits. Frames go out while their expected GPU ms fit the
    step budget (3.5 ms; warm-up 8 ms); a frame of unknown cost only onto an empty
    probe queue, so a runaway shader has one frame in flight. **A sample spans the
    end of a one-pixel fence pass to the end of the effect pass, never a begin
    stamp**: the frame queues behind the live one, and on Apple's TBDR GPU a begin
    stamp fires while the live frame's fragments still run (begin → end read 6 ms
    for `hueShift`, every library effect orange). The verdict is the **median**:
    other processes' GPU work only adds time (p95 swung `hueShift` 0.09 ↔ 2 ms with
    the app and other agents on the GPU).
  - **Wall clock** without timestamps: drain, submit, wait, at most the frames
    that fit the step after the live present; warmup batches draws (≤ 32) while a
    frame stays under 2 ms and divides by the count (a cheap shader's µs drown in
    the ~1 ms timer otherwise), verdict = p95. It reads ~3× the GPU clock, against
    the same thresholds: more conservative.
  - The host runs a slice only if its expected cost (render-thread ms on the wall
    clock, GPU ms with timestamps) fits what the last frame left of the frame
    budget, at most 3 skips in a row (`Core::probe_has_slack`). A single draw
    over 4 ms at half res (a whole 60 Hz frame at full) is judged on 2 + 8 frames.
  - **Every wait is capped at 250 ms** (`probe::WAIT_TIMEOUT`; the memory
    readback `read_memory` at 2 s): a frame or bake tile still on the GPU past it
    is a red verdict ("one frame took over 250 ms") and nothing new goes to the
    GPU until it passes a marker submit. The wall still freezes while the GPU
    runs the runaway frame itself (no preemption); recovery is §5.11's job.
  - **It fails closed:** an item that ends with no measured frame (its pipeline
    left the cache, or every timing readback was lost) is red, named in
    `SessionResult::unmeasured`, and the apply is refused with "the probe could
    not measure …", never cleared as a free green (pinned by
    `an_unmeasured_probe_item_is_refused_not_green`).
  - The verdict thumbnail is a non-blocking readback finished on a later step.

  Probe uniforms are **pessimistic**: `audio.*` pinned to 1.0, continuous dials
  at descriptor `max` — "worst case at this venue", not "cost right now" — but
  a **mode dial (`ui.options`) at its default** (`probe::pinned_dial`): its last
  option is arbitrary (fey's store had surfaceWarp at 23.5 ms, probed in Trip, in a
  show that only played Ripple), and a
  saved verdict must not depend on which layer probed first.
  **Each effect is judged alone, never against what is already running**: the
  gate decides whether it may load at all, and the band is a cue the operator
  weighs against the live fps. Against sidecar thresholds A < B < limit
  (`gpuCostThresholds`; `costThresholds` held the wall-clock bands and
  `probeThresholds` an older gate, both ignored): green, yellow and **orange
  enter design** (orange flagged); **red is refused** — it can't hold half the
  output's refresh even alone — and the previous design plan stays. Defaults
  **1.2 / 4.0 ms**, re-derived so every bundled example and library effect kept
  its wall-clock 3 / 8 band (M2, half-res GPU median ×4: bloom/drift/vbars/
  kaleido ≈ 0.1–0.3, contours/flow_noise ≈ 1.2–1.9, silk ≈ 2.4). Readings still
  swing with what else runs on the GPU (`reactionDiffusion` 1.1 ↔ 7.1 ms across
  two `probe-load` runs), and a saved verdict keeps the reading it got. The
  **limit is automatic: two output frames** (33.3 ms at 60 Hz; the winit host
  reports the monitor's refresh, `Core::set_output_refresh_hz`) until the
  operator sets one; a set that echoes the automatic value keeps it automatic.
  The bands A/B are the operator's cue, a product choice, so they stay fixed.
  `effect.describe` carries each catalog effect's `cost_band` + `cost_ms` from
  its saved verdict (absent until measured; built-ins are green, never probed).
  A clip effect is probed with a bound 1×1 image, or `sample_image` returns
  before its texture read and it rates falsely cheap; that prices the reads'
  arithmetic, not clip memory traffic. A saved verdict is never re-measured: one
  measured on a busy machine keeps its cue until edited or until
  `.wzrd/probe_verdicts.json` is deleted. Result rides `hot_reload` (`probe`
  field, incl. a JPEG thumbnail) so the authoring agent self-corrects on
  performance and look.
- **Design-leg autosave**: every applied design edit debounce-writes the
  draft to `<scene_dir>/.wzrd/design.scene.json` (atomic, gitignored);
  at boot a draft that differs from `scene.json` is restored into the
  design leg (probe-gated like any apply). A crash mid-design can't eat
  the draft.
- **Preview topology: one view, source toggle.** The single native
  `PreviewTarget` samples either composite, each with its own leg's
  brightness/saturation masters — and no §2.8 warp,
  except in Align's program view (§1b). `preview.setSource` flips the leg
  when the slot doesn't pin one; the UI drives it from the show room (Design / Live), it isn't an operator control.
- **Each leg owns its control state.** The UI picks the leg by room (no switch since 2026-11: [operator-ui.md](operator-ui.md) "The show frame").
  (Decision revised the day it landed.) The original §5.6 design shared one venue-level
  `SliderBank`/`ParamOverrides`/masters/transport across both legs
  ("operator knobs aren't scene content"). First real use disproved it:
  setting speed 4 while previewing DESIGN also sped up the show. Now **each
  leg owns its complete control state** — `Transport` (speed bends time, so
  independence requires per-leg clocks), `Masters`, `SliderBank`,
  `ParamOverrides` — and `param.set`/`master.set` take an optional
  `leg: "design"` (default) | `"live"`; the UI passes the room's leg
  on every write, and the `drivers`/`frame_stats` channels follow the
  preview source too. **Promote copies design's control state (including the design
  clock) into live at the pointer swap** — what you previewed is exactly
  what goes live, phases and picks included — and design keeps its copies
  (still a copy, not an exchange). **Pull copies live's control state back
  into design.** The `masters` telemetry payload carries both legs
  (`{live, design}`); the session sidecar persists the **live** set (the
  show truth) and both legs boot from it. Single-leg (headless) runs alias
  both legs to one state, so the `leg` param is a no-op there. Consequence
  worth knowing: with per-leg clocks the legs' bar phases can drift apart
  while design speed/tempo differ — promote quantizes on the **live** bar
  boundary (the crowd's musical time), and the clock adoption at swap keeps
  the promoted content continuous with its preview.

### 2.7 Authoring MCP: the AI scene/shader co-author (§5.10, landed 2026-07-22)

`wzrd_mcp/engine_tools.py` exposes **only the authoring slice** of the WS
surface to a local Claude Code session (persistent JSON-RPC client to
`ws://127.0.0.1:9123`, override `WZRD_ENGINE_WS`; `websockets` comes with
the `mcp` extra, so the tools always register; toggles in `tools_config.json`). Setup
recipe: repo `README.md` § "AI scene authoring".

**Two seats (the core boundary).** The agent authors *structure & shaders*
and operates **only the design leg** — no tool takes a `leg` param. The
human owns live feel (masters, knob overrides), the deck
(**promote/pull**), preview source, and probe thresholds — deliberately NOT
tools, and **no agent `promote`, ever**: the operator flipping to the UI is
the human gate to the projector. Settled with Xander (2026-11-22): agents work
**only in cue mode**: they make shaders, effects, looks and deliveries (decks,
picker groups, design-leg proposals) and never write anything on the wall.
The live leg (fires, TAKE, the mixer, live dials, masters, BPM) is the
operator's by hand, so **no agent tool for any of it**, not even one that
only cues a tile, a mute or a tempo. Agents *see* the wall's mixer, held knobs
and masters read-only in `get_scene_context`. And chat is for the *next* look,
never for timing to the music: a turn (read, write, probe) takes seconds, so
the agent surface is built to line things up ahead and never to hit a beat.
**One exception (Xander, 2026-12-29):** a night he hands to an agent with the desk's AGENT switch.
Its `vj_*` tools play the wall through the app, not over this WS
([mcp-server.md](mcp-server.md) "The VJ's seat"); the authoring tools here stay on design.

**Facet taxonomy** — one vocabulary for read scope, write verbs, and change
tags: `regions` (backed by `pack.info`), `layers` (`scene.getState` +
splice + `scene.load`), `effects` (`effect.describe`/`effect.upsert`),
`drivers` (one-shot `drivers`/`audio` telemetry frames). Tool surface: one
read (`get_scene_context {scope?, depth, ids?, since_rev?}` — unscoped
digest is the orient call; `full` requires a scope; single-effect full depth
includes WGSL via `effect.describe {name}`), facet-bound writes
(`upsert_layer`/`set_params`/`remove_layer` as read-splice-CAS, `upsert_effect` —
which naga-validates before writing — and `set_groups`/`set_labels`). Looking
is the hub's `view_media` (`layer:`/`effect:`/`design` refs render offscreen
with `--still`, §2.12), so no agent tool subscribes to `preview`. `effect.remove`, `wgsl.validate` and whole-scene
`scene.load` stay engine RPCs for the app; their agent tools were removed
2026-10-26 ([mcp-server.md](mcp-server.md) "Agent surface vs the app"). Every read is
**self-contained** (status header incl. "engine unreachable since \<ts\>" +
recent changes ride along); author replies carry the probe verdict **as an
image content block** — write → see → fix without touching the projector.
Clips (gig E1d): the `layers` read also lists the project's clips
(`<scene_dir>/generated/*.mov`, newest first, with the region from each
clip's `.meta.json` sidecar) as ready-to-paste `image.clip` paths — read
from this disk, which the MCP and engine share; apply replies surface clip
`warnings` as `WARNING:` lines.

**The engine cluster behind it** (all in `rpc.rs`/`telemetry.rs`/`core.rs`):

- **Rev + epoch + change ring** (`telemetry::ChangeLog`): monotonic design
  rev bumped by every design mutation, boot epoch so a crash-relaunch can't
  make `since_rev` lie, ring depth 32 broadcast on the sticky `changes`
  channel with `changes.list` backfill — one shape, two transports.
- **Actor identity is per-connection** (`rpc::Actor`): `hello {actor}` once
  per session; WS defaults `agent`, Tauri dispatch passes `ui`, engine-
  internal paths (watcher, autosave restore) record `system`. No per-call
  actor params anywhere.
- **`base_rev` CAS on `scene.load`**, checked on the render thread — a
  splice race is a prescriptive one-turn retry, never a silent clobber.
- **Verdict-in-reply everywhere**: `effect.upsert` validates first,
  then (when a design layer runs it) defers its reply through the probe like `scene.load` (see §2.3). No
  author path ever correlates via sticky `hot_reload` replay.
- **Webview reverse-sync**: the webview subscribes to `changes` and, on any
  `actor != ui` entry, re-pulls the affected facet into the Zustand store
  **only** (`App.tsx`) — never into `sceneCommit`'s disk debounce.
- **Persistence — the agent never decides when to save**: every successful
  agent-actor design apply mirrors atomically to
  `<scene_dir>/.wzrd/scene_agent_latest.json` (distinct from the any-actor
  crash autosave); writing agent work into `scene.json` is the operator's
  explicit **ADOPT AGENT SCENE** button in the TopBar (flushes the
  re-synced store through the accept-gated disk path; the watcher echo is
  absorbed by the §3.5 content-equality dedupe).

**Rejected shapes** (don't re-propose): generic `write({scope, payload})`
patch tool; RFC-6902 JSON Patch; overlapping read tools
(`engine_status`/`get_pack`/`get_scene`/`describe_effects` all fold into
scoped `get_scene_context`); whole-scene `set_scene` as the primary write;
embedded-Claude `scene.edit({instruction})`; agent-decided persistence;
per-call actor tagging; author-verdict correlation over sticky telemetry.

### 2.8 Alignment layer: the n-point output warp (§5.14, landed 2026-08-12)

Generalises D9. The operator drags control points until rendered content
lands on the physical surface; the result is persisted per project and
applied by the engine whether or not any UI is running. Four corner handles
by default, extra handles droppable anywhere for local correction.

**Where it sits, and why that placement is not negotiable.** Alignment
describes the *physical install*, like the clip-fade master — so it
applies **after** the promote crossfade and **after** the masters, to the
projector swapchain only. It is engine-wide, never per leg, never
duplicated, never copied on promote/pull, and never touched by `scene.load`,
agent authoring or an effect reload. It is also **not scene content**: no
MCP tool has a verb for it (same scope rule as §2.5). The native preview
stays **unwarped** in Live/Design (§2.6 convention — the calibration
warp only reads right on the wall; their bind groups hold a 1×1 zero dummy
LUT and `render_preview` clears `adjust.w`). Align's **program view** is the
exception: it runs the projector's own uniforms on the real LUT, indexed by
uv (`fs_preview`) because the preview target is never the LUT's size — the
projector's `fs_main` keeps its exact per-pixel indexing.

**The model.** `W(x) = H⁻¹(x) + R(x)`, mapping dest uv → source uv:

- **Base stays projective.** `H` is the exact unit-square→quad homography of
  the four corners (Heckbert). This is the load-bearing decision: fitting any
  scattered-data interpolator (TPS, MLS, mesh) through four dragged corners
  gives an affine-plus-bending fit, not a perspective one — straight edges
  bow and the image never sits flat on a keystoned wall. Every extra handle
  is a *correction on top of* the projective base.
- **Residual is compactly supported.** Wendland C² RBFs, per-handle radius,
  solved by dense LU (N ≤ 64, microseconds). Locality is the point: a
  mid-frame correction must not slide corners you already dialled in. Note
  per-handle radii make the collocation matrix asymmetric, so Wendland's
  positive-definiteness guarantee (uniform σ only) doesn't cover us —
  invertibility here is empirical, which is why solve failure is a
  first-class rejection path, not a defensive afterthought.
- **Two properties the UI leans on.** A handle created with
  `anchor := W_current(dest)` has coefficient exactly zero, so *adding a
  handle is a no-op on the image* (and removing it is free). And each handle
  stores its dest-space offset from `H(anchor)`, so *a corner drag carries
  the extra handles with the content* — rough in corners first, refine later.

**The LUT is the runtime representation, and the extensibility seam.** An
`Rg32Float` texture sized exactly to the projector swapchain holds
`W(x) − x` (the *offset* — zero means identity, which keeps the
disabled/dummy case trivial). It is rebaked only when the alignment changes
or the swapchain resizes: one fullscreen pass encoded into the *existing*
frame encoder as step 0, no extra submit. Consequences:

- Per-frame cost is **one texel read, independent of handle count** — a
  future camera pass with 500 correspondences costs what 4 corners cost.
- **No stale-LUT window**: a resize marks the bake dirty and the rebake is
  encoded ahead of the final pass in the same frame. Do *not* lean on
  out-of-bounds `textureLoad` returning zero — WGSL leaves that
  implementation-defined, so it is not a portable identity fallback.
- Format choice is deliberate for portability (CLAUDE.md `Features::empty()`):
  `Rg32Float` is core-*renderable*, only blending needs `float32-blendable`;
  and the LUT is read with `textureLoad` at exactly one texel per output
  pixel, so `float32-filterable` is never needed either.
- A camera-driven auto-align uploads a dense field straight into this LUT
  with no analytic model, and nothing downstream changes.

**The Y-flip trap.** `warp_bake.wgsl` and `final_pass.wgsl` share
`fullscreen_vs.wgsl` verbatim *including the Y flip*, because a mismatch
renders as a vertically mirrored warp — plausible enough on a wall to cost
an evening. Two GPU-backed tests in `gpu/tests.rs` pin both halves: the bake
matches the CPU model at every pixel, and the final pass samples through it
in the right direction with the right row.

**Files and policy.** `<scene_dir>/alignment.json`, engine-written, atomic
temp+rename, debounced ~1 s after the last change plus on shutdown (same
`session::touch` mechanism as the sidecar), gitignored. Boot precedence:
the file, else a one-time migration from the legacy calibration matrix,
else identity. Migration direction is the easy thing to get backwards — the
stored matrix is the old shader's **dest→source** map while corners are
*dest positions of source corners*, so migration applies its **inverse** to
the unit square. A file that fails to parse or solve degrades to identity
with a warning rather than failing the boot.

**The background is a light source.** `background` paints dest pixels whose
source falls outside the composite. Any non-black value floods the physical
surface and breaks the additive thesis — it is an alignment aid, not a show
setting, and it persists, so the Align tab shows a warning pill for as long
as it is set.

**Test patterns** (`alignment.setTestPattern`) substitute a generated
pattern for the composite **in source space**, so it warps with the content
and reveals misalignment against physical edges. Runtime-only and never
persisted, so a restart can't leave a grid on the wall.
The exception is **`white`** (2026-10-16, for the show-setup wizard's lit
photo): the whole projector raster at full white — no warp rect, no fit,
no masters, no background — decided at the very end of `shade()` (after
the samples, so they stay in uniform control flow). The photo has to show
everything the lens can light, not the currently aligned rect; that full
throw is what `rectify_surface` detects. Mode id 4; the line patterns are
1–3. **`black`** (mode 5, 2026-11-19) is its twin: the whole raster black,
past masters, overlay and background, so the wizard's Photos step can take
the open show's clips off the wall (the ambient photo) without touching the
show. Pinned by `white_and_black_cover_the_raster_past_the_warp`.

**Output transform: flip + fit** (2026-10-15). Three flat fields on the
document — `flip_h`, `flip_v` (bool, default false) and `fit`
(`"stretch"` default = the old behaviour \| `"fit"` letterbox \|
`"fill"` crop); serde defaults, so older files load unchanged and an unknown
`fit` degrades to stretch. They describe the **projector**, not the warp:
they apply even with `enabled: false` and survive `alignment.reset`. Order
in `fs_main`, per output pixel:

1. **Flip first, in dest space, before the LUT lookup** (integer mirror
   `x → W−1−x` for the texel, `u → 1−u` for the uv). The projector mirrors
   its input, so wall position = M(output pixel); flipping here keeps the
   LUT, the corners and the Align canvas in **wall space** — toggling a flip
   never disturbs the operator's alignment.
2. Warp as before (LUT → warp-source uv `s`).
3. **Fit after the warp**: the composite occupies a centred rect inside
   warp-source space (`alignment::fit_rect` — composite vs swapchain
   aspect, rebuilt on the CPU each frame into the `fit` uniform), composite
   uv `c = (s − offset) / scale`; outside it gets `background`, like any
   out-of-source pixel. Test patterns are generated in composite uv, so they
   land inside the rect.

Align's **program view** (`fs_preview`) applies fit but **not** flip — it
shows wall space, like the canvas drawn over it. The leg previews pass the
identity transform. Pinned by GPU tests in `gpu/tests.rs` (`flip_h` before the
warp puts a translated image's background on the opposite side; letterbox
bars; program view fit-not-flip).

**Output edge fade.** `edge_fade` on the same document: how far the image takes
to reach full brightness from where it stops, as a fraction of
`mean(width, height)` (`FinalPassUniforms::with_edge_fade` turns it into uv
widths, equal in pixels on both axes). A per-pixel gain in `final_pass.wgsl`'s
`edge_gain`, so nothing is resampled and the image isn't scaled. Rules an edit must
keep:
- **It fades where the light stops, not just the raster:** per axis, the nearer of
  the raster's edge and the content rect's (warp-source uv inside `fit`), so pulled-in
  corners and letterbox bars fade too. Per-axis min, not a product of the two, or
  the unwarped case (both coincide) would get its ramp twice
  (`gpu::tests::edge_fade_follows_the_content_rect_inside_the_raster`).
- **The curve is even to the eye:** an S in encoded values, decoded with gamma 2.2,
  applied to the linear light the pass writes. An S in linear light needs about three
  times the width for the same soft edge, which is image lost. The mask-atlas region
  fade can't copy this: its 8-bit linear slices would band at the dark end.
- **Clipped before it's scaled**, since the projector can't emit the composite's
  overdrive and fading it would pull the ramp toward the edge on hot content.
- **Test patterns and `background` stay unfaded:** the line patterns exist to show the
  source rect's edges and white the full throw; both are install aids
  (`gpu::tests::edge_fade_leaves_test_patterns_alone`).
- **The leg monitors show it too**, sized on the composite: with the output off they
  are the only way to judge the slider. Not in the JPEG `preview` channel or Studio's
  file preview.

**Control surface.** All three verbs are inline — a drag must not queue
behind the render thread and none of them rebuild a plan. State lives behind
a small mutex in an `Arc<AlignmentState>` shared with the render thread;
writers clone a snapshot out and never hold the lock across work (§1b).

**UI (the Align route, ⌘3 — in the ⚙ Setup menu, not a tab).** SVG over dest space padded ~20% on every side,
because handles are routinely dragged off-screen; canvas units equal
projector pixels so an arrow-key nudge is exactly one output pixel (⇧ = 10)
— the last millimetre of physical alignment, and the one thing a mouse
cannot do. Gestures: drag a handle to move it; **drag inside the quad to pan
the whole image** (a plain corner write, so the extra handles ride along via
the corner-carry rule and nothing reshapes); **click the outline to drop a
handle on the edge** and drag it in the same motion; arrows nudge the
selection, or pan the quad when nothing is selected. Right-click
adds/removes handles and edits radius; corners get **Reset corner** only
(they are structural — removing one would destroy the projective base).

**Edge handles are not extra corners** — only four points can define the
projective base. They are ordinary RBF handles that *start* exactly on the
edge (the click snaps to the drawn boundary, and the engine's no-anchor rule
then anchors them on the source edge), so pulling one bends that side to
follow a wall that isn't straight. Their reach is the handle radius like any
other, and being radially symmetric they pull some interior with them; that
is the honest capability, and bezier edges stay deferred.

**What the canvas draws is the real field.** A source-space grid is mapped
through the model and drawn where it actually lands, evaluated in
`state/warpMath.ts` from the **engine's own solved coefficients** — which is
why `weights` rides along on the alignment payload as read-only derived
state. Re-solving in the UI would have been a second solver and a guaranteed
drift between what the operator sees and what the projector does. The
image under the grid is the native **program view** (§1b): the projector's
exact final pass, local corrections and test pattern included, dimmed, in a
`<NativeSlot>` over the projector rect — image and grid now agree. Without
the underlay (browser, `WZRD_PREVIEW=window`) it falls back to the
`preview` JPEG placed with a CSS `matrix3d` from the corner homography, which
cannot express local corrections (the label says so). Before the grid
existed, dragging a handle changed nothing visible in the UI at all, which
read as a broken feature.

Commits go through `state/alignment.ts`, **not** `sceneCommit.ts`: this is
not scene content, and the engine owns persistence outright, so there is no
save button and no adopt step. Optimistic local state is per-facet, which is
what lets a corner drag keep local corners while accepting the engine's
carried handle positions in the same echo.

**Known caveats** (from the plan's risk list; revisit only if dogfooding
bites): extra handles *can* pull corners — the projective base is exact only
where no residual support reaches, and the default σ = 0.35 reaches a corner
from a quarter of the way in. Fix by shrinking the radius or re-dragging;
if it turns out to bite regularly, pin the corners with four zero-residual
basis functions rather than growing machinery. Folded warps (dragging
handles past each other) are **allowed** — the operator sees the mirroring
immediately on the wall, and fold prevention would cost more than it saves.

**Deliberately not built:** camera-driven auto-alignment (the hooks are the
dense-field upload path and the test patterns; the loop itself is an
external script against this same WS surface, next to `wzrd/align.py` which
already does homography estimation from photos), multi-projector / edge
blending, soft-edge masking, per-region warp, bezier edges.

Headless verification lives in `render-core/tools/align_drag.py` — corner
sweeps, a live handle demo, and `--verify-isolation`, which asserts
`alignment.json` comes out byte-identical across a `scene.load` + `pull`.

### 2.9 Frame profiler: `perf` channel (perf-monitor PM1 2026-10-10, PM2 GPU timing 2026-10-12)

`fps`/`frame_stats` time mark-to-mark, so a 2 ms and a 15 ms frame both read
"60". `perf.rs` times what the frame *spends* its time on and reports
**headroom = 1 − max(cpu.work p95, gpu.total p95) / 16.7 ms** (fixed 60 Hz
budget, because every gig gate is phrased at 60 fps; the engine does read the
output display's refresh, `set_output_refresh_hz`, but only the probe's refuse
limit and slack check follow it; CPU-only when
`gpu` is null). `fps`/`frame_stats` are untouched
(§3.2's honesty contract).

**`perf.load`** is the same comparison on a short window, for watching a
change land (the TopBar load meter): `ratio` = max(CPU work p50 over the
newest 120 frames, GPU total p50 over the newest 120/`every` samples, ≥ 4)
÷ budget, `peak` = the same with CPU p95 / GPU max, `by` = the side that
sets it. Headroom's 5–10 s p95 windows rise in ~1 s but take ~10 s to fall;
`load` moves within a couple of emits both ways. Pinned in
`gpu_columns_fill_and_headroom_takes_the_busier_side`.

- **Stages** (`perf::Stage`, fixed enum, no strings in the hot path):
  `inbound.cmds`, `inbound.watch`, `inbound.probe`, `inbound.misc`,
  `telemetry`, `acquire` (wait — first in `redraw`, see §4 #9),
  `tick.live` (incl. transport step + promote machine), `tick.design`,
  `tick.feeds` (§2.11), `encode`, `submit` (incl. handing clip slots back), `present`,
  `preview.present`, `preview.jpeg`, `led_out` (§2.15, nothing while the link is off), `pace` (wait),
  **`host`** — render-thread time *between* Core calls (winit dispatch,
  TauriHost's size/occlusion polling). `cpu.work = Σ stages − acquire − pace`.
  Each host entry point (`poll_inbound`, `pace_frame`, `redraw`,
  `render_offscreen_frame`) opens with `perf.enter()`, which charges the gap
  since the last span to `host`, so the stages tile the whole frame interval;
  `frame.unaccounted` (interval − Σ stages) is the coverage check — measured
  ≤ 0.015 ms p95 on the smoke scene. **A new cost path adds a stage** (not a
  span inside an existing one) and a matching `Stage::name`.
- **Hot path:** `begin`/`lap`/`end` are clock reads into a fixed array; one
  ring-slot write per frame; atomics only. Allocation, sorting, JSON and the
  registries' mutexes run at the 2 Hz emit inside the `telemetry` stage.
  Measured cost: ~0.7 µs/frame hot path + ~25 µs per aggregate (~1 µs/frame
  amortised) — `cargo test --release perf_overhead -- --ignored --nocapture`
  replays it. `--perf off` (CLI; the Tauri host passes `On`) removes it.
- **Side probes** (process-global, lock-free): each owned thread
  (render, `clip-decode:*`, `ws-conn-*`, `osc-recv`, `engine-telemetry`)
  samples its own `CLOCK_THREAD_CPUTIME_ID` ~1 Hz via `perf::ThreadCpu`
  (`#[cfg(unix)]`; null elsewhere; a slot unsampled > 3 s reads 0 — it's
  parked). `perf::ClipStats` per clip stream: decode ms (decoder thread),
  **stale frames** — wanted frame ≠ the one in the texture after the upload
  decision; a native-rate repeat (`current == wanted`) never counts — and
  ready-queue depth. Streams that never decoded (the idle design copy) are
  counted in `clips_idle`, not listed. `count_telemetry` counts bytes where
  they're already serialized: `ws.rs` (per notification) and the Tauri
  `telemetry_loop` (`json_len`, the webview hop).
- **Latency:** `knob_submit` (`param.set`/`master.set` stamp the oldest
  pending write in `Shared`; the tick picks it up, the submit resolves it
  — ≈ 1 frame since the tick runs after `acquire`, §4 #9),
  `rpc_queue` (`EngineCommand.queued_at` → handled), `osc_age`
  (`AudioFeatures::packet_age_ms` at tick — engine-local clock, not epoch).
- **Process (1 Hz):** CPU % (`CLOCK_PROCESS_CPUTIME_ID`), RSS (macOS
  `proc_pidinfo`, Linux `/proc/self/statm`), wgpu live counts per type
  (`Instance::generate_report`, `num_kept_from_user` — the leak signal) and
  **`gpu_mb`, an inventory** summed from descriptors at sample time
  (`GpuContext::owned_bytes` + every plan image's `ImageSource::gpu_bytes` +
  the preview readback buffer; swapchains estimated at 3 images) — not a
  create-site counter, so a leaked resource shows in the counts, not the MB.
- **Dropped:** presented frames with interval > 1.5× budget (window + total).
  This *is* the output's "late" count; there is no separate `frame.late`.
- **Frame-watch: what the operator's screen gets.** The output numbers say
  nothing about the laptop UI. `perf.preview` = native-preview present
  intervals on the **surface path only** (the bench's offscreen preview never
  presents): `{hz_target (the gate, null = ungated), hz, presents, interval
  {p50,p95,max}, late, gaps_100ms}` over the last ≤ 150 presents (~5 s at the
  app's 30 Hz `UI_REFRESH_HZ`), plus monotonic `presents_total`, `late_total`,
  `gaps_100ms_total` for diffing. `late` = interval > 1.5× the gate's target
  (ungated: the 60 Hz budget). `null` when nothing presented in the last 1 s.
  Visibility changes and a new surface reset the clock, so a hidden stretch
  is never one long interval (`preview_intervals_judge_late_against_the_gate_and_count_gaps`).
  `perf.snapshot` (not the channel) also carries `ui.webview`, the webview's
  own `perf.ui_report` (§2.3): `{fps, interval {p50,p95,max}, over_25ms,
  over_50ms, over_100ms, stall_max_ms, stalls_over_50ms, visible, age_ms}`
  per 1 s window — rAF intervals plus main-thread stalls as a 50 ms timer's
  drift (WKWebView has no longtask API). Reader: `scripts/frame_watch.py` (§2.10).
- **Spikes:** interval > `trigger_ms` (default 33.3) after the first 60
  frames freezes that frame ± 5 neighbours (stages + `ran: {cmds, reloads,
  probe_steps, clip_opens, rev}`) → sticky `perf_spike` + one `warn` log
  line. At most one capture per 2 s; the rest are `suppressed`. An
  offscreen (occluded / output-off) frame is judged against `trigger_ms` +
  its own 33.3 ms pace, or every paced frame would read as a spike.
- **GPU passes (PM2, `gpu_timing.rs`).** `perf.gpu = {every, frames,
  skipped, total: {p50,p95,max}, passes: {<pass>: {p50,p95,max,n}}}` — passes
  `warp_bake`, `feeds`, `composite.live`, `composite.design`, `final`, `preview`, `photo_bake`,
  `stages`, `memory`, `slots`, `soft` (layers' soft images, §2.4), `post` (each: first leg running any), `prepare` (one bake tile, both legs'), `led_out` (§2.15, its own submit, charged like `preview`), `probe` (`perf::GpuPass`), listed only if they ran in
  the window (~10 s of samples). `collect_frame` charges each main pass from the end of
  the one that ran before it, **by begin stamp**, not by `GpuPass` order (stages and memory
  run before the composite but sit after it; enum order charged them 0,
  `passes_are_charged_in_the_order_they_ran`). The `written` mask is a `u32`: one pair per
  pass except `probe`, which has none: the probe times itself and credits `note_probe_ns`. How it stays zero-impact, and why each choice:
  - **Sampled, 1 frame in 30 by default** (`--gpu-timing N`, Tauri host
    `WZRD_GPU_TIMING`; `0` = off, `1` = every frame). A timed frame costs the
    render thread at most **~73 µs** (measured when Metal's query reset still
    opened a blit encoder ahead of every pass with `timestamp_writes`; that
    reset is a no-op now, so re-measure before quoting it), plus the
    resolve/map. Every-frame timing measurably raised `encode`/`submit` p95
    (~+0.2 ms); 1-in-30 is ~2.4 µs/frame amortised, keeps timed frames < 5 %
    (so they never move `cpu.work` p95), and matches the 2 Hz emit.
    `cargo test --release perf_overhead -- --ignored --nocapture` reprints
    both numbers.
  - **Only existing passes carry timestamps.** Clip **uploads are untimed**:
    `write_timestamp` outside a pass needs `TIMESTAMP_QUERY_INSIDE_ENCODERS`,
    and on Apple Silicon (no blit-boundary sampling) wgpu-hal's Metal backend
    then opens a dummy blit encoder + fill per sample
    (`wgpu-hal-22/src/metal/command.rs::enter_blit`). Live uploads therefore
    sit outside `total`; design uploads land in `composite.design`.
  - **Never blocks.** Frame N's queries (main and preview submits; the probe reads back its own) are
    resolved by frame N+1's main encoder, `map_async`ed after that submit,
    and read once the callback fired — `queue.submit`'s own maintain fires it,
    no extra `poll`. 4 slots; a sampled frame with every slot in flight is
    skipped (`skipped`). Nothing allocates per frame; ticks → ms at the 2 Hz
    aggregate.
  - **`total` = Σ per submit of first-begin → last-end**, not first-to-last
    over the whole frame (that would count the `acquire` vsync wait between
    the probe and main submits). It's the budget truth.
  - **Main-submit passes are charged `end − max(begin, previous pass's
    end)`**, so they tile `total`. Raw stage-boundary stamps overlap on
    Apple's TBDR GPU: the final pass's start-of-vertex fires during the
    composite's fragments — raw `final` read 7.5 ms on a scene whose final
    pass costs 0.09 ms. The **preview blit** (own submit, queued right
    behind the main one, samples its composite) is charged from the main
    span's end and adds only that to `total` — raw, it read p50 8 ms in the
    app. `probe` is the pre-flight probe's own GPU samples (it times every
    frame with its own queries, §2.6), credited to the sampled frame they land in
    (`GpuTimer::note_probe_ns`).
  - **A timed frame runs alone on the GPU.** Otherwise its first pass's
    span counts the previous frame's tail (the app read `composite.live`
    p95 14.4 ms, `gpu.total` p95 29.8 ms — negative headroom at a steady
    60 fps). Offscreen, `wait_turn` drains before acquire (§2.10); on a
    window `GpuContext::drain_before_timed_submit` polls `PollType::wait_indefinitely()`
    right before the main submit (after encoding, so it waits only for
    what's left; charged to `acquire`). Untimed frames never wait. Verified on a
    visible window 2026-10-12: app `gpu.total` p95 7.4 ms at 60 fps,
    interval p95 17.50 ms with timing on and off, 0 window drops; `preview`
    reads 0.0 (p50 and max).
  - **Metal quirks handled:** a pass with no draws gets no end-of-fragment
    sample (empty composite → dropped for that frame; a frame with nothing
    sane isn't a sample). One query set per slot, resolved whole on Metal (one
    blit rather than one per pair); other backends resolve per written pair
    so Vulkan never reads an unwritten query.
  - **Read GPU ms knowing the clock.** Apple GPUs downclock when lightly
    loaded: the smoke scene's composite reads ~7.5 ms at 60 fps (GPU ~45 %
    busy) but ~3.4 ms when the engine runs uncapped. At 60 Hz, `gpu.total`
    is honest about *this* frame but pessimistic as a capacity number — the
    GPU clocks up before it runs out. PM3's uncapped bench is the
    capacity measure.
  - **E2 hook:** `Perf::gpu_pass_recent(GpuPass::CompositeLive |
    CompositeDesign, n)` → p50/p95 over the newest n samples — per-leg GPU
    cost that a TAKE crossfade (both legs rendering) doesn't inflate.
- **Consumers:** TopBar `LoadMeter` (`perf.load`, operator-ui.md); Debug room → "Performance (frame profiler)" panel
  (`routes/Debug.tsx` `PerfPanel` incl. `GpuTable` + a "gpu total" stat;
  types `PerfPayload`/`PerfGpu`/`PerfSpike` in `api/ipc.ts`, store
  `perf`/`perfSpike`, `perf_spike` hydrated from `lastPayload`). The
  regression gate is §2.10; the graphed panel and `perf.profile` are PM4 in
  [../TODO/perf-monitor.md](../TODO/perf-monitor.md).

What it showed on day one (2026-10-10, M2): smoke scene headroom ~0.93
(work p95 ~1.2 ms); fixture-a with two HAP clips decodes in ~0.1 ms p95,
0 stale. Two real findings are logged in §4 (#9, #10). PM2 (2026-10-12,
release, 60 Hz presenting): **the GPU, not the CPU, sets the headroom** —
smoke `gpu.total` p50/p95 7.7/8.7 ms vs `cpu.work` p95 ~1.7 ms → headroom
~0.48; nine layers incl. five HAP clips 8.3/9.4 ms. `composite.live` is
nearly all of it (the four procedural effects; one `silk` layer alone
~2.6 ms); `final` ~0.1 ms. GPU timing on (1-in-30) vs off: `cpu.work` p95
and interval p95 within run-to-run noise.


### 2.10 Perf bench + gate: `--bench`, scenarios, `perf_gate.py` (perf-monitor PM3, 2026-10-12)

The regression check every engine change runs (rule in §6). Three parts:

- **`render-core --bench <scenario.json> --bench-out <report.json>`**
  (`bench.rs`) — a third host beside `WinitHost` and TauriHost: no window,
  no surface. `main.rs` routes `--bench` to its own grammar (`BenchArgs`),
  so the engine `Cli` the Tauri host builds stays untouched.
  `Core::with_topology(cli, two_leg)` picks the §5.6 topology without a WS
  server (scenarios default to two legs, like the operator app);
  `Core::init_gpu_offscreen(w, h, vsync_hz)` builds
  `GpuContext::new_offscreen` (adapter with `compatible_surface: None`,
  final pass into a `Bgra8UnormSrgb` texture at the scenario size, default
  1920×1080). The host then runs the normal `poll_inbound` → `pace_frame` →
  `redraw` contract; `redraw` goes through `GpuContext::acquire_output` /
  `present`, which on a window are exactly the old swapchain calls.
  Offscreen, **`acquire` is the backpressure** (a wait, not work): ≤ 2
  submits in flight (the wgpu default swapchain depth; the projector's is 1, §4 #9), and `--paced` /
  `"paced": true` adds a virtual 60 Hz vsync on a fixed grid. Uncapped is
  the default — it measures *cost*; paced is for latency/jitter and stale
  clip frames, which are judged at the show's rate.
- **GPU timing in the bench: 1 frame in 4, each timed frame alone on the
  GPU** (`--gpu-timing`, default `DEFAULT_BENCH_GPU_TIMING` = 4; the
  offscreen output drains the queue before a frame `GpuTimer::recording()`
  says is sampled). Measured why: with two frames in flight Apple's GPU
  starts a frame's first pass while the previous one still draws, and the
  per-submit span counts that wait — smoke read 3.9 ms at two in flight,
  6.4 ms at three, **2.4 ms isolated**, at the same 2.6 ms/frame
  throughput. Draining *every* frame instead lets the GPU idle and
  downclock (4.5 ms). Untimed frames keep the queue full, so the GPU stays
  clocked up. `GpuTimer` itself is unchanged (the getter is read-only); a
  timed frame still costs the render thread ~0.07 ms (§2.9), a constant
  baselines compare like with like.
- **Report** = `Perf::bench_report()`: the Tier-A aggregate over the
  *whole* measured window (`Perf::bench_begin` keeps every `FrameRecord`,
  `GpuFrame` and latency sample — the live rings hold ~5 s), plus clip
  totals (`perf::STALE_TOTAL` diffed over the window, worst decode p95,
  `decodes` + `decode_ms` = frames decoded / decode-thread ms, all streams),
  wgpu resource counts at window start/end, per-method RPC round-trips
  (n, errors, p50/p95/max, skipped), subscriber message counts, and
  machine info (adapter, backend, OS, build profile, git sha + dirty).
- **Teardown never hangs.** After the measured window the timeline is
  cancelled and the worker's queue closed; the host keeps rendering
  (unrecorded, ≤ 10 s) until the worker and every side thread have
  *exited* (`JoinHandle::is_finished`), because they block in
  `rpc::dispatch` on a render-thread reply. A thread still blocked then is
  detached, never joined, and counted in `teardown.stuck_threads`
  (`actions_unfinished` = RPCs left without a reply); the report is written
  before `drop(core)`, and a watchdog exits the process (code 3) if engine
  teardown takes > 20 s. Never key a join on a request counter: an orphaned
  bench once sat 1h43m in `join` on a worker still waiting for its reply.

**Scenario format** (`render-core/perf/scenarios/*.json`; scenes and
fixtures in `perf/scenes/`): `{description, scene, size?, warmup_frames?,
frames, paced?, two_leg? (default true), alignment?, audio?: {lmh,
onset_hz}, subscribe?: [channel], preview?: {size, params}, actor? ("ui"),
timeline?: [...], gate?}`. `preview` holds a native preview slot visible
for the whole run on an offscreen target (`params` = `PreviewParams`).
Paths are relative to the scenario file. Timeline entries are `{at_frame,
method, params, every_frames?, count?}` (frames count from the first
warm-up frame) or `{at_frame, hz, method, params}` (a background thread at
a fixed rate — knob storms); they go through `rpc::dispatch` from a worker
thread, exactly like a WS connection, so they exercise the real `promote` /
`param.set` / `scene.load` paths. Param directives: `{"$alt": [a, b]}`
(by repetition), `{"$scene": file}` (staged scene JSON string for
`scene.load`), `{"$file": file}` (text, e.g. WGSL), `{"$json": file}`,
`{"$path": file}` (absolute path string, e.g. for `preview.file`). Any other one-key `$` object is an error, not data.
`--ws-addr` also serves the real WebSocket surface, so a raw client can drive a
windowless engine (`scripts/feed_ws_check.py`).
`audio` feeds the engine's own OSC listener on a free port (the real ingest
path). `gate` is read only by the gate script. **The scene is staged**
into a temp dir first (scene + a copy of `effects/` + optional alignment;
pack and `image.clip` paths made absolute; never `session.json` or
`.wzrd/` drafts), so a bench never writes into a real project.

| Scenario | Guards | Mode |
|---|---|---|
| `idle` | fixed floor: final pass + identity warp | uncapped |
| `smoke` | today's typical scene (`examples/phase3_smoke`) | uncapped |
| `layers-heavy` | 40 built-in layers, audio pinned to 1.0 over OSC | uncapped |
| `clips-7` | seven 1080p HAP clips: decode, **stale = 0** | uncapped |
| `clips-7-dxv` | the same seven on DXV: its unpack costs about 1.5× Snappy's | uncapped |
| `fabric-7` | the gig layout: seven small regions (synthetic `perf/packs/fabric7`) × library waveWarp/edgeGlow on HAP clips — the §2.4 region scissor | uncapped |
| `take-crossfade` | clip-set swap TAKE every 2 s (scene.load → promote 400 ms) | paced |
| `probe-load` | `take-crossfade`'s legs while each scene.load brings an effect never measured (library + bundled, cheap to heavy; `perf/scenes/probe-load/`): the pre-flight probe on the wall, `inbound.probe` p95 < 1 ms, nothing dropped; the bench log carries each verdict | paced |
| `clip-fade` | the whole clip set changes on design every 2 s, fading 1 s in luma mode: 14 decoders at the peak | paced |
| `seamless-4` | four 1080p HAP seamless loops, fade at its cap so every frame blends: two decoders + two taps per clip, **stale = 0** | uncapped |
| `ui-rate` | smoke + a DESIGN preview at 30 Hz: live 60/s, design 30/s (`gate.composite_hz`) | paced |
| `warp-64` | 64-handle alignment + `alignment.set` every 4 frames (rebake) | uncapped |
| `overlay` | smoke + `overlay.set` on: the §2.13 image's read in the final pass | uncapped |
| `led-out` | smoke + the §2.15 LED link on (to a discard port): the colour tap's two passes, submit and readback every frame | paced (uncapped, the 10 ms capture floor would skip most frames) |
| `wall-correction` | smoke + the Wall correction master at 1: one read of the small blurred reflectance per output pixel | uncapped |
| `effect-clicks` | the warm-up prepares the catalog, then a click every 0.5 s: applies in about a frame, no stall, no probe. Its scene folder pins a four-effect catalog (`perf/scenes/effect-clicks/effects/`, links into `library/effects`): each warm-up test takes ~1 s, so the full library (63 effects) is still warming at 8 ms a frame inside the measured window | paced |
| `edit-churn` | 300 × `effect.upsert` + 300 × `scene.load`, single leg: resource counts flat, rebuild ms | uncapped |
| `preview-remote` | a `preview` subscriber as design's only consumer (JPEG readback; design renders on capture frames only) | uncapped |
| `preview-clips` | `clips-7` + a `preview` subscriber: a clip-drawing design leg renders on capture frames and is fed between them, **stale = 0**, JPEG ≈ 15 Hz | paced |
| `preview-design-clips` | four 1080p DXV clips on both legs + a DESIGN preview at 30 Hz (working a cue): design renders 30/s and is fed between (`gate.composite_hz`), stale tracked | paced |
| `prepare-preview` | smoke + the stage's PREVIEW offscreen slot on the wall photo, dark↔lit at 0.5: no `photo_bake` after warmup, `preview` at a plain photo's cost | uncapped |
| `studio-preview` | `clips-7` on LIVE + the Studio monitor (offscreen 960×540 slot, `file: true`) playing an 8th 1080p HAP clip via `preview.file`: LIVE 60 fps, **stale = 0**, no design leg | paced |
| `stage-source` | one full-canvas chain stage read back by the layer's effect: the price of a generator through an effect | uncapped |
| `feed-cue` | a seven-clip, two-shader piece cued every second while another plays through a reader: the cue's stall on the render thread (`worst frame work`) | paced |
| `feed-go` | a turn change every 2 s, fading 1 s in luma: 14 decoders and both pieces drawing into the target | paced |
| `feed-fx` | a real clip effect on the reader over a busy piece: the price of the target, its pass and the effect | uncapped |
| `knob-latency` | `param.set` at 100 Hz → knob→submit p95 | paced |
| `capacity-clips`, `capacity-clips-dxv` | info only: largest N clip layers (HAP, DXV) with headroom ≥ 0 and no stale | uncapped |
| `clip-energy` | `clips-7` + one `clip.energy` driver per clip: a table lookup per param per tick | uncapped |
| `surface-reads`, `surface-reads-control` | an effect reading the wall eight times per pixel on every region, against the same arithmetic with no reads: within noise | uncapped |
| `surface-bake` | `surface-reads`' scene while `maps.json` is rewritten three times: the maps reload on a worker and land one layer per frame, no frame over the steady band | uncapped |
| `surface-maps`, `surface-maps-off` | five generators in their costliest surface-map mode at `map_amount` 1, against 0: what raising it costs | uncapped |
| `surface-maps-clips`, `surface-maps-clips-off` | the same on two heavy clip effects (neon Shape, acuarela Grain) over HAP clips | uncapped |

Clip scenarios read four 3 s 1080p30 clips per codec (`gate.media`) with grain (≈ 1 MB/frame,
so the decoder does real work) that the gate encodes once into
`render-core/perf/.media/` (gitignored, like `perf/.work/`). **A new cost
path adds or extends a scenario in the same change.**

**`scripts/perf_gate.py`** (`uv run`, stdlib only): `cargo build
--release`, builds the example pack if missing, runs the scenarios,
compares with `render-core/perf/baselines/<adapter>__<hostname>.json`
(committed; `apple-m2__xanders-macbook-pro.json` is the first), prints one
table (scenario × metric, baseline → now, Δ, verdict), exits 1 on FAIL.
Budgets and thresholds are named constants at the top of the script. The
absolute budgets there are still marked as proposals awaiting Xander's
confirmation, yet a breach FAILs the gate today.
Two tiers: the default **quick check** (smoke, clips-7, knob-latency, or the
named scenarios; 2 runs, paced ones 1 run of at most 300 frames) and `--full`
(3 full-length runs; without scenario names the whole suite, which needs
`--why`).

**Sharing the machine with other agents.** Several agents running the whole
suite at once slowed each other's GPU numbers by 2–3×, read as regressions,
and sent agents chasing them. Now the gate coordinates by itself, with no
daemon: state lives in `~/.cache/wzrd-perf/` (outside the repo, so worktrees
share it; `WZRD_PERF_STATE` moves it), the lock is `scripts/perf_lock.py`.

- **One GPU lock, a `flock`**, so a dead holder can't leave a stale lock. It's
  taken per scenario, and a full gate pauses when someone waits, so a quick
  check waits for one scenario at most. `run_bench` runs only under it.
- **A second lock queues whole-suite gates, taken before the build.** A waiter
  builds the tree as it is when its turn comes, then reuses what the gate ahead
  measured on that binary: a pile-up costs at most one extra gate, and it covers
  everyone's edits.
- **A pass is stored per binary hash + scenario file + assets** (`ASSET_DIRS`:
  a shader in `library/effects` isn't in the binary) and re-judged against the
  current baseline. Only passes are stored. A full pass also answers a quick
  check, never the other way round. `--fresh` bypasses it.
- **It measures a private copy of the binary** (`bin/<hash>/`), so another
  agent's cargo build can't swap it mid-run.
- **Second look on a FAIL.** The binary and the scenario's last-green binary
  run interleaved (ABBA) so both eat the same load; a row where the current
  binary isn't worse than green by the gate's own rules becomes **NOISE**, which
  doesn't fail the gate. **Why green is only valid with the same scenario and
  assets hash:** a slower library shader slows both binaries equally and would
  read as NOISE. Without a comparable green it's a plain re-run, and if the
  machine was busy any row still high is **UNSURE** (exit 3, no verdict).
  Crashes, RPC errors, resource growth and rate-cap rows are never downgraded:
  load doesn't explain them.
- **`--update-baseline` refuses from a busy machine** (a stray bench, median
  load > 8, or GPU > 50 % between benches; `--allow-noisy` only when Xander
  says so), and re-reads the baseline just before writing so a parallel
  update isn't lost. The GPU reading waits up to 4 s to settle
  (`settled_pressure`): ioreg's utilisation trails real work, so a reading taken
  right after the gate's own previous bench saw that bench (96 % on an idle M2)
  and refused every multi-scenario baseline.
- **Trap: a bench started by hand bypasses all of this.** Wrap it in
  `perf_lock.py run -- …`, as `ab.py` does per A/B pair. The footer lists
  renderers it saw outside the lock. `uv run python test.py perf_gate` pins the
  verdicts, the reuse and BUSY on a fake engine.
Choices the measurements forced, all on 2026-10-12 with other agents and
Chrome on the machine:

- **CPU/GPU costs take the best of the 3 runs, latency and counts the
  median.** Noise only adds time; a median of 3 still flapped (smoke
  `cpu.work` p95 0.15–0.39 ms run to run).
- **Regression = > 15 % and > 0.5 ms for GPU passes, > 1 ms for CPU
  stages, > 2 ms for latency**, stale counts on tracked scenarios
  (> 1.5× and > +10). Every stage/pass is checked; only failures get rows.
- **"No frame > 33 ms" judges render-thread work, not the interval**:
  uncapped, the interval's `acquire` is GPU backpressure, and the desktop's
  GPU stalls ~45 ms for other apps' compositing about one run in five.
- **Each bench run has a wall-clock cap** (`gate.timeout_s`, else 60 s +
  frames at 20 fps): a hung or crashed run is killed and becomes a
  `bench run` FAIL row, and the gate carries on with the next scenario
  (`--update-baseline` refuses to write then). Any run with
  `actions_unfinished` or `teardown.stuck_threads` > 0 FAILs too (a lost
  engine reply). The engine runs under its own default `RUST_LOG`
  (`info,wgpu_core=warn,…` — never plain `info`: wgpu-core logs every
  `Device::maintain` at INFO, ~180 lines/s, which perturbs the timings;
  `fx_gate.py` does the same). The `log` telemetry channel drops
  `wgpu_core`/`wgpu_hal`/`naga` below Warn whatever `RUST_LOG` says.
- > 10 % *and* > 0.3 ms spread prints NOISY. Paced scenarios never judge
  GPU ms (the GPU
  downclocks at 60 Hz, §2.9). No baseline for the machine → budgets only.
- `--update-baseline --reason "…"` rewrites the baseline and appends
  `{date, machine, sha, reason, deltas}` to `perf/baselines/history.jsonl`.
  A scenario file path argument runs that file judged against its stem's
  baseline — how the gate was proven red (a 24-octave `silk` in a scratch
  copy of `smoke`: `gpu.total` p95 2.46 → 8.45 ms, FAIL on budget and
  regression).

The quick check takes ~20 s; the whole suite ~5 min (paced scenarios run in
real time and dominate), and it measures, on the M2 (baseline refreshed 2026-10-12 after the perf pass):
`gpu.total` p95 smoke 2.3 ms, layers-heavy 2.3, preview-remote 2.7 (4.8
before the pass), fabric-7 0.8, warp-64 5.6 (the 64-handle rebake is ~4.1
of it), `knob→submit` p95 ~18 ms (§4 #9; 33.5 before the tick moved), 0
wgpu objects gained over edit-churn, ≥ 64 clip layers held. GPU p95 rows
spread up to ~40 % run to run even on a quiet machine, and the baseline
keeps the best of 3, which is why a FAIL gets its second look before anyone
acts on it. Findings it surfaced are §4 #12.

**`scripts/frame_watch.py`** — the live-app counterpart: no bench, no
lock, read-only. Polls `perf.snapshot` on `:9123` at 1 Hz and logs the
operator-facing numbers (output interval + drops, GPU, native-preview
present rate / late, the webview's fps / stalls, process CPU/RSS/GPU-MB,
§2.9 "Frame-watch") as JSONL, phase-labelled from the last line of a
`--marks` file a driver script appends to, then prints a per-phase summary:
`uv run scripts/frame_watch.py --seconds 120 --out fw.jsonl --marks fw.marks`
(`--summary fw.jsonl` re-prints it).

### 2.11 Feeds: a picture rendered outside either leg

A **feed** is a small `PassPlan` of its own that draws a whole piece (a set of scene
layers) into a canvas-sized texture. An ordinary scene layer, the **reader**
(`image: { feed: "<name>" }`), shows it. That one idea gives whole-piece control for
free: the reader's fader, mute, solo, effect and dials are ordinary layer controls. A
swap touches neither leg's plan, scene JSON or autosave, and both legs sample one
moving texture, so a TAKE crossfades two composites holding the same picture. It knows
nothing about who cues or why (the audience queue on top: [crowd-live-gigs.md](../TODO/crowd-live-gigs.md)).

**Where the code lives:** `feeds.rs` (state, cue, go, per-frame work), `PassPlan::take_over`
(`compositor/fades.rs`) and `drawn_feeds` (`compositor/images.rs`), `GpuContext::feed_target` (`gpu.rs`), `ImageSource::spawn_open_many`
(`video.rs`). `Core` only forwards. Tests: `feeds::tests`. End to end over a raw WebSocket,
judged on rendered pixels: `uv run scripts/perf_lock.py run --label "feed ws" -- uv run scripts/feed_ws_check.py`.

**How a frame goes:** `Feeds::tick` runs after the legs (their readers' draw flags are
this frame's) on **live's** `FrameContext`, so speed, tempo and audio listen apply;
brightness and saturation act in the final pass and need nothing. `Feeds::encode` runs first
in the encoder on both render paths. A feed renders only when a **rendered** leg's reader
draws, so a muted or absent reader costs a tick and no GPU, and no decoder is asked for
anything. Cost: `tick.feeds`, GPU pass `feeds`; a cue's render-thread half lands in `inbound.probe`.

**Why it's built this way:**

- **Cue is off the render thread, both halves.** Shaders go through the shadow device
  (§2.6), then compile on the real one in about 0.5 ms. Clips open on a worker
  (`spawn_open_many`) because `PassPlan::build`'s joined `open_many` was the stall:
  a seven-clip piece's worst frame was 24 ms in line, 6.6 ms on the worker (same load).
- **Its own pending slot,** because `pending_apply` holds one apply and a newer design
  edit supersedes it (`a_cue_has_its_own_pending_slot`). **No engine probe:** the probe's
  test machinery is about entering design; a caller gates a piece beforehand.
- **Go is a pointer swap.** `take_over` moves the old plan whole into the new one's
  `retiring` and its layers enter over `fade_s`, in the clip-fade master's mode, so a
  turn's fade-out is drawn into the target and can't escape a whole-piece effect.
  `begin_clip_fades` isn't used: it diffs layer by layer and would rebuild.
- **A piece starts when it starts to show.** `restart` sets a clip's offset at plan build, and a
  cued plan was built at clock 0, so `take_over` restarts it: clips at their in point and the
  plan's `time` uniform at 0 (`time_origin_sec`; leg plans keep 0, the transport's time). On a
  cut that is the land; with a fade the piece is held there (clips paused at the in point so
  the gate's frame decodes, `time` 0) until its entering fade reaches `ClipFadeSpec::shows_from`:
  at once for most modes, halfway for `multiply`, 60% in for `black`, whose first 60% hides it (`DIP_EDGE`, equal
  to the prelude's `_DIP_EDGE`). Otherwise a 3 s black dip plays the first 1.8 s unseen.
  Drivers (`clock.*`) stay on the transport. Tests: `a_clip_cued_early_starts_at_its_in_point_at_go`,
  `a_black_dip_starts_the_new_piece_when_it_shows`.
- **`reading` is the live leg only,** whatever the output is doing: a draft reader
  renders the feed for the Design preview but doesn't mean anyone is watching the wall.

**Invariants and traps:**

- **Every walk over "the plans" must include a feed's,** and a miss is silent: `tick_legs`,
  `after_submit_legs`, `gc_pipelines` (playing, cued and in-flight, or a pass skips on a
  cache miss: `a_cued_pieces_shaders_survive_a_gc`), `poll_feather_bake`, `gpu_bytes`.
- **`id: null` clears the target,** or KILL freezes the last frame (`cue_go_and_kill_show_on_the_wall`).
- **A piece can't read a feed.** Drawing into a texture while sampling it is device-fatal, and
  `Feeds::encode` holds the target's lock over the plan. Refused at cue.
- **A reader counts as `draws_clips` and `draws_feeds`:** the feed's decoders need a
  per-frame playhead and only a render reaches them (`feed_clips` doesn't), so a design leg
  holding one renders every frame while something shows it.
- **A `go` nobody can see is a cut.** A fade's gate needs the new clips to show a frame, and
  they only decode while rendered, so a faded go under a muted reader would hold the old
  piece until the fader came back (`a_muted_reader_costs_nothing_and_stops_reading`).
- **A piece caught fading in leaves from the level it reached,** or it pops back to full
  (`a_piece_caught_fading_in_leaves_from_where_it_got`).
- **Reader vs direct** matches on hard masks (`a_reader_matches_the_same_layers_drawn_directly`,
  with the plain reader and with the feed on stage 0 of a chain). A feathered union edge reads
  mask², and a reader draws one pass per region, so overlapping masks double: both accepted.
- **Known edges, accepted:** a feed runs on live's clock and a TAKE copies design's clock into
  live, so a bent design clock makes feed clips jump once at that TAKE. Bar quantize never
  fires at speed 0 (as promote). A stuck decoder holds a fade at its gate: the old piece stays
  up, which is the failure mode wanted. The dark photo no longer loads per layer
  (it is part of the surface reads, §2.4, baked off the render thread).

**One layer inside a piece:** `param.set {feed, layer, param, value}` (RPC table, §2.3) and the
channel's expanded piece. Each `layers` entry is `{id, select, effect, params, inputs, stages}`:
`inputs` in `effect.describe`'s shape, so a client can draw dials for a piece's inline shaders,
which are in no catalog; `effect` is `"inline"` for an unnamed one, and no shader source is sent.
`stages` entries have the same fields without `select`. `overrides` is `{<layer or stage id>: {<param>: value}}`,
`param.list`'s shape. A driven dial reports its driver in `params`, not a moving value: the
channel is on-change. A pin stops the driver, as on a leg.

- **Overrides belong to the piece (`PieceKnobs`), not the feed.** A new `go` starts clean with no
  clearing step, and a piece fading out keeps its own (`RetiringLayers::overrides`), or a muted
  layer would pop back for the fade and the next piece would inherit knobs through a shared layer id
  (`a_leaving_piece_keeps_its_knobs_and_the_next_one_owes_it_nothing`).
- **Written inline through `FeedKnobs`, not queued.** `param_override` is a plain Tauri command on
  the UI's main thread, and a queued method there would wait a frame per fader step. So the render
  thread publishes the playing piece's table at each `go`, and the RPC surface validates and writes.
- **A stream of writes re-emits at 5 Hz, the last one always.** A drag writes at 40 Hz and most of
  the payload is static (`the_channel_carries_the_playing_pieces_layers`).
- **`@solo` is refused:** nothing would show that one is stuck. It would work in a piece's plan.
- Pinned on pixels: `a_knob_inside_a_piece_moves_one_layer_and_ends_with_the_piece` (only that layer,
  through a TAKE, gone at the next `go`), `a_knob_with_nothing_to_reach_is_refused`.

---

### 2.12 `render-core --still`: look at a scene without touching the wall

`render-core --still --scene piece.json --effects <dir> --at 0,2.5,5 --out <dir>`. One-shot, windowless, single-leg, its own process and device, so it takes no lock of a running engine's (it still shares the GPU, so a caller runs one at a time, under `nice`). Code: `still.rs`; tests: `tests/still_cli.rs`, which drives the binary as a gate does.

**`still.json` is a contract** (Crowd's Gate reads it). Exit 0 when it rendered, even with warnings; non-zero on errors. It's written on every path where the process survives, and a previous run's is deleted first, so a crash can't read as the old verdict.

```jsonc
{ "ok": true, "stills": [{ "at": 2.5, "path": "<absolute>/still_01.jpg" }],
  "warnings": ["layer \"x\": image ... not loaded"],   // the plan's warnings, + a clip that missed its frame
  "errors": [{ "layer": "dormer_eyes", "line": 12, "col": 4, "message": "..." }],
  "gpu_ms": { "total": 6.2, "passes": { "composite.live": 5.9, "final": 0.3 } },
  "layers": 3, "clips": 2,
  "wall_correction": 0.0,                              // the Wall correction master the stills used (`--wall-correction`, else the scene folder's session.json)
  "warmup_frames": 600,                                // a memory scene: frames simulated from 0, else 0
  "memory_stats": { "<layer or stage id>": { "box": [0.1, 0.2, 0.6, 0.9],   // canvas uv: crop a still to it
      "samples": [{ "t": 0.5, "mean": [r, g, b, a], "max": [r, g, b, a] }],   // every 0.5 s simulated
      "diagnosis": "steady" } } }                      // | "grows" | "dies" | "blew up"
```

**A memory scene simulates (K11).** Its picture depends on every frame before, so for any
layer with `update` the moments are reached by running every frame from 0 at a fixed 1/60
s (the transport is seeked per frame, so `dt` is the step whatever the speed master; the
settle frames before a snapshot don't move it, so they run no update). Paced by its own GPU
time to at most half the GPU (`SIM_GPU_SHARE`, from the timestamps; the 60 fps cap until
they read back, and for good without `TIMESTAMP_QUERY`), on running totals (`SimPacer`):
it sleeps only when ahead, in chunks. Per-frame sleeps at a small share are a trap on Apple:
the idle GPU clocks down, each frame reads ≈ 2.5× its cost, the sleeps grow and oversleep,
and a 10 s film took ≈ 15 s. Films looped beside a paced `layers-heavy` left its
frame-interval p95 unchanged even unthrottled, so the share only guards a pathologically
heavy effect. A ½-res 10 s film takes ≈ 3 s, 1.4 s of it engine boot. Warns past 60 s simulated, and when simulated frames drew a
clip off its playhead. **Diagnosis (K14, the hub's film verdict):** `blew up` = a value at
the ±65 000 clamp or a NaN/Inf (marked there); `dies` = all 0 at the end; `grows` = the last
2 s mean beats every earlier 2 s window by 10 % (a clip's wobble under a steady memory
doesn't, a runaway does); else `steady`. Pinned by
`memory_stats_diagnose_steady_grows_dies_and_blew_up` and
`a_memory_scene_simulates_from_zero_to_each_moment` (`--at 2` = 120 updates). `--scale s`
renders at a fraction of the canvas; `--no-cost` skips the cost window. Stills are the
preview's JPEG, 1024 px wide by default; `--width <px>` sets it (the canvas width for full
size). `--surface 0 --wall-correction 0 --width <canvas>` at every frame's moment is what
the projector is sent, which is how a piece gets baked into a deck clip by hand.

- `errors[].layer` is null when no one layer owns it (bad `--effects`, unreadable scene). `line`/`col` are 1-based in the shader's own source (the inline `wgsl`, or the library `shader.wgsl`), null when the error isn't in it: an unknown effect or region, or one in the engine's wrapper (no `fn effect`).
- **`gpu_ms` is null without `TIMESTAMP_QUERY`**, with no warning: the Gate refuses on any warning, and the adapter isn't the scene's fault. Null means unmeasured, never free: a gate decides what to do with it. Apple Silicon and desktop NVIDIA have it.
- `layers` counts `scene.layers`, not stages. `clips` counts opened clip streams, not stills.

**Why it runs in this order:**

1. **Pre-flight, before the render device exists.** Every layer and stage resolves (selector, effect, params), then each shader goes through naga (parse + validate, line-mapped, collecting every broken layer in one reply), then through a shadow device (`warm::Precompiler`), whose error scope catches what naga passes and the pipeline layout refuses. On the render device a bad shader is only a refused compile with wgpu's message (§2.14), and any GPU error during the run makes `still.json` fail. `build_effect_pipeline` only parses, so this is the one place a validation error gets a line.
2. **Stills, with the clock held.** The speed master at 0 stops the clock, and `Transport::seek` puts it at each moment. A verdict takes two frames: the frame that sees the jump reads it as a huge playhead step, and `is_current`'s tolerance scales with step, so it would call a stale frame current. Then a few settle frames, because `clips_ready` allows a frame up to 4 off the playhead. Moments may be in any order. A `clip.energy` dial waits for its curve, without a warning if it never comes.
3. **GPU cost, with the clock running and the preview off**, so the number is what the scene costs on a wall: the composite, stages and final pass, no preview blit. **The median, not p95, deliberately:** on the wall Mac the projector's own frames share the one GPU and can land in a pass's span, and a p95 would charge those to the piece and refuse good ones (reasoned, not yet measured on a running wall).

**What a still shows:** the preview's own blit at the stage PREVIEW's default (`surface` 0.5, dark wall), capped at 1024 wide. No warp, no alignment. Audio is pinned through the real OSC path (all bands 1, onsets 8 Hz; `--audio low,mid,high` sets the levels instead, a band at 0 gets no onsets, so `0,0,0` is silence) for the whole run, so by default reactive layers show their peak rather than sitting dark, and the cost is the worst case.

**Traps:**
- Capped at 60 fps on purpose, unlike `--bench`: it may run beside a projector. A memory simulation is paced by GPU time instead (above), with the same intent.
- It reads nothing but the scene, pack, clips and effects, and writes only into `--out`. A `session.json` beside the scene has its masters reset, but its per-layer overrides still apply (a piece's folder has none).
- It exits without engine teardown (`process::exit`), so a stuck decoder can't hold up the report.

### 2.13 Overlay: `overlay.set`, an image on top of everything

A general image overlay: a QR code, a logo. It exists because layers add by default: a layer lighting the area fills a QR's dark squares and it stops scanning (an `alpha`-blend layer can cover what is under it too). Code: `overlay.rs`, `over_overlay` in `final_pass.wgsl`.

`overlay.set { on?, image?, x?, y?, size?, opacity? }`. What's absent keeps its value, so a slider sends one field. `image` is a PNG or JPEG (absolute, or relative to the scene dir), re-read whenever it's sent, decoded on the caller's thread so a big file can't stall the projector. `x`, `y`: the image's top-left in composite uv (y down). `size`: width as a fraction of the canvas width (default 0.2); height keeps the image's aspect. `opacity` 0..1 (default 1). Reply: the full state + the image's `width`, `height`. `on: true` with no image yet, an unreadable file or a bad number is an error, and what's up stays up.

**Invariants** (pinned by `overlay_replaces_pixels_in_source_space_past_masters_and_edge_fade` on the final pass, `overlay_over_websocket_survives_the_show_and_reads_on_the_output` from a raw WS client on the projector's output):
- **Replaces pixels, past the masters and the edge fade.** Brightness 0 leaves it up; opaque black stays black over a lit layer. Opacity below 1 lets the picture show through its dark parts.
- **In composite uv**, so it warps with the content and stays put on the wall.
- **Engine-wide, runtime-only.** Not in the scene, either leg or any file: a scene load or TAKE can't touch it, an engine restart clears it, and the client re-sends it on reconnect.
- **Off costs one uniform check.** `over_overlay` returns before any texture read. Bound always, so the bind group layout never varies.

**What shows it and what doesn't:** the projector and the preview's program view (Align). The leg monitors (Live, Design) don't, like the test patterns. The white test pattern wins over it: that one is every pixel at full.

**Traps:**
- **No mipmaps, linear filter.** Upscaled, each source texel's edge blurs across a texel, so **generate a QR at many pixels per module** (at least as many pixels as it covers on the wall), not at one per module. A much larger logo scaled far down aliases.
- PNG alpha is straight, and it's treated as such; a soft edge mixes over the picture rather than adding.

Bench: scenario `overlay` (§2.10).

### 2.14 Staying up: GPU errors, crashes, logs

wgpu's default error handler panics, so one bad bind group or one agent shader that parses but fails on the device used to kill the render thread mid-show (the recorded case: a memory stage with a stage slotted under it, fixed and pinned by `a_memory_stage_upstream_of_a_leaving_stage_keeps_both_memories_apart`). Now an error costs the smallest unit that holds it, and is always loud.

| Where it happens | What it costs | Code |
| --- | --- | --- |
| Outside any scope (resource creation, workers) | Logged (≤ 1 full line/s), counted; wgpu invalidates only that resource | `gpu_guard::install` on the render device (`gpu.rs`); the shadow precompile device (`warm.rs`) and `--simulate`'s device don't install it |
| A user pipeline compile on the render device | That compile is an `Err`; the invalid pipeline never enters the cache | `GpuContext::compile_user_pipeline` |
| A plan build | The build is an `Err`, so the caller keeps the previous plan (swap-on-success) | `PassPlan::build_with` |
| A frame | Normal frames: one encoder + scope over encode → submit. An error = wgpu ran none of the submit, so the frame isn't presented (the wall holds the last one, never garbage) and the next 300 frames **isolate** | `core/gpu_frame.rs` |
| A leg, while isolating | Each part (setup, live, design, final) gets its own encoder + scope; the refused part is left out of the one submit. A refused leg's plan is **rejected**: it stops drawing (its composite holds the last good frame), retried every 5 s while isolating, cleared by any replacement plan | `guarded_leg`, `PassPlan::gpu_rejected_at` |
| Device lost (driver reset, GPU timeout) | Flag the host polls (`Core::gpu_lost`): the app restarts the engine, headless saves and exits, the bench fails. wgpu's lost callback doesn't fire for every loss (a Metal `device.destroy()` never reports it), so the app also treats 30 swapchain validation errors in a row (`SWAPCHAIN_ERRORS_LOST`, ~0.5 s) as lost: verified on screen 2026-11-09, back in ~0.4 s | `gpu_guard`, `engine.rs`, `app.rs` |

**Loud, not silent:** every error lands in `perf.snapshot` / the `perf` channel as `errors {gpu_validation, gpu_other, frames_dropped, plans_rejected, devices_lost, last}` (process-wide counters; the bench report carries the same block, a clean run is all zero) and on sticky `hot_reload` with `target: "gpu"`, `ok: false` (a rejection at once, other errors at most every 2 s), which the UI toasts. `--still` turns any GPU error into a failed `still.json`.

**Strict mode:** `cfg(test)` and `WZRD_STRICT_GPU=1` keep the panic at the bad call, so tests still fail loudly; a test of the non-panicking path calls `GpuGuard::set_strict(false)`. Pinned by `core.rs::the_frame_guard_contains_gpu_errors` (one dropped frame for a one-off error, a rejected design plan while live keeps drawing, a replacement plan drawing again, a device-refused shader as an error).

**Crashes (the app, `recovery.rs`):** a render-thread panic or device loss restarts the engine automatically through the same path as the Restart button, with an `engine:crash` toast. Both legs come back as the dead engine held them (`autosave::keep_legs` writes live to `scene.json` and design to the draft before the boot), so cues stay off the wall and an agent's wall edits stay on it. Crash-loop guard over 60 s: the 2nd crash restarts **without** the design draft (moved aside to `.wzrd/design.scene.crashed.json`, `Core::set_restore_design_draft`), the 3rd leaves the banner and tries again after 60 s, as does a restart that fails (nobody may be at the desk). A stop the host asked for never restarts.

**Logs:** the app tees every Debug-log line (info+, GPU stack warn+) into `~/WZRD/logs/wzrd-<launch date>.log` (newest 10 kept, 50 MB cap each), and a panic hook writes every panic on any thread with its thread name and backtrace (`applog.rs`). A decoder-thread panic still freezes its clip (no per-clip error yet); the log is where it shows.

**Thread QoS (macOS, no-op elsewhere):** `render_core::set_thread_qos` puts the app's render thread at `USER_INTERACTIVE`. QoS is **not inherited**: a spawned pthread starts at `DEFAULT` (0x15) whatever its creator runs at, so clip decoders sit at `DEFAULT` until `video.rs` sets its own. Only a process's main thread starts at `USER_INTERACTIVE`, which is why the bench (its frame loop is the main thread) can't measure this: check it in the app.

**Spikes** (`WZRD_SPIKE`, once per process, ~5 s after launch): `panic` and `device_loss` should come back on their own within a second; `validation` drops one frame and the engine stays up; `validation_design` freezes the design leg (the wall plays on) until the next design edit.

**Traps:**
- **A dropped frame loses what it encoded.** The warp bake is re-armed (`redo_warp_bake`); a `fn prepare` bake tile encoded in that frame is lost, so a bake running during an error burst can show a hole until it is redone.
- **Error scopes are thread-local.** Only render-thread work is scoped; a worker's GPU error goes to the uncaptured handler (logged, counted, nothing dropped).
- **Feed targets are freed when nothing uses them** (no piece plays, cues or waits on the feed and no plan reads it), at the pipeline GC after a plan swap (`Feeds::gc_targets`).

### 2.15 LED link: the wall's colours, light level and masters over OSC

While the link is on, the engine measures the live picture every frame and sends about 50 numbers over UDP to one `host:port` (default port 9100), so an LED rig in the room takes its colours and flashes from the wall. The receiver is a separate program (`ledctl`, repo `~/Documents/GitHub/animated_LED`); the wire contract is the only coupling. WZRD never launches or configures it and never learns where an LED is, and no pixels leave the engine (so this is neither the pixel mapping the feature survey skips nor §7's rejected frame tap). Everything is in `led_out.rs`; the rest of the engine touches it at one line per frame path (`Core::led_frame`), `live_demand_occluded`, the two RPCs and the `led` connectivity cell.

#### Contract C-LED v2

**This section owns the contract.** The `ledctl` repo carries a copy in its `docs/reference/wzrd-input.md`; a change is made in both or not at all. Two OSC messages, each its own UDP datagram, sent for every captured frame while the link is on, to one `host:port` (default port **9100**):

```
/wzrd/colors   50 floats
  [0]  level   0..1   mean over the sampled picture of max(r,g,b), unsmoothed
  [1]  white   0..1   share of the light that is colourless
  [2..49]      12 x (r, g, b, weight), one per hue bin, in hue order

/wzrd/masters  2 floats
  [0]  brightness   0..2   the live leg's master brightness (BLACKOUT = 0, FLASH raises it)
  [1]  saturation   0..2   the live leg's master saturation (1 = neutral)
```

- **Where the picture is sampled:** after the TAKE crossfade, **before** the masters and before everything projector-specific (Wall correction, edge fade, overlay, test patterns, alignment warp, fit). The masters travel separately so the receiver can follow or ignore them; an alignment test pattern never reaches the LEDs.
- **Rate:** one pair per rendered frame, never two captures closer than **10 ms**. That is 60 a second on a 60 Hz output (whose frame hook jitters between 13 and 20 ms, so 10 ms never skips one), every other frame on a 120 Hz output, and 30 a second while the OUTPUT switch is off (the engine paces a hidden output at 33 ms, `Core::pace_frame`). A receiver must not assume an exact rate, an order between the two messages, or that they arrive in pairs.
- **Bins:** bin `i` is centred on hue `i/12` (0 red, 4 green, 8 blue), hue taken from the **linear** colour. `weight` is the bin's share of the coloured light. `r,g,b` is the bin's mean colour scaled so its largest channel is 1, then sRGB-encoded. An empty bin sends its centre hue's colour, so no entry is black.
- **The weights sum to 1, or are all 0.** All 0 when the picture holds almost no coloured light (the 0.001 rule below). A receiver keeps its previous colours then.
- `level`, `white` and `weight` are computed in linear light. Nothing is smoothed over time.
- **Heartbeat:** a black wall still sends. No packets means WZRD, the link or the network is down.
- The receiver derives the bin count from the argument count, `(n - 2) / 4`. Any other layout change takes a new address.

**Notes for the receiver** (they follow from the maths): smooth each bin as `weight` and `rgb x weight`, then divide, because a bin's colour is noise while its weight is near 0. Apply `brightness` without slow smoothing, since BLACKOUT and FLASH arrive only there. Rate-limit per address, not per datagram, since two datagrams leave back to back. `level` times `brightness` is the light on the wall. A receiver's packet rate and largest gap count `/wzrd/colors` only (60 a second when healthy, not 120).

**The maths** (`led_out::extract`). Input: 576 linear RGB pixels (32 x 18), each clamped to 0..1. For each pixel:

1. `white_sum += min(r,g,b)`, `level_sum += max(r,g,b)`.
2. `c = rgb - min` (the coloured part), `chroma = max(c)`. Skip the rest when `chroma` is 0.
3. `h = hue(c)` in 0..1, the usual hexagon formula on the linear values. `p = h * 12`, `i = floor(p) mod 12`, `j = (i + 1) mod 12`, `t = fract(p)`.
4. `amount[i] += (1-t) * chroma`, `vec[i] += (1-t) * c`, and the same with `t` for `j`.

Then, with `total = sum(amount)` and `N = 576`: `level = level_sum / N`; `white = white_sum / (white_sum + total)`, or 0 when that denominator is 0; if `total / N < 0.001` every weight is 0 and every bin sends its centre colour; else `weight_i = amount_i / total` and bin colour = `srgb(vec_i / max(vec_i))` where `amount_i > 0`, its centre colour otherwise. Centre colour of bin `i` = `srgb` of the pure linear colour at hue `i/12` (bin 1 is `(1, 0.735, 0)`); `srgb` is the standard piecewise encode.

Why this shape: fixed hue bins always mean the same hue range, so the receiver can smooth each one. The linear split makes every output a continuous function of the pixels, so nothing jumps when a colour drifts across a bin edge. The one deliberate jump is the 0.001 rule: without it, compression noise in a black clip would be normalised into full-weight random colours. Known limit, accepted: the tap averages blocks of the picture before the maths, so a fine two-colour texture reads dimmer and greyer than it is.

**Test vectors** (all 576 pixels as stated, values linear, tolerance 0.001; shared with `ledctl`, pinned here by the `led_out` unit test `extractor_matches_the_contract_vectors`):

| Picture | `level` | `white` | Bins with weight |
| --- | --- | --- | --- |
| half `(1,0,0)`, half `(0,0,1)` | 1.0 | 0.0 | bin 0 = `(1,0,0, 0.5)`, bin 8 = `(0,0,1, 0.5)` |
| all `(1, 0.5, 0.5)` | 1.0 | 0.5 | bin 0 = `(1,0,0, 1.0)` |
| all `(1, 0.5, 0)` | 1.0 | 0.0 | bin 1 = `(1, 0.735, 0, 1.0)` |
| all `(1, 0.25, 0)` | 1.0 | 0.0 | bins 0 and 1 = `(1, 0.537, 0, 0.5)` each |
| all black | 0.0 | 0.0 | none; every bin sends its centre colour |

A second unit test, `worker_sends_both_contract_messages`, sends one job through the real sender thread to a local socket and decodes both messages: the guard against a silent cross-repo format break.

#### As built

**The tap** (`LedTap`, built on the first frame the link is on): `fs_led` in `final_pass.wgsl` binds the final pass's own bind group (so it follows a resize and reads the crossfade mix from the projector's uniform) and box-averages the composite into 256 × 144; a second small pass takes the exact 8 × 8 mean into a 32 × 18 `Rgba16Float` target, which is copied into one of three pooled buffers and mapped with `PollType::Poll`, never a wait. Its own encoder and submit, after the preview's. The pixels of frame N leave at frame N+1, about when N reaches the projector. Thread `led-out` extracts and sends; thread `led-resolve` owns the address (on a change, every 5 s, after a send error) and takes the first IPv4 result, because an mDNS name often resolves to IPv6 first and a lookup of an absent `.local` name blocks for seconds.

**RPC, status, persistence.** `led.get` / `led.set {enabled?, target?}` are inline (they touch only the shared `LedLink`). Status is the `led` cell of the sticky `connectivity` channel: `off`, `ok` (packets leaving), `warn` (host not resolved, send errors, nothing captured), `down` (the tap hit a GPU error and stays off until the next `led.set`; the wall is not affected). UDP has no reply, so "received" shows only in the receiver's UI. The engine persists nothing: headless the setting lasts the run; the app saves only the target per machine in `settings.json` (`led_out.target`, `src-tauri/src/led.rs`; the controller's IP is never in the repo). On/off lasts one run of the app: every launch starts off, and the operator turns it on from the desk's LED lamp by giving the IP; within the run the app applies the setting to every new engine right after `Core::new`, so it survives a project switch and a crash restart. An old `settings.json` with `enabled: true` is read for its target only. Not in `session.json`, which is per show.

**Traps:**
- **A small render target is one GPU tile.** `fs_led` straight into 32 × 18 cost 3 ms of GPU on a 1080p composite, as much as the composite, because its ~300k reads ran on one core. The 256 × 144 step spreads them (0.2 ms). Don't fold the two passes back into one.
- **The crossfade mix is stale while the output is hidden.** Only `redraw` wrote the final-pass uniform; `render_offscreen_frame` now calls `sync_final_uniforms` while the link is on. Without it a TAKE made with the OUTPUT switch off sends the wrong picture. The bench drives `redraw`, so `scripts/led_link_check.py` cannot see this one: it is a screen check.
- **The link is demand for the live leg.** With the output hidden nothing else may want the live composite; `live_demand_occluded` is true while the link is on, or the LEDs would freeze.
- **Link off and no `light` subscriber costs nothing:** two cheap checks a frame, no pass, no poll, both threads blocked. Keep it that way (the quick perf check is the guard).
- **Security:** outbound UDP only, unauthenticated, to one host the operator typed; colour statistics and two slider values that anyone on the network can read. No port opens on the Mac. The target lives in `settings.json`, never in a show or in git.

**Proof:** `uv run scripts/perf_lock.py run --label led -- uv run scripts/led_link_check.py` boots its own windowless engine on a free port and judges the datagrams (rate, counts, masters, a test pattern, a 2 s TAKE moving the weights across the fade). Perf scenario `led-out`.

**Running `ledctl` beside WZRD on one Mac** (the end-to-end check without the Pi): set the link to `127.0.0.1`, watch `ledctl`'s simulator at `http://127.0.0.1:8000`, and set OUTPUT to `window` for the full 60 a second. Never run `ledctl` with its `config/config.dev.yaml` as it stands while WZRD is up: its `audio_server` block spawns a second audio server and binds UDP `127.0.0.1:9000`, the engine's audio port, and whichever starts second loses its audio with no error on the desk. Run it from a scratch copy that listens for audio on 9001 and spawns nothing (the copy must sit in `config/`, presets load from the folder next to it; that repo is public, so delete the copy after and commit nothing):

```bash
cd ~/Documents/GitHub/animated_LED
uv run python - <<'PY'
import pathlib, yaml
cfg = yaml.safe_load(pathlib.Path("config/config.dev.yaml").read_text())
cfg["audio_server"].update(autostart=False, osc_listen_port=9001)
pathlib.Path("config/config.wzrd-check.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
uv run ledctl run --config config/config.wzrd-check.yaml
rm config/config.wzrd-check.yaml
```

Start WZRD first and confirm its Audio lamp is still green once `ledctl` is up. At a venue the Pi's address is typed in two places on the Mac: the LED lamp, and the audio server's `osc.destinations`.

**Rejected:** sampling after the masters (the receiver could not decouple them); a "top 5 colours" list (entries swap places when two weigh the same, the LEDs flicker); the existing `Downscaler` / `PreviewSampler` (3 × 3 taps alias at a 60× reduction, and the preview is 8-bit sRGB of the design leg); a fixed 8 × 8 tap grid (reads 7 % of a 1080p composite, thin moving lines make `level` shimmer); a per-pixel darkness threshold (a second discontinuity).

### 2.16 Clip sound

The clip on the wall plays its file's own audio track (PCM, kept by `wzrd/clips.py::encode_clip`).
The render thread publishes a cue per tick (file, playhead, speed, fader), a sound thread loads and levels the
track and owns the speaker, the audio callback follows the cue. All in `clip_sound.rs`; the rules a clip
sounds by are in its header.

- **In the engine process, on purpose** (Xander, 2026-12-26; a separate program was the alternative): so no
  failure may reach the wall. The render thread only `try_lock`s; the callback catches its own panics (one that
  crosses into CoreAudio aborts the app); a missing file, track or speaker is silence.
- **The speaker is opened by name, never as "the default"**: a default stream follows macOS to the laptop's speakers
  when the real one is unplugged. The name is taken when the master leaves 0 and kept in `session.json`.
- **Which clips may sound is not scene content.** The desk sends the files of the decks marked ♪ (`sound.clips`), again after
  every engine start: the engine keeps none of it. So scenes stay loadable by any build, and a clip needs no flag.
- **Once per firing**, because auto-play notices a clip's end up to 250 ms late and would replay its opening.
- **Speed bends pitch** (tape style). Sync is loose (120 ms before it jumps): a jump is heard, a small lag isn't.
- cpal is behind the cargo feature `clip-sound`, which only the app turns on: headless builds need no ALSA headers.
- Clips made by subtraction, `concat_videos` or Smooth have no audio track: those steps write picture only.
- The mixer doesn't show in `perf`: it runs on the audio system's thread. The render thread's share is inside `tick.feeds`.

## 3. The 2026-07 pass — what was wrong and what changed

This section is the institutional memory of the first "it's laggy and the UI
is dead" review. Keep these invariants.

### 3.1 The 1-second frame stalls (the big one)

**Symptom:** frame p95/p99 ≈ 1017 ms while p50 ≈ 4.8 ms; preview lagging;
whole UI hitching; params seemingly inert.

**Cause:** on macOS, a fully-occluded window's CAMetalLayer throttles to
~1 Hz, so `surface.get_current_texture()` **blocks the render thread for up
to a second per frame**. During a Tauri session the projector window
typically sits behind the operator window, so this was the *steady state*,
not an edge case. Everything rides on the render thread (IPC command drain,
preview capture, hot reload), so one blocked call froze the product.

**Fix (invariant to preserve):** the engine tracks `WindowEvent::Occluded`.
While occluded it never touches the swapchain — `PassPlan::render_offscreen`
renders the composite only (preview + telemetry stay live) at a self-paced
~30 Hz, driven from `about_to_wait` because macOS stops delivering
`RedrawRequested` to occluded windows. On un-occlusion, normal
present resumes. Nothing presents the live composite while occluded, so
`render_offscreen_frame` renders it only for a consumer
(`Core::live_demand_occluded`: native preview on LIVE or the program view,
or a headless JPEG stream); otherwise only ticks. Its clips idle meanwhile
and wake (1–2 transparent frames) on the first visible frame. **Any future render-loop refactor must keep the property:
nothing on the render thread may block on the swapchain of a window that
might be occluded or throttled.** wgpu's Metal backend now reads the window's
occlusion state in `get_current_texture` and returns `Occluded` (`AcquireError`:
a skipped frame) instead of stalling, which closes the race with a window that
just got covered. It doesn't replace this rule: Vulkan and the offscreen frames
that keep the preview live still depend on the host's occlusion tracking.

### 3.1b App Nap collapsed the frame rate to ~9 fps on focus loss

**Symptom:** 60 fps while the engine window was frontmost; ~9 fps the moment
the operator clicked the Tauri shell (window still visible).

**Cause:** macOS App Nap / background timer coalescing. When the engine
process is not the frontmost app, its timers are coalesced to ~100 ms
granularity — the event loop's ~4 ms frame-pacing sleep stretched to
~110 ms per cycle (≈ 9 fps). Occlusion isn't required; losing app focus is
enough, and in the shell workflow the engine is *always* background.

**Fix (invariant):** `lib.rs::hold_latency_critical_assertion()` takes a
process-lifetime `NSProcessInfo` activity assertion
(`NSActivityUserInitiated | NSActivityLatencyCritical`) at startup — the
documented opt-out for real-time AV processes. Never end this activity, and
don't replace the pacing sleep with an NSTimer-backed mechanism without
re-verifying background behaviour (test: present at 60, steal focus via
`osascript`, watch the `fps` channel stay flat).

### 3.2 The FPS pill lied

`fps` was computed as `1000/p50`, reporting "211 fps" while the engine
actually delivered ~18. Now `fps = samples / Σ(frame_times)` — honest
throughput. Percentiles unchanged. If you touch `FpsAccumulator`, keep the
honesty property; the operator trusts this pill mid-show (design spec §10).

### 3.3 Telemetry channels existed but never emitted

`drivers`, `audio`, `connectivity`, `log`, and the frame-stats counts were
declared, typed, and consumed by the UI — but no engine code emitted them.
The Live/Debug pages looked dead. Emitters now live in
`Core::emit_periodic_telemetry` (drivers 10 Hz, audio 30 Hz, connectivity
1 Hz) and the `main.rs` tee logger. `FrameStats` counts come from
`Core::frame_counts()`. Lesson: **a channel isn't done until something emits
on it; wire UI + emitter in the same change.**

### 3.4 `ui.slider` was a stub and there was no live param path

Every parameter change round-tripped through `scene.load` (full plan
rebuild, buffers + bind groups recreated) or did nothing at all. Now:
`SliderBank` in `drivers.rs`, written by `param.set` **inline on the WS
thread** (no render-thread hop), read per-frame by `ui.slider` drivers.
Knob latency ≤ 1 frame. This is the seed of the design spec's "knobs" —
tune by feel, never re-prompt, never recompile.

### 3.5 Scene-edit echo storms

The UI saved via `scene.load` *and* `write_scene_file`; the file watcher
then fired on our own write → a second full rebuild. And the layer
inspector committed on every keystroke. Fixes: the engine skips watcher
reloads whose content equals the live scene (`reload_scene` dedupe);
the webview routes all mutations through `state/sceneCommit.ts` (optimistic
local state; engine push debounced 150 ms; disk write debounced 800 ms).

### 3.6 Surface canvas was both wrong and slow

The mask overlay used a full-canvas `source-in` fill per region per preview
frame — which (a) replaced the entire canvas with the last region's tint
(the "flat teal wash"), and (b) recomposited everything at 15 fps on the
webview main thread. Hit-testing was bbox-based (wrong for overlapping
regions), labels were unreadably small, and clicking wrote a *region* id into
the *layer* selection field, so selection never reached the inspector.

Now (code: `state/masks.ts` + `components/SurfaceMap.tsx` since the
2026-10-09 redesign): per-region tinted overlays are composited **once** into offscreen
canvases and blitted per repaint; picking samples a 256px-wide per-region
alpha map; region names show in a floating hover label, not painted at
centroids (centroid labels landed outside thin/concave regions);
and the store has distinct `selectedRegionId` / `selectedLayerId`.

The canvas↔inspector link runs **both ways**, on the same client-side
selector resolution (`selectorCovers` in `state/scene.ts`, mirroring
`scene.rs::resolve_selector`; `pick` is ignored on purpose — it toggles
which member *draws*, it does not narrow the member set):

- canvas → inspector: a click aims the inspector at the first layer
  covering the picked region.
- inspector → canvas: `hoveredLayerId` in the store (set by the layer
  rows *and* the detail panel) highlights every region that layer
  resolves to, so a `group`/`all` selector shows its whole footprint.

Overlays paint in three tiers — hot (pointer, 0.62) / warm (selection,
0.45) / rest (0.22, dimmed to 0.10 while anything is highlighted) — and
coldest-first, so a highlighted region is never buried under an
overlapping neighbour's wash.

### 3.7 Live route

Superseded by the 2026-10-09 redesign — see [operator-ui.md](operator-ui.md).
Fixes from this pass that still hold: `read_mask_png` no longer pays a `pack.info`
RPC per mask (cached in Tauri state); redundant `request_redraw` removed;
preview JPEG decode moved off the paint path.

### 3.8 The layer inspector authored invalid scenes (2026-07-11)

The structured editor could write params/selectors the engine rejects:
switching an effect kept the old effect's params, "+ param" invented
`param_N` names, changing selector kind dropped `pick` and committed
`{"id": ""}`, and an emptied number field committed `NaN`→`null`. Every
such commit hot-reloads a scene the engine rejects — and a *boot* from
that file leaves a white projector window (no previous plan to fall back
to; the §5.11 "black composite at boot failure" item is the mitigation).
Invariant since the fix: **the inspector only authors what
`effect.describe` declares** — effect switches rebuild params from
declared defaults (same-named params carry over), add-param offers only
declared-but-unset inputs, param type dropdowns are bounded by the
declared input type, and `select.pick` survives kind changes. Keep any
future structured editor on this rule; grep `catalog` in
`state/actions.ts` (`switchLayerEffect`, `defaultsFor`).

Second invariant, in `sceneCommit.ts`: **disk only ever receives
engine-accepted scenes.** A rejected push stays optimistic in webview
memory (Reload pill shows FAIL) but is never persisted — otherwise one
bad edit survives restarts and every later innocent edit re-writes the
whole corrupted in-memory scene back over any repair (this looped twice
on 2026-07-11 before the gating existed). The file on disk is the
last-good recovery point; don't add a persist path that bypasses the
accept gate.

---

## 4. Known weaknesses (accepted for now)

Ranked; none currently show-stopping at 5–20 regions.

1. **Full plan rebuild on every scene edit.** `scene.load` rebuilds every
   pass, buffer, and bind group. Fine at current scale; will hurt at ~100
   regions × many layers. The v1 plan (§4.2) already mandates stable
   layer ids as the diff key — implement diff-based rebuild when scenes
   get big enough to notice (see §5.6). Since 2026-10-12 a rebuild is
   *visually* seamless (clips carry over, §2.1 clip continuity); the cost
   is CPU on the render thread only.
1b. **Render-thread hitches on genuinely new content (not edits), headless.**
   In the app (two legs) a design apply first compiles a new pipeline on the
   shadow device (`core/design_apply.rs`, §2.6 "Preparing effects"), and
   applies, fires and feed cues open new images off the render thread
   (`ImageOpens`). Headless (one leg), a rebuild that introduces a *new* user
   pipeline still compiles it synchronously in the plan build
   (`compositor/build.rs`, Metal compile, tens of ms), and a newly bound
   *still* decodes its PNG/JPEG synchronously (a 4K PNG ≈ 100 ms); new HAP
   clips open in parallel, ≈ 3–5 ms for seven (§2.4). Param/rate/colour/mod edits hit neither. Fix when it bites:
   compile on a worker thread (wgpu `Device` is `Send + Sync`) and decode
   stills off-thread, swapping in when ready.
2. **Polling IPC loops.** The engine WS connection threads sleep 8 ms
   between polls (~8 ms worst-case added RPC latency for *remote* clients,
   constant low CPU). Local Tauri commands are direct dispatch since the
   collapse — no polling on that path. Replace with blocking reads + a
   wake channel only if profiling ever blames it.
3. ~~Preview pipeline is a dead end~~ — **resolved locally by the collapse
   (2026-07-12)**: the Live stage samples the composite natively (§1b),
   and JPEG capture is demand-gated on subscriber count. The JPEG path
   remains (deliberately) for remote WS clients and the Design canvas
   underlay; upgrade it to binary WS frames only if remote operation ever
   becomes a primary workflow.
4. **`thread::sleep` frame pacing.** Works (winit `ControlFlow::Poll` +
   sleep in `about_to_wait`), but a `WaitUntil`-based schedule would be
   cleaner and free the thread for command handling during the sleep.
   Low priority; commands are drained every iteration anyway.
5. ~~**`ui.slider` values are process-lifetime only.**~~ **Resolved
   2026-07-11** by the session sidecar (§2.5): knobs, masters, and §5.5
   overrides persist across restarts. "Write knobs back into scene.json"
   remains a separate explicit authoring action, never implicit.
6. **`layerRef` (D5 slow path) is not implemented** (a layer's own `stages` and the
   scene's `post` chain are, §2.1). Deferred until a real scene needs cross-layer sampling.
   When it lands (v1 §3.6): a consuming layer samples an earlier layer's
   slow-path FBO as a `sampler2D`; forward references in z-order are rejected
   at load. v1 collapses *pass order* (produce-before-consume) and *blend
   order* (z-index) into one linear plan — the escape hatch, if a low-z layer
   ever needs to read a high-z one, is to defer all blending into a final
   composite pass (a localized compositor change, every routed layer already
   renders to its own FBO first).
7. **Fixed WS port 9123.** A stale engine process blocks respawn. Use port
   0 + handshake, or kill-by-pidfile, when it bites.
8. ~~No regression gate~~ — **resolved 2026-10-12**: §2.10 (`--bench` +
   `scripts/perf_gate.py`).
9. ~~Knob → submit is ~2 frames, not ≤ 1~~ — **resolved 2026-10-12** (perf
   P6). Legs used to tick *before* `acquire` — where the frame waits for
   vsync — so a value read at tick reached the GPU one vsync wait later
   (bench 33.3–34.7 ms p95, real swapchain 32.7 ms). `Core::redraw` now
   runs acquire → clocks + promote step → tick both legs → encode → submit;
   the bench's virtual vsync sits in the same `acquire`. `knob-latency`:
   p95 33.3 → ~18 ms, p50 28 → 12 (a write waits ≤ 1 frame for the next
   tick, then ~1 ms tick → submit); budget 22 ms. On a real swapchain (app,
   2026-10-12): 32.7 → 16.7 ms p95. Clip decode lead is
   unchanged (the decoder `want` was already sent in `encode_uploads`,
   after acquire); stale stays 0 on `clips-7`/`preview-clips`. The
   occluded path (`render_offscreen_frame`) has no vsync wait and is
   unchanged. An `AcquireError` frame now ticks nothing; the next step
   integrates the gap. `OutputFrame` owns its view (an `Arc` offscreen) so
   the acquired frame borrows nothing across the tick.
   **Submit → glass: the projector swapchain queues 1 frame**
   (`gpu.rs::PROJECTOR_FRAME_LATENCY`; Metal 2 drawables). At the wgpu
   default of 2 (3 drawables) a fast GPU keeps one finished frame waiting, so
   a tick reached the wall two vsyncs later (~33 ms at 60 Hz, not ~17). The
   cost is no slack: a frame that misses its vsync repeats the last one. The
   native preview stays at 2 (`PREVIEW_FRAME_LATENCY`): it is acquired on
   the same render thread against the laptop's vsync, and that acquire must
   not wait. So the preview presents `Immediate` on macOS (`Mailbox` elsewhere
   when offered, else FIFO; `gpu.rs::preview_present_mode`): wgpu's Metal surface
   disables the drawable timeout, so under FIFO `nextDrawable` blocked the render
   thread until a laptop vblank once all drawables were queued (`preview.present`
   spikes of ~30 ms). The view is composited, so it can't tear.
   `WZRD_PREVIEW_VSYNC=1` restores FIFO for an A/B. The bench keeps 2 in flight offscreen (`OFFSCREEN_FRAME_LATENCY`,
   throughput numbers), so the perf gate cannot see this setting.
   `WZRD_FRAME_LATENCY=2` restores the old depth (A/B, or a heavy show that
   stutters).
10. ~~Dev builds drop frames on the preview JPEG~~ — **resolved 2026-10-12**:
   dependencies build optimized in dev (`[profile.dev.package."*"]` in both
   manifests), the shell subscribes to `preview` only on demand, and the
   JPEG is GPU-downscaled + encoded off-thread (`preview.jpeg` p95 24 ms →
   0.2 ms in dev). render-core itself stays at opt-level 1 in dev (fast
   engine rebuilds), so **a show runs a release build** (`pnpm tauri build`,
   or `pnpm tauri dev --release`); in-app CPU numbers taken under `tauri
   dev` overstate the engine's share.
11. **The §2.6 probe renders clip effects without their clip** (found by
   gig F1, 2026-10-12). `probe.rs` builds each item's bind group with no
   image (`layer_bind_group(…, None)`), so an effect with an `image` input
   samples the 1×1 transparent dummy: its thumbnail is always black and
   `predicted_p95_ms` leaves out the real texture reads. Compile + timing
   of the ALU work are still real. Fix: bind the layer's image (or a
   representative still) in probe items.

12. **A clip-swap TAKE is visible** (found by the §2.10 `take-crossfade`
   scenario, 2026-10-12, gated as regression-only until fixed): 4 TAKEs of
   seven 1080p clips at 60 Hz show **~28 stale clip frames** (median) and
   frames of 34–45 ms. The open hitch is mostly gone since clips open in
   parallel (§2.4; 2026-10-12 A/B: `inbound.cmds` max 11.6 → 4.9 ms,
   `tick.live` max 27.8 → 7.4 ms, worst frame 28 → 8 ms), but the stale
   count is unchanged (28): it is the decode trap, not the open. The design leg's clips
   decode nothing until the fade makes design demanded, so the fade's
   first frames want frames that aren't there. This is the E1b/E2 trap in
   [../TODO/gig-2026-11-live-video.md](../TODO/gig-2026-11-live-video.md);
   fixing it should drive the scenario's stale count to 0 — then make it
   `"stale": "zero"`. Related: in two-leg mode an `effect.upsert` compiles
   its pipeline on the render thread (one 116 ms frame seen; #1b).

**Latent safety/scaling risks (from v1 §9 — not yet bitten at 5–20 regions):**
- **Pathological user-WGSL.** `naga` catches syntax/type errors, but an
  infinite compute loop or huge buffer read can still hang a frame. Keep
  effects fragment-only for now; the swap-on-success isolation already stops a
  *bad compile* from blanking the projector, not a *bad-but-valid* shader.
  §5.11's post-swap probation window is the planned mitigation for the
  bad-but-valid case.
- **Mask-atlas upload cost.** Uploading ~100 antialiased masks at load may be
  slow even under the 256-slice cap. Measure before optimizing (lazy slice
  load / tighter packing if it bites).
- **Colour banding under stacked additive blends.** Mitigated today by the
  `Rgba16Float` composite; watch it if flash+glow+floodFill stacks get deep.
- **HMR GPU-resource leaks.** Stale bind groups after a pipeline swap, video
  staging slots from a closed stream (checked for E1: 120 reloads plateau,
  §2.4), FBO targets from a deleted slow-path
  layer, naga handles after effect removal. Swap-on-success gives every
  pipeline a single owner; verify GPU memory *plateaus* under rapid edit/save
  loops rather than climbing — §2.10's `edit-churn` scenario now checks the
  wgpu counts (0 objects gained over 600 edits, single leg).


---

## 5. Structural roadmap — moved

Lives in [../TODO/render-engine-roadmap.md](../TODO/render-engine-roadmap.md).
All **§5.x** references in this doc resolve there (numbering preserved).

---

## 6. Working agreements for agents in this repo

- **Verify headless first.** `cd render-core && cargo run -- --scene
  ../projects/fey/scene.json --effects ../library/effects --windowed --no-osc`
  (the example show's copy; `cp -R ../library/shows/fey ../projects/fey` if
  the app never ran) or `--still` on it. `examples/phase3_smoke.scene.json`
  is the perf and test fixture (its pack: `python ../test.py pack`). Then
  the shell: `cd wzrd-app && pnpm tauri dev` (the engine compiles in as a
  library; without `WZRD_SCENE` it opens the most recent project, else the
  example show).
- **Anything a `Core` owns must die with it.** The shell re-roots the
  engine in-process (project switch / restart, §1b), so a new thread,
  socket, watcher or global a `Core` creates must stop and release on
  drop — a set-once global (like `telemetry::global_bus`) keeps pointing
  at the dead engine.
- **Never block the render thread** — not on swapchains of possibly-hidden
  windows (this now covers *two* swapchains: engine window and native
  preview), not on buffer maps (`PreviewSampler` shows the non-blocking
  pattern), not on channels with unbounded senders, and — TauriHost — not
  on tauri window methods that dispatch to the main thread (§1b deadlock
  rule).
- **Swap-on-success everywhere.** Scene loads, effect compiles, plan
  rebuilds: build the new thing completely, validate, then atomically
  replace. A failed edit must never blank the projector or crash the engine.
  (§5.11 extends this with a post-swap performance probation.)
- **Telemetry: emitter + consumer land together.** No declared-but-dead
  channels. And **per-channel policy lives in `telemetry.rs`, never in a
  host** — `is_sticky()` is a function for a reason: the Tauri host used to
  keep its own copy of the sticky list, which silently went stale the next
  time a channel was added and left the Align tab hydrating from nothing. Any
  new "which channels behave how" rule goes next to it.
- **Two edit paths, one state.** Monaco text and structured editors both
  funnel through `sceneCommit.ts` in the UI and `apply_scene_json` in the
  engine. Don't add a third path.
- **`cargo test` in `render-core/` + `pnpm build` in `wzrd-app/` must pass**
  before declaring a change done. There is no CI; you are the CI.
- **Run the perf check.** After any change under `render-core/` or
  `wzrd-app/src-tauri/` — or a UI change that subscribes to a high-rate
  channel — run `uv run scripts/perf_gate.py` plus the scenarios your change
  touches (`--help`; windowless, nothing needs to be in front) and paste its
  table into your summary. A FAIL is not done; NOISE and exit 3 are not
  findings. The whole suite is not a routine step (rule in `CLAUDE.md`). A
  cost you added on purpose: add/extend a scenario that covers it, then
  `--update-baseline --reason "…"`. The webview's own cost is not gated yet
  (§2.10).
- When you change engine RPC or telemetry shapes, update **both** this doc
  (§2.3) and the TS types in `wzrd-app/src/{api/ipc.ts, state/store.ts}`.

---

## 7. Rejected approaches (don't re-propose)

Settled negative space — each was considered and consciously left out (full
reasoning in the retired v1 plan §7). Re-open only with a concrete scene
that forces it:

- **Browser render path** (Three.js / R3F / TSL / WebGPU-in-browser) — the
  webview never renders the projector; that's the whole reason for D1.
- **DAG-shaped effect graph** — flat per-layer stacks + one `layerRef` slow
  path only (D5). Full DAG only if a real scene forces it.
- **Embedded JS/TS runtime in the core** (`deno_core`, `boa`, `rusty_v8`) —
  core parses JSON only; TS transpile lives in the webview (D13).
- **TypeScript as the canonical scene format** — `scene.json` is canonical;
  `scene.ts` is an optional human ergonomic mirror, never on any hot path.
- **Recording / video export** — out of scope entirely. No frame tap, no
  encoder, no deterministic-clock swap. Use an external screen-recorder if
  ever needed.
- **Hosting the full ISF runtime** — borrow the ISF *descriptor schema* for
  typed effect inputs (D8), not the GLSL runtime.
- **Ableton Link / external clock sync in v1** — the scene's static
  `transport.bpm` covers v1; pre-computed DAW features can arrive over OSC.
- **Live BPM tracking of any kind** (dropped 2026-07-11, roadmap §5.1) —
  the engine never estimates, taps, or follows tempo. The server's
  `/audio/bpm` stream never drives the clock; kicks/onsets are the live
  sync mechanism, `transport.bpm` stays a static scene value.
- **A non-projective base for the §2.8 warp** — fitting a scattered-data
  interpolator (thin-plate spline, MLS, mesh) through the four dragged
  corners gives an affine-plus-bending fit, not a perspective one: straight
  edges bow and the image never sits flat on a keystoned wall. The base stays
  the exact 4-corner homography; every extra handle is a correction on top of
  it. This is the load-bearing decision in the alignment layer.
- **Evaluating the warp model per pixel per frame** — an O(N) RBF sum in the
  final pass is >100 M ops/frame at 64 handles and 1080p, for a field that
  only changes when someone drags a mouse. It is baked into an offset LUT
  instead; per-frame cost is one texel read at any handle count.
- **Fold prevention in the warp** — dragging handles past each other produces
  a non-injective map and visible mirroring. The operator sees it instantly
  on the wall; guarding against it would cost more than it saves.
- **Alignment as scene content** — no MCP verb, no `scene.json` field, never
  per leg, never copied on promote/pull. `scene.json` is what the surface
  does; alignment is where the light lands (§2.5 scope rule).
- **Re-solving the warp in the UI** — the Align canvas draws the real field
  from the engine's solved coefficients (`weights` on the alignment payload).
  A second solver in TypeScript would drift from the one that feeds the
  projector, and the canvas exists precisely to be trusted.
- **Engine-side audio signal conditioning** — smoothing, attack/release,
  min/max normalization of `audio.*` all live in the audio server. The
  engine's only audio-tuning surface is effect-strength params on the
  effects themselves (§5.5).
- **Syphon / Spout** — out of v1; reconsider only for a downstream
  Resolume/VDMX integration.
- **Two-WebSocket localhost layout** — one JSON-RPC WS (`--ws-addr`) for
  remote/MCP; Tauri IPC locally.
- **Color-coded mask atlas / per-mask textures** — one `Texture2DArray<R8>`.

Also deliberately *not* built despite looking tempting: a Frostbite-style
**FrameGraph**. The `PassPlan` is a flat, explicit, inspectable pass list —
pass count is small, z-order pins execution, slow-path FBO lifetime is one
frame. Name it a first-class structure for debuggability, don't add transient-
resource aliasing / auto-scheduling until pass count actually outgrows it
(v1 §3.6).
