# Shader inputs: surface maps, bakes, memory

> **Status: agreed with Xander (grilled 2026-11-04, reviewed and amended the same day).
> Phase 1 (surface reads) landed 2026-11-04 with two gate items open ([Phase 1](#phase-1--surface-reads-s1--s1b-landed));
> Phases 2–4 not started. Built in four phases, in order** ([Phases](#phases)): each phase lands, passes its own
> gate and gets its doc pass before the next one starts. Inside a phase, packages run as parallel
> lanes: **ENG** render-core, **PY** `wzrd/` + `wzrd_mcp/`, **FX** library effects + skills,
> **APP** wzrd-app. Decision ids (S*, W1, D1, K*, P*) are stable: code comments and other docs cite
> them.
>
> Origin: Xander asked for feedback now (pulled forward from the post-gig toolbox,
> [vj-toolbox.md](vj-toolbox.md) T2b), then widened the plan so effects **condition on the surface
> they light**. Replaces the feedback half of roadmap §5.16
> ([render-engine-roadmap.md](render-engine-roadmap.md)); §5.16's global `post` chain stays there.
> Current engine: [reference/render-engine.md](../reference/render-engine.md) §2.1 (stages), §2.2
> (pack, mask atlas, edge-fade bake), §2.4 (effect WGSL contract), §2.10 (perf gate). Wall physics:
> [reference/wall-model.md](../reference/wall-model.md). Library conventions:
> [reference/effects-library.md](../reference/effects-library.md).
>
> **Built on the conditioning lane (landed):** `wzrd/conditioning.py` writes
> `<show>/conditioning/<id>.png` (11 maps, dict `MAPS`; `python test.py conditioning`); the hub
> remakes the folder after `build_pack` and after a depth map lands
> (`wzrd_mcp/tools.py::_refresh_maps`, the scene's pack only); `show_info` lists them (`maps`);
> `map:<id>` resolves like `asset:<name>`. S0 is the split between that lane and this plan; S1
> owns the small changes it needs there.
>
> **Test shows:** `fey` (`projects/fey`: depth map + conditioning folder, but no
> `surface_mask.png`) and `kasbah_test2`. Both live in the gitignored `projects/`, so they are for
> judging looks (`fx_still.py`, `fx_video.py`); bench scenarios run on the committed fixture
> Phase 1 adds ("Bench fixture").

## The model

Today an effect is one pure per-pixel function, `effect(uv, mask)`. What it can know about the
wall is thin and uneven: the lit photo only through `sample_image` and only when no clip is bound
(`"default": "surface"`), the dark photo through a slot borrowed from clip fades
(`sample_image_alt`, unbound mid-fade), and `sample_depth`. Anything derived from them is
recomputed every frame although it never changes: `surfaceWarp`'s parallax smooths depth with a
9-tap ring at each of its 4 solver steps (36 taps per pixel), its brightness parallax blurs luma
with an 8-tap ring, its `edges` runs an unsharp mask from a 6-tap ring at two points. And nothing
persists between frames.

This plan gives every effect the same four-function shape. Each part is opt-in by being defined,
each has a fixed cost class, and each is priced by the probe:

| Write | Runs | Read with | For | Phase |
|---|---|---|---|---|
| nothing (engine + hub) | once per pack / map change | `surface_*(uv, blur)`, `conditioning(MAP_*, uv, blur)`, `region_sdf(uv)` | the wall itself: photo, albedo, depth, normals, grain, edges, line art | 1 |
| `fn prepare(uv) -> vec4` | once per (shader, box, surface), tiled | `sample_prepared(uv, blur)` | the effect's own heavy analysis of the wall (flow fields, cells on the stones) | 4 |
| `fn tick(i: u32) -> vec4` | 64×/frame | `slot(i)` | small state: wanderers with momentum, envelopes, counters | 4 |
| `fn update(uv) -> vec4` | 1–4×/frame over the layer's box | `sample_feedback(uv)` | a picture kept between frames: trails, echo, ink, growth | 3 (steps/scale: 4) |
| `fn effect(uv, mask) -> vec4` | every frame (required) | — | the light on the wall | today |

Order per frame: tick → update(s) → effect. `prepare` and the surface bake sit outside the frame
loop. Every reader takes canvas uv and samples at an explicit LOD (legal in branches and at
displaced uvs).

## Phases

| Phase | Packages | Lanes | Needs | Done when |
|---|---|---|---|---|
| **1 — Surface reads** (landed) | **S1** surface maps (engine bundle, conditioning loader, region SDF, accessors, the catalog file + folder index); **S1b** surface effects (`surfaceWarp` port, `grainLight`, skill section) | ENG + PY, then FX | — | [Phase 1](#phase-1--surface-reads-s1--s1b-landed) (two items open) |
| **2 — Wall gate + integrated dials** | **W1** the `@wall` layer override; **D1** integrated dials (`i_param`) | ENG + APP; ENG + FX | W1: Phase 1. D1: nothing | [Phase 2 gate](#phase-2-gate) |
| **3 — Memory** | **M1** memory core (`update`, `sample_feedback`, `state.dt`, clear rules, the film verdict); **M1b** `lightTrails`, `echo`, `inkBleed`; **M1c** the Clear memory button | ENG, then FX + APP | Phase 1 (for `inkBleed` only) | [Phase 3 gate](#phase-3-gate) |
| **4 — Bakes, slots, sim steps** | **P1** `fn prepare`; **M2** slots (`fn tick`); **M3** steps + scale. Each with one first-user effect | ENG, then FX | Phases 1 + 3 | [Phase 4 gate](#phase-4-gate) |
| deferred | compute passes, read-write storage, atomics, agents/particles | — | a piece that needs them | — |

**Why this order.** Phase 1 is read by everything after it (W1's gate, `inkBleed`,
`reactionDiffusion`'s feed, every `prepare`), and it makes the one big bind-group change. Phase 2
is small and operator-facing. Phase 3 does not need Phase 2: if feedback is wanted sooner, swap
them (`inkBleed` still needs Phase 1). D1 depends on nothing and may ride as a spare lane in any
phase. Inside Phase 4, P1, M2 and M3 don't depend on each other.

**Every phase's gate also holds the repo perf rule** (CLAUDE.md): for any ENG work, the quick
check (`uv run scripts/perf_gate.py`) plus the phase's own scenarios, with the table pasted into
the phase summary; a new GPU pass gets a `perf::GpuPass` and a bench scenario. A FAIL blocks the
phase; NOISE or exit 3 is not a finding.

## Ranking (why this shape)

Effort S/M/L in engine scope. "Risk" = chance an effect built on it is heavy.

| Capability | Effort | New looks | Perf risk | Verdict |
|---|---|---|---|---|
| Surface bundle (derived maps + loaded conditioning maps, mipped) | M | light that follows grain, mortar, edges, line art, depth; light only where the wall returns it | none per frame; taps are cheaper than today's per-frame analysis | **S1** |
| Signed distance to the region edge | S (the edge-fade worker already runs distance transforms) | outlines, insets, edge runners, rims | negative: 1 tap replaces a ring | **S1** |
| Integrated dial | XS, CPU only | a speed knob ridden live without the picture jumping | none | **D1** |
| Temporal + spatial memory | S | trails, echo, decay, freeze, ink, advection, tunnels | low: taps per pixel over the box | **M1** |
| Per-effect bake | S on top of M1 | anything the house maps don't cover (cells on stones, LIC flow, distance to bright windows) | none per frame; one-off cost tiled | **P1** |
| Slots | S–M | objects with momentum, sequencers, custom envelopes | very low: 64 invocations | **M2** |
| Extra steps + reduced resolution | S on top of M1 | reaction-diffusion, cellular automata, growth, erosion | medium, capped (K7) | **M3** |
| Atomics, compute, storage buffers, particles | M–L | thousands of agents depositing light | high, unbounded by shape | **deferred** |

Three reframings behind this:

- **Surface analysis is a bake, not a shader's job.** The wall doesn't move, so anything derived
  from its photos is computed once and read with one tap. A mip chain makes "at any scale" free:
  a broad read is one LOD, not a ring of taps.
- **Spatial feedback is not a separate feature.** `sample_feedback(uv)` takes any uv, so
  neighbours, drift or far points are the same call; cost scales with taps and the probe
  measures it.
- **Persistent state is a tiny texture, not a storage buffer.** A 64×1 `Rgba32Float` ping-pong
  written by a fragment pass: no compute pipeline, no races, no atomics, deterministic.

## Shared contracts (every phase builds against these)

### Group 0 bindings

Numbers are fixed now so no phase renumbers another's. A phase adds its bindings to the layer
layout and binds a 1×1 dummy wherever its part is off; `gpu::layer_bind_group` and its
stage/canvas siblings stay the only constructors (the probe, `--still` and feeds go through them
too).

| Binding | Name | Phase | Format / notes |
|---|---|---|---|
| 0–6 | as today (mask atlas, mask sampler, `state`, `layer`, image, image sampler, image-from) | — | binding 5's sampler gains linear mip filtering in Phase 1 (S3). Every texture it reads today has one mip, so nothing else changes; no new sampler |
| 7 | `depth_tex` | **removed in Phase 1** | folds into 11; `sample_depth` becomes an alias |
| 8 | `feedback_tex` | 3 | `Rgba16Float`, filterable |
| 9 | `prepared_tex` | 4 | `Rgba16Float`, mipped |
| 10 | `slots_tex` | 4 | `Rgba32Float`, unfilterable-float binding, `textureLoad` only |
| 11 | `surface_tex` | 1 | `texture_2d_array`, `Rgba16Float`, mipped (S1) |
| 12 | `conditioning_tex` | 1 | `texture_2d_array`, `Rgba8Unorm`, mipped (S2) |
| 13 | `sdf_atlas` | 1 | `texture_2d_array`, `R16Float`, half canvas (S4) |

At the end: 9 sampled textures and 2 samplers per stage, under `Limits::default()`'s 16 / 16.
Every format is core (`Rgba16Float`, `R16Float`, `Rgba8Unorm` filterable; `Rgba32Float` rendered
to and `textureLoad`ed only), so `Features::empty()` holds and the Linux/NVIDIA rule in CLAUDE.md
is untouched.

### Uniform growth

Keep `layer_params_layout_matches_wgsl` green at every step; Phase 1 adds the same test for
`FrameState` (it has none today).

| Struct | Field | Phase | Meaning |
|---|---|---|---|
| `FrameState` | one `vec4<u32>` | 1 | conditioning present bits (bit = catalog index), dark photo bound, spare |
| `FrameState` | one `vec4<f32>` | 1 | `wall_luma`, `albedo_max`, `reflectance_contrast`, spare (for `surface_albedo`) |
| `LayerParams` | `sdf: vec4<f32>` | 1 | (SDF slice, 1 / deepest inside distance, spare, spare) (S4) |
| `LayerParams` | `wall: f32` | 2 | folded from the `@wall` override as `opacity` is from `@opacity` (W1) |
| `FrameState` | `dt` | 3 | takes `_pad1` (K8) |
| `LayerParams` | `layer_box: vec4<f32>` | 3 | the uv rect the layer's memory (and Phase 4's bake) covers: the union of its regions' boxes + 1-texel pad (K4) |
| `LayerParams` | `memory_meta: vec4<u32>` | 3 | (feedback age, slots age (Phase 4), flags, scale code (Phase 4)) |

`sample_feedback` / `sample_prepared` map canvas uv into `layer_box`; `feedback_texel()` derives
from `layer_box` and the scale code. Without `layer_box` a box-sized texture can't be read at
canvas uv: today's `bbox_uv` is the current region's, not the layer's.

### Reserved names

Each phase reserves its names at module scope: a library, show or prototype shader defining one
fails to load with a message naming it. None collides with any shader in the tree today (checked
2026-11-04).

- Phase 1: the accessors in S3, `MAP_*`, and the names `wall_model.wgsl` brings into the prelude
  (`WallDials`, `wall_albedo`, `wall_sent`, `wall_transfer`, `wall_seen`, `wall_shoulder`,
  `WALL_SHOULDER`).
- Phase 2: `wall_weight`, `i_param`.
- Phase 3: `update`, `sample_feedback`, `feedback_age`.
- Phase 4: `prepare`, `sample_prepared`, `tick`, `slot`, `slots_age`, `load_feedback`,
  `feedback_texel`.

### Performance safety

| Path | Phase | Runs | Cap | Probe / bench |
|---|---|---|---|---|
| Surface bake + map load + SDF | 1 | once per pack / map set / new target shape; decode, bake and distance transforms on a worker like edge fades, landing one texture layer per frame | — | bench `surface-bake` (no GPU pass: the bake is CPU, S1) |
| `surface_*` / `conditioning` / `region_*` read | 1 | per tap | priced like a `sample_image` tap; `blur > 0` = 4 taps | inside the effect's ms; bench `surface-reads` |
| `@wall` gate | 2 | per pixel, only when `@wall` > 0 | ~8 taps | bench `surface-reads` |
| `update` | 3 | `steps` / frame over the box | `steps × scale² ≤ 1` (K7) | GPU pass `memory`; benches `memory-trails`, `memory-canvas` |
| `prepare` | 4 | once per P3 key, ≤ 2 ms per frame | ≤ 1 s total | `prepare_ms` + tile count; GPU pass `prepare`; bench `prepare-tiles` |
| `tick` | 4 | 64 invocations / frame | fixed | GPU pass `slots`; bench `slots` |
| `effect` | — | every frame | the existing bands | as today |

**GPU memory, once per process** (not per leg or layer), at 1376×768: the bundle ≈ 34 MB (three
mipped `Rgba16Float` layers), the conditioning maps ≈ 62 MB (eleven mipped `Rgba8Unorm` layers),
about double each at 1920×1080 (≈ 190 MB together); SDF slices 0.5 MB per shape. Accepted.
Packing the one-channel maps would save ≈ 30 MB at the price of a channel layout, unpack code and
its test. Memory textures (box-sized `Rgba16Float` × 2 per memory layer per leg; canvas-sized
≈ 17 MB at 1376×768) are reported in `perf` telemetry, not capped: no realistic show gets near a
limit on the M2's unified memory.

## Decisions: surface maps (S0–S6) — Phase 1, landed

The contract as built is [render-engine.md](../reference/render-engine.md) §2.4 "Surface
reads" (bindings, loading, traps, the tests that pin them); the authoring guide is skill
`shader-craft`, "Reading the surface"; the catalog + folder index are in
[mcp-server.md](../reference/mcp-server.md)'s conditioning paragraph. Ids kept because
later phases cite them:

- **S0** two producers: `wzrd/conditioning.py` makes the *pictures* (generators' path,
  `map:<id>`); the engine derives what a PNG can't carry (float photos, structure tensor,
  depth, per-shape distance). Shaders never bind a map on `image`.
- **S1** the wall bundle (binding 11): lit, dark (level-matched), depth + structure
  tensor; photos stored weighted for a normalized blur; `surface_albedo` = the wall
  model's `wall_albedo`, live. **Built on CPU workers, not a `surface_bake.wgsl` GPU
  pass** (so no `surface` GPU pass): a once-per-pack bake costs the wall nothing on a
  worker, and one downsample serves both mipped textures.
- **S2** conditioning texture (binding 12), one layer per index of
  `library/conditioning_maps.json`; loaded only through `conditioning/maps.json` naming
  the pack that plays; the watcher follows that file.
- **S3** accessors speak sizes (`blur` in canvas heights; a 4-tap B-spline at the
  **nearest whole mip level**, so blur steps by octaves; to sweep a blur smoothly, mix
  two reads); old names are aliases forever. Why whole levels: a fractional level made
  every tap trilinear and blended in a level the weights weren't computed for. It bought
  ~11 % on the bench; a blurred read's cost is its four taps, so the real saving for
  static reads is P1 `prepare`.
- **S4** region distance (binding 13), half canvas, one slice per shape (a region, or a
  merged/canvas layer's or stage's whole target, seams closed), raw masks.
- **S5** agents look at the maps (`show_info` → `maps`, `view_media`) before
  conditioning on one.
- **S6** a new map is a catalog entry (+ a function), or a pack file the bundle bake
  reads if it needs float precision.

## Decisions: wall gate + integrated dials (W1, D1) — Phase 2

- **W1 — The `@wall` layer override.** Agreed with Xander, 2026-11-04 (a per-effect dial that
  day, amended to a layer override the same day): every layer gains an operator override `@wall`,
  0..1, default 0. At 0 the layer is exactly as today; at 1 its light lands only where the wall
  returns it (pale stone yes; sky, glass, voids, dark slate, gravel no). Motivation: a 16:9 canvas
  over a facade includes sky and ground that canvas-wide generators light for nobody.
  - **One definition, in the prelude:** `wall_weight(uv) -> f32` = `surface_coverage(uv, b)` ×
    a smoothstep on `luma(surface_albedo(uv, b))` at a small material-scale blur `b`. It is a soft
    material gate, not a multiply by albedo: the wall already multiplies the light by albedo
    physically, and doing it again would print the wall's texture into the light twice.
    Thresholds and `b` are tuned once on `fey` and `kasbah_test2`, never per effect, and live as
    prelude constants.
  - **Applied by the engine, never by shaders:** `fs_main` returns
    `_layer_fade(effect(uv, mask)) * layer.opacity * g`, where `g` is 1 when `layer.wall == 0`
    and `mix(1.0, wall_weight(uv), layer.wall)` otherwise. **The branch is required, not
    style:** it is uniform (one value per draw), so at 0 no taps run and the output is
    bit-identical for every shader (library, show, prototype, inline and built-in) with no shader
    edit; a bare `mix` would pay ~8 taps on every pixel of every layer for nothing. A chain
    applies it once, at the layer's own effect; stages are untouched. `wall_weight` stays callable
    from a shader that wants the weight inside (to move light onto the stone instead of cutting
    it).
  - **Operator side:** `@wall` joins `@opacity` / `@mute` / `@solo` (`compositor.rs`'s
    `LAYER_*` constants) in the layer mixer and the per-layer overrides in `scene.json`, written
    through `src/state/actions.ts` like them; `promote` carries it with the layer's tuning. One
    control per layer, so the future MIDI map (on hold) binds it once.
  - Rejected: a `wall` dial on every library effect (43 shader + descriptor edits, a judged still
    each, an on-screen block, every edited shader tied to the new prelude), when the agreed
    definition is a post-multiply the engine applies itself.
- **D1 — Integrated dials.** A scalar input may declare `"integrate": true` or
  `"integrate": { "clock": "seconds" | "bars", "wrap": 1.0 }`. **`f_param(i)` keeps returning
  the dial's value**; the integral comes through a new accessor **`i_param(i)`** = ∫ value ·
  d(clock), accumulated in f64 on the CPU per (leg, layer, param), from the final per-frame value
  (after drivers and modulation). An effect often needs both: `surfaceWarp` reads `speed` live in
  its Audio and Manual modes and runs its Loop on the phase. `clock` is `seconds` (transport time,
  speed master applied; the default) or `bars` (transport beats ÷ 4, so a tempo change bends the
  integral the way it bends `bar_phase`): a shader whose phase is `bars × speed` integrates in
  bars, one whose phase is `time × speed` in seconds, and the shader never converts after the
  fact (bpm may have moved meanwhile). `wrap` is the period the shader is periodic in (1 for
  cycles, 6.2832 for radians); without one the same precision rule as `state.time`. Carried by
  `Carry::Replace`, copied at TAKE with the clock. `i_param` on a dial without `integrate` is a
  load error naming the dial. **Offscreen tools** (`--still`, the probe, `--bench`) step frames
  where they already do and otherwise use the closed form, value × clock(t): a scene file's dials
  are constant, so both agree.
  **Accepted consequence:** an integrated phase drifts off the bar grid after a ride (it is
  ∫ speed, not bars × speed), so a mode that must hit the grid (`surfaceWarp`'s Beat: a hit per
  bar) stays on the plain product and keeps its jump on a speed change; Loop and Auto modes
  integrate. This retires skill `shader-craft`'s "Time × anything live jumps" trap for the common
  case; slots (M2) stay for real state.
  **Users:** `caustics` (`speed`, phase `time × speed`: seconds) and `surfaceWarp` (`speed` in
  Loop / Auto: bars). Not `noisePath`: it has no `speed` dial, and its `cycle` divides the beat
  count, which ∫ value can't express.

## Decisions: memory (K1–K11, K14, K15) — Phase 3

- **K1 — Memory is a picture the effect writes in its own function.** `fn update(uv) -> vec4<f32>`
  besides `effect()`. The engine runs `update` into the memory texture, then `effect()` draws the
  wall. Memory is separate from the displayed output, which settles the prototype's trap (the clip
  under a trail fed back and smeared the lit wall): `lightTrails`' update keeps only the trail and
  its `effect()` draws clip + trail. No `mask` argument: the update sees a white mask (K4), so it
  would always be 1.
  Rejected: (a) memory = the layer's own previous output (that trap); (b) a second render target
  written from `effect()` (MRT): it splits the composite pass for every feedback layer and can't
  run at another resolution or step count (M3).
- **K2 — One read call, two meanings.** `sample_feedback(uv) -> vec4<f32>`, linear, explicit LOD.
  Inside `update()` it is **last frame's** memory; inside `effect()` **this frame's**. Outside
  `layer_box` it reads 0. Implementation: binding 8 is the ping-pong texture the pass *reads*, so
  the update pass binds last frame's and renders into the other, and the composite binds the one
  just written; two cached bind groups per memory layer, swapped each frame.
- **K3 — Each part is on iff defined.** `update`, `prepare`, `tick` are detected from the parsed
  module (naga, as `Bounds::infer`'s `mask_arg_used` does) and reported by `effect.describe` as
  `{"memory", "prepare", "slots", "steps", "scale"}` (the last four arrive in Phase 4). Calling a
  reader without its writer (`sample_feedback` without `update`, …) is a load error with a
  prescriptive message.
- **K4 — Memory covers the layer's box, written per region pass.** One memory texture per
  layer, sized to `layer_box`, written before the composite by **one scissored draw per region
  pass of the layer** (`box_scissor` of that region's box), each with that pass's own
  `LayerParams`: image placement, identity, `sdf`. So `sample_image`, `region_*` and
  `sample_mask` inside `update` read exactly what `effect()` reads on the same region. A merged
  or canvas layer is one draw over its box. The region boxes sum to at most the union box, so a
  layer over scattered regions pays for its regions, not the gaps between them; where two source
  boxes overlap the later draw wins (a `source_box` pad, a few texels). White mask, no `mask`
  argument: the mask cuts once, in `effect()`, so dark stays dark. A sim that must stay on the
  wall reads `surface_coverage` / `surface_albedo` inside `update`.
  The update pass needs its own vertex mapping: memory texel → canvas uv inside `layer_box`
  (the fullscreen `vs_main` maps to the whole canvas).
  **Trap for authors:** memory is box-bounded. An effect whose light must persist outside its
  regions' boxes (an outer glow that trails) targets a canvas layer.
  Rejected: one draw with the merged identity, as a stage runs (reference §2.1): the clip then
  sits over the union box in `update` but in each region's box in `effect()`, so `lightTrails`
  would carry light from where no clip is drawn.
- **K5 — `Rgba16Float`, linear, any meaning.** Memory holds whatever the effect wants (light,
  concentrations, a velocity), never scaled by `mask`. 8-bit rejected: slow decays stall.
  `Rgba32Float` isn't filterable without a feature we may not request; revisit only if M3's
  reaction-diffusion proves unstable in f16 (then nearest-only + manual bilinear).
- **K6 — Operator dials never reach memory.** Opacity, `@mute`, `@wall`, `_layer_fade`, clip
  fades and masters apply to the wall output only; fading a layer down and up keeps its trails.
  The update wrapper sanitizes: NaN/Inf → 0, clamped to ±65 000, so one bad frame can't poison
  memory.
- **K7 — Cost caps by construction.** Per update: `steps × scale² ≤ 1` (M3), so a memory update
  never costs more than one full-resolution pass over the box. Slots: 64, fixed. Prepare: tiled
  (P2). Beyond that the probe measures each part (it runs `tick`, `prepare`, `update` too) and
  refuses like any heavy shader.
- **K8 — `state.dt`** = transport time advanced this frame (speed master applied, 0 when paused),
  clamped to ≤ 1/15 s so a hitch can't blow up a sim. Takes `FrameState._pad1`. **At `dt` = 0
  (speed master 0, paused) the update pass is skipped**, so a frozen memory is frozen: a 3×3
  diffusion doesn't keep blurring a paused trail. Otherwise spatial ops advance per frame, not
  per second; the wall runs at 60, so only offscreen tools notice. Document, don't engineer.
- **K9 — When memory clears (to 0).** Kept: dial changes, clip changes, hot-reload (live coding
  stays continuous; K6 guards blow-ups; an author who wants a restart presses Clear), any rebuild
  leaving the layer's effect + box + canvas unchanged (carried like a stage output through
  `Carry::Replace`). Cleared: new layer, effect id changes, box or canvas changes, operator Clear
  (RPC `layer.clearMemory {leg, layer}`, a new method; there is no `layer.*` namespace yet).
  `feedback_age() -> u32` = updates since the last clear, so an effect can seed itself at 0.
- **K10 — Per plan, on demand, like stages.** Each leg holds its own memories, and so does each
  feed (reference §2.11: a feed draws its piece in a `PassPlan` of its own). An update runs only
  if its layer draws (muted, picked out, an undrawn design leg: nothing runs, memory waits). A
  retiring layer keeps updating while it fades. **TAKE never copies memory (Xander,
  2026-11-04):** a memory layer that is new on live, or whose effect id changed, starts at 0 and
  grows on the wall; a layer live already plays with the same effect + box keeps its memory
  through TAKE (K9's "kept" rules, so a TAKE of a dial tweak never blanks the trails). The
  operator previews the grow-from-empty on design with Clear (M1c). Slots (M2) follow the same
  rule. Bakes (P3) and integrated dials (D1) do carry across.
- **K11 — Offscreen tools simulate up to the time asked.** `render-core --still --at …` on a
  memory scene runs every frame from 0 at a fixed 1/60 s (`still.json` reports `warmup_frames`;
  warns past 60 s simulated). **`--still` is paced by its own GPU time, not by a 60 fps cap:** at
  most ~2 ms of GPU per 16.7 ms of wall clock, measured with the timestamps it already takes, so
  it still can't crowd a projector (the reason for today's `FRAME_CAP_HZ`, reference §2.12) but a
  ½-res memory film takes a second or two instead of real time. Without `TIMESTAMP_QUERY` the
  60 fps cap stays. Rejected: keeping the cap and cutting K14's film to 3 s (misses the slow
  white-outs the film exists to catch). The probe warms up a few frames before timing.
  `scripts/fx_video.py --feedback` (today it emulates the old "own previous output" model at
  binding 8) moves to the `update` model; `fx_still.py` warms up memory effects.
- **K14 — A memory effect's verdict is a short film, not a frame.** Feedback bugs are invisible
  in one frame: the usual failures are a white-out after 20 s or trails that never show. For an
  effect with `update`, `upsert_effect` (hub side, `wzrd_mcp/engine_tools.py`) also writes a
  one-layer scene (the first design layer using the effect, with its target and dials, the show's
  pack) and runs `render-core --still` on the layer's box at ½ resolution for 10 s simulated with
  audio pinned at peak. The reply carries frames at 1, 3 and 10 s plus one diagnosis from the
  memory's per-channel mean/max over time: `steady`, `grows` (mean still rising at 10 s, or max at
  the clamp), `dies` (all zero by 10 s), `blew up` (sanitizer fired). No design layer uses the
  effect yet → no film, and the reply says so (as the probe thumbnail does today). Not under
  `perf_lock`: K11's pacing is the guard, and a queue behind a bench would stall an author reply.
  `still.json` gains `memory_stats` to carry the diagnosis.
- **K15 — Every memory effect exposes `decay` (library convention, Xander 2026-11-04).** One
  scalar dial with that exact id on every effect with `update`, so the operator always finds
  "how long the trails last" in the same place (and a future MIDI map binds it once): 0 = memory
  gone next frame, 1 = never fades, default a medium persistence; the effect maps it to its own
  per-frame factor with `state.dt` (so it means the same at any frame rate). The engine doesn't
  enforce it; skill `shader-craft` states it and the library gate checks it.

## Decisions: bakes, slots, steps (P1–P3, K12, K13) — Phase 4

- **P1 — `fn prepare(uv) -> vec4<f32>` is a pure function of the wall.** It sees the surface
  readers (with `region_sdf` measuring the layer's whole target, S4), the merged region identity
  and `state.resolution`, and **nothing that changes**: no `state` time/audio/`dt`, no `f_param` /
  `c_param` / `i_param`, no `sample_image`, `sample_feedback` or `slot`. A call reaching one is a
  load error naming it (checked on naga's call graph from `prepare`). Rule for authors: *bake the
  field, decide in `effect()`*; thresholds, colours and speeds stay live dials. Why so strict: a
  pure bake is cacheable and shared, and the alternative ships a trap (a dial that does nothing
  until someone clicks Clear). Rejected: dials read once with a re-bake on change (friendlier to
  write, but re-bakes on every knob move and hides what's live). Output: `Rgba16Float`, sized to
  `layer_box`, mipped, read with `sample_prepared(uv, blur)`.
- **P2 — Bakes never hitch the wall.** One render thread renders both legs, so a 50 ms bake on
  design is a 50 ms stall on the projector. The probe measures `prepare` per tile; the engine
  splits the box into tiles of ≤ 2 ms GPU and runs one tile per frame. A new layer starts drawing
  when its bake completes (then fades in through `_layer_fade`); a re-bake (shader edit, surface
  change) keeps the old result drawing and swaps on completion, so live coding never blinks.
  Over 1 s GPU in total is refused ("a bake this heavy belongs offline").
- **P3 — One bake per (shader text hash, `layer_box` + target shape, surface version)**, shared by
  both legs and by every layer that matches; the surface version moves with the bundle bake, the
  conditioning set (S2) and the wall dials (`surface_albedo` reads them live, S1). The cache lives
  beside the surface bundle, not in a leg. TAKE never re-bakes.
- **K12 — Slots (M2): 64 `vec4` per layer, gather-only.** `fn tick(i: u32) -> vec4<f32>`, once
  per slot per frame, into a 64×1 `Rgba32Float` ping-pong read with `textureLoad` (exact, so
  counters accumulate without drift). `slot(i)`: inside `tick` last frame's values, elsewhere this
  frame's. `tick` sees `state.*`, dials (`f_param`, `c_param`, `i_param`), `sample_image`,
  surface readers; no `uv`, no mask. Clear rules and sanitizer as K6/K9 (`slots_age()`). Per
  region: index by `region_index()` (≤ 64). Runs before the updates.
- **K13 — Steps + scale (M3) are descriptor-declared.** `"memory": { "steps": 1–4, "scale": 1 |
  0.5 | 0.25 }` (default 1, 1), validated against K7. Steps run back to back, swapping ping-pong;
  every region draw of step n finishes before step n + 1 starts. `effect()` reads the result
  upsampled. Adds `load_feedback(texel: vec2<i32>)` (exact, for automata) and
  `feedback_texel() -> vec2<f32>` (one memory texel in uv, for neighbour taps at any scale).

---

## Phase 1 — Surface reads (S1 + S1b): landed

**Open:**
- [ ] **Restate the reads gate as a per-tap price** (instead of "within noise of
  control"). Reads cost their taps, linearly. Fixture pack, region-bounded, composite p50:
  control 0.15 ms, eight sharp reads 0.47, the same with four of them blurred (16 more
  taps) 1.13. That is ≈ 0.04–0.05 ms per tap per full set of regions, about half a
  `sample_image` tap, and it matches skill `shader-craft`'s cost table. The earlier
  2.8 vs 0.6 ms reading was half overdraw: `surfaceReads` calls `region_sdf`, so it was
  inferred canvas-bound while its control stayed region-bound. Its descriptor now
  declares `"bounds": "region"`.
- [ ] **`edit-churn` reads 2–3× baseline** (effect.upsert p95 5.2 vs 2.77 ms, scene.load
  2.3 vs 0.85; gate PASS, busy GPU). A/B it against a pre-Phase-1 binary on a quiet
  machine. Suspects: every upsert now parses a bigger prelude (`MAP_*`, wall model,
  accessors), and every plan build stats the bundle inputs and requests SDF shapes. Fix
  only if one of them really is the cost.
- [ ] **On screen:** `grainLight` + the ported `surfaceWarp` at 60 fps under the flash cap.
  AFK runbook block B16 ([afk-test-session.md](afk-test-session.md)). Since the
  whole-level blur, `grainLight`'s 1.5 px "fine" flow read lands on a 2 px level: judge
  its lines there.
- [ ] **SDF slots are never freed** (`surface.rs`, `sdf_slots`). Every distinct shape an
  engine ever requested keeps its atlas slice. Past 256, new shapes stay unlanded, and
  `region_sdf` reads +1 ("deep inside") with only a log warning. At 1376×768 that is
  ≈ 135 MB at the cap. Revisit when a long session of merge-group or stage edits gets
  near it. Then evict the shapes no plan, retiring plan or feed holds, and re-pack.
- [ ] **Linux: the conditioning watch dies with its folder.** `watch.rs` arms
  `conditioning/` once (`conditioning_watched`). inotify watches an inode, so a deleted
  and recreated folder drops the watch, and its Create event is ignored. macOS FSEvents
  is unaffected, and nothing deletes the folder today (`refresh` unlinks single PNGs).
  Fix it before the Linux UI: re-arm on the folder's Create event and test on Linux.
- Not bugs, by design: the bundle key ignores the masks, because the engine's mask atlas
  is fixed at boot and the bundle's weights must match it. A changed pack restarts the
  engine.

**Shipped:** engine `render-core/src/surface.rs` (bakes + landing), prelude accessors +
aliases + `MAP_*` + `wall_albedo` extracted, bindings 11–13 (7 folded), `FrameState` /
`LayerParams.sdf` + layout tests, `ChangeKind::Surface` in `watch.rs`, `--still` waits for
the maps; PY catalog file + `maps.json` index (`wzrd/conditioning.py`, `test.py
conditioning`), the bench fixture (`test.py pack` writes a synthetic depth map + maps into
`render-core/perf/scenes/surface/conditioning/`), bench scenarios `surface-reads`,
`surface-reads-control`, `surface-bake` (+ the bench's `bench.touch` action);
`scripts/fx_still.py` / `fx_video.py` `--show` (a numpy port of the bundle bake); FX
`surfaceWarp` ported (cheaper on both shows, matches by eye), new generator `grainLight`,
skill `shader-craft` "Reading the surface" + five cookbook recipes (compile-checked by
`cookbook_blocks_compile`), one map table shared with skill `textureflow`. Baselines for `surface-reads` (1.37 ms GPU p95), `-control` (0.47) and `surface-bake`
(1.35) are written. Review fixes: whole-level blur reads
(S3), a failed bundle bake retries at the next plan build, a pack switch in `request_sdf`
drops the old pack's in-flight shapes, the watcher holds events inside its 50 ms window
instead of dropping them (a `maps.json` rewrite right after a scene save was lost),
`fx_still.py` computes `wall_luma` on the engine's coverage grid. Every show in
`projects/` now has its `maps.json`.

Done — see [render-engine.md](../reference/render-engine.md) §2.4 "Surface reads".

## Phase 2 — Wall gate + integrated dials (W1 + D1)

**Goal:** the operator can confine any layer's light to the wall with one fader, and a speed
knob can be ridden live without the picture jumping.

### W1 (ENG + APP)

- ENG: `wall_weight` in the prelude, constants tuned on `fey` + `kasbah_test2`; `LayerParams.wall`
  folded from `@wall`; `fs_main`'s uniform branch (W1); `@wall` accepted wherever `@opacity` is
  (`param.set`, scene overrides, feeds).
- APP: `@wall` in the layer mixer beside `@opacity`, through `src/state/actions.ts`; saved with
  the per-layer overrides; carried by `promote`.
- `fx_still.py` gains an override flag so stills can be made at `@wall` 1.

### D1 (ENG + FX)

- ENG: descriptor `integrate`, the per (leg, layer, param) f64 accumulator, `i_param`, the
  `clock`, `Carry::Replace` + TAKE copy, the load error, the offscreen closed form (D1).
- FX: `caustics` `speed` (seconds) and `surfaceWarp` Loop / Auto `speed` (bars) switched to
  `i_param`; skill `shader-craft`'s "Time × anything live jumps" trap now points at `integrate`.

### Phase 2 gate

- `@wall` 0: stills byte-identical to before on every library effect (`fx_still.py`).
- `@wall` 1 on both shows judged side by side: sky, glass and dark slate drop out, pale stone
  keeps its light.
- `surface-reads` with one layer at `@wall` 1 within noise.
- Riding `speed` 0 → max → 0 over a bar moves the picture smoothly (`check_frames` shows no
  frame-to-frame jump above the unridden baseline); `f_param` of an integrated dial still reads
  the dial; a bpm change mid-ride leaves a bars-clock phase continuous.
- Perf quick check green.
- **Doc pass:** `@wall` into [operator-ui.md](../reference/operator-ui.md) (mixer) and
  render-engine.md §2.4 (`fs_main` order); `integrate` / `i_param` into §2.4 and
  effects-library.md's conventions.

## Phase 3 — Memory (M1 + M1b + M1c)

**Goal:** an effect can keep a picture between frames (trails, echo, ink), safely, with a
verdict an agent can trust and a button the operator can press.

### M1 — memory core (ENG, plus the hub's film)

Per K1–K11 + K14: the `update` entry + its vertex mapping + the K6 sanitizer, `sample_feedback`,
`feedback_age`, the ping-pong pair per (leg, layer) created on first draw, run with the stages in
`encode_stages` (a stage with `update` runs it before its own pass), carried by `Carry::Replace`
under K9; `LayerParams.layer_box` + `memory_meta`; `state.dt` and the paused skip;
`layer.clearMemory` (RPC + Tauri command); `effect.describe`'s `memory` flag; the probe runs
`update`; `--still` warm-up + GPU-time pacing + `memory_stats`; GPU pass `memory`; the film
verdict in `upsert_effect` (hub). `scripts/fx_video.py --feedback` moved to the `update` model.

Tests: memory persists; clears on effect change and on `layer.clearMemory`; survives a dial and a
clip change; opacity 0 → 1 leaves it intact; a NaN update leaves 0; a muted layer runs no update;
`sample_feedback` without `update` is a load error; `--still --at 2` equals 120 frames live; at
speed 0 no update runs and the memory is byte-identical a second later; on a two-region layer
the memory under each region holds that region's own clip placement; a TAKE of a dial change
keeps live's memory, a TAKE that changes the effect id starts it at 0.
Benches: `memory-trails` (`lightTrails` on every region of a multi-region fixture, not merged, so
K4's per-region draws are what it measures) and `memory-canvas` (one canvas-sized memory, 3×3
update).

### M1b — memory effects (FX)

Each through the library gates (`fx_video.py --feedback`, then `fx_gate.py` on screen), each with
K15's `decay`:
- **`lightTrails`** (temporal + drift): from `library/prototypes/lightTrails/`, rewritten to
  `update` (trail only) + `effect` (clip × `base` + trail); its `dt` dial → `state.dt`. Delete the
  prototype once the library one passes.
- **`echo`** (spatial at a distance): the zoom/rotate tunnel around the region's centroid,
  decayed, the clip's bright parts written on top.
- **`inkBleed`** (neighbourhood + surface): light spreads like ink in wet paper, a 3×3 diffusion
  steered along `surface_flow` and stopped where `surface_albedo` drops, so it runs along mortar
  and pools on pale stone. The proof that memory and surface maps compose.

### M1c — clear button (APP)

"Clear memory" on a memory layer's row (shown when `effect.describe` says `memory`), through
`src/state/actions.ts`; targets the room's leg, so it exists in Design (preview how the piece
grows from empty after TAKE, K10) and in Live (restart it on the wall).

### Phase 3 gate

- All M1 tests pass.
- `memory-trails` holds 60 fps on the M2 with the `memory` pass ≤ 1 ms median.
- Dark gaps between regions measure black (`check_frames` lit fraction unchanged within 0.1 %).
- Headless `--still` and the app agree on a frame.
- An `upsert_effect` of each M1b effect replies with the film and `steady`; a deliberately
  unstable variant (decay > 1) replies `grows` or `blew up`.
- The three effects pass the library gates; Clear works in both rooms.
- Perf quick check green.
- **Doc pass:** the memory contract (K1–K11) into render-engine.md (§2.4 for WGSL, §2.1 for
  ordering with stages, §2.12 for `--still`); the film verdict into
  [mcp-server.md](../reference/mcp-server.md) or the `live-engine` skill; the effects + K15 into
  effects-library.md; Clear into operator-ui.md. Mark roadmap §5.16's feedback half done.

## Phase 4 — Bakes, slots, sim steps (P1 + M2 + M3)

**Goal:** the three heavier shapes, each capped by construction and each proven by one effect.
The three packages are independent; run them as parallel lanes.

### P1 — prepare (ENG, then FX)

Per P1–P3: the `prepare` entry, the call-graph purity check, the cache keyed by P3, tiling,
swap-on-complete, `sample_prepared`, probe `prepare_ms`, GPU pass `prepare`, bench
`prepare-tiles`. First user (FX): **`stoneCells`**, whose `prepare` snaps Voronoi cells to the
wall's edges and whose `effect()` lights them on the beat.
**Checks:** a 200 ms bake on design leaves live's p95 unchanged; a shader edit to `effect()` never
blanks the layer; a `prepare` calling `f_param` is a load error naming it; a bake over 1 s is
refused.

### M2 — slots (ENG, then FX)

Per K12: `slot(i)` / `slots_age()`, the `tick` entry, the 64×1 pair, run before the updates,
`effect.describe`'s `slots`, GPU pass `slots`, bench `slots`. First user (FX): `fireflies` gains
slot-driven wanderers with momentum, or a new `orbiters`.
**Checks:** the `tick` pass is under 0.05 ms; counters accumulate exactly over 10 000 frames;
slots follow K9/K10's clear and TAKE rules.

### M3 — sim steps + scale (ENG, then FX)

Per K13: the descriptor block, K7 validation, steps back to back, reduced-resolution memory,
`load_feedback`, `feedback_texel`, `memory_meta`'s scale code. First user (FX): a
**`reactionDiffusion`** generator (Gray–Scott, seeded at age 0, fed by `surface_albedo` so it
grows on stone and starves on glass, coloured in `effect()`). Bench `memory-steps` (4 steps at ½
scale on a large region).
**Checks:** a 4-step full-scale descriptor is refused with a message; `memory-steps` within 10 %
of `memory-canvas`; `reactionDiffusion`'s film says `steady` (if f16 makes it unstable, K5's
revisit applies).

### Phase 4 gate

The three packages' checks; their effects through the library gates; perf quick check green.
**Doc pass:** `prepare`, slots and steps into render-engine.md §2.4; the three effects into
effects-library.md. Then this plan is fully drained: move it to `docs/finished/` with only the
deferred note re-homed into [vj-toolbox.md](vj-toolbox.md).

## Deferred, with the trigger to revisit

Compute passes, read-write storage buffers, atomics, agent/particle systems (the compute.toys
Physarum: 50 000 agents scattering into an atomic trail buffer). Revisit when a piece needs more
than 64 independently moving things that deposit light. Then design it as its own effect kind
with a fixed agent budget, one simulation dispatch + one deposit, and the probe's cost gate. All
core WebGPU, so portability doesn't block it; only cost discipline does.
