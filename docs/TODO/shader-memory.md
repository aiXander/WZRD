# Shader inputs: surface maps, bakes, memory

> **Status: agreed with Xander (grilled 2026-11-04, reviewed and amended the same day).
> Phase 1 (surface reads) landed 2026-11-04 with gate items open ([Phase 1](#phase-1--surface-reads-s1--s1b-landed));
> Phase 2 (`@wall` + integrated dials) landed 2026-11-04, one on-screen item open ([Phase 2](#phase-2--wall-gate--integrated-dials-w1--d1-landed));
> Phase 3 (memory) landed 2026-11-04, on-screen items open ([Phase 3](#phase-3--memory-m1--m1b--m1c-landed));
> Phase 4 not started, cleared to start ([Phase 4 → Start conditions](#start-conditions-xander-2026-11-04)).
> Built in four phases, in order** ([Phases](#phases)): each phase lands, passes its own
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
| **2 — Wall gate + integrated dials** (landed) | **W1** the `@wall` layer override; **D1** integrated dials (`i_param`) | ENG + APP; ENG + FX | W1: Phase 1. D1: nothing | [Phase 2](#phase-2--wall-gate--integrated-dials-w1--d1-landed) (one item open) |
| **3 — Memory** (landed) | **M1** memory core (`update`, `sample_feedback`, `state.dt`, clear rules, the film verdict); **M1b** `lightTrails`, `echo`, `inkBleed`; **M1c** the Clear memory button | ENG, then FX + APP | Phase 1 (for `inkBleed` only) | [Phase 3](#phase-3--memory-m1--m1b--m1c-landed) (on-screen items open) |
| **4 — Bakes, slots, sim steps** | **P0** parse once (first); **P1** `fn prepare`; **M2** slots (`fn tick`); **M3** steps + scale. Each with one first-user effect | ENG, then FX | Phases 1 + 3 | [Phase 4 gate](#phase-4-gate) |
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
| `LayerParams` | `wall: f32` (+ 12 bytes pad) | 2 | folded from the `@wall` override as `opacity` is from `@opacity` (W1) |
| `LayerParams` | `params_i: array<vec4<f32>, 8>` | 2 | `i_param`'s integrals, parallel to `params_f` (D1). LayerParams is now 480 bytes; the uniform stride stays 512, so Phase 3's two vec4s still fit |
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
| `@wall` gate | 2 | per pixel, only when `@wall` > 0 | ~8 taps | bench `surface-reads-wall` |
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

## Decisions: wall gate + integrated dials (W1, D1) — Phase 2, landed

The contract as built is [render-engine.md](../reference/render-engine.md) §2.4 (`fs_main`
order, `wall_weight`, integrated dials) and §2.5 (the mixer); conventions in
[effects-library.md](../reference/effects-library.md). Ids kept because later phases cite them:

- **W1** every layer has an operator override `@wall` (0..1, default 0), applied by the engine
  after `effect()` behind a uniform branch, so 0 costs nothing and is bit-identical for every
  shader; one soft material gate `wall_weight` in the prelude, tuned once, never per effect.
  Rejected: a `wall` dial on every library effect.
- **D1** a float input may declare `integrate` (clock `seconds` | `bars`, optional `wrap`);
  `i_param(i)` reads ∫ value · d(clock), `f_param(i)` still reads the dial. Accepted
  consequence: an integrated phase drifts off the bar grid after a ride, so grid-locked modes
  (`surfaceWarp`'s Beat) keep the plain product. Not `noisePath`: its `cycle` divides the beat
  count, which ∫ value can't express.

## Decisions: memory (K1–K11, K14, K15) — Phase 3, landed

The contract as built is [render-engine.md](../reference/render-engine.md) §2.4 "Memory"
(and §2.12 for `--still`); the authoring guide is skill `shader-craft`, "Keeping a picture
between frames"; conventions in [effects-library.md](../reference/effects-library.md). Ids
kept because Phase 4 cites them:

- **K1** memory is a picture the effect writes in `fn update(uv)`, apart from its output.
- **K2** `sample_feedback(uv)`: last frame's inside `update`, this frame's inside `effect`.
- **K3** each part is on iff defined (naga/text detection, `effect.describe` `memory`);
  a reader without its writer is a load error.
- **K4** one memory per layer over its box, one scissored update draw per region pass.
- **K5** `Rgba16Float`. Revisit (nearest + manual bilinear on `Rgba32Float`) only if M3's
  reaction-diffusion is unstable in f16.
- **K6** operator dials never reach memory; the update sanitizes (NaN/Inf, ±65 000).
- **K7** cost caps by construction: `steps × scale² ≤ 1` (M3), slots 64, prepare tiled.
- **K8** `state.dt` (≤ 1/15); `dt` 0 skips the update.
- **K9** kept through dials, clips, hot-reload and any rebuild keeping effect + box +
  canvas; cleared by a new layer, effect id, box or canvas, and Clear.
- **K10** per plan, on demand; TAKE never shows design's memory on the wall. As built, the
  seed happens when the ramp **starts** (`seed_memory_from`), not at completion: doing it at
  completion would show design's memory through the fade, then pop. Slots (M2) follow the
  same rule; bakes (P3) and integrated dials carry. **Accepted by Xander (2026-11-04)**
  with its cost: pressing TAKE also resets the design monitor's memory (to live's for a
  layer the wall plays, to 0 for one new to the wall).
- **K11** offscreen tools simulate from 0 at 1/60 s, GPU-time paced.
- **K14** a memory effect's verdict is a 10 s film (hub `upsert_effect`) with a diagnosis.
- **K15** every memory effect has `decay` 0..1; retention per second = decay⁴.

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
  beside the surface bundle, not in a leg. TAKE never re-bakes. **A bake is dropped once no plan
  (design, live, a retiring plan or a feed) uses it** (Xander, 2026-11-04): the key carries the
  shader's text, so live coding makes a new bake per edit (≈ 11 MB canvas-sized), and a cache
  that only grows is Phase 1's never-freed SDF slots again, reached within ~100 edits.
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
- [x] **`edit-churn` slowdown: confirmed and diagnosed (2026-11-04), fix is Phase 4 P0.**
  Quiet-GPU ABBA vs the pre-Phase-1 binary (perf cache `9d9289031c68`): `effect.upsert`
  p95 3.2–3.6 → 5.4–5.6 ms, `scene.load` 1.2–1.3 → 2.4 ms. `sample` of a 10× longer churn:
  the time is naga's WGSL front end. The composed source (prelude + body + main) grew
  ≈ 16 → 30 KB (prelude 11.5 KB before Phase 1 → 24 KB now, plus the wall model), and one
  upsert parses it ~4×: `rpc::validate_wgsl`, `effects::mask_arg_used` (bounds inference,
  parse + validate), `gpu::compose_effect_source` (twice for a memory effect), and wgpu's
  own `create_shader_module`. The bundle stats and SDF requests are noise (< 2 %). Why it
  matters: in the app the render thread serves RPC, so a 5.5 ms edit eats a third of a
  frame while an agent live-codes.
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

## Phase 2 — Wall gate + integrated dials (W1 + D1): landed

**Open:**
- [ ] **On screen:** the `@wall` fader in the real shell, `@wall` 1 on the output window, five
  layers at `@wall` 1 at 60 fps, a ridden `speed` at 60 fps. AFK runbook block B17
  ([afk-test-session.md](afk-test-session.md)). Then judge `@wall` on a real wall: the
  thresholds were tuned on photos.

**Gate results:** `@wall` 0 byte-identical to before on all 46 library effects (bare and with
`fey`'s surface; `fx_still` vs the HEAD shaders). `@wall` 1 judged on `fey` + `kasbah_test2`:
slate roof, foliage, glass, sky and window voids close; pale stone, brick and mud stay; pale
gravel stays (it does return light). Perf on a quiet GPU: `surface-reads-wall` 1.54 ms vs
`surface-reads` 1.49 (GPU p95, baselined), quick check PASS. Ride (`--still`, one bar,
speed 0 → max → 0): largest frame step 0.98× (`surfaceWarp`) and 0.84× (`caustics`) of the dial
held at max, against 2.19× / 1.49× for the old `time × speed`; `check_frames` flash pass.
`f_param` of an integrated dial reads the dial and a bpm change leaves a bars integral
continuous (unit tests below). `cargo test --release` green.

**Shipped:** prelude `wall_weight` + `_WALL_*` constants, `LayerParams.wall` + `params_i`,
`fs_main`'s uniform branch (`effect_main.wgsl`); `compositor.rs` `LAYER_WALL` / `layer_wall`
and `Integrator` (carried by Replace and Mirror); `effects.rs` `Integrate` +
`check_i_params`; feeds accept `@wall`; tests `layer_wall_defaults_off_and_clamps`,
`integrated_dial_rides_smoothly_and_carries`, `bars_integral_survives_a_bpm_change`,
`integrate_parses_and_i_param_is_checked`; bench scenario `surface-reads-wall`. APP:
`MIX.wall`, `setWall`, `WallFader` in `LayerStack` + `FeedPieces`, undo label.
`scripts/fx_still.py --wall` (+ `fx_video.py`) and the closed-form `i_param`. FX: `caustics`
`speed` (seconds) and `surfaceWarp` `speed` (bars; Beat keeps the product) on `i_param`;
skills `shader-craft` (trap + `wall_weight`) and `live-engine`; the MCP descriptor schema
lists `integrate`.

Done — see [render-engine.md](../reference/render-engine.md) §2.4.

## Phase 3 — Memory (M1 + M1b + M1c): landed

**Open:**
- [ ] **On screen** (AFK runbook block B18, [afk-test-session.md](afk-test-session.md)): the
  three effects through `fx_gate.py run` (60 fps, flash cap), Clear in both rooms, a TAKE of
  a dial tweak keeping the trails, headless `--still` against the app's frame. Then delete
  `library/prototypes/lightTrails/` (superseded by the library one). Judge `inkBleed` on a
  real wall: on photos its grain-following is subtle.
- [x] **Re-baselined on a quiet GPU** (2026-11-04): `gpu.memory` 0.60 ms (`memory-trails`),
  0.44 ms (`memory-canvas`), `gpu.stages` 0.09 ms (`stage-source`). The earlier "busy"
  refusals were the gate reading its own previous bench (fixed: `perf_gate.py`
  `settled_pressure`).
- [ ] **A real `upsert_effect` through the hub** (the film path was tested against a fake
  render-core and by running `--still` by hand on `fey` / `kasbah_test2`; the app was down).
- [ ] **The film is slow: 10 s simulated takes ≈ 18 s wall** (5 s takes ≈ 10 s; 2.7 s of
  either is boot). Measured on `memory-trails`, and ¼ scale is no faster than ½, so it isn't
  pixel work: `still.rs::sim_frame` sleeps so the film uses ≤ 12 % of the GPU
  (`SIM_GPU_SHARE`, to spare a projector running beside it), and on Apple silicon a GPU
  kept that idle clocks down, inflating each frame's measured GPU time, so the sleep grows
  too (likely; unverified). Xander asked whether 5 s would do. **Not as is:** `diagnose`
  calls a memory `grows` when its last 2 s beat every earlier 2 s window by 10 %, and at 5 s
  a slow decay (≳ 0.75, retention decay⁴ per second) is still filling up, so long-trail
  settings would read `grows`. Options for Xander: (a) keep 10 s, fix the pacing (no throttle
  when no output is live; or pace by the bench's measured cost, not the down-clocked
  reading): expected a few seconds total; (b) 5 s with `diagnose` judging against the
  layer's own `decay` time constant (K15 guarantees the dial). Recommended: (a).

**Gate results:** `cargo test --release` green (244 lib + 6 `--still`), `cargo check` in
`wzrd-app/src-tauri` green; every M1 test in the plan pinned (`compositor.rs` memory tests,
`effects::memory_is_detected_and_readers_need_the_writer`, `still_cli`'s two memory tests).
Perf (M2, GPU busy): quick check PASS; `memory-trails` `memory` pass 0.56 ms median, frame
interval p95 1.9 ms uncapped (60 fps holds); `memory-canvas` 0.43 ms. Dark gaps on
`kasbah_test2` (4 regions): lit 0.006–0.026 % outside the regions for the three effects vs
0.013–0.020 % for `videoClip` (JPEG edges). Film verdicts on `fey` (all regions, ½ res,
10 s): `lightTrails`, `echo`, `inkBleed` steady, a decay-past-1 variant blew up.
Non-memory effects: all 46 library effects bit-identical to HEAD through `fx_still`.

**Shipped:** engine `memory.rs`, `fs_update` (`effect_update.wgsl`), binding 8,
`LayerParams.layer_box` + `memory_meta` (512 bytes, stride unchanged), `FrameState.dt`,
`EffectPipeline { draw, update }`, `PassPlan` memories (carry, tick, `encode_update`,
`clear_memory`, `seed_memory_from`), `layer.clearMemory`, probe runs `update`, GPU pass
`memory`, `--still` simulation + `--scale` + `--no-cost` + `memory_stats`, benches
`memory-trails` / `memory-canvas`. Found on the way: the GPU timer charged passes in enum
order, so `stages` (and `memory`) always read 0; it now charges in run order. Hub: the
film in `upsert_effect` (+ `test.py mcp` coverage), `fx_still.py` warm-up, `fx_video.py`
on the `update` model. FX: `lightTrails`, `echo`, `inkBleed` (group "Trails & memory"),
skill `shader-craft` section. APP: the `↺` Clear on `LayerStack` rows.

Done — see [render-engine.md](../reference/render-engine.md) §2.4 "Memory".

## Phase 4 — Bakes, slots, sim steps (P1 + M2 + M3)

**Goal:** the three heavier shapes, each capped by construction and each proven by one effect.
P0 lands first; then P1, M2 and M3 are independent and run as parallel lanes.

### Start conditions (Xander, 2026-11-04)

- Phase 3 committed; memory benches re-baselined (done, see Phase 3).
- **The on-screen checks (AFK blocks B16–B18) do not gate Phase 4**; they trail it, but run
  before any memory effect goes on a gig. If B18 finds the TAKE rule (K10) wrong, M2 slots
  change with it.
- K10 accepted as built; P3 gains the drop-when-unused rule.

### P0 — parse once (ENG, before P1)

The `edit-churn` regression (Phase 1 open list): one upsert parses the ~30 KB composed
source ~4×. P1 adds a fifth reader (the purity check on `prepare`'s call graph). Parse once
per body into one naga `Module` (+ `ModuleInfo`) and hand it to every reader:
`validate_wgsl`, bounds inference, memory detection (K3), P1's purity check, and wgpu itself
through `ShaderSource::Naga` (wgpu's `naga-ir` feature; core wgpu, so the Linux rule holds).
Keep the error path's line mapping (`prelude_newlines`). Don't cache by body hash to win the
bench: `edit-churn` alternates two bodies, so a cache would hide the real per-edit cost.
**Check:** `edit-churn` `effect.upsert` p95 at or under the pre-Phase-1 3.2–3.6 ms (ABBA vs
perf-cache binary `9d9289031c68` while it lasts), then `--update-baseline`.

### P1 — prepare (ENG, then FX)

Per P1–P3: the `prepare` entry, the call-graph purity check, the cache keyed by P3, tiling,
swap-on-complete, `sample_prepared`, probe `prepare_ms`, GPU pass `prepare`, bench
`prepare-tiles`. First user (FX): **`stoneCells`**, whose `prepare` snaps Voronoi cells to the
wall's edges and whose `effect()` lights them on the beat.
**Checks:** a 200 ms bake on design leaves live's p95 unchanged; a shader edit to `effect()` never
blanks the layer; a `prepare` calling `f_param` is a load error naming it; a bake over 1 s is
refused; 50 edits of a `prepare` effect leave one bake alive (P3's drop rule; `perf`
telemetry's memory row flat).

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
**Checks:** a 4-step full-scale descriptor is refused with a message; `memory-steps`' `gpu.memory`
within 10 % of `memory-canvas`' (baselined at 0.44 ms); `reactionDiffusion`'s film says `steady` (if f16 makes it unstable, K5's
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
