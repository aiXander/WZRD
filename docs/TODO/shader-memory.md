# Shader inputs: surface maps, bakes, memory

> **Status: agreed with Xander (grilled 2026-11-04), not started. Everything below lands for the
> 7 Nov 2026 chateau gig (`projects/fey`).** Before the first engine change, tag the then-HEAD
> `gig-fallback-2026-11` and keep a release build of that app on disk, so the gig can fall back to
> it. Build order: S1 → D1 → M1 (+M1b, M1c) → P1 → M3, with S1b/S1c running as subagent lanes
> once S1 lands; M2 is deferred. `fey` already has the full set S1 reads (`packs/main/depth.png`,
> the conditioning folder), so it is the test show beside `kasbah_test2`. Xander asked to build feedback now (pulled forward from the
> post-gig toolbox, [vj-toolbox.md](vj-toolbox.md) T2b), then to widen the plan so effects can
> **condition on the surface they light**. Replaces the feedback half of roadmap §5.16
> ([render-engine-roadmap.md](render-engine-roadmap.md)); §5.16's global `post` chain stays
> there. Current engine state: [reference/render-engine.md](../reference/render-engine.md) §2.1
> (stages), §2.2 (pack, mask atlas, edge-fade bake), §2.4 (effect WGSL contract). **Sibling lane,
> landed uncommitted 2026-11-04:** `wzrd/conditioning.py` writes `<show>/conditioning/<id>.png`
> (11 maps, catalog `MAPS`, test `python test.py conditioning`), the hub remakes the folder after
> `build_pack` and after the depth map lands (`tools.py::_refresh_maps`, scene's pack only),
> `show_info` lists them (`maps`), `map:<id>` resolves like `asset:<name>`, and skill
> `shader-craft` tells agents to bind a map on `image`. S0 below is the split between it and
> this plan; S1 consumes its files and owns the small changes it needs there. Wall physics:
> [reference/wall-model.md](../reference/wall-model.md). Library conventions:
> [reference/effects-library.md](../reference/effects-library.md).

## The model

Today an effect is one pure per-pixel function, `effect(uv, mask)`. What it can know about the
wall is thin and uneven: the lit photo only through `sample_image` and only when no clip is bound
(`"default": "surface"`), the dark photo through a slot borrowed from clip fades
(`sample_image_alt`, unbound mid-fade), and `sample_depth`. Anything derived from them is
recomputed every frame although it never changes: `surfaceWarp`'s `wall_broad` is a 24-tap disc
of the photo per pixel per frame, its depth `smooth` 9 taps × 4 steps, `edgeRunner`'s edge
distance an 8-tap mask ring. And nothing persists between frames.

This plan gives every effect the same four-function shape. Each part is opt-in by being defined,
each has a fixed cost class, and each is priced by the probe:

| Write | Runs | Read with | For |
|---|---|---|---|
| nothing (engine + hub) | once per pack / map change | `surface_*(uv, blur)`, `conditioning(MAP_*, uv, blur)`, `region_sdf(uv)` | the wall itself: photo, albedo, depth, normals, grain, edges, line art |
| `fn prepare(uv) -> vec4` | once per (shader, box, surface), tiled | `sample_prepared(uv, blur)` | the effect's own heavy analysis of the wall (flow fields, cells on the stones) |
| `fn tick(i: u32) -> vec4` | 64×/frame | `slot(i)` | small state: wanderers with momentum, envelopes, counters |
| `fn update(uv) -> vec4` | 1–4×/frame over the layer's box | `sample_feedback(uv)` | a picture kept between frames: trails, echo, ink, growth |
| `fn effect(uv, mask) -> vec4` | every frame (required) | — | the light on the wall |

Order per frame: tick → update(s) → effect. `prepare` and the surface bake sit outside the frame
loop. Every reader is canvas uv in, explicit LOD (legal in branches and at displaced uvs).

| Package | What it adds | Lane | Needs |
|---|---|---|---|
| **S1** surface maps | the derived surface bundle, the conditioning folder loaded as textures, `region_sdf` / `region_inset`, accessors; old surface reads become aliases; the catalog file + folder index on the Python side (S2) | ENG | — (the conditioning lane has landed) |
| **S1b** surface effects | two library effects ported to it, one new surface-conditioned effect; `shader-craft` "Reading the surface" | FX | S1 |
| **S1c** `wall` dial sweep | every library effect gains a `wall` dial (0 = as today, 1 = light only where the stone returns it) | FX (subagents) | S1 |
| **D1** integrated dials | a descriptor dial the engine integrates over time (`speed` that never jumps) | ENG | — |
| **M1** memory core | `fn update` + `sample_feedback`, `state.dt`, the memory verdict | ENG | — |
| **M1b** memory effects | `lightTrails`, `echo`, `inkBleed` (the last one surface-conditioned) | FX | M1 (+S1 for `inkBleed`) |
| **M1c** clear button | operator "Clear memory" per layer | APP | M1 |
| **P1** prepare | `fn prepare` + `sample_prepared`, cached, tiled | ENG | M1's pipeline variant, S1 |
| **M2** slots | `fn tick`: 64 persistent `vec4` per layer | ENG | **deferred** (no gig look needs it) |
| **M3** sim steps + scale | the update runs 1–4× per frame at full, ½ or ¼ resolution | ENG | M1 |
| deferred | compute passes, read-write storage, atomics, agents/particles | — | a piece that needs them |

**Order (agreed):** S1, D1, M1, P1, then M3. S1 and D1 are independent of everything, M1 runs
alongside them, and P1 and M3 follow M1 independently of each other. S1b and S1c start when S1
lands. M2 is deferred, with the agent systems below.

## Ranking (why this shape)

Effort S/M/L in engine scope. "Risk" = chance an effect built on it is heavy.

| Capability | Effort | New looks | Perf risk | Verdict |
|---|---|---|---|---|
| Surface bundle (derived maps + loaded conditioning maps, mipped) | M | light that follows grain, mortar, edges, line art, depth; light only where the wall returns it | none per frame; taps are cheaper than today's per-frame analysis | **S1** |
| Signed distance to the region edge | S (the edge-fade worker already runs distance transforms) | outlines, insets, edge runners, rims | negative: 1 tap replaces a ring | **S1** |
| Integrated dial | XS, CPU only | a speed knob ridden live without the picture jumping | none | **D1** |
| Temporal + spatial memory | S | trails, echo, decay, freeze, ink, advection, tunnels | low: taps per pixel over the box | **M1** |
| Per-effect bake | S on top of M1 | anything the house maps don't cover (cells on stones, LIC flow, distance to bright windows) | none per frame; one-off cost tiled | **P1** |
| Slots | S–M | objects with momentum, sequencers, custom envelopes | very low: 64 invocations | **M2, deferred** |
| Extra steps + reduced resolution | S on top of M1 | reaction-diffusion, cellular automata, growth, erosion | medium, capped (K7) | **M3** |
| Atomics, compute, storage buffers, particles | M–L | thousands of agents depositing light | high, unbounded by shape | **deferred** |

Three reframings behind this:

- **Surface analysis is a bake, not a shader's job.** The wall doesn't move, so anything derived
  from its photos is computed once and read with one tap. A mip chain makes "at any scale" free:
  a broad read is one LOD, not a 24-tap disc.
- **Spatial feedback is not a separate feature.** `sample_feedback(uv)` takes any uv, so
  neighbours, drift or far points are the same call; cost scales with taps and the probe
  measures it.
- **Persistent state is a tiny texture, not a storage buffer.** A 64×1 `Rgba32Float` ping-pong
  written by a fragment pass: no compute pipeline, no races, no atomics, deterministic.

## Decisions: surface maps (S0–S6)

- **S0 — Two producers, one consumer rule.** The wall's maps come from two places, and each makes
  what it is good at:
  - **`wzrd/conditioning.py` (offline, OpenCV, landed)** writes `<show>/conditioning/<id>.png`
    at the canvas size, white = the feature, black = nothing, remade by the hub after
    `build_pack` and after `estimate_depth` (for the pack the scene plays). Its first readers are
    generators (TextureFlow shape input, diffusion masks, the flat-colour regions for
    `map_shape_input_to_ip_masks`; Nano Banana) and humans. It owns every map that is a
    *picture*: thresholded, line-traced, quantized or colour-coded, and the normals.
  - **The engine (this plan)** derives only what a PNG can't carry: float precision (the photos
    in linear light, the structure tensor, depth), and per-shape data that must follow the mask
    atlas and the layer's target live (`region_sdf`, which tracks identity edits and merged
    groups without a hub round trip).
  - **Shaders read both through accessors and never bind a map on `image`.** Binding a map PNG
    takes the clip's slot, so a clip effect can't also read the wall; S1 loads the conditioning
    folder into its own texture. Shaders already binding a map as `image` keep working. **When
    S1 lands**, skill `shader-craft`'s "Reading the surface" paragraph (today: "binds like a
    keyframe … a clip effect can't also read a map this way") is replaced by S1b's section, and
    `wzrd/conditioning.py`'s module docstring drops "any PNG binds as an effect's `image`". The
    server instructions' `map:<id>` and the `textureflow` paragraph stay: they are the
    generators' path.
  Rejected: the engine re-deriving the conditioning maps on the GPU (two definitions of "the
  edges" that drift, and Canny's hysteresis is awkward in a fragment pass); generators reading
  engine-derived maps (they want the thresholded pictures, and the hub has the PNGs already).
- **S1 — One derived bundle, shared by everything.** `surface_tex`: a `texture_2d_array<f32>`,
  `Rgba16Float`, canvas size, full mip chain, one per loaded pack (both legs play one pack:
  `Core::pack`), bound in every layer pass. Built by a GPU bake (`shaders/surface_bake.wgsl`) from
  the pack's lit crop, dark surface and `depth.png`, at pack load and whenever one of them changes
  (the path + mtime checks of `GpuContext::load_surface_depth` / `load_surface_alt`, with the
  decode moved off the render thread). It holds: the lit crop (linear); the dark surface,
  level-matched to the lit crop's mean (`load_surface_alt`'s level); depth; the union of the raw
  region masks, as the blur weight below; and the lit luma's **structure tensor** in
  doubled-angle form `(gxx − gyy, 2gxy, gxx + gyy)` on log luma (exposure-invariant). Three
  layers; channel packing is internal, the accessors (S3) are the contract.
  **Why doubled-angle:** averaging those three channels *is* the Gaussian-smoothed structure
  tensor, so the mip chain gives grain orientation at any scale for free, and the opposite
  gradients either side of a mortar line reinforce instead of cancelling.
  **The photo layers are stored weighted** (value × w, and w, with w = 0.02 + 0.98 × the region
  union), so a blurred read is a normalized blur: `mip(v·w) / mip(w)`. That is `surfaceWarp`'s
  `wall_broad` rule (taps weighted by the mask, floor 0.02) made general: sky beside a roofline
  never bleeds into the wall's broad tone, and outside every region (a canvas layer) it falls back
  to a plain blur. One tap still: v·w and w sit in the same texel.
  **Albedo is not baked; `surface_albedo` computes it** from the lit read with the wall model's
  own albedo (`wall_model.wgsl`: reflectance ÷ `wall_luma`, `reflectance_contrast`, clamped to
  `albedo_max`; no projector colour, no `amount`), with `wall_luma` and those two dials in
  `FrameState`. One definition with the Design room's wall prediction, and a `wall_model.json`
  edit reaches shaders live with no re-bake.
- **S2 — The conditioning folder loads as a second texture.** `conditioning_tex`: a
  `texture_2d_array<f32>`, `Rgba8Unorm` (data, not sRGB), canvas size, mipped with the bundle's
  downsample. **One layer per catalog map, layer = the map's catalog index, no channel packing**:
  a grey PNG loads as `(v, v, v, 1)`, so `conditioning()` is one tap with nothing to unpack. An
  absent map's layer is zero and its bit in `FrameState` is clear.
  **The catalog is one file, `library/conditioning_maps.json`** (`[{id, index, what}]`, indices
  frozen and append-only: a new map is a new index, a retired one keeps its index and reads
  absent). It is the only list: render-core `include_str!`s it and generates the prelude's
  `MAP_<ID>` constants (`lineart_xdog` → `MAP_LINEART_XDOG`) when it composes the prelude;
  `wzrd/conditioning.py`'s `MAPS` reads ids and descriptions from it and keeps only the functions,
  and `test.py conditioning` checks every catalog id has one. No second constant list to keep in
  step, so no cross-language vector test. The conditioning lane shipped without the file: S1
  writes it and moves `MAPS` onto it.
  **The folder carries an index, and the engine loads by it, not by file mtimes.**
  `conditioning.refresh` writes `conditioning/maps.json` last, atomically:
  `{"pack": "packs/<name>", "maps": [ids]}`. The engine loads a set only when `pack` is the pack
  it plays, else reads every map absent and warns. The render-core watcher (`watch.rs`, today the
  scene's folder only) also watches `<show>/conditioning/` for `maps.json`; a change decodes the
  set on a worker and lands it like an edge fade (`feather_landed`: plans re-point their bind
  groups), one texture layer per frame, and re-checks `depth.png` (the hub rewrites the index right
  after a depth map lands). **Why:** with "mtime at the next plan rebuild" the engine reads
  whatever the folder holds when some unrelated edit rebuilds the plan: the new pack's maps over
  the old pack when `build_pack` leaves `scene.json` on its old pack (its `blocked` case), a set
  half rewritten during the hub's ~1 s refresh, or nothing new at all after a depth map lands
  mid-show (no rebuild follows it).
- **S3 — Accessors speak sizes, not LODs.** `blur` is a feature size in canvas heights (0 = full
  resolution; the same unit as `region_sdf`, `surfaceWarp`'s radii and `conditioning.py`'s
  scales); the prelude turns it into `log2(blur × height)`. `blur > 0` reads through a 4-tap
  B-spline on the mip (the bilinear-weights trick `surfaceWarp` already uses), because a bilinear
  read of a high mip shows blocks; `blur == 0` is one bilinear tap. Mips use a binomial
  downsample, not a box. All clamp to the canvas. Binding 5's sampler gains linear mip filtering
  for this (every texture it reads today has one mip, so nothing else changes): no new sampler.

  ```wgsl
  // derived (S1)
  surface_lit(uv, blur) -> vec3<f32>      // the lit crop, linear light
  surface_dark(uv, blur) -> vec3<f32>     // the dark photo, level-matched; = surface_lit without one
  surface_albedo(uv, blur) -> vec3<f32>   // put light where it reads: ~1 lit stone, ~0 sky/glass/voids/dark slate
  surface_depth(uv, blur) -> f32          // 1 nearest … 0 no surface, as sample_depth; 0 everywhere without a depth map
  surface_flow(uv, blur) -> vec4<f32>     // (dir.xy along the grain in uv space, coherence 0..1, edge strength)
  // loaded (S2)
  conditioning(MAP_LINEART_XDOG, uv, blur) -> vec4<f32>   // the PNG's stored values; 0 when absent
  surface_normal(uv, blur) -> vec3<f32>   // depth_normals decoded + renormalised; (0,0,1) off the surface or absent
  surface_coverage(uv, blur) -> f32       // surface_mask: 1 surface, 0 sky/voids; 1 when absent
  // per shape (S4)
  region_sdf(uv) -> f32                   // + inside, − outside, canvas heights
  region_inset(uv) -> f32                 // 0 at the edge → 1 at the deepest point, linear
  // checks
  depth_bound() / surface_dark_bound() / conditioning_bound(MAP_…) -> bool
  ```

  **Conventions follow the conditioning maps, so what an agent sees on the sheet is what it
  reads:** normals x right, **y up**, z toward the viewer (trap, said in the accessor's comment:
  uv.y runs down, so moving along a normal in uv is `uv + vec2(n.x, -n.y) * k`; `surface_flow`'s
  direction is already in uv space, because its one job is moving uvs); coverage 1 = surface,
  0 = sky/voids. `region_inset` is linear; `regions_distance.png` is its square root (a display
  curve), so `sqrt(region_inset(uv))` reproduces the picture. Where an engine read and a map
  overlap (`region_sdf` vs `regions_distance` / `regions_outline`, `surface_flow` vs
  `edges_direction`, `surface_lit(uv, blur)` vs `surface_soft`), the engine read wins for shaders
  (float, signed, per shape) and the PNG stays the generators'; they still load, since one rule
  for every map is simpler than a list of exceptions. No `regions_coverage` accessor: "on my
  target" is `region_sdf(uv) > 0`, "on the wall" is `surface_coverage`.
  **Footguns the skill states once:** gate "is there a wall here" with `surface_coverage` (1 when
  unknown), never with `surface_depth > 0` (a show without a depth map reads 0 everywhere, so the
  piece goes dark); `conditioning()` returns stored values (`surface_soft` is sRGB-encoded,
  `edges_direction` is a hue code: use `surface_flow`); the accessor names and `update` /
  `prepare` / `tick` are reserved at module scope (no library, show or prototype shader defines
  one today).
  Old names stay forever as aliases: `sample_depth(uv)` = `surface_depth(uv, 0)`;
  `sample_image_alt` / `image_alt_bound()` = `surface_dark` / `surface_dark_bound()` on every
  layer, which **retires the fade-slot borrow** and its "unbound while the layer's image fades"
  caveat. `sample_image` with `"default": "surface"` is unchanged.
- **S4 — Region distance is its own small atlas, one slice per shape.** `sdf_atlas`: `R16Float`,
  at **half** the canvas resolution (a distance field is smooth, so bilinear rebuilds it to well
  under a pixel, at 0.5 MB per slice instead of 4 MB for a full-res float channel in the mask
  atlas, whose format doesn't change). Signed distance of the **raw** mask (the edge fade is the
  operator's look, not the shape) in canvas heights, plus the shape's deepest inside distance,
  both via a new `LayerParams.sdf` (slice, 1 / deepest). **A shape is a set of regions:** a region
  alone for a plain pass; the union of the layer's whole target for a `merge: true` layer's
  passes and for everything that runs once per layer (`update`, `prepare`, `tick`, stages). Why
  not one SDF per mask-atlas slice: a merged layer draws each member from its own slice with a
  shared frame (`compositor.rs::merged_surface`), so a per-slice SDF would draw the seams between
  members as edges, and a once-per-layer pass would have no shape at all. Computed off the render
  thread with `feather.rs`'s exact distance transform, at pack load (every region) and when a
  layer's target names a new set (identity edit, new `pick`), cached by the sorted slice list;
  until a shape lands it reads deep inside (`region_sdf` = +1, `region_inset` = 1).
  `Bounds::infer` treats `region_sdf` / `region_inset` like `sample_mask`: reading the shape away
  from the pixel is how an outer glow lights outside it, so the region scissor would clip it.
- **S5 — Agents see the maps before using them.** `show_info` → `maps` (landed) lists every
  conditioning map with its path and a line; `view_media` shows one. The engine-only reads have
  close pictures already: `surface_flow` ≈ `edges_direction.png` (hue = direction),
  `region_inset` ≈ `regions_distance.png` squared, `surface_albedo` ≈ the lit photo with the
  wall's mean brought to 1. To see a read exactly at a given blur, an agent draws it: a three-line
  effect returning it, judged by the author reply's thumbnail. A shader conditioned on a map
  nobody looked at is a guess. Rejected: a `render-core --still --surface-maps` sheet cached by
  pack mtime (a second picture of what the folder already shows, plus a cache to keep fresh).
- **S6 — New maps go through the catalog.** A model-made map (later MoGe's own normals, which
  beat depth-derived ones, or a material segmentation) lands as a conditioning PNG with a catalog
  index (no engine change: the loader is generic and the constant is generated), or, if it needs
  float precision, as a pack file the S1 bake reads (as `depth.png` is). Engine code changes only
  for the second kind.

Memory, once per process (not per leg or layer), at 1376×768: the bundle ≈ 34 MB (three mipped
`Rgba16Float` layers), the conditioning maps ≈ 62 MB (eleven mipped `Rgba8Unorm` layers), about
double each at 1920×1080 (≈ 190 MB together); SDF slices 0.5 MB per shape. Accepted. Packing the
one-channel maps would save ≈ 30 MB at the price of a channel layout, unpack code and its test.

## Decisions: memory, bakes, slots (M1, P1, M2, M3)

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
  Inside `update()` it is **last frame's** memory; inside `effect()` **this frame's**. Outside the
  memory's box it reads 0.
- **K3 — Each part is on iff defined.** `update`, `prepare`, `tick` are detected from the parsed
  module (like `Bounds::infer`) and reported by `effect.describe` as
  `{"memory", "prepare", "slots", "steps", "scale"}`. Calling a reader without its writer
  (`sample_feedback` without `update`, …) is a load error with a prescriptive message.
- **K4 — Memory covers the layer's box, once per layer.** The update runs like a stage
  (reference §2.1): one pass over the layer's box (`box_scissor`), merged identity, white mask,
  before the composite. The texture is sized to that box (+ 1-texel pad), so memory cost follows
  the region. A layer over scattered regions therefore pays for a near-canvas box; per-member
  boxes (a memory per member) get built only if bench `memory-trails` says so. The mask cuts once, in `effect()`, so dark stays dark. A sim that must stay on the
  wall reads `surface_coverage` / `surface_albedo` inside `update`; one that must stay on its
  target reads `region_sdf`, which there measures the layer's whole target (S4).
- **K5 — `Rgba16Float`, linear, any meaning.** Memory holds whatever the effect wants (light,
  concentrations, a velocity), never scaled by `mask`. 8-bit rejected: slow decays stall.
  `Rgba32Float` isn't filterable without a feature we may not request; revisit only if M3's
  reaction-diffusion proves unstable in f16 (then nearest-only + manual bilinear).
- **K6 — Operator dials never reach memory.** Opacity, `@mute`, `_layer_fade`, clip fades and
  masters apply to the wall output only; fading a layer down and up keeps its trails. The update
  wrapper sanitizes: NaN/Inf → 0, clamped to ±65 000, so one bad frame can't poison memory.
- **K7 — Cost caps by construction.** Per update: `steps × scale² ≤ 1` (M3), so a memory update
  never costs more than one full-resolution pass over the box. Slots: 64, fixed. Prepare: tiled
  (P2). Beyond that the probe measures each part (it runs `tick`, `prepare`, `update` too) and
  refuses like any heavy shader.
- **K8 — `state.dt`** = transport time advanced this frame (speed master applied, 0 when paused),
  clamped to ≤ 1/15 s so a hitch can't blow up a sim. Takes `FrameState._pad1`. (`FrameState`
  grows anyway for S1/S2, see Plumbing.) At speed 0 memories freeze (intended). Spatial ops (a 3×3 blur) advance per
  frame, not per second; the wall runs at 60, so only offscreen tools notice. Document, don't
  engineer.
- **K9 — When memory clears (to 0).** Kept: dial changes, clip changes, hot-reload (live coding
  stays continuous; K6 guards blow-ups), any rebuild leaving the layer's effect + box + canvas
  unchanged (carried like a stage output through `Carry::Replace`). Cleared: new layer, effect id
  changes, box or canvas changes, operator Clear (RPC `layer.clearMemory {leg, layer}`).
  `feedback_age() -> u32` = updates since the last clear, so an effect can seed itself at 0.
  Hot-reload keeping memory is deliberate (live coding stays continuous); an author who wants
  a restart presses Clear.
- **K10 — Per plan, on demand, like stages.** Each leg holds its own memories, and so does each
  feed (reference §2.11: a feed draws its piece in a `PassPlan` of its own). An update runs only
  if its layer draws (muted, picked out, an undrawn design leg: nothing runs, memory waits). A
  retiring layer keeps updating while it fades. **TAKE never copies memory (Xander, 2026-11-04):**
a memory layer that is new on live, or whose effect id changed, starts at 0 and grows on the
wall; a layer live already plays with the same effect + box keeps its memory through TAKE (K9's
"kept" rules, so a TAKE of a dial tweak never blanks the trails). The operator previews the
grow-from-empty on design with Clear (M1c). Slots (M2) follow the same rule. Bakes (P3) and
integrated dials (D1) do carry across.
- **K11 — Offscreen tools simulate up to the time asked.** `render-core --still --at …` on a
  memory scene runs every frame from 0 at a fixed 1/60 s (`still.json` reports `warmup_frames`;
  warns past 60 s simulated). **`--still` is paced by its own GPU time, not by a 60 fps cap:** at
  most ~2 ms of GPU per 16.7 ms of wall clock, measured with the timestamps it already takes, so
  it still can't crowd a projector (the reason for today's cap, reference §2.12) but a ½-res
  memory film takes a second or two instead of real time. Without `TIMESTAMP_QUERY` the 60 fps
  cap stays. Rejected: keeping the cap and cutting K14's film to 3 s (misses the slow white-outs
  the film exists to catch).
  The probe warms up a few frames before timing.
  `scripts/fx_video.py --feedback` moves to the `update` model; `fx_still.py` warms up memory
  effects.
- **K12 — Slots (M2): 64 `vec4` per layer, gather-only.** `fn tick(i: u32) -> vec4<f32>`, once
  per slot per frame, into a 64×1 `Rgba32Float` ping-pong read with `textureLoad` (exact, so
  counters accumulate without drift). `slot(i)`: inside `tick` last frame's values, elsewhere this
  frame's. `tick` sees `state.*`, dials, `sample_image`, surface readers; no `uv`, no mask. Clear
  rules and sanitizer as K6/K9 (`slots_age()`). Per region: index by `region_index()` (≤ 64).
- **K13 — Steps + scale (M3) are descriptor-declared.** `"memory": { "steps": 1–4, "scale": 1 |
  0.5 | 0.25 }` (default 1, 1), validated against K7. Steps run back to back, swapping ping-pong;
  `effect()` reads the result upsampled. Adds `load_feedback(texel: vec2<i32>)` (exact, for
  automata) and `feedback_texel() -> vec2<f32>` (one memory texel in uv, for neighbour taps at any
  scale).
- **K14 — A memory effect's verdict is a short film, not a frame.** Feedback bugs are invisible
  in one frame: the usual failures are a white-out after 20 s or trails that never show. For an
  effect with `update`, `upsert_effect` also runs `--still` on the layer's box at ½ resolution for
  10 s simulated with audio pinned at peak, and replies with frames at 1, 3 and 10 s plus one
  diagnosis from the memory's per-channel mean/max over time: `steady`, `grows` (mean still rising
  at 10 s, or max at the clamp), `dies` (all zero by 10 s), `blew up` (sanitizer fired).
  `still.json` gains `memory_stats` to carry it. Under K11's GPU-time pacing the film adds a
  second or two to such a reply.
- **K15 — Every memory effect exposes `decay` (library convention, Xander 2026-11-04).** One
  scalar dial with that exact id on every effect with `update`, so the operator always finds
  "how long the trails last" in the same place (and MIDI maps it once): 0 = memory gone next
  frame, 1 = never fades, default a medium persistence; the effect maps it to its own per-frame
  factor with `state.dt` (so it means the same at any frame rate). The engine doesn't enforce it;
  skill `shader-craft` states it and the library gate checks it.
- **P1 — `fn prepare(uv) -> vec4<f32>` is a pure function of the wall.** It sees the surface
  readers (with `region_sdf` measuring the layer's whole target, S4), the merged region identity
  and `state.resolution`, and **nothing that changes**: no
  `state` time/audio, no `f_param` / `c_param`, no `sample_image`, `sample_feedback` or `slot`. A
  call reaching one is a load error naming it (checked on naga's call graph from `prepare`).
  Rule for authors: *bake the field, decide in `effect()`*; thresholds, colours and speeds stay
  live dials. Why so strict: a pure bake is cacheable and shared, and the alternative ships a
  trap (a dial that does nothing until someone clicks Clear). Rejected: dials read once with a
  re-bake on change (friendlier to write, but re-bakes on every knob move and hides what's live). Output: `Rgba16Float`, box-sized,
  mipped, read with `sample_prepared(uv, blur)`.
- **P2 — Bakes never hitch the wall.** One render thread renders both legs, so a 50 ms bake on
  design is a 50 ms stall on the projector. The probe measures `prepare` per tile; the engine
  splits the box into tiles of ≤ 2 ms GPU and runs one tile per frame. A new layer starts drawing
  when its bake completes (then fades in through `_layer_fade`); a re-bake (shader edit, surface
  change) keeps the old result drawing and swaps on completion, so live coding never blinks.
  Over 1 s GPU in total is refused ("a bake this heavy belongs offline").
- **P3 — One bake per (shader text hash, layer box + target shape, surface version)**, shared by
  both legs and by every layer that matches; the surface version moves with the bundle bake, the
  conditioning set (S2) and the wall dials (`surface_albedo` reads them live, S1). TAKE never
  re-bakes.
- **D1 — Integrated dials.** A scalar input may declare `"integrate": true` or
  `"integrate": { "wrap": 1.0 }`: the shader's `f_param` then receives ∫ value · dt (transport dt,
  speed master applied), accumulated in f64 on the CPU per (leg, layer, param), wrapped by `wrap`
  (the period the shader is periodic in: 1 for cycles, 6.2832 for radians) or, without one, under
  the same precision rule as `state.time`. Carried by `Carry::Replace`, copied at TAKE with the
  clock. This retires the "time × a live dial jumps" trap in skill `shader-craft` for the common
  case (`caustics`, `surfaceWarp` and `noisePath` `speed`); slots stay for real state.

## Performance safety, one table

| Path | Runs | Cap | Probe / bench |
|---|---|---|---|
| Surface bake + map load + SDF | once per pack / map set / new target shape; decode and distance transforms on a worker like edge fades, landing one texture layer per frame | bench scenario `surface-bake` | GPU pass `surface` |
| `surface_*` / `conditioning` / `region_*` read | per tap | priced like a `sample_image` tap; `blur > 0` = 4 taps | inside the effect's ms |
| `prepare` | once per P3 key, ≤ 2 ms per frame | ≤ 1 s total | `prepare_ms` + tile count; pass `prepare` |
| `tick` | 64 invocations / frame | fixed | pass `slots` |
| `update` | `steps` / frame over the box | `steps × scale² ≤ 1` | pass `memory` |
| `effect` | every frame | the existing bands | as today |

Memory bytes (box-sized `Rgba16Float` × 2 per memory layer per leg, canvas-sized ≈ 17 MB at
1376×768) are reported in `perf` telemetry, not capped: no realistic show gets near a limit on
the M2's unified memory.

## Plumbing (all packages)

- Group 0 grows: 8 `feedback_tex`, 9 `prepared_tex`, 10 `slots_tex` (`textureLoad`,
  unfilterable-float binding), 11 `surface_tex`, 12 `conditioning_tex`, 13 `sdf_atlas`. Binding 7
  (`depth_tex`) folds into 11; binding 5's sampler gains linear mip filtering (S3), so no new
  sampler. 9 sampled textures and 2 samplers per stage, under `Limits::default()`'s 16 / 16; every
  format used is core (`Rgba16Float`, `R16Float`, `Rgba8Unorm` filterable; `Rgba32Float` rendered
  to and `textureLoad`ed only), so `Features::empty()` holds. Every pass binds 1×1 dummies when a
  part is off (`gpu::layer_bind_group` and its stage/canvas siblings stay the only constructors).
- `LayerParams` gains `memory_meta: vec4<u32>` (feedback age, slots age, flags, spare) and `sdf:
  vec4<f32>` (S4); keep `layer_params_layout_matches_wgsl` green. `FrameState`: `dt` takes
  `_pad1`, plus one `vec4<u32>` (conditioning present bits, dark bound) and one `vec4<f32>`
  (`wall_luma`, `albedo_max`, `reflectance_contrast`); it has no layout test today, so add one
  like `LayerParams`'.
- `shaders/effect_main.wgsl` gets entry points for `update` (with the K6 sanitizer), `prepare`
  and `tick`; one pipeline variant each, no blend.
- Compositor: per (leg, layer) memory and slot pairs, created on first draw, carried by
  `Carry::Replace` under K9, run with the stages in `encode_stages` (a stage with `update` runs
  it before its own pass); the prepare cache lives beside the surface bundle (P3), not in a leg.

## S1 — surface maps (ENG)

Engine: derived bundle + bake shader (weighted photo layers, structure tensor), mips, the
generic conditioning loader keyed by `conditioning/maps.json`, the watcher on that file, the
off-thread decode + land, accessors + aliases (`surface_albedo` importing `wall_model.wgsl`'s
albedo), `MAP_*` constants generated from the catalog, the per-shape SDF atlas from the feather
worker's distance transform, `Bounds::infer` counting `region_sdf`. Python (the conditioning
lane's code, owned here): `library/conditioning_maps.json`, `MAPS` reading it, `refresh` writing
`maps.json` last; skill `shader-craft`'s map paragraph and `conditioning.py`'s docstring per S0
(S1b writes the replacement section).
Tests: the aliases read what they read today (`sample_depth`, `sample_image_alt` on the kasbah
pack); mip mean equals the base mean; a blurred `surface_lit` beside a region edge doesn't take
in the sky beyond it; `surface_albedo` equals `wall_model.wgsl`'s albedo at `amount` 1 for the
show's dials; `region_sdf` is 0 on the raw mask's edge within one canvas pixel, and a merged
group's has no zero crossing on the seam between members; `conditioning(MAP_X, uv, 0)` equals
`<id>.png` at texel centres for every catalog map; every catalog id has a Python function; a
`maps.json` naming another pack reads every map absent; a `maps.json` rewritten after boot lands
without a plan rebuild, and so does a `depth.png` that lands with it. Bench `surface-bake` and
`surface-reads` (eight reads on the seven gig regions). Doc pass: contract into reference §2.4,
the folder index into `mcp-server.md`'s conditioning paragraph.

**Gate:** `surface-reads` within noise of the same effect without reads; `surfaceWarp` ported
(S1b) measures lower than today's 0.22 / 0.75 ms on one kasbah region.

## S1b — surface effects (FX)

- **`surfaceWarp`**: `wall_broad` (24 taps of the photo + 24 of the mask) → `surface_lit(uv,
  comp_blur)`, not `surface_albedo`: `compensate` divides by the photo itself so that rest ÷
  divisor is ≈ 1, and albedo is that photo rescaled by `wall_luma` and clamped. S1's weighted blur
  keeps `wall_broad`'s rule that sky never brightens a halo along a roofline. Depth `smooth` →
  `surface_depth(uv, blur)`; `lit_dark`'s `sample_image_alt` → `surface_dark`. Judged side by side
  in `fx_still.py` (the kernel changes from a disc to the mip's B-spline, so not pixel-identical),
  cheaper. One behaviour change, for the better: with a clip bound and `compensate` > 0 it now
  divides by the real wall, not by the clip's own blur.
- **`edgeRunner`** is being removed from the library (with `aurora` and `traces`, uncommitted in
  the tree on 2026-11-04). If it stays out, the cookbook's edge-lit inset is the `region_sdf`
  proof; if it comes back, its two mask rings (8 taps + 4 per step) → `region_sdf`.
- **One new effect** proving the bundle (proposal: **`grainLight`**, light that crawls along the
  wall's own grain: streaks advected along `surface_flow`, brightest where coherence is high and
  albedo returns it, so mortar lines, carvings and planks carry it and blank plaster stays dark).
- `shader-craft`'s **"Reading the surface"** is rewritten (replacing today's bind-a-map-on-
  `image` paragraph): look at the maps first (`show_info` → `maps`, `view_media`); a map id is
  `MAP_` + the id in capitals; weight light by `surface_albedo` so it lands where it reads; follow
  `surface_flow` instead of scrolling; draw on the wall's own lines with
  `conditioning(MAP_LINEART_XDOG…)` / `MAP_EDGES_CANNY` rather than a Sobel of the photo; read
  broad with `blur`, never with tap rings; never bind a map on `image`; plus S3's footguns
  (coverage not depth, y-up normals, raw map values). It shares one "which map for which job"
  table with the `textureflow` skill's map paragraph, with a column for each consumer, so the two
  can't disagree. Cookbook: edge-lit inset (`region_sdf`), grain flow, line art lit on the beat,
  depth-ordered reveal (`MAP_DEPTH_CONTOURS`), normal-lit raking light.

## S1c — the `wall` dial on every library effect (FX, subagents)

**Agreed with Xander, 2026-11-04:** every effect in `library/effects/` (clip FX, stylize, house
looks, generators) gains one scalar dial `wall`, 0..1, default 0: at 0 the effect is exactly as
today, at 1 its light lands only where the wall returns it (pale stone yes; sky, glass, voids,
dark slate, gravel no). Motivation: a 16:9 canvas over a facade
includes sky and ground that canvas-wide generators light for nobody.
- **One definition, in the prelude:** `wall_weight(uv) -> f32` = `surface_coverage(uv, b)` ×
  a smoothstep on `luma(surface_albedo(uv, b))` at a small material-scale blur `b`. It is a soft
  material gate, not a multiply by albedo: the wall already multiplies the light by albedo
  physically, and doing it again would print the wall's texture into the light twice. The
  effect's last line becomes `out * mix(1.0, wall_weight(uv), f_param(WALL))`; `mix(1, w, 0)`
  is exactly 1, so `wall` = 0 is bit-identical. Thresholds and `b` are tuned once on `fey` and
  `kasbah_test2`, never per effect.
- **New effects carry it too:** skill `shader-craft` makes `wall` part of the effect template,
  and the library gate checks it, beside K15's `decay`.
- **Lanes:** S1 must land first (the dial reads S1's accessors). Two subagents in worktrees split
  the library by kind and run in parallel with the engine work after S1. Each runs `fx_still.py`
  at `wall` 0 (must match today's still exactly) and at 1 on both shows (judged side by side).
  The on-screen `fx_gate.py` runs go into one block in `docs/TODO/afk-test-session.md`. The
  sweep covers whatever is in `library/effects/` when it runs (other lanes are adding and
  removing effects). How library edits reach `~/WZRD/effects` follows
  [effects-library.md](../reference/effects-library.md)'s seeding rules.
- **Gate:** every library effect has `wall`; `wall` = 0 stills are identical to before; perf
  within noise in bench `surface-reads`.

## M1 — memory core (ENG)

Per K1–K11 + K14: `update` entry + sanitizer, `sample_feedback`, `feedback_age`, the memory
pair, `layer.clearMemory` (RPC + Tauri command), `state.dt`, `--still` warm-up, probe runs
update, `effect.describe` flags, the K14 film verdict, GPU pass `memory`.
Tests: memory persists; clears on effect change and on `layer.clearMemory`; survives a dial and a
clip change; opacity 0 → 1 leaves it intact; a NaN update leaves 0; a muted layer runs no update;
`sample_feedback` without `update` is a load error; `--still --at 2` equals 120 frames live.
Bench `memory-trails` (lightTrails on the seven gig regions) and `memory-canvas` (one
canvas-sized memory, 3×3 update).

**Gate:** `memory-trails` holds 60 fps on the M2 with the `memory` pass ≤ 1 ms median; dark gaps
between regions measure black (`check_frames` lit fraction unchanged within 0.1 %); headless
`--still` and the app agree on a frame.

## M1b — memory effects (FX)

Each through the library gates (`fx_video.py --feedback`, then `fx_gate.py` on screen):
- **`lightTrails`** (temporal + drift): from `library/prototypes/`, rewritten to `update` (trail
  only) + `effect` (clip × `base` + trail); its `dt` dial → `state.dt`.
- **`echo`** (spatial at a distance): the zoom/rotate tunnel around the region's centroid,
  decayed, the clip's bright parts written on top.
- **`inkBleed`** (neighbourhood + surface): light spreads like ink in wet paper, a 3×3 diffusion
  steered along `surface_flow` and stopped where `surface_albedo` drops, so it runs along mortar
  and pools on pale stone. The proof that memory and surface maps compose.

## M1c — clear button (APP)

"Clear memory" on a memory layer's row (shown when `effect.describe` says `memory`), through
`src/state/actions.ts`; targets the room's leg, so it exists in Design (preview how the piece
grows from empty after TAKE, K10) and in Live (restart it on the wall).

## P1 — prepare (ENG)

Per P1–P3: entry point, call-graph purity check, cache keyed by P3, tiling, swap-on-complete,
`sample_prepared`, probe `prepare_ms`. First user (FX): a `stoneCells` effect whose `prepare`
snaps Voronoi cells to the wall's edges and whose `effect()` lights them on the beat. Bench
`prepare-tiles`. **Gate:** a 200 ms bake on design leaves live's p95 unchanged; a shader edit to
`effect()` never blanks the layer.

## D1 — integrated dials (ENG)

Per D1, plus switching `caustics`' and `noisePath`'s `speed` to it. **Gate:** riding `speed`
0 → max → 0 over a bar moves the picture smoothly (`check_frames` shows no frame-to-frame jump
above the unridden baseline).

## M2 — slots (ENG) — deferred

**Deferred (Xander, 2026-11-04):** no gig look needs objects with momentum. K12 stays the design;
revisit with the agent systems below. Per K12: `slot(i)` / `slots_age()`, the `tick` entry, the pair, run before the updates. First user
(FX): `fireflies` gains slot-driven wanderers with momentum, or a new `orbiters`. Bench `slots`.
**Gate:** the `tick` pass is under 0.05 ms.

## M3 — sim steps + scale (ENG)

Per K13. First user (FX): a `reactionDiffusion` generator (Gray–Scott, seeded at age 0, fed by
`surface_albedo` so it grows on stone and starves on glass, coloured in `effect()`). Bench
`memory-steps` (4 steps at ½ scale on a large region). **Gate:** a 4-step full-scale descriptor
is refused with a message; `memory-steps` within 10 % of `memory-canvas`.

## Deferred, with the trigger to revisit

Compute passes, read-write storage buffers, atomics, agent/particle systems (the compute.toys
Physarum: 50 000 agents scattering into an atomic trail buffer). Revisit when a piece needs more
than 64 independently moving things that deposit light. Then design it as its own effect kind
with a fixed agent budget, one simulation dispatch + one deposit, and the probe's cost gate. All
core WebGPU, so portability doesn't block it; only cost discipline does.
