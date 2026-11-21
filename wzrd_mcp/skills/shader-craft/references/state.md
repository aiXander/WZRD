# State: memory, simulations, slots, bakes, blurred reads

For a shader that keeps something between frames, computes something once, or reads
more of the picture than one pixel. Which
mechanism fits which need is the skill body's "More than a frame"; this file is each
one's contract, with one worked example to show the calls. The examples are the smallest
thing that runs, not looks to start from. Every block compiles on the engine as it
stands. How the `upsert_effect` reply judges a memory effect (the film: `steady`,
`grows`, `dies`, `blew up`) is in skill `live-engine`.

- [Keeping a picture between frames: fn update](#keeping-a-picture-between-frames-fn-update)
- [Simulations: steps and scale](#simulations-steps-and-scale)
- [Small state: fn tick and slots](#small-state-fn-tick-and-slots)
- [Baking the wall once: fn prepare](#baking-the-wall-once-fn-prepare)
- [A blur of any size: blurred reads](#a-blur-of-any-size-blurred-reads)

## Keeping a picture between frames: fn update

Trails, echoes, ink, growth: define `fn update(uv: vec2<f32>) -> vec4<f32>` beside
`effect()`. The engine runs it first, into the layer's memory; `sample_feedback(uv)`
reads that memory (inside `update` last frame's, inside `effect` this frame's; any uv, so
a neighbour, a drift or a far point is one tap). `effect()` then draws clip + memory.

```wgsl
fn decay_factor(d: f32) -> f32 { return select(pow(clamp(d, 0.0, 1.0), 4.0 * state.dt), 0.0, d <= 0.0); }
fn update(uv: vec2<f32>) -> vec4<f32> {
    let drift = vec2<f32>(0.0, -30.0) * state.dt / state.resolution.xy;   // 30 px/s up
    let kept = sample_feedback(uv - drift).rgb * decay_factor(f_param(1u));
    let c = sample_image(uv);
    let new_light = c.rgb * smoothstep(0.5, 0.7, dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
    return vec4<f32>(max(kept, new_light), 0.0);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let shown = max(sample_image(uv).rgb, sample_feedback(uv).rgb);
    return vec4<f32>(shown, max(shown.r, max(shown.g, shown.b))) * mask;
}
```

- **Memory is apart from the output.** What `update` returns is what persists: return the
  trail alone and `effect()` adds the clip on top; return clip + trail and the clip itself
  smears with every drift.
- **`max` keeps the memory bounded** at any decay, and the film says `steady`. `+`
  accumulates: it needs a decay or a normalisation that balances what it adds, or it grows
  until the clamp.
- **`decay` is the convention (every memory effect has one, 0..1):** retention per second =
  decay⁴, through `decay_factor` above. Everything per frame scales by `state.dt` (it is 0
  while paused, and then no update runs).
- `feedback_age()` counts updates since a clear (0 on the first): seed there if needed.
- No `mask` in `update`: it covers the layer's whole box. Read `surface_coverage` /
  `surface_albedo` there to keep a simulation on the wall; memory reads 0 past the box, so
  light that must trail outside its regions needs a canvas layer.
- **Clears and carries.** Dial, clip and hot-reload edits keep the memory; a new effect, a
  new box (target change) or the operator's ↺ Clear start it at 0. A TAKE copies live's
  memory for the same layer and effect.
- Cost is the update's taps over the box, every frame (lightTrails on five regions:
  ~0.6 ms). A 3×3 neighbourhood is fine. GPU memory: two `Rgba16Float` textures over the
  box, per leg (a 1376×768 canvas layer ≈ 17 MB).

## Simulations: steps and scale

A simulation (reaction–diffusion, cellular automata, growth, erosion) needs more steps per
frame than one, and rarely full resolution. Declare both in the descriptor:

```json
"memory": { "steps": 4, "scale": 0.5 }
```

- `steps` 1–4: that many `update` calls a frame, back to back; each reads the picture the one
  before wrote (`sample_feedback` / `load_feedback`), so 4 steps run the sim 4× as fast.
- `scale` 1 | 0.5 | 0.25: the memory is the box at that fraction of the canvas resolution;
  `effect()` reads it upsampled (bilinear) through `sample_feedback` as before.
- **Budget: `steps × scale² ≤ 1`**, so a memory never costs more than one full-scale update:
  full scale = 1 step; ½ or ¼ = up to 4. Anything over is refused at load with what fits.
  Changing either starts the memory over (like a new effect).
- `feedback_texel()` = one memory texel in canvas uv (a canvas pixel at full scale, 2 or 4 at
  ½ or ¼): step neighbour taps by it, never by `1 / state.resolution`, or a 3×3 stencil
  skips texels at reduced scale.
- `load_feedback(texel: vec2<i32>)` reads one texel exactly (no filtering; 0 outside), for
  automata and stencils. Your own texel:
  `let me = vec2<i32>(floor((uv - layer.layer_box.xy) / feedback_texel()));` and the last one:
  `vec2<i32>(round((layer.layer_box.zw - layer.layer_box.xy) / feedback_texel())) - 1`.
  Clamp neighbours to it for a reflecting edge; reading 0 past the edge makes reaction–
  diffusion grow a stripe along the box.
- `feedback_age()` counts steps: with 4 steps the first frame's updates read 0, 1, 2, 3.
- Per-step rates: `state.dt` is the frame's, so a per-second rate spread over 4 steps uses
  `state.dt / 4` per step (a decay: `pow(d, state.dt)` per step = `d⁴` per second over 4).
  An explicit sim step has a stability limit: clamp it (`min(state.dt * 60.0, 1.0)`) rather
  than scaling past it at low frame rates.
- Memory is `Rgba16Float`: precise near 0, ~3 digits near 1. Store a quantity that sits near
  1 as its deficit (`1 − A`), or slow terms round away.

**Reaction–diffusion recipe** (Gray–Scott; library `reactionDiffusion` is the full piece,
with surface feeding, kick seeds and a rim), descriptor `"memory": {"steps": 4, "scale": 0.5}`:

```wgsl
fn update(uv: vec2<f32>) -> vec4<f32> {
    let t = feedback_texel();
    let me = vec2<i32>(floor((uv - layer.layer_box.xy) / t));
    let last = vec2<i32>(round((layer.layer_box.zw - layer.layer_box.xy) / t)) - 1;
    if (feedback_age() == 0u) {                 // seed: B spots on a 40-px grid
        let cell = uv * state.resolution.xy / 40.0;
        let b = 1.0 - smoothstep(0.08, 0.12, length(fract(cell) - 0.5));
        return vec4<f32>(0.5 * b, b, 0.0, 0.0);
    }
    let c = load_feedback(me).xy;               // (1 − A, B)
    var lap = -c;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            if (i == 0 && j == 0) { continue; }
            let w = select(0.05, 0.2, i == 0 || j == 0);
            lap += load_feedback(clamp(me + vec2<i32>(i, j), vec2<i32>(0), last)).xy * w;
        }
    }
    let f = 0.0545;                              // coral; 0.029 / 0.057 = labyrinth
    let k = 0.062 + 0.03 * (1.0 - smoothstep(0.2, 0.5, dot(surface_albedo(uv, 0.004), vec3<f32>(0.2126, 0.7152, 0.0722))));
    let h = min(state.dt * 60.0, 1.0);
    let a = 1.0 - c.x;
    let r = a * c.y * c.y;
    let u = c.x + h * (lap.x + r - f * c.x);    // u = 1 − A, so du = −dA
    let b = c.y + h * (0.5 * lap.y + r - (f + k) * c.y);
    return vec4<f32>(clamp(u, 0.0, 1.0), clamp(b, 0.0, 1.0), 0.0, 0.0);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let b = smoothstep(0.12, 0.38, sample_feedback(uv).y);
    return vec4<f32>(vec3<f32>(0.4, 0.8, 1.0) * b, b) * mask;
}
```

The kill rising off pale stone (`surface_albedo`) is what makes it grow on the wall and starve
on glass and sky. It reached a `steady` film on both test shows; its library version costs
~0.6 ms on seven regions.

## Small state: fn tick and slots

Things that move with momentum (wanderers, comets, a bouncing ball), envelopes that rise
and fall at their own pace, counters, a sequencer's step: define
`fn tick(i: u32) -> vec4<f32>`. The engine runs it once a frame for each of the layer's
**64 slots** (`i` = 0..63) and keeps what it returns; `slot(i)` reads a slot back (inside
`tick` last frame's value, in `update` and `effect` this frame's). Exact `f32`: a counter
adding 1 a frame stays whole for 77 hours.

```wgsl
// Up to 16 wanderers per region: slot = (position in the region's box 0..1, velocity).
fn tick(i: u32) -> vec4<f32> {
    let s = slot(i);
    let h = fract(sin(vec2<f32>(f32(i) * 12.9898, f32(i) * 78.233)) * 43758.547);
    if (slots_age() == 0u) {                       // seed after a clear
        return vec4<f32>(h, (h.yx - 0.5) * 0.4);
    }
    var v = s.zw + (vec2<f32>(0.5) - s.xy) * 0.8 * state.dt;      // pulled to the middle
    v += vec2<f32>(state.onset_low) * (h - 0.5) * 2.0 * state.dt;  // kicked on the beat
    let p = s.xy + v * state.dt;
    return vec4<f32>(p, v);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let b = region_bbox();
    let px = (b.zw - b.xy) * state.resolution.xy;
    var light = 0.0;
    for (var j = 0u; j < 16u; j++) {
        let i = region_index() + j * region_count();   // this region's slots
        if (i >= 64u) { break; }
        let d = ((uv - b.xy) / (b.zw - b.xy) - slot(i).xy) * px;
        light += exp(-dot(d, d) / 30.0);
    }
    return vec4<f32>(vec3<f32>(1.0, 0.8, 0.5) * light, min(light, 1.0)) * mask;
}
```

- **Gather-only.** A slot computes its own next value; it can read any other slot (a flock
  reading its neighbours), but can't write one. `effect()` loops over the slots it needs.
- **What `tick` sees:** `state.*` (time, `dt`, audio), every dial (`f_param`, `c_param`,
  `i_param`), `sample_image`, the surface readers. No `uv`, no mask. It runs with the
  LayerParams of the layer's **first drawing region** (`region_index()` 0 unless a pick
  hides it; `region_count()` is right): work per region in `effect()`, not in `tick`.
- **Per region:** give region `r` the slots `r, r + n, r + 2n…` (`n = region_count()`) and
  keep their state in the region's own box (0..1), as above: `tick` needs no geometry, and
  each region gets its own little system. A region past slot 63 gets none.
- **Riding a dial is free:** a speed dial that scales `state.dt` inside `tick` integrates
  itself (the state is the integral), so it never jumps and needs no `"integrate"`.
- `slots_age()` = ticks since a clear (0 on the first): seed there, and seed a slot that
  reads all 0 if a count dial can add slots mid-show. Paused (`dt` 0) or not drawing: no
  tick runs, slots hold. Clear (the ↺ on the layer) and a new effect reset them; dial,
  clip and target edits keep them; a TAKE copies live's for the same layer and effect.
- Sanitized like memory: NaN/Inf → 0, values clamp at ±1e30.
- **No verdict film for a slots-only effect** (the film is memory's): watch it move with
  `view_media` at close moments, and seed defensively.
- **Cost:** fixed, however much `tick` does (64 fragments: it's the pass, not the maths):
  ~0.05 ms GPU a frame per slots layer, ~0.1 ms of frame with the pass boundary on the M2.
  What scales is `effect()`'s loop over slots, per pixel: loop over the region's own.
  Library `orbiters` is the full piece (comets orbiting each region, kicks fling them).

## Baking the wall once: fn prepare

Some work depends only on the wall: cells cut along the mortar, a distance field from
its lines, a flow traced across it. Doing it per frame pays for it 60 times a second.
Define `fn prepare(uv: vec2<f32>) -> vec4<f32>` beside `effect()`: the engine runs it
once per layer box and wall, and `sample_prepared(uv, blur)` reads the result in
`effect()` (and `update()`), one tap per pixel (`blur` as in the surface reads; 0
outside the layer's box and before the bake lands).

**The bake holds the field; `effect()` decides.** A bake can only see the wall (below),
so it holds what the wall dictates (which cell a pixel is in, how deep inside it, the
line strength there); which cells light, when, how bright and in what colour stay live
in `effect()`.

```wgsl
// The distance to the wall's nearest drawn line, searched once over 9×9 blurred taps
// (324 texture reads a pixel): unthinkable per frame, one tap per frame once baked.
const REACH: f32 = 0.03;                           // how far the search looks, canvas heights
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let step = REACH / 4.0;
    let px = vec2<f32>(state.resolution.y / state.resolution.x, 1.0) * step;
    var best = REACH;
    for (var j = -4; j <= 4; j++) {
        for (var i = -4; i <= 4; i++) {
            let o = vec2<f32>(f32(i), f32(j));
            // blurred to the step, so a 1-px line between two taps still registers
            let line = conditioning(MAP_LINEART_XDOG, uv + o * px, step).r;
            if (line > 0.15) { best = min(best, length(o) * step); }
        }
    }
    return vec4<f32>(best / REACH, 0.0, 0.0, 1.0);   // 0 on a line → 1 at the reach
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let d = sample_prepared(uv, 0.0).r;
    let wave = fract(d * 3.0 - state.bar_phase);      // rings leave every line once a bar
    let i = exp(-wave * 8.0) * (1.0 - d);
    return vec4<f32>(vec3<f32>(0.9, 0.75, 0.5) * i, i) * mask;
}
```

On `fey` it costs 0.5 ms a frame for seven regions. Library `stoneCells` is the full
piece: Voronoi cells snapped to the wall's edges in `prepare`, lit on the beat in
`effect()`.

- **`prepare` is a pure function of the wall.** It may read the surface readers,
  `conditioning`, `region_sdf` / `region_inset` (measured on the layer's whole
  target), the region identity and `state.resolution`. Reaching (directly or through
  your own functions) a dial (`f_param` / `c_param` / `i_param`), `sample_image`,
  memory (`sample_feedback`, `feedback_age`, `slot`, `slots_age`), time, audio or any
  other `state` field is a load error naming what it reached. Why: one bake is shared
  by both legs and every layer with the same shader, box and wall, and kept until the
  shader or the wall changes; a dial in it would mean a re-bake per knob turn. So a
  size you want on a dial (the cell spacing) is a constant in the bake.
- **Four half floats per pixel** (Rgba16Float, about 3 significant digits): ids as
  `fract` hashes in 0..1, distances in canvas heights.
- **Cost.** The bake runs a slice per frame (~1 ms of GPU), so the wall never hitches.
  The probe reports `prepare_ms`; **over 1 s of GPU is refused**: bake that offline
  instead (a conditioning map, `texture_flow`). A new layer stays dark until its bake
  lands, then fades in; it lands in about 1 s per 15 ms of `prepare_ms` (an idle GPU
  clocks down: 200 ms took ~13 s), so keep a piece the operator will drop in live under
  ~50 ms. An edit keeps the old bake drawing until the new one lands (every edit of the
  shader text re-bakes). Per frame you pay only the `sample_prepared` taps. GPU memory:
  one mipped `Rgba16Float` over the box, shared (≈ 11 MB for a 1376×768 canvas box).
- `prepare` and `sample_prepared` are reserved names; `sample_prepared` without a
  `prepare` fails to load.

## A blur of any size: blurred reads

`sample_image_blur(uv, blur)` is `sample_image(uv)` blurred: the same picture (the clip
in its box, the stage before, the composite for a master effect), premultiplied.
`blur` is a feature size in canvas heights, as on the surface reads; the blur is close
to a Gaussian of sigma 0.75 × `blur` and tops out at 128 pixels. Any size costs the same
eight taps, and a size sweeps without steps, so a dial or the music can ride it.

Define `fn blur_source(uv: vec2<f32>) -> vec4<f32>` beside `effect()` and the read blurs
what that returns instead. It can call anything `effect()` can (the clip, dials, time,
audio, the wall), so it is how a blur gets a threshold, an edge detector or a generator's
own shapes in front of it:

```wgsl
// Bloom: only the clip's light over a threshold glows, at two sizes.
fn blur_source(uv: vec2<f32>) -> vec4<f32> {
    let c = sample_image(uv);
    let over = max(dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) - f_param(0u), 0.0);
    return vec4<f32>(c.rgb * over, over);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let c = sample_image(uv);
    let glow = sample_image_blur(uv, 0.01).rgb + sample_image_blur(uv, 0.05).rgb;
    let col = c.rgb + glow * f_param(1u);
    return vec4<f32>(col, max(c.a, max(col.r, max(col.g, col.b)))) * mask;
}
```

- **Cost.** A layer whose shader text calls `sample_image_blur` gets a soft image: the
  engine draws the picture and its mips once a frame, ≈ 0.4 ms at 1080p on the M2, then
  each read is ≈ 0.1 ms. For comparison a sharp tap far from the pixel is ≈ 0.06 ms, a
  15-tap disc ≈ 0.95 ms.
- **A dial that turns the blur off.** The engine can't see which branch a shader takes,
  so an `if (glow > 0.0)` around the read saves the read but not the 0.4 ms. Mark the
  dial in the descriptor, `{"name": "glow", "type": "float", …, "gates_blur": true}`, and
  the engine skips the soft image while that dial is 0 (several marked dials: while all
  are 0), by its scene value, a driver or the operator's knob alike. The read then
  returns an old or empty picture, so scale it by the dial, as the bloom above does
  with `f_param(1u)`. The mark on a shader without `sample_image_blur` is a load error.
- **What it is a blur of.** Without `blur_source`: the image, transparent outside its
  box. With one: its return, drawn over the image's box, or over the region when the
  layer has no image (a canvas layer: the whole frame), so a generator can glow its own
  shapes. `blur` 0 reads the picture sharp at canvas resolution. Inside `blur_source`
  the read is plain `sample_image`.
- **Light that leaves the region.** A glow reaches past the shape it comes from; the
  mask cuts it at the region's edge like any other light. `"bounds": "canvas"` lets it
  spill.
- **Several regions.** Each region's picture is drawn into the one soft image in its
  own box; where the boxes overlap the later region's is what both read.
- **`sample_feedback_blur(uv, blur)`** is `sample_feedback` blurred, with the same size
  rule and taps. Inside `update` it is last frame's memory, inside `effect` this
  frame's. A memory whose shader calls it keeps mips (a third more memory, a few small
  passes per update step). It turns a spread into one read: `max(new_light,
  sample_feedback_blur(uv, 0.01) * decay)` in `update` is light that bleeds outward
  every frame. The memory holds still while the transport is paused, so its blur does too.
- **The pre-flight probe does not count the soft image or the memory's mips**: add
  ≈ 0.4 ms to its `predicted_p95_ms` for a blurred layer.
- `blur_source`, `sample_image_blur` and `sample_feedback_blur` are reserved names.
