---
name: shader-craft
description: "Writing or reworking a WGSL effect that holds frame rate and looks rich and unusual on a real surface: the engine's light model, a menu of visual structures, what costs what, compile traps. Load before writing an effect; skill live-engine has the API."
metadata:
  kind: guide
---

# Shader craft

What is particular to WZRD, tested on this engine and its compiler. Judgment,
not rules: a look that earns its cost is worth it. The API (`effect(uv, mask)`,
`f_param`, `sample_image`, descriptors) is in skill `live-engine`. Compile-tested
helpers and complete looks to copy: `load_skill("shader-craft", "references/cookbook.md")`.

## The loop

0. **Effect or generator?** Does it change a clip, or make its own picture? That
   decides its descriptor and which tab it lands on (skill `live-engine`, "Generators").
1. **Choose a structure before a colour.** Pick from the menu below and say in
   one line why it suits this surface. An effect is finished as a concept when it
   could not be mistaken for tinted noise.
2. **Write it from the cookbook's helpers**, with a mask early-out and dials with
   honest `max` values.
3. **Read the verdict:** `upsert_effect`, on a design layer, for the probe band.
   Its thumbnail is one frame, and always black for a clip effect.
4. **Watch it move:** `view_media(["layer:<id>"], at=[…], on_wall="both")` (a
   generator alone: `effect:<id>`) renders the layer at the moments you pick, as
   projector light and on this wall. Choose them for what you're judging: close ones
   (0.1, 0.2, 0.4) for flicker and speed, spread ones (1, 3, 10, 30) for a memory that
   builds. Done when all hold:
   - most of its box is true black and `lit` reads about 10–40 %;
   - the structure survives without audio (the render pins audio at its peak, so
     check in the code that no audio driver alone carries it);
   - nothing shimmers or hard-clips; hot areas roll toward white;
   - the band is green, or yellow for a stated reason (one hero layer).

## How light works here

Most shader knowledge comes from Shadertoy, whose output chain differs. Here,
`effect()` writes into a linear float buffer, layers add, and the final pass
clamps and sRGB-encodes.

| Shadertoy habit | Here |
|---|---|
| `pow(col, 1/2.2)` at the end | Leave it out: the output stage encodes. Adding it washes everything out |
| A 0–1 ramp as brightness | A linear ramp reads mostly bright. Square it (`x*x`) for an even fade and a darker floor |
| Cosine palette as published | Those coefficients assume display space. Square the result or it comes out pale (`iq_palette` does) |
| `c_param` as the picked colour | Hex arrives as raw byte/255 with no sRGB decode, so `#808080` shows as `#bcbcbc`. `c.rgb * c.rgb` restores the picked colour |
| Glow `pow(0.01/d, 1.2)` or `0.01/d` | The tail never reaches 0 and lights the whole wall as a rectangle (measured 100 % lit; 24 % after the fix). Subtract a floor: `max(glow - 0.12, 0.0)` |
| Negative colour values get clamped | They stay in the float buffer and **subtract** from the layers beneath, cutting holes. End with `max(col, vec3<f32>(0.0))`; signed noise and wide-gamut Oklab both go negative |
| NaN is harmless | It poisons that pixel across every layer. Guard `pow`/`sqrt`/`log` of a negative, `normalize(0)` and `x/0` |

## Looking rich

- **Thin light on black.** A filled region is a wash; a line is an event. Tint
  over warped noise measured 100 % lit and read as fog, the same field with
  energy shaped and coloured from its warp read 31 % and looked like liquid.
- **Lines that hold their width.** Divide the distance by the field's own
  derivative: `d / fwidth(n)` gives a constant-width contour on any slope. `pow(band, 10)`
  fattens wherever the field flattens. Take `fwidth` before any branch.
- **Colour from the structure.** Drive hue from the warp's intermediate values
  (`q`, `length(q)`, a band index), not from a dial alone. Two or three related
  hues, moving together with energy: hot core toward white, cool edge.
- **Even colour: Oklch.** A hue sweep in HSV swings wildly in brightness (yellow
  blazes, blue vanishes); Oklch holds it level at about the same cost as a cosine
  palette, and its output is already linear.
- **Roll off, never clip.** `1 - exp(-col)` on the final colour desaturates hot
  areas the way real light does and leaves room for other layers.
- **Build in scales, then detune them.** Large slow form, medium drift, fine
  detail. Rotate and scale octaves by a non-integer (`2.01`, not `2.0`) so their
  peaks don't line up on a grid.
- **Compose per region.** `region_bbox()` gives a local 0–1 frame so a form fits
  its shape; `region_centroid()` anchors blooms; `region_index()/region_count()`
  make ordered cascades across a group; `region_seed()` desyncs copies. This is
  what tinted full-frame shaders can't do.
- **Dither dark gradients, scaled to brightness.** Slow darks band at 8 bits. The
  usual fixed ±1 step lit half of the true-black pixels in a test ramp and added
  ~10× the noise in the darks. `dither()` in the cookbook scales with `sqrt(col)`:
  black stays exactly 0, error fell about 4× against no dither.
- **Pixels are big.** Fade octaves before they drop under about 3 projector
  pixels; size lines in pixels with `fwidth`, not in uv.

## Structure menu

Each is a cookbook look. Costs are GPU ms for one full 1080p layer on the M2
(uncapped, so about ×2 at 60 fps); regions cost their share of that.

| Structure | Cookbook | Reads as | Lit | ms |
|---|---|---|---|---|
| Sine-warp turbulence | `liquid-glow`, `filaments` | Liquid, smoke, threads | 36–40 % | 0.7–1.0 |
| Iso-lines of a warp | `topographic`, `etched-warp` | Maps, wood grain, etched metal | 10–30 % | 0.6–1.1 |
| Domain warp coloured by its warp | `warp-colour` | Marble, oil, nebula | 30–40 % | 1.2 |
| Gyroid slice | `gyroid-lines` | Morphing wire, no scroll | 22–33 % | 0.6 |
| Space folding | `fold-mandala` | Sacred-geometry lace | 13–43 % | 0.7 |
| Truchet tiles | `truchet-weave` | Woven circuits | 38–51 % | 0.5 |
| Voronoi edges | `cells` | Cracked glass, cells | 40 % | 1.8 |
| Log-polar grid | `log-polar-web` | Endless spiral tunnel | 11 % | 0.3 |
| Derivative-damped noise | `eroded-cloud` | Clouds, eroded rock | 42 % | 0.8 |

Combine them: a menu item's output can be another's domain (gyroid lines through
turbulence, contours of a warp). Sharper identity usually comes from one strange
choice pushed hard rather than more layers. For more distance from generic: fold
the domain before the structure (`abs`, `fract`, polar, log-polar), read a field
as contours rather than brightness, or use a band index or orbit value as colour.

## Moving with the music

- **Move through the field, don't slide over it.** Scrolling reads as wallpaper.
  Animate a warp phase, a z-slice (`vec3(xy, t)` through a gyroid), or
  counter-rotating layers. The surface itself never moves: no global shake.
- **Time × anything live jumps.** Phase is `time * rate`, so changing `rate` jumps
  by its change × all elapsed time: an hour in, +0.01 moves 36 radians. For a
  `speed` dial, declare `"integrate": true` on it and build the phase on
  `i_param(i)` (∫ speed dt, kept by the engine) instead of `state.time * f_param(i)`:
  a ride then bends the motion. A phase written in bars (`bars * speed`) takes
  `"integrate": {"clock": "bars"}`; add `"wrap": 1.0` (or 6.2832) when the shader
  is periodic in that. `f_param(i)` still reads the dial. Keep the plain product
  only where the motion must land on the bar grid (a hit per bar): an integrated
  phase drifts off it after a ride. `time * audio` still jumps: have audio offset a
  phase instead.
- **Kicks travel.** Rather than flashing the whole region, launch a ring from
  `region_centroid()` with `state.beat_phase` as its radius and `state.onset_low`
  as its strength. It reads as far more musical and keeps the room's flash count down.
- **Shape envelopes.** Fast attack, slow decay: `exp(-k * beat_phase)`. Sines feel
  like breathing, not hitting. Onsets into brightness or size; `state.audio_*` into
  density, warp, colour.
- Sync with `state.bar_phase` / `beat_phase`. It must still look alive in silence:
  audio adds to a moving base.
- Hard flashes stay at or below 2.5 per second and in phase across regions.
  The audience may be lying down looking up.

## Restyling a clip

For an effect that processes footage rather than generating light; complete
examples are in `library/effects/` (`docs/reference/effects-library.md` has the
reasoning and each one's measured cost).

- **Generated clips boil.** Read a blur before any threshold, edge or band: a few
  taps in a ring. A Sobel on raw footage changes about 5× as much as the noise it
  was given; two rings and a difference of Gaussians about half that.
- **Compare against a pattern that stays put** (a screen, line set or grid), so noise
  only breathes the marks. Sample per cell only if the cell is meant to be seen.
- **Footage sits low.** An S-curve pivoting at 0.5 crushes it; pivot near 0.38.
- **Neighbour reads clamp into the box, with `min`/`max` of its corners:** a flipped
  clip's box runs backwards.
- **Look without the screen:** `view_media(["layer:<id>"])` for a layer, and for a clip
  effect on test frames `uv run scripts/fx_still.py sheet <effect> --frames a.png b.png`,
  with `check` for the black floor and noise sensitivity.

## A keyframe that breathes

One striking image rather than a clip. Ask `nano_banana` for the subject and its light
with everything else pure black (`#000000`), positions kept from `image_1`; `check_frames`
shows `haze` if it isn't. Declare `{"name": "image", "type": "image"}` (it takes no
`f_param` slot), pass `"image": {"clip": "<keyframe>", "placement": "canvas"}`, read it
with `sample_image(uv)`, and displace or sweep light across it.

## Reading the surface

An effect can read the wall it lights, for about the price of a `sample_image` tap,
whatever its `image` is (a clip effect too). **Look before you condition:**
`show_info` → `maps` lists the show's maps with a line each; `view_media` one of them.
A shader conditioned on a map nobody looked at is a guess.

`blur` is a feature size in canvas heights: 0 = one sharp tap; anything > 0 is a
smooth B-spline at the nearest octave of that scale (`1.0 / state.resolution.y` =
smooth at full resolution; sizes snap to octaves, so to sweep a blur on a dial, mix
two reads). **Read broad with `blur`, never with a ring of taps**: it costs four taps
whatever the size. A sharp read is about half a `sample_image` tap. Every blurred read
pays per pixel, every frame, so read each one once and reuse it (`surface_albedo`
reads `surface_lit` itself).

| Read | Gives |
|---|---|
| `surface_lit(uv, blur)` / `surface_dark(uv, blur)` | the wall under the projector's white / at show time, linear; a blurred read never takes in the sky beside a roofline |
| `surface_albedo(uv, blur)` | where light reads: ~1 lit stone, more on pale stone, ~0 sky, glass, voids, dark slate |
| `surface_depth(uv, blur)` | 1 nearest … 0 no surface; 0 everywhere without a depth map (`depth_bound()`) |
| `surface_flow(uv, blur)` | `(dir.xy, coherence, edge)`: the way the wall's lines run; `uv + f.xy * d` moves d canvas heights along them. Sign is arbitrary. Read with a blur (one pixel always has a direction) |
| `surface_normal(uv, blur)` | x right, **y up**, z to the viewer; (0,0,1) off the surface or without one |
| `surface_coverage(uv, blur)` | 1 surface, 0 sky and voids; 1 when unknown |
| `wall_weight(uv)` | 0..1, where the wall returns light: pale stone, brick, mud 1; sky, glass, dark slate, foliage 0. About 8 taps; 1 until the wall bundle loads |
| `conditioning(MAP_X, uv, blur)` | a map's stored values, 0 when the show lacks it (`conditioning_bound(MAP_X)`) |
| `region_sdf(uv)` / `region_inset(uv)` | signed distance to this shape's edge in canvas heights (+ inside) / 0 at the edge → 1 deepest. A merged layer's shape is its whole target |

What to use them for:

- **Don't build your own "only on the wall" gate.** Every layer has the operator's
  `@wall` fader, which multiplies your output by `wall_weight` after `effect()`; it
  costs nothing at 0. Call `wall_weight(uv)` yourself only to *move* light onto the
  stone (pull a glow toward it, start growth there), and never multiply by
  `surface_albedo`: the wall already does that.
- **Follow `surface_flow` instead of scrolling**: streaks, ink and sweeps that run along mortar and carvings instead of across them.
- **Draw on the wall's own lines** with `MAP_LINEART_XDOG` / `MAP_EDGES_CANNY`, never a Sobel of the photo.
- **Insets, rims and outlines from `region_sdf`**, not a ring of `sample_mask` taps.
- **Never bind a map on `image`**: that takes the clip's slot.

Which map for which job (the `textureflow` skill has the same table):

| Map (`MAP_` + id in capitals) | In a shader (`conditioning(MAP_…, uv, blur)`) | For a generator (`"map:<id>"`) |
|---|---|---|
| `edges_canny` | light on every visible edge; thin, read at blur 0 | TextureFlow `control_input` (canny) |
| `edges_direction` | don't: a hue code. Use `surface_flow` | a look at where lines run |
| `lineart_xdog` | the wall's own drawing: light it on the beat, trace it | `control_input` (line art); a Nano Banana reference |
| `surface_soft` | sRGB-encoded broad shapes; prefer `surface_lit(uv, blur)` | shape without texture |
| `surface_mask` | read as `surface_coverage` (1 when absent) | `diffusion_mask` |
| `surface_reflectance` | how much light each spot returns, smoothed; `surface_albedo` is the live float | placing content where it reads (`image-prompting`) |
| `surface_pale` | where light reads best, as a picture; `surface_albedo` is the float | `diffusion_mask` for bright content |
| `regions_color` | one flat colour per region (prefer `region_index()`) | `map_shape_input_to_ip_masks` |
| `regions_outline` | borders between regions (prefer `region_sdf`) | `control_input` for region-aware lines |
| `regions_distance` | `sqrt(region_inset)`; prefer `region_inset` / `region_sdf` | a centre-weighted mask |
| `depth_normals` | read as `surface_normal` | shape-aware lighting reference |
| `depth_contours` | equal-depth lines: reveals in depth order | `control_input` with relief, no texture |

**Footguns.** Gate "is there a wall here" with `surface_coverage`, never `surface_depth >
0` (a show without a depth map reads 0 everywhere and the piece goes dark). Calling
`region_sdf` makes the effect shade the whole canvas (it reads away from the pixel,
like `sample_mask`); `region_inset` doesn't. If you read `region_sdf` only at the
pixel's own `uv` and scale by `mask` (an inner rim, an inset), declare `"bounds":
"region"` in the descriptor: five canvas-bound regions shade the frame five times. Moving along a normal in uv is
`uv + vec2(n.x, -n.y) * k` (uv.y runs down). The prelude reserves every name above,
`MAP_*`, the wall model's `wall_*` (`wall_weight` included) and `i_param`: an effect
defining one fails to compile.
Recipes: `references/cookbook.md`, "Reading the wall".

## Keeping a picture between frames

Trails, echoes, ink, growth: define `fn update(uv: vec2<f32>) -> vec4<f32>` beside
`effect()`. The engine runs it first, into the layer's memory; `sample_feedback(uv)`
reads that memory (inside `update` last frame's, inside `effect` this frame's; any uv, so
a neighbour, a drift or a far point is one tap). `effect()` then draws clip + memory.

```wgsl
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

- **Keep only what persists.** Memory is apart from the output: write the trail, not the
  clip, or the lit wall smears with every drift.
- **Add new light with `max`, not `+`.** The memory then stays bounded at any decay and the
  film says `steady`; `+` grows until the clamp.
- **`decay` is the convention (every memory effect has one, 0..1):** retention per second =
  decay⁴: `fn decay_factor(d: f32) -> f32 { return select(pow(clamp(d, 0.0, 1.0), 4.0 * state.dt), 0.0, d <= 0.0); }`.
  Everything per frame scales by `state.dt` (it is 0 while paused, and then no update runs).
- `feedback_age()` counts updates since a clear (0 on the first): seed there if needed.
- No `mask` in `update`: it covers the layer's whole box. Read `surface_coverage` /
  `surface_albedo` there to keep a simulation on the wall; memory reads 0 past the box, so
  light that must trail outside its regions needs a canvas layer.
- Cost is the update's taps over the box, every frame (lightTrails on five regions:
  ~0.6 ms). A 3×3 neighbourhood is fine.

### Simulations: steps and scale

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

**The rule: bake the field, decide in `effect()`.** The bake holds what the wall
dictates (which cell a pixel is in, how deep inside it, the line strength there);
which cells light, when, how bright and in what colour stay live in `effect()`.
`stoneCells` is the example: Voronoi cells snapped to the wall's edges in `prepare`,
lit on the beat in `effect()`.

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
- **Cost.** The bake runs a slice per frame (~1 ms of GPU), so the wall never hitches:
  a heavy one appears after a few seconds. A new layer fades in once its bake lands; an
  edit keeps the old bake drawing until the new one lands (every edit of the shader
  text re-bakes). The probe reports `prepare_ms`; **over 1 s of GPU is refused**: bake
  that offline instead (a conditioning map, `texture_flow`). Per frame you pay only the
  `sample_prepared` taps.
- `prepare` and `sample_prepared` are reserved names; `sample_prepared` without a
  `prepare` fails to load.

## Staying fast

Cost = pixels shaded × work per pixel, summed over every layer. **The probe judges your
effect alone**, at full canvas with worst-case dials and audio, and gives it the cue the
operator sees beside it in the app. They decide live what fits, against the fps.

| Band | Predicted | Means |
|---|---|---|
| Green | under 3 ms | Stacks freely (library effects read 1.4–2.0) |
| Yellow | 3–8 ms | A few at a time |
| Orange | 8–33 ms | A hero layer, or a small region |
| Red | over 33 ms | Refused: can't hold 30 fps even alone |

Heavy is allowed when the look earns it, so spend it knowingly and say the band when you
report. Readings run high on a busy machine, sometimes a band or two, so re-read a surprising one. Aim for green when an effect will run on many regions. For scale, shader-only cost
adds up in a line: cookbook looks at full-canvas 1080p ran 8 layers in 4.2 ms and 33 in
26 ms. While the design leg is awake or during a TAKE both legs shade, so count on double.

**What things cost**, in units of one value-noise call (about 0.1 ms per 2 Mpx,
measured on the M2; ratios matter, and an NVIDIA GPU will differ):

| Work | Noise calls | | Work | Noise calls |
|---|---|---|---|---|
| Value noise (any hash, ±15 %) | 1 | | `sample_image` tap | 0.6 |
| Gradient or simplex noise | 1.6 | | Cosine or Oklch colour | 0.6 |
| Dot noise | 1.1 | | `pow`, `atan2` | 0.4 |
| Gyroid | 0.7 | | `sin`, `length`, `tanh`, `smoothstep` | 0.2 |
| One turbulence layer | 0.5 | | `exp`, `sqrt`, `fract` | 0.15 |
| Voronoi 3×3 / offset 2×2 | 5.5 / 3 | | `f_param` | about 0 |
| Surface read, sharp / blurred | 0.3 / 1.5 | | `region_sdf` | 0.3 |

So **swap the noise before you drop the look**: six turbulence layers plus 2 noise
calls gave a liquid warp for a quarter of `silk`'s classic 20-call fbm warp. Count
noise calls per pixel; micro-tuning `sin` and `pow` buys nothing.

| Trap | Why | Instead |
|---|---|---|
| Multiplied noise | Warps × octaves multiply: a double fbm warp is 5 × 4 = 20 calls | 2 octaves in warp fields, more only on the final read; or turbulence |
| Lookup tables in a function | A `var a = array(...)` inside a function is rebuilt on every call (Metal): a font + sprite table ran 27 ms | Module-scope `const` tables, indexed by a variable, ran 2.3 ms |
| Loops on a dial | **The probe tests dials at their `max`**, so `octaves` max 12 is priced at 12 | Honest `max`; fix raymarch steps low and exit early |
| Shading empty pixels | Irregular regions are mostly empty, and a canvas-bound effect shades the frame per region | `if (mask <= 0.0) { return vec4<f32>(0.0); }` first. On a sparse region a 20-call warp fell from 2.16 ms to 0.31 ms on canvas bounds, and from 0.35 to 0.16 ms with region bounds |
| Going full-canvas | `sample_mask`, an unused `mask`, or `"bounds": "canvas"` drop the region's box | Scale by `mask`; declare `canvas` only when glow must leave the region |
| Many clip reads | There is no previous-pass buffer, so a wide blur means dozens of taps | A few taps; bake big blurs and glows into the clip |

**Bake what needn't be live.** A look too heavy for real time can be rendered ahead
(`texture_flow`, then `make_playable`); clip + a light effect often beats any heavy shader.

## Compile traps

The compiler is older than the WGSL spec, so test what the spec allows. These were
each checked against it:

| Fails to compile | Write |
|---|---|
| `const` inside a function | `let`, or `const` at file scope |
| `max(v, 0.0)`, `clamp(v, 0.0, 1.0)`, `pow(v, 2.0)`, `step(0.5, v)`, `smoothstep(0.0, 1.0, v)` on a vector | Vector arguments: `max(v, vec3<f32>(0.0))`. `mix(a, b, 0.5)` is fine |
| `v.xy = …` | Assign `v.x` and `v.y` one by one, or rebuild `v` |
| `s += i` with an integer `i` | `f32(i)` |
| `atan(y, x)`, `mod()`, `c ? a : b` | `atan2(y, x)`, see `%` below, `select(b, a, c)` (false value first) |
| Indexing a `let` array by a variable | Declare it `var` |
| Recursion | A loop |

Compiling but wrong:

- **`%` keeps the sign** (`-0.1 % 0.3` is `-0.1`). For repeats use `fract(x)` or
  `x - floor(x / m) * m`.
- **Derivatives after a branch** compile today and return garbage along the branch
  edge; newer compilers reject them. Compute `fwidth`/`dpdx` before any early
  return. `sample_image` and `sample_mask` are legal anywhere.
- **Reversed `smoothstep(0.8, 0.2, x)`** works on Metal but is undefined on some
  backends: write `1.0 - smoothstep(0.2, 0.8, x)`. Equal edges divide by zero.
- **Long sets lose float precision.** `state.time` runs for hours, so wrap it
  before a hash or high-frequency `sin` (`wrap_t` in the cookbook).
- **Displaced clip reads clamp into `layer.image_box`**, or the box edge pulls in
  dark seams. Keep `mask` sampled at the output uv, never the displaced one.
- **`sin(dot(p, …)) * 43758.5` hashes** cost no less than `pcg2d` and show patterns
  and differ between GPUs. Use the cookbook's.
