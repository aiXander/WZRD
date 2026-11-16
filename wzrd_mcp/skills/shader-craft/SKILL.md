---
name: shader-craft
description: "Writing or reworking a WGSL effect that holds frame rate and looks rich and unusual on a real surface: the engine's light model, a menu of visual structures, shaping light by the wall (surface reads, conditioning maps), state between frames (memory, simulations, slots, bakes), what costs what, compile traps. Load before writing an effect; skill live-engine has the API."
metadata:
  kind: guide
---

# Shader craft

What is particular to WZRD, tested on this engine and its compiler. Judgment,
not rules: a look that earns its cost is worth it. The API (`effect(uv, mask)`,
`f_param`, `sample_image`, descriptors) is in skill `live-engine`. Compile-tested
helpers and complete looks to copy: `load_skill("shader-craft", "references/cookbook.md")`.
Memory, simulations, slots and bakes, with recipes: `references/state.md`.

## The loop

0. **Effect or generator?** Does it change a clip, or make its own picture? That
   decides its descriptor and which tab it lands on (skill `live-engine`, "Generators").
1. **Choose a structure before a colour.** Pick from the menu below and say in
   one line why it suits this surface. An effect is finished as a concept when it
   could not be mistaken for tinted noise.
2. **Decide what the wall decides.** Look at the show's maps (`show_info` → `maps`,
   then `view_media` one) and pick at least one way the wall shapes the piece
   ("Reading the surface"). A piece that would look the same on any wall has
   thrown away what only projection mapping has.
3. **Pick the mechanism** ("Choosing the mechanism"): per-frame maths alone, or a
   bake, memory or slots beside it.
4. **Write it from the cookbook's helpers**, with a mask early-out and dials with
   honest `max` values.
5. **Read the verdict:** `upsert_effect` for the probe band, on a design layer
   only when the operator isn't playing: mid-set the draft is their cue space,
   so stay off it and judge with step 6 alone. Its thumbnail is one frame, and
   always black for a clip effect.
6. **Watch it move:** `view_media(["layer:<id>"], at=[…], on_wall="both")` (a
   effect alone, off the draft: `effect:<id>`, a clip effect with `clip=` a .mov) renders it at the moments you pick, as
   projector light and on this wall. Choose them for what you're judging: close ones
   (0.1, 0.2, 0.4) for flicker and speed, spread ones (1, 3, 10, 30) for a memory that
   builds. Done when all hold:
   - most of its box is true black and `lit` reads about 10–40 %;
   - the structure survives without audio (the render pins audio at its peak, so
     check in the code that no audio driver alone carries it);
   - nothing shimmers or hard-clips; hot areas roll toward white;
   - the band is green, or yellow for a stated reason (one hero layer);
   - with memory, the reply's film reads `steady`; with a bake, `prepare_ms` is
     under ~50 ms, or you said why the operator should wait for it to land.
7. **Hand it over:** a generator goes into a deck as a NEW tile,
   `add_to_deck(items=["effect:<id>"], topic="…")` (or `deck=` the one the
   operator named); a clip effect into your picker group (`file_effects`). Tell
   the operator where it is.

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
- **Many small lights are stateless.** Embers, stars, fireflies: hash a grid of
  cells, give each cell a particle, and search the 3×3 cells around the pixel; motion
  is a function of time and the cell's hash. Library `fireflies` does
  this. `fn tick` slots (64) are for the few things that need momentum.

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
- **Flash limit only for calm pieces.** A smooth, soothing or ambient piece keeps hard
  flashes at or below 2.5 per second and in phase across regions (`check_flash`).
  Glitch, strobe and breakcore pieces flash on purpose: skip the flash check for them,
  and never tone a glitch look down to pass it.

## Reading the surface

An effect can read the wall it lights, for about the price of a `sample_image` tap,
whatever its `image` is (a clip effect too). **Look before you condition:**
`show_info` → `maps` lists the show's maps with a line each; `view_media` one of them.
A shader conditioned on a map nobody looked at is a guess.

**What the wall can decide.** The same structure reads as made for this building once
the wall decides one of these; pick the one or two the surface is strongest in (deep
relief → normals and depth; carved detail → line art; masonry → edges and cells):

| The wall decides | How | Read | Example |
|---|---|---|---|
| **where** light lands | multiply or threshold the light by a field | `conditioning_field`, `region_inset`, `surface_coverage` | trio `Mask` / `Reveal` |
| **which way** it moves | step along the wall's lines instead of scrolling | `surface_flow` | cookbook `grain-flow`; library `inkBleed` |
| **when** it arrives | add a field to the phase, so a hit sweeps across the architecture in order | `region_inset`, `surface_depth`, `region_index()`, a distance map | cookbook `inset-sweep`, `depth-reveal`; trio `Delay` |
| **how much** | a field sets density, size or threshold locally | any field | trio `Drive` |
| **its pieces** | cut the wall into cells along its mortar and edges, once | `fn prepare` over the edge and region maps | library `stoneCells` |
| **its relief** | a moving light dotted with the normals | `surface_normal` | cookbook `raking-light` |
| **its drawing** | light the wall's own lines, trace them, radiate from them | `MAP_LINEART_XDOG`, `MAP_EDGES_CANNY` | cookbook `lineart-beat`; `references/state.md` bake |
| **where things grow** | a simulation's rates follow the stone; seed it on edges | `surface_albedo` in `update` | library `reactionDiffusion` |
| **its picture** | restyle the wall's own photo | `"default": "surface"` image, `surface_lit` | library `surfaceWarp` |

Every show has the photos, the region distances and the image maps (edges, line art,
regions, reflectance); depth, normals and depth contours exist only with a depth map,
so a piece built on them keeps a fallback (`depth_bound()`, as `depth-reveal` does).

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
| `conditioning_field(map, uv, blur)` | any map as one 0..1 field (white = the feature; colour-coded maps folded: edge strength, relief, region grey), for a map picked by a dial |
| `region_sdf(uv)` / `region_inset(uv)` | signed distance to this shape's edge in canvas heights (+ inside) / 0 at the edge → 1 deepest. A merged layer's shape is its whole target |

What to use them for:

- **Don't build your own "only on the wall" gate.** The wall already returns light
  only where it can. Call `wall_weight(uv)` yourself only to *move* light onto the
  stone (pull a glow toward it, start growth there), and never multiply by
  `surface_albedo`: the wall already does that.
- **Follow `surface_flow` instead of scrolling**: streaks, ink and sweeps that run along mortar and carvings instead of across them.
- **Draw on the wall's own lines** with `MAP_LINEART_XDOG` / `MAP_EDGES_CANNY`, never a Sobel of the photo.
- **Insets, rims and outlines from `region_sdf`**, not a ring of `sample_mask` taps.
- **Never bind a map on `image`**: that takes the clip's slot.

**Let the operator pick the map: the surface-map trio.** Every library effect ends its
float dials with `map` (a catalog index, `"ui": {"picks": "map", "section": "Surface"}`:
the inspector shows the show's maps with thumbnails), `map_mode` (`ui.options`, from the
shared vocabulary Mask / Reveal / Warp / Drive / Delay / Tint) and `map_amount` (0..1,
default 0). Give a new effect the trio too: bit-identical and free at 0, continuous
from 0, at most 3 map reads. The shape:

```wgsl
let amount = f_param(9u);                       // map_amount
var out = /* the effect as it always was */;
if (amount > 0.0) {                             // uniform: costs nothing at 0
    let field = conditioning_field(u32(f_param(7u)), uv, 0.004);
    let mode = u32(f_param(8u));
    if (mode == 0u) { out *= mix(1.0, field, amount); }                   // Mask
    else if (mode == 1u) { out *= smoothstep(amount - 0.1, amount, field); } // Reveal
}
```

To set it on a layer, `show_info` → `maps` gives each map's `index` (the dial's value).

Which map for which job (skill `textureflow` has the generator side):

| Map (`MAP_` + id in capitals) | In a shader (`conditioning(MAP_…, uv, blur)`) |
|---|---|
| `edges_canny` | light on every visible edge; thin, read at blur 0 |
| `edges_direction` | don't: a hue code. Use `surface_flow` |
| `lineart_xdog` | the wall's own drawing: light it on the beat, trace it |
| `surface_soft` | sRGB-encoded broad shapes; prefer `surface_lit(uv, blur)` |
| `surface_mask` | read as `surface_coverage` (1 when absent) |
| `surface_reflectance` | how much light each spot returns, smoothed; `surface_albedo` is the live float |
| `surface_pale` | where light reads best, as a picture; `surface_albedo` is the float |
| `regions_color` | one flat colour per region (prefer `region_index()`) |
| `regions_outline` | borders between regions (prefer `region_sdf`) |
| `regions_distance` | `sqrt(region_inset)`; prefer `region_inset` / `region_sdf` |
| `depth_normals` | read as `surface_normal` |
| `depth_contours` | equal-depth lines: reveals in depth order |
| `growth_regions` | arrival time per region (white = first, 0 = never lit): decode at blur 0, threshold against a phase so each region grows from its deepest point (cookbook `growth-timing`) |
| `growth_wall` | arrival time over the whole lit wall from a few pale seeds: same decode; the default order for `growthBloom` / `growthReveal` |
| `growth_rise` | arrival time climbing from the ground up: same decode |
| `growth_show_<n>` | a growth order the show supplies itself (curated masks, slots 1–8; `show_info` names each): same decode; only in shows that filled them (a show without that slot reads `growth_wall` instead) |

**The show's own growth orders** (`growth_show_<n>`). A show can carry curated fill
orders the operator picked by eye (e.g. "Lines race first", "Regions near→far, centres
out"); `show_info` and the app's map picker list them by name. They read exactly like the
computed growth maps: set `growthBloom` / `growthReveal`'s `field` to the slot's index
(`show_info` gives it, 15–22), or read `conditioning(MAP_GROWTH_SHOW_<n>, uv, 0.0)` in your
own shader. A show that has them may have dropped the computed `growth_*` maps, and then
`field`'s default 13 (`growth_wall`) reads nothing: **always set `field`** there.
**Use one deliberately, not by default:** a growth order is one specific look (the wall
fills black → white, holds, wipes clear), for a piece built around a growth or reveal.
Never over keyframe + AI-video clips (skill `projection-story`): their own motion is the
story, and a growth mask cuts it into unrelated shapes.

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

## Choosing the mechanism

`effect()` runs for every pixel, every frame, on both legs while the design leg is
awake. Anything that doesn't change every frame, or must remember the frame before,
has a cheaper home:

| The piece needs | Mechanism | Per frame | GPU memory | It can't |
|---|---|---|---|---|
| a picture from time, audio, dials and the wall | `effect()` alone | its maths × pixels shaded | none | remember |
| heavy analysis of the wall (cells along the mortar, a distance field, a traced flow) | `fn prepare` → `sample_prepared` | one tap | ≈ 11 MB per canvas-sized box, shared by every layer with the same shader and box | read dials, time, audio or the clip: a size you'd ride is a constant |
| a picture that persists (trails, ink, echoes, growth) | `fn update` → `sample_feedback` | the update's work over the box | two `Rgba16Float` over the box, per leg (≈ 17 MB canvas-sized) | draw outside its box |
| a simulation (reaction–diffusion, automata, erosion) | `update` + `"memory": {"steps", "scale"}` | at most one full-scale update (`steps × scale² ≤ 1`) | ¼ or 1/16 of the above | run more than 4 steps a frame |
| a few things with momentum (comets, a ball, envelopes, a counter, a sequencer step) | `fn tick` → `slot(i)` | ~0.1 ms per layer, + `effect()`'s loop over the slots | none to speak of | hold more than 64 `vec4`, or write another slot |
| many small lights (embers, stars, fireflies) | stateless cells ("Looking rich") | a 3×3 cell search | none | interact with each other |
| a look too heavy for real time | `texture_flow` or a keyframe clip, + a light effect on it | a clip tap | one clip stream | react beyond what the effect adds |

They combine: `stoneCells` bakes its cells and decides in `effect()`; an `update` can
read `sample_prepared` and `slot(i)`. There is no compute pass, storage buffer or atomic:
anything that scatters (particles pushing each other, Physarum agents) doesn't fit yet.
**Before writing `update`, `tick` or `prepare`, load `references/state.md`**: their
contracts (purity of a bake, decay convention, texel addressing, seeding, clears) and
tested recipes are there.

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
| A ring of taps on the wall | Eight sharp surface reads to find "the wall nearby" cost more than one blurred read and alias | One read with `blur` (4 taps at any size); read each once and reuse it |
| Per-frame work that only depends on the wall | Cells, distance fields, traced flows recomputed 60 times a second | `fn prepare`: one tap a frame ("Choosing the mechanism") |
| A generator as a stage | A stage renders over the layer's whole box, unmasked, so no early-out saves it | Price it at its full box, on top of the effect reading it |

**Bake what needn't be live.** A look too heavy for real time can be rendered ahead
(`texture_flow`, then `make_playable`); clip + a light effect often beats any heavy shader.

## Restyling a clip

For an effect that processes footage rather than generating light; the library's
clip effects are complete examples (`get_scene_context(scope=["effects"], ids=[…],
depth="full")` shows their WGSL).

- **Generated clips boil.** Read a blur before any threshold, edge or band: a few
  taps in a ring. A Sobel on raw footage changes about 5× as much as the noise it
  was given; two rings and a difference of Gaussians about half that.
- **Compare against a pattern that stays put** (a screen, line set or grid), so noise
  only breathes the marks. Sample per cell only if the cell is meant to be seen.
- **Footage sits low.** An S-curve pivoting at 0.5 crushes it; pivot near 0.38.
- **Neighbour reads clamp into the box, with `min`/`max` of its corners:** a flipped
  clip's box runs backwards.
- **Look without the screen:** `view_media(["effect:<id>"], clip=<a .mov or still>)`,
  or `["layer:<id>"]` for a design layer. In the WZRD repo,
  `uv run scripts/fx_still.py sheet <effect> --frames a.png b.png` (and `check`) also
  measures the black floor and noise sensitivity.

## A keyframe that breathes

One striking image rather than a clip. Ask `nano_banana` for the subject and its light
with everything else pure black (`#000000`), positions kept from `image_1`; `check_frames`
shows `haze` if it isn't. Declare `{"name": "image", "type": "image"}` (it takes no
`f_param` slot), pass `"image": {"clip": "<keyframe>", "placement": "canvas"}`, read it
with `sample_image(uv)`, and displace or sweep light across it.

## Compile traps

The compiler is older than the WGSL spec, so test what the spec allows. These were
each checked against it:

| Fails to compile | Write |
|---|---|
| A dial by its name (`speed * t`: "no definition in scope for identifier") | Dials have no names in WGSL: the N-th **float** input is `f_param(N)` (from 0), the N-th **colour** `c_param(N)`, counted separately; an `image` input takes no slot. Name them once at the top: `let speed = f_param(0);` |
| Mixing vector sizes (`uv * c` with a `vec2` and a `vec4`: "Operation Multiply can't work with…") | Swizzle to one size: `uv * c.xy`, `c.rgb * glow`; build the return as `vec4<f32>(rgb, a)` |
| `effect` returning a `vec3`, or a path with no `return` | Every path returns a `vec4<f32>` (a parse-only check misses a missing return; a render catches it) |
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
  return, including the mask early-out: take the derivative of the field first,
  then return (cookbook `inset-sweep`). When the field itself is the expensive part,
  size lines analytically instead (the field's scale × `1.0 / state.resolution.y`) so
  the early-out still skips it. Every prelude read (`sample_image`, `sample_mask`,
  the surface reads, `sample_feedback`, `sample_prepared`) is legal anywhere.
- **Reversed `smoothstep(0.8, 0.2, x)`** works on Metal but is undefined on some
  backends: write `1.0 - smoothstep(0.2, 0.8, x)`. Equal edges divide by zero.
- **Long sets lose float precision.** `state.time` runs for hours, so wrap it
  before a hash or high-frequency `sin` (`wrap_t` in the cookbook).
- **Displaced clip reads clamp into `layer.image_box`**, or the box edge pulls in
  dark seams. Keep `mask` sampled at the output uv, never the displaced one.
- **Don't probe whether a map is bound** with false-colour test layers: `show_info`
  lists the show's maps, and `depth_bound()` / `conditioning_bound(id)` exist only so
  the code keeps a fallback when one is missing.
- **`sin(dot(p, …)) * 43758.5` hashes** cost no less than `pcg2d` and show patterns
  and differ between GPUs. Use the cookbook's.
