---
name: shader-craft
description: "Designing a WGSL shader for the WZRD engine (a generator, or an effect on a clip): an open, iterative way of working toward looks nobody has seen yet, plus the facts of the medium: additive light on a real wall, the frame budget, dials an operator plays, the wall's maps, state between frames, WGSL traps on this compiler. Load before writing or reworking a shader; skill live-engine has the API."
metadata:
  kind: guide
---

# Shader craft

A shader here is a piece of light, played by a performer on a real building, in time
with music. This skill is a way of working that tends to produce shaders worth playing,
and the facts of the medium that decide whether one works at all.

**What is fixed, and what is yours.** Fixed: the frame budget, the contracts that let
the operator play your shader beside the others ("What the engine asks of every
shader"), and the compiler. Everything else is yours. Where this skill says what tends
to work, read it as one artist's notes to another, and overrule it with what you see on
the wall.

The API (`effect(uv, mask)`, `f_param`, `sample_image`, descriptors, layers) is in skill
`live-engine`. Two reference files load on demand:
`load_skill("shader-craft", "references/surface.md")` when the piece reads the wall, and
`references/state.md` when it keeps anything between frames.

## Two tempos

- **Free time** (the default: nobody is waiting on the wall). Iteration is the work.
  Expect dozens of renders and several abandoned sketches per piece; one handed over
  after one or two renders was a warm-up.
- **Live** (the operator asks mid-set, or a crowd Maker's turn is waiting). Speed beats
  discovery: build from what you know works, look once with `view_media`, keep it green,
  hand it over. Read from "The medium" down.

## How shaders worth playing get made

Memorable shaders are rarely designed and then typed in. They are found: a small seed,
a render, something unplanned, followed. Live coders and demosceners work this way, a
tight loop between changing and looking, many sketches per keeper.

Your loop is `upsert_effect(…, update=True)` (`path=` a folder holding `shader.wgsl` and
`descriptor.json` spares resending the body), then `view_media(["effect:<id>"], at=[…])`.
It is free, takes seconds, and works with the app closed. `view_media` shows the shader
on every region at once (overlapping regions add up: a light step along a region's box
is overlap, not your falloff; `region=` shows one), at moments up to 60 s, at any
`params={…}`, hearing the fake audio you choose (`audio={…}`). To sweep constants
without an upsert per try, add temporary dials after the trio, pass them in `params=`,
and bake them in before handing over. The habits below are not steps; the order is
yours.

**Start from a seed that is about something.** The seed can come from anywhere except
"a shader":

- a phenomenon: frost creeping over glass, a CRT losing sync, caustics on a pool floor;
- mathematics with a strange property: a conformal map, an attractor, an aperiodic
  tiling, a cellular automaton rule;
- another art form: McLaren's drawn sound, Bridget Riley, Anthony McCall's solid light,
  Ikeda's data fields, weaving drafts, a laser show;
- the music (what does this kick look like?), the building (what does this facade want
  to do?), or a question (what if light fell like rain and ran along the mortar?).

The first idea that arrives is usually the average of everything you have seen: a noise
field, a cosine palette, a slow drift. Render it if you like, as a warm-up, then ask
what the second and the fifth idea would be.

**Get a picture early, and expect it to be wrong.** Render within the first minutes:
the render often has a better idea than the plan.

**Look, and say what you see.** Before each change, describe the render as if someone
else had made it (what dominates, what moves, what is dead) and compare that with what
you meant: the gap is the information. Close moments (0.1, 0.2, 0.4 s) show rhythm and
flicker, spread ones (1, 5, 20, 60 s) whether it goes anywhere. Look on the building too
(`on_wall="both"`): the wall changes everything.

**Follow the accident.** A wrong sign, a missing normalisation, a function fed its own
output, a constant ten times too large: these are where new looks come from. When a
render surprises you, stay with it before going back to the plan. Push every constant
until the picture breaks (×10, ÷10, negative); the best setting is often just before.

**Go wide before you go deep.** Early on, make three to five sketches that differ in
kind (seed, structure, motion), not in colour; `view_media` takes up to six shaders, so
siblings share a sheet. Follow the one with the most life, often not the one closest to
your plan. Cross-breed: one sketch's motion on another's form.

**Change one thing per render** once you go deep, so you learn what did what. Form,
motion, colour, the music, the wall and the dials each deserve their own rounds.

**Treat motion as half the piece.** Think in several time scales at once: a hit on the
beat, a drift over bars, an evolution over minutes. Stillness is what makes a hit land; a
piece that moves everywhere all the time reads as static. Fast attack with slow decay
hits, a sine breathes, things that travel read unlike things that blink. A sheet can't
show flicker or a jump: `check_frames("effect:<id>", show="chart")` measures every frame. A set runs for
hours: ask what the piece looks like after five minutes (past `view_media`'s 60 s, read
the code for what repeats and what drifts).

**Build an instrument.** The operator plays the shader with a hand on a knob. A good
dial is a journey: it passes through distinct territories over its whole travel, has no
dead zone, and its extremes are usable. A dial felt in ratios (a speed, a size, a blur, a
time, a brightness) spends a linear bar's travel on its top end; its descriptor's
`"ui": {"curve": k}` gives the low end the travel (value = min + span · position^k: 2
slightly log-like, 3 strongly, and 0 stays reachable). The strongest dials are macros that move several
internals together (one "tension" dial that tightens the form, speeds the motion and
heats the colour). You find them by playing: the constants you kept reaching for while
iterating are the dials. Three to six, named for what they do to the picture. Walk each
one's travel before you hand over, both ends side by side (`view_media(["effect:<id>"],
params={"tension": 0.9})`, one call per setting), and ask whether anyone could tell the
two apart. Xander cut dials that failed it: a strength dial that moved only a colour
tolerance while the kernel's reach stayed fixed, and dials that reshuffle marks without
changing the look ("those things do almost nothing"), which pixel difference scores as a
big change. On a look he likes, he asks next for the choices the shader makes alone.

**Polish last.** The finish makes it read as made on purpose: lines that hold their
width (`d / fwidth(field)`), hot light that rolls toward white (`1 - exp(-col)`), hue
sweeps at even brightness (Oklch, not HSV), dark gradients that don't band.

**You decide when it is done.** Would you watch it for a minute? Could you name it?
Does it still surprise you somewhere? Is it already in the library under another name
(`get_scene_context(find="<its words>")`)? When several candidates survive, hand over
several: choosing is the operator's pleasure, and their taste is not yours to predict.

**A wider vocabulary.** Not a menu, a reminder of how large the space is: distance
fields; folded and conformally mapped space; feedback; reaction–diffusion and automata;
flow fields; moiré and interference; fractals and orbit traps; Voronoi, Truchet and
aperiodic tilings; halftone and glyph systems; sync loss; Euclidean rhythms drawn as
light; caustics, thin film and volumetric rays; scopes. Two combined, or one strange
choice pushed past reason, usually goes further than more layers.

What a finished piece taught you goes to `report_feedback(kind="learning")`.

## The medium

### Light on a wall

- **A projector only adds.** Black is no light: the building as it stands in the dark.
  Light is multiplied by the material it lands on: pale stone returns most, slate and
  foliage little, sky and glass nothing. `view_media(…, on_wall=True)` shows the
  audience's view.
- **How much to light is a composition choice.** Thin lines leave the architecture
  standing; a flood replaces it; both are pieces. `view_media` replies with `lit`, the
  share of the box carrying light.
- **Layers add.** A piece that fills its regions leaves less room for others there.
- **Overlapping soft forms melt when you sum them** into one pale wash, worst on a kick.
  Let the stronger one cover the others and they stay objects, at the same cost.
- **Pixels are big** (millimetres to centimetres on a facade). Detail under about three
  pixels shimmers, fine value noise reads as square blocks (nested sines crease
  smoothly), and 8-bit output bands in slow dark gradients. Scale a dither by brightness
  (`± k * sqrt(col) / 255`) so black stays exactly 0.

### The output chain is not Shadertoy's

`effect()` writes into a linear float buffer, layers add, and the final pass clamps and
sRGB-encodes. Habits from Shadertoy change meaning:

| Shadertoy habit | Here |
|---|---|
| `pow(col, 1/2.2)` at the end | The output stage encodes; adding it washes everything out |
| A 0–1 ramp as brightness | A linear ramp reads mostly bright. `x*x` gives an even fade and a darker floor. A soft field fed straight into colour floods (a gaussian at 0.2 already shows as mid-tone): raise it to a power before colouring rather than narrowing it |
| Cosine palette as published | Its coefficients assume display space: square the result or it comes out pale |
| `c_param` as the picked colour | Hex arrives as raw byte/255 with no sRGB decode (`#808080` shows as `#bcbcbc`). `c.rgb * c.rgb` restores the pick |
| Glow `0.01/d` | The tail never reaches 0, so the whole box carries a faint rectangle of light (measured 100 % lit). Subtract a floor, `max(glow - 0.12, 0.0)`, unless you want the haze |
| Negative values get clamped | They stay in the float buffer and **subtract** from the layers beneath, cutting holes. Signed noise and wide-gamut Oklab both go negative |
| NaN is harmless | It poisons that pixel across every layer: guard `pow`/`sqrt`/`log` of a negative, `normalize(0)`, `x/0` |

### Played to music

- `state.beat_phase`, `bar_phase` give the grid; `onset_low|mid|high` are hits (they
  suit size and launches), `audio_low|mid|high` levels (density, warp, colour). A kick can also travel (a ring leaving
  `region_centroid()`) instead of flashing a whole region. A front placed by
  `beat_phase × onset` never travels (the onset has decayed by the time it moves): launch
  pulses from `fn tick` on the onset's rising edge, rate-limited, and let them run on in
  slots.
- **`view_media` plays a fake audio signal you control.** No `audio=` is every band at
  its peak; `audio={}` is silence, `{"low": 1}` bass and kicks alone. Look in silence (the
  operator plays it between tracks too) and with each band alone. A band above 0 gets
  hits, about eight a second, not tied to your frames, which merge travelling waves into
  one band: judge their spacing in silence.
- **A bar count** is `state.beats / 4` (never `time * bpm`: `bpm` moves while a tap eases
  in, and hours of `time` turn that into a strobe), or an integrated dial on the bars clock; `bar_phase` and `beat_phase` are only the 0..1 position inside one.
- **`time × a live value` jumps.** `state.time * rate` leaps by the change × all elapsed
  time when `rate` moves (an hour in, +0.01 is 36 radians). For a rate the operator
  rides, declare `"integrate": true` and build the phase on `i_param(i)` (∫ dial · dt). A phase in bars takes `"integrate":
  {"clock": "bars"}`, plus `"wrap": 1.0` (or 6.2832) when the shader is periodic in it.
  Keep the plain product only where motion must land on the bar grid: an integrated
  phase drifts off it after a ride. `time * audio` jumps the same way, so let audio
  offset a phase.
- **Long sets lose float precision.** `state.time` runs for hours: wrap it, and any seed
  built from `floor(time * rate)`, before a hash, an offset or a high-frequency `sin`.
- **Flashing.** A calm, ambient piece keeps hard full-region flashes at or below 2.5 a
  second and in phase across regions. Glitch, strobe and breakcore pieces flash on
  purpose and skip that check. Any large change of light counts: a kick lighting an
  outline that spans the region, displacement that makes whole forms vanish, a
  compensating dim. Moving or reshaping on a kick scores far lower than brightening, and
  a pulse that fades before the big outer shapes keeps its punch. Check all bands
  together: each alone can pass while all three flash.

## The wall

Every show carries pictures of its own building (edges, line art, regions, reflectance,
growth orders, depth and normals), each readable for about the price of a clip tap. This
is what projection mapping has that a screen never will: the wall can decide where light
lands, which way it flows, when it arrives, what its relief catches. A piece does not
have to be about the wall. The reads and maps are in `references/surface.md`; look at a
map (`show_info` → `maps`, then `view_media`) before you build on it.

**One handle is always there: the surface-map trio.** Every library effect ends its
float dials with `map`, `map_mode` and `map_amount`, so the operator can lay any of the
show's maps over any piece live with one fader. Give yours the same three:

```json
{"name": "map", "type": "float", "default": 4, "min": 0, "max": 31, "step": 1, "ui": {"picks": "map", "section": "Surface"}},
{"name": "map_mode", "type": "float", "default": 0, "min": 0, "max": 1, "step": 1, "ui": {"options": ["Mask", "Reveal"]}},
{"name": "map_amount", "type": "float", "default": 0, "min": 0, "max": 1, "step": 0.01}
```

```wgsl
let amount = f_param(9u);                       // map_amount
var out = /* the piece as it is without a map */;
if (amount > 0.0) {                             // uniform branch: no tap at 0
    let field = conditioning_field(u32(f_param(7u)), uv, 0.004);   // the picked map, 0..1
    let mode = u32(f_param(8u));
    if (mode == 0u) { out *= mix(1.0, field, amount); }                      // Mask
    else if (mode == 1u) { out *= smoothstep(amount - 0.1, amount, field); } // Reveal
}
```

The contract: at `map_amount` 0 the piece is unchanged and pays nothing, it changes
continuously as the fader rises, and it makes at most three map reads. `Mask` and
`Reveal` are the floor; `Warp`, `Drive`, `Delay` and `Tint` are shared too
(`references/surface.md`), and a mode of your own is welcome where the map can do what
only this piece can (steer its flow, seed its growth). A clip can play a map's role: an
`image` input is a moving field, and a generator can feed an effect as a stage.

## The frame budget

The one hard limit. Every layer is drawn every frame at 60 Hz, beside everything else
up: cost = pixels shaded × work per pixel, summed over layers.

**The probe prices your shader alone**, at full canvas with dials at their `max` and
audio at its worst, and gives it the band the operator sees beside it in the app:

| Band | Predicted | Means |
|---|---|---|
| Green | under 3 ms | Stacks freely (library effects read 1.4–2.0) |
| Yellow | 3–8 ms | A few at a time |
| Orange | 8–33 ms | A hero layer, or a small region |
| Red | over 33 ms | Refused: can't hold 30 fps even alone |

Heavy is allowed when the look earns it: spend it knowingly and say the band when you
hand over. The probe runs when a design layer uses the effect (`upsert_effect`'s reply
carries it); mid-set the design is the operator's cue space, so stay off it and read
`view_media(["effect:<id>"], cost=True)`, or estimate from the table below. Readings run
high on a busy machine, by a band or two: re-read a surprising one. While the design leg
is awake or during a TAKE both legs shade: count on double. A `cost=` reading swings
±30 % and drifts by the hour (the GPU clocks down), too much to A/B two variants: run
`render-core --bench` on a one-layer scenario (format: `render-core/perf/scenarios/`)
under `uv run scripts/perf_lock.py run`, which repeats to 0.02 ms.

**What things cost**, in units of one value-noise call (about 0.1 ms per 2 Mpx on the
M2; the ratios are what matter):

| Work | Noise calls | | Work | Noise calls |
|---|---|---|---|---|
| Value noise (any hash, ±15 %) | 1 | | `sample_image` tap | 0.6 |
| Gradient or simplex noise | 1.6 | | Cosine or Oklch colour | 0.6 |
| Gyroid | 0.7 | | `pow`, `atan2` | 0.4 |
| One sine-warp (turbulence) layer | 0.5 | | `sin`, `length`, `tanh`, `smoothstep` | 0.2 |
| Voronoi 3×3 / offset 2×2 | 5.5 / 3 | | `exp`, `sqrt`, `fract` | 0.15 |
| Surface read, sharp / blurred | 0.3 / 1.5 | | `f_param` | about 0 |

Measured since, roughly: a sharp read far from the pixel (a march toward a lamp) costs
about 2, a `slot()` read about 3. Count noise calls and taps per pixel; tuning `sin` and
`pow` buys nothing.

**Where the time goes when a shader is slow:**

| Cause | Why | Way out |
|---|---|---|
| Multiplied noise | Warps × octaves multiply: a double fbm warp is 5 × 4 = 20 calls | Fewer octaves inside the warp; or a cheaper field (six sine-warp layers + 2 noise calls: a liquid warp at a quarter of the cost) |
| Arrays in a function | A `var a = array(...)` inside a function is rebuilt on every call (Metal), however small: a font + sprite table ran 27 ms, five two-element arrays 2 ms | Module-scope `const` tables, indexed by a variable (2.3 ms); small ones unrolled to `let`s |
| Loops on a dial | The probe prices dials at their `max`, so `octaves` max 12 costs 12 | Honest `max` values; a raymarch with few fixed steps and an early exit |
| Shading empty pixels | Irregular regions are mostly empty | `if (mask <= 0.0) { return vec4<f32>(0.0); }` first: a 20-call warp on a sparse region fell from 2.16 to 0.31 ms |
| Going full-canvas | `sample_mask`, `region_sdf`, an unused `mask`, or `"bounds": "canvas"` make the engine shade the whole frame, once per region | Scale by `mask`; declare `canvas` when light must leave the region |
| Many clip or wall reads | A sharp tap far from the pixel costs about 0.06 ms a frame at 1080p: a 15-tap disc ran 0.95 ms | A surface read takes a `blur` (four taps at any size); `sample_image_blur` blurs the clip, stage or composite for ≈ 0.4 ms per layer + ≈ 0.1 ms per read, a win from about eight taps |
| Many blurred reads per pixel | Each is eight taps (two mips mixed): a per-pixel quadtree walk reading 96 ran 5.9 ms | Do the analysis once per texel in a quarter-res `update` and read the answer back with `load_feedback`: 2.9 ms (`references/state.md`) |
| Work in a loop that only the winner needs | A colour conversion inside a 20-step walk ran 9.4 ms | Carry the hit out of the loop and convert once: 2.9 ms |
| A cell search (marks, particles) | Paid per cell searched: 5×5 ≈ 4 ms on 1 Mpx | Fewer cells, which trades against mark density; per-cell randoms from `blue_noise` beat several integer hashes (8 bits, a 64-cell period: add a tie-break where stacking order matters) |
| Per-frame work that only depends on the wall | Recomputed 60 times a second | `fn prepare` bakes it once ("More than a frame") |
| A generator as a stage | A stage renders over the layer's whole box, unmasked | Price it at its full box, on top of the effect reading it |

A look too heavy for real time can be rendered ahead (`texture_flow` or a keyframe clip,
then `make_playable`) and given a light effect on top.

## More than a frame

`effect()` alone remembers nothing and sees one pixel. Five more mechanisms, combinable:

| The piece needs | Mechanism | Cost per frame |
|---|---|---|
| a picture that persists: trails, ink, echoes, growth | `fn update` → `sample_feedback` | the update's work over the box |
| a simulation: reaction–diffusion, automata, erosion | `update` + `"memory": {"steps", "scale"}` | at most one full-scale update |
| a few things with momentum or a count: comets, a ball, envelopes, a sequencer step | `fn tick` → `slot(i)`, 64 `vec4` | ~0.1 ms + your loop over the slots |
| heavy analysis of the wall, done once: cells along the mortar, a distance field | `fn prepare` → `sample_prepared` | one tap |
| a blur of the picture at any size: glow, bloom, halation, frosted glass, soft shadow, cast light | `sample_image_blur(uv, blur)`; `fn blur_source` to choose what gets blurred; `sample_feedback_blur` for the memory | ≈ 0.4 ms per layer + ≈ 0.1 ms per read; nothing while a dial marked `"gates_blur"` is 0 |
| many small lights: embers, stars, fireflies | no state: hash a grid of cells, one particle per cell, search the 3×3 around the pixel | a 3×3 cell search |

There is no compute pass, storage buffer or atomic, so what scatters (Physarum agents)
does not fit yet. Contracts and worked examples: `references/state.md`, before writing
`update`, `tick`, `prepare` or a blurred read.

## What the engine asks of every shader

These let the operator play your piece beside every other one. For a shader saved to the
library with `upsert_effect`:

- **Premultiplied, additive, finite.** Every path of `effect()` returns a `vec4<f32>`
  of colour × the `mask` argument, ending with `max(col, vec3<f32>(0.0))`. Alpha is by
  convention the brightest channel (light adds, so it doesn't change the wall).
- **A `gain` dial** (0–2, default 1).
- **The surface-map trio**, last among the float dials ("The wall"). Dials are read by
  position, so a dial added later renumbers the trio: name every dial once at the top
  (`let tension = f_param(0u);`) and the renumbering stays in one place.
- **A `decay` dial** (0..1) on any shader with memory, mapped the shared way
  (`references/state.md`).
- **An integrated phase** for any rate dial the operator rides.
- **Honest `max` values** on dials: the probe prices them.
- **Dials outlive their shader.** A show that saved a dial fails to load once it is gone
  or renamed, so `upsert_effect` refuses while a layer passes it: retire one with
  `"widget": "hidden"` and stop reading it, or give a changed look a new id.
- **A `brief`** in the descriptor: under ~70 characters, what it looks like on the wall.
- **A specific id** (`ember_rain`, not `fire`). The library is shared by every show: a
  taken id is refused (your own next iteration passes `update=True`). Nothing deletes a
  shader, so reuse sketch ids and list the abandoned ones when you hand over.

An inline shader inside a layer (a crowd Maker's) needs only the first.

## Working on footage

For an effect that processes a clip rather than making its own light:

- Generated clips boil. A threshold, edge or band on raw footage amplifies that (a
  Sobel changes about 5× as much as its input noise); a small blur first, or a
  comparison against a pattern that stays put (a screen, a grid), keeps marks steady.
- Footage sits low: an S-curve pivoting at 0.5 crushes it, one near 0.38 doesn't.
- A displaced read clamps into the picture (`clamp_box`, or `image_extent()` without
  `#import clip`), or the box edge pulls in dark seams. `layer.image_box` is only one copy
  of a mirror fill, and a flipped clip's box runs backwards: compare against `min`/`max`
  of its corners. `mask` stays at the output uv.
- Look without the screen: `view_media(["effect:<id>"], clip=<a .mov or still>)`.
- **A style, not a lens.** Xander called a first round of style effects (mip-blur
  Kuwahara, tone bands, outlines) "pretty terrible": per-pixel maps read as the photo
  filtered, and mips blur across edges into lumps. What he rated better decided over a
  region (a patch, a cell, a stroke), drew that as marks, and followed the picture's local
  direction: the structure tensor (`dot(gx,gx), dot(gy,gy), dot(gx,gy)`) returned from
  `fn blur_source` and read blurred, and a `"memory": {"steps": 4, "scale": 0.5}` with
  `feedback_age() % 4` as the pass index as a four-pass flow-aligned filter (about 1 ms).
  He judges by the source detail that survives, colour most of all: band tone against a
  wide blur, not absolutely, or a pale facade vanishes inside one band.
- Marks that must hold still belong in a memory used as a canvas (laid once, never
  redrawn): a quarter of the cost and half the flicker of redrawing them statelessly,
  which can't get steadier than the clip.
- One striking still can be the whole piece: a `nano_banana` subject on pure black,
  bound as the `image` (`{"clip": "<keyframe>", "placement": "canvas"}`), displaced or
  swept with light.

## Shared modules

A line `#import <name>` pulls in an engine module; your line numbers don't move, and an
error inside a module is reported on the `#import` line. Every name it defines is then
taken (your own function of that name is a "redefinition" error), and a module brings
the ones it imports (`noise` brings `hash`).

| Module | Gives |
|---|---|
| `hash` | `pcg`, `pcg2d`, `pcg3d` (integer hashes); `hash22(cell)` (a `vec2<f32>`), `h3(a, b, c)`, `h1(a, b, c)` (three `u32`) in 0..1; `cell_u(v)` (a float cell index as the `u32` they take) |
| `noise` | `vnoise(p)`, `vnoise3(p)` (value, 0..1); `snoise(p)` (simplex, about −1..1); `fbm(p, octaves)`; `curl_noise(p)` (a divergence-free flow, four simplex calls); `worley(p)` → (F1, F2) |
| `color` | `oklch(l, c, h)` → linear RGB, `to_oklch(rgb)`; `hsv(h, s, v)`; `cos_palette(t, a, b, c, d)`; `lum(c)`; `hue_of(rgb)` (the colour at full value); `scurve(x, contrast)` |
| `light` | `soft_clip(c)`, `knee(c)` (roll highlights off, hue kept); `out(col, mask)`, `finish(c, mask, gain)`, `finish_clip(c, mask, gain)` (premultiplied returns); `dither(col, uv)` (scaled by brightness: black stays 0); `bayer8(cell)` |
| `clip` | `fx_in(uv)` (the clip, the one sampling site); `box_lo()`, `box_hi()`, `in_box(uv)`, `clamp_box(uv)` (where the clip has picture: its box, or the whole canvas along an axis a mirror fill tiles, from the prelude's `image_extent()`); `tap(uv)` (the clip with its edges held, for displaced and neighbour reads) |
| `space` | `aspect_uv(uv)` (square units, height = 1); `pixel()` (one pixel in those units); `region_uv(uv)` (0..1 over the region's box); `rot2(q, a)`; `polar(p, centre)` → (radius, angle 0..1) |
| `sdf` | `sd_circle`, `sd_box`, `sd_round_box`, `sd_segment`, `sd_hexagon`, `sd_triangle`; `op_smooth_union`, `op_smooth_intersect`, `op_ring(d, w)`, `op_repeat(p, period)`; `aa_fill(d, px)`, `aa_stroke(d, w, px)` (one-pixel edges given the pixel size), `aa_fill_auto(d)`, `aa_stroke_auto(d, w)` (the same from `fwidth`, so call them before any early return); `sd_glow(d, radius)` (1 inside the shape, 1/e at `radius` outside; its tail never reaches 0) |
| `time` | `seq_clock(rate, roll)` → (step index, seconds into the step, steps per second) for `rate` steps a beat; `beat_step(rate, seed)` (a whole number that changes `rate` times a beat, a hash key); `decay_factor(decay)` (a 0..1 dial as retention per frame, frame-rate independent) |
| `maps` | `map_gate(mode, field, amount)` and `surface_trio(col, uv, slot)`: the library's map-picker trio (Mask / Reveal by a wall map) |
| `glyphs` | a 5×5 pixel font, ASCII 32–95: `glyph_ink(code, cell)` (1 on ink, `cell` 0..1 over the character), `number_ink(n, digits, p)`; `glyph_bits(code)` |

`blue_noise(px)` needs no import: four independent 0..1 values for pixel `px` (`uv *
state.resolution.xy`) from a 64×64 tile with no clumps, the jitter that hides best
(white-noise hashes clump). Offset `px` per frame to animate it.

## WGSL on this compiler

The compiler is older than the WGSL spec, so the spec is not a guide to what compiles.
`upsert_effect` returns line-mapped parse and type errors and then writes nothing. Each
of these was checked:

| Fails to compile | Write |
|---|---|
| A dial by its name (`speed * t`) | Dials have no names in WGSL: the N-th **float** input is `f_param(N)` (from 0), the N-th **colour** `c_param(N)`, counted separately; an `image` input takes no slot. `let speed = f_param(0u);` |
| Mixing vector sizes (`uv * c` with a `vec2` and a `vec4`) | Swizzle to one size: `uv * c.xy`; build the return as `vec4<f32>(rgb, a)`. `state.resolution` is a `vec4` (width, height, _, _): `uv * state.resolution.xy` |
| `effect` returning a `vec3`, or a path with no `return` | Every path returns a `vec4<f32>` |
| `const` inside a function | `let`, or `const` at file scope |
| `max(v, 0.0)`, `clamp(v, 0.0, 1.0)`, `pow(v, 2.0)`, `step(0.5, v)`, `smoothstep(0.0, 1.0, v)` on a vector | Vector arguments: `max(v, vec3<f32>(0.0))`. `mix(a, b, 0.5)` is fine |
| `v.xy = …` | Assign `v.x` and `v.y` one by one, or rebuild `v` |
| `s += i` with an integer `i` | `f32(i)` |
| `atan(y, x)`, `mod()`, `c ? a : b` | `atan2(y, x)`, `x - floor(x / m) * m`, `select(b, a, c)` (false value first) |
| Indexing a `let` array by a variable | Declare it `var` |
| Recursion | A loop |
| A name the prelude owns (the surface reads, `MAP_*`, `wall_*`, `i_param`, `sample_prepared`, `sample_image_blur`, `image_extent`, `sample_feedback_blur`, `blue_noise`, `slot`), a name an imported module defines, or a WGSL reserved word (`target` is one) | Another name |

Compiling but wrong:

- **`%` keeps the sign** (`-0.1 % 0.3` is `-0.1`). For repeats use `fract(x)` or
  `x - floor(x / m) * m`.
- **Derivatives after a branch** return garbage along the branch edge, and newer
  compilers reject them. Take `fwidth`/`dpdx` of the field before any early return,
  including the mask early-out. Texture reads (`sample_image`, the surface reads,
  `sample_feedback`, `sample_prepared`, the blurred reads) are legal anywhere.
- **Reversed `smoothstep(0.8, 0.2, x)`** works on Metal and is undefined on other
  backends: write `1.0 - smoothstep(0.2, 0.8, x)`. Equal edges divide by zero.
- **`sin(dot(p, …)) * 43758.5` hashes** differ between GPUs and show patterns; an
  integer hash (PCG) costs the same and doesn't.

## Handing over

A generator goes into a deck as a NEW tile: `add_to_deck(items=["effect:<id>"],
topic="…")`, or `deck=` the one the operator named. A clip effect goes into your picker
group (`file_effects`). Tell the operator where each piece is, what it is in a line, its
cost band, what each dial does across its travel, and which sketch ids are leftovers.
