# Effects library — clip effects and generators for the live set

The library of reusable effects: clip effects (an `image` input a clip feeds) and
generators (their own picture; `needsClip` decides which), 49 + 44 today. Every show in the app runs on
one copy of it, `~/WZRD/effects`: shaders, thumbnails, saved defaults and the picker's
groups, so the Effects tab reads the same in every project. The engine side (how an
`image` input, `sample_image` and clip decode work) is
[render-engine.md](render-engine.md) §2.1/§2.4; this doc covers the library: layout,
the catalog, the authoring conventions every effect follows, and how the gates are run.

## Layout and install

```
library/effects/<name>/
  shader.wgsl        # fn effect(uv, mask) -> premultiplied vec4
  descriptor.json    # inputs with min/max/default/step; + "brief" (one line, see Authoring conventions) + "description" (the operator's effect search matches it: write the words someone would search for), "audio" (the engine reads neither)
  preview.jpg        # a real frame of the effect (most 640×480, some 320 px wide; a few effects have none)
library/effects/library.json   # the picker's groups a fresh machine starts with
library/effects/agent_groups.json   # agents' picker groups (`file_effects`; only the hub writes it)
```

The running library also holds `.seeded.json` (below).

**`library/effects/` is what ships; `~/WZRD/effects` (`WZRD_EFFECTS_ROOT`) is what runs.**
`wzrd-app/src-tauri/src/effects_home.rs` fills the second from the first before each
engine boot and hands it to the engine as `Cli::effects`, so rename, delete, defaults,
`upsert_effect` and thumbnails all act on it with no other code knowing. **On Xander's Mac
`~/WZRD/effects` is a symlink to this repo's `library/effects`**, so there the two are one
folder: what the app saves edits tracked files, and the "does not reach" rule below doesn't apply.

- **A new effect** in `library/effects/` reaches the running library on the next boot, in
  the picker's "New" section. File it in `library.json` too, though that only decides a
  fresh machine's groups (no test enforces it).
- **Improving a shipped effect does not reach an existing library**: the operator's copy
  wins, and it may hold their defaults. Change it there too (`upsert_effect`, or edit the
  file: the watcher hot-reloads).
- **`.seeded.json` remembers every name ever added**, so a deleted effect stays deleted.
- **A show's own `effects/` folder is only read to pick up shaders the library lacks.** A
  same-named copy in an older show is ignored. New shows have no such folder.
- **Silent trap: rename and delete reach every show.** The picker only refuses while the
  *open* show uses the effect. A show that still names it opens with no error dialog but
  stays dark: its scene plan fails, and only the log says why.
- Autosave's rollback and Save as still copy a show's own `effects/` if it has one. Neither
  covers the library.
- **A `.local` file in a show's `effects/` keeps it on that folder**, with its own groups.
  Test scenes need this (`fixture_projects.py`, `render-core/examples/effects`): they must
  neither depend on the operator's library nor add to it.
- **Headless has no library of its own:** `render-core --scene x` reads `<scene_dir>/effects/`
  unless given `--effects ~/WZRD/effects`. `fx_gate.py` copies each effect from
  `library/effects/` into its scratch project at run time, so gate results follow edits to
  the repo folder. The perf scenes (`render-core/perf/scenes/*/effects`) are mixed: `fabric7`
  links the whole of `library/effects` and `effect-clicks` / `probe-load` link one effect each,
  so their bench results follow library edits; `feed`, `memory`, `slots` and `surface` keep
  their own copies (some of library effects, such as `waveWarp`, `caustics`), which don't.

### Why one folder

The operator uses one library across shows, and wanted the tab to stop differing per
project. Pointing the engine at one folder took one line in the shell; syncing per-show
copies would have needed a merge rule for every edit. **The cost is a show is no longer
self-contained**: moving one to another machine means bringing `~/WZRD/effects` along,
and an edit reaches shows already played. The operator chose this knowingly ("for now").

## Catalog (96 on disk)

Not every effect has a row: a few are described in prose, and the descriptor's `brief` and
`description` are the source. Every effect has a `gain` dial (0–2) and carries the surface-map trio (`map`, `map_mode`,
`map_amount`; "Authoring conventions"; an extra `field` growth picker sits beside it where an
effect has one), last among its visible float dials: which modes each offers is in its descriptor's
`map_mode` options. "Audio" is the dial to put an
`audio.*` driver on (with a `range`, render-engine.md §2.1). Defaults look
right with no audio (`--no-osc`).

| Effect | What it does | Audio dial |
|---|---|---|
| `kaleido` | mirrored-wedge kaleidoscope around the clip centre; `twist` bends it into a spiral (Resolume's Bendoscope) | `zoom` / `twist` |
| `mirror` | `mode` 0 L→R, 1 T→B, 2 quad fold, 3/4 flip H/V (Resolume's Flip); fold axis sways | `sway` |
| `rgbSplit` | R/B channel offset along a spinning direction (Shift RGB); `decay` > 0 also splits in time (Delay RGB, memory): red and blue lag behind green, so motion drags a magenta-to-red tail | `amount` |
| `pixelate` | big pixels anchored on the clip box; `dot` makes LED dots with dark gaps | `size` |
| `posterize` | a few flat colour bands, perceptually even | `levels` |
| `edgeGlow` | Sobel outlines lit in the clip's colour (or `tint`), flat areas dark | `boost` |
| `canny` (shown as **Edge**) | the clip's edges as light: added on top of the clip up to 50 % strength, edges alone on black at 100 % (`clip` > 0 keeps some picture under them); `method` Fine (thinned lines lit in proportion to contrast) / Soft (Sobel bands, Resolume's look) / Contour (Laplacian zero crossings) / Ink (DoG line art) / Bold (fat outlines) / Canny (hard lines, hysteresis) / Flow (default: flow-based XDoG, clean hard lines on the main contours); Luma / Colour edges, colour by Clip / Tint / Direction / Strength / White (memory) | `threshold` |
| `noiseDisplace` | displacement, `source` Noise (two drifting value-noise fields) Clip (the clip's own brightness pushes it along `angle`: Resolume's Displace) or Wall (the trio's picked `map` pushes it, at any `map_amount`: the clip bends over the building) | `amount` |
| `blur` | blur by a `radius` up to 4 % of the height (Pixel Blur); `decay` smears it in time (memory) | `radius` |
| `noisy` | static mixed in where the clip is lit, re-rolled `rate` times a second; `tint` Clip / White / RGB (Noisy) | `amount` |
| `strobeGate` | beat-synced soft gate, **hard-capped at 2.5 cycles/s** | `depth` (never `rate`) |
| `hueShift` | hue rotation (offset + per-bar cycle) + saturation | `shift` |
| `lumaKey` | keep bright parts (or dark, `invert`); kills a lifted floor | `threshold` |
| `heat` | thermal false colour from luma; palette scroll; `palette` (0..6) blends through six ramps in a loop (Thermal, Ember, Acid, Ice, Neon, Rainbow; 6 = 0, so a sawtooth mod never jumps; 0 = the original look) | `offset` |
| `waveWarp` | travelling sine-wave ripple | `amp` |
| `dither` | ordered Bayer 8×8 into 2–8 levels (or mono) | `size` |
| `vignette` | fade toward the clip box edges | `radius` |
| `transform` | zoom / rotate / spin / pan, mirror-tiled past the edges | `zoom` |

**`canny` (label "Edge" in `library.json`; the id stays, shows name it) uses its memory as a
first pass, not as history.** `update` writes, from one 4×4 grid of bilinear taps `blur` px
apart, the blurred gradient (derivative-of-Gaussian weights) and the method's scalar (a
difference of Gaussians, or Bold's blurred luma); `effect` draws the method from it, so
neighbours cost one tap each. GPU for 1080p clips on all regions was ≈ 1.35 ms before the
2026-11-20 rework (Bold 1.7, `edgeGlow` 1.2); Fine drops the hysteresis walk, unmeasured since.
- **Why it was reworked (2026-11-20, the operator: "low res, low detail, weird edges").** The
  old default was true Canny: a 1.5 px pre-blur, lines kept or dropped whole by hysteresis
  (wormy, binary), a 0.1 `decay` (at 60 fps each frame kept 86 % of the last, smearing every
  moving edge), and a private strength ramp that at the operator's usual 30–40 % tripled
  the threshold and dimmed the picture to ~40 %. Pro tools (TouchDesigner's Edge TOP,
  Notch's Edge Detect) do none of that: a small full-resolution gradient kernel, a
  continuous level, composited over the input.
- **Fine (method 0, the rework's default)** keeps the sub-pixel ridge (`ridge`) but
  lights it by `soft_level`, 1 − exp(−(e − lo)/hi): no threshold pop, texture faint, outlines
  bright; it wants a low `threshold` (~0.05). `blur` 0.8, `width` 1, `thin` 0.7, `decay` 0. The old look is
  method 5, Canny (hysteresis is local: a weak pixel walks the edge up to `link` px each way;
  true Canny floods connected components, which a per-pixel pass can't).
- **Soft (method 1) is the operator's Resolume Edge Detection** (Sobel, multiplier 0.2, white,
  67 % Alpha) and was the default until 2026-11-21: `threshold` 0.4, `low` 0.05, `blur` 0.5,
  White, `gain` 0.45, `clip` 0. Resolume mixes in gamma, the engine in linear light, so its
  67 % edge is 0.67^2.2 ≈ 0.45 here; `threshold` 0.4 was matched by eye against a numpy
  3×3 Sobel × 0.2 reference. To get it back on a layer: method Soft, `blur` 0.5, `gain` 0.45.
- **Flow (method 6) is the default since 2026-11-21** (the operator: "much worse than
  Resolume… very noisy, small noisy edges flickering, hard to get clean, hard fine lines as
  the contours of the main edges"). What the per-pixel methods lack is length: every pixel
  decides alone, so a speck of texture or codec noise is as much an edge as a contour.
  Flow is the line-drawing standard (Kang et al. 2007 "Coherent Line Drawing", Winnemöller
  et al. 2012 XDoG, Kyprianidis's separable GPU form): `update` writes the colour structure
  tensor (half carried from last frame) and D, a 1-D DoG of luma across the edge along last
  frame's smoothed normal; `effect` averages D along the edge, following its smoothed
  tangent over ±`link` px (line integral convolution), and thresholds it hard. `blur` is the
  detail size (σe; the tensor is smoothed over 2σe + 1 px by five taps), `thin` 1 keeps only
  the band's centre line (a parabola through D at ±s px, read in the same walk) at `width`
  px, `polarity` picks the side. Defaults it set for every method: `blur` 2, `thin` 1,
  `gain` 1 (`threshold` 0.4 kept: Flow scales D so it fits). Its memory layout differs from
  the other methods', so switching method shows a frame or two of junk.
- **Flow's boil fix is a motion-adaptive hold on D** (`FLOW_HOLD` 0.85 of last frame's D while
  it changes by under `FLOW_NOISE` 0.3, nothing once it changes by 4× that): noise averages
  out, motion passes at once, so no trails (`decay` still adds a plain average on top).
  Measured on stills with fresh codec-like noise each frame (share of line pixels that blink),
  old default → Flow: 18 → 17, 30 → 25, 47 → 22 %, while Flow draws far less texture.
  Bisected traps, each measured: a 9-tap DoG (spaced 1.6 px) aliases noise into the line
  (+30 % boil, keep 17 taps); a 4-tap central-difference gradient instead of the 4×4 grid
  boils more; steering the walk by the raw tensor makes it wander (steer by `flow_tensor`).
  The mip-blurred tensor (`sample_feedback_blur`) boils a little less (14/21/20 %) but costs
  every Edge layer a memory mip chain and Flow ~1 ms more, so it was dropped.
- **Cost** (`render-core --bench`, one canvas layer, 1376×768 DXV clip, M2, p50): Soft 0.16 ms
  composite + 1.24 memory; Flow 0.55 + 2.26. Flow skips the walk where its own D is under
  0.3 × threshold (`FLOW_SKIP`; 0.4 % of lit pixels change: gap ends) and where there is no
  structure at all.
- **The strength slider runs picture → pure edges, in two halves** (`strength_ramp`, on
  `layer.bypass`; 2026-11-20, the operator: at 100 % "the image still looks way too normal",
  he wants edges alone at full with every method). At strength s the wall shows
  picture·P + edges·L: L = min(2s, 1), P = 1 up to 50 % then a smoothstep down to `clip` at
  100 %. So 0–50 % is the rework's "clip + edges" (the picture never dims there, which is
  what the old (1 − s)² ramp got wrong at his usual 30–40 %), 50 % is clip + full edges, and
  100 % is edges over `clip` of the picture. The engine mixes the input back in linearly, so
  `effect` returns (want − picture·dry) / (1 − dry); at full strength with `clip` 0 it never
  reads the clip.
- **`fill` is retired** (hidden, f_param 15 kept so indices and saved layers hold; nothing
  reads it). It was the picture's level under the edges, and every saved layer stores it
  (as 1 since the rework), so the picture's level at full strength is a new dial, `clip`
  (f_param 17, after `gain`; the map trio moved to 18–20). Saved layers lack `clip`, so
  they take its default 0 (unchanged). Clip + edges
  at full is strength 50 %. `gain` scales the edge light only; the surface map shapes the
  edges only. Colour **White** (4) gives black-and-white line art at full strength.
- **A layer saved before the rework keeps its old dial values** (`decay` 0.1, `blur` 1.5…):
  reset its dials to get the new default look.
- `fx_still` numbers on three fey frames, edges on black: noise 0.39, boil 1.72 (old default
  0.17 / 1.38, flattered by its time average on a still). `fx_still --strength 0.5` renders any
  effect below full strength (the engine's dry mix), which is how this ramp was checked.
- Off the clip's box it draws nothing and `update` writes 0: taps clamped into the box repeat
  its border pixels, which streaked across letterbox bars.

**Stylize footage** (`glyphs`, `asciiContour`, `isoLines`, `stainedGlass`, `streak` and `engrave` ship in the
picker's **Main** group, the operator's picks; the rest in a folded group of this name) exists to take information
out of generated video that has good colour and motion but looks like slop.
Each row: GPU ms for one full 1080p layer, measured windowless on the M2 (uncapped,
HAP 1 / HAP Q), and `noise`, how much output changes per unit of pixel noise added
to a still frame (no motion; `edgeGlow` reads 5.05, `posterize` 0.88).

| Effect | What it does | Audio dial | ms | noise |
|---|---|---|---|---|
| `filmGrade` | black point, S-curve, split tone, halation, grain that leaves black alone | `halation` | 1.0 / 1.4 | 0.70 |
| `gradientMap` | luma through black → 3 colours; `repeat` folds, `scroll` cycles | `scroll` | 0.4 | 0.68 |
| `inkLines` | XDoG: 0 lit lines, 1 woodcut, 2 negative | `threshold` | 1.2 / 1.4 | 2.82 |
| `acuarela` | watercolour in one pass (9 taps + 3 noise reads): wandering edges, a disc wash, soft brightness `layers`, pigment rims, paper grain fixed to the wall | `wash` | 1.9 canvas | — |
| `toonCel` | bilateral blur, soft luma bands, unlit outlines | `outline` | 1.2 / 1.7 | 0.55 |
| `isoLines` | brightness as a contour map; `drift` marches the lines | `drift` | 0.7 | 3.67 |
| `solarize` | folded tone curve, detuned per channel | `phase` | 0.3 | 1.30 |
| `hueIsolate` | one Oklab hue survives; `scroll` sweeps it | `hue` | 0.3 | 0.37 |
| `halftone` | R/G/B or single-plate spot screen | `size` | 0.5 | 0.40 |
| `engrave` | line screen; lines swell and bend with brightness | `warp` | 0.6 | 0.48 |
| `riso` | warm/cool separations as two grainy misregistered inks | `offset` | 0.4 | 0.50 |
| `glyphs` | 5×5 type in 9 sets (74-char ASCII, Blocks, Dots, Lines, Binary, katakana Code, Futhark Runes, Digits, Classic) at any size (`size` 1–25 = 7–35 px cells, tapered fader); `equalize`/`entropy` spread the characters used; `shuffle`/`churn`/`jitter`, square or LED `dot`s; `motion` Rain / Decode / Type | `contrast` | 0.8 (before the 2026-11 rework, unmeasured since) | 0.47 |
| `asciiContour` | footage as an ASCII line drawing: contours of a 3×3-Gaussian-blurred tone (`levels`, `blur` in cells) and bright ridges (`edges`) as `- _ \| / \` that follow them, light areas sprinkled with dots / bits / ░▒▓█ (`fill`, `set`); 5×7 font, 6×9-dot cells | `fill` / `lines` | 1.6 (`--still`, full canvas) | unmeasured |
| `stainedGlass` | Voronoi panes of one colour, unlit lead | `lead` | 1.6 | 0.38 |
| `streak` | fake pixel-sort: brights drag along one direction in fibres | `length` | 1.1 / 1.2 | 0.76 |

**`glyphs` in one paragraph** (reworked 2026-11-03). Glyphs are u32 bitmaps (bit `x + 5y`)
in `glyph_at`, a set per `switch` case with its own length (`glyph_count`); a cell whose
tone is under 0.1 is empty in every set and motion, so black stays black. Brightness picks
one of **9 ink levels, never one of n glyphs**: with 74 fine steps every bit of clip noise
flipped characters (`noise` 2.5); each cell instead keeps its own random glyph within its
level (0.47). `entropy` spreads the level pick, `equalize` swaps tone for its rank among 64
probes over the lit clip (rank compared in luma, the 0.1 threshold inverted in closed form,
faded out when few probes are lit, where the coarse rank lumped cells together). Lines picks
`- | / \` from the cell's 4-tap luma gradient; Binary, Code and Runes are random per cell,
brightness only sets their light. All randomness is a per-cell hash of an epoch: `churn`
re-rolls each cell on its own phase (no global flicker) and a fresh glyph glints in
`accent_color`. `size` 1–25 maps to a glyph dot of 1–5 projector pixels (cells 7–35 px, `curve` 2, default
7 = the old 14 px; before 2026-11-03 `size` was the cell in pixels, and saved shows were
converted). Each pixel lights by its exact covered area, so any `size` is clean, and 1, 7, 13,
19 and 25 (whole-pixel dots) are bit-crisp; `dot` > 0 switches to a rounded-square/circle SDF. **Decode is
capped at 2 cycles/s** (every cell goes accent at a cycle's start, a whole-wall flash). Sets
are drawn as ASCII art in `scripts/glyph_sets.py`, which sorts by ink and emits `glyph_count`/`glyph_at`,
not by hand; `set` indices are saved in shows, so append new sets, never reorder.

Why these, from how NPR and VJ practice treat footage:

- **Abstract before you threshold.** Edge and band filters on raw generated video
  amplify its per-frame boil. A pre-blur or an edge-preserving filter first is the
  fix, which is why `inkLines` reads two blurs instead of Sobel (half `edgeGlow`'s
  noise) and `toonCel` uses soft bands (Winnemöller's temporal-coherence trick;
  0.55 against `posterize`'s 0.88).
- **Fixed screens are stable.** `halftone`, `engrave`, `riso` and `glyphs` compare
  the clip with a pattern that doesn't move, so boil only breathes the marks.
  Clip-noise sensitivity ends up well under 1.
- **Contours are the exception.** A level line travels far for a small brightness
  change, so `isoLines` is the most boil-sensitive here. On a noisy clip raise `blur`
  and lower `levels` (`blur=8 levels=6` cut frame-to-frame change by about a third).
- **Rejected:** a full anisotropic Kuwahara (needs a smoothed structure tensor from
  earlier passes; a wide 4-tap gradient stands in for it) and CMY plates (light
  adds, so plates are R/G/B).

**Style lock** (9 shipped + `paletteLock`, own picker group) exists to give every AI clip of a show one house look,
so Kling/Pika renders stop reading as generic AI gloss. Each takes over the clip's surface
(marks, palette or material), or gives its light sources a treatment the render lacks.
ms: composite GPU of one full 1376×768 layer via `render-core --still` on a loaded M2,
where `filmGrade` read 2.5 (so about the 1080p numbers above × 2.5).

| Effect | What it does | Audio dial | ms |
|---|---|---|---|
| `paletteLock` | **not shipped: no `library/effects/paletteLock/` has ever been in git** (written, never committed). Every pixel snapped to 5 colours + black in Oklab (6 baked palettes + Custom); `hue` 0 = tone ramp, 1 = nearest colour; fixed dither screen between the two nearest | `hue` | 1.0 |
| `fireflies` | particles born where the clip is bright: Rise (embers cool gold → red as they climb), Hover (blinking fireflies), Swarm; + jittered halo + torch flicker on the cast light | `sparks` | 2.9 |
| `rays` | god rays: 14 taps march from each pixel, only over-`threshold` light scatters; Direction / Fan from point / Region centre; beams + drifting motes | `amount` | 3.1 |
| `aura` | stepped, drawn halo round light sources (Steps or Rings), hue walks to `outer`; subject stays crisp | `spread` | 3.5 |
| `ember` | the clip as smouldering charcoal: blackbody ramp, mid-tones glow only in Voronoi cracks, lumps breathe on their own phase | `heat` | 0.8 |
| `neon` | 2–4 contour levels of a wide blur as tubes: white core, coloured sheath, floored halo, per-segment hum and local dropouts | `glow` | 3.5 |
| `chalk` | blackboard chalk: two-blur outlines + up to 3 hatch families on a fixed screen, broken by tooth and dust | `hatch` | 3.1 |
| `stipple` | one point per jittered cell, size from tone: Dots (pointillism), Stars (constellation), Strokes (dashes along contours) | `size` | 0.8 |
| `crossStitch` | embroidery: one thread colour per cell, half stitch when dim, full X when bright, optional floss box | `coverage` | 0.7 |
| `flowStrokes` | impasto brush strokes along the clip's structure, one flat colour each, two offset grids | `length` | 3.0 |

- **Light accents read the clip, they don't track it.** `fireflies` Rise samples the light at
  each particle's birth point *now*, so the plume follows a moving source with no history; a
  source that leaves takes its plume with it. Real trails are `lightTrails` (memory, below).
- **Small-tap halos ghost.** 8–15 fixed taps round a bright source show as that many copies of
  it. `fireflies`, `aura` and `rays` rotate their taps per pixel by a white-noise hash: a fine
  static grain instead. A structured jitter (IGN) shows as a visible crosshatch on a wall.
- **Roll highlights off by the brightest channel**, not per channel: a per-channel knee clips
  red first on orange light and turns shafts yellow-green (`rays`'s `knee`).
- `neon` and `flowStrokes` amplify boil (1.4–1.6× the source's) on noisy clips; raise `blur` /
  lower `levels` (neon), or treat it as hand-made life. `chalk`'s `boil` > 0 re-rolls on purpose.
- Flash rate (`check_flash`, 30 fps, lit kasbah clip): `fireflies`, `neon`, `aura` 0/s.

**Surface** holds the effects made of the wall itself. `grainLight` (a generator) sends
thin streaks along the wall's own grain (`surface_flow`): only on lines (more edge
than around them), where the grain has a direction and the wall returns light, so
courses, quoins and carvings carry it and rough plaster, sky and glass stay dark;
audio dial `kick` (every line for a moment). 1.0–1.5 ms on kasbah / fey (busy machine).
Judge it on a show (`--show`), never on a clip: without a wall it is black.
`stoneCells` (a generator) cuts the wall into cells along its own mortar, joints and
carvings and lights a share of them on each beat (audio dial `kick`). It is the bake
reference (`fn prepare`, render-engine.md §2.4 "Bakes"): `prepare` grows Voronoi cells
along the wall's lines (outline + Canny maps, else `surface_flow`) and cuts them by colour
patch (`regions_color`), so they break along cornices and courses; `effect()` only decides
which cells light. Its cell size is fixed by the bake (a dial in `prepare` is refused by
design). Same rule as `grainLight`: judge it on a show, and in `fx_still` pair `--show`
with that show's own photo, or the cuts follow a wall the frame doesn't show.
`surfaceFluid` (a generator, memory): kicks tear the wall's own picture off as smoke. The
wall's picture rests dim at `background`; each hit (`trigger`: Kick by default, also Snare,
Hats, Bass level, Beat, Bar, Manual `gust`; no driver needed) lifts it bright over `fade_in`
by stamping it into a fluid (`tear`; `lines` leans the stamp toward the line-art map), then a
gust (`blow`: Wind at `angle`, Burst, Implode, Swirl, Along lines) blows it off; the smoke
cools from white to `glow` (`tint`), curls and fades (`decay`) before the next hit.
`sweep` (off by default) makes the hit cross the wall as a front instead. ≈ 0.8 ms memory +
1.2–2.1 ms draw for the full `fey` canvas (M2, load-dependent): green. How it works and why:
- **`background` is the flash dial.** Smoke is its own light (`smoke` 1 = the wall's picture at
  full) and covers the dim wall behind it, so a hit swings from `background` up to `smoke`. Mean
  preview brightness swing per beat on `fey`: background 0 → 12.5× (a strobe), 0.15 → 2.0×,
  0.3 (default) → 1.56×, 0.45 → 1.37×. Rejected the other end (2026-11-05): smoke lit at the
  background's own level gives back exactly the wall in place (1.15×, no flash), but the smoke
  then read as a flat tinted overlay.
- **Memory = (velocity, smoke, heat)** on a half-scale grid, 2 steps a frame. The smoke is
  light: projected white, the real wall colours it; `compensate` divides by the wall under it.
- **Rejected first version: advecting an offset and redrawing the whole photo through it.**
  To go dark between kicks the flow had to be damped so hard that no eddy formed, and the
  moved copy over the real wall read as a wobbling double image. Now the fluid is lightly
  damped (`calm` 1) and keeps rolling between hits; only the smoke fades.
- **The smoke is back-traced through a 5-tap Catmull-Rom**, not bilinear: bilinear re-blurred
  it to flat fog in ~20 steps.
- **Stamp, then blow.** The gust starts only once the picture is fully stamped (`fade_in`
  after the hit), and stamping stops ~0.05 s later. Stamping while the gust pushed smeared the
  fresh picture downwind into a flat white band at the front of a `sweep`.
- **Cost was a register cliff, not a sum.** `soft`, `billow` and `grain` each cost ~0.1 ms
  alone and 2 ms together (draw 0.9 → 2.9 ms): billow + grain now share one flow-noise pass
  of four value-only noise calls, and every noise hashes once per lattice point (a 32-bit
  mix, not `pcg2d`). Measure a combination, never one dial at a time.
- **What makes it read as soft smoke is all in the draw** (`soft`, `billow`, `grain`, `shading`):
  smoke blurs as it cools (fresh smoke is still the wall's picture and stays crisp); cloudy
  lumps and fine specks come from noise carried by the local velocity (flow-map: two copies
  dragged over a 0.6 s cycle, crossfaded), so detail rolls with the smoke instead of sliding
  over it; one tap toward a light up-left darkens thick cores (`shading`). Light builds as 1 − e^−kd, not
  through a hard threshold (that cut torn-paper edges); the black floor rises with age
  (0.02 → 0.12 density) so old haze is gone before the next hit.
- **No pressure solve.** A one-step ∇(∇·v) damping stand-in blew up into texel noise within
  0.3 s; divergence-free curl-noise forcing + vorticity confinement give the eddies.
- **The hit's timeline needs no state:** onset envelopes are exp(−t/0.18), so time since the
  hit is −0.18·ln(env); Beat and Bar are shaped the same way so every trigger hits alike. Bass
  level and Manual have no timeline: they stamp while the push is strong.
- Judge it with `trigger` Beat: `--still` pins onsets at 8 Hz, which never lets it settle.
  30 s films read `steady` on every trigger and with every fluid dial at max (velocity sits
  at its 3 canvas-heights/s clamp there).

**`growthBloom`** (a generator) and **`growthReveal`** (a clip effect: the clip, or the stage
under it when stacked on top, shows where the growth has arrived) light the wall in the order
of a growth map (render-engine.md §2.4): a fill that spreads from seeds along the
architecture, holds, and clears (Wipe in the same order, Shrink back, Fade). `field` picks the
order (default `growth_wall`; any graded map works: `regions_distance` grows centre-out),
`direction` In plays it backwards. Play: Loop / Beat (`speed` cycles per bar; Loop integrated,
Beat on the grid), Audio, Hit, Manual (`phase` = grown share: a knob scrubs the bloom).
`inner` Solid / Trail / Ripples, `front` a bright band at the edge, `fizz` a crackling edge;
Bloom's `palette` gives each region its `regions_color` hue. Cost: a full-canvas layer runs at
plain `videoClip`'s cost (composite ≈ 1.0 ms on `fey`, `--still`), +0.24 ms with Ripples,
palette, fizz and the trio's Delay all on. The app's probe: Bloom green, Reveal yellow (≈ 3.0 / 3.9 ms predicted, debug build). The timing block is duplicated in both shaders
between `growth timing: SHARED` markers: keep the copies identical (a `diff` of the two
blocks is the check). Why it looks the way it does:
- **Photosensitivity sets three rules.** A fill → clear cycle never runs faster than once a
  second, a Fade-clear never under 0.33 s (both capped in the shader from the BPM, so a fast
  `speed` at a high tempo plays slower, not faster). **Hit sends a thin travelling band, never
  a fill:** each onset restarts the wave, dropping the previous band, so the bright part is
  capped at 3 % of the growth order (trail and front), under `check_flash`'s 10 %-of-frame
  area. A wider band read 3.5–6.5 flashes/s on a dense onset track. **Audio moves a bright
  front over a faint fill** (the grown part at 0.1): a level that pumps on every kick turned
  a full fill into a 4 flashes/s wall strobe. Measured (`check_flash`, 30 fps films on
  `fey`, every play mode, fastest Beat at 300 BPM, Hit at 8 onsets/s with the widest dials,
  Audio as a 4 Hz square): ≤ 1.5 flashes/s, Hit and Audio 0.
- **Hit's timeline needs no state** (as `surfaceFluid`): seconds since the onset come back
  out of the engine's envelope, `−τ·ln(env)` with τ = 0.18 / 0.15 / 0.10 s per band
  (`compositor/mod.rs` FrameState), so the wave crosses the order at a constant pace in
  `decay` seconds (≥ 0.4). A change to those τ constants changes the wave's speed.
- **The soft edge is floored at 1/255** of the timeline (the 8-bit map steps below it).
- **Reveal keeps black black:** its front band is scaled by the picture's own brightness
  there (it lit a black clip at 0.58 before).
- `fx_still` / `fx_video` hold audio constant, so Hit and Audio films need per-frame audio:
  render through `fx_video.VidRenderer.frame(…, audio=…)` frame by frame.

`surfaceWarp`: the wall's own photo warped and projected
back, so the wall seems to move. It needs no clip (below). Eight warps (Wobble, Wave,
Ripple, Liquid, Slices, Blocks, Parallax, Trip) under one
`play` signal (Auto, Loop, Beat, Audio, Hit, Manual; `band` picks low/mid/high). About
1 ms GPU for a full 1080p canvas; `edges` + `lit_dark` up costs about 3.4× that (measured
0.22 → 0.75 ms on one kasbah region). Audio needs no driver: `play` reads `state.*` itself.

- **Warp numbers are stable.** Bulge (0), Zoom (1), Swirl (2), Melt (7) and Shake (11) were
  cut 2026-11-04; their slots stay `null` in `ui.options` and the shader plays Liquid for
  them, so a saved `warp` never changes meaning. A new warp takes the next free number.
- **Wave is two opposed sines** (golden-ratio wavelengths). One travelling sine made the
  whole texture read as sliding along `angle` (optical flow: a steady ~0.05 px/frame), though
  it displaces only across it; two opposed ones cancel the drift (~0.003).
- **Trip** mimics psychedelic "drifting": curl noise (divergence-free, so nothing pinches) on
  domain-warped coordinates in three octaves (travel weighted to wavelength), patches
  swelling (a noise gradient), and a rhythmic breath around the centre. The same recipe
  real trip-replication shaders use. Slow `speed` (≈ 0.25/bar) suits it.
- **Everything it knows about the wall comes from the surface reads** (render-engine.md
  §2.4), one mipped read each instead of tap rings (cheaper: 10.9 → 6.9 ms kasbah, 14.4 →
  11.9 ms fey, all regions, same busy machine): `lit_dark` mixes in `surface_dark`,
  `compensate` divides by `surface_lit` at a one-pixel blur (the moved/rest reads' kernel,
  so no static negative of fine detail), `edges` sharpens against the wall's own broad
  brightness, depth travel blurs `surface_depth` by `smooth`. So with a clip bound,
  `compensate` divides by the real wall and `edges` adds the wall's outlines, not the clip's.
- **Parallax reads the show's depth map** (`surface_depth`, render-engine.md) when the pack
  has one, solved backwards (src = uv − travel · near(src), 4 fixed-point steps) so the near
  side of an edge covers the far side instead of smearing. Without one it falls back to
  brightness as depth, which shreds detailed facades (every bright shutter or mullion jumps
  on its own): give the show a depth map rather than tuning the fallback. `focus` is the depth
  that stays still, `near` / `far` scale travel in front of / behind it (0 freezes that side:
  foreground bushes), `smooth` averages the depth (9 taps × 4 steps) for travel only.
- **Every light read goes through a cubic B-spline** (`read_base_smooth`: moved, rest, wall).
  Bilinear is sharp at whole-pixel shifts and soft at half ones, so a sub-pixel shift drifting
  across fine regular texture (roof tiles) slid as bands of sharp and soft: moiré. The rest of
  the moiré is `compensate` dividing by the pixel-sharp photo: a static negative of every
  stone and hole sits in the light under the moving copy, which the wall only multiplies back
  out at pixel-perfect registration. A `comp_blur` dial (divide by a mask-weighted blur of the
  photo instead) was tried and cut: the operator didn't use it. If the moiré matters on a wall,
  lower `compensate` before bringing that back.
- **One effect with a `warp` selector, not a warp filter + a base effect.** Chains
  don't exist yet (roadmap §5.15), and the operator wants everything in one place.
- **`compensate` is what sells it.** A wall shows reflectance × light, and the lit crop
  *is* that reflectance. The warped photo alone shows the real wall's static detail
  multiplied with the moving copy: two walls, one refusing to move. Warped ÷ rest
  cancels the real detail wherever the projector has headroom, so at rest the light is
  a flat flood (see the moiré note above).
  On a clip set it to 0; the ratio only means something against a photo of the wall.
  It overlaps the **Wall correction** master (the projector divides by the *blurred*
  wall's materials, [wall-model.md](wall-model.md)): with both up, materials divide
  twice, so lower `compensate` when the Wall fader is up. Kept as a dial on purpose:
  it cancels fine texture, the master corrects materials.
- **`wall_colour` keeps the light the wall's colour** (default 1: the operator found the
  neutral flood looked nothing like the wall). Per-channel division also
  cancels colour, so the flood is white with complementary fringes. Dividing by the photo's largest channel instead cancels the
  same brightness detail and leaves the wall's colours, without going over range at rest.
  0 is the old neutral flood, and is what the physics says at a calibrated projector.
- **`lit_dark` blends the two photos, always dividing by the lit one.** So at 1 the wall ends
  up looking like the dark photo, rather than the ratio flattening either photo to a flood.
  The dark photo is level-matched to the lit one's mean (`sample_image_alt`,
  render-engine.md §2.4): kasbah's is 22× dimmer in linear light, so a plain blend only faded
  to black. Hidden (`ui.needs`) when the pack has one photo or the scene sets `image`. It
  replaced the inspector's Lit/Dark switch; a show that picked Dark keeps a "back to photo" row.
- **Retired dials stay declared, hidden** (`"widget": "hidden"`, the shader ignores them):
  `tint` (it swamped the wall's colours), and `stagger`, `comp_blur`, `hue`, `saturation`,
  `contrast`, `black` (cut as unused; the output grade is now `gain` only, no tone curve). The
  six sit just before the surface-map trio in the descriptor so live dials keep compact slots. Silent trap: the engine
  refuses a param the descriptor doesn't declare, so deleting an input outright turns every
  show saved with it dark (`kasbah_test2` still sets `saturation`/`contrast`/`black`).
- **`edges` skips the divisor**, or dividing would cancel what it amplified. The ring is
  fixed (2–5 px at 1376×768). The engine has 32 float slots (`MAX_SCALAR_PARAMS`); this
  effect uses all 32, 6 of them retired.
- **`light_at_rest` 0 is WZRD's additive idea:** only what the warp changed gets light,
  and a still wall stays dark. Needs ambient light on the wall to read.
- **A hit is stateless.** Progress is `1 − envelope`, and `pow(onset, 1/decay)` stretches
  the time constant, so no effect state or new engine input was needed.
- **Silent trap:** one region's warp reads `sample_mask` at the *displaced* uv and keeps
  rest outside it, so sky can't be dragged onto the wall. That's why the descriptor
  declares `"bounds": "region"`. Several regions as "One surface" skip this, or it would
  cut seams at their borders, so they can pull in what's outside the masks.
- Flash rate (`check_flash`, offscreen, 30 fps): 0.5/s at the defaults and at Beat 8/bar,
  dark at rest, big amount, 120 and 140 BPM. The warp moves detail, not large areas of light.

**Style worlds** (8 clip effects, agent picker group "Style worlds") redraw the clip in a
medium: `rotoCel` (cel animation), `linocut` (relief print), `comic` (four-colour dot print),
`embroider` (silk needle-painting) and three forks of `embroider`: `impastoDabs` (thick paint
dabs), `sequinCloth` (sequins), `looseThreads` (glowing snips of thread), and `paintOver`, a fork of
`impastoDabs` whose dabs are never redrawn, only painted over. The operator's brief: turn AI video into specific,
opinionated, textured looks, the way Waking Life rotoscopes footage, which needs "larger
spatial regions that compute" rather than a per-pixel lens.

| Effect | What it draws | Memory holds | Audio dial |
|---|---|---|---|
| `rotoCel` | flat inks (tone bands × a coarse Oklab colour lattice, lowest band black) + coherent ink line on its own small warp; `mood` pushes shadows cool and lights warm | rgb flattened picture, a = line signal | `wobble` |
| `linocut` | a cut level (`cut`): paper above it, ink below, and only a band around it (`hatch` wide) carved in rows of pointed gouges along the form; key line always ink, the light side of an edge in the dark cut as a fine white line; optional flat second block | r tone, g line signal, b gouge direction (1 of 6), a anisotropy | `cut` |
| `comic` | the picture separated into cyan, magenta and yellow, each printed as its own dot screen (15°, 75°, 0°) in `tints` flat steps, `misprint` px off register, under a black key plate (deepest dark + key line). No flat colour fills: every colour is dots of three inks on paper | as `rotoCel` | `shade` |
| `embroider` | rows of satin stitches, one floss colour per stitch (read at its middle), round strand shading (`relief`), sheen by thread direction against a turning light, a back-stitched outline in its own thread, bare cloth in the dark. Steering: `follow` / `angle` / `patches` (direction), `vary`, `floss`, `variegate`, `detail` | rgb flattened picture, a stitch direction (1 of 8 steps from `angle`) | `sheen` |
| `impastoDabs` | separate dabs of paint, one per grid cell, each with its own angle (the form's + `scatter`), one colour, torn bristle ends, a lit and a shadowed rim; every pixel takes the topmost dab covering it. `keep` rejects a dab where the picture under the pixel is another colour, `cover` thins them out (the flat picture shows between), `boil` re-lays a share at every drawing, `steady` holds calm spots of the flattened picture (and so their dabs) between drawings | as `embroider`, 16 directions | `sheen` |
| `paintOver` | a canvas that keeps its paint: a dab, once laid, never moves or recolours; where the clip has changed, new dabs go on top (`pace`, `steady`), `restless` lays them though nothing changed, `decay` thins the paint until the wall is bare. Lit as a height field (`relief`) | the canvas itself, full resolution, one step: rgb = paint colour (square root), signs of rgb = the dab's stray, a = thickness | `sheen` |
| `sequinCloth` | rows of discs along the form, each lying over the one before (`overlap`), one colour per disc; each is a tilted mirror that flashes when a circling light meets its tilt (`scatter` 0 = a patch flashes at once, 1 = glitter). `body` 0 leaves only the glints | as `embroider` | `sparkle` |
| `looseThreads` | one snip of thread per grid cell that fades in, slides along its direction (`drift` lives a second, `travel`) and fades out; snips add up as light with a halo (`glow`) and roll off toward white; `ground` shows the flat picture under them | as `embroider`, 16 directions | `glow` |

Cost, one layer over the whole 1376×768 canvas, `render-core --still` `gpu_ms` with the
drawing redone on every frame and other agents rendering: `embroider` 3.6 ms, `comic` 5.4,
`rotoCel` 5.6, `linocut` 4.9 (of which memory 1.4–2.7, the tensor's soft image 0.75). At the
default `fps` most frames are held and cost a third less. `detail` at 0 skips its two blurred
reads (about 1 ms). The forks, best of four on a quiet machine where `embroider` reads 2.4:
`sequinCloth` 2.9, `looseThreads` 5.3, `impastoDabs` 6.5 (yellow band; measured before its
search went from 25 cells to 16).

**`gpu_ms` from `--still` cannot compare two versions of a shader.** Its cost window runs at
60 fps, where the Apple GPU clocks down by a factor that drifts: the same `impastoDabs` read
6.9 and 11.1 ms an hour apart, and savings of 20 % were invisible. Use the uncapped bench
(`render-core --bench` on a scenario naming a one-layer scene, under `scripts/perf_lock.py
run`): p50 repeats to 0.02 ms. There, total / the effect's own draw pass: `impastoDabs` 3.1 /
2.3 ms (4.0 / 3.2 with the 25-cell search and an outline), `paintOver` 1.0 / 0.2 plus 0.2 for its update, an
empty clip effect 0.3 / 0.15. Ratios carry over to the wall, absolute numbers do not.

**The two dials every one has:**

- **`simplify` is the filter's reach in space and in colour.** 0 = one texel (the source at
  half resolution), 1 = a few big shapes. It scales the spatial sigma of every pass (0.9→5 px
  across in pass 0, 0.45→3.4 texels after) and the range sigma (0.04→0.3). A first version
  scaled only the range sigma over fixed 6–8 px kernels, and the dial did almost nothing.
- **`detail` reads the tone against its surroundings**: the difference from a wide blur of
  the memory (`sample_feedback_blur`, 0.02) is amplified before banding / carving / ink
  separation, so a pale facade or a dark doorway still breaks into shapes instead of
  falling into one band. Two guards keep it from drawing halos: the gain falls with the
  blurred tensor's energy (less beside a strong edge) and the lift is `tanh`-limited to about
  one band. `embroider`'s `detail` is a different thing (colour may change along a stitch).
  `linocut`'s goes further: it moves the cut level from one value for the whole picture
  toward the tone of the surroundings (`mix(level, wide, 0.85·detail)`) and steepens the
  cut, a local threshold. There the halo is wanted (it reads as the carver's edge), so it
  has no tensor guard.
- **A dial only shows if the marks let it.** `linocut` first drew gouges everywhere, their
  width following the tone. Both dials changed the tone underneath and nothing visible:
  a 7 px gouge pattern is its own low-pass filter. The shapes have to be the picture (a
  crisp cut, gouges only in the band around it) before filtering them can show.

**The shared pipeline** (copied into each shader; there is no `#import` for it):

- **`blur_source` returns the clip's structure tensor** (central differences on the square-root
  colour: `E, G, F`), so one `sample_image_blur` read is the *smoothed* tensor. Its eigenvector
  is the direction the form runs at that spot, its eigenvalue ratio how directional the spot is.
  The price: the effect has no blurred clip any more; `sample_image_blur` is the tensor.
- **The memory is a four-pass filter, not a history.** Half resolution, `"steps": 4`;
  `feedback_age() % 4` is the pass. Pass 0 reads the clip across the form, pass 1 the memory
  along it, 2 across, 3 along: a flow-aligned bilateral filter (Kyprianidis & Döllner). Alike
  colours merge into flat shapes and edges stay cut. The same taps of pass 0 give a difference
  of Gaussians across the form, and the passes along the form smooth it along the line
  (flow-based DoG): lines that run unbroken instead of the speckle a plain edge detector gives.
- **Drawn on twos.** The drawing is redone `fps` times a second; on the frames between, every
  pass returns its own texel. That stepped time is half of why footage reads as drawn.
- **Flat steps are cut with explicit neighbour reads** (`lab_step`), never `fwidth` / `dpdx`:
  the shaders return early outside the mask, a derivative after that is undefined at a region's
  edge, and `region_scissor_is_bit_identical_for_every_shipped_effect` fails on it.
- **Directions are quantised and sticky.** `linocut` and `embroider` read a wide tensor (22–26 px)
  and store one of 6 / 8 directions per texel, changing it only when the form has turned by
  most of a step. One direction per patch is what lets rows of marks keep a global phase (a
  per-pixel direction shears any stripe pattern), and it reads as a hand holding its angle.
- **`decay`** blends the drawing before into the new one in all four (default 0).
- **Black stays no light**: the lowest ink band, the ink of `linocut` and `comic`, bare cloth
  in `embroider` (unless `cloth` is given a colour).

**Separately placed marks** (`impastoDabs`, `looseThreads`; the operator's reference was a
film painted in overlapping dabs):

- **One mark per grid cell, a 5 × 5 search per pixel.** A mark's middle is anywhere in its
  cell, so the search is sure of every mark whose middle is within 2 cells: the cell is half
  the longest reach (half length, plus half the travel and the halo in `looseThreads`). Size
  dials therefore trade against density: coverage is about 16 / `aspect` layers, and a longer
  `travel` means fewer snips. A mark that reaches past 2 cells is cut along cell borders.
  `impastoDabs` looks only at the 4 × 4 cells nearest the pixel: the far row and column can
  add only the last pixels of the longest dabs' tips (about 1 pixel in 1000 differs, no grid
  shows, even at `size` 24) for a fifth less cost. Not tried in `looseThreads`: its marks
  add up, so a dropped far cell would probably dim halos along cell borders.
- **One `load_feedback` at the mark's middle gives its colour and its direction** (nearest
  texel: the alpha is a direction index, which must not be interpolated).
- **The search is the cost, about 0.15 ms per cell**, whatever is inside the loop: an integer
  hash per cell (5 ms), `blue_noise` (same result, cheaper), a float hash, no memory read and
  no colour maths all measured within noise of each other once the hashes were gone. Fewer
  cells is the only lever, and it costs density. On the uncapped bench the cost splits evenly
  over the steps (noise read, memory read, direction trig, the two end reads, the tests), so
  there is no hot spot to remove. Measured and dropped in `impastoDabs`: skipping cells out
  of reach (7 % slower: the test costs more than the cells it saves), an integer hash for
  `blue_noise` (20 % slower), the dab test as a function called 16 times instead of a loop
  (19 % slower), a fast path for `boil` 0 (nothing). Kept: one flat loop of 16 instead of two
  nested (6 %). Reading the bristle noise once for the winning dab instead of per candidate
  saved nothing.
- **A stateless mark cannot be steady.** Every dab is read again from the picture at every
  drawing, so the dabs flicker about twice as much as the clip itself changes (mean change per
  drawing, 0–255: clip 5.5, dabs 11.3). `steady` holds a texel of the flattened picture when
  pass 0's new value is within `steady · 0.2` of the held one (the texel's alpha carries + 2
  through passes 1–2 so they pass it on untouched; pass 3 takes it off). That brings 11.3 to
  7.8 at 0.5 and no lower than 7.3 at 1; a squared mapping with a bigger hold left a patchwork
  of old and new frames. Dabs that truly stay need the canvas in the memory: `paintOver`.
- **`keep` is what lets big dabs hold the picture**: tolerance `0.045 / keep²` on the
  square-root colour, so the dial's whole travel is used (a `mix` to a small tolerance only
  bit in its last tenth). Rejected pixels fall to the next dab or to the flat picture.
- **Dials the operator cut** ("those things do almost nothing"): `bristle`, `relief`, `follow`,
  `patches`, `ground`, `outline` (+ `outline_paint`) in `impastoDabs`, the same minus `relief`
  and `ground` in `paintOver`. Hidden, not deleted, and the shaders no longer read them:
  constants at his last values (`BRISTLE`, `RELIEF`, `PATCH`), dabs always follow the form,
  `ground` 1, no outline at all (it cost 4 % and touched 1.5 % of pixels at its default).
  `paintOver` keeps `relief`: there it is the light on the height field (20 % of pixels move
  between 0 and its default). A dial's reach cannot be measured on `paintOver` by comparing
  frames when the dial acts in `update()`: any change sends the canvas down another path.
- **Seeds that grow with time are wrapped** (`ep` mod 4096) before they offset the cell, or
  hours into a set the float loses whole numbers and neighbouring cells share a mark.

**The canvas in the memory** (`paintOver`): the memory is the painting, and `update()` only
ever adds to it, which is what makes dabs permanent and the effect a quarter of
`impastoDabs`' cost.

- **One candidate dab per pixel per frame.** Cells take turns, once in 25 frames
  (`k = (age % 25) · 12 % 25` picks the cell of each 5 × 5 block; the active cells are 5
  apart, so their dabs never overlap in one frame). The update tests that one dab instead of
  25. A bare wall paints itself in within about 0.8 s; a cut in the clip is painted over in
  the same time.
- **A dab is laid only where the canvas is out of date** at the dab's middle: the palette
  colour the clip gives now differs from the stored one, and the raw clip is further from the
  stored paint than `steady` allows. The stored colour must compare exactly, so it sits in
  rgb unblended, offset by 0.002 so its sign bits are free: they carry the dab's 3-bit stray
  (`variegate` is applied when lit, not baked in). Thickness is the alpha, continuous, so
  `decay` can thin it.
- **What dissolved keeps its colour record** (alpha 0, rgb kept), so a still part of the clip
  goes dark and stays dark until the clip changes there. A spot with no record at all takes
  the first dab that comes, whatever `keep` says (an underpainting): without that, big dabs
  left holes where no dab of a near colour ever landed.
- **Traps.** Chance and position must not come from the same `blue_noise` tile: `restless`
  dabs landed in rows (chance now from a float hash, the seed shifted on both axes). A dab
  whose middle is off the clip is skipped, or the border repaints for ever (its middle,
  clamped into the box, never gets the record). On a still, about 1 % of pixels keep changing per drawing at
  `restless` 0: neighbouring dabs repaint each other's middles. Not chased.

**Rejected, with the reason** (a first round of five was deleted by the operator: "these just
don't look good"):

- *The picture carried by sheen alone* (two forks of `embroider`, never installed). Tone as
  thread direction, in bands (`damaskSilk`): the bands are the only shapes left, three or
  four blobs. Tone as each stitch's answer to a sweeping light (`goldwork`): a sepia
  `embroider` with less detail, and shifting the answer by patch direction paints blobs that
  are not in the picture. One thread colour throws away what the family is judged on.

- *Region analysis faked from blurred mips* (a Kuwahara filter off `sample_image_blur`, tone
  bands, a Sobel outline: the first `rotoscope`). Mips blur across edges, so shapes came out as
  lumps and the outline only followed band borders. It is the look of `toonCel`, which the
  operator had already deleted. The first `rotoscope` is still on disk only because a stage in
  the `stadsmakers` show uses it; it is in no picker group.
- *Clip colours in flat cells* (a quadtree of discs and arcs, a field of extruded blocks):
  relatives of the deleted `pixelate`. *Rows of lines lifted by brightness*: relative of the
  deleted `isoLines`. *A Turing pattern masked by the clip*: the pattern hid the picture.
- *Relief and layered-paper looks* (terraced relief, backlit paper-cut, tried three ways): a
  smooth height or glow gradient inside each layer reads as molten plastic, not as paper.
- *Flat inks plus dots and hatching* (the first `comic`): next to `rotoCel` it read as the
  same effect. A print look has to carry the colour in the screen itself.
- *Spray stencil* (`stencil`: one hard cut, overspray mist, drips, ghosts): deleted by the
  operator, "don't like this look".
- *A reach that only merges colours* loses the source: with fixed 6–8 px kernels fine
  detail was gone at every `simplify` value (see the two dials above).
- A renamed dial breaks open shows: `effect.upsert` refuses a new descriptor while a layer
  still passes the old dial name, and every other upsert fails with it until that is undone.
  A changed look gets a new id (`rotoCel`), never a new dial set under an old one.

**Generators** (own picker group, 8 in `library.json`; this table also lists generators filed elsewhere) make their own picture: no clip input, played from a
deck slot (skill `live-engine`, "Generators"). ms: composite GPU of one layer over all four
kasbah regions (≈ the whole 1376×768 canvas) via `render-core --still`, audio pinned at
peak, on a machine shared with other agents. Rows marked † are the ISF ports measured on
`fey` with one full-canvas pass at default dials (the `caustics` reference read 4.7–4.8 ms in
the same windows), "max" with every cost dial at its max.

| Effect | What it does | Audio dial | ms |
|---|---|---|---|
| `phoenixFire` | a wall of fire climbing the region: coals → flames → white-hot blaze, lava veins, sparks; `energy`/`warmth` take a `clip.energy` driver | `audio` | 3.3 |
| `caustics` | pool caustics: a Voronoi edge net (F2 − F1) through a turbulence warp, a deeper rotated net, slanted light shafts that light the net; canvas space, one water body across regions | `ripple` (kick ring that refracts the net) | 3.6 |
| `asciiWorld` | monochrome ASCII line-art world per region (after wibandwob.com's *Mutualism*): staggered tiles each type in a thing (bit table, crenellated ghost, triangle / stepped / cup critter, ray-sun with a face, marching dotted oval, ▓▒░ meter on the 3 bands), hold `rebuild` bars, erase; water + a walking critter along the bottom, flyers trailing `~~~~`, twinkling sky; everything moves a cell at a time | `audio` (kick ring of `* .` from the centroid, meter rows, star lift) | 1.5–2.1 |
| `solarFlare` † | a sun on black from a polar filament fbm (nimitz "Flaring" via mojovideotech's CosmicFlare): white-hot core, corona, rays drifting out to exact black at `reach`; Sun / Eclipse (black disc + corona) / Starburst; Oklch `temperature` red dwarf → blue giant; `rake` lights relief facets facing the sun (normals), `catch` glints rays on canny edges | `gain` (kick swells the core + flare ring) | 2.3 (max 4.9) |
| `jewelVortex` † | jewelled whirlpool (chunderfpv "jvr2"): power-law spiral arms with beads travelling along them, `morph` tight coil ↔ loose arms, 7 Oklch palettes; `relief` bends the radius into the deepest point, `glint` flashes beads on facets facing an orbiting light | `gain` (kick bead ring, mid twist) | 1.2 (max 1.9) |
| `lavaFlow` † | lava-lamp / marbled filaments: an iterated cosine domain warp read as glowing contours; Contours / Liquid / Marble; 6 palettes; `grain` runs the contours along the wall's lines (`surface_flow`), `relief` makes them topographic (depth) | `amplitude` (low swells the big folds) | 2.8 (max 4.7) |
| `dawnPortal` | a mirror-symmetric light portal at dawn: log-spaced nested diamonds zooming out of a white-hot core, anamorphic horizon flare with drifting knots, god rays, a cool haze column walled in by 2D-fbm cloud banks with gold-burning rims and mottled lit bodies, chromatic halo arcs, embers, 24 fps film grain; Frame Canvas (default) centres one portal so it can sit on a symmetric facade's axis; `rake` lights relief from the portal, `catch` burns the XDoG line art where its light lands; trio mode **Clouds** turns the map's masses into the banks (rims face the portal; on `lineart_xdog` the building's own drawing burns gold) and **Delay** bends the tunnel's phase | `gain` (built in: kick sends a diamond pulse out + swells the flare) | 3.4 on `fey`, a busy window where `solarFlare` read 2.7; Clouds mode +1 |
| `noisePath` | port of Kamoshika's "3D Noise-Driven Path" (compute.toys/view/3353): a tangled 3D path per region seen by an orbiting camera with shallow depth of field, white-hot in focus, grainy bokeh tubes out of it; a new path draws in from its tip every `cycle` beats, each hit punches zoom + RGB split (`pulse` = how hard); `rgb_split` (default 0) holds a steady split open between hits, which keeps the three-channel span work on every frame (the cost of a punch, held) | `trigger` (what fires the punch: Kick by default, Snare, Hats, Bass level, or the tapped tempo grid: Every beat, Beat 1–4 of the bar, Beats 1 + 3, Beats 2 + 4, a hit on the beat decaying like an onset; built in, no driver; `audio` and `throb` are retired, hidden) | 7–10 (one region / canvas: ≈ 2.5, see below) |
| `snowfall` | a snow cycle (from the crowd piece "Snowfall on the Château"): flakes in 4 parallax depths slanted by `wind`, after a 1 s bare wall a few flakes at once (8 % of full) that thicken steadily (`su^1.7`; a smoothstep^1.5 read as an abrupt rush); the storm and the piling are laid out as shares of the time before `melt` (full snowfall at 50 %, piling 30–95 %), so a low `melt` shrinks them proportionally instead of crushing them; flakes keep falling on the finished pack into the melt's quiet start and die away as the thaw shows; the melt ends exactly at the wrap; `sparkle` makes about half of them crystals that flash (hot core, 4-point star on the bigger ones); snow settles from just before the storm peaks: a speckled dusting on every up-facing surface (`surface_normal`; roofs, sills, bush tops) thickening into a blanket, caps on every ledge (`pile` px) and thinner ones on band tops (stone over a brick course); then a wet, patchy melt from the low edges up with drips; `speed` integrated (1 = 50.5 s cycle, 0 freezes the snow), `melt` = when the melt starts as a share of the original 45 s cycle, with `STORM_EXTRA` = 5.5 s added before it (the storm ~25 % longer, the melt's seconds unchanged, so stored `melt` values keep their meaning); trio mode **Pile** settles snow on the map's white instead | none (audio moved flakes, which read as jitter) | 1.2–1.9 on `fey` (the crowd original read 7.5) |

- **`snowfall` bakes where snow settles** (`fn prepare`: distance down to the nearest ledge
  top, up-facing score, drift noise, drip zone) and decides only how much has fallen/melted
  per frame, so it costs a sixth of the per-frame original. Three lessons from the operator
  watching it on the wall: **falling particles must never take a live value times time** (an
  audio `gust` × time shook the field even at 0.02); **wind is a shear of the cell columns, not
  an x scroll** (a scroll slid flakes across columns, each with its own speed and offset, so they
  jumped); and **no audio moves a flake at all**, not even a bounded flutter. Judge it with
  `render-core --still` from a real show folder: a scene file outside it gets no conditioning
  maps (no normals, so no roof snow), and `maps.json` must name the same pack path. Band
  tops (no depth step) are found by a blurred, ±8 px-long, lighter-above edge over a surface
  that returns light: without that last test every window pane's top frame over dark glass
  passed, and the windows filled with snow.
- **The ISF ports (†, here, Patterns and `noiseResolve`) share a shape:** a region-local frame
  by default (centroid, bbox height, `region_seed` desync) with `frame` = Canvas for one picture
  across merged regions; black outside the marks (backgrounds and grey floors of the originals
  are opt-in dials); a built-in `react` dial for kick rings from the centroid; 1–2 native wall
  hooks beyond the trio that do nothing without depth or the map. On a façade cut into many
  small regions (`fey`), Region frame looks like a patchwork; Canvas reads better there.
- **Constant-width lines without `fwidth`:** carry the pattern's own scale analytically (the
  warp Jacobian in `lavaFlow`, the cell's pixel size through `blueprintScan`'s recursion, the
  push's stretch factor in `rippleLattice`, `|y|/|∇y|` in `waveLines`), so the mask early-out
  can stay first and lines fade, instead of sparkling, once they get denser than ~2–3 px.
- **`fx_still check`'s `floor` means nothing for a generator** (it is the max output on a black
  input frame: `caustics` reads 0.91). Judge a generator's black floor on engine stills.
- **`noisePath` turns a compute scatter into a gather, and that sets its cost.** The original
  splats ~1 M random points along the path per frame into an atomic buffer; effects here are
  per pixel and can't scatter. So every pixel rebuilds the whole path (64 points → Catmull-Rom
  sub-segments) and adds, per sub-segment, its length inside the pixel's bokeh disc
  (segment ∩ circle) over the disc area: the original's expected hit count, exact and seamless
  at joints. `grain` rounds that count stochastically to bring back its Monte-Carlo speckle.
  Per-pixel path work is uniform, so it costs every lit pixel the same: **the original's cyclic
  noise measured ~18 ms at 32 points (full canvas, M2), mostly the noise itself**, so the path
  is a hash-driven random walk instead (momentum = `curl`, a pull to the centre, a radius clamp
  that keeps it off the orbiting lens). Dropped from the original: inverting the frame every
  other cycle (a grey flood over the wall). **On one region (a canvas layer: fey's) the path is
  built once a frame and binned** (2026-11-09): `fn tick` walks it into the 64 slots, `fn update`
  (memory at ¼) writes per 8 px tile a bitmask of the span pairs that can reach it, and each
  pixel visits only those, with the same per-pixel cull, so the light is the same (fx_still
  PSNR ≥ 132 dB over 17 cases: times, dials, all four map modes). Full canvas, GPU incl. the
  slots + memory passes: fey's dials 11.2 → 2.8 ms, default 11.3 → 2.4, max blur/width/size
  15.6 → 8.4. A layer on several regions (each its own path) still walks per pixel (≈ 8 %
  dearer than before: the tiled branch's registers), as does any frame whose slots are
  stale (`slots_key` in slot 0's w: a dial ridden while paused, a TAKE's first frame).
- **`asciiWorld` / `asciiContour` draw from tables packed by `scripts/ascii_pack.py`** (the 5×7
  font and the text-drawn sprites, shared by both): edit the drawings there and re-run it; it
  rewrites the block between the `generated` markers in both shaders. **The tables are
  module-scope `const` arrays on purpose:** as function-local `var` arrays (the usual fix for
  indexing by a variable) Metal rebuilt them on every call and the generator cost 27 ms; as
  `const` it costs 2.3 ms. `asciiContour` misses hairlines (a cell reads 13 points, so a 1 px
  line drawing mostly falls between them); it wants subjects with body, glows or fills.
- **The classic Shadertoy water caustic (Dave Hoskins) was rejected for `caustics`.** Its
  `p / sin · 0.005` term only behaves near p ≈ (−250, −250), it tiles every 2π, and thresholding
  it gave shards, never a connected net. The Voronoi net is guaranteed connected.
- **Time wraps at a period every rate divides** (`caustics`: 2π·64 over integer rates), so a
  long set never jumps; noise-driven drift wraps at 4096 s instead (one reshuffle an hour or so).
  `caustics`' `speed` is integrated (`i_param`, seconds) so a ride bends the water; the
  wrap still holds because the integral grows like time.

**Patterns** (own picker group, 8 in `library.json`): geometric generators ported from ISF shaders (†, measured
as above). All have `frame` Region / Canvas and the trio.

| Effect | What it does | Audio dial | ms |
|---|---|---|---|
| `matrixRain` | Matrix rain (IMIMOT lsXSDn): 5×5 glyphs (mirrored kana, digits, Latin, kanji, binary) down a fixed grid, heads travel and glyphs never slide (crisp on a projector); 1–4 parallax layers, 4 directions, 5 palettes; `depth_layers` puts the front layer on near relief, `splash` makes trails linger on canny edges | `speed` (integrated, so a mid driver surges it) | 2.8 (max 5.9) |
| `ledGrid` | LED matrix (IQ 4dBSRK, CC BY-NC-SA): rounded dots with bloom, cells under `threshold` black; `source` Twinkle / Surface (the map at each cell centre against its neighbourhood: the wall as an LED picture) / Depth / Ripple / Audio bars | `react` (high-onset sparkles; Audio bars meter); no kick ring by design | 1.0 (max 1.8) |
| `hexPipes` | hex Truchet pipes (dr2 ltVBDw via mojovideotech, CC BY-NC-SA) as neon tubes on black; arrow comets and dashed rails flow along them, ring swirl + drift; `depth_scale` grows hexes on near relief, `edge_glow` flares pipes on canny edges | `flow` (kick pulse runs through the pipes) | 1.4 (max 2.7) |
| `blueprintScan` | kd-tree rectangles per region (glslsandbox 21290.5) in crisp lines; a scan front lights them in a staggered cascade: Diagonal / Radial / Depth sweep / Field sweep / Kick / Cell flicker; `edge_snap` brightens split lines on real edges | `gain` (kick ring) | 2.4 (max 5.8) |
| `easedBars` | bars with one crest each sliding on any of 30 easings (Batty M3fyRs), staggered into a mirrored wave; layouts Columns / Rows / Rings / Spokes / Depth bands / Field bands (map contours: region outlines rippling inward), beat sync | `gain` (kick crest pulse) | 0.8 (max 2.1) |
| `rippleLattice` | Silexars "Creation" (XsXXDn): ripples warp a neon lattice of points/lines with an RGB fringe; one or twin sources; `relief` delays the rings by depth | `ripple_amount` | 1.6 (max 3.1) |
| `waveLines` | xLights "waves" (4ljGD1): 1–12 glowing wave lines, one audio band each (low → high, no FFT: synthesised harmonics); Horizontal / Vertical / Rings / Contours (depth level sets) / Field contours (map level sets) | `react` (kick pulse along every line) | 2.1 (max 5.8; Field contours + Warp 6–7) |

- **Licences:** `ledGrid` and `hexPipes` derive from CC BY-NC-SA 3.0 sources (non-commercial,
  credit in the shader header); the other Shadertoy-derived ports state none, which Shadertoy
  defaults to the same licence.

**Glitch & 1-bit** (4, own picker group): hard black/white generators for breakcore, glitch and
techno; mono ink plus one accent colour. Each has `frame` Region / Canvas, `variant` and the trio.
Every beat-grid event (re-chop, glitch step, snap, slip) halves its rate on the grid until it is
≤ 5 steps/s (the strobeGate rule, any tempo). GPU ms unmeasured: hashes only, except `bitRot`
(5 value-noise calls ≈ 0.5 ms by the shader-craft cost table).

| Effect | What it does | Audio dial |
|---|---|---|
| `corrupt` | k-d chop of the box into blocks, each a 1-bit texture (static, scanlines, barcode, checker, Bayer ramp, sort smear, data cells, wireframe), re-chopped on the beat; `hold` keeps a block's layout 4 steps; textures scroll/fizz between hits; `tear` slips bands; Drive lights whole blocks by the map at their centre | `tear` (kick tears harder) |
| `dataStream` | lanes of streaming barcode / ticks / dotted bits / segmented meters (meters ride the low/mid/high bands), fat and 1 px; per-beat lane glitches (invert, jump, stretch, blank), staggered re-layout every 8 beats, a scan hairline per bar with a glowing wake | `speed` / `glitch` |
| `moire` | two gratings (Lines, Rings, Spiral, Lines × Rings) a hair apart, combined XOR / AND / Split (inside vs perpendicular hatching) / Fringes (interference contours only, ~7 % lit); B snaps angle + phase on the beat; kick = an outward bulge; period in projector px | `angle` (kick bulge built in) |
| `bitRot` | domain-warped noise crushed to 1 bit on `crush`-px pixels: Fill / Bands / Crust (dither grains on the edge only), Bayer-stippled edges in a rim colour; `stutter` holds motion to n steps per beat, `slip` jumps the field per beat | `threshold` (kick nudges it) |

**Fey glitch** (8 generators + 4 clip effects, agent picker group "Fey glitch", made for the
Château du Feÿ set 2026-11-07; Xander kept the crisp structural ones and dropped the smeary ones): dark-by-default breakcore glitch built on the show's conditioning maps; warm ink + a
red/cyan split pair; kicks (`burst`) and a band (`drive`) built in; trio Mask / Reveal. They skip
the flash check on purpose. GPU: one layer on all 7 fey regions, audio pinned, `--bench`
composite p50 0.3–1.0 ms (p95 ≤ 1.9).

| Effect | What it does | Maps | ms p50 |
|---|---|---|---|
| `sliceStrobe` | each region (`region_bbox`) cut into slices strobed by a step sequencer with end-of-bar ratchets; slices show the wall photo as scanlines / lines / dither; kicks light one region in turn | surface_lit, lineart | 0.39 |
| `scanBloom` | a fringed front through a growth map (`field`, default growth_show_6; growth_wall in a show without it) trailing broken CRT scanlines; kicks burst the grown area; hot wipe | growth_show_* | 0.34 |
| `outlineShatter` | Voronoi shards near the region outlines (`source`, default regions_outline) fly apart with per-channel offsets, cracks glow | regions_outline, lineart | 1.0 |
| `depthLadder` | 40 equal-depth bands as a ratcheting step sequencer of constant-width contour lines + the depth-contour map; downbeat near→far sweep; `glitch` 1 strobes, 0 = one step per beat, no ratchets, soft kicks, bands crossfading | depth, depth_contours | 0.51 |

Batch 2 (shared helpers `seq_clock` = steps per beat with ×2/×4 end-of-bar ratchets, `finish` = roll-off
+ premultiply). The clip effects keep added light (edges, cracks, rims) on the clip's lit pixels.
`regionStutter` reads region identity from the `regions_color` map rather than `region_index()`,
so regions freeze independently on a full-frame (canvas) layer and every region pass writes the
same memory.

| Effect | What it does | Maps | ms p50 |
|---|---|---|---|
| `outlineRelay` | packets with hot heads + RGB ghosts race along the region outlines in a growth order (`field`, default growth_show_6; growth_wall in a show without it); the train skips on steps | regions_outline, lineart, growth_show_* | 0.31 |
| `reliefStrobe` | depth normals cut into facing-direction facets; a sequencer lights random directions, crisp facet borders | normals | 0.45 |
| `insetRings` | `region_inset` iso-rings; one marches inward per step, random others flare, RGB ghosts; kick front rim → heart | region_inset | 0.37 |
| `laserScan` | per step a few H/V beams land and drift; edges flare white-hot under them, beams faint in haze | edges_canny | 0.79 |
| `regionSlip` (clip) | the clip in region slices that slip with RGB split, drop out, hard edges; slips ease back | region_bbox | 0.37 |
| `contourGate` (clip) | the clip seen only through depth bands a sequencer opens, contours bright in the clip's colours | depth | 0.40 |
| `regionStutter` (clip, memory) | per region (regions_color) freeze-frames on steps, offset + RGB split + rim | regions_color | 0.28 + 0.13 memory |
| `clipShatter` (clip) | the clip shatters into Voronoi shards near the outlines, per-channel offsets, cracks | regions_outline | 0.93 |

**Stadsmakers** (agent picker group "Stadsmakers"): generators made from the operator's
reference images (ambient, beings, misc folders). Each has an integrated rate dial and takes
audio through one amount dial (`react` or `kick`), built in.

| Effect | What it does | Audio dial | GPU ms |
|---|---|---|---|
| `emberFlutes` | three ember hourglasses (saddle fields `x² − y² + c`, each breathing on its own clock) behind vertical columns; `refract` goes from flat quantized bars to ribbed glass | `react` | 1.8 |
| `eclipseBowls` | two shallow bowls of soft light meeting at a dark horizon: only the lower arc is crisp, hot crescents at the rim tips; `pillars` adds thin lines with halos (stepped arc lips above 0.75), `iris` runs hue with brightness; `frame` Region / Canvas | `react` | 2.0 |
| `ferroPrism` | glassy liquid drops marching out along mirrored spokes from a dark presence, each rim a seven-wavelength spectrum; `melt` fuses spokes into tendrils; `frame` Region / Canvas | `kick` | 4.9 |
| `thermalHalo` | a grainy halo round a black core, ember red inside through pink and lilac to a blue rim; the core is the hottest part of a wandering heat field (four sources through a sine warp), so it stretches, pinches in two and merges; each kick launches a ridge from the core's edge whose position rides `1 - onset_low` (no state, no `beat_phase`); `frame` Region / Canvas | `react` | 2.4 |
| `glassLobes` | a form of two fused ovals seen through a sheet of travelling glass ribs (upright reeds over the top, flat ripples below, `reed` moves the line between them); each rib is a lens, so the form breaks into lobes with a thin hot rim, a dark body and sliding glints; `bend` intact → sliced → shattered; `frame` Canvas / Region | `kick` | 3.1 |
| `thinFilmPools` | an oil film across the whole wall: ember, pink and lilac bands follow the contours of a flowing thickness field round black pools that drift, join and split, deep blue on the thick ground; `drain` 1 = a standing soap film, black at the top; a kick sends a ring of thinning through the film; `frame` Canvas / Region | `react` | 3.8 |
| `colourShadows` | three lamps of deep colour (ember, magenta, a dimmer royal blue) throw grainy pools; two large dark bodies wander in front and each throws one shadow per lamp, so the wall shows two-lamp mixes, single hues and a black heart with an ember limb; a kick throws the shadows outward, the hearts stay black; `frame` Region / Canvas | `react` | 3.3 |
| `emberDrapes` | a few tall leaning pleats of one folded sheet on black, each carrying the ember → pink → lilac → blue run across its own width, one side a crisp fold edge, the other dissolving; a kick is a kink climbing the pleats; `frame` Region / Canvas | `react` | 4.0 |

GPU: `render-core --still` `gpu_ms` on the `stadsmakers` show, one layer on all four
overlapping regions, default dials, loudest audio; `caustics` reads 5.1–5.5 on the same measure.

**Room pieces** (same picker group): a light source plus the room's depth map, so things that
stand off the wall cast shadows. None is tested on a real wall.

| Effect | What it does | Audio dial | GPU ms |
|---|---|---|---|
| `shadowLamp` (generator) | a point lamp (plus a `twin` opposite in a second colour) travels a path in front of the wall (`path` Orbit / Sweep / Sun, `speed` in orbits/min, integrated); Lambert from the normals, cast shadows from a 14-step march through the depth map toward the lamp; `height` low = raking light; `bulb` shows the lamp as a hot point that hides behind nearer things | `react` | 4.0 (1.8 with `twin` 0) |
| `lampReveal` (clip) | the same lamps lighting the picture: it shows in the lamps' pools, cut by hard shadows; `ambient` = how much of the picture stays outside the light | `react` | 3.1 (two lamps) |
| `roomLight` (clip) | the picture is the light source: its light spreads over the room as a `glow`, shaded by cast shadows that lean away from its bright parts; `cut` lets the same shading cut the picture, `throw` stretches the shadows, `focus` makes only the brighter parts give light | none | 4.0 |

GPU: one canvas layer on the `stadsmakers` show, silent, without the generator feeding the two clip effects.

**Surface light** (picker group of that name; none tested on a real wall):

| Effect | What it does | Reads | Audio dial | GPU ms |
|---|---|---|---|---|
| `goboLight` | patterned light (`pattern` Blinds / Window / Dapple / Lattice) on a plane hanging off the wall, thrown by a directional lamp circling the wall's axis: the pattern slides as the lamp moves, relief catches it shifted (parallax) and casts shadows (10-step march); `pool` = the round beam, `fill` = a second colour in the dark | depth, normals | `react` | 1.8 |
| `bodyHeat` | `thermalHalo`'s grainy ember → pink → lilac → blue halo, but the black core is the room: the heat field is the depth map read soft at two sizes (0.06 and 0.2 canvas heights) through a slow warp, so the bands hug whatever stands off the wall; `level` = how far off the wall a thing must stand to be a body; no depth map: `region_inset` | depth | `react` | 2.5 |
| `satinDrape` | a slow height field of long folds lit by one low circling lamp; colour follows how the cloth faces the lamp (ember crests, pink, lilac, blue, black shade), heavy grain; the room's soft normals tilt the sheet (`drape`), so it hangs over the bodies | normals | `react` | 3.4 |

GPU: `render-core --still` `gpu_ms` on `stadsmakers`, one layer on all four regions, default dials (`shadowLamp` reads 4.6 on the same run).

- **`filmGrain` (clip effect, same picker group) is that grain on any clip**: `amount`, `size` (px), `rate` (Hz), `gain`. Xander asked for at most four dials, so its surface-map trio is declared but `"widget": "hidden"` (the one library effect whose trio does not show). `noisy` is the other grain: white TV static, per-pixel, no clumps.
- **`bodyHeat` and `satinDrape` each hold a copy of `thermalHalo`'s `turb` and `film`** and its energy → tint mapping (the capped energy that keeps hot light a tint, never white): a change to that finish goes in all three.
- **A lit field that should read as a gradient needs gentle normals.** `satinDrape` with a steep height gradient saturated into flat orange slabs on black; a gradient gain under 1 and `lit = (n·l + 0.3) / 1.3` spread the light over each fold.
- **Three siblings of `goboLight` were rejected and deleted** (`sonarPing`: rings bending over the depth with echoing edges; `phosphorWall`: flashes frozen in a fading memory; `fresnelEdges`: rainbow fringes baked round every line). Lessons kept: a smooth distance bake wants a soft minimum (`-log(sum(line * exp(-k * dist))) / k`), with the floor inside the `log` far below `exp(-k * reach)` or the whole wall lights; a tail that should end must reach 0, since 4 % linear still shows as 22 % grey after the sRGB encode.

- **`lampReveal` holds a copy of `shadowLamp`'s lamp code** (`lamp_at`, `lamp_light`, `bulb_glow`): change both
  together. One effect can't be both, because an `image` input is what makes an effect a clip effect.
- **A picture as light gives soft shadows.** A picture covering much of the wall is a large soft box:
  gathering it truthfully (many directions, each with its own march) gave a haze with no visible
  shadows. `roomLight` keeps, per spot, one mean offset to the light and how one-sided it is
  (`fn update`, a quarter-resolution memory, twelve blurred reads on two rings), casts one ray
  toward it, and fades the shadow where the light sits all around. The offset is stretched by
  `throw` on purpose; at 1 the shadows are true to the room and short.
- **The blurred reads belong in the quarter-resolution `update`**: per pixel at canvas size the same
  twelve reads cost 5.8 ms, in `update` 0.5 ms.

- **What the operator kept and dropped.** Kept from the first six: `emberFlutes`, `eclipseBowls`, `ferroPrism`, all broad soft luminous forms with
  smooth gradients, grain and rich colour, close to the finish of their reference image.
  Dropped the same day: a figure in iron filings, a black hole in fine prismatic streaks, a
  corridor of small hard squares (a literal subject, or fine busy detail). In his deck he then
  ran the kept ones faster and louder than their defaults (`speed` 2.5–4, `react` 2, `prism` 1):
  default calm reads as too slow.
  Second round: `thermalHalo` he likes most of all, `glassLobes` is "ok but not amazing", and
  he deleted `prismDoors` (a hall of rectangular glass door frames with hot edge lines). So the
  direction is `thermalHalo`'s: an organic wandering field, wide grainy colour bands, no drawn
  outlines or geometric frames.
  `thinFilmPools`, `colourShadows` and `emberDrapes` were written to that direction (they reuse
  `thermalHalo`'s colour schedule, grain and compressed audio response) and are not yet rated.
- **Additive colour bodies wash out; black has to be built in.** Plain overlapping colour
  fields came out pale and 95 % lit, and a sheet coloured along its length came out as a violet
  veil. What worked: give the dark its own cause (bodies that occlude lamps, a film thin enough
  to go black, a sheet cut to 0 between its pleats) and measure the share of the frame that
  reads exactly 0 against `thermalHalo`'s (about half).
- **Function-scope arrays are expensive here**: replacing them with plain `let`s took
  `colourShadows` from 5.9 to 3.9 ms.
- **"Soft" is not "blurred".** A brief that forbade anything thin produced a defocused picture
  (`glassLobes` round 1). What reads as finish is tonal range: few large forms, edges as crisp
  as `d / fwidth` gives, a narrow rim rolling to white, a body that falls to near black, bloom
  behind. Fine busy texture is what he drops, not sharpness.
- **A kick that lights a whole large shape trips `check_flash`; one that travels does not.**
  A deleted piece (`prismDoors`) lighting a whole outer frame read 4.5–5.5 flashes/s, so its
  pulse had to lose 90 % of its strength on the way out. A `beat_phase × onset` front is invisible in practice (the
  onset has decayed before the front reaches anything), hence the slot launcher.
- **The shader tools need the app; a still does not.** `upsert_effect` talks to the app's
  engine and fails while it is closed (`view_media`'s shader refs fall back to the open show's
  files, [mcp-server.md](mcp-server.md) "Looking: one tool"). A `wzrd_mcp.stills.piece` scene run through
  `render-core --still --effects library/effects` compiles a library shader with the engine's
  own compiler (line-mapped errors in `still.json`), renders it at any moment, dial setting and
  fake audio, and prices it (`gpu_ms`, without `--no-cost`).
- **A kick that pushes moving marks trips `check_flash` without any visible flash.** Its fake
  audio hits 8 times a second; `ferroPrism`'s ring both displaced its travelling drops and
  brightened a wide annulus, which read 4 flashes/s. A narrow ring and a small push read 2.0
  at defaults (4.5 at `kick` 2 with `flow` 2).
- None of these has been through `fx_gate` (its bench plays clips; a generator bench doesn't
  exist yet).

**Forest glitch** (3 generators, in no picker group, so they sit in the picker's New section): neon green + hot pink (two colour dials),
each with its own copy of `glitch_uv` (the 6 copies across this set and the next have 4 different bodies; row tears + jumped macroblocks re-chopped `rate` times per beat; torn
pieces swap the two colours) and a built-in `kick`. Mask / Reveal trio only. Not probed (no
design layer was free); by the cost table all are hashes + ≤ 5 noise calls, expected green.

| Effect | What it does | Audio dial |
|---|---|---|
| `forestMycelium` | two gyroid nets through turbulence: green hyphae with nutrient pulses, pink spore nodes where they cross, patches breathing in and out; kick ring from the centroid | `kick` |
| `forestRings` | tree-ring cross-section following each region's shape (`region_inset` + wobble): panels and arches read as trunks; pink heartwood rings, a heart→bark front per bar; torn rows slip their rings | `kick` |
| `forestSpores` | stateless rising motes with two ghost taps as a trail; glitched ones snap to square pixels and jump | `kick` (swells them) |

A second set in the same palette and conventions (its own `glitch_uv` copies, built-in `kick`,
Mask / Reveal trio; also unprobed, by the cost table all green except `rootNetwork`, a
2-pass Voronoi ≈ 1.8 ms). Two read the wall's own lines (`glitchMoss`, `pixelDrip`),
so they go dark on a show without those maps.

| Effect | What it does | Audio dial |
|---|---|---|
| `glitchCanopy` | turbulence vines stretched vertical (trunks + twigs), pink pixel canopy popping in each region's top; torn pieces pixelate and swap colours; chromatic `split` | `kick` |
| `glitchMoss` | the wall's lines as green circuitry with packets crawling along them; pink rings of pixel moss march outward from them (`reach`, `rings`) | `kick` |
| `glitchTree` | `count` fractal trees per region (mirror-fold recursion, `depth` levels) grow, sway, blossom pink at the tips, then dissolve pixel by pixel; one cycle per tree per 1/`speed` s | `kick` |
| `mossBloom` | 1-bit Bayer moss spreading in a growth map's order (`field`, default slot 15, `growth_show_1`, a show-only map; growth_wall in a show without it) behind a pink front, held, then wiped by a second front; Mask / Reveal trio (added 2026-11-10, identical at `map_amount` 0) | `kick` (fronts) |
| `pixelDrip` | the wall's lines pixel-sorted downward in 6 taps per column; columns slip long on the beat | `kick` |
| `canopyScan` | vaporwave: 3 parallax pine treelines as neon rims with scanline fill over a slit pink sun; region frame (one sun per region) | `kick` (sun) |
| `rootNetwork` | noise-warped Voronoi roots with pulses travelling out from pink nodes; glitched cells flip pink | `kick` |

**Trails & memory** holds the effects that keep a picture between frames (`fn update`,
render-engine.md §2.4 "Memory"); each row gets the app's Clear button.

| Effect | What it does | Audio dial |
|---|---|---|
| `lightTrails` | light over `threshold` leaves a trail that rises and curls, cools gold → ember and breaks into dust | `decay` |
| `echo` | feedback tunnel: bright parts echo outward (`zoom` > 1) or inward, spiralling (`spin`) and drifting in hue, around each region's centroid | `zoom` |
| `reactionDiffusion` | generator: Gray–Scott coral / cells / labyrinth (`pattern`) that feeds on pale stone and starves on slate, glass and sky (`surface_albedo`, `stone`); kicks drop seeds | `kick` |
| `noiseResolve` | clip effect (VIDVOX "Noise Adapt"): pixels that change explode into RGB / mono / tinted static and lock back channel by channel at `decay`⁴ per second; still parts stay clean; static only where the clip has been lit (`noise_where`), so black stays black; `block`, `levels`, `boil`; map Drive sets the threshold; kicks scramble a ring | `react` / `threshold` |
| `inkBleed` | bright parts drop ink that bleeds along the wall's grain, pools on pale stone and stops where the wall turns dark; a fixed paper-fibre noise makes the front creep | `flow` |

- **Memory holds only what persists; `effect()` composes clip × `base` with it** (`max`, so the
  clip's own bright parts aren't counted twice). Feeding the whole output back made the lit
  wall smear with the drift (the old `library/prototypes/lightTrails/`, superseded).
- **New light enters the memory by `max`, not `+`:** the memory then stays bounded at any
  `decay`, and the film verdict reads `steady` (diffusion and drift only average).
- Judged on `fey` and `kasbah_test2` with a sparse moving-light clip: a full-frame bright clip
  fills `echo` and `inkBleed` toward white; raise `threshold` for such footage. `inkBleed` only
  shows the wall's grain with `--show`. GPU: `memory-trails` (lightTrails on 5 regions) 0.56 ms
  median for the updates.

- **`noiseResolve` stores a flag as an offset, not a sign:** a noisy channel holds `2 + r`.
  `memory_stats`' "grows" check compares means and misread negative flags; read flags with
  `load_feedback`, never the filtered `sample_feedback`. ≈ 0.64 ms memory + 0.36 draw (canvas).
- **`reactionDiffusion` is the steps + scale reference** (`"memory": {"steps": 4, "scale": 0.5}`,
  `load_feedback` on the exact grid, reflecting edges: without them a stripe grew along the
  box and canvas edges). It stores (1 − A, B, |∇B|) because f16 is precise near 0, not near 1.
  Its step is capped at one unit per update for stability, so below 60 fps it grows slower
  (half speed at 30); its `decay` (K15) is split across the descriptor's 4 steps. ≈ 0.57 ms
  for all 7 regions of `fey`.

- **`blur` is four small passes in a half-scale memory** (`"memory": {"steps": 4, "scale": 0.5}`,
  step = `feedback_age() % 4`): across + down at a tight tap spacing, then again at 4× (the
  input is smooth by then, so sparse taps don't alias). 9 taps each; ≈ 1.1 ms memory + 0.2
  draw on a full canvas at any radius, most of it the four passes' fixed cost. Under ~3 px
  of sigma `effect()` mixes the sharp clip back in, because half scale is softer than asked.
- **`rgbSplit`'s time split is a lag, not a delay:** red and blue are running averages in
  the memory (one tap each). A true frame delay needs a ring of past frames per layer,
  which the engine doesn't keep; a tile atlas inside the memory was rejected because a
  layer's regions each write only their own box and those boxes overlap. At `decay` 0 its
  update returns 0 without a tap and `effect()` is the old split bit for bit; the leftover
  cost of being a memory effect is the pass itself (≈ 0.17 ms on a canvas layer) and the
  memory pair. Memory lane `a` flags "seeded", so raising `decay` from 0 starts from the
  clip, not from black (which tinted the picture green).

Still not in the library: a true frame-delay Delay RGB, datamosh, slit-scan, temporal
denoising (the first three need a ring of past frames). Any library filter also runs as a master effect over the whole wall
(render-engine.md §2.1 `post`): it must multiply by `mask`, which is then the regions' union.

## Authoring conventions (follow them for new effects)

Light model, cost table, compile traps and how to design one: skill `shader-craft`
(`wzrd_mcp/skills/shader-craft/`). These are the library's own rules on top.

- **A `brief` in every descriptor**: one line, under ~70 characters, saying what it looks like on the
  wall. It is each effect's line in every agent's catalog (`get_scene_context`) and the first line of
  the picker's hover, so write what someone choosing an effect needs. Without one, both fall back to the
  description's first sentence. `upsert_effect` keeps the old `brief`/`description`/`audio` when an update's
  descriptor leaves them out.
- **One `image` input, one sampling site.** Every shader reads the clip only
  through `fx_in(uv)` (`#import clip`, which also gives `in_box`, `clamp_box`,
  `tap`). A layer's `stages` feed the same call, so every clip
  effect already reads a generator unchanged (`render-engine.md` §2.1).
- **Shared helpers come from modules** (`#import hash | noise | color | light |
  clip | space | sdf | time | maps | glyphs`, `render-engine.md` §2.4 "Shared
  modules"). An effect imports a module only when every name it defines that the
  module also defines is the same function; a variant of its own (`chalk`'s
  `hash22`, `rays`' `vnoise`, the `dither` effect's `bayer8`) stays local and that
  module stays out, because a module takes every name it defines. To change a
  helper for one effect, give the local copy another name.
- **A blur is a blurred read only when it replaces about eight wide taps and the
  look survives.** A soft image costs ≈ 0.42 ms a frame per layer whether the
  branch runs or not (`render-engine.md` §2.4 "Blurred reads"). The library's tap
  loops were measured against it and kept: `blur` (four half-scale memory passes,
  0.45 ms against 0.66), the ring edge detectors (they need sharp taps), `fireflies`,
  `rays` and `streak` (jittered or directional gathers whose grain is the look).
  `filmGrade`'s halation is the one that converted (`blur_source` + one read, same
  picture, −0.2 ms with halation on). A dial that turns such a blur off carries
  `"gates_blur": true` in the descriptor, as `halation` does, so the effect costs
  nothing extra while it rests at 0.
- **Additive-safe output.** Return premultiplied colour × `mask` (sampled
  at the *output* uv, never the displaced one) × `gain`, the same as the
  built-in `videoClip`. This is also what lets the engine **clip each pass
  to its region's mask box** (render-engine.md §2.4 output bounds): light
  outside it is cut. Don't call `sample_mask` (that makes the effect shade
  the whole canvas — slower), and if an effect must glow past its region,
  declare `"bounds": "canvas"` in its descriptor. Colour ops
  un-premultiply (`rgb / max(a, 1e-4)`),
  work, and re-multiply. Every effect maps black to zero light: posterize,
  dither and heat keep band 0 at black, lumaKey's keyed area is black.
- **Work in clip-box space.** `layer.image_box` is the contain-fitted rect
  the clip lands in; kaleido/mirror/transform/vignette/pixelate anchor on
  it (aspect from `box size × state.resolution`). Folds and zooms
  mirror-repeat (`tri`) so they never open holes.
- **Displacement clamps into the box.** rgbSplit, noiseDisplace and
  waveWarp return 0 for pixels outside the box and clamp displaced reads
  into it — otherwise the box edge pulls in transparent black seams.
- **A flipped clip's box has its min edge past its max edge** (`flip_h`/`flip_v`,
  Clip settings), so compare against `min`/`max` of the corners, as the footage
  effects do (`box_lo`, `box_hi`). No error: the plain `all(uv >= b.xy)` test fails
  everywhere and the clip goes black. Every library effect handles it since 2026-11-04;
  `rgbSplit`'s offset stays in screen space, so its flipped picture is lit but not mirrored.
- **Under a mirror fill the box is one copy.** `fit: "mirror"` (also what Auto picks
  for a square or portrait clip on a wide wall) tiles mirrored copies across the
  canvas, but `layer.image_box` holds only the first, so a box test blanks the rest.
  Bound "is there picture here" tests and edge clamps by the prelude's
  `image_extent()` (lo.xy, hi.zw), which spans the canvas along a tiled axis; `#import
  clip`'s `box_lo`/`box_hi` and the footage effects' copies do since 2026-11-21.
  `mirror`, `kaleido` and `transform` still frame their geometry on the one copy, so
  under a mirror fill they light only it.
- **Marks that carry brightness need a biased edge** so value 0 gives no mark at
  all: a plain `smoothstep(s - aa, s + aa, v)` lights half a pixel at every dot
  centre on black (`dots` in `halftone`, `line_at` in `engrave`).
- **Musical time** is `bars = state.beats / 4` (speeds are "per bar"), on the tapped grid.
  Never `state.time * state.bpm`: `bpm` moves while a tap eases in, so hours into a set
  that count races and every beat re-roll fires each frame. `state.time` follows the leg
  transport and speed master.
- **A `speed` dial the operator rides is integrated**, never multiplied into time:
  descriptor `"integrate": true` (a phase in seconds) or `{"clock": "bars"}` (a phase
  in bars, `surfaceWarp`), and the shader builds the phase on `i_param(i)`
  (render-engine.md §2.4). `time × speed` jumps by the change × all elapsed time.
  Keep the plain product only where hits must land on the bar grid (`surfaceWarp`'s
  Beat): an integrated phase drifts off it after a ride.
- **Every effect with memory has a `decay` dial** (K15), 0..1: 0 = gone next frame, 1 = never
  fades. Map it the one shared way, retention per second = `decay⁴`
  (`select(pow(d, 4.0 * state.dt), 0.0, d <= 0.0)`), so the fader means the same in every
  effect and at any frame rate. Pinned by `every_library_memory_effect_has_a_decay_dial`
  (exempt: `noisePath`, whose memory is a per-frame scratch table, not a picture).
- **Every effect carries the surface-map trio** (pinned by `every_library_effect_has_the_surface_map_trio`; the operator's ask, 2026-11-04: pick any of
  the show's conditioning maps live, choose how it acts, ride one strength fader). Three
  float dials, last among the visible floats (`snowfall` has a hidden `gust` after them), under one `Surface` heading:
  ```json
  {"name": "map", "type": "float", "default": 4, "min": 0, "max": 31, "step": 1, "ui": {"picks": "map", "section": "Surface"}},
  {"name": "map_mode", "type": "float", "default": 0, "min": 0, "max": 2, "step": 1, "ui": {"options": ["Mask", "Reveal", "Warp"]}},
  {"name": "map_amount", "type": "float", "default": 0, "min": 0, "max": 1, "step": 0.01}
  ```
  - `map` is a catalog index (`library/conditioning_maps.json`); `ui.picks: "map"` makes the
    inspector a dropdown of the open show's maps with thumbnails. The shader reads it as one
    0..1 field: `conditioning_field(u32(f_param(N)), uv, blur)` (prelude; it folds the
    colour-coded maps to a scalar). Default: the map that suits the effect among those every
    show has (`edges_canny`, `lineart_xdog`, `surface_soft`, `surface_pale`,
    `regions_*`, `surface_reflectance`); depth maps are absent without a depth map. An extra
    `field` picker defaults to a growth map: a show-only slot for `scanBloom`, `outlineRelay`
    and `mossBloom`, the built-in `growth_wall` for `growthBloom` and `growthReveal`.
  - **`map_amount` 0 is the effect as it was, bit for bit, and costs nothing**: every map
    read sits inside `if (amount > 0.0) { … }` on the uniform dial, so `map_amount` 0 runs
    no extra tap (`easedBars`, `ledGrid` and `grainLight` ship it above 0). 1 = the mode at full strength. **Every mode is continuous at 0** (a
    tiny `amount` looks like the effect as it was), so riding the fader up from 0 never pops.
  - **Modes share one vocabulary** so the operator learns them once; an effect offers the 2–5
    that mean something for it, `Mask` first:
    **Mask** light only where the field is white (`out *= mix(1, field, amount)`);
    **Reveal** a threshold the fader rides: pushing it up hides the field's dark parts first,
    and at 1 only the brightest stays (`out *= smoothstep(amount - 0.1, amount, field)`);
    **Warp** the effect's sampling uv pushed along the field's gradient (one-sided
    differences: three reads at a blur);
    **Drive** the field sets the effect's own main dial locally (its label names that dial:
    "Density", "Size", "Threshold", "Speed"…);
    **Delay** the field offsets the effect's phase/time, so motion travels across it
    (contours, distance, depth);
    **Tint** the field shifts hue/palette. A mode specific to the effect is fine when none fits.
  - Budget at `amount` > 0: ≤ 3 `conditioning_field` reads per pixel (a blurred read is 4
    taps), no `region_sdf` / `sample_mask` (they make the effect shade the whole canvas).
    Read at the displaced uv where the effect displaces, at the output uv otherwise.
  - Measured: full-strength modes on five regions add ≈ 0.2 ms GPU (benches `surface-maps`
    vs `surface-maps-off`, generators; `surface-maps-clips*`, neon + acuarela on clips).
  - A map the show lacks reads 0: `Mask` and `Reveal` then go dark. That is the operator's
    cue to pick another map, not a bug.
- **Don't gate light to the wall in an effect.** The wall already returns light only
  where it can; call `wall_weight(uv)` only to move light onto the stone.
- **`"default": "surface"` on the `image` input** reads the pack's lit crop (else its
  dark surface) over the whole canvas with nothing in the scene; a scene `image` param
  overrides it. Such an input isn't a clip slot: deck clips get their own layer
  (`clips.ts::playSlot`) and the picker shows no "needs a clip". Pinned by
  `surface_default_binds_the_packs_photo`.
- **A dial's `ui` blob is for the inspector, the engine never reads it:** `options`
  (names for a mode dial, a dropdown instead of a fader; indexed by value, a `null` entry
  is a retired choice that keeps its number), `section` (a heading above the
  dial), `show_when` (`{"play": [3, 4]}`: only while that dial has one of those values),
  `needs: "both_photos"` (only when the pack has a lit crop and the scene sets no `image`).
  `curve` (a fader taper: value = min + span · position^curve; 2 is "slightly logarithmic", gives the
  low end twice the travel; drags, ⇧-fine, nudges and mod ranges all follow it, `ui/Fader.tsx::taper`).
  Use `show_when` once an effect has more dials than one mode uses.
  Colour inputs carry the same `ui` (`section`, `show_when`; the engine dropped it before
  2026-11-04, so a palette-mode colour showed in every mode), plus `blend`
  (`{"dial": "colorize", "off": 0}`: the dial that mixes the colour in; the picker dims
  with a "does nothing while…" tooltip at `off`). Every colour must change the picture
  in the modes it shows in: gate it with `show_when` or `blend`.
- **A dial not worth a fader is hidden, never deleted: `"widget": "hidden"`** on its input.
  The desk drops its row (`dialRules.ts`), the picker's dial count and search skip it
  (`isDial`), and the agents' effect digest leaves it out (`_dial_compact`; the full spec
  still lists it). The shader keeps reading it at its default and a show that saved a value
  keeps loading. Deleting the input instead breaks both: `LayerEffect::from_params` refuses
  a scene naming a param the descriptor lacks, and shaders read dials by index
  (`f_param(N)`), so every later dial would shift. To bring one back, delete the key.
  The 2026-11-20 sweep hid the weakest quarter of the library's dials this way (the
  operator's ask: too many sliders to know what to ride live). What earns a fader: it
  visibly changes the picture across its range and is something to play, not calibration
  (pre-blur, anti-alias softness, seeds, black points, generic hue/saturation/contrast).
  Never hidden: `gain`, the surface-map trio, `field`, `decay`, the `audio` dial, a dial
  another one's `show_when` / `blend` names.
- **Every dial declares `min`/`max`/`default` (+ `step`, `unit`)** — the
  UI's knobs and the MOD ranges read them through `effect.describe`.
  Mode/toggle dials are floats with `step: 1`.
- **Cheaper without changing the look** (the 2026-11-08 pass; prove each with an `fx_still`
  A/B of raw floats, before/after, and price it with `render-core --still`'s `gpu_ms`):
  - *Return before the taps.* An early-out on `mask` / the box goes above any loop whose
    result no derivative needs (`neon`: 2.9 → 1.0 ms on a region); with a `dpdx`/`fwidth`,
    right after it (`surfaceWarp`). Reads only a dial value needs sit behind that dial
    (`surfaceWarp` skips its wall divisor at `compensate` 0).
  - *Constants of the loop index in a `const` table* helped `aura` (−0.5 ms) but slowed
    a Kuwahara paint filter (+1.1 ms, reverted): copying the table into a local array to index it can cost
    more than the transcendentals the compiler was already folding. Measure; don't assume.
    Same for keeping a 3×3's offsets in an array for a second pass: `stainedGlass` ±0,
    `rootNetwork` slower (both reverted).
  - *Hash a cell once.* Several time-shifted copies of one field share one cell loop
    (`forestSpores`' trail, 7.9 → 3.1 ms), and only the rows a spore can reach get visited.
    Finite differences of value noise a small step apart share the cell's corner hashes when
    all points fall in it (`lightTrails`, `surfaceWarp` Trip), else the old reads: same numbers.
  - *Pixel-invariant work in `fn tick`* (`laserScan`'s beams: 16 beams 3.8 → 3.3 ms, the
    default 7 about even, as the slots pass costs ≈ 0.1 ms of frame). A tick runs only while
    time moves and sees the first region's params, so it writes the inputs it used into spare
    `w` lanes and `effect()` uses the slots only when they all match its own, else computes
    per pixel as before: a paused dial ride or a second region stays exact. Tried on
    `noisePath`'s walk and reverted: 10.9 → 10.7 ms, its cost is the per-pixel span loop.
  - *A per-pixel loop over many items: bin them into tiles* (`noisePath` 11.2 → 2.8 ms; per
    pixel, 64 slot reads alone cost ≈ 7 ms): `tick` builds the items, `update` (memory at ¼,
    texel = tile, packed in a corner so idle SIMD groups stay idle) writes each tile's item
    bitmask (8 bits per f16 channel), each pixel visits only its set bits.
  - *Static wall terms go in `fn prepare`* (`reactionDiffusion`, `inkBleed`, `surfaceFluid`,
    `pixelDrip`): bake the dial-free part, apply the dial after the read (`reactionDiffusion`
    memory 2.3 → 1.6 ms, `inkBleed` 2.6 → 1.6). Baking `surfaceWarp`'s edge lumas bought
    nothing over its identical fixes (early-out, skipped divisor, shared Trip hashes: 5.8 →
    4.2 ms in Ripple), so it has no bake. Cost of the trick: a layer whose bake isn't
    cached yet stays dark for the bake's tiles (≈ 10 frames at 1376×768 for a few-tap bake)
    and then fades in, and a bake is f16 read bilinearly, so at a half-scale memory or a
    displaced uv it is near, not exact: `reactionDiffusion` 43–57 dB (a chaotic sim, same
    pattern), `pixelDrip` 32–42 dB (single pixels of its thresholded lines flip; same look). Skipped for `glyphs`' `equalize` probes: they read the clip, whose frame a
    slot key can't see.
- **Photosensitivity (calm pieces only).** The flash check below is for smooth,
  soothing or ambient effects: those may not flash above 3 large flashes/s at default
  dials. Glitch, strobe and breakcore generators flash on purpose and skip it
  (Xander, 2026-11-07); the caps already shipped in older effects stay. strobeGate halves its rate until
  `rate × bpm/60 ≤ limit` so it stays on the beat grid, and all its layers
  gate **in phase** — per-region desync (`region_seed`) would multiply the
  flashes the room sees. The cap is 2.5, not 3: `check_flash` counts edges
  in a 1 s window, so a 3 Hz square gate reads 3.5 flashes/s (fail). A
  Python port of the gate through `check_flash` passes at every tempo
  20–400 BPM even at the worst dials (max 3.0/s; defaults max 2.5/s).
  **`check_flash` counts per pixel, not mean brightness** (≥ 10 % of the frame swinging by
  0.1 within 100 ms), so 1-bit content trips it without any global flash: an inverting band
  sweeping across fast-scrolling barcodes read 6/s, and re-rolled tear bands over big solid
  blobs 4.5/s. Steady motion is one long run and counts once; what counts is the changed
  share hovering around 10 %. So brighten instead of invert, and cap the share of rows a
  re-roll may touch (`bitRot` 9 %, `corrupt` 16 %). Check a generator over time with
  `check_flash` on 30 fps frames from `fx_still.Renderer` with a fake beat onset, at 128 and
  ~175 BPM.

## Gates and how to re-run them

**Two jobs, two tools.** *Looking* at an effect (does a mode read the wall, does it move
right, what survives on this wall) is the hub's **`view_media`**: `layer:<id>` /
`effect:<id>` render through the real engine on the open show's regions, at the moments you
pick, as light and `on_wall` (skill `shader-craft`, "How shaders worth playing get made"). A dial setting off the
draft is `view_media`'s `params=` on an `effect:<id>`; on a design layer it is `upsert_layer`, so one agent at a time per show. **Numbers** (bit-identity of a
change, black floor, NaN, a sweep over dials or over the whole library) are `fx_still` /
`fx_video` below: raw float arrays, no app, no show open, safe to run from parallel agents.
They render one full-canvas region with a newer naga than the engine's, fake `region_sdf`
and show nothing that reads the mask, so never judge a look on them alone.

**`scripts/fx_video.py`** is the same renderer over a real clip, frame by frame: a
source | effect mp4, a 6-frame sheet, a full-size frame, and lit / floor / boil. Use it for
anything that moves (particles, flicker, boil); stills hide all three. `--show projects/<show>`
(or `--pack`) bakes that show's wall for the surface reads the way the engine does
(`fx_still.Renderer.set_surface`, a numpy port of `surface.rs::bake_bundle` — keep the two
in step), `--depth <png>` a depth map alone; without either every surface read is zero.
An effect with `fn update` runs its memory frame by frame at dt = 1/fps (`--feedback` is a
no-op kept for old command lines). `--codec` picks the mp4's ffmpeg encoder (VideoToolbox H.264 on macOS, `libx264` elsewhere).

**`scripts/fx_still.py`** needs no engine, window or screen, so use it while
writing an effect: it composes prelude + shader + main and renders one region
offscreen. `sheet` shows source over result, `preview` writes `preview.jpg`,
`check` prints lit %, black floor (must be 0), frame-to-frame change and noise
sensitivity. A memory effect is warmed up first: the engine's frames at 1/60 s for
`--warmup` seconds (default 2) before the still. Its compiler is newer than the engine's; what proves the engine
accepts every shipped effect is `region_scissor_is_bit_identical_for_every_shipped_effect`
in `compositor/tests.rs`. For GPU cost without a window, a one-layer scenario through
`render-core --bench` under `scripts/perf_lock.py` reads `perf.gpu.passes`.

`scripts/fx_gate.py` (+ `scripts/winbounds.swift`, compiled on first use)
drives a release `render-core` over WS on port 9177. `--bench` is a scratch
project with a pack and `generated/*.mov`; it gets one layer per region
(≤ 7, clips round-robin). Outputs go to `test_results/fx_gate/`.

- **`probe`** — `effect.upsert` → `scene.load` putting it on the design
  leg → `effect.upsert` again; the second reply carries the §2.6 probe
  verdict. All 15 green at 1.4–2.1 ms (2026-10-25, after the probe stopped
  timing the live frame and timer noise — render-engine.md §2.6). **The probe thumbnail is always black
  for clip effects**: the probe binds no image (render-engine.md §4 #11).
- **`run`** — per effect a cold boot; `perf` frame-interval p95 over 10 s
  (live only, then with the design leg awake via a `preview`
  subscription), then an 8 s **60 fps screen recording** of the window →
  `check_flash`. Two traps: the engine window must be **visible and in
  front** (a covered window's swapchain is throttled to ~30 fps, so the
  baseline itself reads 33 ms), and a second `telemetry.subscribe` on one
  connection **replaces** the channel set rather than adding to it.
- **`preview`** — one-layer canvas scene, window screenshot → `preview.jpg`.

**Last full run (2026-10-12 evening, after the perf pass — region scissor
per layer — M2 on battery, `projects/fx-bench`):** all 15 pass — live p95
17.11–17.30 ms (baseline `videoClip` 17.12), live+design ≤ 17.44, 0
dropped, flashes/s ≤ 2.5 (edgeGlow; strobeGate 1.5), no region visibly cut
at its mask box. Headroom with the design leg awake ≥ 0.86 for every
effect (edgeGlow was 0.35 before the pass). The run's recordings were
pruned (pre-upgrade shaders); re-run the gate for fresh ones. That run covered the 15 effects
of the time; most of today's 93 have never been through the gate.

**Why not record the `preview` channel (~15 fps)?** Simulated square-wave
strobes through `check_flash` (2026-10-12): at 15 fps a 7.5 Hz strobe reads
0 flashes/s and 7–8 Hz read ~2 (false pass), while timing jitter adds +0.5 to
honest rates (a legal 3 Hz reads 3.5, false fail). 30 fps tracks 60 fps.
`check_flash` itself is blind to exactly 10 Hz (and multiples) at any fps,
because it compares each frame with the one 100 ms later.
