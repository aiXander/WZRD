# Effects library — clip effects for the live set

The library of reusable clip effects (gig plan C6/F1). Every show in the app runs on
one copy of it, `~/WZRD/effects`: shaders, thumbnails, saved defaults and the picker's
groups, so the Effects tab reads the same in every project. The engine side (how an
`image` input, `sample_image` and clip decode work) is
[render-engine.md](render-engine.md) §2.1/§2.4; this doc covers the library: layout,
the catalog, the authoring conventions every effect follows, and how the gates are run.

## Layout and install

```
library/effects/<name>/
  shader.wgsl        # fn effect(uv, mask) -> premultiplied vec4
  descriptor.json    # inputs with min/max/default/step; + "description" (the operator's effect search matches it: write the words someone would search for), "audio" (the engine reads neither)
  preview.jpg        # 640×480, a real frame of the effect on a generated clip
library/effects/library.json   # the picker's groups a fresh machine starts with
```

**`library/effects/` is what ships; `~/WZRD/effects` (`WZRD_EFFECTS_ROOT`) is what runs.**
`wzrd-app/src-tauri/src/effects_home.rs` fills the second from the first before each
engine boot and hands it to the engine as `Cli::effects`, so rename, delete, defaults,
`upsert_effect` and thumbnails all act on it with no other code knowing.

- **A new effect** in `library/effects/` reaches the running library on the next boot, in
  the picker's "New" section. File it in `library.json` too (`test.py mcp` fails
  otherwise), though that only decides a fresh machine's groups.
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
  unless given `--effects ~/WZRD/effects`. `render-core --bench` and `fx_gate.py` keep
  their own copies, so gate results don't move with the operator's edits.

### Why one folder

The operator uses one library across shows, and wanted the tab to stop differing per
project. Pointing the engine at one folder took one line in the shell; syncing per-show
copies would have needed a merge rule for every edit. **The cost is a show is no longer
self-contained**: moving one to another machine means bringing `~/WZRD/effects` along,
and an edit reaches shows already played. The operator chose this knowingly ("for now").

## Catalog (54)

Every effect ends with a `gain` dial (0–2). "Audio" is the dial to put an
`audio.*` driver on (with a `range`, render-engine.md §2.1). Defaults look
right with no audio (`--no-osc`).

| Effect | What it does | Audio dial |
|---|---|---|
| `kaleido` | mirrored-wedge kaleidoscope around the clip centre; `twist` bends it into a spiral (Resolume's Bendoscope) | `zoom` / `twist` |
| `mirror` | `mode` 0 L→R, 1 T→B, 2 quad fold, 3/4 flip H/V (Resolume's Flip); fold axis sways | `sway` |
| `rgbSplit` | R/B channel offset along a spinning direction (Shift RGB) | `amount` |
| `pixelate` | big pixels anchored on the clip box; `dot` makes LED dots with dark gaps | `size` |
| `posterize` | a few flat colour bands, perceptually even | `levels` |
| `edgeGlow` | Sobel outlines lit in the clip's colour (or `tint`), flat areas dark | `boost` |
| `noiseDisplace` | displacement by two drifting value-noise fields | `amount` |
| `strobeGate` | beat-synced soft gate, **hard-capped at 2.5 cycles/s** | `depth` (never `rate`) |
| `hueShift` | hue rotation (offset + per-bar cycle) + saturation | `shift` |
| `lumaKey` | keep bright parts (or dark, `invert`); kills a lifted floor | `threshold` |
| `heat` | thermal false colour from luma; palette scroll | `offset` |
| `waveWarp` | travelling sine-wave ripple | `amp` |
| `dither` | ordered Bayer 8×8 into 2–8 levels (or mono) | `size` |
| `vignette` | fade toward the clip box edges | `radius` |
| `transform` | zoom / rotate / spin / pan, mirror-tiled past the edges | `zoom` |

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
| `oilPaint` | one-pass anisotropic Kuwahara: flat strokes along the forms | `radius` | 2.7 / 3.7 | 0.64 |
| `inkLines` | XDoG: 0 lit lines, 1 woodcut, 2 negative | `threshold` | 1.2 / 1.4 | 2.82 |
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
  six sit last in the descriptor so live dials keep compact slots. Silent trap: the engine
  refuses a param the descriptor doesn't declare, so deleting an input outright turns every
  show saved with it dark (`kasbah_test2` still sets `saturation`/`contrast`/`black`).
- **`edges` skips the divisor**, or dividing would cancel what it amplified. The ring is
  fixed (2–5 px at 1376×768). The engine has 32 float slots (`MAX_SCALAR_PARAMS`); this
  effect uses 29, 6 of them retired.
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

**Generators** (9, own picker group) make their own picture: no clip input, played from a
deck slot (skill `live-engine`, "Generators"). ms: composite GPU of one layer over all four
kasbah regions (≈ the whole 1376×768 canvas) via `render-core --still`, audio pinned at
peak, on a machine shared with other agents.

| Effect | What it does | Audio dial | ms |
|---|---|---|---|
| `phoenixFire` | a wall of fire climbing the region: coals → flames → white-hot blaze, lava veins, sparks; `energy`/`warmth` take a `clip.energy` driver | `audio` | 3.3 |
| `caustics` | pool caustics: a Voronoi edge net (F2 − F1) through a turbulence warp, a deeper rotated net, slanted light shafts that light the net; canvas space, one water body across regions | `ripple` (kick ring that refracts the net) | 3.6 |
| `aurora` | up to 3 folded curtains per region box: fold brightening (brighter where the sheet turns edge-on), rays from a sharp lower edge, green → violet with height, gaps where a sheet starts/stops | `audio` (pulse along the curtain, mid shimmer) | 1.3 |
| `warpStars` | hyperspace: 3 layers of one-star-per-wedge round each region's centroid (`x`/`y` move it), radius 1/(1 − z), streaks stretch as they near | `audio` (kick stretches streaks) | 0.8 |
| `edgeRunner` | a line just inside each region's outline + inward glow, comets running round it; `cascade` hands them region to region by `region_index` | `kick` (pulse up both sides from the foot) | 1.3 |
| `traces` | circuit grid: segmented horizontal/vertical lanes carrying packets with tails, pads flare at live crossings, lanes re-roll slowly | `kick` (ring lights the grid) | 1.8 |
| `asciiWorld` | monochrome ASCII line-art world per region (after wibandwob.com's *Mutualism*): staggered tiles each type in a thing (bit table, crenellated ghost, triangle / stepped / cup critter, ray-sun with a face, marching dotted oval, ▓▒░ meter on the 3 bands), hold `rebuild` bars, erase; water + a walking critter along the bottom, flyers trailing `~~~~`, twinkling sky; everything moves a cell at a time | `audio` (kick ring of `* .` from the centroid, meter rows, star lift) | 1.5–2.1 |
| `orbiters` | comets with momentum orbit each region's centre, overshoot and fall back with tapered tails; state lives in slots (`fn tick`, render-engine.md §2.4 "Slots"): slot `i` belongs to region `i % region_count`, physics in the region's own 0..1 box. Clear reseeds them | `kick` (flings the swarm outward, gravity pulls it home) | — |
| `noisePath` | port of Kamoshika's "3D Noise-Driven Path" (compute.toys/view/3353): a tangled 3D path per region seen by an orbiting camera with shallow depth of field, white-hot in focus, grainy bokeh tubes out of it; a new path draws in from its tip every `cycle` beats, the beat punches zoom + RGB split | `audio` (kick widens the punch) | 7–10 |

- **`edgeRunner` reads the mask, so it's invisible in `fx_still.py`** (its mask is one white
  texel: no edges). Look at it with `render-core --still` on a real pack. The edge distance is
  the share of an 8-tap mask ring that falls outside, d = r·cos(π·share), exact for a straight
  edge. One ring of 8 shows stair steps at wide radii and a per-pixel-rotated ring shows grain,
  hence three fixed rings turned 15° apart for the glow, behind a 4-tap probe that skips the
  region's interior. It declares `"bounds": "region"` (it calls `sample_mask`). Comet position is
  the angle round the centroid, so on a strongly non-convex region comets jump across folds.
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
  other cycle (a grey flood over the wall). A real fix for the cost is computing the path once
  per frame (a stage writing points into a texture, or an engine-side buffer), not per pixel.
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

**Trails & memory** holds the effects that keep a picture between frames (`fn update`,
render-engine.md §2.4 "Memory"); each row gets the app's Clear button.

| Effect | What it does | Audio dial |
|---|---|---|
| `lightTrails` | light over `threshold` leaves a trail that rises and curls, cools gold → ember and breaks into dust | `decay` |
| `echo` | feedback tunnel: bright parts echo outward (`zoom` > 1) or inward, spiralling (`spin`) and drifting in hue, around each region's centroid | `zoom` |
| `reactionDiffusion` | generator: Gray–Scott coral / cells / labyrinth (`pattern`) that feeds on pale stone and starves on slate, glass and sky (`surface_albedo`, `stone`); kicks drop seeds | `kick` |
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

- **`reactionDiffusion` is the steps + scale reference** (`"memory": {"steps": 4, "scale": 0.5}`,
  `load_feedback` on the exact grid, reflecting edges: without them a stripe grew along the
  box and canvas edges). It stores (1 − A, B, |∇B|) because f16 is precise near 0, not near 1.
  Its step is capped at one unit per update for stability, so below 60 fps it grows slower
  (half speed at 30); its `decay` (K15) is split across the descriptor's 4 steps. ≈ 0.57 ms
  for all 7 regions of `fey`.

Still not in the library: Delay RGB, datamosh, slit-scan, temporal denoising (memory makes
them writable now) and the global `post` chain (roadmap §5.16).

## Authoring conventions (follow them for new effects)

Light model, cost table and tested code: skill `shader-craft`
(`wzrd_mcp/skills/shader-craft/`). These are the library's own rules on top.

- **One `image` input, one sampling site.** Every shader defines
  `fn fx_in(uv) -> vec4<f32> { return sample_image(uv); }` and reads the
  clip only through it. A layer's `stages` feed the same call, so every clip
  effect already reads a generator unchanged (`render-engine.md` §2.1).
- **Self-contained WGSL.** Helpers (`tri`, `in_box`, `clamp_box`, `hash3`,
  noise) are duplicated per file until `#import` lands (roadmap §5.5).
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
  everywhere and the clip goes black. `kaleido`, `mirror`, `noiseDisplace`,
  `rgbSplit`, `transform`, `vignette` and `waveWarp` still do that.
- **Marks that carry brightness need a biased edge** so value 0 gives no mark at
  all: a plain `smoothstep(s - aa, s + aa, v)` lights half a pixel at every dot
  centre on black (`dots` in `halftone`, `line_at` in `engrave`).
- **Musical time** is `bars = state.time * state.bpm / 240` (speeds are
  "per bar"); `state.time` follows the leg transport and speed master.
- **A `speed` dial the operator rides is integrated**, never multiplied into time:
  descriptor `"integrate": true` (a phase in seconds) or `{"clock": "bars"}` (a phase
  in bars, `surfaceWarp`), and the shader builds the phase on `i_param(i)`
  (render-engine.md §2.4). `time × speed` jumps by the change × all elapsed time.
  Keep the plain product only where hits must land on the bar grid (`surfaceWarp`'s
  Beat): an integrated phase drifts off it after a ride.
- **Every effect with memory has a `decay` dial** (K15), 0..1: 0 = gone next frame, 1 = never
  fades. Map it the one shared way, retention per second = `decay⁴`
  (`select(pow(d, 4.0 * state.dt), 0.0, d <= 0.0)`), so the fader means the same in every
  effect and at any frame rate. Pinned by `every_library_memory_effect_has_a_decay_dial`.
- **Don't gate light to the wall in an effect.** The operator's `@wall` fader does it
  for every layer after `effect()`; call `wall_weight(uv)` only to move light onto the
  stone.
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
- **Every dial declares `min`/`max`/`default` (+ `step`, `unit`)** — the
  UI's knobs and the MOD ranges read them through `effect.describe`.
  Mode/toggle dials are floats with `step: 1`.
- **Photosensitivity (lying-down audience).** No effect may flash above 3
  large flashes/s at default dials. strobeGate halves its rate until
  `rate × bpm/60 ≤ limit` so it stays on the beat grid, and all its layers
  gate **in phase** — per-region desync (`region_seed`) would multiply the
  flashes the room sees. The cap is 2.5, not 3: `check_flash` counts edges
  in a 1 s window, so a 3 Hz square gate reads 3.5 flashes/s (fail). A
  Python port of the gate through `check_flash` passes at every tempo
  20–400 BPM even at the worst dials (max 3.0/s; defaults max 2.5/s).

## Gates and how to re-run them

**`scripts/fx_video.py`** is the same renderer over a real clip, frame by frame: a
source | effect mp4, a 6-frame sheet, a full-size frame, and lit / floor / boil. Use it for
anything that moves (particles, flicker, boil); stills hide all three. `--show projects/<show>`
(or `--pack`) bakes that show's wall for the surface reads the way the engine does
(`fx_still.Renderer.set_surface`, a numpy port of `surface.rs::bake_bundle` — keep the two
in step), `--depth <png>` a depth map alone; without either every surface read is zero.
An effect with `fn update` runs its memory frame by frame at dt = 1/fps (`--feedback` is a
no-op kept for old command lines).

**`scripts/fx_still.py`** needs no engine, window or screen, so use it while
writing an effect: it composes prelude + shader + main and renders one region
offscreen. `sheet` shows source over result, `preview` writes `preview.jpg`,
`check` prints lit %, black floor (must be 0), frame-to-frame change and noise
sensitivity. A memory effect is warmed up first: the engine's frames at 1/60 s for
`--warmup` seconds (default 2) before the still. Its compiler is newer than the engine's; what proves the engine
accepts every shipped effect is `region_scissor_is_bit_identical_for_every_shipped_effect`
in `compositor.rs`. For GPU cost without a window, a one-layer scenario through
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
effect (edgeGlow was 0.35 before the pass). Recordings in
`test_results/fx_gate_b6/`.

**Why not record the `preview` channel (~15 fps)?** Simulated square-wave
strobes through `check_flash` (2026-10-12): at 15 fps a 7.5 Hz strobe reads
0 flashes/s and 7–8 Hz read ~2 (false pass), while timing jitter adds +0.5 to
honest rates (a legal 3 Hz reads 3.5, false fail). 30 fps tracks 60 fps.
`check_flash` itself is blind to exactly 10 Hz (and multiples) at any fps,
because it compares each frame with the one 100 ms later.
