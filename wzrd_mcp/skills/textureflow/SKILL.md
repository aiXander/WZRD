---
name: textureflow
description: "Abstract, ambient or looping motion from style images (VJ loops, surface-hugging textures, region fills, logos), and the style recipe library. Load before any texture_flow call."
metadata:
  kind: guide
---

# TextureFlow

TextureFlow turns 1-6 style images into a smooth, morphing animation. Style
images steer textures, colors and content but never appear verbatim. It tells
no story and takes no keyframes — for characters and narrative use skill
`projection-story`. Reach for it for ambient motion, VJ loops, abstract fills,
logos.

**It is a vibe machine, not a copier.** A picture someone wants to *see* (an
artwork, a drawing, a photo of a person, pet or character) passed as a style
image comes back as its colours and textures only: the figure, the faces and
the composition are gone, and whoever sent it won't recognise it. Keep such a
picture with `nano_banana` (as a reference, skill `image-prompting`) and a
video model, or walk a figure (skill `character-walk`). A logo's *shape*
survives only as `control_input` (Setups), never as a style image.

## Choosing style images

The style images are the look, so pick them deliberately: never just whatever
is at hand, and never more because more is available.

- **Combine only images that visually fit together**: a shared palette, a
  related material or mood. Images that clash come back as chaos, not
  variety, and the more different images in one render, the more chaotic it
  gets. A few well-matched images usually beat many loose ones.
- Every extra image earns its place: a colour or texture the set lacks, from
  the same visual world.

## Working with the Studio (the operator's selection and history)

The operator browses, scores and labels renders in the app's Studio room.

- **"These styles" / "these clips" / "put them there"** → `studio_selection()`:
  its `styles` are the style images to pass as `images=`, `items` the
  selected renders, `target` the folder renders land in by default.
- **Batches run in the background:** `wait=false` on every render of a
  batch returns a job id at once; keep talking, poll `jobs()` until done,
  then `check_frames` + `view_media` the outputs. A render that's clearly
  wrong mid-way (wrong region, wrong styles): tell the operator — they
  cancel it with the ✕ on its job tile.
- Scoring, labelling, moving, renaming and deleting are the operator's, in Studio.
- **Hand a batch over as you start it:** `add_to_deck(items=[<job ids>],
  topic="…")` (or `deck=` the one the operator named) files each render into
  that deck as a NEW tile when its job finishes; tell the operator the deck
  name, then `check_frames` each and name any that fails. Mid-set never
  `upsert_layer` (skill `run-sheet`, "During the show").

## Style recipes (the look library)

A recipe is a saved look: style images + settings that rendered well,
shared across projects (`library/recipes/`). Start from one rather than from
loose images whenever a recipe fits.

- `list_recipes()` → name, when to use it, the look in a few words.
  `list_recipes(name=…)` → the full recipe; `view_media` its `preview`.
- `texture_flow(recipe=<name>, …)` renders with the recipe's images and
  settings as defaults; every argument you pass wins. A recipe renders at
  the size it was saved with, so always add what belongs to the target:
  `output_width`/`output_height` (its size),
  `region`, and `control_input`/`diffusion_mask` where a setup below asks
  for them. Recipes saved from a quick test carry its settings (no upscale, few
  steps) — for finals pass `use_upscale`/`upscale_esrgan`/`n_steps` explicitly.
- `save_recipe(name, from_clip=<clip>, when_to_use=…)` when the operator
  loves a render — on their word; it lands in every project's library.

## Setups

| Goal | Settings |
|---|---|
| Free abstract loop | `images` only. Often beautiful out of the box. |
| Texture that hugs the surface's shapes | `control_input` = the dark surface (non-reflective areas black), `use_controlnet1=true`, `preprocessor1="Scribble_XDoG_Preprocessor"`, `controlnet_strength1` (subtle vs strong: the tool's arg docs). For a steadier texture with the shape showing through more, add some `loop_noise` (Settings) |
| "AI-skin" the surface itself | `control_input` = surface, `denoise` 0.7-0.9 (keeps its layout and darkness, restyles it) |
| Fill one region's shape, black elsewhere in its box | `diffusion_mask` = its `mask` from `show_info(region=<id>)`, `output_width`/`output_height` = its box, **no** `control_input` (with one, its pixels show through the black mask area) |
| Whole frame morphs A → B → A | `mapping_mode="crossfade"`, 2+ images: no regions, each style fills the frame in turn and the loop fades back to the first. `style_hold` = how long each stays pure before fading |
| Each region changes material over the loop | `style_paths` (e.g. `"1>2, 3>4, 5"`: three regions; the first cycles style 1 → 2 → 1, the second 3 → 4 → 3, the third holds 5), with a band `mapping_mode` or `map_shape_input_to_ip_masks`. A creative extra, not a default: add it once a plain render of the same images looks right |
| Styles scattered as drifting blobs | `mapping_mode="flow_noise"`: organic blobs of every style wander over the whole frame instead of bands. A very different, hit-or-miss look: render a few seeds, offer it as a variation |
| Animated logo | logo as `control_input`, `use_controlnet1=true`, Canny or Scribble |
| Motion-driven | a simple motion clip/GIF as `control_input` |
| Animated QR code | QR as `control_input`, `preprocessor1="none"` (luminance mode) |
| Follow a dancer's pose | person clip as `control_input`, `preprocessor1="OpenposePreprocessor"` |
| **A style blooms across the wall** | `growth_mask(output="mask", seconds=N)` → `diffusion_mask=<video>`, `n_seconds=N`, **no** `control_input`. Details below |
| **Styles conquer the wall** | `growth_mask(output="territories", seeds=k)` → `control_input=<video>`, `diffusion_mask=<reply's mask>`, `map_shape_input_to_ip_masks=true`, k + 1 `images` |

**Growth (`growth_mask`, free).** It renders organic growth over the show's wall (seeds
spreading along the architecture, holding, clearing) as a looping mask at TextureFlow's
own 8 fps. As `diffusion_mask` the style materialises along the growing front and clears
with it; black stays black, also through the HD pass. The model draws the mask's black
shapes as dark silhouettes (trunks, hills), so the growth edge becomes part of the
picture. Rules:
- `seconds` = `n_seconds`, `fps` 8: TextureFlow resamples every input to 8 fps and loops
  the mask to the clip, so any other length jumps mid-growth.
- **A multiple of 4 s** (4, 8, 12, 16) with no `control_input`: the endpoint then loops a
  built-in 4 s black clip and rounds the length up to whole loops (10 s renders 12 s, 9 s
  11.25 s), and the mask restarts mid-clip. `growth_mask` and `texture_flow` warn when it
  happens. Both cycles (`wipe`,
  `pingpong`) start and end empty, so the clip loops without a seam.
- Keep `grain` coarse (2-6): detail finer than about 1/100 of the frame width vanishes in
  TextureFlow's latent grid.
- **Territories:** one grey per seed, rising in seed order, unclaimed wall black.
  TextureFlow maps style images to colour clusters **dark → light**, so `images[0]` is the
  unclaimed wall (any image; the mask keeps it black) and `images[k]` is seed k's territory.
  Always pass the reply's `mask` as `diffusion_mask`, or the unclaimed wall is diffused
  with style 1. At most 5 seeds.
- `start`: `pale` (the palest stone: where light reads), `deepest`, `bottom` (a climb),
  `spread`, `random`, or exact `[u, v]` seeds. `domain="map:surface_pale"` blooms only on
  stone. Same look again: pass the reply's `seed` back.
- **Per region:** `region=<id>` (or `group:<id>`) cuts the mask to that target's box; render
  with `region=` and `output_width`/`output_height` = the reply's `size`.
- `output="front"` (only the growing edge, as a `control_input`) is experimental.
- **The show's own growth orders:** some shows carry curated fill orders the operator
  picked by eye (`map:growth_show_<n>`; `show_info` lists them by name, e.g. "Lines race
  first"). `growth_mask(order="map:growth_show_<n>", seconds=N)` renders one as the mask
  instead of solving seeds (seeds/start/texture/follow are then ignored; mask or front
  only). Prefer them over a seeded growth when the operator asks for "the growth masks" or
  a named order, or the bloom should follow this building the way they already approved.
- **Deliberate, not default.** A growth mask is one specific look (black → full wall →
  wipe clear). Most TextureFlow renders need none: add one only when the piece is a bloom
  or reveal. Growth masks are for TextureFlow renders and shaders only, **never** for
  keyframe + AI-video animation (`nano_banana` → `kling_*` / `pika_*`): that footage
  carries its own motion, and a mask chops it into unrelated shapes.

Light landing on non-reflective areas (sky, voids) is invisible anyway, so a
full-frame TextureFlow render can usually be projected as-is, without
background subtraction.

**Surface maps.** Show setup leaves canvas-sized pictures of the wall's shape in
the show's `conditioning/` folder (`show_info` lists them with a line each; pass
one as `"map:<id>"`). White = the feature. Which one suits a piece is your call
(skill `shader-craft` has how a live effect reads each):

| Map | For a generator (`"map:<id>"`) |
|---|---|
| `edges_canny` | TextureFlow `control_input` (canny) |
| `edges_direction` | a look at where lines run |
| `lineart_xdog` | `control_input` (line art); a Nano Banana reference |
| `surface_soft` | shape without texture |
| `surface_mask` | `diffusion_mask` |
| `surface_reflectance` | placing content where it reads (`image-prompting`) |
| `surface_pale` | `diffusion_mask` for bright content |
| `regions_color` | `map_shape_input_to_ip_masks` |
| `regions_outline` | `control_input` for region-aware lines |
| `regions_distance` | a centre-weighted mask |
| `depth_normals` | shape-aware lighting reference |
| `depth_contours` | `control_input` with relief, no texture |
| `growth_regions` | `growth_mask` builds the matching mask videos |
| `growth_wall` | a bright-first picture; `growth_mask` for videos |
| `growth_rise` | a bright-at-the-bottom picture; `growth_mask` for videos |
| `growth_show_<n>` | its name says the order; `growth_mask` for videos |

## For the live engine

- **`region=<region id>`** on every render meant
  for one region (of the show open in the app): its record files it under that region, and the engine
  places it in the region's box. Set `output_width`/`output_height` to the
  region's `source_box` size (from `show_info`; scale it up,
  same aspect, if it's below the tool's minimum) — the engine contain-fits,
  so a matching aspect fills the box.
- Each render also writes the engine-playable clip (DXV) beside the mp4
  (`clip` in the reply, same render id).
- `check_frames(<mp4>)` on every render before it can reach the wall; a
  `flash` fail is dropped only when the piece is meant to be smooth or
  ambient (glitchy, strobing content can ignore the flash check).

## Settings

Ranges, defaults and what each choice looks like are in the tool's own arg
docs — they come from the endpoint, so trust them over anything here or
remembered.

- **Size = the surface.** `output_width`/`output_height` is the only size:
  pass the surface's (or region box's) own pixel size. Any aspect looks as
  good as 16:9 and the video comes out at exactly that size.
- **`density` = content scale, not quality.** With `use_upscale` (finals) it
  sets the pixel count of the generating pass, and forms are drawn at a fixed
  pixel size: more density = more, smaller forms (leaves, faces, repeats);
  less = a few big bold ones. Low for flat colour-region layouts and bold
  graphics, higher for intricate detail or a busy scribble input (values per
  look: the tool's docs). Render time grows with it.
- **Without `use_upscale` the output size itself is generated** (half per side
  with `upscale_esrgan`): a big output then means many tiny forms, a slow
  render, or a refusal. Only pair it with a small output size.
- **Length**: ~3 s per style image (`n_seconds`). Without a `control_input` only multiples of 4 s come out exact (see Growth); a `control_input` clip sets its own loop length.
- **Guidance**: `nag_scale` (NAG). Lower = softer, waxier; raising it past the default barely changes anything.
- **`prompt`: leave it empty.** Prompts are hit or miss and pull hard on top of
  the style images; Xander usually prefers an empty prompt. Only with a
  specific reason: a few material/mood words ("molten glass",
  "bioluminescent", "dark background"), never scenes or people — and render
  the same seed with an empty prompt; keep the prompt only if it clearly wins.
- **Style regions**: `mapping_mode` is the pattern that moves the styles
  (`horizontal_stripes_up` reads well in demos; `crossfade` = whole frame,
  see Setups). `style_softness` = width of the blended band between regions
  (fraction of the short side; 0 = hard cut-out borders). Soft borders are
  Xander's pick — keep the default unless the look wants hard edges.
  `style_blend`: `tokens` = borders read as a faded transition from one
  material into the next; `attention` = the classic double-exposure overlap.
- **Beyond one style per region:**
  - `mapping_mode="flow_noise"` spreads every style's texture all over the
    frame as drifting blobs. Xander: cool, but hit or miss — a variation to
    offer, never the first try or a recipe default. The seed shapes the blobs,
    so try several.
  - `style_paths` gives each region a sequence of styles instead of one (see
    Setups). Very creative, but busy: a second-round option once the plain
    look is approved, never a default. It needs at least as many `images` as
    the highest style number; `crossfade` ignores it.
  - `style_hold` only matters with `crossfade` or `style_paths`: how long each
    style stays pure before fading into the next. Keep the default (Xander
    rated it over always-fading 0 and an abrupt 0.8); lower = more
    in-between blends, higher = longer pure stretches and quicker fades.
- **`ip_adapter_weight_type`**: how the style images' pull splits between
  layout and colour/texture (`style transfer` = their colours and textures,
  less layout; `composition` = only their layout). `linear` is the classic
  look; anything else is a different look — compare at the same seed.
- **Motion**: `motion_scale` sets how much moves.
- **`loop_noise`**: an aesthetic dial, not a quality one. 0 = the classic
  lively morph; higher = a more static texture where the `control_input`'s
  shape stays put and shows through more (you can lower `controlnet_strength1`),
  denser and harder in contrast. Xander rated 0.5 as good as 0; 0.75 he
  disliked (cluttered, jittery). Changes the composition like a new seed.
- **`auto_levels`**: leave it at full stretch for the wall (deep blacks, no
  grey veil); lower only for a deliberately hazy, washed look.
- **`rife_multiplier`**: output fps = 8 × it. Higher = smoother when the
  engine slows the clip down, a bit slower and bigger.
- **Production renders (Xander's default): 32 fps out, played slower.** Raw
  TextureFlow motion reads too fast on the wall. Render at 32 fps or more
  (`rife_multiplier=4`; raise it to go higher), then slow the playback: either
  the clip's speed in the WZRD UI, or retime the file itself, keeping every
  frame and playing it at 24 fps (0.75× speed, 4/3 as long):
  `ffmpeg -itsscale 1.3333333 -i in.mp4 -map 0:v -map_metadata 0 -movflags use_metadata_tags -r 24 … out_24fps.mp4`
  (the `wzrd` tag keeps the render record), then `make_playable(out_24fps.mp4)`
  and deliver that clip. Quick tests can skip this.
- **Model**: `base_model` — juggernaut for realistic surfaces, darkSushiMix for
  soft creative looks, protogen for flat-color graphics.
- `denoise < 1` without a `control_input` renders near-black — always pair them.
- Keep the returned `seed` (and `request_id`) to reproduce or finish a render.
- **Backend**: `backend="local"` renders on Xander's desktop GPU ($0, slower,
  same args/outputs) only when he asks for it and the desktop is on; default
  is Modal. A local call that fails (desktop off) is never retried on Modal.

## Iterating: tests, then finals

**Draft → pick → finish:**

1. Draft several seeds with the **final's** args (output size, density,
   upscales on, steps, style settings) plus `draft=true`, `wait=false` each.
   A draft IS the final's first pass (same composition), at about half a
   full render's time; its video comes out at the small first-pass size.
2. `check_frames` + `view_media` them; pick (or let the operator pick in
   Studio: a draft's record has an **Upscale** button that finishes it).
3. Finish each pick: `texture_flow(finish_from=<its request_id>)` — no
   images or other inputs. Only the finish args (upscale settings, output
   size at the same aspect, `auto_levels`, `output_codec`, `rife_multiplier`)
   may be set; anything that shapes the first pass (incl. `density`) must
   stay. A full render can be re-finished the same way.
4. Drafts expire 24 h after rendering and live only on the backend that
   rendered them (WZRD sends the finish there, from the draft's render
   record). Expired → re-render with the same args and seed.

**Quick style tests** (no draft) = `use_upscale=false` AND
`upscale_esrgan=false`, a small output size at the target aspect, low
`n_steps` (~30 s warm). Their composition differs from the final's (another
size = another content scale), so they judge styles and settings, not a
seed.

## Before a live session

A cold Modal GPU adds ~1 min to the first render; after a redeploy the first
renders take 2-3 min extra. A draft render before doors primes it.
