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
  name, then `check_frames` each and name any that fails. Mid-set this is the
  only route to the wall: the design leg is the operator's cue space.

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

**Growth (`growth_mask`, free).** A looping mask of organic growth over the show's wall
(seeds spreading along the architecture, holding, clearing). As `diffusion_mask` the
style materialises along the growing front and clears with it; black stays black, also
through the HD pass, and the model draws the mask's black shapes as dark silhouettes
(trunks, hills), so the growth edge becomes part of the picture. The dials (`start`,
`grain`, `cycle`, `domain`…) are in the tool's arg docs. What matters across the two
tools:

- **`seconds` = `n_seconds`, a multiple of 4** (4, 8, 12, 16) when there is no
  `control_input`: the endpoint then loops a built-in 4 s black clip and rounds any other
  length up to whole loops (10 s renders 12 s), so the mask restarts mid-clip. Both
  tools warn when it happens.
- **Territories:** TextureFlow maps style images to the mask's greys **dark → light**,
  so `images[0]` is the unclaimed wall (any image; the mask keeps it black) and
  `images[k]` is seed k's territory. Always pass the reply's `mask` as `diffusion_mask`,
  or the unclaimed wall is diffused with style 1.
- **Per region:** `region=` on both calls, and `output_width`/`output_height` = the
  reply's `size`.
- **The show's own growth orders** (`map:growth_show_<n>`; `show_info` names them, e.g.
  "Lines race first") are fill orders the operator picked by eye:
  `growth_mask(order="map:growth_show_<n>", seconds=N)`. Prefer one over a seeded growth
  when the operator asks for "the growth masks" or a named order.
- **Deliberate, not default.** A growth mask is one specific look (black → full wall →
  wipe clear): add one only when the piece is a bloom or reveal. It is for TextureFlow
  renders and shaders, never for keyframe + AI-video animation: that footage carries its
  own motion, and a mask chops it into unrelated shapes.

Light landing on non-reflective areas (sky, voids) is invisible anyway, so a
full-frame TextureFlow render can usually be projected as-is, without
background subtraction.

**Surface maps.** `show_info` lists the show's conditioning maps with a line each
(canvas-sized, white = the feature); pass one as `"map:<id>"`. The ones with a
TextureFlow job (how a live effect reads them: skill `shader-craft`):

| Map | Pass it as |
|---|---|
| `edges_canny`, `lineart_xdog`, `regions_outline`, `depth_contours`, `depth_relief` | `control_input`: edges, line art, region-aware lines, relief without texture, the fine relief (cornices, sills, lettering) as a lit plaster cast |
| `surface_mask`, `surface_pale` | `diffusion_mask`: the wall that returns light, or only its pale stone (for bright content) |
| `regions_color` | `control_input` with `map_shape_input_to_ip_masks` |
| `growth_*` | `growth_mask(order=…)`, which renders it as a mask video |

## For the live engine

- **`region=<region id>`** on every render meant
  for one region (of the show open in the app): its record files it under that region, and the engine
  places it in the region's box. Set `output_width`/`output_height` to the
  region's `source_box` size (from `show_info`; scale it up,
  same aspect, if it's below the tool's minimum) — the engine contain-fits,
  so a matching aspect fills the box.
- Each render also writes the engine-playable clip (DXV) beside the mp4
  (`clip` in the reply, same render id).
- `check_frames(<mp4>)` on every render before it can reach the wall.

## Settings

Ranges, defaults and what each choice looks like are in the tool's own arg docs:
they come from the endpoint, so trust them over anything here or remembered. What
they don't say:

- **Size = the surface.** `output_width`/`output_height` is the only size: pass the
  surface's (or region box's) own pixel size. `density` then sets content scale (more,
  smaller forms), not quality.
- **Length**: without a `control_input` only multiples of 4 s come out exact (see
  Growth); a `control_input` clip sets its own loop length.
- **Xander's taste, from renders he rated:** an empty `prompt`; soft borders
  (`style_softness` at its default); `style_hold` at its default (over always-fading 0
  and an abrupt 0.8); `loop_noise` 0 or 0.5 alike, never 0.75 (cluttered, jittery);
  `mapping_mode="horizontal_stripes_up"` reads well in demos. `flow_noise` and
  `style_paths` are variations to offer once the plain look is approved, never the
  first try or a recipe default.
- **Production renders (Xander's default): 32 fps out, played slower.** Raw
  TextureFlow motion reads too fast on the wall. Render at 32 fps or more
  (`rife_multiplier=4`; raise it to go higher), then slow the playback: either
  the clip's speed in the WZRD UI, or retime the file itself, keeping every
  frame and playing it at 24 fps (0.75× speed, 4/3 as long):
  `ffmpeg -itsscale 1.3333333 -i in.mp4 -map 0:v -map_metadata 0 -movflags use_metadata_tags -r 24 … out_24fps.mp4`
  (the `wzrd` tag keeps the render record), then `make_playable(out_24fps.mp4)`
  and deliver that clip. Quick tests can skip this.
- Keep the returned `seed` (and `request_id`) to reproduce or finish a render.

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
