---
name: image-prompting
description: "Writing nano_banana prompts: keyframes on a fixed surface, reference images, the anti-slop formula, mask and segmentation-map templates. Load before any nano_banana call."
metadata:
  kind: guide
---

# Image prompting for projection (nano_banana)

The model draws one static frame. It knows only what this call gives it: the
references and the prompt. Its output will be *projected on top of the real
surface*, so every unintended change to the background becomes visible light.

## Surface reading

Every brief names real features, so read the wall once per show. `show_info`
returns `surface_reading`. When it is empty, `view_media` the `surface_lit` and
`surface` assets and write it, in 1500 characters at most: what the structure is;
its materials ranked by how much light they return; its named features, with
position, what projects, what is recessed and which way faces point; the edges and
corners where light stops; the best places to stage something. Show it to the
operator once, then `save_surface_reading`. Use its names in every prompt.

## Keyframes on a surface

- **Every keyframe starts from the surface: `asset:surface` is `image_1`, every
  call.** A good earlier keyframe goes in only as an extra reference (`image_2`
  onward) for the look or the subject's shape, and the prompt says so: "copy the
  background from image_1; take only the tower's shape and colours from image_2".
  An edit of a keyframe inherits its building offset and adds its own: on the fey
  lighthouse (2026-11-07) three chained edits drifted 4.05 → 5.54 → 11.74 px
  against a 2 px limit, the video model kept the offset, and after subtraction
  every stone edge ghosted. Nothing repairs that later, since the redraw is local
  distortion, not a global shift. "This frame, polished" works the same way:
  regenerate from the surface with that frame as `image_2`. A frame you did edit
  directly goes through `check_keyframes` before anything uses it.
- **Background lock, stated explicitly.** Say that the background from image_1
  must be copied unaltered, at exactly image_1's aspect ratio and framing, and
  that only the subject/scene elements are added on top. Allowed, deliberate
  background changes are lighting events: light the subject casts on the wall, a
  window lights up, a door opens, a pattern is projected onto a wall area.
- **Name references by label and role**, never by the character's identity:
  "the character in image_2", "the texture in image_3". Let the reference
  carry the look; extra descriptive words bias the output away from it.
- **Scale and pose.** Characters render too big by default: state the size
  relative to a surface feature ("about as tall as the doorway"). Ask for a new
  pose or action that fits the moment, never the reference's pose.
- **Use the surface.** Anchor action to its features: emerging from a window,
  walking along a ledge, roots spreading through cracks. Invent doors/windows
  only where they make sense structurally. Flat, low-detail areas take
  projected textures well.
- **Put the subject on material that returns light.** The audience sees your
  light multiplied by the material under it: pale stone and plaster return most
  of it, brick and wood less, slate roofs and dark foliage very little, glass,
  sky and voids nothing. The body, face and main action sit on the palest
  material; thin extremities may cross darker areas, and a dark material can
  still carry big, simple shapes, losing fine detail. Judge by what lies behind
  the whole silhouette, not where the feet are: a character on a ledge can have
  its body in front of the dark roof above it. **Read the materials from the
  photos you already have**: `asset:surface_lit` shows what each material is,
  `asset:surface` the same wall dark. Name the spot by real features in the prompt
  ("on the pale stone of the central bay, clear of the dark roof"). The prompt's
  named placement is what steers the model. Two things a photo hides:
  - **Glass and water** can look bright in a daylight photo (reflected sky) yet
    return no projector light. Treat every window pane as a void.
  - **Coloured material** looks mid-bright, but returns mostly its own colour, so
    cold light on red brick dies.

  `map:surface_reflectance` is the same lit photo turned into one brightness per
  spot. Open it only when materials are hard to tell apart in the photo. Never
  pass it as a reference image: on the fey chateau (2026-11-04) it moved no
  subject, and it shifted the background's overall brightness, which subtraction
  keeps as a faint wash of light over the stone.
  **The surface photo (`asset:surface`) is the only reference a surface keyframe needs.** Say the
  rest in plain words, by the real features ("along the arch's outer edge", "up the
  left pilaster"); don't pass conditioning maps (`map:edges_canny`, `map:depth_contours`…)
  or `asset:surface_lit` as extra references. They add nothing the photo doesn't show,
  the model traces them loosely, a second picture of the wall invites it to redraw the
  wall, and the lit photo leaks daylight into the result.
  **A keyframe hides a misplacement:** the model paints the subject
  equally bright on any material and background subtraction keeps it that way,
  so a character on a slate roof looks perfect until it is on the wall.
  `check_keyframes` runs the wall model and shows it. When a subject lands badly,
  rename the spot in the prompt and regenerate.
- **Off-canvas = gone.** A character leaving the frame disappears in reality.
- **Bright, luminous subjects.** Projection is additive light on a dark
  surface: favour glowing, high-luminance subjects; dark subjects emit no light
  and vanish. A subject that gives off light usually lights the wall too: see
  "Cast light" below.
- **One frame, no relations.** Comparative wording ("now she is closer than
  before") only works if the earlier keyframe is passed as a reference; then
  name it ("continue from image_3: …"). Otherwise describe the frame absolutely.
- **Placement**: spell out left/right/top/bottom explicitly; the model
  sometimes mirrors.

## Cast light: the subject lights the structure

A torch, flame, lantern, glowing creature or lit window that also lights the
real wall around it stops looking like a sticker and starts looking like it is
there. It works because of the pipeline: subtraction keeps whatever differs from
the surface, so the keyframe's lit stone survives with its joints and relief in
it, lands back on that same relief, and the real wall seems lit from the source.

**Use it by default for anything that gives off light.** Leave it out when the
look is flat or graphic (stencils, logos, text, line art), when the piece wants
a clean subject on black, or when several sources would fill the wall and lose
the dark that makes each one read. Say which you chose when you propose a look.

The image and video models light a structure well on their own, so keep the brief
short: one or two plain sentences, physical rather than vague. Name the source and
its colour, say it casts natural shadows, and say how far the light reaches. For
example: "The torch lights the pale stone around it and casts natural shadows behind
the character and the protruding elements of the facade; the rest of the building
stays as dark as in image_1." "Light spill onto the surrounding surface" is too
vague and gives a flat round disc.

Two traps to always cover:

- **Holder**: a figure carrying the source is "brightly lit by the flame, never a
  dark silhouette". "The flame is the only light" turns the holder black, and black
  sends no light.
- **Reach** tends to run long: name a short one, in a real feature ("within a
  shutter-height") when it matters.

Add to the terminal block: `no overall brightening or darkening of the image, no
haze or fog, no flat circular halo.`

Rays are a look to ask for by name ("rays fan out across the wall as distinct
shafts, cut off by the features they meet"). Keep them on the wall: a beam in open
air crosses the roof or sky, where nothing returns it.

Aim the pool as you aim the subject: place the source so its light lands on pale
material, since the pool obeys the same multiply as the subject.

Subtraction's `mode` changes this light: `mask` (default) is brighter and paler
near the source, with stronger relief; `additive` is dimmer and keeps the light's
colour, so a torch stays orange. Compare both on the wall when colour matters.
Either way subtraction sends the cast light partly softened and held under the
subject (`separation`, 0-1, default 0.5): the pool can't wash the subject out.
`separation=0` sends it exactly as painted, 1 fully diffuse.

## Check keyframes

`check_keyframes(keyframes=[…])` after each batch: up to 6, free, one call. It
returns each keyframe on the simulated wall with its numbers, and `do` says what to
do about it, so there is nothing else to run. A region's keyframes add
`background=<shape>, region=<id>`. The wall dims the subject, so `view_media` the
keyframe when a pose or likeness matters.

**The shift check is a gate.** A keyframe becomes a video start or end frame only
once `check_keyframes` says "Fine as it is" (`shift_px` under `limit_px`). A
"Regenerate" keyframe is regenerated from `asset:surface`, never patched by
editing it.

Follow `do`, and also regenerate when the wall shows:

- a pool that is a round disc ignoring the structure;
- something lit far from the source (a distant window or dormer);
- a body that dims or vanishes.

## The prompt formula (anti-slop)

Write a dense narrative paragraph, never a request ("Please generate…"):

1. The physical scene: background lock + reference roles.
2. Subject, action, pose, size, placement, then its light: the "Cast light" brief,
   or say the subject is self-contained.
3. Style grounding — one choice per slot from `references/anti-slop.md`
   (lens + film stock + lighting for photographic; an 8-layer style stack
   for illustrated). Generic quality words ("4k, masterpiece, hyper-realistic,
   ArtStation, glowing, highly detailed") pull toward generic AI gloss.
4. **End with the terminal constraint block** for the chosen mode:
   - Photographic: `ACTIVELY AVOID THESE: No high dynamic range (HDR), no perfect symmetry, no center-weighted composition, no over-smoothed skin, no plastic textures, no vivid artificial saturation, no studio backdrops, and no artificial depth of field blur.`
   - Illustration: `ACTIVELY AVOID THESE: No digital airbrushing, no glowing neon borders, no 3D rendering, no smooth mathematical gradients, no symmetrical perfection, no generic digital illustration aesthetic.`
   - Add the projection line to either: `No changes to the background from image_1 beyond the described lighting events; same framing and aspect ratio.`

Load `references/anti-slop.md` for the lens / film / lighting / art-movement /
medium lists.

## Templates

Segmentation maps are made in the app's Show setup, which keeps the saved
segmentation templates; the templates below are for your own calls.

**Mask non-reflective areas** (surface prep): `image_urls=[surface]`, prompt:
"Keep the surface in image_1 exactly as it is, pixel for pixel, and replace
every area that cannot reflect projector light — sky, open space behind the
structure, glass, distant background — with pure black (#000000). Same framing
and aspect ratio as image_1. ACTIVELY AVOID THESE: no relighting, no texture
changes, no soft gradients at the mask edge."

**Color segmentation map** (region animation), adapt the bracketed parts:
"Generate a segmentation image converting the [target surface description] in
image_1 into N regions of different solid colors for segmentation mapping. Each
region is a flat, uniform, highly saturated color with no gradients or texture —
pure segmentation zones. Everything that is not part of the segmented surface is
pure black. Colors are as distinct from one another as possible, a bold
color-coded map. The output has exactly the same aspect ratio and framing as
image_1 so it overlays it perfectly. ACTIVELY AVOID THESE: No gradients, no
blending between colors, no soft transitions, no texture on the regions or
background, no artistic effects."

## Settings

`resolution="1K"` for exploration, `"2K"` for finals or small detail.
Leave `aspect_ratio` at its default: with the surface as image_1 it keeps the canvas (a region's `shape`: its box).
`thinking_level="minimal"` is fine for masks and simple edits.
