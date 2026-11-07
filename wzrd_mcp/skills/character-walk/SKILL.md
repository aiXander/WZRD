---
name: character-walk
description: "A character that walks the wall: turn a photo of a person (or a description) into a cartoon walk-cycle sprite sheet, pick a route the wall will show, render it with walk_character so it hides behind nearer parts of the building and climbs edges, and check it on the wall."
metadata:
  kind: workflow
---

# Character walk

A cartoon character wanders the building as if it were really on it: it passes
*behind* nearer parts (a pavilion, a dormer, a bush), steps out of a recessed
doorway, and with `pose="cling"` climbs a wall sideways and walks round an arch.
`walk_character` does the depth work from the show's depth map; your job is a good
sprite sheet and a route the wall can show.

## 1. The sprite sheet (one image, never one image per frame)

One `nano_banana` call draws the whole walk cycle side by side, so the figures
match: separate calls drift (face, colours, proportions) and the character
flickers as it walks.

- **From a photo of a person:** `image_urls=[<photo>]`, and say it: "the person in image_1, as a cartoon character".
- **From a character someone drew or sent** (a doodle, a mascot, a toy, a meme creature): `image_urls=[<it>]` and `{who}` = "the character in image_1, keeping its exact design: the same shapes, colours, face and proportions, only redrawn walking". Their character is the point: keep it recognisable, and only swap colours the wall can't show (black, dark navy) for the nearest bright ones. A four-legged or legless figure works too: say how it moves ("trotting on four legs", "hopping") in place of the stride clause.
- **Always set `aspect_ratio="21:9"`**: with a reference the default is the photo's own aspect, which crams the figures.
- Prompt formula (keep every clause; each one is something the cutter or the wall needs):

> A horizontal sprite sheet of a 4-frame walk cycle of the same cartoon character: {who: the person in image_1 as a cheerful cartoon, or a description}, {outfit in bright saturated colours}. Strict side profile walking to the RIGHT. Four full-body frames side by side, evenly spaced with clear empty black space between them, same size, same height, feet aligned on the same baseline, legs clearly in different stride positions (contact, passing, contact, passing). Flat 2D cartoon illustration, bold clean black outlines, bright saturated colours, the character fully lit and evenly coloured, isolated on a PURE BLACK background (#000000), no ground, no shadow, no text, no other objects.

- **Colours:** black and dark navy clothing send no light: the projector can't draw it, so it vanishes on the wall. Ask for yellow, red, white, light green. A warm prop (a lantern, a torch) reads beautifully.
- **Look at the sheet** (`view_media`) before walking it: four separate figures, none touching, nothing cut off at the edge. If two touch, re-roll; `walk_character(frames=4)` can also cut equal columns, but touching figures usually means a bad sheet.
- 6–8 frames walk smoother but drift more; 4 is the safe default. A single figure works too: it bobs like a cardboard puppet.

## 2. The route

Coordinates are canvas pixels (y down); `show_info` gives the canvas size and each
region's `source_box`. Look at the surface first: `view_media(["asset:surface_lit"])`, and the
depth as `view_media(["map:depth_contours"])` (bands = depth steps; a hard band edge is a step that can hide the character).

- **Walk where the wall returns light.** Pale stone, render, white paint: yes. Dark roof tiles, glass, dark brick: the character nearly disappears (on one château the roof returned 3 % of the light). Check with `view_media(on_wall=True)` if unsure.
- **Make it hide behind something.** That is the whole effect. The character's depth comes from the surface under its feet at the ends of each straight line and holds along the line, so a line that runs *past* a nearer part goes *behind* it: along a wing, behind the central pavilion, out on the other wing; along the ground behind a bush (the hat may peek over: lovely).
- **Feet on a ledge.** Put y on a real line: a string course, a sill, the top of a step, the ground. A character floating mid-wall reads as a sticker.
- **Climbing:** `pose="cling"` + an `outline` stretch (`{"outline": "region_5", "from": [x, y], "to": [x, y], "via": [x, y]}`; `via` picks the way round, e.g. over the top) or an arc (`{"center": [x, y], "radius": r, "start_deg": 180, "end_deg": 0}` = left foot of the arch, over the top, to the right). Use cling for the whole route; on flat ground it stands upright anyway.
- **Coming out of a doorway:** start on the door with `{"x", "y", "scale": 0.7, "speed": 0.35}`, then a point on the step with `scale: 1, speed: 1`, and `fade_in` ≈ 1.5 s: it grows as it walks out toward the audience, framed by the jambs.
- **Height:** about a third to a half of a door's height. Speed 70–95 px/s reads as a walk at 1376×768.
- Start and end off the canvas (or behind something) so it arrives and leaves.

## 3. Render, look, adjust

1. `walk_character(sprite, route, pose=…, height=…)`: free and takes seconds, so iterate.
2. Read `timeline` and `hidden`, then `view_media([video], on_wall=True, at=[…])` at the moments that matter: just before and after each hidden stretch, mid-climb, the turn round a corner.
3. Typical fixes:
   - It vanishes behind flat wall → raise `hide_margin` (0.02), or pin `depth` on a point.
   - It walks *over* something that should hide it → lower `hide_margin` (0.008); look at `map:depth_contours` to see whether the depth map has that step at all.
   - A long dead stretch behind a building → `hidden_rush` (default 3) already speeds it up; raise it.
   - It lies flat at a sharp ground-to-wall corner → add a point a little up the wall so the turn starts earlier.
4. The reply's `clip` is engine-playable: hand it over with `add_to_deck(items=[<clip>], topic="…")` (or `deck=` the one the operator named), where it arrives as a NEW tile, and tell them the deck name. Mid-set, never `upsert_layer` (skill `run-sheet`, "During the show").
