---
name: drawing-sheets
description: "Drawings people made on the show's printed sheets (the wall's outline on paper): square a phone photo onto the canvas with rectify_drawing, then put the drawing on the building where it was drawn: lit as drawn, moving, as a walking character or as a video. Also printing the sheets."
metadata:
  kind: workflow
---

# Drawing sheets

A **sheet** is an A4 page with the projector's light box on it: a thick frame
that *is* the show's canvas, the building's contours inside, a solid black
square at each corner. Whatever someone draws inside the frame can go on the wall
at the same spot, so their monster sits on the roof they drew it on.

## Square the photo first

`rectify_drawing(photo)` matches the photo to the printed page and undoes the phone's
angle, light, shadows, rotation and the paper's curl. Its three outputs
are canvas-sized, so they need no placing or fitting:

| Output | What it is | Use it for |
|---|---|---|
| `light` | the strokes as projector light on black; dark ink turned white, colours kept, faint pencil brought up and thin lines a touch thicker | the wall, as it is |
| `strokes` | only what was drawn (RGBA, printed lines removed), in the ink's own colours | cutting out a figure; knowing where they drew |
| `drawing` | the whole sheet squared, paper flattened to white, printed lines kept | the reference image for `nano_banana` |

- A refusal means the printed page wasn't found in the photo (another picture, or far too little of the sheet). Use the photo as an ordinary picture instead.
- `warnings` with a low `fit` (a folded or mostly hidden sheet): strokes may sit a few pixels off. That's fine for light, but not for a hard edge.
- On a crowd night, the Conductor has already squared every photo when the gig has `drawings: true`. The `DRAWINGS` line in your first message names the files, so don't call the tool again.

## Put it on the wall

Their drawing is the subject: the person must recognise their own strokes, at the
place and size they drew them. Black ink sends no light, which is why `light` turns
it white. Never TextureFlow: it takes only colours from a picture.

**Look first:** `view_media([<light>, <drawing>])`. Name each thing drawn and its box
as fractions of the canvas (`left, top, right, bottom`, 0 to 1, y from the top).

Take the first form that gives the drawing the life it asks for. Forms 1 and 2 put
the person's own strokes on the wall; 3 and 4 have a model redraw them, so they need
a reason.

| Form | The wall shows | Cost | For |
|---|---|---|---|
| 1. Lit as drawn | their strokes | $0, seconds | a pattern, a scribble, a scene with nothing that should move |
| 2. Their figures move | their strokes | $0, seconds | anything that hops, rocks, walks, drives, floats or flies a short way |
| 3. Walking character | a redrawn figure | one image | one figure that must go far, hide behind the building or climb it |
| 4. Keyframe, then video | a redrawn scene | an image + a video, minutes | an action no moving box can show (it transforms, breathes fire, grows) |

### 1. Lit as drawn

`light` is the layer's clip at the canvas, over the whole wall:

```json
{"select": {"all": true, "merge": true}, "effect": "noiseDisplace",
 "params": {"image": {"clip": "<light>", "placement": "canvas", "fit": "original"},
            "amount": 0.004, "scale": 18, "speed": 1.2}}
```

`noiseDisplace` at these values makes the lines wobble as if still being drawn;
`videoClip` shows them dead still. For sparks rising off the lines, add a second
layer with `"effect": "fireflies"`, the same `image` and `"base": 0`. Other clip
effects redraw the strokes: `aura` turns them into blobs and `rays` into beams.

### 2. Their own figures move

This shader shows `light` with up to two boxes of it moving, cut out of the picture
and put back each frame, so what moves is the person's own drawing. Author it as an
effect (`upsert_effect`; inline in the layer on a crowd night), body and inputs
exactly as written:

```wgsl
fn wob(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(sin(p.x * 1.7 + p.y * 2.9) + sin(p.x * 3.1 - p.y * 1.3 + 2.0),
                     sin(p.x * 2.3 - p.y * 1.9 + 4.0) + sin(p.x * 1.1 + p.y * 3.7 + 1.0)) * 0.5;
}
fn ink(uv: vec2<f32>) -> vec4<f32> {
    let tick = floor(state.time * 7.0);
    let o = wob(uv * 40.0 + vec2<f32>(tick * 13.7, tick * 7.3)) * f_param(21u) * 0.001;
    return sample_image(clamp(uv + o, vec2<f32>(0.0), vec2<f32>(1.0)));
}
fn in_box(p: vec2<f32>, k: u32) -> bool {
    return p.x >= f_param(k) && p.y >= f_param(k + 1u) && p.x <= f_param(k + 2u) && p.y <= f_param(k + 3u);
}
fn figure(uv: vec2<f32>, k: u32) -> vec4<f32> {
    if (f_param(k + 2u) - f_param(k) < 0.005) { return vec4<f32>(0.0); }
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let ph = state.time * f_param(20u) + f32(k) * 0.37;
    let leg = fract(state.time * f_param(20u) * 0.125);
    let there = 1.0 - abs(leg * 2.0 - 1.0);
    let walk = f_param(k + 6u);
    let foot = vec2<f32>((f_param(k) + f_param(k + 2u)) * 0.5, f_param(k + 3u));
    let moved = vec2<f32>(walk * there, -f_param(k + 7u) * there - f_param(k + 4u) * abs(sin(ph * 3.14159)));
    let a = radians(f_param(k + 5u)) * sin(ph * 3.14159);
    var q = (uv - foot - moved) * vec2<f32>(aspect, 1.0);
    q = vec2<f32>(q.x * cos(a) + q.y * sin(a), -q.x * sin(a) + q.y * cos(a));
    if (abs(walk) > 0.0 && leg > 0.5) { q.x = -q.x; }
    let src = foot + q / vec2<f32>(aspect, 1.0);
    if (!in_box(src, k)) { return vec4<f32>(0.0); }
    return ink(src);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    var c = vec4<f32>(0.0);
    if (!in_box(uv, 0u) && !in_box(uv, 8u) && !in_box(uv, 16u)) { c = ink(uv); }
    c = max(c, max(figure(uv, 0u), figure(uv, 8u)));
    return c * (mask * f_param(22u));
}
```

```json
[{"name": "image", "type": "image"},
 {"name": "a_left", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "a_top", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "a_right", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "a_bottom", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "a_hop", "type": "float", "default": 0.02, "min": 0, "max": 0.2},
 {"name": "a_rock", "type": "float", "default": 6, "min": 0, "max": 30},
 {"name": "a_walk", "type": "float", "default": 0, "min": -1, "max": 1},
 {"name": "a_rise", "type": "float", "default": 0, "min": -1, "max": 1},
 {"name": "b_left", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "b_top", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "b_right", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "b_bottom", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "b_hop", "type": "float", "default": 0.02, "min": 0, "max": 0.2},
 {"name": "b_rock", "type": "float", "default": 6, "min": 0, "max": 30},
 {"name": "b_walk", "type": "float", "default": 0, "min": -1, "max": 1},
 {"name": "b_rise", "type": "float", "default": 0, "min": -1, "max": 1},
 {"name": "hide_left", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "hide_top", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "hide_right", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "hide_bottom", "type": "float", "default": 0, "min": 0, "max": 1},
 {"name": "rate", "type": "float", "default": 1.2, "min": 0, "max": 4},
 {"name": "boil", "type": "float", "default": 1, "min": 0, "max": 6},
 {"name": "gain", "type": "float", "default": 1, "min": 0, "max": 2}]
```

The layer selects and binds as in form 1 (`"image": {"clip": "<light>", "placement":
"canvas", "fit": "original"}`), plus the dials you set:

- **`a_left, a_top, a_right, a_bottom`** (and `b_…`): the box of one figure, from your
  look. Make it a little too big rather than too small: a box that cuts through the
  figure leaves the cut-off part behind. Keep it clear of the next figure's strokes.
  A box left at 0 is off, and with both off this is form 1 with living lines.
- **`hop`**: bounce height, as a share of the canvas height. **`rock`**: tilt left and
  right about the feet, in degrees. Both follow `rate` (bounces per second).
- **`walk`**: how far it travels sideways, as a share of the canvas width (+ is
  right), there and back every 8 / `rate` seconds, mirrored on the way back so it
  faces where it goes. Send it first toward the side it faces. **`rise`**: the same
  upward (negative is down), for what floats, flies or jumps off something.
- **`hide_…`**: a box of the drawing left dark.
- **`boil`**: how much every line wobbles. **`gain`**: 2 for faint pencil.

What reads as alive: a creature or person `hop` 0.02, `rock` 6, `walk` 0.1 to 0.3
along the line it stands on; a sun, flower, heart or star `rock` 8, `hop` 0.01, no
walk; a car, boat or train `hop` 0, `rock` 0, `walk` 0.3; a balloon, bird, rocket or
ghost `rise` 0.15 to 0.4, `hop` 0. A third figure and the rest of the drawing stay
where they are, lines wobbling.

### 3. A character that walks

For one figure that should cross the building, pass behind part of it or climb it
(`character-walk`). The sprite sheet's reference is `light`: only their strokes, on
black, already in colours the wall can show. Say which figure ("the round green
monster at the top left of image_1, keeping its exact design"). Keep form 1 or 2 on
the wall under the walker: the sheet is a redraw, and their own drawing is what
they recognise.

### 4. Brought to life by video

Make a keyframe on the surface as `image-prompting` teaches: the show's surface is
`image_1`, the `drawing` is `image_2`. Ask for "the drawing from image_2 painted in
light onto the building in image_1: every shape exactly where it is drawn on the
sheet, the same lines and colours, drawn by the same hand". The drawing already sits
on the canvas grid, so its shapes land on the right part of the building. Then
animate it as any keyframe (`projection-story`, `video-prompting`). This clip
replaces forms 1 and 2: both at once shows the drawing twice.

### What the wall won't show

- **Strokes where the show has no region** (often trees and sky at the canvas edges)
  get no light, and the preview shows them missing. A figure drawn there can still be
  seen if its `walk` or `rise` carries it onto the wall.
- **Thin lines on dark material** (a tiled roof) come out faint. Leave them where
  they were drawn.
- The sheet's printed lines are the building's own edges, so a stroke that follows
  them lights the real edge.

## Printing sheets for a show

`uv run python -m wzrd.sheets make <show dir> --name "het Pannenhuis" [--sign TEXT]`
writes the variants, as PNG and PDF, into `<show>/print/` beside `sheets.json`
(the page layout `rectify_drawing` reads). It needs the show's conditioning
maps. `--sign` replaces a shop sign that segmented into broken letters with a
clean board. Print on A4 landscape at any scale. Delete the variants you don't
print, so their lines aren't matched.
