---
name: live-engine
description: "Changing what the realtime engine renders, on the design leg: read the scene, put clips and effects on regions, write WGSL, label/group regions. Use when the operator asks to change the visuals before doors, or to see something on the design now."
metadata:
  kind: workflow
---

# Live engine authoring

The realtime engine (render-core) plays a pack: **regions**, masks with semantic
ids (made by the operator in the app's Show setup), and a scene of **layers** — selector →
effect → params. You edit the **design leg**; the operator previews it and
promotes design → live by hand. The wall is theirs alone (unless they hand you
a night with the AGENT switch: skill `vj-night`): fires, TAKE, the
mixer, masters, knob overrides, tempo and saving to disk (the ADOPT button).
You work in cue mode only; offer, never assume. The read shows the wall's
mixer (`[MUTED; opacity=0.4]`) and masters so you can explain what the
audience sees: a dim wall under a low brightness master is their choice,
not a layer to brighten.
Mid-set the design is their cue space (your layer changes their PREVIEW and rides
their next TAKE): deliver into a deck instead (skill `run-sheet`, "During the
show") unless they ask for a design edit.
Needs the engine running locally (Tauri shell or headless render-core with
`--ws-addr 127.0.0.1:9123`); with the app closed only the library reads
(`find=`, `scope=["effects"]`) and `upsert_effect` work.

## The loop

1. **Orient**: `get_scene_context()` with no args at the start (and again
   if that read was compacted away) — it reflects the operator's UI edits
   instantly. It lists regions (ids, labels, groups), layers, the show's
   clips, driver values, recent changes and the current `rev`, plus the
   full spec of the effects the design plays now. On later commands make
   the call its last line gives (`since_rev=<rev>`): only what changed.
   **The effect library is searched, never listed** (it keeps growing):
   `get_scene_context(find="fire smoke ember")` returns the shaders matching
   any of the words, best first, each with its brief and every dial (range,
   choices, default), which is enough to pick one and set it. It matches ids,
   the operator's names, briefs, descriptions and picker sections, as plain
   substrings: give it several words for the look, or a section name
   ("Clip FX"). `scope=["effects"]` lists every id by section when words find
   nothing. `ids=[…]` adds an effect's paragraph, audio dial and dial
   details; `depth="full"` with ids adds its WGSL, only for rewriting or
   forking a shader.
2. **Name the surface** if regions are unlabeled: `set_labels` / `set_groups`
   so the operator's words ("the trunk", "the canopy") resolve to ids.
3. **Edit one thing at a time**: `upsert_layer(id, layer)` /
   `remove_layer(id)`; to only turn dials ("slower", "warmer", "on the
   kick") `set_params(layer, {dial: value})`, which keeps the rest of the
   layer (null resets a dial, `"<stage id>.<dial>"` reaches a stage). Writes
   take the operator's words: their name for a layer (`set_params`,
   `remove_layer`), a region's label in `select`. A CAS
   rejection means the design moved — re-read and call again.
4. **Read the verdict** in every write reply: probe band + a thumbnail of the
   design composite. Green, yellow and orange all load: they're the cost cue
   the operator sees for that effect. Red = refused, too heavy even alone:
   simplify. To look (no probe ran, or to see motion):
   `view_media(["layer:<id>"], at=[…])`, `"design"` for the whole composite,
   `on_wall=True` for what the audience sees.
5. Report what changed in one or two lines and invite the operator to
   promote when it looks right.

## Layers

```json
{"select": {"group": "canopy"}, "effect": "flash",
 "params": {"envelope": {"driver": "audio.onset", "band": "low", "decay": 0.15},
            "color": "#ffd27a"}}
```

- Only regions get light: each layer is cut by its regions' masks, so a subject
  crossing an unmapped part of the building disappears there. Light adds:
  overlapping layers sum, and a wall lit everywhere is a grey wash.
- Selector: exactly one of `region` | `group` | `all: true`; optional
  `pick: {"mode": "random_each", "rate": {"driver": "clock.bars", "n": 4}}`
  plays one member at a time (`random_static` = one pick at load, no rate).
- Drivers: `clock.bars(n)`, `clock.beats(n)`, `clock.phase(rate)`,
  `clock.time`, `audio.band(low|mid|high)`, `audio.onset(band, decay)`,
  `audio.feature(addr, index, decay)` (any other OSC address the audio server sends),
  `ui.slider(name, default)`, `clip.energy(target, feature)`; or a constant.
  Tempo is the scene's static `transport.bpm`; musical energy comes through
  `audio.*`.
- `{"driver": "clip.energy", "target": "region_1", "feature": "level"}` makes a
  dial follow another row's clip: `level` is its brightness normalized to that
  clip's peak, `warmth` how red it is (1 = embers, 0 = gold or white). `target`
  is a region id or `group:<id>`. It reads that layer's real playhead, so it
  can't drift; 0 with no clip on the target (and for the first seconds, while a
  new clip's curve is scanned). Use this to tie a shader to footage, never a
  second copy of the clip in an `image` input.
- Built-in effects: `tint`, `hueCycle`, `flash`, `wobble`, `videoClip`; plus
  the shared library (`find=`, step 1).
- `"range": [from, to]` on any driver sweeps the param between the two as
  the driver goes 0 → 1: `{"driver": "audio.onset", "band": "low",
  "decay": 0.2, "range": [0.3, 1.5]}`.
- `"shape"` on the periodic clocks (`clock.bars` / `clock.beats` /
  `clock.phase`) sets the waveform over one cycle: `pingpong` (up and back,
  no jump) or `sine` (same, eased — the smoothest) for smooth textures;
  `saw` (ramp up then jump — the default when omitted), `ramp_down`,
  `square`, `random` (glides to a new random value each cycle; optional
  `"seed"`). Prefer `pingpong`/`sine` unless the operator wants a hard reset
  each cycle: `{"driver": "clock.bars", "n": 4, "shape": "sine",
  "range": [0.2, 1.0]}`. Not valid on audio/slider drivers — invert those
  by swapping the `range` ends.

## Clips on regions

A rendered clip plays through an effect input of type `image`. The
`layers` read lists the project's clips as ready-to-paste paths, each
with the region it was made for — match the operator's words ("the clip
for the left fabric") to that region.

```json
{"select": {"region": "fabric_left"}, "effect": "videoClip",
 "params": {"image": {"clip": "/Users/x/WZRD/media/inbox/texture_flow_20261024-2114.mov",
                      "placement": "region", "rate": 1.0},
            "gain": 1.0}}
```

- `clip`: a HAP or DXV `.mov` (or a `.png`/`.jpg` still) — an absolute path (library
  clips, as `get_scene_context` lists them) or relative to the project folder. Only `.mov` plays as video — an mp4 needs `make_playable` first.
- `beats`: for a clip made to a beat, how many beats one pass lasts. It then follows the
  operator's tapped tempo, easing onto the beat, and `rate` only gives the direction.
- `placement`: `"region"` (default) fits the clip into each selected
  region's box — the box the region's clips were rendered for; `"canvas"`
  fits it to the whole frame and the region's mask cuts it out. Both
  contain-fit, never stretch.
- `rate`: playback speed, negative plays backwards; the operator's speed
  master bends it too. `loop: "bounce"` hides a restart on a texture.
- One layer over a group (`{"group": "fabrics"}`) plays the same clip in
  every member's own box. Several regions as one surface (one clip across
  them): a group + `merge: true` (`{"group": "fabrics", "merge": true}`). A story
  across the whole surface: `{"all": true, "merge": true}`, `"placement": "canvas"`.
- A clip that can't open is a `WARNING:` line in the reply, not a failure:
  read it, fix the path, call again.
- To swap a region's clip, upsert the same layer id with the new path —
  the operator's clip grid does the same on click.

**Clip effects**: any effect with an `image` input plays a clip *through*
it, so the clip responds to the music. They sit in the operator's picker
sections (Clip FX, Stylize footage, Style lock…): `find="<section>"` returns a
section's effects, each with a one-line brief and its dials. The restyling ones make generic footage look
made by taking information out: start a flat clip on `filmGrade` or
`gradientMap`, a busy or flickering one on `acuarela` or `toonCel`. Which dial
takes an `audio.*` driver is each effect's `audio` line (`ids=[…]`). Every show
opens one shared library, `~/WZRD/effects`, so an effect you author with
`upsert_effect` appears in all of them; give it a `brief` so other agents and
the operator's picker can say what it is. Same layer shape,
`"effect": "kaleido"`, plus only the dials you change.

## Generators: shaders that make their own picture

Every shader is one of two things, and you choose by what it declares; there is
no other field to set:

| It… | Declare | The operator finds it |
|---|---|---|
| changes incoming pixels (kaleido, a colour grade) | `{"name": "image", "type": "image"}`, read with `sample_image(uv)` | **Effects** tab; dark until a clip plays through it |
| makes its picture from nothing (fire, plasma, a pattern) | no clip input | **Generators** tab, played from a deck slot like a clip |

If the operator's words leave it open, ask what it should do with a clip playing
under it: reshape the clip means effect; replace it means generator. A generator
that calls `sample_image` reads transparent, so it can't quietly become an effect.
`"default": "surface"` is the one in-between: it reads the wall's own photo, needs
no clip, and counts as a generator (library `surfaceWarp`).

**Id and display name.** A shader's id (`upsert_effect`'s `name`, its folder) never
changes, and everything links to it. The operator can give it a display name in the
app and will use that: "make the burning flame slower". Every read shows both,
`phoenixFire "Burning flame"`, and `find=` and `ids=` take either, so find the shader by what they said and write through
the id with `update=True`. A new shader needs its own id: a taken one is refused, so
choose something specific (`ember_rain`, not `fire`). Never create a new shader to change
a name; renaming is the operator's, in the app.

A generator in a deck is a slot `{"path": "generator:<id>", "generator": "<effect>",
"params": {...}}`, its layer `gen_<id>`, one per row with the clips (several of one
generator at different dials are variations: `add_to_deck` takes `{"effect", "params"}`). A new one lands
in the New section of the Generators tab, so tell the operator it's there, and
leave it out of `upsert_layer` unless they asked to see it now.

To run a generator through a clip effect, give the effect's layer `"stages":
[{"id": "src", "effect": "<generator>", "params": {...}}]`: the effect reads it as its
image. A stage renders once, unmasked, over the layer's whole box, so `region_seed()`
is the same for every member, and "each" and "random" apply to the effect only. It costs
the generator's frame time on top of the effect's.

## Writing a WGSL effect

`upsert_effect(name, wgsl, descriptor, update=False)` (`update=True` for every write after the first) — the body implements
`fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32>` returning premultiplied,
additive RGBA (black = no light). Available: `state.time`, `beats` (played so far), `bar_phase`, `beat_phase`,
`bpm`, `resolution` (a `vec4`: width and height in `.xy`), `audio_low|mid|high`, `onset_low|mid|high` (audio already scaled
by the operator's audio master),
`f_param(N)` (32 floats) / `c_param(N)` (4 colors) in descriptor input order,
`i_param(N)` (∫ dial · dt for a float declaring `"integrate": true`: a phase that
survives a ridden speed dial; skill `shader-craft`),
`sample_mask(uv)`, `sample_image(uv)` (the clip of an `image` input, premultiplied, transparent outside its placement box), and per-region identity `region_seed()`, `region_index()`,
`region_count()`, `region_centroid()` (a `vec2`, canvas uv), `region_bbox()` (a `vec4`:
min.xy, max.xy, canvas uv) — add `region_seed()` to a phase to desync copies across regions. Descriptor:
`{"inputs": [{"name": "rate", "type": "float", "default": 1.0, "min": 0, "max": 8}, {"name": "tint", "type": "color", "default": "#ffffff"}]}`;
add `{"name": "image", "type": "image"}` for a clip effect (`"default": "surface"` reads the wall's own photo with no clip, and `sample_image_alt(uv)` its darkened version when `image_alt_bound()`: library `surfaceWarp`), and follow the
library's conventions: read the clip through one `fx_in(uv)` helper (`#import clip`), return
colour × the `mask` argument × a `gain` dial, and black stays black (no light). Designing one
is skill `shader-craft`. The engine clips each pass to its region's
mask box, so light outside the region is cut; an effect that must glow past it
declares `"bounds": "canvas"` in the descriptor (calling `sample_mask` also
makes it full-canvas, and slower).

`upsert_effect` validates first (line-mapped errors, nothing written). The
probe and its thumbnail run only when a design layer uses the effect; off the
draft (always, mid-set), `view_media(["effect:<id>"], at=[…])` shows it move, at its
default dials or at `params={…}`, hearing every band at its peak or the `audio={…}` you pass.

A memory effect (one that defines `fn update(uv)`) is judged by a short film, not a
frame: the reply adds frames at 1, 3 and 10 s of that layer's memory and one line
`memory: …`. **steady** is the goal. **grows** (still brightening at 10 s): decay too
close to 1, or update adds light faster than it fades. **dies** (all dark by 10 s):
nothing passes into update, or decay is near 0. **blew up**: the memory hit its clamp (a
factor above 1 in update) or update made NaN/Inf (division by zero, sqrt/log/pow of a
negative). Fix and upsert again; off the draft, `view_media(["effect:<id>"])` gives the
same diagnosis. How to write one: `load_skill("shader-craft", "references/state.md")`.
