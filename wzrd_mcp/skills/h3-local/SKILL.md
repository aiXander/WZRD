---
name: h3-local
description: "MiniMax H3 (and Krea 2) on Xander's own GPU box: free keyframes that follow the show's edge maps, music-driven morphs, seamless loops or short stories with generated sound between keyframes, upscaling. Load for building-locked generative scenes, beat-reactive video, or a large batch of free stills. Needs a shell."
metadata:
  kind: workflow
---

# H3 on the local GPU

One RTX 3090 (`ssh rednax-beast`) renders for free. Everything goes through one command from the repo root,
`uv run scripts/h3_local/h3.py` (run it bare for the job fields): `queue JOBS.json` → `status` → `pull DEST projects/<show> PREFIX`.
It renders one job at a time, survives a closed laptop, and `ssh` failing means the box is off: say so.

**Licence:** H3's open weights exclude the EU, but MiniMax approved the Pannenhuis show (Xander, 2026-12-24). For any other
public use, ask him first. `nano_banana`, Krea and the hosted `pika_h3_image_to_video` run under other terms.

## Judge on the wall, always

`pull` writes each output twice: the light as sent, and `wall/<id>`, WZRD's additive light model of the real surface.
**Look at and show Xander the `wall/` version; he curates from those.** Anything made elsewhere gets the same view
(`simulate_projection`, or `uv run python -m wzrd.wall_model`). It treats the picture as pure light, so it is right for
work on black. An edit of the photo itself (`nano_banana` on the surface) is subtracted first: `check_keyframes`.

- **Put the picture on what returns light.** Read `asset:surface_lit`: pale render glows; glass, dark tiles and foliage
  swallow it. A frame that fills only the windows looks great raw and nearly vanishes on the wall.
- **Black is nothing sent.** A bright field over the whole wall just looks like a floodlit house; contrast is the show.

## Keyframes (type `keyframe`)

H3 renders one second from text while a ControlNet holds the show's edge map on every frame; the middle frame is the
still. It never sees the photo, so all material and colour come from the prompt.

| Map (in `projects/<show>/conditioning/`) | Gives |
|---|---|
| `edges_canny` + `map_grow: 3` | the whole building, exactly: beams, tiles, steps. Prompts slide towards "a picture of a house" |
| `regions_outline` + `map_grow: 3` | clean shapes filled with material on black: the most projection-like |

- **Erase lettering from the map** (`map_erase`), or H3 writes gibberish there. Pannenhuis sign, in map pixels:
  `[645,396,980,440]`.
- **Name the material and the light, not the building.** "Glowing lava filling every shape, molten seams along the
  borders, pure black background" beat "a villa made of lava". Naming a house gives an illustrated house.
- Strength 1.0 for stills. Say where the light goes ("on the walls, windows dark").
- Restyling the photo with Krea (image-to-image) lost the roof and windows at every strength: Krea is for free ideas,
  textures and style references. For edits that must keep the photo, `nano_banana` (paid).
- **Krea over an exact flat sketch does stay on the building** (job fields `image`, `denoise`): draw the shapes on black in
  code from the region masks, then 0.4 for thin lines and dots, 0.5 for flat shapes. From 0.6 parts drift off their place, and
  above 0.7 it makes its own picture. The design has to be in the sketch: the prompt changes the material only a little.

## Morphs and loops (types `clip`, `loop`)

Images fix what is seen at each junction, prompts say how one becomes the next, the song sets how hard it moves.

- **Prompts are verbs, one per transition:** "the iridescent threads race up the walls, thicken into roots and wrap the
  beams". The images already carry the scene. A loop's last prompt returns to image 1.
- **Hold on the building** (`map`, `strength`, `end` = the share of steps it acts). A fixed map holds the shape for the
  whole clip without freezing it. Without one, the house turns into other houses between keyframes.

  | Map, `strength` / `end` | Outline matched | Motion |
  |---|---|---|
  | none | 61 % (chance level) | 32 |
  | canny 0.4 / 0.7 | 78 % | 17: Xander's favourite look, "maybe slightly too loose" |
  | canny 0.7 / 0.7 | 86 % | 18: the default |
  | canny 1.0 / 1.0 | 89 % | 12: tightest |
  | outline 0.7 / 0.7 | 87 % | 9: calmest |

  All with `map_grow: 3`; one seed, one transition: a ranking, not a law. Sweep 0.4-0.7 on a new surface.
- **No `song`** = a silent film, about 40 % faster, where nothing follows a beat (the motion LoRA holds at `base`).
- **Beat:** bass onsets and loudness drive the motion LoRA's strength per 4 frames, from `base` to `peak`. Kicks land,
  hi-hats don't. `song_start` picks the passage (loops run 18 s, so choose the drop). Harder hits: `peak` 3.5; calmer between: `base` 0.3; clear kicks: `feature: onset_bass`.
- **Anime people:** the default motion LoRA turns "creature", "head" or "figure" into cartoon characters. Avoid those
  words, or use `motion: animatediff` (crisper, further from the images, less beat; a `story` takes it too, with `motion_lora`).
- Keyframes come back loose (composition and palette yes, fine lines no), which is why joins don't show. Closer:
  `references/settings.md`.

## Stories with their own sound (type `story`)

2-5 keyframes, a prompt and `seconds` per transition, 6-28 s, `loop` or not; no song, so H3 invents the sound from `sound` (concrete scene
sounds, one line for the whole film; name something audible for every stretch, a "tense silence" can become seconds of dead sound).
Keyframes are edits of one drawing, all seen frontally: unlike ones or another camera angle become a hard cut. Open every prompt with
"The whole drawing, seen front-on, never moves or grows:": without it the camera zoomed in on small figures and snapped back. A loop's last window can
snap into the opening picture; check it. With a pure black first keyframe and 6.5 s
windows, 7 of 12 long films dropped to black at a join; six with a 5.5-6 s second window didn't (cause not settled). Leave the motion LoRA off (at 0.35 it helped one film and broke another) and `map` out for
characters drawn on black: it draws the house through them. Best scored: colour breaking out of white lines over the whole surface.

## Cost and size

| Job | Time |
|---|---|
| keyframe 1344x768 | 1 min |
| clip 5 s, 800x448 | 3 min |
| loop 18 s (4 images), 800x448 | 11 min |
| story 13-26 s, 1024x576 | 9-17 min |
| loop 18 s, 1344x768 | 53 min, and it fills the box's 32 GB RAM |

Draft at 800x448, let Xander pick, then upscale the picks (`seedvr2` to 1920x1088, or `relayvsr`; not yet compared). **A bigger re-render is a different video** (the noise
changes with the size), so size is never a way to sharpen something he liked. Nothing above 1920x1088 (his rule).

## Working with Xander

Stills are cheap and set everything after them: make many, sheet the `wall/` views, let him choose and group them into
scenes, and only then animate. Show results as they land; don't wait for a batch to end. Song files must be on this Mac:
his own AI tracks are in `~/Documents/GitHub/AI_Audio`.

`references/settings.md`: every other dial with what it did, how the graph works, faults and their causes.
