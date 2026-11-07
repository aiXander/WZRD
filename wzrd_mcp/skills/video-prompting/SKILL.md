---
name: video-prompting
description: "Image→video for projection: which video model to use, start/end keyframe segments, static camera, loop closure, projectability check. Load before any image→video call."
metadata:
  kind: guide
---

# Video prompting for projection

The clip will be background-subtracted against the static surface, so the
only things that may change between frames are the projected content itself and
the light it casts on the structure.

## Video models

<!-- The one place that names video models and says which to use. Adding, swapping
or disabling a video tool: update the default line and the table here; nothing else
in the skills or server instructions names a model. -->

**Default: `pika_h3_image_to_video` (Pika H3 Flex)** for every clip: fast, cheap
and good. **Use `kling_v25_image_to_video` (Kling v2.5 Turbo Pro) only when the
user explicitly asks for the absolute best quality.** Both are enabled.

| | Pika H3 Flex (default) | Kling v2.5 Turbo Pro |
|---|---|---|
| Tool | `pika_h3_image_to_video` | `kling_v25_image_to_video` |
| Price | $0.02/s at 768p ($0.10 per 5 s); 1080p $0.035/s | $0.35 per 5 s, $0.70 per 10 s |
| Duration | any whole second, 3–15 | 5 or 10 |
| Resolution | `768p` default; `480p`; `1080p` / `2k` / `4k` upscaled from 768p | no setting |
| Keyframes | start, start + end, or an end frame alone | start, or start + end |
| Negative prompt | none: the static-camera sentence in the prompt carries it alone | `negative_prompt`: keep blur and distortion, add "camera movement, zoom, pan, overall brightness change, exposure change, building moving" (names the global failure, leaves a flame free to flicker) |
| Own dials | `rewrite` stays off (Pika's prompt rewrite can add camera moves); another `seed` = another take | `cfg_scale` |
| Audio | the mp4 has generated audio; the playable clip keeps it, the engine doesn't play it yet | none |

## Every call

- **Pass keyframes as arguments**: every video tool takes the start frame as
  `image_url` and the end frame as `tail_image_url`. Both, whenever the
  segment goes keyframe → keyframe. Only keyframes that passed `check_keyframes`
  ("Fine as it is") go in: the model keeps their building shift.
- **Static camera, static background.** Say it plainly: "Locked-off static
  camera. The background stays dark and completely unchanged; only the
  character and its light move." Ask for additive, luminous light on the
  foreground and subject.
- **Cast light comes from the keyframes** (skill `image-prompting`): when both
  have it, the model moves the pool of light between them by itself, under the
  sentence above. Let them carry it and keep the prompt on the subject's motion:
  spelling out how the wall brightens added stray light away from the pool.
- **Describe the motion as if no keyframes existed.** Never "transition from
  frame 1 to frame 2"; describe what happens, concretely and in order: who
  moves where, how, at what pace, what lights up as they pass.
- **Route the motion over material that returns light.** Two good keyframes can
  still have a path across a dark roof or foliage, where the subject dims or
  drops out on the real surface. A video model takes no guide image beside the
  keyframes, so route it in words: read the materials from `asset:surface_lit`
  (glass and voids return nothing) and name the path by real features ("glides
  along the pale stone band under the dormers, never over the dark roof"). Send
  it along the pale material, or make the crossing quick.
- **Duration** 5 s unless the user asks otherwise; 10 s for slow, long
  actions.
- **`playable=false` on a segment you will stitch or subtract:** the default also writes
  a playable clip of the unsubtracted video, which lights the whole building.
- **To continue from where a segment really ended:** `extract_frames(video,
  at=["last"])` gives the next start frame; `check_keyframes` it like any
  keyframe.

## Handing it over

The finished clip (subtracted, `check_frames` passed) goes to the operator with
`add_to_deck(items=[<clip>], topic="…")`, or `deck=` the one they named: it
arrives as a NEW tile they preview and fire. A render still running can be
filed by its job id (`wait=false`), but a story clip usually needs stitching and
subtraction first, so file the result. Mid-set, never `upsert_layer` (skill
`run-sheet`, "During the show").

## Loops

A seamless loop is one more segment from the last keyframe back to the first,
then `concat_videos(..., seamless_loop=true)`. Describe that last segment as the
natural continuation that returns the scene to its opening state.

## Is the clip projectable?

`view_media` the clip: everything outside the subject and its pool of light must
match across the contact sheet. Then `subtract_background` against the bare
surface (`asset:surface`, never a start frame that already holds the subject or
its light: that light would cancel out of frame one and ghost afterwards). A clip
whose result lights up the whole frame has camera drift or flicker and must be
regenerated, however good it looks raw.

**Shift check before subtraction.** `check_frames(media=<raw clip>,
surface="asset:surface")` on every raw segment (a region's: `surface=<shape>`)
measures how far the building moved in its first and last frame. Read
`checks.shift` (a segment is no loop, so `loop_seam` and the verdict don't apply).
A shift fail regenerates the segment, from keyframes that passed: a shifted clip
ghosts every edge once subtracted, and re-aligning it frame by frame doesn't help
(fey, 2026-11-07: the model's redraws are local distortions, not a global shift).
Check each segment rather than only the joined video, whose first and last frames
are just the loop's opening keyframe.
