---
name: video-prompting
description: "Writing image→video (kling) prompts: start/end keyframe segments, static camera, loop closure, projectability check. Load before any image→video call."
metadata:
  kind: guide
---

# Video prompting for projection

The clip will be background-subtracted against the static surface, so the
only things that may change between frames are the projected content itself and
the light it casts on the structure.

## Every call

- **Pass keyframes as arguments**: start frame as `image_url`, end frame as
  `tail_image_url` (Kling v3: `start_image_url` / `end_image_url`). Both,
  whenever the segment goes keyframe → keyframe.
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
  drops out on the real surface. Send it along the pale material, or make the
  crossing quick.
- **Duration** `"5"` unless the user asks otherwise; 10 s for slow, long
  actions.
- **`playable=false` on a segment you will stitch or subtract:** the default also writes
  a playable clip of the unsubtracted video, which lights the whole building.
- **To continue from where a segment really ended:** `extract_frames(video,
  at=["last"])` gives the next start frame.
- Keep `negative_prompt` covering blur and distortion, and add "camera
  movement, zoom, pan, overall brightness change, exposure change, building
  moving". That names the global failure while leaving a flame free to flicker
  and its light free to move.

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
