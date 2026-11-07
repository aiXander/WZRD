---
name: preprocess-custom-requests
description: "Videos people send in (any size, aspect, codec) → DXV clips fitted to the open show's canvas, filed in its generated/custom-requests folder and its custom-requests deck. Use when the operator hands over outside footage to play: 'convert these for the show', 'add this request'."
metadata:
  kind: workflow
---

# Preprocess custom requests

Footage made elsewhere (a phone video, a festival loop, someone's render at
4K 120 fps) becomes a clip the engine plays without waste: never bigger
than the show's canvas, cropped when it is nearly the right shape, whole
when it isn't, waiting in one deck for the operator to fire.

Nothing here is paid. You deliver; the operator previews and plays.

## 1. The show and the files

`show_info`: the show open in the app, its canvas (e.g. `1376x768`) and its
folder. With no show open, stop and ask the operator to open one: the canvas
decides every size below.

The files are the paths the operator gave (a folder means the videos in it).
Each lands as `<show folder>/generated/custom-requests/<name>.mov`, `<name>`
a short snake_case version of the file name (drop resolution, codec and
encoder tags: `Deep Minds 3 - Triptych - 2276x1280 - x264_rf18.mp4` →
`deep_minds_3_triptych.mov`). A name already in that folder gets `_2`, unless
it is the same request again (then replace it).

## 2. Convert

One `make_playable` per file:

```
make_playable(video=<source>, canvas_fit="auto", out=<show>/generated/custom-requests/<name>.mov, wait=false)
```

- `canvas_fit="auto"` decides the frame: aspect within 10% of the canvas →
  centre-crop to the canvas aspect and scale down to the canvas; further off
  (portrait phone video on a landscape wall, an ultra-wide) → the whole
  picture, scaled down to fit inside the canvas. Never upscaled; fps capped at 60.
- Force `"crop"` or `"contain"` only when the operator says so ("crop it",
  "keep the whole frame").
- `wait=false`: a long clip takes minutes; you get a job id at once.
- The source stays where it was; the clip in the show folder is what plays.

DXV is big: about 0.45 MB per frame at a 1376x768 canvas, so ~27 MB a second
at 60 fps (a 4-minute clip is ~6 GB). Tell the operator the size when a clip
passes 2 GB.

## 3. File into the deck

```
add_to_deck(items=[<job ids>], deck="custom-requests", row=<row>)
```

`<row>`: the row the deck's earlier requests sit on (the `layer:<id>` key
holding them in the show's `decks.json`), so every request lines up in one
row. Only for an empty deck use `"_canvas"`: when several layers light the
full frame it picks one of them, not necessarily the operator's. Job ids
are filed as they finish (tiles show "converting" until then), appended
after what is already there. `jobs(<id>)` shows progress and the filing.

## 4. Look, then report

When a job is done, `view_media` the clip at a few moments (`at=[…]`,
start, middle, end): a crop that cut off a face or a title is worth one
line to the operator ("re-run with contain?"). Report per file: name, mode
(crop / contain), size, fps, length, GB. A `contain` clip shows the whole
picture inside the canvas with dark edges; the tile's Fit → Fill in the
clip settings zooms it to cover the wall instead.
