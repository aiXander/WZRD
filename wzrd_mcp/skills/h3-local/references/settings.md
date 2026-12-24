# H3 local: the graph, the dials, the faults

Evidence: about 60 renders on 23-24 Dec 2026, mostly one seed per setting, judged on sampled frames and rough measures.
Contents: how a loop is built · dials through `set` · faults · the box.

## How a loop is built

- H3 makes picture and sound together; the song is locked in as the sound, so the picture is made to fit it.
- Each transition is one 124-frame window (5 s, 24 fps). The next starts from the last 22 frames of the one before: 5
  locked, the rest redrawn with rising freedom (16 % to 90 %). The keyframe sits at the end of that overlap, so it is
  mostly redrawn: 11-21 dB against the source image, joins invisible.
- The last window is longer and ends on a copy of the opening. Four images = 442 frames = 18.4 s; eight = 35 s. GPU
  memory stays flat with length; system RAM is the limit, because the whole video is decoded at once.
- Window lengths are 5 + 17k frames: 56 (fast, blurrier cuts), 73, 90, 124.
- Three things follow the music: the locked song itself (weakly), Audio-CFG (each step also predicted with the song
  reversed, the difference amplified 2.5x; about 40 % of the render time), and the beat LoRA. The last two act on the
  first 6 of 8 steps only.
- Turbo LoRA: 8 steps. The graph comes from github.com/Kentskooking/ComfyUI-MiniMaxH3-Experiment (pinned at e5d518a).

## Dials through `set`

| Want | `set` |
|---|---|
| Closer to the keyframes | `"233.image_count.reanchor_junction": true`, `"343:217.ramp_end_denoise": 0.4` (untested for pauses at the joins) |
| Hold the images' style harder | `"371.strength": 0.5` (default 0.26; 0.6 held Koru linework better) |
| Best detail, twice the time | `"343:364.value": true` (20 steps, no turbo) |
| No audio guidance, ~40 % faster | `"398.audio_cfg": 1.0` |

## Faults

| Seen | Cause and fix |
|---|---|
| Brown cast, walls never black | a noise preset that starts below 1.0. `h3.py` uses the right one; keep it |
| Fake letters | lettering in the map: `map_erase` |
| `rejected` in `status` | a missing input or a wrong field: the error names the node. The queue carries on |
| `runner: OFF` with jobs left | ComfyUI would not start, or the box rebooted: `h3.py start` |
| `Saving image outside the output folder` | ComfyUI refuses symlinked output folders |
| Render far slower than the table | another program holds the GPU: `nvidia-smi` on the box. Stop only what you started |

## The box

ComfyUI v0.50.0 runs in tmux `comfy` (127.0.0.1:8188; alias `comfy`), the queue in tmux `h3-lab`, files in
`~/SSD2TB/h3-lab`. The disk is nearly full (about 20 GB free on 24 Dec): check `df -h ~/SSD2TB` before a big batch.
Nightshift and photo captioning use the same GPU: one at a time.
