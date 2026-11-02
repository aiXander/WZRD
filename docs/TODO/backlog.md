# Backlog — small, low-priority work

Loose items with no plan of their own. None blocks the gig
([gig-2026-11-live-video.md](gig-2026-11-live-video.md)) or the post-gig
toolbox ([vj-toolbox.md](vj-toolbox.md)); pick one up when it's in your way.
Promote an item into a real plan if it grows past a few hours.

## Setup

- **Own `FAL_KEY`.** Not in `.env` or the shell (checked 2026-10-10), so the
  `kling_v25_image_to_video` tool and `scripts/fal_shootout.py` can't run. The
  key Eden lent us is gone; Xander creates one on fal.ai → `.env`
  (`.env.example` lists it).

## MCP server (`wzrd_mcp/`)

- **Image draft tier.** Muse Image (`meta/muse-image/edit` on FAL, ~$0.01/img,
  #7 on the Artificial Analysis edit board) as a cheap draft next to
  `nano_banana` — a separate tool or a `quality` arg on the main one. Current
  model choices: [reference/hosted-models.md](../reference/hosted-models.md).
- **Revive the cloud MCP deploy (only if wanted).** `modal_app.py` is parked:
  in a container the project folder is ephemeral scratch. Reviving it needs a
  durable sink — a Modal Volume mounted as `WZRD_PROJECTS_ROOT`, or
  `file_io.upload` against a self-owned bucket. Its secret is
  `WZRD_MODAL_SECRET` (default `wzrd-secrets`).

## Clips

- **Non-macOS smoothing backend.** `wzrd/interpolate.py` only has Apple's interpolator
  ([mcp-server.md](../reference/mcp-server.md)); the app hides Smooth elsewhere.
  `rife-ncnn-vulkan` v4.6 (~36 MB binary + model, no Python) is the candidate. M2,
  4×, excl. HAP: ~11 frames/s at 1080p vs Apple's ~30; SSIM against real dropped
  TextureFlow frames 0.858 vs Apple 0.876. It segfaulted on a folder of symlinked
  inputs. Add it behind `available()` / `smooth_clip()`.
- **High-fps clips at full speed.** Bench, 1080p grain clips smoothed to 120 fps at
  60 Hz, 1×: 3 streams clean (3 stale of 2,700), 4 → 96 stale of 3,600, 5 → 1,165 of
  4,500, 7 → 1,444–4,207 of 12,600, decoding well past the ideal count. At ¼×, 7
  streams match the originals at 1× (0 stale). Bare scripts only so far: add a perf
  scenario, and look at why `prefetch_step` over-decodes once the decoder falls behind.
- **Compact BC1 clip format (idea, awaiting Xander's go).** HAP is BC1 + Snappy per
  frame. Sizes vs HAP on the same blocks: 45 TextureFlow clips across 28 folders (120
  frames each, mostly DXV sources re-encoded the way import does): Zstd-3 per frame
  mean 0.75, with colours/indices compressed separately **0.67** (p10–p90 0.61–0.75);
  XOR against the previous frame adds nothing on these (~1.0). On 4× smoothed clips
  XOR + Zstd-3 with a keyframe every 8 gives 0.31 / 0.51 (1928×1072 / 1104×680), so
  pick per clip. Same GPU upload, portable; plays only in WZRD. Not tested in `video.rs`.

## Engine (`render-core/`)

- **Native DXV playback (post-gig).** Xander's existing library (`~/Visuals`,
  ≈ 199 GB) is almost all Resolume **DXV** (`DXD3`); the engine plays HAP only
  (gig plan D2), so the Studio plan converts a DXV clip to HAP beside it on
  "make playable". DXV3 is DXT1/DXT5 under Resolume's own compression;
  ffmpeg's `dxv.c` (~1,200 lines) is the reference to port, and after
  decompression it reuses HAP's BC upload path. Reverses D2 deliberately. Measured: 0.85
  of HAP's size, same ffmpeg decode speed; of 584 TextureFlow-named clips, 567 are DXV.
