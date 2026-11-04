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

## Engine: shader memory, slots, bakes, surface reads

What the shader-memory plan (surface reads, memory, sim steps, slots, `fn prepare`
bakes; contracts in [render-engine.md](../reference/render-engine.md) §2.4) left open.

- **Awaiting Xander's call: the memory film's pacing.** The 10 s verdict film that
  `upsert_effect` runs for a memory effect takes ≈ 15–18 s of wall time (2.7 s boot).
  `still.rs::sim_frame` sleeps so the film uses ≤ 12 % of the GPU (`SIM_GPU_SHARE`), and an
  Apple GPU kept that idle clocks down, inflating each frame's measured time, so the sleep
  grows too (likely; unverified). 5 s isn't a drop-in: `diagnose` calls a memory `grows`
  when its last 2 s beat every earlier 2 s window by 10 %, and a slow decay is still
  filling at 5 s. Options: (a) keep 10 s, fix the pacing (no throttle when no output is
  live, or pace by the bench's measured cost) — recommended; (b) 5 s with `diagnose`
  judging against the layer's own `decay` time constant.
- **Awaiting Xander's call: two Phase 4 cost targets missed by a hair.** (1) P2 said a
  bake tile is ≤ 2 ms GPU; a serial-loop `prepare` has a ≈ 1.3 ms per-tile floor (one
  pixel's latency) and an idle 60 Hz GPU clocks down, so heavy bakes' tiles read p95
  2–3.7 ms; live's frame-interval p95 is unchanged (bench `prepare-tiles`). (2) The `tick`
  pass reads p50 ≈ 0.05 ms, p95 0.06–0.09 ms against "under 0.05 ms", and costs the frame
  ≈ +0.1 ms per slots layer (half of it a gap at the pass boundary). Batching every
  layer's ticks into one texture is the lever if many slots layers ever matter.
- **SDF slots are never freed** (`surface.rs`, `sdf_slots`). Every distinct shape an engine
  ever requested keeps its atlas slice; past 256, new shapes stay unlanded and
  `region_sdf` reads +1 ("deep inside") with only a log warning (≈ 135 MB at 1376×768).
  Revisit when a long session of merge-group or stage edits gets near it: evict the shapes
  no plan, retiring plan or feed holds, and re-pack (the bakes' `Weak` cache in
  `prepare.rs` is the pattern).
- **Linux: the conditioning watch dies with its folder.** `watch.rs` arms `conditioning/`
  once (`conditioning_watched`); inotify watches an inode, so a deleted and recreated
  folder drops the watch and its Create event is ignored. macOS FSEvents is unaffected and
  nothing deletes the folder today. Fix before the Linux UI: re-arm on the folder's Create
  event, test on Linux.
- **A slots-only effect gets no verdict film** (`upsert_effect` films memory effects
  only); `--still` gives it no `memory_stats`. Add one if a slots effect ever blows up
  unseen.
- **Maybe a `feedback_coord(uv)` accessor:** an automaton finds its own memory texel with
  `layer.layer_box`, an internal uniform field (skill `shader-craft` shows the idiom).
- **Not yet run for real:** an `upsert_effect` of a memory effect through the hub (the
  film path was tested against a fake render-core and `--still` by hand).
- **On a real wall, at the next venue:** `@wall`'s thresholds (tuned on photos);
  `inkBleed`'s grain-following (subtle on photos); `reactionDiffusion`, `orbiters`,
  `stoneCells`.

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
