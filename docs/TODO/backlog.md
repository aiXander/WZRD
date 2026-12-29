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

- **Agent ears (agreed direction, Xander builds it later, not now).** An agent hears
  the set only as one frame of `drivers`/`audio` telemetry, so "riff on what's
  playing" or "something for the build" has nothing to go on. Shape: a read such as
  `listen(bars=8)` that sums up energy per band, kick density and rising/falling, plus
  section markers ("drop in 16 bars") sent over OSC by the AI music studio
  (`~/Documents/GitHub/AI_Audio`, the show's audio half). Read-only, cue-mode like
  every agent tool (render-engine.md "Two seats").
- **Split the live-engine skill (future, not needed yet).** About 900 of its ~2,100
  words are shader authoring ("Generators", "Writing a WGSL effect"), loaded for a
  plain dial turn and largely restating `upsert_effect`'s docstring; they would move
  into `shader-craft`. Xander 2026-11-23: not yet; revisit when the skill load hurts.
- **Layer lines: only non-default dials (declined for now, 2026-11-23).** The orient
  read prints every dial of a layer and the effect spec repeats each default. Xander:
  not yet; don't re-propose unless read size becomes a real problem.
- **Image draft tier.** Muse Image (`meta/muse-image/edit` on FAL, ~$0.01/img,
  #7 on the Artificial Analysis edit board) as a cheap draft next to
  `nano_banana` — a separate tool or a `quality` arg on the main one. Current
  model choices: [reference/hosted-models.md](../reference/hosted-models.md).
- **Mask-locked surface edits in `nano_banana` (Xander 2026-12-09: future).** Nano
  Banana 3 takes a hard mask: `image_1` annotated `reference_type: "base_image"`
  plus a binary PNG annotated `"mask"`, where only white may change (Google's image
  generation docs, "hard mask"). Today "leave the surface untouched" is a prompt
  request, and it leaks: on 2026-12-09 the fey duck edit (record
  `r_01M6MCTJF1RGWNH3X9EX5SXHBX`) lifted the darkened surface's sky and roof from
  mean brightness 19 to 33-51 on both models, run to run, and Nano Banana 3 still
  lifted them to 34 when told to keep image_1's exposure. On a dark show that
  stray brightness is light thrown on the building. Shape: an optional `mask` arg
  (a path, or built from the `region` / `group:` box the output is for), sent with
  the annotations; then the alignment and outside-mask-change check the migration
  used (fey surface plus a subject: `check_frames` shift and share of pixels
  changed outside the mask, which should be about 0). Open: whether the agent-facing
  default should always mask a region render.
- **TextureFlow exact length without a control_input (a textureflow-lab change).**
  Agent feedback 2026-11-06: with no `control_input` the endpoint loops its 4 s
  `a_black_video.mp4` and rounds `n_seconds` up to whole loops, capped at 1.25×
  (`tflab/pipeline.py`, "Eden_DetermineFrameCount"): 10 s → 12 s, 9 s → 11.25 s, so
  a growth `diffusion_mask` restarts mid-clip. WZRD now warns (`growth_mask` reply,
  `texture_flow` `warnings`, skill textureflow). The real fix is in textureflow-lab:
  a 1-frame black fallback (then `n_frames = n_target`), which redeploys the endpoint.
- **TextureFlow local worker: name the boot failure (a textureflow-lab change).**
  Agent feedback 2026-11-07: six local renders failed with "worker down: 3 boot
  failures in 10 min (exit 1)"; the cause (a 25 h-old ComfyUI holding 17 GB VRAM →
  `torch.OutOfMemoryError` at boot) was only in the desktop's journal. WZRD now
  refuses submits while health says `worker: down` and quotes free VRAM + `gpu_holder`.
  The job server should put the boot error ("OOM at boot: 17.2 GB held by pid …
  (ComfyUI main.py)") in `/v1/health` and the job error, and report foreign GPU
  holders in health even when the worker is down.
- **Pika balance in `jobs().spend` (idea).** Agent feedback 2026-11-07: the
  pre-submit balance check (`pika_tools._check_balance`) now refuses what the
  account can't cover, but an agent planning a batch can't see the balance
  until a reply's `info.balance_left_usd`. A cached (~1 min) Pika balance line in
  the spend report would show it up front.
- **Walking characters, next steps (idea, not agreed).** `walk_character` renders
  a fixed route offline (`wzrd/walker.py`). Open: (1) a live WGSL walker effect,
  the walk cycle as its clip and the route baked into a small texture, so speed and
  route are steerable during a show and several walkers can run at once (a crowd
  fit: an audience member's character wanders the building); (2) smoother walks
  from a Kling walk-in-place clip instead of a 4-figure sheet; (3) not yet seen on
  a real wall, only through the wall model.
- **Shift check across a whole video (idea).** Agent feedback 2026-11-07 (fey
  lighthouse: chained keyframe edits ghosted every stone edge after subtraction).
  `check_frames(surface=)` measures a video's first and last frame only
  (`wzrd/check_frames.py::check_frames`), so the skills check each raw segment;
  a joined loop's middle keyframes and any drift inside a segment go unmeasured.
  Sampling a few frames (or the segment boundaries) would close that. Keyframes
  themselves are already cheap: `check_keyframes` takes 6 per call, free. The same
  entry's two other asks, unbuilt: the video tools (`pika_h3_image_to_video`,
  `kling_*`) warn when a start/end frame fails the shift check, and an
  `align: true` on `subtract_background` registers each frame (or one global warp)
  to the surface before differencing (`wzrd/align.py` has ECC).
- **Subtraction erases a vivid colour that is as bright as the wall (bug, found
  2026-12-26 from agent feedback: a blue whale lost its body on pannenhuis).**
  `wzrd/subtract.py::_Masker` compares luminance only, and both modes multiply by its
  mask: on a grey wall of 60, pure blue `[35,35,255]` sends nothing in either mode;
  8 levels brighter it sends blue 1 (`mask`) or 18 (`additive`). Fix: mask on colour
  difference too (say the larger of the luminance and a down-weighted chroma
  difference). It changes every keyframe and video, so compare `check_frames` noise on
  real shows before and after: the model's own tint drift must not enter the mask.

## Shows: what still crosses from one wall to the next (2026-11-20, proposals, not built)

- **A rebuilt pack the scene can't take leaves the show on the old wall.** `tools.py::_repoint_scene`
  refuses to point `scene.json` at a new pack when a layer targets a region or group the new
  pack lacks (a "Save as…" of a 7-region show, set up again on a 4-region wall). The show then
  keeps the old pack (old photo, old shapes) while `conditioning/maps.json` names the new one,
  so every map reads absent. Today only a warning note in the wizard's Regions step says so.
  Proposal: repoint anyway and retarget each orphan layer to the whole surface, naming them in
  the note. Xander's call: it changes what a layer lights.
- **Effect thumbnails show the wall they were taken on.** `~/WZRD/effects/<id>/preview.jpg` is
  shared by every show, so the effect picker (and a generator tile nobody retook) shows fey's
  facade in any show. Deck tiles have their own per-show picture now (operator-ui.md "A tile
  owns its picture"); the picker could read the same way.
- **Tile pictures don't travel with a deck import** from another show (`deck_import.py`): a
  slot's `thumb` names a file in the source show's `.wzrd/thumbs/`, so the imported tile falls
  back to the shared picture. Copy the files along, or drop the field.
- **The OFF DECK tile** has no ⚠ (`ClipGrid.tsx::OffDeckTile`); only deck slots are checked.

## Engine: Wall correction master

- **Record the `wall-correction` perf baseline.** The scenario (`render-core/perf/scenarios/wall-correction.json`, smoke + the master at 1) is new and only budget-checked: first run 2.03 ms gpu.total p95, ≈ smoke. On a quiet machine: `uv run scripts/perf_gate.py wall-correction --update-baseline --reason "Wall correction: one texture read in the final pass"` (skip if a full baseline refresh already picked it up: `perf/baselines/<machine>.json` has a `wall-correction` key).
- **`overlay` scenario FAILed on `gpu.composite.live`** (1.07 → 1.66 ms) on a binary carrying the big engine-file split; not the Wall correction (off there, and it lives in the final pass). Whoever closes that refactor re-checks it.

## Engine: shader memory, slots, bakes, surface reads

What the shader-memory plan (surface reads, memory, sim steps, slots, `fn prepare`
bakes; contracts in [render-engine.md](../reference/render-engine.md) §2.4) left open.

- **Slots cost, deferred (Xander: later, if needed).** The `tick` pass reads p50 ≈ 0.05 ms,
  p95 0.06–0.09 ms (target was "under 0.05 ms") and costs the frame ≈ +0.1 ms per slots
  layer, half of it a gap at the pass boundary (bench `slots`). Fine for a few layers. If a
  show ever stacks many slots layers: batch every layer's ticks into one pass over one
  shared slots texture.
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
- **On a real wall, at the next venue:** `wall_weight`'s thresholds (tuned on photos);
  `inkBleed`'s grain-following (subtle on photos); `reactionDiffusion`, `orbiters`,
  `stoneCells`.

## Engine: blurred reads and shared modules

What `sample_image_blur` / `sample_feedback_blur` / `#import` left open (contracts in
[render-engine.md](../reference/render-engine.md) §2.4 "Blurred reads", "Shared modules").

- **The probe doesn't price a soft image or memory mips** (it binds the dummy at 14 and
  builds memories without mips), so a blurred effect's verdict reads ≈ 0.4 ms low.
- **Region softs overlap.** On a layer whose regions each place the image in their own
  box, overlapping boxes share one soft image and the later region wins there. A soft
  image per pass would fix it at 0.42 ms each; nobody has hit it.
- **Not yet seen on a wall or in the app:** a blurred effect on a real show (bench and
  tests only).

## Engine: stages

- **Not yet seen in the app:** a generator feeding a memory effect, and a memory effect
  mid-chain, with the clip-fade master above 0 (the UI guards are gone; the engine side is
  pinned by `compositor/tests.rs::a_memory_stage_upstream_of_a_leaving_stage_keeps_both_memories_apart`
  and a clean `--still`). AFK block B41.

## Effects: the surface-map trio (2026-11-04 sweep)

Every library effect got `map` / `map_mode` / `map_amount` (effects-library.md, "Authoring
conventions"). What the sweep left:

- **`noisePath` renders black in the engine on `fey`**, at default dials and at HEAD before
  the sweep (`render-core --still`, `lit` 0 % at 1/3/6 s), while `fx_still` shows its strands.
  Unexplained: find out whether it's this wall or the effect.
- **Weak modes, judged on stills:** Reveal on a line map hides almost everything by ½ (the
  rule hides the field's dark parts first; it's for broad maps); `neon` Tint, `aura` Delay and the Warp modes of `noisePath`/`orbiters` are subtle;
  `lightTrails` Flow creases where `regions_distance`'s slope flips; `stoneCells` Delay cuts
  cells along the wavefront (`effect()` doesn't know a cell's centre); `glyphs` Decode can
  still jump when `speed` is ridden past its cap. Judge them on the wall before tuning.
- **Four modes light where the clip is black** on purpose (the wall's lines are the source):
  `aura` Source, `fireflies` Spawn, `neon` Shape, `rays` Source. Mask stays at floor 0.
- **Ideas held back** (each needs memory, a bake or a tick, which cost every frame or can't
  read a dial-picked map): a per-show bake of every map's gradient so Warp/Follow/Flow cost
  one read; chalk/glyphs/asciiWorld marks that persist and fade (memory + `decay`); inkBleed
  seeded from the wall's lines; heat/gradientMap thermal afterglow; stoneCells cell centres
  in its bake (whole cells in Delay); stainedGlass seeds along region outlines; a blue-noise
  bake for stipple Density; reactionDiffusion advected along `surface_flow`.
- **Map thumbnails go stale** when maps are rebuilt in place with an unchanged
  `maps.json`, until the pack reloads (`state/conditioningMaps.ts`).

## Clips

- **Steps that drop a clip's sound.** `subtract_video` and `concat_videos` write through `utils.VideoWriter` (frames only)
  and Smooth passes `-an` (`interpolate.py`), so what they make is silent on the wall. Copy the source's audio in (concat:
  each part's, minus the dropped boundary frames).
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

## Review sweep 2026-11-07: found, not fixed

- **`live_set_param` / `transport_set` still block the app's main thread** up to a frame
  per call (40 Hz in a wall modulation drag): queued engine methods, kept sync in the shell
  for ordering. Making them inline means new locked state in render-core. Cleaner: send
  them from one dedicated shell thread that calls `rpc::dispatch` (the engine queue is
  FIFO, so one sender keeps the order).
- **`decks_write` carries no show path** (unlike `effect_library_write`): a late write
  after a project switch is usually refused by the mtime CAS, but the re-read-and-re-apply
  could replay show A's edit onto show B. Needs the TS call to pass `scene_path`.
- **An agent edit during a UI draft push's 150 ms debounce** is overwritten on the engine
  by the stale push (`telemetry.ts::resyncChange`); store and engine diverge until the next
  edit. Narrow; the fix is rebasing the pending push.
- **Clip settings Speed at 0× loses Reverse** (a rate of 0 has no sign).

## Perf sweep 2026-11-08: follow-ups

- **Refresh the baseline of `surface-maps-clips` and `surface-maps-clips-off`.** Their two
  `oilPaint` layers became `acuarela` (Grain) when `oilPaint` left the library, so the stored
  numbers describe a scene that no longer exists and both read FAIL or a false improvement
  until refreshed. The gate refused to write it on a busy machine (load 23–94). On a quiet one:
  `uv run scripts/perf_gate.py surface-maps-clips surface-maps-clips-off --update-baseline --reason "oilPaint removed; acuarela in its place"`.

Context: the overnight sweep after the fey gig (measured in the gig's
topology — output fullscreen on a second display, see the afk-session skill's
`measurement.md`). What it left open:

- **Decoder threads run at DEFAULT QoS** and a decoder panic freezes its clip
  silently (logged by the panic hook since the sweep). `video.rs` should call
  `render_core::set_thread_qos(UserInitiated)` at decoder spawn and turn a
  decoder panic into a stopped clip with an error.
- **The app never tells the engine the projector's refresh**
  (`Core::set_output_refresh_hz`; the winit host does): the probe's refuse
  limit assumes 60 Hz on a 50 Hz or 120 Hz output. Needs a path from
  `output.rs` (it knows `refresh_hz`) into the render thread.
- **Probe refuse limit is 2 output frames of honest GPU time** (the old
  wall-clock gate refused at ~16 ms GPU). If "won't hold 60 Hz" should refuse,
  `LIMIT_FRAMES = 1` in `probe.rs` — Xander's call.
- **Side-by-side windows starve the output.** With the output window on the
  same screen as the main window, the main window's compositing (native preview
  underlay + transparent webview) costs the output ~5 frames/s (minimizing the
  main window → ~0). Irrelevant with a projector; matters for a laptop-only
  rehearsal. Not investigated further.
- **`render-engine.md` is ~34k words** (budget ~1.5k/doc): needs a
  split/prune pass into map + context.

## UI freeze hunt 2026-11-13: found, not fixed

Context: Xander reports UI freezes and dropped UI frames while the wall holds 60 Hz. The stall
recorder ([operator-ui.md](../reference/operator-ui.md) "Stall recorder") now names each one in the
app log; the on-screen measurements are AFK block B37. New findings arrive through
`uv run scripts/ui_stalls.py` (CLAUDE.md §3: once a day at session start); Xander's own marks
(the top bar's ⚑ Lag button) come first and are copied here with their log context, because the
app keeps only ten days of logs. Open:

- **Dropped output frames on a 2 s beat.** In the 2026-11-12 session (show `pannenhuis`, output
  live from 21:15) 24 of 26 logged `acquire` spikes (one dropped frame each, about one a minute)
  fall within 70 ms of the same phase of a 2-second clock. The only 2 s loop in the shell is the
  display watcher (`output.rs::spawn_watcher` → `mac::display_key`, three CoreGraphics reads that
  round-trip to WindowServer: p50 0.2 ms, p95 6 ms, max 62 ms measured alone on a busy machine).
  Not proven: B38 step 2 is the A/B (`WZRD_DISPLAY_WATCH=0`). If confirmed, replace the poll with
  `CGDisplayRegisterReconfigurationCallback` / `NSApplicationDidChangeScreenParametersNotification`.
- **The render thread blocks up to 1 s in `preview.present` when the main window's visibility
  changes.** 2026-11-12 log: frames of 944, 1070, 403, 864 ms (21:12–21:14), 1095 and 471 ms
  (10:56), 363 ms (20:59), each with `preview.present` as the worst stage and nothing else running.
  The occlusion probe is polled once per frame, so the frame in which the window is covered,
  minimised or moved to another Space still acquires the preview drawable. All but one fell while
  the output was off; with it on, that is a frozen wall. B38 step 1 reproduces it (switch apps
  over the main window). Fix direction: give the preview acquire a short timeout, or present it
  from its own thread.
- **The app's main thread stalled 530 ms with no command running** at the moment the main window
  got covered (2026-11-13 scripted run; the recorder's `no command running` line). Same trigger
  as the item above; `sample` started too late to name the frame. B38 step 1 with
  `WZRD_STALL_SAMPLE=1` on a longer stall would.
- **A master effect added on a debug build cost the wall a 174 ms frame** (`tick.live` 140 ms,
  `scene.load`, 18 → 19 layer passes; one sample). Check on a release build before treating it
  as an engine problem (B37).
- **Show setup's alignment previews never load** (`asset protocol not configured to allow the
  path: ~/WZRD/media/.wzrd/align_previews/…`, 27 times on 2026-11-12): the scope allows the media
  root recursively, but Tauri's glob does not descend into a dot folder. Allow
  `<media>/.wzrd/align_previews` by name in `library.rs::allow_scope` and check the thumbnails in
  the wizard.
- **`decks.ts::fillLanded` can loop every 2 s** when a deck clip exists but cannot be read (no
  fingerprint comes back): each pass rewrites `decks.json` and bumps `indexed`, which refetches
  every tile's thumbnail. Not seen in a real show (no slot lacks a fingerprint in `fey` or
  `pannenhuis`).

- **Operator marks 2026-11-16 18:05:54 and 18:05:55 (release build, show `pannenhuis`, Show
  room): nothing measured explains them.** Both ⚑ Lag presses came ~4–5 s after pressing the
  DawnPortal generator. Page fps 58 min / 60 median, worst page frame gap 53 ms, worst page-thread
  stall 10 ms, main thread's slowest answer 1 ms, nothing else logged in the 20 s before. Engine
  29 fps / 34.3 ms per frame with the projector window hidden (it paces itself near 30 then), so
  what Xander saw may be the engine's preview at 30 fps rather than a desk freeze, or a hitch in
  DawnPortal's first frames (shader compile / memory warm-up) that the page recorder can't see.
  Same launch: one 168 ms page-thread block at 18:05:17 and two 213 ms stopped-frame gaps
  (window unfocused), and one 206 ms engine frame whose worst stage was `led_out`. Next look:
  fire DawnPortal on a release build with the output window on and watch `tick.*` and the
  first-frame compile time.

## An unattended night (sweep 2026-12-29): found, not fixed

- **The projector's return is not proven** (2026-12-29). The EPSON dropped and came back at 18:41 and 19:14; the
  output went back on but the wall stayed dark until it was switched off and on by hand. `reseat_soon`
  (`output.rs`) now does that by itself after 3 s. To check: unplug the projector 10 s with the output on; the log's
  "output window before re-seating" line says where the window really was. Also to check: with the AGENT
  switch on, restart the app with the output on, and it should come back within ~20 s.

- **A process that dies or hangs hard isn't restarted.** Recovery covers panics and a lost GPU, not a killed app or a hung render thread, and the output starts off at launch. Shape: `scripts/wzrd show` relaunches on a non-zero exit with the last `WZRD_OUTPUT`; a frame heartbeat ends a hung process.
- **A hub that lives but doesn't answer is never replaced** (`hub.rs::ensure`): the agent loses its tools until someone presses Restart MCP. Shape: restart after ~3 min of silence once the lock's pid is a hub.

## Open bug: a layer goes dark and won't take fires until the app restarts

Seen once (show `fey`, LIVE room, two-leg deck). Not reproduced, cause unknown; fixed by
restarting the app. Next time it happens, **capture before restarting**: screenshot the
orange card, `get_scene_context(scope=["layers"])` (draft + wall + recent-changes log),
and `decks.json`'s `active` deck.

What was known:
- Layer `fx__canvas` ("Main2") on **both** legs: `pixelate` stage → `growthReveal`, with
  **no source** (no `image.clip`, no generator stage), so the chain had nothing to filter →
  black. `clips.ts::clearSource` leaves a layer exactly like this when its source is
  stopped (by design: the layer + filters stay, dark), so stopping its tile may be how it
  got there.
- An agent `upsert_layer` reset the draft's Main2 to a plain `videoClip`; the wall kept
  the old chain (no TAKE). Fine so far.
- Then the operator clicked Main2 tiles (generators: SliceStrobe, OutlineRelay…) and
  **none reached the engine**: every UI scene apply in the engine's recent-changes log
  for minutes changed only layer `gen_0a96a62b` ("Main", the row above). Main fires
  worked. The operator also saw an **orange card** in the UI at some point (text unknown).
- Ruled out: missing/unplayable files (the row's clips exist, DXV), the memory-filter
  refusal in `clips.ts::playGeneratorInto` (neither effect keeps a memory).
- Suspects: the UI store and the engine disagreeing about Main2 (a stale/rejected push —
  see the `resyncChange` debounce item above; a restart reloads both from disk, which
  fits "restart fixes it"), or a fire on that row erroring before `commitEdit` (the
  orange card). Start from `clips.ts::playSlot` and the scene-apply error path.

