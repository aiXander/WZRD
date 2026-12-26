# Hosted models — which remote models the MCP calls, and why

Three vendors, one module each. Toggles/timeouts: `tools_config.json`; how
the tools register and how their prompting craft is split out into skills:
[mcp-server.md](mcp-server.md).

| Tool | Model | Module · key | Status |
|---|---|---|---|
| `nano_banana` | Nano Banana 3 (`gemini-nano-banana-3`), Google direct | `wzrd_mcp/google_tools.py` · `GEMINI_API_KEY` (fallback `VERTEX_API_KEY`) | default image tool |
| `kling_v25_image_to_video` | Kling v2.5 Turbo Pro | `wzrd_mcp/fal_tools.py` · `FAL_KEY` | enabled; video tool for best quality on request |
| `kling_v3_image_to_video` | Kling v3 Standard | `wzrd_mcp/fal_tools.py` · `FAL_KEY` | disabled in `tools_config.json` |
| `pika_h3_image_to_video` | Pika H3 Flex (`pika/pika-h3-flex/image-to-video`), Pika API | `wzrd_mcp/pika_tools.py` · `PIKA_API_KEY` | enabled; default video tool |

**Which video model agents use is decided in one place:** the "Video models"
section of `wzrd_mcp/skills/video-prompting/SKILL.md` (the default line + a
comparison table). The server instructions, the workflow skills and the tool
docstrings say "the video model" and point there, so adding, swapping or
disabling a video tool means editing that section (and `tools_config.json`),
not grepping the skills. That only holds while **every video tool takes the
start frame as `image_url` and the end frame as `tail_image_url`**, whatever the
vendor calls them (Kling v3 maps them to `start_image_url` / `end_image_url`).

Shared: `wzrd_mcp/_keepalive.py` (`with_keepalive` — pings the MCP client with
progress every 15 s while a remote call runs, returns the moment it finishes).

## Image: Nano Banana 3 on Google

**Why this model.** Nano Banana 3 replaced 2.1 on Xander's call (2026-12-09:
"better in all aspects"), at the same token prices and 1.5-3x faster. On the
WZRD-critical case it holds a surface better: asked to add one subject to a
marker grid, 3 kept every grid line and dot in place where 2.1 redrew the grid.
Thinking can't be turned off on 3 and is billed; `minimal` is accepted.

2.1 itself had replaced Nano Banana Pro (`nano_banana_pro`, removed) after
a blind shootout on WZRD-shaped tasks: Xander ranked 4 images per row
(2 models × 2 seeds) over 11 rows; 2.1 scored **40 pts, avg rank 2.18, 8 rows
won** vs Pro's **26 pts, 2.82, 3 won**. Tied on plain compositing and new
poses; 2.1 clearly better at multi-frame story continuity, start/end keyframe
pairs, and **leaving a darkened projection surface untouched** while adding a
subject (the WZRD-critical case). ~4× cheaper and ~2× faster than Pro.

**Why Google direct, not FAL.** Same model, but no upload step (refs go inline
as bytes), no queue polling, photos go to one vendor instead of two, and no
FAL markup (+17.6 %). Probed end to end (`scripts/google_nb_probe.py`,
outputs in `projects/google-nb-tests/`, gitignored): equal quality on the
kasbah case (share of wall pixels changed: FAL 0.12, Google 0.12–0.16).

**How the tool works** (`google_tools.py`):
- `_client()` — Gemini API client if `GEMINI_API_KEY` is set, else Vertex
  (`VERTEX_API_KEY` + `GOOGLE_CLOUD_PROJECT`, both required, `location="global"`). Keys are passed
  explicitly: the SDK's env auto-detection would let `GOOGLE_API_KEY` win.
  408/429/5xx retries are the SDK's `HttpRetryOptions`; connection failures
  are `netwait` ([mcp-server.md](mcp-server.md), "Network outages"), because
  the SDK's aiohttp path retries a failed connect only once.
- **Hangs are cut short.** Each request carries its own timeout by
  resolution, `_ATTEMPT_TIMEOUT_S` = 120 s at 1K, 180 s at 2K, 300 s at 4K. A
  request past it counts as a hang: `netwait` sends it again (up to 3 times),
  then fails with a `ToolError`. Real hangs ran 200–370 s and a crowd idea waits
  on them, so the cap stays near the slowest real render. **Re-size it when the
  model changes:** 60 s at 1K fitted 2.1, but 3 has slow spells (24 of 363
  renders cut off, 24 more done at 50–59 s, one job failed on all four tries,
  2026-12-24/25).
- `_contents()` — per ref, a `"image_N:"` text part (1-based) then the image
  bytes; prompt last. Refs > 2048 px or not JPEG/PNG/WebP are shrunk and
  re-encoded to JPEG in memory, never on disk.
- `_final_image()` — last image part **not** flagged `thought`. No image →
  `_NoImage(reason)`; content-filter reasons retry 2× immediately.
- `num_images` = N concurrent single-image calls; partial failures are
  reported in `info.failed`. Output extension follows the mime type (Gemini
  `.jpg`, Vertex `.png`; never transcoded). `info.est_usd` is computed from
  `usage_metadata` at list price ($1.50/M input, $7.50/M text+thought, $30/M
  image out) — Vertex is priced the same here, unverified. Google bills a
  filtered answer too, so every answer is charged to the job as it comes
  (`jobs.charge`): a filtered retry, a failed image of `num_images>1`, and a
  call that ends with no image at all count toward the cap (`test.py mcp`).

**Output size** — the geometry every WZRD surface pipeline depends on:
- **The canvas grid is 2.1's native sizes and stays so**
  (`wzrd.utils.NANO_BANANA_SIZES`, mirrored in `render-core/src/pack.rs`): 1K =
  1:1 1024×1024 · 2:3 848×1264 · 3:2 1264×848 · 3:4 896×1200 · 4:3 1200×896
  · 4:5 928×1152 · 5:4 1152×928 · 9:16 768×1376 · **16:9 1376×768** · 21:9
  1584×672; 2K/4K ×2/×4. Saved projects and packs carry these sizes.
- **Nano Banana 3 at an explicit aspect** (measured 2026-12-09, 1K): 1:1
  1024×1024 · 2:3 832×1248 · 3:2 1248×832 · 3:4 864×1152 · 4:3 1152×864 · 4:5
  895×1120 · 5:4 1120×895 · 9:16 756×1344 · 16:9 1344×756 · 21:9 1493×640.
  A text-to-image render is mapped onto the canvas by `uncrop_to_size`.
- **Trap: 3 squeezes a reference, it doesn't cover-crop it.** "16:9" with a
  1376×768 surface comes back 1344×756 holding the whole surface, squeezed
  non-uniformly; `uncrop_to_size` then leaves it 5.7 px off at the edges
  (a plain stretch would be 0.5 px, but stretching is wrong for every other
  case, D8). 2.1 cover-cropped instead. So `google_tools._sent_aspect` sends
  an explicit aspect that image_1 already has (within
  `ASPECT_RATIO_TOLERANCE`) as `"auto"` (`test.py mcp` pins it). A
  deliberately different aspect (a 21:9 sprite sheet from a drawing) is sent
  as asked: that is a re-framing, not a surface edit.
- **`"auto"` follows image_1's own aspect** at the model's pixel budget, so
  it maps back by a uniform scale: a 1376×768 surface → 1318×736 (2K:
  2694×1504, not exactly ×2), a 600×1064 crop → 757×1344; markers land within
  1 px after uncrop, the fey surface's building within 1.1 px
  (`check_frames.shift_px`). That is why the tool defaults to `"auto"`
  whenever refs are given and to the project canvas's aspect for
  text-to-image.
- Either way, a result that doesn't match its reference's size is mapped
  back with `wzrd.utils.uncrop_to_size` (uniform scale + centred bands) —
  **never stretched**: stretching 1376×768 onto 1920×1080 was a constant
  0.78 % vertical drift (≈ 4 px at the frame edges) in every surface edit.

**Traps (from the probe):**
- **Vertex returns draft images** at `medium`: an extra image flagged
  `thought=True` before the final, sometimes of a different scene. Gemini
  returned none. Hence "skip thought parts, keep the last image".
- **Vertex client:** no `location` → 404 (defaults to `us-central1`);
  `location="global"` without `project` → 403. Interactions API 404s on
  Vertex, so the tool uses `models.generate_content` (works on both).
- **Keep the `image_N:` labels 1-based and explicit** — the model's own text
  numbers inputs `image_0`, `image_1`.
- **Refs:** ≤14 enforced (FAL parity); the API takes more, but quality
  collapses past ~10 (duplicated/dropped subjects).
- **`seed` nudges, doesn't reproduce** (same seed → same composition family,
  different image).
- **Chained edits drift and compound.** An edit of an earlier output keeps its
  building offset and adds its own (three hops measured 4.05 → 5.54 → 11.74 px
  against the 2 px shift limit), the video model keeps it, and frame-by-frame
  affine re-alignment of the video doesn't reduce it: the redraws are local
  distortions. So the surface photo is `image_1` in every call, earlier outputs
  ride only as `image_2`+, and `check_keyframes` gates every video keyframe
  (skills `image-prompting`, `video-prompting`).
- Payload size costs latency, not failure (30 MB inline: accepted, 34 s).

**Setup:** both keys live in Xander's Google Cloud project (its id is
`GOOGLE_CLOUD_PROJECT` in his `.env`; created by AI Studio, billing linked; keys under
Console → APIs & Services → Credentials) and only in the repo's gitignored
`.env`. The Vertex key is bound to service account `vertex-express@…`,
restricted to "Agent Platform API" (Vertex AI's new name). As of 2026-10-09
there is **no budget alert** on the project (the only cap is the rate tier's
$10 per 10 min) and the tier's RPM wasn't checked (4 concurrent calls were
fine).

**Numbers (Nano Banana 3, 2026-12-09):** latency at 1K: text-only 6.5–8.4 s,
1 ref `medium` 9–16 s, 2 refs ~20 s; 2K with 1 ref ~18 s. Thinking ~350–820
tokens. Price per image: $0.034 / $0.050 / $0.113 at 1K / 2K / 4K (an 8K tier
exists at $0.34, the tool doesn't offer it), plus ~$0.002 per input image;
a 1-2 ref 1K `medium` call ≈ $0.045–0.055. Batch API is half price (≤24 h) — not
wired up. Search grounding (`enable_web_search`) works with image output.

**Cast light** (a subject lighting the structure around it; the prompt craft is
in skill `image-prompting`). Tested on the chateau and kasbah surfaces, 14
keyframes at 1K, judged after subtraction and through `wzrd/wall_model.py`:
- A physical light brief (source + depth, what catches it, what blocks it, what
  stays dark) beats "light spill onto the surrounding surface". The model then
  throws moulding shadows the right way, including upward from a low source, and
  stops light at a tower corner. The vague wording gives a round disc. The brief
  need not be long: since 2026-11-03 the skill asks for one or two physical
  sentences ("casts natural shadows behind the character and the protruding
  elements"), since the models handle the rest themselves (Xander's call).
- Rejected: `surface_lit` as a second reference "for depth". The dark surface alone
  reads depth as well; of 3 tries, one re-exposed the whole picture (67 % of the
  frame passed the mask) and one brightened far-off windows.
- Trap: "the flame is the only light" turns the figure holding it into a black
  silhouette, which sends no light. Name the holder as brightly lit.
- Trap: about 1 call in 4 shifts the whole picture's exposure, with or without the lit
  reference. Subtraction absorbs it: even a keyframe whose plain light reached 64 % of
  the frame faintly sent light only 0.1-0.8 levels (of 255) off the same keyframe
  rebuilt on the bare surface.
- Trap: a prompt that worked can come back with the whole building redrawn (seen
  once in 20 calls). `shift_px` reads null.
- Rejected: re-locking keyframes (the bare surface plus only the light a keyframe
  added) before video. It cleans the frame itself, but subtraction does the same job at
  the end: the projector light differed by 0.1-0.8 levels out of 255 over 8 keyframes
  (shifted ones included), and the one clip pair showed nothing better, with more pumping.
- A building that moved more than about 2 px (0.15 % of the long side) is regenerated:
  3 px already shows as light along every edge. Warping it back isn't built: none of the
  20 real keyframes drifted a little (at most 0.17 px, or a whole redraw).
- `shift_px` skips tiles holding added content, read off the low-frequency difference
  (a moved building's edges cancel there, added light doesn't). Blanking the content
  inside tiles was worse (2.5 px off on a true 8), since it invents edges. Worst error
  now 0.15 px, under pools and opaque figures covering most of the frame.

**Open questions** (not blocking):
- **Default `thinking_level`:** `medium` won the shootout; `minimal` tied on
  the kasbah case and is ~30 % faster. Flip once Xander has seen more
  side-by-sides? Google's model card (human Elo) says thinking matters most for
  general editing (1026 vs 980) and barely for character consistency or mask
  edits; it doesn't say whether `minimal` is its "no thinking" mode.
- **Mask-guided edits:** the card's biggest lead over Pro is mask/ink editing.
  Passing a WZRD surface mask as a reference ("only change inside the white
  area") might enforce the untouched-surface rule harder. Untried.
- **`nano_banana_batch`** at half price — only if someone needs >~50 images in
  one go.

## Video: Kling on FAL

**Prices** (FAL list, 2026-10-10; the spend cap's constants in
`fal_tools.py`): v2.5 turbo pro $0.35 per 5 s + $0.07 per extra second; v3
standard $0.084/s ($0.126/s with audio). **No `FAL_KEY` in `.env` on this
machine yet** (backlog: own `FAL_KEY`), so the Kling tools refuse (a `ToolError`
pointing at Pika H3, before any upload) until one is added.

**Cast light on v2.5:** with two keyframes that have it, the pool of light travels
with the flame on its own, under every wording tried (4 clips, same keyframes).
Prompts spelling out how the wall brightens added stray light outside the pool: a
streak in one clip, a 1.6 s ghost of the door in another. Swapping the negative
prompt's "background change, flicker" for "overall brightness change, exposure
change, building moving" gave steadier light (frame-to-frame jitter 0.17 vs 0.40)
with nothing stray, on one clip per wording, so this is a lead rather than a proof.

`kling_v3_image_to_video` only knows 16:9 / 9:16 / 1:1; its `aspect_ratio`
defaults to the one nearest the start frame (a tall region keyframe stays
tall) instead of a fixed 16:9.

`fal_tools.py` plumbing: `_fal_subscribe` (submit, poll that request through outages + keepalive;
a rate limit or 5xx retries the submit and the poll separately, so once FAL accepted
a request no error re-submits it: that would be a second paid job, pinned by `test.py netwait`;
the one exception is a request still not done after `_STALL_S` = 360 s (Kling v2.5 p50 107 s,
max 192 s): it is cancelled and submitted once more),
`_to_fal_url` (uploads local inputs to FAL's CDN just in time — FAL's workers
can't read this disk), `_run_fal_tool` (downloads results into the media library,
`library.output_path`).

## Video: Pika H3 Flex on the Pika API

Plain async REST, no SDK: presigned upload for local keyframes → submit with an
`Idempotency-Key` → poll `/v1/media/jobs/{id}` → download. The key makes a
`netwait` re-send after a dropped connection replay the same job instead of
paying twice; a *failed* job also replays on its key, so `_run_job` re-submits
retryable failures (`rate_limited`, `provider_unavailable`, `admission_suspended`) with a fresh one.
Pika has no cancel: a cancelled job just stops being waited on. A job not done after `_STALL_S` =
150 s is called stalled (p90 32 s, all but two of 334 within 105 s) and re-submitted under a fresh
key, within the same 3 submits; the stalled one may still finish and bill.

**Source of truth is Pika's catalog, not this doc:** `https://dev.pika.art/llms.txt`
→ the operation's `https://dev.pika.art/llms/pika/pika-h3-flex/image-to-video`
spec, and the live schema at `https://api.dev.pika.art/catalog/apis/<api_id>?expand=inputs`
(no key needed). Prices (2026-11-03, `_H3_PER_S`): $0.01/s 480p, $0.02/s 768p
(default), $0.035/s 1080p, $0.04/s 2k, $0.08/s 4k — 1080p+ is made at 768p then
upscaled. The spend record uses the job's settled `billing.charge_micro_usd`
(a daily free i2v allowance makes the day's first few jobs $0, `info.free_left_today`), else the list
estimate. **Balance pre-check:** before each submit the tool reads `GET /billing/balance` (free,
`X-API-Key`, `balance_micro_usd`) and refuses a render the balance can't cover together with this hub's
unsettled Pika renders (`_inflight_usd`, so a parallel batch doesn't all read one balance); never on an
unknown balance, nor while today's free renders last. Replies carry `info.balance_left_usd`.

- **`rewrite` defaults off.** Pika's prompt rewriter makes prompts cinematic and
  can add camera moves; a projection clip must stay locked off.
- **No negative prompt**: the static-camera sentence lives in `prompt`.
- **The mp4 has generated audio** (no switch to turn it off); the DXV clip keeps it, the engine doesn't play it yet.
- Either keyframe may be omitted (an end frame alone: the clip builds toward it); `aspect_ratio` defaults to the nearest of
  Pika's 11 ratios to the start frame (keyframes are center-cropped to it).
- First run: a 5 s 768p clip of a glowing horse rendered in 16 s (1.3 s of
  inference) with a locked camera and a steady background.

Not wired yet: `pika-h3-flex/draft-to-video` finishes a 768p draft at
1080p/2k/4k for the price difference — the same draft → pick → finish loop
TextureFlow has.

## Re-running the comparisons

- **FAL shootout:** `scripts/fal_shootout.py` (`--smoke` first; `--sheet-only`
  rebuilds the page). Declarative step list, skip-if-exists, `results.json` per
  call, blind ranking page at `projects/fal-shootout/index.html`. A new
  contender is one entry in `MODELS`. It still calls Nano Banana via FAL
  (imports `_fal_subscribe`/`_to_fal_url`), which is fine for comparisons.
- **Google probe:** `uv run --no-project --with google-genai --with pillow
  --with numpy python scripts/google_nb_probe.py` (13 calls, ~$0.70).
