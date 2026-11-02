# DXV clips: native playback, encoding, reuse on drop

**Status: built 2026-11-02; DXV is the default. Current state: render-engine.md §2.4, mcp-server.md "Playable clips". The on-screen check is AFK block B13.** It reverses `gig-2026-11-live-video.md` D2 ("HAP only") and `studio-content-library.md` S8/S9 ("DXV plays via conversion only").

The engine plays DXV3 DXT1 directly, new conversions write DXV instead of HAP, and dropping an `.mp4` that already has a matching `.mov` beside it reuses that file instead of encoding another. HAP stays fully supported: existing clips keep playing, and HAP Q and HAP Alpha remain the routes for better colour and alpha.

**Order:** P2 + P3, P4, P6, and P5 with its default flip last (timing rule in D3). P6, P8 and every ffmpeg-based DXV read are wrong below ffmpeg 9.0 (see the trap below). P7 and P9 close it.

## Why

Xander's clips in `~/Visuals` are DXV, so today each one needs a HAP copy beside it to play. That wastes disk and encode time, and the HAP copy is about 25% bigger than the DXV it duplicates.

## Trap: ffmpeg below 9.0 shears DXV

DXV rows are 16-aligned, but `dxv_init` in ffmpeg ≤ 8.1 sets `coded_width` to a multiple of 4; 9.0 corrected it to 16 (checked in the n7.1, n8.0, n8.1, n9.0 sources). So for the 75 files whose width isn't a multiple of 16, those versions return a diagonally sheared picture with no error (this Mac is on 9.0.2 now; P0). That hits everything reading DXV through ffmpeg: thumbnails, today's Make playable (a permanently sheared HAP), Smooth, `check_frames`, the picture check in P6.

**ffmpeg ≤ 8.1 is not a valid reference for DXV.** Compare decodes and build fixtures only with ≥ 9.0. No HAP in `~/Visuals` has an affected DXV twin, and only 3 DXV rows are in `library.db` today, none affected, so there's nothing to repair yet.

## Measured facts (M2, 2026-11-02)

FFmpeg 9.0.2 numbers came from the PyAV 19.0.2 wheel, which bundles that version. Throwaway scripts; nothing committed.

| Fact | Result |
|---|---|
| `.mov` files in `~/Visuals` | 1,012: 1,003 DXV (177.5 GB), 7 HAP, 2 H.264 |
| DXV variant | All 1,003: fourcc `DXD3`, first-packet tag `DXT1` (on disk the bytes read `1TXD`), 12-byte header, version byte 4, one video stream |
| DXV frame sizes | Width is always a multiple of 4, and not of 16 on 75 files. Height: not a multiple of 16 on 342, not of 4 on 95 |
| **Texture layout** | **Every file's unpacked texture is exactly `ceil16(w) × ceil16(h)`**: 2,006 of 2,006 frames (first and last of each file), all size classes. ffmpeg ≥ 8.0's encoder writes the same layout. The visible picture is its top-left `w × h` |
| End of stream | No frame ends cleanly on the last opcode: the final control word has spare zero opcodes and the input just runs out. Stop on output size, as ffmpeg does; "consumed exactly" is not a usable check |
| Raw frames | Exist: 3 of those 2,006 frames have the raw flag set (`TextureFlow_00011.mov`, `TextureFlow_00042.mov`). The flag is per frame |
| Stride + crop check | The rule above against FFmpeg 9.0.2, 3–6 clips in each of the 5 size classes, first frames and bright mid-clip frames: mean RGB error ≤ 0.39 of 255 (Python BC1 rounding). The same bright frames from 7.1 on non-16 widths are off by 5–53 |
| Same-stem `.mov` for all 1,463 `.mp4`s (`ffprobe`, 9.0.2) | Same folder: 984, all with equal frame size. Other folder: 207, of which 110 pass the P6 picture check (1.48 GB of `.mp4`, e.g. `TinyHouse/orig/X.mp4` → `TinyHouse/X.mov`), 95 differ in length, 2 differ in picture (name collisions such as `TextureFlow_00037`). None: 272 |
| Size vs HAP from the same `.mp4` (first 60 frames, 12 clips) | FFmpeg 9.0.2 DXV **0.773** (range 0.62–0.90), Resolume-made 0.779, ffmpeg 7.1 0.792. So 9.0.2 ≈ 0.99× Resolume's size |
| Quality | PSNR vs the `.mp4`: Resolume 39.66, ffmpeg 7.1 DXV 39.99, HAP 39.99. Same BC1 compressor in 9.0; not re-measured |
| Size of Resolume DXV vs a HAP conversion of that DXV (14 clips) | 0.76, range 0.61–0.89 |
| Unpack, Rust, 120 frames, 14 clips | DXV 0.66 ms per frame average (worst clip 1.28), Snappy 0.43 (worst 0.80). DXV takes 1.54× as long |
| Encode speed (encode only, 90 frames at 1080p, machine under load) | HAP 7.1 10 ms per frame, DXV 7.1 12, DXV 9.0.2 16 with threads on, 63 on one thread. One clip. Through the real 9.0.2 CLI at `nice 10`, decode included: 18 ms per frame (238 frames at 1080p in 4.3 s) |
| Same-content check, 64×36 gray, mean absolute difference, FFmpeg 9.0.2 | True pairs (80), worst of frames at 25/50/75 %: max **1.96**. Different sibling clips with the same frame count + fps in the same folder (220 pairs): worst of those three frames, lowest **7.70**, then 8.84, 12.80. A **single frame at 1 s is not enough**: 7 different clips score ≤ 8 on dark openings (luma 3–8), one as low as 1.29. Four more pairs at 0.00 are true duplicates (`_audio` copies), where a match is correct |
| `wzrd` tag on a DXV `.mov` (`-c copy`, 7.1) | Round-trips: fourcc, frame count and first packet unchanged |

## Decisions

| # | Decision | Why |
|---|---|---|
| D1 | The engine decodes only DXV3 `DXT1`. `DXT5`, `YCG6`, `YG10` and old-header files fail the layer with a named error, and import converts them: `DXT5`/`YG10` → `hap_alpha`, `YCG6` → `hap_q` | No file needs more. The other variants are about 1,000 of `dxv.c`'s 1,133 lines and include chroma planes |
| D2 | Require **ffmpeg ≥ 9.0**, encode with `-c:v dxv -format dxt1`. It is the only encoder we script | The June 2025 commit `d4556c98f0` (in ≥ 8.0) adds the colour+index hash table and 16×16 padding; its message claims packets identical to Alley in manual tests. The decoder fix needs 9.0 (trap above). Alley has no documented CLI (its binary contains undocumented `--path`, `--preset`, `--convertTest`; don't depend on them) |
| D3 | **DXV becomes the default for every conversion** once the gates below pass: drops, Make playable, `hap=True` renders, Smooth. Alpha sources use `hap_alpha`. HAP Q sources stay HAP Q. The default is a function, `clips.default_clip_codec()`: `dxv` when ffmpeg ≥ 9.0 has the encoder, else `hap` with a logged warning. **Timing (Xander):** flip as soon as the gates pass, if that is before the dress rehearsal of the ≈ 21 Nov gig, so it gets real use; otherwise the default stays HAP until after the gig | Xander asked for this. The saving is about 23%. The function keeps an older ffmpeg (a Linux box, per the portability rule) working instead of failing every conversion. The gig depends on the new decoder either way, so the flip adds only the encoder, and undoing it means changing one function |
| D4 | Keep the names `to_hap`, `hap=`, `make_clip`, and the library's `variant = 'hap'` (it now means "the playable file"); change docstrings. A `.mov` source's output stays `<stem>_hap.mov` even when it holds DXV. A rename is a separate task | The tool name is in skills, `_JOB_MAP`, the jobs table and UI filters. Renaming adds risk and no behaviour |
| D5 | Don't pad DXV frames with a filter: pass the source size and let the encoder pad its texture | ffmpeg ≥ 8.0 dropped the multiple-of-4 refusal and pads internally. 202×114 and 1186×668 encode and keep their visible size (tested on 9.0.2) |
| D6 | One layout rule, no detection: the source row is `ceil16(w) / 4` blocks. Crop at upload: the texture is `ceil4(w) × ceil4(h)`, the copy reads those rows and columns | Holds on every frame scanned, so no stride probing, no per-stream state. No uniform or WGSL change. The remainder (≤ 3 px, e.g. 1186 shown as 1188) is the same scale of error HAP padding already accepts; a file that doesn't fit fails by name |
| D7 | Reuse on drop goes by content, not by render id or mtime (rule in P6) | Those DXV files are foreign to the library, so `_same_render` is false and a new `_2.mov` gets written. That's how `TextureFlow_00056_3.mov` came to exist |
| D8 | No automatic cleanup of existing `_2`/`_3`/`_hap` copies. Decks that use them keep working | Deleting media needs its own decision. `~/Visuals` has only 4 `_<n>` copies and no `_hap` files, so little is at stake |
| D9 | The decoder is a port of ffmpeg's LGPL 2.1+ code: keep it in its own file with attribution and that licence header (Xander). If WZRD ever goes closed-source, rewrite that one file against the same tests and the 1,003 clips | The repo is public, so LGPL is easy to meet while it stays so; it has no licence file today. The encoder runs as a subprocess, which doesn't raise this question |
| D10 | A reused file is linked in `library.db` only; **never write to it** | The foreign `.mov` is Resolume's original: an embedded tag rewrites the whole file and changes its fingerprint. The link also gives the second drop its instant answer and lights Studio's "has a clip" state |
| D11 | Reuse only answers "make this playable". An explicit `codec=` always encodes | An agent asking for `hap_q` must not get the existing DXT1 back |
| D12 | Reuse searches only `src`'s own folder (Xander) | A miss costs one encode. A wider search needs an index of `~/Visuals` and has to sort through name collisions; it would catch only 110 of 1,463 |
| D13 | A lightly re-graded `.mp4` of the same length may pass the picture check and keep playing the old `.mov`. Accepted (Xander): the toast names the file, and renaming or deleting the `.mov` forces an encode. No "convert anyway" action, no mtime rule | Unusual case. File dates change on copy, so an mtime rule would be unreliable and re-encode correct pairs |

## Work packages

### P0. Upgrade ffmpeg, keeping HAP encoding

Done: this Mac runs `ffmpeg-full` 9.0.2 and the hub checks for it; requirement, re-link trap and fix in [mcp-server.md](../reference/mcp-server.md). Hub lamp shows nothing of this: the check only reaches `hub.log`, and a conversion's own error.

### P1. Human gate: Resolume accepts the new encoder's files

Passed (Xander, 2026-11-02): three files from the 9.0.2 CLI (`-c:v dxv -format dxt1`) at 1920×1080, 1284×716 and 1920×1186 play correctly in Alley and Arena.

**Trap: set frame timestamps when writing DXV from a script.** An earlier PyAV-written set had every frame at pts 0 (`stts` duration 0, 0.04 s long). Alley shows one frame and Arena a black clip with a flash, with no error, which looks like a format failure. The CLI writes correct timing. Check `ffprobe` duration before blaming the codec.

### P2. Engine: decode

New `render-core/src/dxv.rs`, no new crates.

- **Header:** on-disk bytes `1TXD`, major version byte (expect 4), minor, flag, one skipped byte, LE u32 payload size that must equal the remaining bytes. A non-zero flag means raw uncompressed blocks: copy them, per frame (real clips have them; P8 names two).
- **Payload:** ffmpeg `libavcodec/dxv.c`, `dxv_decompress_dxt1` + the `CHECKPOINT` macro. Output is u32 words, target `ceil16(w)/4 × ceil16(h)/4 × 2`. The first two come straight from the input. Then a 32-bit control word, read when the last is used up, gives 16 2-bit opcodes: 0 literal, 1 distance 2, 2 distance `(u8 + 2) * 2`, 3 distance `(u16 + 0x102) * 2`. A non-zero opcode copies two words from that distance. Opcode 0 reads two more opcodes, one per word. **Stop when the output is full**, ignoring whatever is left. Reject a distance past the start, any read past the end, and input that runs out before the output is full.
- **Integration in `video.rs`:** `from_fourcc` accepts `DXD3`; a clip codec enum routes `decode_hap_frame` (rename it `decode_frame`) on the decode thread, and it takes the target size because DXV, unlike HAP, doesn't describe its own. The open path, the prefetch path and `clip_envelope.rs` all go through it. Output is BC1, so the existing BC1 format, staging ring and `TEXTURE_COMPRESSION_BC` gate apply unchanged. `open_clip`'s messages stop saying "HAP clip".
- **`clip_envelope.rs` has its own stride:** `scan` passes `info.width / 4` to `mean_linear`, which on a DXV with a non-16 width walks misaligned blocks and gives a slightly wrong curve with no error. Pass the source stride.
- **Trap:** `Bc1RgbaUnormSrgb` returns alpha 0 for punch-through blocks. It should be invisible with additive light and the existing HAP BC1 path has the same behaviour, but compare one real clip in the preview against FFmpeg 9.0's decode.

### P3. Engine: crop (D6)

Replace the "dimensions must be multiples of 4" refusal for DXV with `ceil4` sizing. `Layout` gains the source row bytes and source rows. The two size checks (`open_clip`, `decode_into`) compare against those, not the texture's. `ImageSource::size` reports the texture size.

**Trap in `write_slot`:** its fast path copies `blocks.len()` into the slot whenever `row_bytes == padded_row_bytes`. A 1080p DXV hits that path (3,840-byte rows) with 272 source rows against a 270-row slot, so the copy panics, at open or on the decode thread, where it leaves a frozen clip and no per-layer error. Fast path only when the source and texture layouts are equal, which keeps HAP byte-for-byte the same; else copy each row's prefix from the source stride and stop at the texture's rows.

### P4. Library and detection

- **Tag probe:** a helper in `wzrd/clips.py` reads the first packet's 4 bytes (`ffmpeg -c copy -frames:v 1 -f rawvideo`). `identity.probe_file` indexes `codec` as `dxv` for `DXT1` and `dxv_other` for the rest, so both `playable` rules can read that one column. Rows already indexed as `dxv` stay valid: a stale `dxv_other` case only gets the engine's named per-layer error.
- **Fix `has_alpha`:** DXV decodes as `rgba`, so it reports alpha for every DXV. As a result `plan_import` picks `hap_alpha` for a dropped DXV today. Use the tag: `DXT5` and `YG10` have alpha, `DXT1` and `YCG6` don't. `wzrd/interpolate.py` carries a copy of the same check; share one helper.
- **Every "is this HAP" site:**

| Site | Change |
|---|---|
| `wzrd_mcp/library.py` `_item`, `wzrd-app/src-tauri/src/library.rs` `item_from_row` | `playable` includes `dxv` (two copies of one rule; this flips drops to "ready") |
| `wzrd_mcp/engine_tools.py` (the show's clip list, `f.codec = 'hap'`) | Include `dxv`, or agents won't see DXV clips |
| `studio/Monitor.tsx` `modeOf` + its text | `dxv` plays natively; only `dxv_other` keeps "Make playable to preview" |
| `studio/RecordPanel.tsx`, `studio/MediaGrid.tsx` `hasHap` | Include `dxv` |
| `wzrd/interpolate.py` | See P5 |

`relink.rs`, `fork.rs` and `check_frames.py` have no codec logic. `Lightbox.tsx`'s `/^(hap|dxv)/` is already right. Re-run `grep -nE "'hap'|\"hap\"" wzrd_mcp wzrd wzrd-app/src wzrd-app/src-tauri/src` in case the tree moved.

### P5. Encoding (D2, D3, D5)

- `wzrd/clips.py`: `HAP_FORMATS` becomes the clip codec list with `dxv` added, plus `default_clip_codec()` and one helper for the encoder args (`-c:v` + `-format`), used here and in `interpolate.py`, which both hardcode `-c:v hap` today. `to_hap` skips the pad filter for DXV and reports `padded: false`. Same temp + rename, same `nice`. The CLI's `--codec` default follows.
- `media_tools`: `make_clip`, `attach_clip`, `plan_import` and `to_hap` use the default; alpha still picks `hap_alpha`.
- `wzrd/interpolate.py` (Smooth): three edits, because today a DXV is refused as "has an alpha channel". The alpha check uses the tag. `source = _master(...)` applies to `dxv` as well as `hap`. `_master`'s size test rounds only the mp4's side, and a DXV reports its true size, so 1186 ≠ 1188 silently feeds BC-compressed frames to the interpolator: round both. Output is the default codec, except a HAP Q source stays HAP Q. It keeps its pad filter, since the helper needs multiples of 4.
- Flip the default last, after P2, P3 and P8 pass, under D3's timing rule.

### P6. Reuse on drop (D7, D10–D13)

New `media_tools.find_existing_clip(src) -> Path | None`, used first by `plan_import`, and by `to_hap` when neither `out` nor `codec` is given, so Studio's Make playable (`RecordPanel`) gets it too. `to_hap`'s `codec` becomes optional for this. Renders writing their own new file don't use it. Needs ffmpeg ≥ 9.0: below it, 10% of true pairs fail the picture check (8 of 80, all non-16 widths) and re-encode from sheared frames.

Candidates, in order, in `src`'s folder, never `src` itself: `<stem>.mov`, `<stem>_hap.mov`, `<stem>_<n>.mov` (ascending). A candidate matches when **all** hold, cheapest first:

1. Its library item is `playable`, and if `src` has alpha it has alpha too (a DXT1 can't stand in for a source with alpha).
2. Width and height equal, frame count equal and fps within 0.01, all from the library items (`index_file` caches them). The picture check can't see resolution, so without the size test a 720p `.mov` could stand in for a 1080p `.mp4`.
3. Picture check: 64×36 gray at 25, 50 and 75 % of the duration, mean absolute difference ≤ **4** at each. Stop at the first frame over. A clip under three frames compares what it has. Why three, and why 4: true pairs top out at 1.96 and the closest different pair is 7.70, while one frame at 1 s scores dark, different clips as low as 1.29 (facts table).

The first match wins:

- **Link it (D10):** a new `library.link_variant(clip, src)` sets the clip's `files` row to `src`'s render id, `variant = 'hap'`. `index_file` keeps this across re-index, since a known fingerprint wins over foreign. Labels on the clip's old foreign render move over if the target has none. Skip the link if the clip has its own embedded identity, because the tag would win on re-index.
- **Reply:** `plan_import` gives `action: "ready"`, `clip`, `reused: true`, keeps `source` on the slot, toast "Using existing `<name>`". `to_hap` gives `{video, clip, reused: true, hap: {codec, size, padded: false, mb}}`, the usual shape.
- **Second drop:** the link makes `_same_render` true, so the existing shortcut in `plan_import` answers with no ffmpeg run.

`record_outputs` won't tag the reused file: `_outputs` skips anything older than the call, so this holds without new code. Keep it that way.

No match: encode to the next free name, as today. A newer `.mp4` with the same picture reuses; a different picture never does. Compare frames in the `_thread` the plan already runs on. Time a first drop of a 100-file folder in P8; `/api/clips/import` replies only after the plan, so if it stalls the deck, run the checks on a small pool.

### P7. UI copy

"Converting to HAP", "Still converting to HAP", tooltips and `decks.ts` toasts become "Converting" or name the actual codec. Studio's "Make playable" text likewise. The clip panel already prints the codec. The `to_hap` docstring and the `hap` argument's text in `tools.py`. The five skills that say HAP: `textureflow`, `run-sheet`, `live-engine`, `region-animation`, `shader-craft`.

### P8. Tests and perf

- `test.py`: extend `test_clips` (DXV encode: `DXD3`, visible size kept for a 202×114 source; `default_clip_codec()`), `test_clip_import` (reuse cases below), `test_clip_smooth` (DXV in and out, with the mp4 master used).
- **Reuse cases:** same-stem DXV with the same picture → ready, no job, no new file, file bytes untouched. Same stem, same length, different picture → converts to `_2`. **Same stem, same dark first second, different later** → converts. Different frame count → converts. Different frame size, same picture → converts. Matching `.mov` only in another folder → converts. A second drop → ready. Alpha source beside a DXT1 → converts. `to_hap(codec="hap_q")` beside a match → encodes. `.mp4` with no `.mov` → encodes once.
- **`dxv.rs` unit tests:** fixtures from ffmpeg ≥ 9.0 only (a 7.x file has the wrong layout) in `render-core/tests/fixtures/`: `dxv.mov` at 40×36 (both axes unaligned) and `dxv_fastpath.mov` at 128×36 (hits the `write_slot` fast path with extra source rows). Each opcode, a hand-built raw-flag packet, and truncated or bad-distance input returning an error without panicking.
- **One-off full scan (result goes in the summary, no committed script needed):** all 1,003 files open and decode their first and last frame in the engine's own code, `TextureFlow_00011.mov` and `TextureFlow_00042.mov` among them. Check several non-16-width clips by eye and against FFmpeg 9.0.
- **Perf:** `scripts/perf_gate.py` only knows `gate.media: "clips"` and hardcodes `clip_{i}.mov`: add a DXV media set generated into `render-core/perf/.media/`, scenario `clips-7-dxv` (seven 1080p clips, stale zero), and let `capacity-clips` run on it (informational). `uv run scripts/perf_gate.py clips-7 clips-7-dxv` must pass, `clips-7` unchanged, and paste the table. An intentional cost uses `--update-baseline --reason` on the new scenario only.

### P9. Doc pass

- `docs/reference/render-engine.md` §2.4 + video contract, including the layout rule and the shear trap; `mcp-server.md` (the "plays HAP only" section, reuse rule, ffmpeg ≥ 9.0); `operator-ui.md`.
- Short corrective notes on D2 in the gig plan and S8/S9 in the Studio plan.
- The `CLAUDE.md` portability paragraph and the HAP lines.
- Remove the native DXV item from `backlog.md`; close this plan once drained.

## Acceptance

1. Dropping a DXV `.mov` plays immediately in Design and Live, with no job and no new file. A non-16-width clip and a raw-frame clip play straight.
2. Dropping `X.mp4` beside a matching `X.mov` plays that `X.mov`, with no job, no new file and the `.mov` byte-identical. A different-picture `X.mov` is left alone.
3. A new conversion writes DXV that plays in the engine and in Resolume (P1).
4. Trim, bounce, reverse, free-run, TAKE, Relink, audio envelope and Smooth all work on a DXV clip.
5. Existing HAP clips and decks behave exactly as before.
6. The perf gate passes, and all 1,003 files decode.
7. Linux portability holds: no new platform calls; `dxv.rs` is plain Rust; an ffmpeg below 9.0 falls back to HAP.

## Not in scope

DXT5, YCG6 and YG10 playback. Re-encoding or deleting existing files. The Zstd compact format (backlog). Renaming `to_hap`. Multi-threaded decode inside a frame. Writing HQ or alpha DXV. Playing DXV files written by ffmpeg ≤ 7.x, whose layout isn't 16-aligned (none in `~/Visuals`; they fail by name).

## Risks

- Alley's output and ffmpeg's encoder may differ on inputs nobody tested; the claim of identical packets is the commit author's, from manual tests. P1 covered three frame shapes in Resolume, and the scan covers reading Resolume's own files.
- The layout rule rests on the first and last frame of every file. A frame between them breaking it would fail by name and skip that frame; P8's real playback is the check.
- DXV is reverse-engineered with no public spec; a future Resolume format change wouldn't affect existing files but could affect new Resolume exports. New variants fail by name, not silently.
- ffmpeg 9.x may change other CLI behaviour the repo relies on; P0's test run is the check, and it covers only what those tests exercise.
