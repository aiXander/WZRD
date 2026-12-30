# AFK test session — every test that needs the screen, run in one sitting

> Since 2026-11 there is one **Show** room (route `show`): the **aim** decides the leg. Older blocks say Design / Prepare (= aimed at a cue: ⌥-click or a tile's bottom strip; the stage shows PREVIEW) and Live / Perform (= aimed at the wall: a tile's top, or the side panel's ⇄). To set it from a script: `useStore.getState().setAim('cue' | 'wall')`. Looks are gone.

> **Status: no blocks queued** (2026-10-12: B1–B7 all passed and are
> retired; the perf pass was re-verified on screen at 18:10–18:35 —
> 15 effects at 60 fps, continuity, TAKE fade on the monitor, in-app GPU
> timing, knob→submit p95 16.7 ms, app idle CPU 28.9 → ~18 %). Collects every test that needs the
> engine window **visible, in front, and nobody touching the Mac**: fps gates,
> screen-recorded flash checks, window screenshots. Xander says "I'm AFK",
> one agent runs all blocks below in order, fills in each block's
> **Results**, commits, and reports. Agents with screen-bound tests **append a
> block** (template at the bottom) instead of asking Xander for their own
> session.

## Why these can't run while Xander works

- **macOS throttles a covered window.** The engine's swapchain drops to ~30
  fps when its window is behind another one, so a `perf` frame-interval p95
  reads ~33 ms even for a plain `videoClip` scene (measured 2026-10-12). A
  fully hidden window switches to the offscreen path instead — also not the
  number the projector sees.
- **Recordings are screen captures.** The engine has no recording path and the
  WS `preview` channel (~15 fps) is too slow for flash checks (it misses
  7–8 Hz strobes; see [../reference/effects-library.md](../reference/effects-library.md)),
  so flash gates record the window with ffmpeg avfoundation at 60 fps —
  whatever is on top of the window gets recorded.

## Before Xander leaves (≈ 3 min, Xander still at the Mac)

1. **Power:** plug in the charger (battery can throttle the GPU), Low Power
   Mode off (`pmset -g | grep lowpowermode` → 0).
2. **Quit the WZRD app** and any other GPU-heavy app (they share the GPU and
   skew fps). Check nothing holds the gate ports: `lsof -i :9177 -i :9123`.
3. **Fresh release build** of the engine every block uses:
   `cd render-core && cargo build --release` (other agents edit render-core
   — note `git log -1 --oneline` + `git status --short render-core` in the
   Results so numbers are attributable).
4. **Clean desktop:** leave a normal desktop Space with **no full-screen app**
   on it (engine windows open on the current Space), and hide every other
   app (click the desktop, ⌥⌘H). The terminal running the agent may be hidden
   too — hidden apps keep running.
5. **Smoke check (≈ 1 min):**
   `caffeinate -dims uv run python scripts/fx_gate.py run videoClip --bench projects/fx-bench`
   → `test_results/fx_gate/run.json` must show `videoClip.live.interval_p95`
   ≈ 16.7–17.5 ms, and a frame of `test_results/fx_gate/rec_videoClip.mp4`
   (`ffmpeg -ss 4 -i … -frames:v 1 x.jpg`, then look at it) must show the
   seven clips, not another window. If either fails, fix that before Xander
   leaves — `scripts/winbounds.swift --front` activation is untested.
6. **Accessibility for synthetic input (B2):** the runner's terminal (c11)
   must be allowed in System Settings → Privacy & Security → Accessibility —
   B2 clicks, drags and resizes the app. Check:
   `osascript -e 'tell application "System Events" to get size of window 1 of process "Finder"'`
   prints a size, not an error (Finder needs a window open). Only Xander can
   grant it.
7. Xander leaves. Start **one** `caffeinate -dimsu -t 10800 &` for the whole
   run — wrapping single commands isn't enough: on 2026-10-12 the screen
   locked in a gap between commands and every later recording captured the
   lock screen (nothing can unlock it unattended). Also check System
   Settings → Lock Screen → "Turn display off" / screensaver are long.

## Runbook

Run the blocks in order; total budget is the sum of their durations. Each
block is self-contained: preconditions, command, pass criteria, where results
go, what to do after. If a block fails, record it and **move on** — the
point is one sitting.

| Block | Owner | Duration | What it proves |
|---|---|---|---|
| B8 | operator-UI sprint 2026-10-14 | ≈ 10 min | the native preview follows resized/swapped panels; Perform layer × deletes |
| B9 | Studio plan P1/A2 (2026-10-15) | ≈ 6 min | a HAP file plays natively in the Studio monitor while LIVE holds 60 fps; leaving Studio frees its decoder |
| B10 | groups + merged regions | ≈ 10 min | deck pointer drags work in the Tauri webview; a merged group clip shows on the native preview and the output window; a group-made TextureFlow draft lands aligned in its box |
| B12 | Stylize footage effects | ≈ 12 min | the 14 footage effects hold 60 fps on seven clips and stay under the flash cap |
| B11 | clip decks | ≈ 2 min | a real Finder drag highlights and lands on the row under the cursor (native drop coordinates) |
| B13 | DXV clips | ≈ 10 min | a dropped DXV and an mp4 beside its `.mov` play at once; trim, bounce, reverse, free-run, TAKE, Relink and `clip.energy` work on a DXV |
| B14 | Crowd CR6 | ≈ 5 min | a dial, fader and mute on one layer inside a playing piece work through the real shell's commands, and survive a webview reload |
| B15 | Crowd feeds + overlay | ≈ 10 min | a piece swap through a reader holds 60 fps with no flash on the real output window, and the QR stays up and decodes through brightness 0 and KILL |
| B16 | shader memory Phase 4 | ≈ 12 min | `reactionDiffusion`, `orbiters`, `stoneCells` hold 60 fps under the flash cap; a bake landing and an `effect()` edit's re-bake never blink the output; Clear / TAKE keep or restart their state |
| B17 | surface-map trio | ≈ 6 min | the map picker's thumbnails load in the real Tauri webview; riding `map_amount` 0→1 on seven layers holds 60 fps on the output window with no flash |
| B18 | ISF shader ports | ≈ 15 min | the 11 ported effects hold 60 fps on the real output and stay under the flash cap; `noiseResolve`'s kick ring stays partial on real decaying onsets |
| B19 | `surfaceFluid` | ≈ 6 min | the kick-blown wall fluid holds 60 fps on the real output with real kicks, and stays under the flash cap |
| B20 | Wall correction master | ≈ 6 min | the Masters panel's Wall fader fits the bank, moves the Design room's wall preview and the output window live, never touches the alignment patterns, and is back after a show switch |
| B21 | TAKE sends the press | ≈ 5 min | a dial moved and a tile cued while a bar-quantized TAKE waits stay on the draft and show on PREVIEW at once; the wall gets what the draft held at the press; a BLACKOUT pressed during the wait stays black after the landing |
| B22 | growth effects on the real output | ≈ 8 min | `growthBloom` / `growthReveal` probe green or yellow; 60 fps output recordings of Beat at 2/bar and Hit under a real kick read ≤ 2.5 flashes/s; live p95 ≈ 16.7–17.5 ms |
| B23 | projector swapchain at 1 frame | ≈ 6 min | at the new 1-frame queue, `videoClip` and `kaleido` on 5 clip regions hold live interval p95 ≤ 17.5 ms with dropped frames no worse than the old 2-frame queue (`WZRD_FRAME_LATENCY=2`) |
| B24 | agents deliver into decks while the operator fires | ≈ 5 min | `add_to_deck` arrivals (paths, a generator, a job id) appear as NEW tiles + a tab count within ~2 s while a clip plays on the wall, nothing switches or plays, the first click clears NEW; `file_effects` shows an `agent` picker section |
| B26 | one Show room: a dry run + triage by keys | ≈ 15 min | a 10-minute mix of fires, cues and TAKEs never needs another room or a mis-fire; 8 agent arrivals triaged by ←/→/⏎/⌫ alone, eyes on the stage; a wall dial ridden never arms TAKE and survives a restart |
| B27 | rows are layers: + New layer, two layers on one region, auto-pilot, an old show | ≈ 10 min | a new layer lands on the wall dark and lights on its first fire with no TAKE; two layers on one region fire at once and add up on the output; a Next auto-pilot row steps through 3 clips on the wall with no hitch and never plays the NEW one; a removed layer's row stays with its clips |
| B28 | review sweep 2026-11-07: the fixes no browser seat could see | – | the FX stack shows a layer's real dial values and they don't snap back; 1–9 fire the row just aimed; held keys act once; the preview's `preview.present` spikes are gone with no tearing; Save-as keeps the UI live |
| B25 | FX stack + per-stage bypass in the real shell | ≈ 5 min | clip → kaleido → lightTrails built from the stack; bypassing the middle card on the wall changes the wall within a frame with no hitch; removing it keeps the clip playing through lightTrails |
| B29 | a cue opens the draft + Clip mode menu | ≈ 4 min | a cue-strip click on the LIVE tile shows PREVIEW drawing with nothing changed or removed; the strip never removes a cue; Master caps at 150 %; the CLIP label's mode menu works |
| B30 | row header ■ stop, aim outline, N fx jump | ≈ 4 min | ■ fades out over CLIP on both legs (cut only on a 2+ effect chain, expected); outline red on the wall, cyan on a cue; N fx opens the stack scrolled to the dials |
| B31 | row header: rename, lights chip, drag to reorder | ≈ 5 min | a rename on the wall sticks everywhere and survives a restart; the lights chip edits the target on the wall; a row drag reorders without arming TAKE and ⌘Z puts it back |
| B32 | tile top on a LIVE clip retriggers; the cue-side stop | ≈ 4 min | the top of a LIVE tile restarts the clip on the wall (no stop, no black frame), the draft runs on; the row header ■ aimed at the cue cues a stop that TAKE fades out; auto-pilot doesn't step on a retrigger |
| B33 | perf sweep 2026-11-08 | ≈ 12 min | the virtual-display numbers hold on a real HDMI projector (played set ≤ 0.5 drops/s, release steady ≤ 2/min); fires, TAKEs, bake effects and cold probes show no hitch on the wall |
| B34 | level-up fixes FX2 (2026-11-10) | ≈ 5 min | the rebuilt app starts its hub without the removed `islands` install option; `mossBloom`'s new Surface dials show in the inspector and its `map_amount` ride holds 60 fps with no flash |
| B35 | level-up fixes FX3 (2026-11-10) | ≈ 10 min | FLASH + BLACKOUT in every order end where the master started; the ✦ picker swaps only on its own row's layer; Delete refuses an effect used as a stage or master effect; a refused wall edit leaves TAKE unlit |
| B36 | the crowd stays down (2026-11-12) | ≈ 10 min | a TAKE never raises a turned-down Crowd layer; the Crowd fader over the piece rows holds through piece changes |
| B37 | UI freeze hunt: the desk, debug vs release (2026-11-13) | ≈ 15 min | the stall recorder's lines name every desk freeze of a played set and a real-pointer pass; release shows fewer and shorter stalls than debug |
| B38 | UI freeze hunt: window switches, the 2 s beat, the stage at 60 Hz (2026-11-13) | ≈ 15 min | switching apps over the main window costs the wall no frame; the 2 s beat of dropped output frames goes away with the display watcher off (or doesn't); `WZRD_UI_HZ=60` costs the output nothing |
| B39 | LED link (2026-11-13) | ≈ 15 min | the link setting survives an app restart and a project switch; the lamp follows the engine; `ledctl`'s simulator follows the wall; a TAKE made with OUTPUT off crossfades on the LEDs |
| B40 | Update thumbnail on a deck tile (2026-11-19) | ≈ 5 min | a tile's own picture re-takes from its clip or generator alone (no layer effects, no masters), on WALL and on PREVIEW, without the wall flickering; a duplicate keeps its own picture; Reset goes back to the shared one |
| B41 | Region edits fade, Live effects land at 0, memory chains (2026-11-19) | ≈ 5 min | a layer's region change fades over the clip-fade master on the wall; an effect added in Live shows no frame at full; a generator plays under lightTrails without a refusal or a crash |
| B42 | Tiles and re-runs from another show's wall (2026-11-20) | ≈ 8 min | a tile copied from fey shows ⚠ in pannenhuis and its modal fixes it; "More like this" on a fey clip renders on the open show's surface and maps, and asks when the show lacks an input |
| B43 | Operator window: in and out of fullscreen (2026-11-20) | ≈ 2 min | ⌃⌘F, the View menu item and the green button each enter and leave fullscreen, repeatedly; the projector keeps playing |
| B44 | Stale knob overrides cleared at show open (2026-11-20) | ≈ 2 min | opening fey drops the `session.json` overrides of removed generator tiles and layers; the kept ones still hold their values |
| B45 | Blurred reads: the `soft-reads` baseline, and a blurred effect in the app (2026-11-20) | ≈ 8 min | the perf gate records the `soft-reads` baseline on a quiet machine; a bloom on a clip layer sweeps without steps, stays in the clip's box and holds 60 Hz |
| B46 | depth tuning (2026-11-23) | ≈ 8 min | show setup's Depth step works in the Tauri webview (drag, live pictures, lock-in), and the wall picks the tuned depth + relief up without a restart |
| B47 | agent deck delivery (2026-11-23) | ≈ 4 min | an agent's tuned generator variations land as separate NEW tiles with their own pictures and play their own dials |
| B48 | live seamless loops (2026-11-23) | ≈ 8 min | a clip set to Seamless loops on the wall with no jump, its Fade dial visibly changes the blend, and an old baked `_seamless.mov` slot moves back to its file |

### B12 — Stylize footage effects: fps and flash on screen

**Owner:** the 14 footage effects, [../reference/effects-library.md](../reference/effects-library.md). **Duration:** ≈ 12 min.

**Preconditions:** `projects/fx-bench` (scratch), release build of `render-core`.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    uv run python scripts/fx_gate.py run --bench projects/fx-bench --out test_results/fx_gate_footage filmGrade gradientMap inkLines toonCel isoLines solarize hueIsolate halftone engrave riso glyphs stainedGlass streak

**Pass criteria:** per effect in `test_results/fx_gate_footage/run.json`: live `interval_p95` ≤ 17.5 ms, 0 dropped, flashes/s ≤ 2.5. Off-screen already measured: all green on the engine's own probe, all ≤ 3.7 ms for a full 1080p layer.

**Results:** _(filled by the runner)_

**After the run:** record the outcome in effects-library.md's gates section, delete this block. A flash fail on `riso` or `filmGrade` points at their grain; on the rest, report it.

### B8 — operator-UI sprint (2026-10-14): panel layout × native preview, Perform delete

**Owner:** the 2026-10-14 operator-UI feedback sprint — resizable/swappable
panels and Perform mixer delete ([operator-ui.md](../reference/operator-ui.md)
"Panel layout", "Layer delete"). Both were verified in the browser seat
only; the native underlay is invisible there. (Wheel-on-fader removal needs
no screen: `ui/Fader.tsx` has no wheel listener.) **Duration:** ≈ 10 min.

**Preconditions:** `projects/fixture-a` exists (else
`uv run python wzrd-app/scripts/fixture_projects.py`). Work on a copy so
the fixture's scene and layout stay clean.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    rm -rf projects/b8 && cp -R projects/fixture-a projects/b8 && rm -f projects/b8/ui_layout.json
    export B=test_results/afk-b8 && mkdir -p $B
    (cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/b8/scene.json pnpm tauri dev > ../$B/app.log 2>&1 &)
    until grep -q "preview underlay installed" $B/app.log; do sleep 1; done; sleep 5
    source .claude/skills/afk-session/scripts/appenv.sh
    sidebyside
    # 1. Perform: unlock, drag the side column 200 px left, then swap stage/side.
    room live
    js "import('/src/ui/layoutStore.ts').then(m=>(m.setLayoutLocked(false),'ok'))"
    shot b8-perform-before
    js "(()=>{const e=[...document.querySelectorAll('[class*=cursor-col-resize]')].pop();const r=e.getBoundingClientRect(),o={bubbles:true,pointerId:1,isPrimary:true,buttons:1,clientY:r.top+200};e.dispatchEvent(new PointerEvent('pointerdown',{...o,clientX:r.left+4}));for(const d of [50,100,150,200]){window.dispatchEvent(new PointerEvent('pointermove',{...o,clientX:r.left+4-d}))}window.dispatchEvent(new PointerEvent('pointerup',{...o,buttons:0,clientX:r.left-196}));return 'ok'})()"
    sleep 1; shot b8-perform-resized
    js "import('/src/ui/layoutStore.ts').then(m=>(m.setPaneOrder('perform.cols',['side','main']),m.notifyLayout(),'ok'))"
    sleep 1; shot b8-perform-swapped
    # 2. Prepare: resize the left column (the surface map's native slot must follow).
    room design
    js "(()=>{const e=[...document.querySelectorAll('[class*=cursor-col-resize]')][0];const r=e.getBoundingClientRect(),o={bubbles:true,pointerId:1,isPrimary:true,buttons:1,clientY:r.top+200};e.dispatchEvent(new PointerEvent('pointerdown',{...o,clientX:r.left+4}));window.dispatchEvent(new PointerEvent('pointermove',{...o,clientX:r.left+124}));window.dispatchEvent(new PointerEvent('pointerup',{...o,buttons:0,clientX:r.left+124}));return 'ok'})()"
    sleep 1; shot b8-prepare-resized
    # 3. Perform delete (DESIGN): rows before / after clicking the first row's ×.
    room live
    js "document.querySelectorAll('[aria-label^=\"Delete \"]').length" > $B/rows-before.txt
    js "(document.querySelector('[aria-label^=\"Delete \"]').click(), 'ok')"; sleep 2
    js "document.querySelectorAll('[aria-label^=\"Delete \"]').length" > $B/rows-after.txt
    cat projects/b8/ui_layout.json > $B/ui_layout.json

**Pass criteria:** in `b8-perform-resized`, `-swapped` and
`b8-prepare-resized` the live picture fills the monitor / surface-map frame
exactly: no offset, no stale strip, no picture leaking under another panel.
`ui_layout.json` has `perform.cols/side` ≈ 516 and `order.perform.cols =
["side","main"]`. `rows-after.txt` is one less than `rows-before.txt`
(the deck is on DESIGN after load). If the `cursor-col-resize` selector
misses, record "selector drift" and move on.

**Results:** _(filled by the runner)_

**After the run:** delete `projects/b8`. Pass → delete this block and its
runbook row. A misplaced native picture is a `notifyLayout()` gap — see the
operator-ui.md trap on NativeSlot moves.

---

### B9 — Studio plan P1/A2 (2026-10-15): the Studio monitor plays HAP natively, LIVE holds 60 fps

**Owner:** [studio-content-library.md](studio-content-library.md) P1 (the
engine's `preview.file` source, reference: render-engine.md §1b "Studio
file preview") + A2 (the Studio room). The bench (`studio-preview`) proved
the cost windowless; the underlay picture itself is invisible to the
browser seat and to webview screenshots. **Duration:** ≈ 6 min.

**Preconditions:** `projects/fixture-a` with HAP clips in
`generated/` (else `uv run python wzrd-app/scripts/fixture_projects.py`);
the hub may or may not be running (the app attaches or spawns it).

**Commands** (repo root, wrapped in `caffeinate -dims`):

    export B=test_results/afk-b9 && mkdir -p $B
    (cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/fixture-a/scene.json pnpm tauri dev > ../$B/app.log 2>&1 &)
    until grep -q "hub: up" $B/app.log; do sleep 1; done; sleep 5
    source .claude/skills/afk-session/scripts/appenv.sh
    sidebyside
    G=$PWD/projects/fixture-a/generated; CLIP=$(ls $G/*.mov | head -1)
    curl -s -X POST localhost:8787/api/roots -d "{\"path\":\"$G\"}" > /dev/null
    room studio
    js "import('/src/state/studio.ts').then(async m=>{await m.openDir('$G');m.useStudio.getState().setMonitor('$CLIP');return 'ok'})"
    sleep 4; shot b9-studio-monitor
    rpc preview.snapshot '{"width":480}' > $B/snapshot.txt    # leg must read "file"
    snap > $B/perf-studio.txt                                  # LIVE, engine window presenting
    grep "file preview" $B/app.log > $B/file-preview.log
    room live; sleep 3
    grep "file preview" $B/app.log >> $B/file-preview.log      # must end with "file preview closed"
    curl -s -X POST localhost:8787/api/roots/remove -d "{\"path\":\"$G\"}" > /dev/null

**Pass criteria:** `b9-studio-monitor.png` shows the clip moving image in
the Studio monitor (top right), fitted inside the frame with black bars, no
offset. `snapshot.txt` has `"leg": "file"`. `perf-studio.txt`:
`presenting: true`, `interval_p95` ≤ 17.5 ms (60 fps with the monitor
playing). `file-preview.log` ends with `file preview closed`. If `room
studio` doesn't switch (module-instance drift), click the Studio tab:
`js "document.querySelector('button[title^=\\\"Make, browse\\\"]').click()"`.

**Results:** _(filled by the runner)_

**After the run:** pass → delete this block and its runbook row, and drop
"on-screen check owed" from the Studio plan's P1/A2 pointers. A picture in
the wrong place is a `notifyLayout()` gap (operator-ui.md traps).

---

### B10 — groups + merged regions: what only the real shell shows

**Owner:** the groups / `merge: true` work ([operator-ui.md](../reference/operator-ui.md)
"Groups", deck rows; [render-engine.md](../reference/render-engine.md) §2.1/§2.2).
Browser seat and unit tests covered the logic; three things were not seen in
the real shell. **Duration:** ≈ 10 min.

**Preconditions:** `projects/fixture-a` with HAP clips in `generated/` and a pack
with at least one group of two or more regions (⇧-click regions on the Show
stage → "Group N regions…", or `identity.setGroups` over the engine WS), and a layer
on that group as one surface ("+ New layer", tick the group's preset). The hub is up and
`TEXTUREFLOW_BACKEND` is set (a draft costs a few cents on Modal, $0 local).

**Commands** (repo root, wrapped in `caffeinate -dims`):

    export B=test_results/afk-b10 && mkdir -p $B
    (cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/fixture-a/scene.json pnpm tauri dev > ../$B/app.log 2>&1 &)
    until grep -q "hub: up" $B/app.log; do sleep 1; done; sleep 5
    source .claude/skills/afk-session/scripts/appenv.sh
    sidebyside; room show
    # 1. Pointer drags in the webview: dispatch pointerdown/move/up (from
    #    ui/media/pathDrag.ts) on a deck slot, then on another row's slot, then
    #    on a deck tab; read decks.json back after each.
    js "..."     # drag slot -> the group layer's row; slot -> another layer's row; tab reorder
    cat projects/fixture-a/decks.json > $B/decks-after-drags.json
    # 2. Merged group clip: fire a slot on the group layer's row, wait 2 s.
    shot b10-group-preview     # native preview + output window, both
    # 3. Group draft: Studio Render panel, Made for = the group, one TextureFlow
    #    draft; open the result in the monitor over the group's box.
    room studio; shot b10-group-draft

**Pass criteria:** all three drags change `decks.json` as expected (slot moves
to the target `layer:<id>` row, tab order changes); the group
clip is one continuous image spanning every member region (not one copy per
region) on both the preview and the output window, with no seam where regions
meet; the draft, placed in the group's box, lines up with the surface (same
outline as the members' union, no shift or stretch). Fail = a drag does
nothing (WKWebView swallowing events: check `draggable` crept in), or the
clip tiles per region, or the draft is offset (box rule drift between
`pack::native_aspect_box` and `provenance.group_box`).

**Results:** _(filled by the runner)_

**After the run:** pass -> delete this block and its runbook row. Fail -> file
the cause in operator-ui.md traps.

---

### B11 — clip decks: a real Finder drop lands on the row under the cursor

**Owner:** clip decks ([operator-ui.md](../reference/operator-ui.md) "Clip decks").
**Duration:** ≈ 2 min. Everything else about the drop was tested with `tauri://drag-*`
events emitted in the webview. Those carry a position the test chose, so only this
checks the native coordinates: wry reports NSView points (read in its source, so
`useFileDrop` doesn't divide by devicePixelRatio).

**Preconditions:** `pnpm tauri dev` up on a show with at least three rows, Prepare's
Clips drawer open, a Finder window with three short videos.

**Commands:** needs a real drag (`CGEvent` mouse-down on the Finder selection, drag,
mouse-up): first hover over each row without releasing and screenshot, then drop on the
third row.

**Pass criteria:** the highlighted row is always the one under the cursor, at the top and
bottom of the window and on a Retina and a non-Retina display. The clips land on the third
row, "converting…" then a thumbnail, `<name>.mov` beside each source.

**Results:** _(filled by the runner)_

**After the run:** delete this block. If the row is off by a factor of 2 or mirrored
vertically, the fix is in `useFileDrop.ts`.

### B13 — DXV clips on the real wall: drop, play, TAKE

**Owner:** the DXV work ([render-engine.md](../reference/render-engine.md) §2.4, [mcp-server.md](../reference/mcp-server.md) "Playable clips"). **Duration:** ≈ 10 min.

**Why here:** the decoder, staging and reuse are tested offscreen and through the hub (`cargo test dxv video`, `test.py clip_import`, `perf_gate.py clips-7-dxv`). What only the real shell shows is the drop itself and the controls on a DXV in Design and Live.

**Preconditions:** the app rebuilt on the current tree (`touch wzrd-app/src-tauri/src/lib.rs`), hub restarted, a test show open. Files: `~/Visuals/final_dewata_renders/artistic/TextureFlow_00011.mov` (raw frames), `~/Visuals/AnimateDiff/Mutation/` (mp4s with a `.mov` beside each), any 1186-wide DXV.

**Commands:** through the browser bridge (`localhost:1420`, `operator-ui.md`), import a raw-frame DXV, a non-16-width DXV and one `Mutation/*.mp4` into a deck with `importFiles`, then play each in Design, TAKE to Live, and on one of them set a trim, bounce, reverse rate and free-run, Relink after a move, and point a `clip.energy` driver at it. Screenshot each state with the window in front.

**Pass criteria:** the DXVs play at once with no job and no new file; a straight, unsheared picture; the mp4 plays its `.mov` with the toast "Using existing <name>", no job, `.mov` mtime unchanged; each control behaves as on HAP; no `frame … skipped` in the log; `perf` stale stays 0.

**Results:** _(filled by the runner)_

**After the run:** delete this block.

### B14 — Crowd CR6: per-layer controls inside a piece, through the real shell

**Owner:** Crowd's CR6 ([crowd-live-gigs.md](crowd-live-gigs.md), [operator-ui.md](../reference/operator-ui.md) "Feeds in the app"). **Duration:** ≈ 5 min.

**Why here:** every control was driven in a browser seat against a windowless engine, on rendered pixels. What that can't reach: the Tauri path of `param_override` with its `feed` argument, `last_payload('feeds')` from the shell's snapshot, and a fader drag staying smooth on the main thread with the output window up.

**Preconditions:** the app rebuilt on the current tree (`touch wzrd-app/src-tauri/src/lib.rs`), a test show open whose regions include the ones the piece names, the Show room aimed at the wall (fire a tile), the feed section under the deck rows, output on (`WZRD_OUTPUT=window`).

**Commands** (repo root, wrapped in `caffeinate -dims`): add a reader to the draft and TAKE (`upsert_layer` with `{ "id": "feed_crowd", "select": { "all": true, "merge": true }, "effect": "videoClip", "params": { "image": { "feed": "crowd" } } }`), then over a raw WS on :9123 `feed.cue` a two-layer piece of still images on two regions and `feed.go {fade_s: 0, quantize: "now"}`. Through `POST /cmd/webview_eval` on the debug port, call `pinFeedLayer` from `/src/state/actions.ts` for one layer's `gain`, `@opacity` and `@mute`, and reload the webview once with the piece playing.

**Pass criteria:** `feed.get` shows each write in `overrides`; `preview.snapshot` shows that layer change and the other not; the section is back after the reload with the same values; `perf` stale stays 0. By hand when Xander is back: drag a dial in the section with the wall up and watch it follow.

**Results:** _(filled by the runner)_

**After the run:** delete this block.

### B15 — Crowd: a feed and the QR overlay on the real output window

**Owner:** Crowd ([crowd-live-gigs.md](crowd-live-gigs.md) next steps, [render-engine.md](../reference/render-engine.md) §2.11, §2.13). **Duration:** ≈ 10 min.

**Why here:** feeds and the overlay have only been judged on windowless engines and `preview.snapshot`, and the Live and Design monitors don't show the overlay at all. What that can't reach: frame pacing on a real swapchain during a multi-layer swap, and the final pass as the projector sees it.

**Preconditions:** the app rebuilt on the current tree (`touch wzrd-app/src-tauri/src/lib.rs`), a test show open, a reader TAKEn as in B14, output on (`WZRD_OUTPUT=window`), and a QR PNG from `make_qr` in `crowd/conductor/crowd_conductor/surface.py` at the test gig's URL. Two pieces of 3+ layers with HAP clips (`render-core/perf/.media`).

**Commands** (repo root, wrapped in `caffeinate -dims`): over a raw WS on :9123, using `Rpc` from `scripts/feed_ws_check.py`: `overlay.set {on: true, image, x: 0.7, y: 0.1, size: 0.25, opacity: 1}`; `feed.cue` + `feed.go {fade_s: 3}` of piece A, wait 10 s, then piece B, recording the output window at 60 fps through the swap (recipes in the `afk-session` skill). `master.set` brightness to 0, screenshot the output window; restore; `feed.go {id: null, fade_s: 0, quantize: "now"}`, screenshot; `overlay.set {on: false}`.

**Pass criteria:** `perf` stale 0 and frame times inside budget across both swaps; no flash or black frame in the recording; `cv2.QRCodeDetector` decodes the URL from both screenshots; the wall is dark after KILL except the QR, which is gone after `on: false`. By hand when Xander is back: scan with a phone.

**Results:** _(filled by the runner)_

**After the run:** delete this block.

### B16 — shader memory Phase 4: sim steps, slots, bakes on the real output

**Owner:** shader-memory Phase 4 ([render-engine.md](../reference/render-engine.md) §2.4 "Memory" steps + scale, "Slots", "Bakes"; effects in [effects-library.md](../reference/effects-library.md)). **Duration:** ≈ 12 min.

**Why here:** all three were proven windowless (unit tests, `--still` films, the bench). What that can't reach: frame pacing on a real swapchain, flash on the recorded window, and the operator's Clear / TAKE on a real layer.

**Preconditions:** `projects/fx-bench` (scratch), `projects/fey`, a release build of `render-core`; the app rebuilt on the current tree (`touch wzrd-app/src-tauri/src/lib.rs`), output on (`WZRD_OUTPUT=window`).

**Commands** (repo root, wrapped in `caffeinate -dims`):

    uv run python scripts/fx_gate.py run --bench projects/fx-bench --out test_results/fx_gate_phase4 reactionDiffusion orbiters stoneCells

Then in the app with `fey` open, over a raw WS on :9123 (`Rpc` from `scripts/feed_ws_check.py`): put `stoneCells` on every region of the design leg (`scene.load`), wait for its bake (`effect.describe` + 20 s), TAKE (`promote`), and record the output window at 60 fps for 20 s while sending one `effect.upsert` of `stoneCells` whose only change is a constant in `effect()` (e.g. its `gain` multiplier ×1.01) and TAKE again. Then the same layer with `reactionDiffusion`: wait 10 s, `layer.clearMemory`, wait 5 s, TAKE after a dial tweak. Then `orbiters`: same as `reactionDiffusion`.

**Pass criteria:** `test_results/fx_gate_phase4/run.json`: live `interval_p95` ≤ 17.5 ms, 0 dropped, flashes/s ≤ 2.5 per effect. The `stoneCells` recording: `wzrd.check_frames` finds no black or empty frame across the edit and both TAKEs (the old bake draws until the new one lands). `reactionDiffusion`: growth restarts from seeds after Clear and is still there after the TAKE. `orbiters`: comets re-seed after Clear and keep moving through the TAKE. Screenshots of each into `test_results/fx_gate_phase4/`.

**Results:** _(filled by the runner)_

**After the run:** record the numbers in effects-library.md's gates section and the effects' rows; a blink on the `stoneCells` edit is an engine bug (§2.4 "Bakes"); delete this block.

### B17 — surface-map trio: the picker in the real shell, a ride on the output

**Owner:** the 2026-11-04 effect sweep ([effects-library.md](../reference/effects-library.md) "Authoring conventions", the trio; [operator-ui.md](../reference/operator-ui.md) "Map picker"). **Duration:** ≈ 6 min.

**Why here:** the picker was seen only in Chrome against a stub server, and the trio's cost was benched windowless (`surface-maps*`: +0.2 ms for five regions at full strength). Not reached: the Tauri asset protocol for the thumbnails, and frame pacing + flash on a real swapchain while the fader moves.

**Preconditions:** `projects/fey`, the app rebuilt on the current tree (`touch wzrd-app/src-tauri/src/lib.rs`), output on (`WZRD_OUTPUT=window`).

**Commands** (repo root, wrapped in `caffeinate -dims`): open `fey` in the app; over a raw WS on :9123 (`Rpc` from `scripts/feed_ws_check.py`) put `neon` (`map_mode` 1) on every region of the design leg with a deck clip, TAKE, screenshot the inspector (the `map` row must show thumbnails), then record the output window at 60 fps for 12 s while sending `param.set {layer, param: "map_amount", value, leg: "live"}` from 0 to 1 in 60 steps over 6 s and back (the knob path: no rebuild).

**Pass criteria:** the inspector screenshot shows map thumbnails (not broken images); `perf` interval p95 ≤ 17.5 ms during the ride; `wzrd.check_frames` flashes/s ≤ 2.5 on the recording. Files into `test_results/afk_b17/`.

**Results:** _(filled by the runner)_

**After the run:** a broken thumbnail is the asset scope in `src-tauri` (operator-ui.md "Map picker"); record the numbers in effects-library.md; delete this block.

### B18 — ISF shader ports: fps + flash on the real output

**Owner:** the 11 ISF ports ([effects-library.md](../reference/effects-library.md) "Generators" †, "Patterns", `noiseResolve` under "Trails & memory"). **Duration:** ≈ 15 min.

**Why here:** each was measured windowless only (`render-core --still` cost on `fey`, `fx_video` films with audio pinned). Not reached: frame pacing and flash rate on a real swapchain, and `noiseResolve`'s kick ring under real decaying onsets (pinned onsets made its scramble cover the whole region).

**Preconditions:** `projects/fx-bench` (scratch), a release build of `render-core`, the effects committed or present in `library/effects/`; for the last step the audio server (the app starts it; for a bare engine `cd ~/Documents/GitHub/Realtime_PyAudio_FFT && make start`) playing music with a clear kick.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    uv run python scripts/fx_gate.py run --bench projects/fx-bench --out test_results/fx_gate_isf matrixRain jewelVortex solarFlare rippleLattice easedBars hexPipes ledGrid lavaFlow noiseResolve blueprintScan waveLines

Then, with music playing into the audio server: `render-core --scene` on a scratch copy of `fey` with `noiseResolve` on every region (clip `render-core/perf/.media/clip_0.mov`), record the window at 60 fps for 10 s into `test_results/fx_gate_isf/noiseResolve_kick.mp4`.

**Pass criteria:** `test_results/fx_gate_isf/run.json`: live `interval_p95` ≤ 17.5 ms, 0 dropped, flashes/s ≤ 2.5 per effect. `noiseResolve_kick.mp4`: `wzrd.check_frames` flashes/s ≤ 2.5 and the contact sheet shows partial static rings, not whole regions scrambling each beat.

**Results:** _(filled by the runner)_

**After the run:** record the numbers in the effects' rows in effects-library.md; a fail on fps → cut that effect's default cost dials; a whole-region scramble → shorten `noiseResolve`'s ring wake; delete this block and its row.

### B19 — `surfaceFluid`: fps + flash under real kicks

**Owner:** `surfaceFluid` ([effects-library.md](../reference/effects-library.md) "Surface"). **Duration:** ≈ 6 min.

**Why here:** measured windowless only (`render-core --still` on `fey`: ≈ 0.8 ms memory + 1.2–2.1 ms draw, full canvas: green), and with `trigger` Beat because `--still` pins onsets at 8 Hz. Not reached: the probe band, frame pacing on a real swapchain, and whether the kick's brightness swing (~1.56× mean in the stills at `background` 0.3) stays under the flash cap with real onsets.

**Preconditions:** `projects/fey`, a release build of `render-core`, the audio server (the app starts it; for a bare engine `cd ~/Documents/GitHub/Realtime_PyAudio_FFT && make start`) playing music with a clear kick at ~125 bpm.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    uv run python scripts/fx_gate.py probe --bench projects/fey surfaceFluid

Then `render-core --scene` on a scratch copy of `fey` whose only layer is `{"id": "fluid", "select": {"all": true, "merge": true}, "effect": "surfaceFluid", "params": {}}` (`--effects library/effects`), record the window at 60 fps for 10 s into `test_results/fx_gate_fluid/surfaceFluid_kick.mp4`.

**Pass criteria:** the probe band is green or yellow; the recording's `wzrd.check_frames` flashes/s ≤ 2.5; the contact sheet shows the wall resting dim and lifting softly on each kick, not strobing.

**Results:** _(filled by the runner)_

**After the run:** put the band and fps in `surfaceFluid`'s paragraph in effects-library.md; flashes over the cap → raise the default `background`; delete this block and its row.

### B20 — Wall correction master: the Wall fader in the real shell

**Owner:** v1 wall compensation ([wall-model.md](../reference/wall-model.md) "The inverse: Wall correction"). **Duration:** ≈ 6 min.

**Why here:** the engine, `--still` and `--simulate` are tested windowless (`test.py wall_model`), and the perf gate measured the projector pass; not reached: the six-fader Masters bank in the real webview, the native preview and the output window reacting live, and the restore on a show switch.

**Preconditions:** a project with a lit photo (`projects/fey`), `pnpm install` done, a release build.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/fey/scene.json pnpm tauri dev

In the Design room, open the Masters tab (side panel), surface slider on the wall model. Screenshot the app and the output window (`screencapture -l<window id>`, ids from `scripts/fx_gate.py`'s `winbounds_bin`) with Wall at 0 %, then drag Wall to 100 % and screenshot again. Turn on the grid test pattern in Align at 100 % and screenshot. Switch to another project and back (project switcher), open Masters.

**Pass criteria:** the six faders (Master, Sat, Speed, Audio, Clip, Wall) line up with no clipped labels; at 100 % the pale stone is visibly dimmer and coloured patches more neutral on both the native preview and the output window, black stays black; the grid pattern is identical at 0 % and 100 %; after the switch back Wall reads 100 % and `projects/fey/session.json` holds `"wallCorrection": 1.0`.

**Results:** _(filled by the runner)_

**After the run:** a layout problem → fix `components/MastersPanel.tsx`; set Wall back to 0 % on `fey`; delete this block and its row.

### B21 — TAKE sends the press: edits during the wait stay on the draft

**Owner:** two-leg TAKE ([render-engine.md](../reference/render-engine.md) §2.6 "A TAKE sends design as it stood at the press"). **Duration:** ≈ 5 min.

**Why here:** the engine half is pinned by `core::tests::a_take_sends_the_draft_as_it_was_at_the_press` and the UI half by a node harness; not reached: the real shell's timing (throttles, the bar wait, the output window, the native Design preview).

**Preconditions:** a fixture project with two clips on one row (`uv run python wzrd-app/scripts/fixture_projects.py`), a release build. Tempo slow enough to act inside a bar: set 60 BPM in the top bar first.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    cd wzrd-app && WZRD_OUTPUT=window pnpm tauri dev

With BAR quantize: cue clip 1 (⌥-click), press TAKE, and within the bar drag its dial far, screenshot PREVIEW (still inside the bar), then cue clip 2 on another row. Screenshot the output window and PREVIEW after the landing. Then TAKE again with BAR, and press B (BLACKOUT) inside the bar; screenshot the output after the landing.

**Pass criteria:** after the first landing the wall shows clip 1 without the dial move; clip 1's tile is LIVE and clip 2's CUED; dial moves during the wait show on PREVIEW at once, and clip 2 shows there as soon as it is cued, before the landing; TAKE is lit again. After the second: the output stays black.

**Results:** _(filled by the runner)_

**After the run:** a fail → `state/actions.ts::take` (UI) or `core/legs.rs` (engine); press B again to bring the wall back; delete this block and its row.

### B22 — growth effects: fps + flash on the real output

**Owner:** `growthBloom` / `growthReveal` ([effects-library.md](../reference/effects-library.md) "Surface"; plan [growth-fields.md](growth-fields.md)). **Duration:** ≈ 8 min.

**Why here:** measured windowless only: `render-core --still` on `fey` (a full-canvas layer costs what `videoClip` does), the app's probe (Bloom green, Reveal yellow, debug build), and 30 fps offscreen films through `check_flash` with synthetic audio (every play mode ≤ 1.5 flashes/s; Hit and Audio 0). Not reached: a real swapchain at 60 fps and real onsets.

**Preconditions:** `projects/fey` with its growth maps (`conditioning/growth_*.png`, present since 2026-11-05), a release build of `render-core`, the audio server (the app starts it; for a bare engine `cd ~/Documents/GitHub/Realtime_PyAudio_FFT && make start`) playing music with a clear kick at ~125 bpm.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    uv run python scripts/fx_gate.py probe --bench projects/fey growthBloom growthReveal

Then `render-core --scene` (`--effects library/effects`) on a scratch copy of `fey` whose only layer is `{"id": "g", "select": {"all": true, "merge": true}, "effect": "growthBloom", "params": {"play": 1, "speed": 2, "hold": 0}}`, record the window at 60 fps for 10 s into `test_results/fx_gate_growth/beat.mp4`; again with `"params": {"play": 3, "decay": 0.4, "trail": 0.6, "front": 0.15, "front_gain": 3, "gain": 2}` into `hit.mp4`.

**Pass criteria:** probe band green or yellow for both; each recording's `wzrd.check_frames` flashes/s ≤ 2.5; the Beat contact sheet shows the wall filling and clearing in growth order (not blinking whole), the Hit sheet thin rings travelling out from the seeds on each kick.

**Results:** _(filled by the runner)_

**After the run:** put the bands in the growth paragraph of effects-library.md; a flash fail → the caps in the shared `growth timing` block of both shaders (keep the copies identical); delete this block and its row.

### B23 — projector swapchain queues 1 frame: no stutter on a real window

**Owner:** `render-core/src/gpu.rs::PROJECTOR_FRAME_LATENCY` ([render-engine.md](../reference/render-engine.md) §4 #9). **Duration:** ≈ 6 min.

**Why here:** the swapchain went from 2 queued frames to 1 to cut ~17 ms of audio→wall latency. The perf gate runs offscreen with its own queue, so it cannot see this; only a real, visible window shows whether frames now miss vsync.

**Preconditions:** `projects/fixture-a` (5 HAP clips in `generated/`; rebuild with `uv run python wzrd-app/scripts/fixture_projects.py` if missing), a release build of `render-core`.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    rm -rf projects/fl-bench && cp -R projects/fixture-a projects/fl-bench
    WZRD_FRAME_LATENCY=2 uv run python scripts/fx_gate.py run --bench projects/fl-bench --out test_results/frame_latency/q2 videoClip kaleido
    uv run python scripts/fx_gate.py run --bench projects/fl-bench --out test_results/frame_latency/q1 videoClip kaleido
    rm -rf projects/fl-bench

Each engine log (`test_results/frame_latency/q*/run_*.log`) should carry `projector swapchain frame latency 2` for q2 only.

**Pass criteria:** for both effects in `q1/run.json`: `live.interval_p95` ≤ 17.5 ms and `live.dropped` ≤ q2's `live.dropped` + 2 (same for `live+design`). A fail → set `PROJECTOR_FRAME_LATENCY` back to 2 in `gpu.rs`, note the numbers in §4 #9 of render-engine.md, and tell Xander the shorter queue costs frames on this Mac.

**Results:** 2026-11-09 (sweep, not this block's procedure): fey with 10 layers + 5 master FX on a virtual 1080p60 display. Quiet: queue 1 → 3 drops/min, queue 2 → 1/min. Under two background x264 encodes: queue 1 → 14–35/min, queue 2 → 13–23/min (after the sweep's fixes, queue 1 → 3–26/min). Interleaved, 60 s each. Inconclusive: the queue barely matters next to GPU content. Kept at 1; run the block's own procedure to settle it.

**After the run:** a pass → delete this block and its row (the decision already sits in render-engine.md §4 #9); a fail → as above.

### B24 — agents deliver into decks while the operator fires (show-room phase 1b)

**Owner:** MCP agent shelves ([mcp-server.md](../reference/mcp-server.md) "Agent shelves") + deck UI ([operator-ui.md](../reference/operator-ui.md) "Clip decks"). **Duration:** ≈ 5 min.

**Preconditions:** the app running a fixture show with HAP clips (`uv run python wzrd-app/scripts/fixture_projects.py`), WZRD_OUTPUT=window, the Show room with one clip fired on the wall, at least one user generator and one user effect in `~/WZRD/effects`.

**Commands** (from Claude Code, wzrd MCP), screenshot the deck panel ~3 s after each:
1. `add_to_deck(items=["<fixture .mov A>", "effect:<generator id>"], topic="afk")` while the wall clip plays.
2. `add_to_deck(items=["<fixture .mov B>"], deck="Main")` (the operator's deck, shown or not).
3. A free job: `make_playable(video="<any small .mp4>", wait=false)` → `add_to_deck(items=["<its job id>"], topic="afk")`; `jobs(<id>)` after it finishes.
4. Click the "agent_afk" tab, click tile A once (it plays), then screenshot.
5. `studio_selection()`: its `deck.this` names tile A.
6. `file_effects(group="AFK test", effects=["<a user effect id>"])`, screenshot the picker, then `file_effects(…, remove=True)`. Delete the "agent_afk" tab and tile B by hand.

**Pass criteria:** after 1–3, a new tab "agent_afk" at the end of the tabs and "Main" show the arrivals with an amber dot each and "· N" on the tab, after the existing slots of the layer row lighting their region, else a DORMANT `clip_<region>` row (no column moved); the tab shown never changed and the wall clip kept playing untouched; the job's clip arrives when it finishes and `jobs` shows `filing.state: filed`. After 4, A's dot is gone and the tab count dropped by one. 5 names A. The picker shows an `agent`-marked "AFK test" section. No reload at any point.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row; a fail → note what didn't appear in `docs/TODO/backlog.md` (MCP server / deck UI) and tell Xander.

### B25 — FX stack: build a chain, bypass a card on the wall, remove it

**Owner:** show-room redesign phase 2 ([show-room-redesign.md](show-room-redesign.md), D6 + E2). **Duration:** ≈ 5 min.

**Preconditions:** the app running a fixture show with HAP clips (`uv run python wzrd-app/scripts/fixture_projects.py`), output window on (`WZRD_OUTPUT=window`), `kaleido` and `lightTrails` (a memory effect) in `~/WZRD/effects`. A fresh `pnpm tauri dev` after `touch wzrd-app/src-tauri/src/lib.rs` (the engine change is `render-core/`-only).

**Commands** (repo root, wrapped in `caffeinate -dims`): cue a clip on a region's row (⌥-click), then in the side panel: **+ Add effect** → Kaleido, **+ Add effect** → Light Trails. TAKE. Fire the same tile's top (the stack now shows the wall's layer, badge ON THE WALL). Click the kaleido card's **◉ on** (→ ○ off) and back, 4 times, recording the output window at 60 fps (`scripts/fx_gate.py` capture helpers) and watching `perf` (`uv run scripts/perf_gate.py --status` idle first). Then kaleido's ⋮ → **Remove**.

**Pass criteria:** the stack reads Source (the clip) · Kaleido · Light Trails (last: lights the wall); each bypass click changes the wall within ~1 frame, no frame over 16.7 ms work and no black frame in the capture; after Remove the clip still plays through Light Trails on the wall (its memory may restart), the stack shows Source · Light Trails, and the draft's stack matches after ⇄ to the cue.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row; a fail → note the step and symptom in `docs/TODO/backlog.md` (operator UI) and tell Xander.

### B26 — one Show room: a dry run with fires, cues and TAKEs, then triage by keys

**Owner:** show-room redesign phase 3 ([show-room-redesign.md](show-room-redesign.md), D1–D3, D8, D11). **Duration:** ≈ 15 min.

**Why here:** the aim, fire/cue, the stage following the aim, wall-dial saving and the triage keys were checked in a browser seat on a windowless engine (cue → TAKE → fire, a wall pin saved into the draft without arming TAKE, ←/→/⏎/⌫, ✦ generator cue, ⇧T). Not reached: the native stage flipping PREVIEW ↔ WALL in the real shell, the output window during a fire, focus and key handling in the Tauri webview, and whether one room invites mis-fires.

**Preconditions:** the fixture show (`uv run python wzrd-app/scripts/fixture_projects.py`) plus 8 clips filed by an agent into a new deck (`add_to_deck` with `topic="afk"`, or `--add-clip` ×8 then "+ Deck"), output window on.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    touch wzrd-app/src-tauri/src/lib.rs && cd wzrd-app && WZRD_OUTPUT=window pnpm tauri dev

1. Dry run, 10 min, never leaving Show: fire tiles (top), cue others (bottom strip / ⌥-click), TAKE (T) twice, CLEAR (⇧T) once, ride a wall dial on a fired layer, change a colour on the wall. Screen-record the app + output window at 60 fps.
2. Triage: click the "agent_afk · 8" tab, ⌥-click its first tile, then only ←/→/⏎/⌫ to cue, fire 2, cut 3, and ⇧T at the end.
3. Restart the app (project switcher → restart engine) and check the wall dial's value in the side panel.

**Pass criteria:** the stage shows PREVIEW while a cue is aimed and WALL after a fire, with no blank frame; the side panel badge reads ON THE WALL / CUED to match; no fire happened that wasn't a click on a tile's top or ⏎; TAKE pulsed only while something was cued and stayed dark while riding the wall dial; after 2 the deck has 5 tiles, 2 fired clips play, and nothing is cued; after 3 the dial holds its ridden value. Note any mis-fire and what was clicked.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row; a fail → note the step and symptom in `docs/TODO/backlog.md` (operator UI) and in show-room-redesign.md §7 "Mis-fire", and tell Xander.

### B27 — rows are layers: + New layer, two layers on one region, auto-pilot, an old show

**Owner:** show-room redesign phase 4 ([show-room-redesign.md](show-room-redesign.md), D4, D5, D9). **Duration:** ≈ 10 min.

**Why here:** every gate ran in a browser seat on a windowless engine (an old target-keyed `decks.json` mapped onto layer rows, a removed layer's dormant row, Next auto-pilot stepping a01 → a03 → a02 every 4 s loop with `asciiContour` kept and the NEW tile skipped, three layers on one region on the wall, the "+ New layer" popover making an auto group and landing on the wall dark, the stage's "lit by" menu, a generator on a plain row). Not reached: the native stage and the output window while auto-pilot swaps clips (clip fade, no blank frame), the row header's faders under a real pointer, and ⌘N in the Tauri webview.

**Preconditions:** a fresh fixture show (`uv run python wzrd-app/scripts/fixture_projects.py`: its `decks.json` is the old target-keyed shape), output window on. Note `projects/fixture-a/decks.json` before opening it.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    touch wzrd-app/src-tauri/src/lib.rs && cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/fixture-a/scene.json pnpm tauri dev

1. Open Show. Check the rows: one per layer (Facade Silk, Tower Embers, …), then dimmed DORMANT rows `Clip Main Facade` / `Clip Left Tower` / `Clip Base Wall` holding the old clips, then Unassigned.
2. ⌘N, untick one region, Create. Watch the output: nothing changes. Fire a clip from `Clip Main Facade` (its top), then drag `tf_a03` onto the new layer's row and fire it: both play on the output at once.
3. On `Clip Main Facade`: + Add effect `asciiContour` (FX stack), put 3 clips on the row, switch ⟳ on in its header (▾ → Play time: Seconds 3). Screen-record the app + output at 60 fps for 20 s.
4. Right-click the new layer's header → Delete layer, T (TAKE): its row stays, dimmed, with its clip.

**Pass criteria:** 1 maps every old clip to a row (none lost; diff `decks.json` against the note); 2's new layer adds no light until the fire, and its fire needs no TAKE; both clips visible on the output; 3 steps clip every loop with the effect on, no blank or black frame at the swaps in the recording, and the aim/side panel never moves on its own; 4 leaves a DORMANT row with its clip, and firing that clip brings the layer back.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row; a fail → the step and symptom in `docs/TODO/backlog.md` (operator UI), and tell Xander.

### B28 — review sweep 2026-11-07: the fixes no browser seat could see

**Owner:** the 2026-11-07 review sweep (bugs fixed across `wzrd-app/src/`, `src-tauri/`, `render-core/`, recorded in operator-ui.md and render-engine.md). Nothing ran on screen: the dev server was down during the sweep.

**Preconditions:** a fixture show (`uv run python wzrd-app/scripts/fixture_projects.py`), a layer with a non-default dial and one modulated dial (an `audio.onset` driver), output window on.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    touch wzrd-app/src-tauri/src/lib.rs && cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/fixture-a/scene.json pnpm tauri dev

1. Show: click the layer. The FX stack shows its real dial values, the modulated dial as a range with its mod chip, the row's modulation dot lit. Cue-drag a dial and release: no snap back. Drag a `step: 1` dial: whole numbers only. Move the picked effect up: its dials stay up.
2. Click another row's header, press 3: slot 3 of *that* row fires.
3. Hold B for 2 s, hold T, hold Tab: one act each. Open a popover, Esc: the aimed layer stays aimed.
4. Read the `perf` channel for 60 s with the preview visible (Debug room): `preview.present` p95 / max, and the spike log. Restart with `WZRD_PREVIEW_VSYNC=1` and repeat. Look at the preview for tearing.
5. Align: open Show setup over it, press arrows: the warp doesn't move.
6. Save-as the show: the UI stays responsive during the copy, then the fork opens. Capture a thumbnail on an effect (picker right-click).
7. Studio: grid tiles don't re-render on the 2 s poll (React profiler); restart the hub from the MCP lamp: job tiles and queue cards clear.

**Pass criteria:** each step as stated; in 4, the default run's `preview.present` max is under 5 ms and no spike names it, while the VSYNC run may show the old ~30 ms spikes; no tearing; the wall's pacing shows no repeated frames.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row; a fail → the step and symptom in `docs/TODO/backlog.md`, and tell Xander. If 4 tears or judders, the preview present-mode change is the suspect (`gpu.rs::preview_present_mode`).

### B29 — Show room: a cue opens the draft; the masters' Clip mode menu

**Owner:** the cue-opens-the-draft change ([../reference/operator-ui.md](../reference/operator-ui.md) "The Show room"). **Duration:** ≈ 4 min.

**Preconditions:** a fixture show (`uv run python wzrd-app/scripts/fixture_projects.py`) with one clip firing on a row, nothing cued (TAKE dim). Output window on.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    touch wzrd-app/src-tauri/src/lib.rs && cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/fixture-a/scene.json pnpm tauri dev

1. Fire a tile (top). Stage: WALL. Click the same tile's bottom strip (hover reads EDIT CUE): the stage flips to PREVIEW with the picture drawing (native preview, not black), the side panel reads CUED on that layer, the wall and the output window don't change, TAKE stays dim.
2. Toggle an effect card / add one: PREVIEW shows it, the wall doesn't, TAKE arms; TAKE: the wall gets it.
3. Click the strip again on a cued tile: nothing is removed (still CUED). ⌥-click and ⌥1–9 on it: same. ←/→ across tiles: each un-played tile cues, a played one only takes the aim.
4. Fire a tile again (aim back on the wall): stage WALL; Debug's `perf` shows the design leg idle (no design GPU passes).
5. Masters: the Master fader tops out at 150 %; hold F: 150 %. Click the "CLIP ▾" label: a menu of Alpha / Add / Luma / Black with the current one ticked; pick Luma, fire another tile: the change is a luma fade. Click the label while the menu is open: it closes (doesn't reopen).

**Pass criteria:** each step as stated; in 1 the PREVIEW picture appears within a frame or two and the output window never blinks.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row; a fail → the step and symptom in `docs/TODO/backlog.md`, and tell Xander.

### B30 — deck row header: ■ stop fades, aim-coloured outline, N fx jump

**Owner:** the row-header controls change ([../reference/operator-ui.md](../reference/operator-ui.md) "Clip decks", the row-header bullet). **Duration:** ≈ 4 min.

**Preconditions:** a fixture show (`uv run python wzrd-app/scripts/fixture_projects.py`) with ≥ 3 rows, one a clip on a plain layer, one a generator, one a clip under 2+ effects. Output window on. Masters: CLIP fade at ~2 s, mode Alpha.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    touch wzrd-app/src-tauri/src/lib.rs && cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/fixture-a/scene.json pnpm tauri dev

1. Fire a clip on the plain row. Its header ■ (and M with the row aimed): the output fades to dark over ~2 s, the row stays with its fader. Repeat with the generator row: a fade, no cut.
2. On the 2+ effect row: ■ cuts (known engine limit, see the reference trap), note it, move on.
3. Aim a cue (a tile's bottom strip), then ■: PREVIEW fades the row out, the wall unchanged, TAKE arms; TAKE: the wall fades over FADE.
4. A row with nothing playing on the aimed leg: ■ is dimmed and does nothing.
5. Select a row aimed at the wall: its header outline is red; aim a cue: cyan.
6. Click a row's "N fx" chip on a layer with several effects and the side panel scrolled: the FX stack shows that layer, the last effect's dials, list scrolled to it. Pick another effect's dials, aim elsewhere, click the chip again: the picked effect's dials come back.
7. A memory-effect layer: ↺ sits on the header's top line, left of the chip, and clears the trail.

**Pass criteria:** each step as stated; no hard cut in 1 or 3.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row; a fail → the step and symptom in `docs/TODO/backlog.md`, and tell Xander.

### B31 — deck row header: rename on both legs, the lights chip, drag rows to reorder

**Owner:** the row-header naming + reorder change ([../reference/operator-ui.md](../reference/operator-ui.md) "Clip decks", the row-header bullet). **Duration:** ≈ 5 min.

**Preconditions:** a fixture show (`uv run python wzrd-app/scripts/fixture_projects.py`) with ≥ 3 layer rows, one on a group. Output window on.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    touch wzrd-app/src-tauri/src/lib.rs && cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/fixture-a/scene.json pnpm tauri dev

1. Aim the wall (a tile's top). Double-click a row's name, type "Front glow", Enter. The row, the side panel header, the stage's "lit by" menu (click a region two layers light) and TAKE's hover (cue something on that row first) all read "Front glow". Nothing on the output changes. Quit and relaunch: still "Front glow". `decks.json` holds `"label": "Front glow"` under that layer.
2. Right-click → Rename… on a cue: the same. Rename back to the id's own name: the label disappears from `decks.json`.
3. Click the group row's lights chip (bordered, ▾, lights up on hover): the popover opens on its regions. Aimed at the wall, pick "one, new every 4 bars", Apply: the wall changes at once, TAKE does not arm. Untick a region, Apply: the wall follows.
4. The side panel header shows only the badge, ⇄, the name as text, ▸ (edge fade, region/group layers only), ⋮ and ×: no name field, no Lights row.
5. Drag a row header by its name to another place: a line marks where it lands, the row moves on release, nothing on the output changes, TAKE stays dark. ⌘Z: the old order. Esc mid-drag: nothing moves. A wall-only (STOPS) or DORMANT row doesn't drag. A drag that starts on the fader or ■ rides the control instead.

**Pass criteria:** each step as stated; no output change in 1, 2 and 5; TAKE never arms from a rename or a reorder.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row; a fail → the step and symptom in `docs/TODO/backlog.md`, and tell Xander.

### B32 — clip tile: the top of a LIVE tile retriggers, the cue's stop is the row ■

**Owner:** the tile-zones change ([../reference/operator-ui.md](../reference/operator-ui.md) "A tile has two click zones"). **Duration:** ≈ 4 min.

**Preconditions:** a fixture show (`uv run python wzrd-app/scripts/fixture_projects.py`) with ≥ 2 clip rows, clips a few seconds long. Output window on.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    touch wzrd-app/src-tauri/src/lib.rs && cd wzrd-app && WZRD_OUTPUT=window WZRD_SCENE=../projects/fixture-a/scene.json pnpm tauri dev

1. Fire a clip on row 1 and one on row 2 (tile tops). Let them run ~2 s. Hover the top of row 2's tile: it reads ↺ RETRIGGER. Click it: on the output, row 2's clip jumps to its first frame and plays on, with no black frame and no fade-out; row 1 runs on. A generator tile on the wall: its top only aims, nothing changes.
2. Click row 1's tile cue strip (EDIT CUE): the stage flips to PREVIEW. Aim row 2 (its header), press its ■: PREVIEW loses row 2, the wall still plays both. TAKE: row 2 fades out over the CLIP master on the wall, row 1 stays.
3. Put row 1 on auto-pilot Next with ≥ 2 slots. Fire one, retrigger it at ~half way: the row does not step to the next slot; it steps after the clip's next full loop.

**Pass criteria:** each step as stated; no tile click ever stops a clip.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row; a fail → the step and symptom in `docs/TODO/backlog.md`, and tell Xander.

### B33 — perf sweep 2026-11-08: confirm on the real projector

**Owner:** the overnight perf sweep (results in the backlog's "Perf sweep 2026-11-08" section; method in `.claude/skills/afk-session/measurement.md` "Gig realism"). **Duration:** ≈ 12 min.

**Why here:** the sweep measured the gig topology on a *virtual* 1080p60 display (`scripts/virtual_display.m`), which WindowServer composites like any display. A real HDMI projector has its own scanout; only it confirms the numbers.

**Preconditions:** the EPSON (or any) projector on HDMI, `projects/fey` (or a copy), a debug build (`gig_sim.py` needs the dev port) and a release build (`pnpm gig`).

**Commands** (repo root, wrapped in `caffeinate -dims`):

    # 1. debug build, the played set: same seed as the sweep
    cd wzrd-app && WZRD_SCENE=../projects/fey/scene.json WZRD_OUTPUT=display:1 pnpm tauri dev &   # main window full-size on the laptop
    uv run scripts/frame_watch.py --marks test_results/gig/marks --out test_results/gig/frames.jsonl &
    uv run scripts/gig_sim.py --out test_results/gig --phases idle,soak --scale 0.5
    # 2. release build, 60 s steady: pnpm gig with the same env, frame_watch --seconds 60
    # 3. in the release build, by hand on the wall: fire a 2816-wide DXV clip, TAKE it, fire
    #    reactionDiffusion / inkBleed / surfaceFluid (first fire of a bake effect), click an
    #    effect never probed on this show (its first click probes it)

**Pass criteria:** soak drops ≤ ~0.5/s with no burst ≥ 10 in one second (sweep: 33–79 drops in 150 s on the virtual display); release steady ≤ 2 drops/min; preview `pv_p95` ≈ 17 ms on a wall view. By eye: no black frame on fire/TAKE, the design monitor never blanks after a TAKE, a bake effect is dark for at most ~10 frames on its first fire, a cold effect's probe click shows no hitch.

**Results:** _(filled by the runner)_

**After the run:** a pass → delete this block and its row. A fail → note the numbers in the backlog's sweep section and name the tile from `actions.jsonl` (the recipe in measurement.md).

### B34 — level-up fixes FX2: the hub starts from the rebuilt app; mossBloom's Surface dials on the wall

**Owner:** the 2026-11-10 level-up fixes, package FX2 (engine and shell). **Duration:** ≈ 5 min.

**Why here:** (1) the app's hub start command dropped `--extra islands` and `pyproject.toml` dropped the option: uv refuses an extra it doesn't know, so an app built before that change can't start the hub any more, and only a real app launch proves the new one can. (2) `mossBloom` gained the surface-map trio (`map`, `map_mode`, `map_amount`); `render-core --still` showed it byte-identical at `map_amount` 0, but the inspector and a ride on a real swapchain were not seen.

**Preconditions:** `projects/fey`; no hub running (`lsof -iTCP:8787 -sTCP:LISTEN` empty, else quit the app and wait for its hub to exit or kill it); the app rebuilt on the current tree (`touch wzrd-app/src-tauri/src/lib.rs`), output on (`WZRD_OUTPUT=window`).

**Commands** (repo root, wrapped in `caffeinate -dims`): start the app on `fey` (`cd wzrd-app && WZRD_SCENE=../projects/fey/scene.json WZRD_OUTPUT=window pnpm tauri dev`); after 60 s check `lsof -iTCP:8787 -sTCP:LISTEN` and the tail of `~/WZRD/media/.wzrd/hub.log` (`hub.rs::wzrd_dir`: the media root's `.wzrd/`). Then over a raw WS on :9123 (`Rpc` from `scripts/feed_ws_check.py`) put `mossBloom` on a canvas layer of the design leg, TAKE, screenshot the inspector, and record the output window at 60 fps for 12 s while sending `param.set {layer, param: "map_amount", value, leg: "live"}` from 0 to 1 in 60 steps over 6 s and back.

**Pass criteria:** the hub listens on :8787 and its log has no "is not defined in the `optional-dependencies` table"; the inspector shows a Surface section with Map (thumbnails), Map mode (Mask / Reveal) and Map amount; `perf` interval p95 ≤ 17.5 ms during the ride; `wzrd.check_frames` flashes/s ≤ 2.5. Files into `test_results/afk_b34/`.

**Results:** _(filled by the runner)_

**After the run:** a hub that won't start is an app binary older than the fix (rebuild) or a stale `uv.lock` (`uv lock`); delete this block and its row on a pass.

### B35 — level-up fixes FX3: FLASH + BLACKOUT keys, the ✦ swap, effect delete, a refused wall edit

**Owner:** the 2026-11-10 level-up fixes, package FX3 (the desk). **Duration:** ≈ 10 min.

**Why here:** the four fixes are pinned by node checks (`check_rules.ts`, `check_scene_commit.ts`), but the keys, the ✦ popover, the picker's Delete and TAKE's lamp were not seen in the real app. FLASH + BLACKOUT now follow "last press shows, letting go of both lands where you started"; the ✦ picker's next effect swaps only on the layer its previous pick went on; Delete refuses an effect used as a chain stage or master effect; a wall edit the engine refuses leaves TAKE unarmed.

**Preconditions:** `projects/fey` with at least two rows that have a layer on the wall (fire a clip on each first); the app on the current tree, output on.

**Commands** (repo root, wrapped in `caffeinate -dims`): `cd wzrd-app && WZRD_SCENE=../projects/fey/scene.json WZRD_OUTPUT=window pnpm tauri dev`, Show room, aim at the wall. Read the wall's brightness after each step with `master.list` over a raw WS on :9123 (`Rpc` from `scripts/feed_ws_check.py`; `live.brightness`). Set the Master fader to 80 % first.

1. Keys, each line from 80 %, window focused (hold = key down until the line's F-up): `B B, F-down F-up` · `B, F-down, F-up, B` · `F-down, B, B, F-up` · `B, F-down, B, F-up` · `F-down, B, F-up, B`. Expected brightness after each key, in order: `0 0.8 1.5 0.8` · `0 1.5 0 0.8` · `1.5 0 1.5 0.8` · `0 1.5 1.5 0.8` · `1.5 0 0 0.8`.
2. ✦ swap (row B is the row directly below row A; note both chains first): on row A's ✦ pick an effect (Effects tab). With the popover still open, press ↓ once: the pick aimed row A, so ↓ aims row B and selects B's layer (a key isn't a press outside, so the popover stays open; don't click anything, a click outside closes it and the step tests nothing). Pick a second effect in the same popover. Row A's chain grew by exactly one effect, and it is the second one (it swapped the first); row B's chain is unchanged. The old defect put the second effect on row B.
3. Delete guard (user effects only: built-ins have no Delete): on a layer, + Add two user effects (a 2-step chain), then in the picker right-click the first (stage) one → Delete: refused with a toast naming the layer. Master FX → + Add an effect, then Delete it in the picker: refused, toast names "the master FX". Remove both, Delete again: deleted (Undo in the toast restores it).
4. Refused wall edit: with TAKE unlit and aimed at the wall, put an effect on a wall layer that the engine refuses (a user effect whose `shader.wgsl` you've broken by hand, a copy, not a shipped one). Toast "Not on the wall: …"; TAKE stays unlit; the cue side shows the layer as it was. Then ⌘Z once: the cue side's layer never shows the broken effect (undo has forgotten the refused edit; it takes back whatever you did before it).

**Pass criteria:** every brightness in step 1 matches; steps 2–4 behave as described. Screenshots of the TAKE lamp and toasts into `test_results/afk_b35/`.

**Results:** _(filled by the runner)_

**After the run:** a mismatch in step 1 → the key order and numbers into the backlog; delete the broken effect copy from step 4; delete this block and its row on a pass.

### B36 — the crowd stays down: a TAKE never raises it, the Crowd fader over the piece rows

**Owner:** the operator's crowd control ([operator-ui.md](../reference/operator-ui.md) "Pins across TAKE" and "Feeds in the app"). **Duration:** ≈ 10 min.

**Why here:** Xander saw the crowd come back up after he turned it down. Two causes are fixed: a TAKE copied a draft Crowd layer (reader) that lacked the wall's turn-down onto the wall (`actions.ts::holdCrowdDown` now caps it; the rule is pinned in `check_rules.ts`), and the faders under the deck are per piece, so they reset on every new piece (the section header now has a **Crowd** fader on the wall's reader). Neither was seen in the real app with a feed playing.

**Preconditions:** the `pannenhuis-2026-11` gig (3 finished pieces) and its show; the app on the current tree, output on.

**Commands** (repo root, wrapped in `caffeinate -dims`): open the gig's show with `cd wzrd-app && WZRD_OUTPUT=window pnpm tauri dev`; in another shell `cd crowd/conductor && uv run crowd conduct pannenhuis-2026-11`, Console at http://127.0.0.1:8790: Add Crowd layer, TAKE in the app, Arm, Start; set the turn to its shortest. Show room, aimed at the wall.

1. In the "Feed crowd" section under the deck, drag the header's **Crowd** fader to 0. The Crowd layer's row fader shows 0 too; the Console's turn clock stops (not reading).
2. In the Console press Skip twice: no piece shows on the wall (wall screenshot).
3. In the Console press "Add Crowd layer to draft" (harmless if already there), fire any clip on another row as a cue, then TAKE: the crowd stays dark, a toast says "Crowd layer stays down on the wall…".
4. Drag the Crowd fader to 50: the crowd shows at half, and Skip brings the next piece in at that level (its piece rows at 100, the header still at 50).

**Pass criteria:** steps 1–4 behave as described. Screenshots into `test_results/afk_b36/`.

**Results:** _(filled by the runner)_

**After the run:** disarm and stop the Conductor; delete this block and its row on a pass. A crowd that came back up in step 3 → the backlog, with the engine's `scene.getState` for both legs.

### B37 — UI freeze hunt: the desk under a played set, debug vs release

**Owner:** the stall recorder ([operator-ui.md](../reference/operator-ui.md) "Stall recorder"; open findings in [backlog.md](backlog.md) "UI freeze hunt 2026-11-13"). **Duration:** ≈ 15 min.

**Why here:** Xander reports UI freezes while the wall holds 60 Hz. A scripted set on 2026-11-13 (window partly covered, Xander working) found no command holding the main thread and page frames at 60 fps (worst 72 ms) while the window was visible. Not reached: a visible window for the whole set, a real pointer (hover, drags, scroll: the dev port's `webview_eval` skips the input path), and a release build, which has no dev port.

**Preconditions:** a scratch copy of the gig show (`rsync -a --exclude renders_pika --exclude renders_textureflow --exclude crowd --exclude generated projects/fey/ projects/_stallprobe/`; its decks point at the originals by absolute path), the gig topology of the afk-session skill's `measurement.md` (virtual display, `WZRD_OUTPUT=display:1`, main window full-size and in front, other apps hidden).

**Commands** (repo root, wrapped in `caffeinate -dims`):

    # 1. debug, scripted set (≈ 5 min)
    cd wzrd-app && WZRD_SCENE=../projects/_stallprobe/scene.json WZRD_OUTPUT=display:1 WZRD_AUDIO=0 WZRD_STALL_SAMPLE=1 pnpm tauri dev &
    uv run scripts/frame_watch.py --seconds 320 --out test_results/afk_b37/debug.jsonl --marks test_results/afk_b37/gig/marks &
    uv run scripts/gig_sim.py --out test_results/afk_b37/gig --scale 0.35 --app-log ~/WZRD/logs/wzrd-$(date +%F).log
    grep ui-stall ~/WZRD/logs/wzrd-$(date +%F).log > test_results/afk_b37/debug_stalls.txt

2. Debug, real pointer (≈ 3 min, `scripts/cgmouse.swift` + the afk-session `appenv.sh` helpers; the side panel on **Layers** in both builds: each keeps its own localStorage, so tab, folds and photo dimming differ until set alike): drag the Brightness master up and down for 20 s; drag a dial in the FX stack for 20 s; click 30 deck tiles (top half = fire, bottom strip = cue) one per second; move the pointer across the deck rows for 20 s (real `mouseMoved` events); scroll the deck. Append the new `ui-stall` lines to `debug_pointer_stalls.txt`, with `frame_watch` running (`debug_pointer.jsonl`).
3. Quit, then release: `WZRD_SCENE=… WZRD_OUTPUT=display:1 WZRD_AUDIO=0 scripts/wzrd build`, repeat step 2 (`release_pointer_stalls.txt`, `release_pointer.jsonl`). First check the built app itself: no DEV BUILD chip in the top bar, and a real click on **⚑ Lag** adds one `ui-stall: MARK` line (`uv run scripts/ui_stalls.py --all` lists it with its context).
4. What the recorder itself costs: quit, relaunch release with `WZRD_STALLWATCH=0` added, repeat step 2 with `frame_watch` only (`release_norecorder.jsonl`). Compare `wv_*` p95 / max against step 3.

**Pass criteria:** not a gate, a measurement. Report per run: the count and longest of each `ui-stall` kind (`command … held`, `main thread blocked`, `webview page thread blocked`, `webview frames stopped`), the `wv_*` p95 / max from `frame_watch --summary`, and for the three worst lines what was pressed or called before. A line that names a command or an action is a finding: write it into the backlog section above. Release vs debug: the ratio of `wv_*` max and of stall counts in step 2 vs 3. Recorder on vs off (step 3 vs 4): expected no difference beyond run-to-run spread; a clear one is a finding against `stallwatch.rs` / `breadcrumbs.ts`.

**Results:** _(filled by the runner)_

**After the run:** delete `projects/_stallprobe`; findings → `docs/TODO/backlog.md` "UI freeze hunt"; tell Xander the release-vs-debug ratio; delete this block and its row.

### B38 — UI freeze hunt: window switches, the 2 s beat, the stage picture at 60 Hz

**Owner:** [backlog.md](backlog.md) "UI freeze hunt 2026-11-13" (three open items it confirms or clears). **Duration:** ≈ 15 min.

**Why here:** each needs the output presenting on a second display. (a) The 2026-11-12 log has frames of up to 1.1 s with `preview.present` as the worst stage, and the 2026-11-13 run a 530 ms main-thread stall, both when the main window's visibility changed. (b) 24 of 26 dropped output frames in the 2026-11-12 show fall on one phase of a 2 s clock; the suspect is the display watcher's CoreGraphics poll. (c) The stage picture in the UI is capped at 30 Hz on purpose (`engine.rs::UI_REFRESH_HZ`), which reads as a stuttering UI beside a 60 Hz wall.

**Preconditions:** as B37 (scratch show, virtual display, release build from `pnpm gig`), a show with 3–4 clip layers playing.

**Commands** (repo root, wrapped in `caffeinate -dims`; every run with `uv run scripts/frame_watch.py --seconds <n> --out test_results/afk_b38/<name>.jsonl`):

1. Window switches (≈ 3 min, `WZRD_STALL_SAMPLE=1`): 20 times, 3 s apart, bring Finder in front of the main window (`osascript -e 'tell application "Finder" to activate'`) and WZRD back; then minimise and restore the main window 5 times; then switch Space and back 5 times (`osascript` key code 123/124 with control down). Count `perf spike` lines whose worst stage is `preview.present`, `ui-stall: main thread blocked` lines, and the output's dropped frames in `frame_watch`.
2. The 2 s beat (≈ 8 min): 4 min untouched with the default build, then relaunch with `WZRD_DISPLAY_WATCH=0` for 4 min. For each, list the `perf spike` lines whose worst stage is `acquire` and the spread of `(time − frame ms) mod 2 s`.
3. The stage at 60 Hz (≈ 3 min): relaunch with `WZRD_UI_HZ=60`, 90 s on the WALL view; compare the output's drops and `pv_hz` with step 2's default run.

**Pass criteria:** 1: no `preview.present` spike over 50 ms and no dropped output frame at a switch (a spike → the backlog item is confirmed, with the stack from `~/WZRD/logs/stall-*.txt` if one was written). 2: the watcher is the cause if the default run's spikes cluster within 100 ms of one phase and the `WZRD_DISPLAY_WATCH=0` run's don't (or it has under a third as many). 3: `WZRD_UI_HZ=60` passes if output drops stay within 1.5× the default run's.

**Results:** _(filled by the runner)_

**After the run:** update the three backlog items with the verdicts (confirmed → say so and keep; cleared → delete); tell Xander which of the three are real; delete this block and its row.

### B39 — LED link: the lamp, persistence, `ledctl` following the wall, a TAKE with OUTPUT off

**Owner:** [led-sync.md](led-sync.md) (WZRD sends the wall's colours, light level and masters over OSC to the LED rig; reference: `render-engine.md` §2.15). **Duration:** ≈ 15 min.

**Why here:** `scripts/led_link_check.py` proves the datagrams on a windowless engine, which drives `Core::redraw`. What it cannot reach: the shell's persistence (`settings.json` → `led_out`), the lamp, and the app's path while the OUTPUT switch is off (`render_offscreen_frame`, where the crossfade mix used to be stale).

**Preconditions:** release build (`scripts/wzrd build`), a show with two differently coloured looks (one on the wall, one cued), `~/Documents/GitHub/animated_LED` with its WZRD input built. Never run `ledctl` with `config/config.dev.yaml` as it stands while WZRD is up: its `audio_server` block binds UDP 9000, the engine's audio port. Use the scratch config below. A plain UDP listener stands in for `ledctl` in steps 1–3: `uv run scripts/led_link_check.py` is not it (it boots its own engine); use `nc -ul 9100 | xxd | head` or a 10-line Python socket loop that counts `/wzrd/colors` per second.

**Commands** (repo root, wrapped in `caffeinate -dims`):

1. Fresh setting: note `led_out` in `~/Library/Application Support/build.gigabrain.wzrd/settings.json` (absent on a first run). Launch with `WZRD_AUDIO=0`; the LED lamp is grey. Screenshot the TopBar.
2. Open the lamp: it asks for the IP. Type `127.0.0.1`, Connect. Within 2 s the dot is green and the status line reads `127.0.0.1:9100 · ~30 packets/s` (OUTPUT off). Screenshot the popover. Stop, then Connect with `127.0.0.1:x`: the popover shows the refusal and the link stays off. Set OUTPUT to `window`: the rate goes to about 60. Listener: both addresses arrive.
3. Persistence: switch to another project (ProjectMenu): still green, packets still arrive. Engine restart from the TopBar: same. Then quit and relaunch: the lamp is greyed out and nothing arrives at the listener; `settings.json` holds `led_out: {target: "127.0.0.1"}` (no `enabled`), and opening the lamp shows `127.0.0.1` prefilled.
4. `ledctl` follows the wall:

        cd ~/Documents/GitHub/animated_LED
        uv run python - <<'PY'
        import pathlib, yaml
        cfg = yaml.safe_load(pathlib.Path("config/config.dev.yaml").read_text())
        cfg["audio_server"].update(autostart=False, osc_listen_port=9001)
        pathlib.Path("config/config.wzrd-check.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        PY
        uv run ledctl run --config config/config.wzrd-check.yaml

   Open its simulator at `http://127.0.0.1:8000` (regular Chrome). With OUTPUT `window`: the simulator's colours are the wall's; BLACKOUT darkens it; FLASH brightens it; an alignment test pattern (Align room) does not change it.
5. The stale-mix check: set OUTPUT **off**, set the Clip fade master to 2 s, TAKE the cued look. The simulator's colours crossfade over the 2 s; a jump at the end of the fade is a fail.
6. Switch the link off in the lamp: grey, the listener goes quiet. Then `rm ~/Documents/GitHub/animated_LED/config/config.wzrd-check.yaml` (that repo is public; commit nothing).

**Pass criteria:** every statement in steps 1–6 holds. A fail in 3 is `src-tauri/src/led.rs` (`apply_saved` / `set`); in 5 it is `Core::sync_final_uniforms` not running on the offscreen path; a lamp that disagrees with the listener is `LedLink::cell` or `LedLamp.tsx`.

**Results:** _(filled by the runner)_

**After the run:** results into [led-sync.md](led-sync.md) (its open gates: rehearsal with the rig, the venue network); restore the `led_out` setting noted in step 1; delete this block and its row.

### B40 — Update thumbnail on a deck tile (2026-11-19)

**Owner:** operator-ui.md "A tile owns its picture" (`state/tileThumbnail.ts`, shell `tile_thumbnail`, engine `layer.snapshot` with `bypass`). **Duration:** ≈ 5 min.

**Preconditions:** any show with a deck that has a clip and a generator on a layer's row, that layer carrying at least one effect in its FX stack (e.g. rgbSplit) and a master effect on; output window on; `scripts/wzrd build` current.

**Steps** (Show room): 1. Fire a clip, stage on **WALL**, open its settings panel → **Update thumbnail**, while recording the output at 60 fps. 2. Cue another clip (stage on **PREVIEW**), click its tile, press **P**. 3. Right-click a playing generator tile → **Duplicate**, change a dial on the copy, fire it, **Update thumbnail** on the copy. 4. Right-click the copy → **Reset thumbnail**. 5. Right-click a tile that plays on no leg → Update thumbnail. 6. Restart the app.

**Pass criteria:** in 1–3 a "Thumbnail updated" toast, and the tile's picture changes within a second to its clip or generator alone: no FX-stack effect, no master, no surface photo, no other layers, not black. In 1 no recorded frame shows the layer without its effects (the bypass must never reach the wall), and the clip's picture in Studio is unchanged. In 3 only the copy's picture changes; the original keeps its own. 4: the copy shows the shader's shared picture again and the menu item is gone. 5: a warning toast "Cue or fire this tile first…", nothing written. 6: every retaken picture is still there, and `<show>/.wzrd/thumbs/` holds one JPEG per retake. A black picture in 1 means the leg choice in `tileThumbnail.ts` picked an idle leg; a picture with the effect in it means the `bypass` ids missed the chain.

**Results:** _(filled by the runner)_

**After the run:** note a fail in `docs/TODO/backlog.md`; delete this block and its row.

### B41 — Region edits fade, Live effects land at 0, memory chains (2026-11-19)

**Owner:** render-engine.md "Clip fades" (`compositor/fades.rs`, `live.load` pins) and operator-ui.md "The FX stack" (`actions.ts::editChain`). **Duration:** ≈ 5 min.

**Preconditions:** a show with at least three regions and a deck with a clip and a generator (easedBars); `scripts/wzrd build` current; output window on; clip-fade master at 2 s, mode alpha.

**Steps** (Show room, aimed at the wall): 1. Fire a clip on a layer, open its target popover, tick one more region, **Apply**; then untick it, Apply. 2. Same with the clip-fade master at 0. 3. On that layer **+ Add effect** → rgbSplit; then drag its strength up. 4. Aim at the draft (cue), add another effect there. 5. Put lightTrails on a layer, then fire the easedBars generator on its row; add a third effect after lightTrails. 6. Right-click the playing easedBars tile → **Update thumbnail**.

**Pass criteria:** 1: the added region fades in and the removed one fades out over ≈ 2 s while the regions that stay hold steady (record the output at 60 fps: no frame where the new region is at full before the fade). 2: a cut. 3: the row appears at strength 0 (dashed, struck through) and no recorded frame shows rgbSplit before the drag; the same row is at 0 in the draft. 4: the cued effect is at full in PREVIEW. 5: no toast, no `GPU error` in `~/WZRD/logs`, trails follow the bars. 6: "Thumbnail updated", the tile shows the bars.

**Results:** _(filled by the runner)_

**After the run:** a fail goes in `docs/TODO/backlog.md`; a pass deletes the "Not yet seen in the app" line under "Engine: stages" there; delete this block and its row.

### B42 — Tiles and re-runs from another show's wall (2026-11-20)

**Owner:** operator-ui.md "What a tile carries over from another show's wall" (`state/wallBound.ts`, `components/WallBound.tsx`) and mcp-server.md "A record's args…" (`assets.rebase_args`). **Duration:** ≈ 8 min.

**Preconditions:** shows `fey` and `pannenhuis` as on this Mac (pannenhuis' deck holds generator tiles copied from fey: mossBloom / scanBloom / outlineRelay with `field` 15 or 20, and two effect tiles over fey's `renders_pika` clips); `scripts/wzrd build` current; local TextureFlow backend up, or stop at step 4's question.

**Steps:** 1. Open pannenhuis, Show room. 2. Look at the copied growth tiles and the two FX tiles. 3. Click the ⚠ on a growth tile, pick "Growth: whole wall"; click the ⚠ on an FX tile, "Keep it as it is". 4. Open fey, select a TextureFlow clip rendered with a growth mask (`diffusion_mask`) and ⌘C; open pannenhuis, ⌘V into a row; right-click the pasted tile → "More like this ×1".

**Pass criteria:** 2: each of those tiles has an amber ⚠ above its caption, the tooltip names the dial and the map (or the show "fey"); no other tile has one. 3: the growth tile's ⚠ goes and `decks.json` holds `field: 13` for it (and the draft's stage too if it was playing); the FX tile's ⚠ goes and its slot holds `wallOk: true`. 4: the pasted clip tile has a ⚠; a toast says it renders on this show's wall, or the "This show lacks an input" modal lists the growth mask with **Make it for this wall**; after the job, its row in `library.db` `jobs.args` holds only `projects/pannenhuis/…` paths for `control_input` / `diffusion_mask` / surface inputs.

**Results:** _(filled by the runner)_

**After the run:** a fail goes in `docs/TODO/backlog.md`; delete this block and its row.

### B43 — Operator window: in and out of fullscreen (2026-11-20)

**Owner:** operator-ui.md "Operator-window fullscreen is simple fullscreen" (`src-tauri/src/output.rs::guard_operator_window`). **Duration:** ≈ 2 min.

**Preconditions:** `scripts/wzrd build` current; a second display for step 4 (skip it without one).

**Steps:** 1. Start the app, click the green button: the window fills the screen, no title bar. 2. Press ⌃⌘F: it returns to its old frame with a title bar. 3. Click the green button again, then leave through the menu bar (cursor to the top edge → View ▸ Exit Full Screen); click the green button a third time. 4. With OUTPUT on the second display, repeat 1 and 2.

**Pass criteria:** 2 and 3: every toggle works, including the green button after a round trip (it must enter fullscreen, not zoom the window). 4: the second display keeps playing through both toggles.

**Results:** _(filled by the runner)_

**Also (Decks from):** 5. Show setup → + New show `b42-import`, **Decks from** = fey, run every step, Build & open. 6. In the open show, Show setup → Regions, Decks from = pannenhuis, **Import now**. Pass: 5: the picker lists fey with its counts (6 decks · 47 clips · 21 generators on 2026-11-20); the new show opens with fey's six deck tabs, its rows as layers, nothing lit, no ⚠ on clip tiles, growth tiles reading "Growth: whole wall"; firing a tile plays it. 6: a toast names what came in, the tabs gain the missing tiles without a restart, both legs have the new layers. Then delete `projects/b42-import` (to the Trash).

**Also (modal on a small screen):** 7. Open Show setup → Regions, then drag the app window so its bottom third and right edge hang off the screen. Pass: within a second the dialog shrinks into the visible part, with ← Back and the lock-in button on screen; dragging the window back restores the full size.

**After the run:** a fail goes in `docs/TODO/backlog.md`; delete this block and its row.

### B44 — Stale knob overrides cleared at show open (2026-11-20)

**Owner:** operator-ui.md "What a delete leaves behind" (`decks.ts::pruneOverrides`). **Duration:** ≈ 2 min.

**Preconditions:** `scripts/wzrd build` current; show `fey` (on 2026-11-20 its `session.json` held 23 override ids for 3 layers).

**Steps:** 1. Copy `projects/fey/session.json` aside. 2. Open fey in the app, wait 5 s, quit. 3. Compare the `overrides` keys of the two files.

**Pass criteria:** gone: `fx_region_3` only if fey's decks no longer have a dormant row for it, and every `gen_<id>` with no `generator:<id>` slot in `decks.json` (4 on 2026-11-20). Kept, values unchanged: the layers and stages of `scene.json` / `.wzrd/design.scene.json`, the `master_*` ids in the scene's `post`, and `gen_<id>` of every generator slot. A master effect or a generator tile opens with the dials it had.

**Results:** _(filled by the runner)_

**After the run:** a fail goes in `docs/TODO/backlog.md`; delete this block and its row.

### B45 — Blurred reads: the `soft-reads` baseline, and a blurred effect in the app (2026-11-20)

**Owner:** render-engine.md §2.4 "Blurred reads" (`sample_image_blur`, `fn blur_source`, `sample_feedback_blur`). **Duration:** ≈ 8 min.

**Preconditions:** `scripts/wzrd build` current; the app and every other renderer closed for step 1; show `fey` for step 2.

**Commands** (repo root, wrapped in `caffeinate -dims`):

    uv run scripts/perf_gate.py soft-reads --update-baseline --reason "blurred reads: soft image (GPU pass soft), memory mips, master soft image"

**Steps (2):** open `fey` in the app, add an inline effect on a clip layer through `upsert_effect` with the bloom from skill `shader-craft` `references/state.md` ("A blur of any size"), ride its glow dial, TAKE it, clear it.

**Pass criteria:** 1. the gate prints `baseline written` (on 2026-11-20 it refused: the dev app was rendering; quick-check numbers then were `soft` ≈ 0.8 ms, total ≈ 2.3 ms p50). 2. the glow is smooth at every dial position (no steps as it sweeps), nothing outside the clip's box lights, the wall holds 60 Hz, and `perf.gpu.passes.soft` shows in the Debug room. With `filmGrade` on a clip layer, `soft` is there at halation > 0 and gone at halation 0.

**Results:** _(filled by the runner)_

**After the run:** commit the baseline; a fail goes in `docs/TODO/backlog.md`; delete this block and its row.

### B46 — Show setup's Depth step in the app (2026-11-23)

**Owner:** depth tuning (`docs/reference/mcp-server.md` "Depth tuning", `operator-ui.md` Surface row). **Duration:** ≈ 8 min.

**Preconditions:** show `pannenhuis` (has `depth_tuning.json` and a pack with `depth.png` + `relief.png`); `scripts/wzrd build`.

**Commands:** start the app on `pannenhuis` with `WZRD_OUTPUT=window`; put **Parallax** (`surfaceWarp`) on a clip layer. Open ⚙ Setup → **Depth**. Drag the Range track's right handle to about the middle and the left one to about a third, move Relief size, flip Lit / In-out, visit Segmentation and come back, **Lock in this depth**. Then, in Surface, **Lock in this crop** once and go to Depth; in Regions, change a label and **Build & open**.

**Pass criteria:** the handles follow the pointer in the Tauri webview and both pictures update while dragging (no visible lag, no `ui-stall:` line); the footer names the cut shares; the dials survive the visit to Segmentation; after lock-in setup closes, the engine log prints `surface bundle landed (… depth true, relief true)` without a restart and Parallax on the output window changes (the tree stops moving apart from the wall); after the crop lock-in the Depth step shows "The depth model is reading the crop…" and then the pictures, with flatten / detail / smooth as saved and the range open; Build & open ends on the Depth step with the show open.

**Results:** _(filled by the runner)_

**After the run:** delete this block and its runbook row.

### B47 — Tuned generator tiles from an agent (2026-11-23)

**Owner:** agent deck delivery (`docs/reference/mcp-server.md` "Agent shelves", `wzrd_mcp/shelf_tools.py`). **Duration:** ≈ 4 min.

**Preconditions:** show `fey` open in the app (`scripts/wzrd build`, `WZRD_OUTPUT=window`); the hub up on `127.0.0.1:8787`; the library generator `scanBloom`.

**Commands** (repo root): file two variations and a duplicate into a new agent deck:

    curl -s 127.0.0.1:8787/api/tool -H 'content-type: application/json' -d '{"tool":"add_to_deck","project":"fey","args":{"topic":"afk variations","items":[{"effect":"scanBloom","params":{"speed":0.1,"ink":"#ff3010"}},{"effect":"scanBloom","params":{"speed":1.5,"ink":"#30a0ff"}},{"effect":"scanBloom","params":{"speed":0.1,"ink":"#ff3010"}}]}}'

Then open the `agent_afk_variations` deck tab and screenshot it; click the first tile's bottom strip (cue), screenshot the preview, then the second's.

**Pass criteria:** the reply has 2 `added` and 1 `skipped` ("already in deck"); within ~2 s the tab shows two NEW tiles side by side with *different* pictures (red-ish vs blue-ish), not the shader's shared preview; cueing each plays it at its own speed and ink (slow red vs fast blue); no `ui-stall:` line.

**Results:** _(filled by the runner)_

**After the run:** delete the `agent_afk_variations` deck in the app; a fail goes in `docs/TODO/backlog.md`; delete this block and its runbook row.

### B48 — live seamless loops: the Fade dial on the wall

**Owner:** the clip panel's Seamless (`docs/reference/render-engine.md` "Seamless loop", `docs/reference/operator-ui.md` "Seamless"). **Duration:** ≈ 8 min.

**Preconditions:** show `fey` open in the app (`scripts/wzrd build`, `WZRD_OUTPUT=window`); a deck with a clip that does *not* loop (a Kling/Pika render whose last frame differs from its first); if any slot still plays a `*_seamless.mov`, note it.

**Commands:** fire that clip on the wall; open its clip panel (right-click the tile), screenshot it and drag its timeline bar (under the clip name) once; pick **Seamless** (with no Fade set it should read 2.00 s); record 60 fps of the output window across two loop points (`scripts/fx_gate.py`'s capture helper) and run `check_frames` with `loop_seam` on the recording; then, recording 60 fps of the output window, drag **Fade** from its minimum to its maximum and back over ~5 s, drag **Trim**'s in point, add two FX to the clip from the FX stack and take them off again, screenshotting the panel and the wall at each end; finally pick **Loop** and record one loop point again. If a `*_seamless.mov` slot exists, open its panel and pick **Seamless**.

**Pass criteria:** under Seamless the loop point's `seam_vs_step` is < 1.5 (under Loop it is a visible jump); the Fade readout and the "one loop N s" readout change with the dial and the wall shows longer / shorter blends; the clip never blinks dark at the wrap, and no frame of the dial/FX recording is a dark dip against its neighbours (mean brightness never drops > 30 % for 1–3 frames and recovers); the clip panel shows the timeline under the clip name and the wall follows its drag; no `ui-stall:` line; the old baked slot (if any) now plays its original file with Seamless picked.

**Results:** _(filled by the runner)_

**After the run:** a fail goes in `docs/TODO/backlog.md`; delete this block and its runbook row.


## LED lamp rig check (needs the Pi and the Gledopto powered, not the screen)

**Owner:** [led-sync.md](led-sync.md) (the LED popover's rig check, `wzrd-app/src-tauri/src/rig.rs`; reference: `operator-ui.md` "The rig check"). Built 2026-11-23 while the Pi was offline: the remote half never ran against the real Pi. **Duration:** ≈ 10 min.

1. Rig on, release build. Click the greyed-out LED lamp: within ~3 s the rows fill; the Pi row names the address and the path; the IP field holds that address. Screenshot the popover.
2. Connect: the Wall row turns green on the next Check (packets/s). Stop ledctl on the Pi (`sudo systemctl stop ledctl`), Check: ledctl row red with Start; click Start: green after ~6 s. If `sudo -n` refuses (no passwordless sudo), note it: the fix needs a sudoers line.
3. Pull the Gledopto's ethernet cable, Check: LEDs row red "Pi's ethernet is down". Re-plug.
4. Wrong login (`nobody@nowhere`), Check: Pi row red within ~6 s, the desk never freezes (`ui_stalls.py`).

## Block template (copy, fill, append above this section, add a runbook row)

```markdown
### Bn — <package>: <what>

**Owner:** <package + link to its plan>. **Duration:** ≈ N min.

**Preconditions:** <bench/project, build, data — must already exist on this Mac>

**Commands** (repo root, wrapped in `caffeinate -dims`):

    <exact commands; no interactive steps; window must come up in front>

**Pass criteria:** <numbers from `perf` / check_frames / a file to look at>

**Results:** _(filled by the runner)_

**After the run:** <commits, doc updates, what to delete from this file>
```

Rules for a block: it must run unattended from the commands alone, finish in
≤ 15 min, never need Xander's input mid-way, and say what "fail" means so the
runner can move on. Prefer `scripts/fx_gate.py`'s helpers (window bounds,
60 fps capture, `perf` summary) over a second harness.
