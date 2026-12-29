# Operator UI — the `wzrd-app` webview

> How the human-facing control surface is organised and why. Engine
> contracts it talks to (RPC, telemetry, legs, alignment) live in
> [render-engine.md](render-engine.md) — §2.x pointers below go there. The
> north star is [user_design_spec.md](user_design_spec.md). Redesigned
> 2026-10-09 (Resolume-style revamp); the previous rack/inspector UI is gone.

## The three rules every control obeys (`src/state/actions.ts`)

1. **The aim decides what your controls touch** (`store.aim`, `'wall' | 'cue'`).
   There is no room switch and no leg switch: a tile's top **FIRES** it on the wall
   and aims there, its bottom strip (or ⌥-click) **CUES** it in the draft and aims
   there (`actions.ts::fireSlot` / `cueSlot`; ←/→/⏎ move it too). The top bar's
   **CUE | LIVE** toggle (`TopBar.tsx::AimTabs`, in place of a Show tab) shows the
   aim, flips it without touching the wall and enters the
   Show room from any other room; it is the only leg switch. `controlLeg()` / `useControlLeg()` / `store.ts::legOf`
   read it (Show room only; every other room touches the draft), and so does
   `sceneCommit.ts::editsTheWall`, so pins, mixer, structure edits and the clip
   transport all follow through those two. `<html data-deck>` follows the aim
   (cyan on a cue, red on the wall and in Align), as does the side panel's header
   badge. `deck.preview_source` is engine plumbing, not a control: `App.tsx` keeps
   it on the aim's leg (it aims the `drivers` / `frame_stats` channels; the monitor
   pins its own `source`). **Aiming never changes the wall.**
2. **Masters are the room, not a leg.** `setMaster` writes **both** legs;
   `App.tsx::lockLegs` copies live's masters onto design and calls
   `transport.set {sync}` at hydrate. With identical speed masters the two
   clocks then stay in lockstep, so a TAKE (which copies design's control
   state + clock into live) never jumps the wall's brightness, speed or bar
   grid. Don't reintroduce per-leg master writes.
3. **Everything is editable on both legs.** On a cue a scene edit writes the draft
   and reaches the wall at TAKE. On the wall it plays at once through
   `sceneCommit.ts::commitToWall`: the same mutator runs on the live scene →
   engine `live.load` (one in flight, latest wins) **and** on the draft, so a later
   TAKE can't undo it. `live.load` never compiles: a shader the cache hasn't
   cleared comes back `needs_probe`, the draft's probe clears it, the wall retries.
   A wall edit the engine refuses ("Not on the wall" toast) leaves both legs as they
   were: the wall is re-read and the draft drops its copy, so TAKE isn't armed with
   what the wall refused. Wall edits queued behind it were built on the refused scene:
   they never go out and leave the draft too (a wall dial dragged in that second snaps
   back). Only what those edits changed is taken back (`scene.ts::takeBack`: each
   place they changed gets its old value where the draft still holds theirs; layers
   and stages by id), so every draft edit made meanwhile stays: a cue, tap tempo, a
   mirrored master. An effect and the dials (and stages) the same edit replaced come back
   as one, so a dial cued on the refused effect meanwhile leaves with it. Undo forgets
   the refused edit too (`history.ts::scrubRefused`; a step from before it keeps its old
   side), so ⌘Z can't put it back. Cost stays flat: wall writes still queued are one
   tracked edit (they go out as one load), each is diffed once, and the list is capped
   (`check_scene_commit.ts` pins a 300-write drag at a few dozen parses). Exceptions, each a guard against blacking out the crowd by accident: a **layer built
   with an effect is a cue** (`createLayer` with an effect aims the cue, as do a generator picked
   for a dark target and a ✦ pick; a "+ New layer" lands on the wall dark, harmless until a clip fires on its row); the ⌫ key deletes a layer only on a cue
   (`deleteLayerOnHands`; the side panel's ⋮ Delete works on the wall). Two edits
   aren't scene edits on a leg at all: a layer rename (a display name in `decks.json`)
   and a row reorder (the draft's order only; "A layer is named …" below). Edits whose
   wall half went another way use `commitDraftMutation` (the `live.setParam`
   mirror, the tempo copy, a saved wall dial). Deck housekeeping never touches the
   wall: removing a playing tile stops it on the draft only
   (`stopSlot(…, draftOnly)`); it stays an OFF DECK tile to stop from. There is
   no hard CUT anywhere: the Clip fade at the far left is the fastest change.

Live writes are **throttled (leading + trailing), never debounced**
(`actions.ts::throttled`, 25 ms: pins, masters, shared `ui.slider` knobs via
`setSharedKnob`, feed dials, live modulation). The old rack used a 25 ms *debounce*,
which never fired mid-drag (pointer events arrive every ~16 ms) — faders only
"landed" when the hand paused. That was half of "the sliders don't do much";
the other half was guessed ranges (e.g. `scale: 50` on a 0.5–8 control).
Every scalar now uses the effect descriptor's `min`/`max` (`LayerParams.tsx
::rangeFor`, extended to include an out-of-range scene value). A descriptor's `ui` blob
adds dropdowns, headings and dials that hide by mode ([effects-library.md](effects-library.md));
visibility follows pins too, because a mode dial pins on the wall like any fader.

**A dial drag on a cue must not re-render the room.** It writes the scene on every
move, so two things keep that cheap (a 60-move drag over a 60-tile deck: 0 deck
rows or tiles re-rendered, ~5.5k component renders before). (1) Dial writes
(`actions.ts::mutateLayer` → `sceneCommit.ts::commitSceneMutationPerFrame`) land
at most once per frame: the first move of a frame at once, in the caller's task
(the dial answers on the next paint, and a pin that move cleared is the same undo
step), the rest folded into one write next frame. Every other write path flushes
those first, so edits never reorder; undo still merges a drag into one entry by
its own sliding window. (2) `routes/Show.tsx` reads layers through
`scene.ts::layerStructure`, a selector that hands back the same array while only
dial values change (params cut to bound clips/feeds), and `ClipGrid`'s
`LayerRow`/`SlotTile` are `memo`'d on a stable `header` and per-row clip lists
(`useClipsByLayer`). **Trap:** a layer from `layerStructure` has no dial values;
read those from the scene (`FxStack.tsx::useSceneLayer` re-reads the aimed layer whole, cached on that layer's JSON; never feed `Dials` a `layerStructure` layer: every dial showed its default), and keep `header`
and `onEffectDrop` stable (`onEffectDrop` is a context: a fresh closure
re-renders every tile past `memo`). The same rule holds the rest still: `ClipGrid` reads what each row plays from those structure layers (`clips.ts::clipsOfLayers`), never the scene text; `DeckPanel.tsx::useDraftDiffers` is a boolean selector over a per-leg cached `legKey`; `LayerParams.tsx::ScalarRow` is `memo`'d on its own value, so keep its props primitive. **The per-frame queue keeps the leg each move was made on** (a FIRE in the same frame as a cue-dial move must not carry it to the wall), and wall modulation-range drags fold the same way (`writeModParam` → `flushLiveMods`, flushed by TAKE).

## Rooms (`src/routes/`, ⌘0 Studio · ⌘1 Show; Align ⌘3 + Debug ⌘4 via ⚙)

| Room | What it's for | Key files |
|---|---|---|
| **Studio** | Make, browse and label content (studio plan A2): library roots + folder tree, a folder grid of static thumbs, the preview monitor + the focused item's record and labels, the style tray. Full map: "Studio + the hub" below. | `Studio.tsx`, `components/studio/*`, `state/studio.ts` |
| **Show** | Run the show: fire, cue, TAKE, the FX stack. See "The Show room" below. | `Show.tsx`, `Stage.tsx`, `DeckPanel.tsx`, `ClipGrid.tsx`, `FxStack.tsx` |
| **Align** | §2.8 warp; side panel with the "projector bumped?" recovery hint, test patterns, background (lit-background warning). | `Align.tsx`, `WarpCanvas.tsx`, `state/alignment.ts` |
| **Debug** | Engine internals (unchanged content, restyled), plus the plain "Performance (frame profiler)" readout of the `perf` / `perf_spike` channels — headroom, stage p95 table, threads, clips, last spike ([render-engine.md](render-engine.md) §2.9). | `Debug.tsx` |

A stored `wzrd.route` of `design` / `live` (the two rooms Show replaced) or `align` boots into Show; ⌘2 lands there too.

## The Show room: one room, fire and cue

`routes/Show.tsx`, one layout (split ids `show.*`, one `ui_layout.json` entry):

| Slot | What it is |
|---|---|
| Stage (`Stage.tsx`) | **Follows the aim**: a cue shows **PREVIEW** (the draft over the surface photo, regions tinted, cyan frame), the wall **WALL** (red frame). A cue shows PREVIEW even while the draft equals the wall (you aimed there to edit it), so the design leg renders whenever the aim is on the cue; aimed at the wall it idles. **The view flips instantly and a cue never fades:** a cue's clip change cuts on the design leg because PREVIEW is the operator's view; a wall change mirrored onto the draft (a fire, an auto-play step) fades there over the CLIP master like on the wall (render-engine.md "Clip fades"), and a TAKE crossfades over the CLIP master too. Only TAKE's armed state reads `useDraftDiffers`. Header: view tag, surface, dark ↔ lit, Regions; ↶ Undo, Code, ⤢ Stage (no subtitle line, no Hold: the stage always follows the aim). **When the picture is height-bound in a wide stage (a 16:9 wall) the header becomes one left column**: view controls, then Undo / Code / ⤢ Stage, the size at its foot (`useSideControls`: the column wins when it leaves the picture taller; it measures the section, so it can't flip-flop). **The stage pane's default height fits the picture to the width** beside that column (`Stage.tsx::useStageFit`, the deck below is the fill pane and keeps ≥ 240 px), so a 16:9 wall shows no dead bands; a drag on the edge stores an override, a double-click returns to the fit. The picture stays centred, so any leftover margin is even left and right. `ui_layout.json` schema 2 dropped the old stored `show.main/stage` / `bottom` heights once (`layoutStore.ts::loadLayout`). A map click aims the layer lighting that region, or opens a "lit by" menu when several do ("Clip decks" below); ⇧-click picks regions for a group. |
| Bottom | The deck grid: one row per layer, its header the layer's mixer strip ("Clip decks" below), then the feed pieces. Rows are dense on purpose (header 184 px, 86×48 tiles, a fixed 4 px sideways scrollbar on the rows and the deck tab strip via `.thin-x`, which resets `scrollbar-width`/`-color` to `auto` because WebKit ignores `::-webkit-scrollbar` while the global `thin` rule applies and shows the native overlay bar that grows on hover). ⤢ Stage folds it. |
| Side, top | `DeckPanel`, one row: **TAKE · BAR/NOW · CLEAR**. TAKE fades over the **Clip** master (one fade time for the whole desk since 2026-11-20; TAKE's own FADE fader is gone, and an old MIDI binding to `master.crossfade` drives the Clip fade). TAKE fires every cue; its hover lists every row it will fire (`actions.ts::pendingRows`: brings / changes / stops, `AGENT ·` for an agent's cue). **From the press until the fade lands (BAR's wait for the downbeat included), TAKE reads FADING… with no time: it starts all cue blue, and the wall's red sweeps in from the left behind a soft, slightly tilted edge (~20 % of the button) that `deck.mix` slides right until the button is all red** (no percentage or seconds: those read as a slow tool, not a deliberate fade). The red holds 1 s after the fade lands, then crossfades over 0.7 s back to the TAKE label (`DeckPanel.tsx`: `HOLD_MS`, `SETTLE_MS`; the sweep is one 3×-wide gradient strip moved by `transform`, so the ~10 Hz mix steps glide on the compositor). CLEAR (was PULL) drops every cue: the engine's `pull`, Undo in the toast. |
| Side, then | **Masters | Layers** tabs (`Show.tsx`, per machine `wzrd.show.sideTab`, default Layers) share the column under the deck, never both: **Masters** = the master faders (`MastersPanel`, show-room D7) over the **master effects** ("FX stack" section); **Layers** = the aimed layer's FX stack. The tab bar's right end holds the column's one **+** (`FxStack.tsx::AddButton`): it adds to whichever panel shows (each offers its add through `useAddSpec`: a master effect, an effect or generator on the layer's chain, or the first effect lighting a target with no layer), and is off when none does; it replaced the full-width "+ Add effect / generator" and "+ Add master effect" rows. A row header's **N fx** chip switches to Layers (`onRevealFx`). Blackout / flash / freeze are keys only (B, hold F, Z; `shortcuts.ts`): their buttons went unused. **Speed** runs 0–5× on an exponential fader (`SPEED_CURVE`: 1× at ~57 % of the travel, 1.5× at ~68 %), so the useful 0–1.5× range gets most of the throw; **Master** (brightness, 0–150 %) is square-law (`BRIGHTNESS_CURVE`: 1 % at ~8 % of the travel, 100 % at ~82 %, decimals below 10 %) so the dark end can be tuned below 1 %; Clip uses the log fade-time scale (`fadeTime.ts`). |
| Side, rest | The aimed layer's **FX stack** (below), on the Layers tab, with **no header** (Xander: wasted space): the name lives in the deck row (rename, duplicate, delete there), the edge fade of the region or group it lights is the last of its source's dials (`FxStack.tsx::SourceDials`), deselect is Esc. A target with no layer keeps a header (`LayerInspector.tsx`: leg badge, name + Dark / Lit by, ▸ edge fade, ×). A layer only the other leg has says so and points at the CUE | LIVE toggle. Generators come from the picker popover. |

**A tile has two click zones** (`ClipGrid.tsx::cueZone`, `Zones`): top ~72 % = FIRE (on a tile the wall plays already: **RETRIGGER**, a `clip.transport` seek back to its in point on the wall, never a stop; a generator only takes the aim), bottom ~28 % (`CUE_SHARE`) or ⌥ anywhere = CUE. **Stopping lives only on the row header's ■ / M, on the aimed leg** (on the cue: a stop cued, TAKE fades it out): a tile stop that always hit the wall stopped live clips while the operator was building a cue, and an aim-aware one would make the same zone fire the wall on one tile and edit the draft on the next. A retrigger tells the row auto-pilot (`rowAutopilot.ts::autopilotRetriggered`), or the jump back reads as a finished loop and it steps on. **The cue strip never removes:** on a tile the draft doesn't play it plays it there (in place of the row's last cue); on one it plays already (a cue, or the LIVE tile the draft mirrors) it only aims the cue at that row's layer, so you edit it on PREVIEW and TAKE it (`actions.ts::cueSlot`). A cue goes with the row header's ■ while aimed at the cue, or CLEAR. Hover paints the zones (red edge + FIRE, only the edge on a tile the wall plays already; cyan CUE / EDIT CUE strip). Marks: **cyan ring + CUED** = the draft plays it and the wall doesn't (a fire lands on both legs, so a fired tile is not "cued"); **red top bar + LIVE** = on the wall; **white outline** = the tile cursor. An OFF DECK tile has the same two zones (its strip, too, only aims). Firing one row while others are cued fires only that row; its mirror keeps the draft "the wall + your cues".

**Triage by keys** (show-room D11): ←/→ walk the cursor's row and cue each tile (one cue replaces the last, same row; a tile the draft plays already only takes the aim, as the strip does), ⏎ fires it, ⌫ cuts it from the deck (⌘Z restores it) and the cursor moves on, ↑/↓ change row and aim its layer, 1–9 / ⌥1–9 fire / cue slot N of the row, ⇧T clears what's left. The cursor is `useDecks.cursor` (`decks.ts` "the tile cursor": `stepCursor`, `stepCursorRow`, `nthTile`, `cutCursorTile`), the same one agents read as "this one". **Plain ⌫ acts on the deck only while the last press landed in the grid** (`gridFocused`), so it never deletes from a text field or the FX stack; **⏎ fires the cursor tile from anywhere but a focused button / link / switch** (eyes on the stage: ←/→ then ⏎). **Aiming a layer moves the cursor to its row** (header click, the stage, "lit by"; same column, `decks.ts::cursorFollowsAim`), so 1–9 / ←→ / ⏎ act on the row that's highlighted. Cutting a cued tile stops it on the draft, which can leave a stop cued for that row (CLEAR drops it).

**Wall dial tweaks are saved** (decision 10, `actions.ts::pin` → `saveWallDial`): a scalar on the wall plays as a pin (zero rebuild) and its value is written into the draft's scene (throttled `commitDraftMutation`), so it reaches `scene.json`; releasing it puts the draft back to the wall's scene value. A modulated dial stays a pin (writing a number would drop its driver); mixer `@` keys keep the design-pin mirror. **TAKE arming folds pins into values** (`legKey`: each leg's scene with its dial pins applied, plus its non-neutral `@` overrides, numbers rounded to 5 decimals because the engine echoes pins as f32): a wall pin and the same value saved in the draft are equal, so riding a wall fader never arms TAKE. At TAKE the live scene takes the value and the pin clears (design has no pin).

**An agent can hold the desk.** The MCP lamp's popover has the AGENT switch (`state/agentLive.ts`: this show, 24 h, kept over an app restart); while it's on the lamp reads AGENT in the wall's red. An agent's acts then run through these same actions on the wall (`state/agentDesk.ts`, `store.ts::onWall`) without moving the operator's room or aim, and the operator's hand on a fader ends the agent's glide on it. Why it lives here and not in the hub: [mcp-server.md](mcp-server.md) "The VJ's seat".

**Agent cues are tagged.** An agent's edit to the draft (the `changes` reverse-sync in `telemetry.ts`) adds the layers it touched to `store.agentCues`; their row chips read **AGENT** on a cue and TAKE's hover names them; TAKE and CLEAR clear the list. The chip shows only while the row still differs from the wall: an agent's edit can reach the wall without a TAKE (the draft following live), which leaves its id in the list.

**Clip transport.** A clip layer's FX stack shows `components/ClipTransport.tsx` on top of its effect rows, whichever step's dials are open (`FxStack.tsx::playingClip` finds the step playing the file: the layer, or the clip stage under effects; a generator, feed or still gets none). It used to sit in the source's dials, and a layer with any effect opens on its last effect, so the timeline went missing: ▶/❚❚, a scrub bar over the whole clip (outside the trim dimmed) and the time; ←/→ on the focused bar steps one frame (it stops the event, so the deck arrows don't fire). It acts on the aimed leg like a pin through the engine's runtime `clip.transport` (render-engine.md §3), polled at ~12 Hz while shown; the scene never holds a pause. Writes go through `actions.ts::clipPause`/`clipSeek`: one in flight per layer + leg, queued seeks collapsed into the newest. Dragging pauses, then resumes on release if it was playing. Stills get no bar. The clip settings panel shows the same bar under its name while that slot's file plays on the aimed leg (`clips.ts::clipPlayerOf` with the slot path), and nothing otherwise.

**One click replaces the draft** in one place, CLEAR, and there are no confirm dialogs mid-set (except a layer delete, below): the toast offers Undo (`actions.ts::draftSnapshot`: scene + pins + agent tags). A deck tab's ✕ asks twice. T / ⇧T read the shift key, not the letter's case (caps lock must not turn TAKE into CLEAR); B, F and Z work in Debug too.

**TAKE sends the press.** Only what design holds when TAKE is pressed reaches the wall (engine side: render-engine.md §2.6). `actions.ts::take` therefore sends every throttled write and the debounced draft push first (`flushThrottled`, `sceneCommit.ts::settleDraft`, which also waits for a push still probing), then promotes; the `groupsPending` flag and the agent tags it clears are read at the press, so a group edited or an agent cue made during the wait for the bar line goes with the next TAKE. The draft stays editable during the wait and PREVIEW shows those edits at once; they never reach the wall with this TAKE. No repo test pins the UI half: keep the reads above the first `await`.

**Pins across TAKE.** The engine's promote copies design's overrides onto live, so a wall mixer pin (`@opacity`, `@mute`, `@bypass`) is mirrored onto the draft when the draft has that layer, and a wall dial is saved as a value (above). Without it, a TAKE of an unrelated clip jumps a faded layer back in front of the crowd. The mirror misses a draft that lacked the layer at the time (the Console's "Add Crowd layer" puts a reader back pinless) or kept an older pin, so **a TAKE never raises a turned-down crowd**: `take()` caps each draft reader at the wall's level for its feed (`actions.ts::holdCrowdDown`, rule `scene.ts::crowdCaps`, pinned by `check_rules.ts`), and only the operator's hand on the wall fader brings it back up. **Solo never crosses:** `take()` clears the draft's solos first (a carried solo would hide what the TAKE brings), and `legKey` ignores `@solo`.

`TopBar.tsx` is shared and holds still in every room: project menu (`ProjectMenu.tsx`), rooms (Studio | Show as fixed-width tabs — Align is a once-per-gig room, so it and Debug live in the ⚙ **Setup** menu with the panel-layout controls; while you're in one it shows as an extra active pill),
tempo (beat lamps from the `transport` channel, BPM double-click/scroll,
TAP, `1` = bar line here), the **jobs pill** (running/queued renders per
TextureFlow backend + a thin aggregate progress bar · $ today; its popover
holds the render queue, `JobsPill.tsx`; **Studio only**: nothing about renders in flight shows in Show) and **hub lamp** (`HubLamp.tsx`; the desk calls the hub "MCP": the lamp reads MCP, its popover "MCP server", and every toast or note that needs the hub says "MCP server") — both "Studio + the hub"
below — health (Audio / LED / MIDI / FPS, plus an **Engine ↻** restart button only while the engine is down: the engine starts with the app, so a running one has no cell, and `engineRunning` is `null` until the first status so it never flashes at boot; next to FPS the **load meter** `LoadMeter` — a bar filled with `perf.load.ratio` (share of the 16.7 ms budget the busier of GPU/CPU spends, ~2 s window), a tick at `peak`, the gradient pinned to the track so the tip goes amber → red (both move by `transform` only, a counter-translated gradient inside a sliding pill: the 500 ms easing reruns at 2 Hz, so `width`/`left` would lay out every frame); tooltip names GPU/CPU ms and the heaviest GPU passes. It holds `perf` demand for good (2 Hz, a few KB); the **Audio** cell, `AudioLamp.tsx` + `src-tauri/src/audio.rs`, starts the audio server on click, see below). **Things that come and go** (ADOPT for agent edits, "Error — kept last good" after a failed hot reload, "Too heavy — kept last good" when the probe refused it, a click to the limits panel, the layout-unlocked chip) sit at the left end of the right-aligned cluster, so they never push the tempo or health around. It clips from its left edge below ~1200 px so ⚙ and `?` never fall off — help
overlay (`?`), toasts. While the engine is down a red banner under the bar
(`EngineDownBanner`) shows the reason and one "Restart engine" button. A
crashed engine restarts by itself first (`recovery.rs`, an `engine:crash`
toast; the banner stays only after a crash loop — render-engine.md §2.14), and
a GPU error the engine survived toasts from `hot_reload {target:"gpu"}`.

## The LED lamp

`LedLamp.tsx`, beside the Audio cell in the TopBar's health strip, is the desk end of the engine's LED link (`render-engine.md` §2.15: the wall's colours, light level and masters sent over OSC to the LED rig). Every launch starts with the link off and the cell greyed out. Clicking it asks for the LED controller's IP (`host` or `host:port`, port 9100 when left out; prefilled with this machine's last one); Enter or Connect turns the link on, and a target that doesn't parse is refused with the reason shown. While on, the popover shows the status line, the target and Stop. The setting goes through `state/ledOut.ts` → shell commands `led_get` / `led_set` (`src-tauri/src/led.rs`), which hand it to the running engine and save only the target per machine in `settings.json`: on/off holds across project switches and engine restarts within the run, never across a relaunch.

**The rig check** (below the link in the same popover; `src-tauri/src/rig.rs`, commands `rig_check` / `rig_fix`, replacing the old terminal wizard `scripts/rig_connect.sh`) runs on every open: one SSH round trip to the Pi (the operator's own keys, `BatchMode`, so the Mac never holds ledctl's password) reads the Pi's addresses, ledctl's service state, the cable to the Gledopto, the Gledopto's `/json/info`, and ledctl's `/wzrd`, `/state`, `/audio/state`, `/masters`. Rows: Pi (same network, Tailscale direct, or relayed = warn), ledctl, LEDs, Wall, AKAI, Audio, each `ok` / `warn` / `bad` / `skip` with at most one fix button run on the Pi (`start_ledctl`, `eth_up`, `reboot_gledopto`, `listen_on`; a closed list, then a re-check). The address it finds fills the IP field while the link is off. Nothing about the rig lives in the repo: the SSH login is saved per machine in `settings.json` → `led_rig.ssh` (first run: the repo `.env`'s `PI_SSH`; a login starting with `-` is refused, it would be an ssh option), the Gledopto's host is read from ledctl's config on the Pi. Dropped from the wizard: updating the Pi's ledctl checkout and the AKAI pad-press test (the AKAI row only sees a connected controller). The browser seat (`wsBridge.ts`) doesn't carry `rig_*`.

- **The dot is the engine's `led` connectivity cell, not the setting:** grey off, green packets leaving, amber host not resolved or send errors, red the colour tap failed (switch off and on). The cell is a 1 Hz heartbeat, so for up to a second after switching on the lamp shows amber.
- **Green never means "received".** UDP has no reply; whether the rig gets the packets shows on the LED controller's own page.
- **The link keeps the live leg rendering while OUTPUT is off** (30 packets a second then, 60 with the output on).

## The Audio lamp and the audio server

The dot is the engine's OSC freshness, not the server's process state: a running server whose destination isn't the engine's :9000 stays red. The shell starts the server at every boot without its page (`WZRD_AUDIO=0` opts out; a missing checkout or failed start is silent until a click). One that dies later is started again within 15 s, its last log lines kept in the app log. A click attaches to or starts the server, then opens its page in a new tab of the default browser; a click during the boot start waits for it rather than spawning twice. It never passes the server's `--open` (nor runs the audio repo's `make start`, which adds it): the page opens only on a click, and a click may attach to a server that is already running. **The app never shows audio levels or onsets:** the lamp says connected or not, and tuning happens on the server's page.

- **Ports come from the checkout's `configs/main.yaml`, never constants.** They vary per machine, and 8765 (the server's default WS port) can belong to something else. "Is it running" fetches the page and checks its title, so a foreign process on the port leads to a failed spawn with the server's bind error in the popover, not to opening the wrong page.
- **Always the Rust engine, never the Python one.** The audio repo's `master` holds both (same CLI, config, OSC and WS); a checkout counts only if it has `engine/server/Cargo.toml`.
- **Rust binary, always through `cargo build --release -p server`** (under a second when unchanged, so a pulled checkout never runs stale). A failed rebuild falls back to the existing binary, for a venue with no network for the pinned toolchain. `pnpm tauri dev` leaks cargo's env into this process, which would override the audio repo's toolchain pin, so it is stripped.
- **FFT off through `--no-fft`** (WZRD reads only bands, onsets and BPM): runtime only, so the checkout's `main.yaml` keeps its own value for manual runs. Only a server this app started gets it; one started by hand keeps its setting.
- **Mic permission belongs to whoever launched the app** (the terminal under `pnpm tauri dev`). Expect a denied mic to look like silence, not an error: green lamp, flat levels on the server's page.

## Feeds in the app: a reader and the piece behind it

A reader (`image: { feed }`, [render-engine.md](render-engine.md) §2.11) is an ordinary layer with its own deck row: its header carries a FEED tag (`LayerRowHeader.tsx`), its panel reads "Reads ✦ Feed crowd", and its fader, mute, solo, effect and dials work as on any layer. **`image.feed` must stand alone,** any other key is a load error, so nothing may spread into it: `ImageRow` is read-only, an effect switch carries the object whole, and `clips.ts` replaces `image` rather than merging.

- **A deck click on a reader's row replaces its feed with the clip** (the row's layer takes it, as any clip). The Console's readers are on `all`, so they get their own row; clips aren't filed there (no render is made for `all`).
- **A generator picked on the row drops its `image`** as on any layer (`clips.ts::playGeneratorInto`: the picker's Generators tab, ✦), and TAKE then takes the feed off the wall. Accepted: picking one is a visible act and `reading` goes false. An effect added to the chain never does, `surfaceWarp` included: the chain write puts the feed on the first effect (`fxChain.ts::rewrite`).

**The section under the deck's rows** (`components/FeedPieces.tsx`) shows the piece playing on each feed, one mixer row per layer; a click unfolds its dials, stages included, and colours and clips aren't dials. It reads the sticky `feeds` channel (`store.feeds`, hydrated with `last_payload`), not a scene, so it is the same in both rooms, follows a piece change on its own, and isn't there when nothing plays. **Writes go through `actions.ts::pinFeedLayer`:** throttled like a pin, on no leg and never through `sceneCommit`, because these layers are in neither leg. They end with the piece, so the header carries the **Crowd** fader (`CrowdFader`): the wall fader of every reader of that feed, the one that stays through piece changes (operators reached for the piece rows to turn the crowd down and saw it come back with the next piece). The section is keyed by piece id so a change ends a drag, and a trailing write for a piece that has left is dropped, or a layer id shared with the next piece would catch it. A modulated dial shows its rest value with a ∿ (the channel doesn't stream); dragging pins it for the turn, double-click releases.

## FX stack and effect picker: chains, groups, thumbnails, rename/delete

**The FX stack** (`components/FxStack.tsx`; chain model `state/fxChain.ts`, edits in `actions.ts` `*ChainEffect` / `setChainStrength`) is the picked layer's chain, top to bottom in signal order: one row per effect, the last being the layer's own ("last: lights the wall"). **The source has no row** (the clip the first effect reads, a plain-clip stage, or the generator the chain starts from; Xander: the bar was wasted space, the deck row names it): its dials show when no effect row is picked, which is a chain with no effects, or a click on the picked row (`SOURCE` focus). The chain is a compact list pinned above the dials, so what runs on a layer is in view the moment a clip is clicked, however many dials a generator has; clicking a row shows its dials underneath, clicking it again the source's (default the last row; the pick is remembered per layer for the session). **It must read as one stack** (operators missed that two boxes were two stacked effects): every row the same card with a step tag in a fixed column (`Row`'s `step`: FX 1, FX 2…), 3 px apart, and the picked row lit (a wider bar on its left edge, border and fill in its scope's tint). **Whose dials show is colour-coded by scope** (`index.css` `--scope-*`, a `scope-*` class sets `--scope` for `text-scope` / `bg-scope`…; `FxStack.tsx::Scope`): **green = the source** (clip or generator), **violet = one of the layer's effects**, **orange = a master effect**. Every row carries its scope on its left-edge bar and step tag; the dials pane's background and the picked row's fill are the same 10% tint of it (`index.css` `.scope-tint`, plain CSS rather than Tailwind utilities so it hot-reloads; `DIALS_PANE`), so the picked row and its dials read as one box and mid-scroll the dials still say whose they are. **The dials have no title bar**: the picked row names them (Xander: a second copy of the name was wasted space). The colours stay clear of the legs' cyan/red, modulation's magenta, feeds' lime and the amber "new" dot; the faders keep the leg's colour. **The dial actions sit in the row's ⋮** (`useDialItems`, `RowMenu`; a shader source has no row, so a generator's, or an effect tile's effect's, sits on `FxStack.tsx::SourceLine`, a clip-line-sized `Generator ✦ Name ⋮` / `Effect ⧉ Name over clip ⋮` atop its dials in the shape of the clip's `ImageRow`, and on the tile's right-click menu, 2026-11-20: Xander missed it once the source row went): **Save as default** (`makeSettingsDefault(name, {layer, leg})`: exactly those dials, pins included, on the aimed leg, stages too; greyed for built-ins) **and Copy for agent** (below). A row header's **N fx** chip jumps here (`FxStack.tsx::revealFx`: aims the layer, scrolls the list to the row whose dials show and the dials to the top; nothing in the stack folds). **Clicking a generator tile** (fire or cue) does the same with the Source row picked (`revealGenerator`), so the generator's dials come up; a plain clip tile changes no focus. A row has its name and modulation dot in a fixed column (36% of the row, so every row's stop button and slider line up), a **stop button** (■: one click sets strength to off; lit red while off, and a click then brings back the strength it cut, full if none; 2026-11-20, Xander wanted a one-click kill), a **strength slider** filling the rest of the row (0 = off … 100%; the engine's `@bypass` pin as the dry amount 1 − strength, cleared at full, render-engine.md §2.1: zero rebuild; on the wall a wall pin that lands on the draft too; double-click = off ↔ full; the row carries a wash in the leg's colour as far and as strong as the strength, and goes dashed + struck through at 0); it is a size above the dials on purpose (`Fader` sizes `strength` vs `dial`, which the dial pane's other rows and the MOD chip match): at one size the two read as the same control ⋮ (move up/down, Replace…, Duplicate) and **×** (remove, one click; also the master effects' rows: both use `EntryTools`). **Drag a row by its name to reorder** (`FxStack.tsx::chainGrip` over `rowDrag.ts::dragToReorder`, the deck rows' pointer drag in its `lift` look: the row follows the cursor, the others slide aside, a release settles it into the gap and the move renders inside `flushSync` before the offsets go, so no row jumps back for a frame; `moveChainEffect(layer, entry, to)` / `moveMasterEffect(id, to)` take the target place). The column's **+** (on Layers) opens the picker popover (`PickerPopover.tsx`, FX | Generators): an effect appends, a generator becomes the chain's source on the layer's row (`decks.ts::playGenerator`); on a target with no layer the pick creates one as a cue. Back to a clip: click one in the deck row. An amber dot on the **+** = the picker's New group holds a shader not seen since it arrived (`effectLibrary.ts::useUnseenNew`, cleared when any picker popover opens). It works on the aim's leg: aimed at the wall, structure edits go through `commitToWall`. Rules the chain write keeps (`fxChain.ts` header): **the layer's id stays the chain's top**, so an effect moving into or out of the last place changes id and its pins (dials, `@bypass`, not the mixer's `@opacity`/`@mute`/`@solo`) move with it (`actions.ts::chainPins`: one write per pin, its end value, so two effects trading ids are never unpinned in between, and an id new to the chain is cleared of pins a past effect left on it); **the clip rides on the first effect**, re-seated on every reorder or removal, and **a clicked clip feeds the chain's first stage** (`clips.ts::isFilterStage`), so effects survive clip changes; **a source entry never moves**. The last effect off leaves a plain clip, or a deck generator playing through `videoClip` under the same layer id (the row stays). Only an old-shape top-level `gen_<id>` layer gaining an effect is wrapped in a new `fx_<row>` layer (`switchLayerEffect`). **In Live an added effect arrives at strength 0** ("+ Add effect", a card dropped on a row, Duplicate; master effects too), so the operator rides it in; on a cue it is at full. For a layer's chain the `@bypass` pin and every pin a chain rewrite moves travel inside the wall's `live.load` (`commitSceneMutationNow`'s `wallPins`): the appended effect takes the layer's own id, so a separate pin write would land on the old top effect, or a frame late. **The draft has no such load:** its pins on ids the old plan runs wait for the scene push (`pinAfterPush`; a pin is a sync call and beats the async `scene.load`, so sent at once the old chain plays with the new chain's pins and an effect at strength 0 shows at full), pins on new ids go at once. The window left is the pin's round trip after the plan lands; closing it needs `scene.load` to take pins as `live.load` does. **One seat per engine for chain edits:** a second UI seat (a browser on :1420 beside the app) moves pins the first seat's store never hears of, and its next scene push then runs an effect unpinned. A memory effect may sit anywhere in a chain, and a generator may feed one. They guarded an engine crash that is fixed (render-engine.md §2.4 "Clears and carries"); dropping them is open. **Focus survives a move** (menu or drag; it follows the position for one render, then the new id); Replace with the effect already running is a no-op. **A whole-number descriptor `step` quantizes the fader** and shows integers (`dialRules.ts::dialStep`); finer steps stay hints. Faders capture the pointer on the bar itself and end the drag on lost capture; a move landing on the value already sent sends nothing.

**Master effects** (`components/MasterEffects.tsx`, edits in `actions.ts` "master effects"): the scene's `post` chain (render-engine.md §2.1: filters over the whole composite, cut to the regions' union), the show's look on every layer. Same rows, tools, ⋮ (with Save as default) and dials as the stack (`FxStack.tsx::Row` / `EntryTools` / `AddPicker`, `LayerParams::Dials`), painted in the master scope's orange (rows tagged MFX 1, 2…). **Room-wide like the masters, not a cue:** every edit lands on both legs at once, whatever the aim, so it never arms TAKE: structure through `commitOnLeg(…, 'live')` writing the draft's whole list (a leg that drifted, e.g. after an undo, which rewinds the draft only, is realigned by the next edit), a number dial through `live.setParam` mirrored onto the draft (no rebuild), a colour or map pick as one scene edit on both, strength as a `@bypass` pin on both legs (`setMasterEffectStrength`). The routing sits in `setSceneParam` / `writeModParam` (`isMasterEffect`), so `Dials` needed no branch; it is rendered with `leg="design"`. **A pane of the side column under the master faders, not a modal:** anything over the stage rect hides the native preview under the webview (the hole rule, "Mechanisms"), and the side column is the only room that leaves the stage whole. It fills the Masters tab under the faders (`Show.tsx`, pane `masterFx`); the layer's FX stack is the Layers tab. It used to swap in for the FX stack behind a Master FX button. **Two folds give the dials height** (per machine, `useStoredChoice`): the ▾ in the Master effects header (two or more effects) folds the list to the picked effect's row with a `+N` count; the ▴ in the faders' corner folds the six masters into one strip of live readouts (pane `masters` takes `Pane.folded`, a fixed size that ignores the stored one; MIDI and keys still ride them) and a click on the strip opens them.

The effect picker (`components/EffectPicker.tsx`, inside the one popover `PickerPopover.tsx` that serves the column's +, Replace and a row's ✦; state + disk in `state/effectLibrary.ts`, its only writer; menu `ui/ContextMenu.tsx`). **The popover stays open after a pick** (✕, Esc or a press outside closes it) so the operator can cycle the library mid-show: each caller gets `again` (the previous pick of this open picker was the same tab) and swaps instead of stacking — + Add effect replaces the effect it just appended (`actions.ts::replaceLastChainEffect`), a row's ✦ the same on the layer its previous pick went on (never the selected layer, which may have moved; a pick that put nothing on a layer makes the next one append), the master effects' + Add replaces the focused entry, a ✦ generator drops the slot the previous pick made (`playGenerator` reports `made`; the last one tried stays). Its frame takes the leg picks land on: red + **LIVE** chip on the wall, cyan + **CUE** on the draft (✦ generators always cue; master effects always count as live). The tab is remembered across opens and restarts (`localStorage` `wzrd.picker.kind`, overriding a caller's `initial`), each tab's scroll for the session. Each card has a tiny **cost dot** (green / yellow / orange / red = too heavy to load; hollow = not measured yet; tooltip gives ms): that effect's GPU cost judged alone (render-engine.md §2.6), so the operator weighs it against the live fps. The picker re-polls `effect.describe` while any effect is unmeasured.

- **Effects vs Generators:** one picker, two tabs (`kind`, the popover's FX | Generators switch). The side is derived, never stored: a shader with a clip-needing `image` input is an effect, any other a generator (`scene.ts::needsClip`; the MCP's `_is_generator` is the same rule), so an agent's new shader lands in the right tab's New by what its descriptor declares, and editing the descriptor moves it. Groups aren't typed: one shows on a tab if it holds a card of that tab or nothing yet, so an empty group shows on both. From a row's ✦ a Generators pick cues it on that row through the row's slot for the shader, adding one if needed (repeat picks don't pile up slots), and an FX pick goes on the row's layer (`dropEffectOnRow`); a card dropped on a row files a slot at the cursor without starting it, like a clip. Rejected: a `kind` field or an agent-chosen folder, which could disagree with what the shader actually reads.
- **Search box** (header row, sticky; matcher `state/effectSearch.ts`; focused on open and on a tab switch, so typing filters at once; the popover's top edge stays put as results shrink, `ui/Popover.tsx`): while it has text the sections give way to one flat grid ranked by score, ignoring fold state; Enter takes the top hit (never toggling the running effect off), Esc clears. Every query word must hit the name, section, a dial or the descriptor's `description` (`effect.describe` carries it, built-ins have none). Typos only count when nothing matches without them: tried first-class, "print" ranked a paint effect (one letter from "paint") above halftone.
- **Sections:** **New** (effects no group lists — every agent-authored shader lands here until filed; hidden when empty), the operator's named, foldable **groups**, the agents' groups (`agent_groups.json`, read-only here, marked `agent`, polled every 2 s; a card the operator files in their own group leaves it), then unfiled **Built-in**. Groups + fold state live in `<effects>/library.json` (`{version, groups:[{id,name,collapsed,effects}], newCollapsed, builtinCollapsed}`; Tauri `effect_library_read/write`, the write names its scene path so a late write after a project switch is dropped). `<effects>` is one folder every show shares, `~/WZRD/effects` ([effects-library.md](effects-library.md)), so none of this is per project. A group holding only generators is hidden, or it would read as empty. **Writes run one at a time, latest doc wins** (`persist`): a new group + its first card is two edits at once, and two writes in flight landed out of order.
- **Drag a card onto a deck row** = "+ Add effect" on that row's layer: it goes on the end of its chain, aimed (`actions.ts::dropEffectOnRow`); a generator card files a slot there instead. Drag onto a picker section to file it. Drag onto "+ Group" to start a group with it. A card lands at the cursor (bar marks the slot; a folded or fixed section takes it at the end / by name). A group's header drags to reorder groups (`effect-group:<id>`; deck rows must refuse that prefix). A `[data-drag-scroll]` panel (the deck grid's rows, the FX stack's list and dials, the master effects' list and dials) scrolls when the cursor nears its top or bottom edge, faster nearer the edge, and keeps scrolling while the cursor overshoots it by up to 120 px within its width (the deck tabs above the rows). All are pointer drags (`ui/media/pathDrag.ts`, payload `effect:<name>`): Tauri's native drop handler swallows HTML5 drags, so `draggable` never fires `drop` in the shell, only in a browser seat. Switching to an effect that reads the surface by itself drops the layer's clip (`switchLayerEffect`).
- **`videoClip` has no card** (`EffectPicker`'s `shown`): it is "no effect", labelled **No effect** everywhere (`displayName`); a plain clip's stack shows no rows, only its source's dials. Rejected: a "Plain clip" card — redundant with removing the last effect, and picking it on a generator layer swapped the generator for an empty player, leaving a dead ✦ slot.
- **Clip effects are dark without a clip:** an effect with an `image` input samples transparent until a clip is bound, with no error. Its card says "needs clip"; in the FX stack a chain with no source and no clip shows a hint in the source's dials ("Dark until you click a clip…", `FxStack.tsx::SourceDials`).
- **Right-click a card:** Copy for agent · Rename · Update thumbnail · Make current settings default · Move to ▸ (groups / New group…) · ✕ Delete (red, no confirm, Undo toast that re-upserts the saved source — the thumbnail isn't restored). Built-ins get Move only (their defaults item is greyed: no file to save into).
- **Make current settings default** (`makeSettingsDefault`): writes the dials of the layer showing the effect (selected layer first; design pins count) into the `default`s of its `descriptor.json` through `effect.upsert`, with an Undo toast. So agents and the Fader's double-click see them too, in every show; the repo's `library/effects/` keeps its own. A modulated dial keeps its old default (the toast names it): a descriptor default is one value. **An effect switch carries only dials moved off the old effect's default** (`movedDials`, plus the clip), otherwise `gain`, on all 29 library effects, would never reach a saved default; turning the effect off still keeps everything, as above. Right-click / double-click a group header: rename, delete (its effects fall back to New). New groups go on top.
- **Id and display name:** a shader's id is its folder name and never changes after it's made: scenes and every show's decks link to it. Rename only writes `labels` in `library.json` (`renameEffect`; show names through `displayName` / `effectLabel`, never a raw id), so it works mid-show and can't break a link in any show. Names are unique across the catalog, because an agent resolves "change the burning flame" against them; `engine_tools.py::_effect_labels` reads the same file (pinned by `test.py effect_labels`). Rejected: renaming the folder and rewriting what links to it, because decks live per show, so other shows broke and the set of writers kept growing. New ids stay readable rather than random, so `upsert_effect` guards them: creating refuses an id or display name already taken (ignoring case and punctuation: `_name_clash`, `test.py effect_labels`), and changing one takes `update=True`. Without that an agent's generic `fire` silently overwrites the shared shader in every show. Not guarded: reusing a deleted id wakes other shows' "shader gone" slots. The engine's folder-renaming `effect.rename` RPC and `scene.reload` had no caller and were removed (2026-11-10).
- **Delete acts on the folder** (`effect.remove`, render-engine.md §2.3 RPC table): the menu item reads **Delete from WZRD…** and asks first in the shared `askConfirm` dialog (confirm pre-selected, Enter takes it), because it removes the effect from every show, not from a layer. It refuses only while a wall layer runs it (`scene.ts::effectUsers` on the live scene; the toast names the layers). Everywhere else it takes the effect off first, so the operator can cycle the picker on a cue and delete the one just tried, with the picker staying open: `actions.ts::stripEffectFromCue` (every draft layer's chain in one ⌘Z step through `fxChain.ts`; a layer whose source is that generator leaves the draft; master FX through `removeMasterEffect`, both legs) and `decks.ts::dropGeneratorSlots` (every deck of this show). The toast's Undo restores the shader and the deck slots; ⌘Z restores the layers. The picker then forgets that pick, so the next one adds instead of swapping out a kept effect (`PickerPopover.tsx`). Its slots in other shows read "shader gone".
- **Thumbnails:** `effects/<name>/preview.jpg` (same file the global effects library ships), read as data URLs by `effect_thumbs`. "Update thumbnail" = `effect.thumbnail` on the selected layer if it runs that effect, else the first design layer that does; as its own effect or as a chain stage (a deck generator is its layer's source stage), and the picture is that layer's light. `useAutoThumbs()` (mounted while the stage shows PREVIEW) captures one automatically 1.5 s after a design layer first shows a thumbnail-less project effect — i.e. at the defaults `switchEffect` sets, or the agent's params — once per effect per session.

## Map picker: a dial that picks a conditioning map (2026-11-04)

A dial with `ui.picks: "map"` (the `map` dial of every effect's surface-map trio, [effects-library.md](effects-library.md)) renders in the FX stack's dials as a picker, not a fader (`LayerParams.tsx::MapRow`). Its value is a catalog index into `library/conditioning_maps.json`.

- **Closed:** ‹ [thumbnail + short name ▾] ›. ‹ › and the arrow keys (while the control or the open list has focus) step through the maps the show has, in catalog order, wrapping; the keys stop propagation so ↑↓ don't select layers. **No mouse wheel**, like the faders (the wheel scrolls the panel). The list stays open on a click, so clicking down it auditions each map; Esc / outside click closes it. Writes go through `useSteppedDial`, shared with `OptionRow`: a cue writes the scene, the wall pins.
- **Data** (`state/conditioningMaps.ts`): the catalog is **compiled in** (imported JSON, as the engine `include_str!`s it), so app and engine agree on every index; short labels live in its `LABELS` table (a new catalog id shows its prettified id until one is added); a show's own slots (`growth_show_<n>`, `source: "show"`) take the show's name for them from maps.json `labels` (`mapLabel`), and empty slots never appear in the footer's "not in this show"; `what` is the tooltip. Which maps the show has: `<project.dir>/conditioning/maps.json`, fetched through `hub.ts::mediaUrl` (asset protocol in the shell, the devport's `/file` in a browser seat). Thumbnails: each `<id>.png` shrunk once to a 128 px data URL, cached per show.
- **Missing:** a held map the show lacks (the default `surface_mask` on a show built before it existed, depth maps without depth) still shows, struck through and marked "missing"; the list's footer names the catalog maps the show doesn't have. maps.json unreadable (403, no shell): the whole catalog is offered, thumbnails that fail stay blank.
- **Refresh:** on a show or pack change, and maps.json is re-read each time the list opens (the hub rewrites it when a depth map lands). Trap: PNGs remade in place with an identical maps.json keep their old thumbnails until the pack reloads; there is no file watcher on purpose.
- **Dimmed** (`Dials`): `map` and `map_mode` at half opacity while `map_amount` is 0 and not modulated (they do nothing then); still playable.
- `vite.config.ts` `server.fs.allow` lists `../library/conditioning_maps.json`, or the dev server refuses the import from outside the package root (a build doesn't care).

## What a tile carries over from another show's wall

Tiles cross shows by ⌘C in one and ⌘V in the next (the deck clipboard is module state and
outlives a show switch), by "Save as…", or by a hand-copied `decks.json`. Two things in a
tile belong to the wall it was made on (`state/wallBound.ts::slotIssues`): a generator's
**map dials** (`ui.picks: "map"`: a catalog index, so the copy reads a map the new show may
lack; the engine then reads a show's own growth order as `growth_wall` and any other map as
empty, silently) and a **clip in another show's folder** (a clip tile's file, or an effect
tile's `params.image.clip`). Such a tile gets a ⚠ above its caption; click =
`components/WallBound.tsx::TileIssuesModal`: pick one of this show's maps
(`setTileMap`, which also writes the draft while the tile plays, or `mirrorGenerators` copies
the old value back), re-render the clip here, keep it (`slot.wallOk`), or remove the tile.
Re-runs of a recorded render go through `forThisWall` (mcp-server.md "A record's args…");
`MissingInputsModal` (App-level) asks when the show lacks an input. No ⚠ while the show's
maps are unknown (`have` null), or for a `map` dial whose `map_amount` is 0.

**Bringing a whole show's decks along** is show setup's **Decks from** (`components/setup/DecksFrom.tsx`:
a select of the shows that hold tiles, with deck / clip / generator counts; on the new-show
form and in the Regions step, where "Import now" appears once the show has a pack). The pick is
kept per show (`setup.ts::decksFrom`, localStorage) and used once, after the next build that the
scene took, because targets are fitted to the new pack. `decks.ts::importDecksFrom` calls the hub
(mcp-server.md "Another show's decks into a show") and, for the open show, commits the layers
itself on both legs. Use this instead of hand-copying `decks.json`.

**A modal stays on the screen, not just in the page** (`ui/media/modalState.ts::useOffscreenInsets`,
used by `Modal`). The window opens at 1500×950 and can't go below 1100×720, so it can hang off a
smaller screen (a projector plugged in changes the display; a window dragged half off), and a dialog
sized in `vw`/`vh` then has its footer off screen. `Modal` pads its backdrop by the part of the page
outside the monitor's work area. The numbers come from Tauri (`outerPosition`/`outerSize`/`currentMonitor`):
the webview's own `screenX`/`outerWidth` are zeros, and Tauri's inner size counts the title bar.

## Projects + engine restart (gig A1)

A **project** is a folder with a `scene.json` under the projects root
(`WZRD_PROJECTS_ROOT`, else `projects_root` in settings, else
`<repo>/projects` — the MCP's default). A show folder without one yet (setup
not past Regions) still appears in the switcher as *in setup*, from the hub's
`existing_projects`; clicking it opens Show setup, not the engine (the Rust
`projects_list` only knows scene files). The engine's scene dir is fixed at
boot, so **opening a project re-roots the in-process engine** (shutdown +
boot on the same windows, ~150–250 ms; host side in
[render-engine.md](render-engine.md) §1b "Re-rooting"). Each project brings
its own pack, effects, `alignment.json` and `session.json`
(masters, knobs) back. "Restart engine" is the same move on the current
scene — the crash recovery, which the shell also makes by itself after a
crash (render-engine.md §2.14).

- Shell: `src-tauri/src/projects.rs` (`projects_list`, `project_current`,
  `project_open`, `engine_restart`). A failed open re-opens the previous
  project and returns the error; a failed boot leaves the shell up with
  the reason (`engine_status.last_error`) instead of dying.
- **Per-machine `settings.json`** in the Tauri app config dir
  (`~/Library/Application Support/build.gigabrain.wzrd/`): `recent`
  (scene paths + `opened_ms`), optional `projects_root`; unknown keys are
  preserved. With no
  `WZRD_SCENE` / `--scene` the app boots the most recent project — a
  Finder launch works — and with no recent one, the example show
  (`projects.rs::example_show`: `library/shows/fey` copied once into the
  projects root, so the tracked folder never gets the engine's or the
  autosave's writes; a show already named `fey` there opens as it is).
- Webview: opening takes two clicks (arm → "OPEN", the wall goes dark for
  a moment). `actions.ts::openProject` first **settles** in-flight scene
  commits into the old project (`sceneCommit.ts::settleCommits`); every
  hydrate then starts from `store.resetProject()` + `dropPendingCommits()`
  + `resetActionState()`, so nothing of the previous engine leaks in.
  Hydrate fires on the engine coming back (status edge) and on the
  shell's `engine:project` event, deduped (`App.tsx::rehydrate`).
- **Save as… (studio D2, S21)** — the only explicit save; everything else
  autosaves. Project menu → name (default `<show>-copy`) →
  `actions.ts::saveProjectAs` settles scene commits + `session.save`, then
  `fork.rs::project_save_as` copies the show into a **sibling folder**:
  every root `*.json` (scene files, session, alignment, decks, ui_layout,
  project), `packs/` and the design draft
  `.wzrd/design.scene.json`; `effects/` only for a show that plays its own
  (`effects_home::plays_own`, a `.local` marker: the test scenes), since every
  other show plays `~/WZRD/effects`; media (`generated/`, …) are **not** copied —
  every relative `"clip"` in the copied JSON becomes the absolute path
  into the original, so both shows play the same files. Temp folder +
  rename (no half fork); an existing name refuses. Then it opens the fork
  (same scene file name). Like any open, both legs boot from the saved
  scene, so the fork's wall = the design that was on screen.
- **Delete** — hover ✕ on a project row → one confirm modal →
  `projects.rs::project_delete` moves the folder to the macOS Trash. Only a
  closed `scene.json` show directly under the projects root (`deletable_dir`):
  a recent scene elsewhere shares its folder with non-show files, so it gets
  no ✕. Forks reference clips by absolute path into their original, so
  deleting the original loses them (the modal says so). The modal lives in
  `ProjectMenu`, outside the popover, which closes on any outside press and
  paints above modals.
- **Auto-save snapshot** — project menu row (switch, age, two-click Restore;
  Restore also on the engine-down banner), `autosave.rs`, on by default
  (`settings.json` `autosave`). Every 120 s, if the show changed, one file:
  `.wzrd/autosave.json`. Not a save of unsaved work (`scene.json` already
  trails each edit by under a second): it is the rollback point when the
  current state is the problem, and the only place the **live** scene reaches
  disk. Restore writes live into `scene.json` and design into the draft, because
  a boot brings up live from `scene.json` and restores the draft into design, so
  no engine change was needed; `projects.rs::open_with` applies it between
  engine exit and boot, since the exit saves `session.json`/`alignment.json`
  over anything written earlier. The show's `effects/` is left out (the engine
  plays the shared `~/WZRD/effects`) unless the show plays its own (`.local`);
  an older snapshot that carries `effects/` still restores, writing those files
  back only into such a show, so a restore never resurrects a folder nothing
  reads. **Trap:** the snapshot is deliberately not
  replaced until the show changes after opening, and never while the engine is
  down, so a relaunch can't overwrite what you came back to restore. Boots a
  crash-looping show can't reach the menu: then copy from the file by hand.
- **Relink missing (studio D3)** — project menu button (shows the missing
  count) or click a ⚠ deck slot. `relink.rs::relink_missing {scene}` looks
  at every deck slot, every `"clip"` in the design scene the UI passes; per missing file: same render id (same extension) in
  `library.db` → same fingerprint → a walk of the library roots + the
  projects root (stat everything, fingerprint only size matches) → for a
  file the library never saw (no id/fp), its file name. It rewrites
  `decks.json` (under the decks write lock) itself; the
  scene map comes back to the UI and goes through `sceneCommit` (the one
  scene-write path), so LIVE picks it up on the next TAKE. The folders the
  files turned up in are then listed through the hub (indexing them), so
  slots get thumbnails back. Measured: a moved 6-clip folder → 7 refs
  fixed in 72 ms (walk); re-moved → library lookups in 2 ms.
- Test fixtures: `wzrd-app/scripts/fixture_projects.py` builds
  `projects/fixture-a` + `fixture-b` (example pack, real HAP clips carrying
  the embedded `wzrd` tag and registered in `library.db`, a "Main" deck);
  `--add-clip <project> --region <id>` simulates an agent render landing.

## UI refresh rate

The native preview presents every projector frame while it shows the wall,
and 30 Hz while it shows the draft (where the cap also paces the design leg's
render); telemetry batches run at 30 Hz (`UI_REFRESH_HZ` in `engine.rs`); CSS
animations stay at display rate. Why: [render-engine.md](render-engine.md) §2.5.
**`WZRD_UI_HZ=<hz>`** (read at engine boot; `0` = every frame) sets the draft
view's cap.

## Projector output — the OUTPUT pill (2026-10-15)

Resolume's Output menu: the engine output window is created **hidden** and
the operator turns it on from the TopBar **OUTPUT** pill (pill → display =
two clicks). Hidden reads as occluded, so the engine renders offscreen and
presents nothing (render-engine.md §3.1) — off is free, on is instant, no
engine restart.

- Shell: `src-tauri/src/output.rs` (`output_displays` / `output_state` /
  `output_set {target: off|window|display, display}` / `output_options` /
  `output_identify`; pushes `output:state` + `output:displays`). Webview:
  `components/OutputPill.tsx` + `state/output.ts`; the browser seat reaches
  the same commands through devport.
- **Display target** = borderless window covering that display at
  `NSMainMenuWindowLevel + 1` (above its menu bar and Dock), shown with
  `orderFrontRegardless` so key focus — and every UI shortcut — stays on
  the operator window. The display holding the UI is disabled in the list
  (a borderless above-menu-bar window there would bury the UI with no way
  back); only the list guards it, the shell's `output_set` and `WZRD_OUTPUT`
  accept that display. Use **Window** for single-screen testing.
- **Operator-window fullscreen is simple fullscreen, never native**
  (`output.rs::guard_operator_window`): native fullscreen claims a Space and,
  with "Displays have separate Spaces" off, blanks the projector. The green
  button, View ▸ Enter / Exit Full Screen and ⌃⌘F all call the same toggle.
  The menu item is ours, swapped in for Tauri's stock one (which does nothing
  on this window): simple fullscreen hides the title bar, so the menu bar at
  the top edge and the shortcut are the only ways out. ⌃⌘F is caught twice on
  purpose, by the menu item and by `shortcuts.ts`; whichever sees the key
  first swallows it, so it never toggles twice.
- **Persistence:** output is off at every launch. One exception, for a restart on an
  unattended night: while the AGENT switch is on, the desk goes back to the display that was
  live when the app stopped (`resume`, `state/output.ts::resumeOutput`). Per machine (`settings.json` → `output`): last display **by
  name** (indices shuffle on replug; duplicates get ` (2)`), `hide_cursor`,
  `keep_awake` (an `NSActivityIdleDisplaySleepDisabled` assertion held only
  while live). **Flips + fit + edge fade** live in the project's `alignment.json`
  (render-engine.md §2.8 — they describe the install) and are written via
  `state/alignment.ts::setOutputTransform`, not by `output.rs`.
- A watcher thread checks displays every 2 s, off the main thread: on macOS
  it compares a CoreGraphics key (ids, bounds, current mode's pixel size;
  `mac::display_key`) and asks the main thread for the full list (names,
  native modes) only when that key moved. A vanished target display
  turns the output **off** (never onto the operator's screen) and the pill
  goes red with `lost`; when it returns, the output goes back on by itself,
  unless a target (off included) was picked meanwhile. The Mac stays awake
  while it waits. A target that moves or changes mode is covered again.
  Both times the window is placed at once and hidden and placed again 3 s later (`reseat_soon`):
  on the EPSON the first placement left the wall dark although the engine presented. A display not in its native mode (CoreGraphics
  `kDisplayModeNativeFlag`) gets an amber dot and a "set it to native"
  note.
- Closing the output window (window mode) = output off, not quit.
- Scripted launches: `WZRD_OUTPUT=window` or `display:<idx>`
  (`WZRD_DISPLAY=<idx>` still works) turn it on at boot — AFK fps gates
  need this, a hidden window measures offscreen frames.

## Clip decks (studio plan D1, 2026-10-15; was the gig's clip grid)

**Clip fade master:** the Masters panel's **Clip** fader + its mode set how a
row changes what it plays, clip or shader clip (engine side: `render-engine.md` §2.4).
It is engine-wide, and it is also TAKE's fade (`promote` defaults to it); scale: `ui/fadeTime.ts`. The
fader is `ui/MasterFader.tsx`, a vertical `Fader`; given a `mode`, its label is the
control (▾, the current mode in its tooltip) and opens a `ContextMenu` of the modes,
so the mode takes no row and every track in the bank lines up. The Clip modes are the layer blend modes, same names and order (`MastersPanel.tsx` maps `scene.ts::BLEND_MODES` onto the engine's persisted indices); `black` is listed only while the engine holds it (an old session, or the crowd's `feed.go`). The **Master**
(brightness) fader tops out at 150 % (`brightness.ts::BRIGHTNESS_MAX`, also FLASH's
level); a stored value above it reads as the top until the fader is moved. BLACKOUT
and FLASH share one memory (`brightness.ts::brightnessKey`): while F is held, B toggles
the level under the flash, so the last press shows and letting go of both, in any
order, lands where the master started (every order pinned in `check_rules.ts`).
The **Wall** fader beside it is the Wall correction master (0–100 %, engine-wide,
saved in the show's `session.json`; `actions.ts::setWallCorrection`): what it does is
[wall-model.md](wall-model.md) "The inverse".

Resolume's clip stacks, per show, in `<project>/decks.json` (contract L6:
`{"schema":1,"active":name,"decks":[{"name","rows":{target|"_unassigned":
[{path,id,fp,settings?,source?}|null…]}}]}`, a target = `<region id>` | `group:<id>`). Slots reference **library files in place by
absolute path** (+ render id + fingerprint for Relink) — a clip from
another show's folder plays without a copy. One deck is shown at a time;
**switching decks never changes what plays**. `ClipGrid.tsx` + `state/decks.ts` + `state/clips.ts` + shell `src-tauri/src/decks.rs`.

- **Rows are layers** (show-room D4, Resolume's grid). A row key is `layer:<layer id>` (or `_unassigned`); `doc.layers[id] = {select, autopilot?, label?}` keeps what each layer lights, its auto-pilot and its display name. Shown rows (`decks.ts::deckRows`): the draft's layers in scene order with wall-only ones slotted in after the layer they follow, then **dormant** rows (a layer in neither leg whose row still holds clips in this deck: dimmed, DORMANT; firing one of its clips brings the layer back under the row's id on its saved target), then Unassigned while it holds tiles. `decks.ts::tidy` keeps `doc.layers` in step with both scenes (a layer's selector recorded; a row no scene has and no deck holds clips for, forgotten) and runs the old-file read path; it waits for the pack and the draft, or old rows would all land in Unassigned. **A layer whose id changes has its rows and record follow** (`followLayer`: an old-shape generator layer rebuilt by a play, by "+ Add effect" wrapping it under a new `fx_…` layer, or by auto-pilot); the UI never renames an id. A dormant row brought back while a stage still holds its id takes a fresh id instead (`clips.ts::rowLayerIn`; ids share one space with stages, the engine rejects a clash), and `tidy` re-keys a row left on a wrapped generator's id onto the wrapping layer (`healWrappedRows`, for shows saved before the wrap followed).
- **The filing rule** (`state/deckRows.ts`, pure; the hub's twin `wzrd_mcp/deck_rows.py`; one vector file `deckRows.vectors.json`, both halves run by `test.py mcp`, the app's via `pnpm check:deck-rows`): a render made for a target goes to the first row whose layer lights exactly it **and can play a clip** (a chain, `videoClip` or a clip effect; scene layers first, then dormant rows; among several, one the deck being filed into already fills, so two layers on the full frame don't split a deck's clips), else a new dormant row `clip_<target>`, else Unassigned. **Old target-keyed rows** (`<region>`, `group:<id>`, `_canvas`; rule 11) are filed by the same rule, their clips after the landing row's filled slots. Why "can play a clip": a layer whose effect makes its own picture (a generator) would lose it to the first clip fired there; the old app played clips on a separate `clip_<target>` layer beside it, which is what the dormant row recreates. Change the rule in both halves and the vectors together. Studio "+ Deck", Finder drops off a row, the hub's `add_to_deck` and Relink all file by it; the shell's `deck_place` looks only at `doc.layers` (else writes the old key, which the read path files).
- **A row plays into its layer's chain** (`clips.ts::playSlot(slot, RowRef)`): a clip goes to the first filter stage's `image`, else the layer's own (a layer whose effect makes its own picture becomes `videoClip`); a **generator** becomes the chain's source stage `gen_<id>` (the slot ↔ stage link: which tile is on, knob overrides kept with the slot, params mirrored back), on a plain layer through `videoClip` (`fxChain.ts` reads that as `plain` over the source; taking the last effect off keeps the layer id). That costs one offscreen pass per playing generator, accepted so the row keeps its identity. A memory filter can't read a stage: the generator is refused with a toast. ■ / stop = the layer plays nothing and **stays, dark**, with its faders and effects. **A stop fades over the CLIP master** like a clip change (render-engine.md "Clip fades"; `live.load` and design edits both run `begin_clip_fades`): the layer's own `image` loses its clip or its `stage:gen_…` source, or an old-shape `gen_<id>` layer retires. **Trap: on a chain with a filter stage (2+ effects) it cuts**, as does a clip→clip change there: the clip sits on the first stage's `image`, and the engine fades only a layer's own image, never a stage's (`fades.rs::fading_layers`). Fixing that is engine work (fade the reader when a stage upstream changes source). A layer missing on the leg a click acts on comes back as the other leg's copy (its FX), else a plain clip layer on the row's target. Old-shape top-level `gen_<id>` layers still play; a slot played onto one rebuilds it as a plain layer under a fresh `clip_…` id and its rows follow. **Every scene edit a slot makes is `stopOn` / `playInto` in `clips.ts`**, one commit per act; don't write `image.clip` from anywhere else. Rows are independent: two layers on one region are two rows, each firing its own clip at once, light adding up.
- **Row header** (`LayerRowHeader.tsx`, the old Layers tab merged in): the name (double-click or right-click → Rename edits it, on either leg: a display name, below), FEED / DORMANT / AGENT / CUED (the draft plays something else) / NEW / EDITED / STOPS (wall-only: TAKE removes it) tags, **TOO HEAVY** (red: the engine refused the bake of the layer's effect or one of its stages, the `bakes` channel; hover = why and what to change, click = Debug's "Effect cost limits" panel, `Debug.tsx::showEngineLimits`), the **blend** chip (add / lighten / screen / multiply / alpha / luma in a `ContextMenu`, violet when not add; not a native `<select>`, which WebKit clips at 16 px; `actions.ts::setLayerBlend` writes the layer's `blend` through `editLayer`, so on the wall it changes at once like the target; render-engine.md "Additive blending") and the **N fx** chip (click = jump to its FX stack, above) on the top line, then "lights" and a bordered ▾ chip naming the target (opens the target popover: regions, groups, and as one surface / each separately / one at a time, everything a layer's target says), the row auto-play (⟳ + ▾), then **■** (stop what the row plays on the aimed leg: on the wall now, or a stop cued; disabled when it plays nothing there; key M) and the opacity fader (dimmed when the layer is only on the other leg). Mute, solo and the per-layer wall fader are gone; a mute / solo pin from an older session still plays and shows as a MUTED / SOLO chip that releases it (`actions.ts::releaseMuteSolo`). **The selected row's outline is the aim's colour** (`ring-deck`, cyan on a cue, red on the wall). Click = aim; right-click = rename, duplicate, Clear memory (memory effects only), copy for agent, delete. **Drag a header by its name or lights line to reorder the rows** (`components/rowDrag.ts::startRowDrag` over the shared `dragToReorder`: pointer events, an insertion line between the draft's rows, Esc cancels; `actions.ts::moveLayer`); only a layer the draft has moves (not DORMANT, STOPS or Unassigned).
- **"New layer"** (⌘N, "New layer…" on any row header's right-click or the grid's empty area, an inline button while there are no layers; `LayerTargetPopover.tsx` + `state/targetPicker.ts`, show-room D5; without a button the popover hangs on the aimed row's header, else the last one, `newLayerAnchor`): name ("Layer N"; it makes the id and, when the id can't spell it, the display name), the regions as a checklist, all ticked; All / None; the groups as one-click presets (right-click: rename, delete group; double-click a region: rename it); with several ticked, how it lights them (as one surface, each separately, one new every 4 bars, one fixed, and with every region ticked **Full frame**: `{canvas: true}`, the whole frame unmasked, so light also lands between and around the regions, where "as one surface" over all regions stays masked to them; `actions.ts::withMembers`). It is the only way the popover reaches `canvas`; unticking a region drops Full frame back to one surface. Stage clicks tick regions while it is open (Popover `keepOpenWithin` the stage, which is clickable on any view then). `actions.ts::selectorFor`: all → `{all}` (+ `merge`), one → `{region}`, a group's exact members → `{group}`, any other set → a new group named after the layer (`identity.json`), then `{group}`. Create = `createLayer({select, name})`: a plain `videoClip` layer **on the wall, dark**, aimed. A dark region's "+ Add effect" still builds its layer as a cue (an effect shows light). The same popover edits a layer's target (`setLayerSelect`, a scene edit: on the wall at once through `commitToWall`) from the row header's lights chip.
- **Row auto-play** (`state/rowAutopilot.ts`, App-level, any room; controls in `components/AutoPlayControls.tsx`): the header's **⟳** toggles it, its **▾** sets the order (row order, or shuffle: a bag, each tile once before any repeats) and the row's play time (Auto = one loop of a clip, 8 bars of a generator; N loops; N seconds). Kept as `doc.layers[id].autopilot = {mode: next|random, deck, hold?, off?}`, with the deck it steps through: the one shown when it was switched on, then **the deck of each hand fire, cue or retrigger on the row** (`decks.ts::followDeck`), so firing a deck-B tile on a row switched on in deck A carries on after that tile in deck B's row instead of jumping back to deck A's first tile; switching decks alone changes nothing; `off` keeps the order and time while it's off (a record without `off`, as older shows have, is on). **Per tile** (`Slot.auto`, the clip settings panel, or a generator's right-click → Auto-play…): Skip (never picked; a click still plays it) and its own play time, which wins over the row's. The tile's first top-left mark (`ClipGrid.tsx::AutoToggle`) flips Skip with one click: a pause mark, always shown on a skipped tile, whose picture is also dimmed; on a tile auto-play may pick, nothing shows until hover. `auto` lives on the slot, so it moves with the tile to another row or deck. A "loops" time on a generator means its 8 bars. When the play time is up (a clip's wraps read from its `clip.transport` at 4 Hz; a bounce counts out-and-back by time; seconds by the clock; a retrigger restarts the count), the row plays the next / a shuffled slot on the leg it plays (wall if fired, draft if only cued) through `playSlot(…, leg)`, which never moves the aim or the selection. Skips NEW (not while the AGENT switch is on), skipped, missing and converting slots, generators whose shader is gone, and for 10 min a tile the engine just refused; waits while nothing plays on the row. A step is a fire to the code (same `playSlot` → `commitToWall` → `live.load`), so it fades over the CLIP master and look on the wall and, mirrored, on PREVIEW; not bar-quantized. On a row only cued, it cuts like any cue. Trap: a clip held at speed 0 (or paused) never finishes a loop, so on a loops / Auto time the row sits on it; a seconds time still steps. **On a wall row it holds while the draft cues something else there** (another clip, a stop, the layer removed): a wall step is mirrored onto the draft, so stepping would overwrite the cue; it resumes after TAKE or CLEAR. Renaming a deck carries its rows' auto-pilot; deleting it turns them off. A clip that joins a free-running playhead mid-clip gets a short first loop (open).
- **The stage's "lit by"** (`Show.tsx::onRegionClick`): a region lit by one layer (on the view shown) aims it; by several, a menu lists them; by none, the region is picked (its "+ Add effect").
- **Full frame**: a layer on `{ canvas: true }` (render-engine.md, `canvas` selector), the whole frame with no region mask, for calibration. Show setup's **Make an alignment clip** checkbox (Surface step; `components/setup/AlignmentOptions.tsx`: a checkbox + thumbnail per map from the hub's catalogue, each simulated on this show's wall via `/api/surface/alignment/previews`, click = Lightbox; the pick saved per machine, `wzrd.setup.alignmentClip`) makes "Lock in this crop" call `decks.ts::startAlignmentClip`: the hub's `alignment_clip` job, and the shell's `deck_place {dir, row: "_canvas", slot, replaceSuffix}` (`decks.rs::place_in`, any show's folder; deck "Main", else the active one) puts its slot first on the canvas layer's row, dropping the previous `*_alignment.mov` from whichever row it sits on. The slot reads "converting" from the job feed.
- **Tiles**: (no leading ■ tile: the row header's ■ stops a row.) CUED = cyan ring + CUED tag, LIVE = red top bar + LIVE tag (`clipsByLayer` over both legs, absolute paths). **Whatever a row's layer plays shows on that row**; what it plays with no tile in this deck gets a dashed `OffDeckTile` after the slots (click stops it; right-click puts it back on the deck, `restoreToDeck`). Deck housekeeping never touches LIVE: ✕ on a live tile says so.
- **Clip sound:** ♪ on a deck's tab lets its clips be heard on the wall (`Deck.sound` in `decks.json`, sent by
  `decks.ts::useClipSound`); the level is the Masters panel's **Sound** fader, 0 = off (render-engine.md §2.16).
- **Deck tabs:** create (+), rename (double-click), reorder (drag a tab: it lands before or
  after the tab under the cursor, by which half; a bar in the aim's colour marks the spot, the
  ghost carries the deck's name; `ClipGrid.tsx::DeckTab`; the strip is `data-drag-scroll-x`, so
  any drag near its left / right end scrolls it to the off-screen tabs; every child is `shrink-0`,
  so many decks scroll the strip instead of squeezing a tab or the rename field),
  delete (✕ then "delete?" within 2.5 s; a show keeps ≥ 1).
- **Filling:** Studio's deck dialog (`components/studio/DeckSend.tsx`; key `D`, a tile's
  right-click, the grid header's "→ Deck N", the record's "+ Deck…"): the selection goes to
  one deck, existing or new (a new one is named after the open folder and becomes the shown
  deck; an existing one is never switched to), onto the layers ticked there. No layer = each
  file on its render's target row, else Unassigned; one = all there; several, or "N new" (plain
  clip layers over every region as one surface, what ⌘N makes) = equal runs in grid order.
  Everything goes through `decks.ts::importFiles(…, into)`, the Finder-drop import below, so
  raw video is encoded on the way. **Copy** / Studio's ⌘C (`copyFiles`) puts the same slots on
  the deck clipboard instead: ⌘V in a deck pastes them after the tile last clicked. Why a
  dialog and not a drag: the deck grid lives in another room. Layers are scene-wide, not
  per deck, which is why the dialog offers the scene's layers and a count of new ones rather
  than "layers for this deck". Agents append into any deck,
  by default their own `agent_<topic>` tab (`add_to_deck`, [mcp-server.md](mcp-server.md)
  "Agent shelves"); they never remove, reorder, switch the shown tab or play. Their
  slots carry **`new: true`**: an amber dot on the tile, "· N" on the deck tab
  (`ClipGrid.tsx::NewCount`), cleared by the first click that plays it, cue or fire
  (`decks.ts::markSeen`, also from a Generators card). The row auto-pilot (above)
  skips NEW tiles, so nothing an agent files plays without a human act. **"More like this ×N"** in a
  clip's settings panel re-runs its render (`state/moreLike.ts`, shared with Studio's
  record footer; a paid one shows the estimate and needs a second click) and files
  the jobs into this deck and row through `add_to_deck`'s job ids. The selected
  tiles + last clicked tile (`useDecks.cursor`) are mirrored to the hub for agents
  ("this one"). There is no INCOMING strip any more (renders belong in Studio). Drag a
  slot to another row / slot to re-file (all deck drags — slot,
  deck tab — are pointer drags, `ui/media/pathDrag.ts`). **Onto a tile** (`ClipGrid.tsx::useTileDrop`):
  its middle half swaps the two (`tradeSlots`; a multi-selection inserts instead), its left /
  right quarter inserts there and closes the gap the tiles left (`insertSlots`, a row is a
  list); an empty slot or the row's background keep the old place-in-the-gap `moveSlots`.
  **The rows are one regular grid**: every row shows the same columns (the longest row + a
  spare, at least `MIN_COLS`), so every clip has an empty cell above and below it and a drop
  there stays in that column: the operator stacks clips that pair across layers. The rows
  scroll sideways together in the grid's one scroller (headers `sticky`, the feed section
  under them held in view); its `data-drag-scroll-x` value is the header inset, where the
  drag's left scroll zone starts (`pathDrag.ts::scrollX`). **A tile
  drag resting on another deck's tab shows that deck mid-drag** (`DeckTab`, 450 ms); dropped
  on the tab, the tiles move into it on their own rows (`moveToDeck`). Because the drop then
  lands in a deck the tiles aren't in, `noteTileDrag` records the deck they left and every
  drop op pulls from it (`dragSource`); a tile that changed deck keeps playing where it was
  (`followRefiled` diffs only the deck on show). A slot playing on the aimed leg
  plays on the row it lands on and stops on the old one, in one scene write; to
  Unassigned it just stops; an idle slot stays idle; aimed at the wall the move is on
  the wall at once, on a cue the wall follows at TAKE. **This
  lives in `decks.ts::editDecks` (`followRefiled`, a before/after diff of the deck on
  show), not in the drag**, so every edit that changes a slot's row gets it, a Finder
  re-drop included. **An edit re-renders only what it changed:** ops edit a
  scratch copy, then `state/reshare.ts` swaps every deep-equal part back for the
  old object (also on a re-read after another seat's write), `missing` keeps its
  Set while its contents hold, and `ClipGrid` reuses a row object whose fields
  held, so the `LayerRow` / `SlotTile` memos hold for untouched rows and tiles
  (a generator's dials mirrored back, `markSeen`, tidy). ✕ on hover removes it (the file
  stays) and stops it in the draft if it was playing there (`removeSlot` → `stopSlot`, draft
  only whatever the aim).
- **What a delete leaves behind.** Removing a tile, a deck or a layer never deletes a video
  file (only **Delete from disk…** does); it edits `decks.json` / the draft. The WZRD-own
  leftovers each have one cleaner: a tile's own picture goes a day after no slot names it
  (`decks.rs::thumbs_in`); a row no scene has and no deck holds a clip on goes in
  `decks.ts::tidy`; the engine's knob overrides in `session.json` for an id nothing holds
  (in neither leg, no generator slot `gen_<id>`, no dormant row) are cleared once per show
  open (`decks.ts::pruneOverrides`). Trap: prune overrides only at open and only with both
  legs' scenes read; mid-session ⌘Z can still bring the tile or layer back,
  and a leg not read yet makes the wall's layers look gone.
- **Selection + clipboard, Finder-style** (`decks.ts`, "selection + clipboard"):
  ⌘/ctrl-click toggles a tile into the selection, ⇧-click selects from the cursor tile to
  this one in grid order (row after row; the cursor stays as the range's anchor), both
  **without playing it** (a plain click still plays and selects just that one). macOS sends
  ctrl-click as a context menu, so `SlotTile`'s `onContextMenu` takes ctrl + left button as
  the toggle. ⌘A selects the aimed layer's row, a second ⌘A the whole deck (`selectAll`).
  The ⌘-keys take ctrl too (`shortcuts.ts`). ⌘A, ⌘C, ⌘X, ⌘V, ⌘⌫ and Esc act on it;
  dragging a selected tile moves the whole selection (`moveSlots`). The ⌘-keys
  only fire while the last press landed in `[data-deck-grid]` (`trackGridFocus`),
  so ⌘A / ⌘C elsewhere keep their usual meaning. The clipboard is in-app (slots,
  not files) and survives a deck switch: that is how clips get copied between
  decks. A path sits in a deck once, so pasting a clip the deck already holds is
  skipped with a toast (cut + paste moves it); a copied generator gets a fresh
  `generator:<id>` (sharing the path would link both slots' dials through
  `mirrorGenerators`), a cut one keeps its own. ✕, ⌘X and ⌘⌫ all go through
  `removeSlots`, silent on purpose (Xander, 2026-12-28: no popup per removed tile). **⌘Z**
  puts the slots back in their columns (`undoRemoveSlots`, only while their deck is on show),
  in order with the draft's edits; a cue the removal stopped is the next ⌘Z. No redo; other
  deck edits have no undo, decks are outside `history.ts`.
- **Tile kinds at a glance** (`components/tileKind.ts`, shared with the FX stack's source line;
  every kind has a mark since 2026-11-20, when Xander couldn't tell an effect tile from a clip): a
  clip has a grey **CLIP** chip and ▶ in its caption; a
  generator slot has a violet border, a **GEN** chip and ✦ in its caption; an **effect slot** (a
  generator slot whose effect needs a clip, `scene.ts::needsClip`, with the clip set in its
  `params.image`) has a green border, an **FX** chip and `⧉ Effect over clip` in its caption. An effect
  slot plays as the row's source stage (`clips.ts::playGeneratorInto`), so the effect runs over its
  own clip; agents file these by writing `decks.json` (no MCP verb yet). **Right-click an empty
  slot** for the picker (`ClipGrid.tsx::EmptySlot`): a generator becomes a GEN tile there, an
  effect an FX tile over the row's nearest clip tile (left of the slot first, with its settings;
  `decks.ts::addEffectTile`), cued on a playable row; cycling the open picker swaps the tile it
  made. A generator / FX tile's right-click menu also has **Save as default** (its slot's dials). A generator or effect
  tile without a picture of its own shows its shader's `preview.jpg` (the effect picker's
  thumbnail); without that it reads "no preview".
- **Finder drops** (`ClipGrid.tsx::useDeckFileDrop` → `decks.ts::importFiles`
  → the hub's `/api/clips/import`, [mcp-server.md](mcp-server.md) "Playable
  clips"). The row comes from hit-testing the cursor (`data-deck-row`,
  `data-deck-slot`), not from `usePathDrop`: a native drag sends no pointer
  events. On a row = that row, consecutive slots; on the grid off a row = each
  file's own region, else Unassigned; off the grid = ignored; a dialog's
  `useFileDrop` wins over the grid. The slot is written at once, pointing at the
  file its job will write, and reads its state from the job feed
  (`job.args.out === slot.path`): "converting…" over the source's thumbnail →
  the clip, or "⚠ failed" (click = retry). `fillLanded` gives a slot the id + fp
  it couldn't have before its file existed, or Relink couldn't find it. A file
  sits in a deck once, so re-dropping a clip moves it and keeps its settings.
- **Clip settings** (right-click a slot, `ClipSettingsPanel.tsx`): the slot's
  `settings` are the clip's own `image` param (fill, frame, rotate, speed, loop,
  trim, trigger, transform; §2.1 of [render-engine.md](render-engine.md)), in one
  column: Picture, Playback, the tile's auto-play. In the Show room it lies over the
  side column under the deck (`Popover`'s `cover`: the `show.side` panes except
  `deck`, so the stage stays visible and TAKE reachable); any press outside it,
  the tile included, closes it. Without that column it hangs off the tile.
  **Blend** (`mirror_blend`) appears beside Zoom, sharing its row, only while the
  clip mirrors (its own Mirror, or Auto on a Mirror show).
  **Beat sync** (in the Direction row) swaps the Speed fader for a length in beats
  (`ClipSettings.beats`): the clip follows TAP, which sets the tempo *and* where the
  beat falls (`actions.ts::tapTempo` fits a line through the taps); the wall and the beat
  lamps ease there over 8 beats or the clip fade, whichever is longer. Switched on, it
  guesses the length at 120 BPM, the tempo beat clips are made at; agents pass it
  (`add_to_deck`'s `{"clip", "beats"}`). A synced tile shows ♩N.
  **Speed has detents** (`state/cadence.ts`): the engine never blends clip
  frames, so each one holds a whole number of output refreshes, and only clip
  rates that divide the output's refresh (60 Hz: 60, 30, 20, 15, 12…), multiply
  it, or match the source (1×) hold evenly. A pointer drag within 2 % of one of
  those sticks to it (`Fader`'s `snap`, pointer only so ⇧-arrow nudges can always
  leave); the caption tags the speed **even** / **source rate** / **uneven**
  (amber). The refresh is the output display's (`outputHz`, 60 Hz when unknown).
  Each show's stored speeds were snapped to the nearest healthy one once, on
  load (`decks.ts::snapStoredSpeeds`, marked by `cadence: 1` in `decks.json`),
  so a speed set off-detent later is kept.
  `clips.ts::playSlot` writes them when the clip is triggered, so a row's clips
  never inherit each other's settings; `updateClipSettings` also applies them to
  a clip playing on DESIGN (it never restarts: the stream carries over) and
  trails the file write by 250 ms for slider drags. A slot with no settings is a
  render made for its surface: engine defaults, which line up with the wall.
  Footage that isn't gets `DROP_DEFAULTS`: the target's tight rectangle, filled
  the show's way (`fit: 'auto'`), and it keeps fitting when moved, because
  `bounds` is per target. **The show's clip fill** (`project.json` `clip_fill`:
  mirror, the default, fill, fit, stretch, rotate ±90°; picked in the wizard's
  Show step) is what `auto` means: `clips.ts::imageParam` resolves it when the
  clip is put on a layer, so the engine never sees `auto`, and a clip already
  playing keeps its fill until it is triggered again after the show's changes.
  Slots saved before this carry an explicit `fill` and stay that way (Reset
  moves one to `auto`). **Every trigger
  restarts the clip at its in point** unless the slot is set to Free-run
  (`restart: false`): `clips.ts::imageParam` writes `restart: true` by default,
  because the engine's own default (the free-running clock) made a freshly
  fired clip look like it took over the previous clip's time. A slot's old
  `gain` (the retired Level fader) is ignored: a layer's level is the mixer's.
- **A tile owns its picture** (`state/tileThumbnail.ts`): a slot's `thumb` names a JPEG in
  `<show>/.wzrd/thumbs/`; without one the tile shows the shared picture (a clip's library
  thumbnail, a generator's or effect tile's shader `preview.jpg`). **Update thumbnail** (a clip's
  settings panel, a generator's right-click, key **P** on the cursor tile, key **U** on the tile the aimed row plays now, wall first) takes it from the
  layer that plays the tile now, alone and with that layer's FX stack off: the shell's
  `tile_thumbnail` passes the chain's effect ids (`fxChain.ts::readChain().fx`) as `bypass` to
  the engine's `layer.snapshot`, so the picture is the clip with its own settings, or the
  generator with its dials, never a layer effect, a master, another layer or the surface. The
  tile must play: the snapshot comes from the leg the stage shows, else the other leg that
  plays it (an idle draft decodes no clip frames and reads black). A black frame (a
  concat clip's dark gap between shots) is refused with a toast and the tile keeps its picture. Why the tile and not the
  file: copies of one clip or generator carry different settings, and a shared picture made
  them all change together; a tile retake never touches the library thumbnail (the Studio
  grid keeps the file's own frame) or `preview.jpg` (the effect picker's, retaken from its own
  right-click). Every retake writes a new file, so a duplicate, a paste or the same clip in
  another deck starts with the same picture and parts ways when one is retaken. Pictures no
  slot names are deleted once a day old (`decks.rs::thumbs_in`, on the read that serves them
  as data URLs: a dot-folder is outside the asset scope). **Reset thumbnail** (the same menu;
  ↺ in the clip panel), shown only on a tile with its own picture, goes back to the shared one.
  Trap: a clip can sit only once in a deck (the path is the slot's identity), so two looks of
  one plain clip need two decks, or an effect tile.
- **A clip tile with no picture fills itself in** (`tileThumbnail.ts::fillMissingThumbnails`,
  run after each slot-info fetch): a file on disk with no thumbnail goes to the hub
  (`POST /api/library/index` with `paths`), which indexes it and takes a frame from its
  middle. Why: a clip copied into a show folder keeps its render id, so its slot looks
  complete, but no folder listing ever indexed the copy and it read "no preview". Tried once
  per file per session; with the hub down it waits for the next deck change. Trap: once
  indexed, the library thumbnail wins over a `<stem>.thumb.jpg` taken earlier.
- **Delete from disk…** (same panel, `DeleteFromDiskDialog.tsx`): unlike ✕ / ⌘⌫ (deck
  only), it trashes the file: the .mov alone or with its .mp4 (the slot's `source`, else a
  same-stem .mp4 beside it), each choice with its MB; .mov + .mp4 is listed first and
  preselected whenever the .mp4 exists; a .mov already gone drops its ".mov only" choice for a
  note. One click, no second confirm, because it's
  the 30-min soft delete with an Undo that restores the files *and* the tile (`dropSlots` =
  `removeSlots` outside ⌘Z). **Trap:** `/api/library/delete` expands to the render's
  same-stem siblings by default (a .mov takes its .mp4 along), so anything that must delete
  exactly what it showed passes `siblings: false` (`softDelete(..., { siblings: false })`).
  Studio opens the same dialog on its selection (⇧⌫, or **Delete from disk…** in the
  right-click send dialog's header; `useStudio.diskDelete`), without `fromDeck`: the files
  go to the trash through `studio.ts::deleteMedia` and no deck is edited (decks holding them
  are named, they show missing). An .mp4's pair there is its same-stem .mov.
- **Smooth** (same panel; hidden unless `GET /api/clips/smooth` says available) bakes a
  new file beside the clip, then `swapSlots` re-points every slot of the show and the DESIGN
  layer at it, settings kept, with `slot.original` = the file as imported
  (`decks.ts::rebake`, reusing a file already made); the tile shows a pulsing "smooth 4×…"
  badge (`baking`) meanwhile. Smooth keeps the duration, so a rate and trim carry over. Two
  seats editing at once race on the scene: a seat mid-edit can write the old path back.
- **Seamless** is the Loop row's third choice (next to Loop and Bounce): a clip setting
  (`loop: 'seamless'` + `seam`), cross-faded live by the engine, so nothing is baked and it
  works with a trim. Its **Fade** dial (0–15 s on a cubed taper; the engine plays at most half the trimmed clip, and the readout says so) shows only
  while Seamless is picked, under the Loop row, like Blend under Mirror. Slots on a file the
  old Seamless baked (`*_seamless.mov`, `isBakedSeamless`) still play and show as Seamless;
  the first loop, fade or smoothing change moves them back to `slot.original` (`setLoop`).
- **Two writers, several seats.** The app writes the whole doc with
  a compare-and-swap on the file's mtime (`decks_write {doc, baseMtimeMs}` →
  `"changed"` if another seat — webview, browser seat — wrote in between →
  re-read, re-apply the op, retry once). While a grid is mounted the file
  is re-read every 2 s (refcounted `useDecksLivePoll`), so another seat's
  edit shows up without a reload. The hub's `add_to_deck` also writes it,
  append-only, with its own compare-and-swap (`shelf_tools.py`), and relink
  rewrites slot paths (`relink.rs`). `decks_read` also returns `missing` (slot
  paths not on disk) → amber dashed "⚠ missing" tile. A file that doesn't parse (an
  agent's edit caught mid-write) is an error and stays as it is.
- **Migration, once:** a show with no `decks.json` gets one deck "Main"
  from the old `clipgrid.json` filing + `generated/*.mov` (region from the
  embedded tag / old sidecar), absolute paths, written on first read. Fingerprints
  (`decks.rs::fingerprint`) match the hub's byte-for-byte (`<size>-<sha1
  of first + last MiB>[:20]`, tested).
- **Signals (S6)** to the hub's `/api/library/signal`: `deck_add` on add;
  `played` + seconds when a clip leaves the LIVE scene (`usePlayedSignals`,
  App-level). An engine restart or show switch resets the clocks without
  a signal (it blanks the live scene, which isn't "left the wall").
- Commands: `decks_read`, `decks_write`, `deck_slots {paths}` (id + fp for
  new slots), `library_items {paths}` (thumbs/labels for slots); all have devport twins.
  `wzrd-app/scripts/fixture_projects.py` writes a "Main" deck directly.

## Studio + the hub (studio plan A1/A2, 2026-10-15)

The content side of the app. The plan with its decisions S1–S22 and
contracts L1–L6 is [../TODO/studio-content-library.md](../TODO/studio-content-library.md);
the hub's own side (routes, `library.db` schema, jobs) is
[mcp-server.md](mcp-server.md).

- **The hub** is `python -m wzrd_mcp` on `127.0.0.1:8787` (`/mcp` for
  agents, `/api/*` JSON for the app), a separate process that owns
  `~/WZRD/media/.wzrd/library.db`, jobs, the Studio selection and spend.
  `src-tauri/src/hub.rs`: at startup a monitor thread calls `GET
  /api/hello` — a WZRD answer = attach, unless its `usage` says nothing
  uses it (no running job, no call in flight, no open `GET /mcp` stream, no
  agent call in the last 60 s; `hub.rs::in_use`): then **restart** it, so
  an app restart brings `wzrd_mcp/` edits live (a hub too old to report
  `usage` is attached). A foreign answer = red lamp "port
  taken" (never spawn), nothing + a live `hub.lock` pid = wait, nothing
  else = **spawn detached**: absolute `uv` (`WZRD_UV`, else
  `~/.local/bin/uv`, `/opt/homebrew/bin/uv`…; a Finder launch has no
  `PATH`) `run --directory <repo> --extra mcp --extra engine
  python -m wzrd_mcp`, own process group, output appended to
  `.wzrd/hub.log`, a reaper thread so no zombie. The hub **outlives the
  app** and exits itself after 1 h idle; the monitor re-checks every 3 s,
  emits `hub:status`, and **respawns a hub that went down** (at most every
  30 s, `RESPAWN_EVERY`; never over a foreign answer). Agents talk to the hub
  directly, so a down lamp alone leaves them without tools; and the hub can
  idle-exit with the app open, because macOS throttles a hidden app's polls
  overnight. "Start MCP" / "Restart MCP" (SIGTERM the pid, wait ≤ 30 s for it and the port —
  uvicorn drains open long-polls — then SIGKILL, then spawn) do. Repo dir:
  `WZRD_REPO`, else this checkout (compile-time). Commands: `hub_status`,
  `hub_ensure`, `hub_restart`, `hub_call {method, path, body}` — the thin
  `/api` proxy (a dependency-free loopback HTTP/1.1 client, chunked
  replies handled, 60 s timeout for the job long-poll).
- **Reads work with the hub down.** `src-tauri/src/library.rs` opens
  `library.db` **read-only** (`rusqlite`, bundled SQLite) and returns the
  hub's exact JSON shapes (`library._item`, `/api/library/list`,
  `/api/library/item`, tags), so the webview has one `LibraryItem` type.
  `api/hub.ts::listFolder` asks the hub when it's up (that call also
  indexes what's new — S3 "index on open") and the reader otherwise.
  Writes (label, move, delete, roots, selection) are hub-only.
- **Media are URLs, never base64.** Tauri's asset protocol
  (`protocol-asset` feature, scope granted at runtime by
  `library::allow_scope` to the library home, every root and the projects
  root — re-run by `library_roots`) and, for the browser seat, the
  devport's `GET /file?path=` (same scope check, one `Range` so `<video>`
  seeks). `api/hub.ts::mediaUrl` picks. 500 indexed items list in ≈ 13 ms
  (hub) / 11 ms (reader); thumbs lazy-load.
- **State:** `state/hub.ts` (its own small store — the hub outlives
  project switches): lamp status (Tauri event; the browser seat polls
  `hub_status`), the job feed (a refcounted long-poll on `/api/jobs`: the
  Studio room and the pill hold it; 2 s while a job runs, else up to 20 s,
  returning early on any change), and **`selection.project` = the open
  show's folder name**, written on every show switch and whenever the hub
  comes up, then checked every 3 s and re-written when it differs (a failed write
  would leave agents on the old show). It's the one show agent tools see.
  `state/studio.ts`: open folder, listing (2 s poll while Studio is
  mounted; while the listing has `pending` files one extra re-list fires
  400 ms later, so new tiles don't wait for the poll), the library
  `roots`, grid selection + cursor, the score range filter
  (`scoreRange` [min, max] over 0–9: full = everything incl. unrated, any
  narrower range = only rated files inside it), monitor item, and the
  mirror of the hub's L5 selection. The **target folder** (where renders
  land, the selection's `target`) is **a fixed folder you pick** — browsing
  never changes it (2026-10-24; it used to follow the open folder, S1).
  `studio.ts::setTarget` writes it and, for a folder outside every library
  root, adds a root (`/api/roots`) so its renders get indexed (toast says
  so); the hub's `library.target_dir()` falls back to `inbox/` when unset or
  gone. Grid selection → `items`; the tray →
  `styles` (debounced 300 ms; the poll reads it back, so an agent's
  edit shows in the tray; a pending write blocks the read-back). Labels
  are optimistic (`pendingLabels` survive a poll until the hub echoes).
- **The room:** `Split` `studio.cols` = `FolderTree` (roots, lazy tree
  that always reveals the open folder — `revealInTree` expands its
  ancestors, the row scrolls into view; clicking a row opens the folder
  and toggles its children, the arrow only toggles; ✕ on an added root
  removes it after a confirm, none on the home or projects root (the
  shell's `library_roots` flags the latter); an expanded folder's subfolders
  load once, so **↻** left of the "Library" title (`studio.ts::refreshTree`)
  re-reads the roots, every expanded folder (gone ones collapse) and the open
  listing after folders change on disk — "+ Add folder…" = a new root
  indexed in place, "Index this folder" = deep index; a **search box** on
  top: with text, a ranked flat list replaces the tree, matcher
  `state/librarySearch.ts` on `effectSearch.ts`'s scoring, every word must
  hit the name or a folder above it. It walks the disk (the shell's
  `library_names`, re-read on each focus), not `library.db`, because
  `library.db` only knows folders already opened — and works with the hub
  down. A file hit goes through `openFile`, which waits for the re-list when
  the file is still indexing and widens a score filter hiding it) · `MediaGrid` (a
  **breadcrumb** header: the part above the folder's library root dimmed,
  every segment from the root down opens that folder; static thumbs,
  **type chips** CLIP / RAW / IMG with counts, each hiding its type (`studio.ts::mediaType`:
  clip = the engine plays it, raw = a video to encode first; `hidden` is remembered per
  machine and every key, ⌘A and the Lightbox see only what shows), a **selection box**
  dragged from the space between or below the tiles (a tile press stays a path drag),
  score/tag badges + a codec badge on videos only, a dashed tile per file still being indexed, a
  **job tile** per running job whose `dest` is this folder with
  elapsed/ETA, the **score range slider** — two integer thumbs, double-click
  = full range — and "Delete N–M…" (exactly what the range shows: hub
  `delete_scored` takes `min_score` + `max_score`, unrated never; dry run
  then confirm; the button sits left of the slider so its appearing never
  shifts the slider mid-drag), **Trash (n)** = `RecentlyDeleted`, a hover
  ⤢ = Lightbox; **clicking or arrowing onto an image/video puts it in the
  Monitor** — arrows settle 120 ms first so a held key doesn't open a clip
  decode per tile) · `Monitor` + `RecordPanel` (score buttons, **"In
  show" pins** — the open show's asset names pointing at this file, ×
  unpins, "★ Pin to show as…" = `NamePrompt` with the roles →
  `pinAsset(openShow, name, path)` — tags (agent tags ✦, read-only),
  notes, made-for chip, settings, inputs, "+ Styles"); `StyleTray` along
  the bottom with the **"Renders land in" card**: click = native folder
  dialog (`canCreateDirectories`, starts in the current target; browser
  seat: a typed path), "show" = open it in the grid, no target = "inbox/
  (click to choose)". No "Reveal in Finder": plugin-shell's `open` scope
  only allows URLs, and widening it is a `src-tauri` config change.
  **Tiles drag out as library paths with pointer events**
  (`ui/media/pathDrag.ts`: `startPathDrag` on the source, `usePathDrop`
  on a target; 5 px threshold, a ghost with thumb + count, the target
  under the cursor lights up via `[data-path-drop]` hit-testing, the
  trailing click is swallowed). Selected tiles drag together; ⇧/⌘-press
  never starts a drag. Targets: the style tray (any path) and the Render
  panel's Styles row, Shape input and Mask (images; the slots take the
  first). The tile under the Monitor carries a small **MONITOR** chip
  (tooltip "Showing in the Monitor"). No telemetry subscriptions.
- **Render panel (R1)** — the side tab next to Label (`RecordPanel.tsx`, tab id `record`)
  (`RenderPanel.tsx`, tab remembered in `localStorage wzrd.studio.side`):
  TextureFlow (recipe from `/api/recipes`; the tray's styles override the
  recipe's), Image (`nano_banana`) and Video (`kling_v25_image_to_video`,
  5/10 s). "Made for" region → size = the aspect of the region's padded
  `source_box` (the box the engine fits its clips into; `bbox` without one), long
  side = the spec's default (`output_width`/`output_height` since spec 2.0;
  `width`/`height` on older specs) and `region` in the args. It also **auto-fills
  Shape input + Mask** with the region's crops (`GET /api/project/region_inputs` →
  `provenance.region_inputs`: the pack mask + the show's `surface_lit` > `surface` >
  pack surface, cut to `source_box` and blacked out outside the region — TextureFlow keeps
  the shape input wherever the mask is black, so an unmasked surface got baked into the video
  around the region; cached in `<show>/regions/auto/`); a slot still
  holding the auto crop follows the next region pick, a hand-picked one stays
  ("auto · <region>" / "use <region>'s crop" under each). Why: the engine places
  and masks a region's clip at playback, so the render only needs the crop, never
  a full-canvas video. TextureFlow's **Shape input** (`AssetPicker` over the open
  show's assets, `surface_lit` / `surface` first → `control_input`) with a
  **shape strength** fader over the spec's full range (> 0 → `use_controlnet1` +
  `controlnet_strength1`; 0 = off, the image then only shows through the mask's
  black areas) and **Mask** (→ `diffusion_mask`), each sent only when set, each
  with a × to clear (`RenderPanel.tsx::ImageSlot`) (those two rows use a `<div>` group, not
  `Field`'s `<label>` — a label forwards every click inside it to its first
  button). The shape group adds **Guidance** (`preprocessor1`, which also picks the
  ControlNet weights; only while strength > 0) and **AI strength** (`denoise`; never sent
  without a shape input, which would render near-black). **Look** holds Mapping
  (`mapping_mode`, disabled with one style image), Model (`base_model`), `density`,
  `loop_noise` and frame rate (`rife_multiplier`, shown as fps). Chosen because each changes
  the picture a lot at no quality risk; the rest stays agent-only (prompt, steps/upscale
  args, `nag_scale`, `auto_levels`, `style_*`, `ip_adapter_weight_type`). **Every knob
  starts at the recipe's value, else the spec's default, and is sent only once moved**, so a
  recipe keeps its look and the server its defaults; picking a recipe resets them. Draft = the final's settings +
  `draft: true` when the spec has `draft` (≥ 2.2.0: the final's own first pass,
  ≈ half the time), else minimum `n_steps`, no upscale; how many = the `×N` chip by
  Render (`CountPick`, a popover grid 1–12, default 1 — not a native `<select>`, whose
  macOS menu draws light). **Backend
  Modal | Local** (TextureFlow only, `BackendPick`): a lamp + state word each from
  `/api/tf/backends`, one line explaining the chosen backend's state (and **Start**
  while the desktop's service is `service_down`), sent as `args.backend`; the choice
  is remembered per machine (`localStorage wzrd.tf.backend`, try/catch); Local is
  disabled when `unconfigured`. A render is accepted whatever the state — it waits
  in that backend's lane. With Modal chosen, **Parallel GPUs** (`ModalSlots`, in
  `RenderQueue.tsx`) sets how many Modal containers may render at once — "up to N
  renders billed at once", 1..`modal.max_slots`, default 1 → `POST /api/tf/modal
  {slots}` (optimistic; the hub persists it). Lowering it never cancels a running
  render: the lane drains down to the limit. Hidden on a hub that sends no `max_slots` or one below 2. `/api/estimate` (debounced) shows ≈ cost vs today's spend;
  over the cap → confirm → `allow_over_cap`. Go = `POST /api/render`
  (`wait=false` jobs, `by: app`), landing in the target folder (the tray's
  "Renders land in" card) — the hub pins it at submit — except TextureFlow, which lands in
  the show's `generated/textureflow/` (no show open → the target). Job tiles carry ✕ = `/api/jobs/cancel`.
  **More like this ×N** (record footer, for texture_flow / nano_banana /
  kling) re-runs the **job's submitted args** (`library_record.job_args`
  — the record's own args carry provenance-only keys like `model` that
  the tool rejects) minus `seed` (a TextureFlow finish: its record's args,
  which hold the draft's settings, minus `finish_from`). **Upscale · N h**
  (`FinishDraft`, on a texture_flow record whose `record.textureflow.stage`
  is `draft`) → `texture_flow({finish_from: request_id})`; past
  `draft.expires_at` it becomes **Draft expired · re-draft** (same args +
  seed + `draft`); "Upscaling…" while a finish of it is queued. The logic is
  `state/drafts.ts::finishDraft`, shared with key **U** / the grid's
  **Upscale N** (every selected draft; dedupes by render id and skips a draft
  whose finish is already queued). Grid tiles of drafts carry a **DRAFT** badge
  (hours its bundle has left, `⌛` expired, `↑` finish queued): `item.tf` when
  the hub sends it, else each texture_flow item's record read once and cached
  per render id (`loadBriefs`). Contract: [textureflow.md](textureflow.md). **Make playable** (record footer, or the
  grid header's "Make playable (n)" for every video without a playable sibling: the
  selected ones when 2+ files are selected, else the whole folder; `MediaGrid.tsx::makePlayable`)
  queues `make_playable`; the `.mov` lands beside the source, or a matching one already there is used. `+ Deck <name>`
  adds to the open show's active deck (see "Clip decks").
- **Render queue** (render queue plan, 2026-10-24) — `components/studio/RenderQueue.tsx`
  + `state/renderQueue.ts`, docked under the grid (`Split studio.center`, the grid
  header's **Queue n** button shows/hides it, `localStorage wzrd.studio.queue`) and
  compact in the jobs pill's popover. Two lanes, Modal and Local, side by side or
  one (`Both | Modal | Local`, `wzrd.queue.lanes`). Lanes come from `GET
  /api/tf/queue` (run order; the local lane can hold `foreign` entries = another
  client's job on the desktop GPU, drawn dashed and read-only), polled every 2 s
  and on every `/api/jobs` change while something holds `useRenderQueue`; a hub
  without that route falls back to deriving lanes from the job feed. Card: label
  (recipe / prompt / first style image thumb; an Upscale shows its draft, found in
  the open folder by the request id in its file name), DRAFT/UPSCALE/FULL badge,
  `phaseText` ("sampling 7/12", "waiting for the desktop"), bar = `progress.pct`
  (sweeping sliver when null, striped + "≈" ETA when `source: "estimate"`).
  Queued cards: **pointer-event drag** to reorder (not HTML5 DnD — CDP's synthetic
  drag can't fire that; insertion line, 4 px threshold) → `/api/jobs/reorder`
  with the lane's WZRD queued ids, shown optimistically until a newer snapshot;
  hover ⤒ to top, ⇄ other lane (`/api/jobs/move`, disabled when `pinned`), ✕
  cancel. Lane header: lamp + state (`backendLook`: local `idle` is fine, `waiting_gpu`
  names `gpu_holder`), running/queued counts, time to clear (max ETA in the lane),
  the Modal lane's **GPUs − n +** stepper (the same `ModalSlots` setting),
  **Start** only when `service_down`. Finished jobs leave the lane; their files
  appear in the grid as before. **Dev mock:** `api/hubMock.ts`, opt in with
  `?hubmock=1` (sticky in localStorage, `?hubmock=0` clears; `import.meta.env.DEV`
  only) — simulates both lanes, a foreign job and the routes above, never sends a
  texture_flow render to the real hub; `hubCall('POST','/__mock/local',{state})`
  forces a local state.
- **Monitor (S10):** HAP / DXV DXT1 → `<NativeSlot id="studio">` + `previewFile(path)`
  (engine `preview.file`, render-engine.md §1b — no leg renders);
  mp4/webm → `<video>`; stills → `<img>`; other DXV variants and the rest → thumb +
  "Make playable". Unmount sends `preview.file null`. A video gets a **scrub bar** in a
  24 px row under the picture (`Monitor.tsx::ScrubBar`: play / pause, a track with a 14 px
  knob on the playhead, the time; always shown, no hover states, so it's a sure hit at speed
  and never covers the canvas). The row stays, empty, for stills, so nothing below jumps.
  A tiny **rate slider** top right over the picture (`Monitor.tsx::RateSlider`, 0.5–10×, log
  scale, localStorage `wzrd.monitorRate`, double-click → 1×) sets a native clip's monitor speed
  through `preview.seek`'s `rate` (sent once after each open, the engine opens at 1×). It shows
  only in native mode: a `<video>` always plays at 1× (a `playbackRate` ≠ 1 left it bugged;
  make the file playable to preview it at speed).
  A `<video>` is driven directly; the native slot through `preview.seek`, and its position
  is counted in the page from the open reply, since the engine sends no playhead back.
- **Keys** (only while no input has focus and no modal / lightbox is
  open; Studio's own handler in `Studio.tsx`, and `shortcuts.ts` returns
  early in Studio so T/M/digits never TAKE/mute/select layers): arrows
  move (⇧ extends; ↑↓ step a grid row via `gridColumns()`; the Monitor
  follows), Space / `F` / Enter = full-screen `Lightbox` over the visible
  items (Space again or Esc closes — Studio passes `onSpace`; arrows move
  as in the grid — `rowStep={gridColumns}`, so ↑↓ jump a row and stop at the
  ends — with the cursor and Monitor following; HAP/DXV show
  their thumb — the monitor plays them), `0–9` score, `−`
  clears it, `T` tags (autocomplete from every tag in use, Tab completes),
  `N` notes (⌘Enter), `D` send to a deck (the dialog under "Clip decks" → Filling), ⌘A select
  all that shows (the type chips + score range applied), ⌘C copy for a deck (these two stand down
  only for text fields, `isTextTarget`, so a slider or dropdown still focused after use doesn't eat them), `U` upscale the
  selected TextureFlow drafts (`state/drafts.ts::upscaleDrafts`), `M` move (folders the tree knows, or a typed
  absolute path), `⌫` delete media — **soft** (show-setup G6: the hub
  moves the files to a trash for 30 min; the toast carries **Undo**, the
  grid's Trash button restores later; records kept — S7; a
  multi-selection needs a second ⌫ within 2 s; after it the item that took the deleted
  ones' place is selected and held where its tile sat, `studio.ts::holdAnchor`, and the
  "press again" warning overlays the grid instead of pushing it down), `⇧⌫` or `⌘⌫` Delete
  from disk… (the deck's dialog, where Enter confirms: Delete is the ringed default;
  "Clip decks" → Delete from disk), Esc deselects. Keys act on the selection,
  else the cursor item (`studio.ts::targets`). Measured: 20 scores = 40
  keys, all landed in `library.db` in order.

## Shared media components (`src/ui/media/`, show-setup M1, 2026-10-16)

One set of media building blocks for Studio and the show-setup wizard
(`components/setup/`), so a tile, a viewer, a delete and a pin behave the
same everywhere. Exact props live in each file's header.

| File | What |
|---|---|
| `types.ts` | `MediaRef` (`path` + optional name/kind/thumb/size/`LibraryItem`), `toMediaRef`, `isImagePath`, `kindOf`, `thumbOf`, `sameDir` |
| `modalState.ts` | `modalOpen()` refcount (`useModalLock`) + the **Esc layer stack** (`useEscapeLayer`) |
| `Modal.tsx` | portal dialog: title bar + `headerRight`, scrolling body, `footer`; Esc closes, backdrop only with `closeOnBackdrop` |
| `Lightbox.tsx` | full-window viewer: ← → (↑ ↓) step (with `rowStep`, ↑ ↓ jump a grid row and clamp), Esc, F fit / 1:1 (drag pans), Space = play/pause or hold-to-flip the `compareWith` blend, or the caller's `onSpace` (Studio: close); `actions(ref)` in its top bar |
| `MediaTile.tsx` | static thumb + name, `badges`, hover ⤢ / ★ / ✕ (each only when its handler is given), ★ asset chips (`pins`), selected ring |
| `JobTile.tsx` | a running job's tile (elapsed / ETA / ✕ cancel); Studio's `MediaGrid` uses it too |
| `MediaGallery.tsx` | a folder (`listFolder`, 2 s poll while mounted; hub down = reader, no ★/✕) or fixed `items`; job tiles for jobs whose `dest` is the folder; Lightbox; ★ → `NamePrompt` → `pinAsset`; ✕ → soft delete + Undo |
| `AssetPicker.tsx` | select-like button → popover: the show's named assets (`suggest` first; unpinned / missing greyed), the newest 24 files in the show's working folders (from `ProjectInfo.layout`), "Choose file…" (Tauri only) |
| `NamePrompt.tsx` | popover: name field (`^[a-z0-9][a-z0-9_-]{0,47}$`, typed lower-case) + suggestion chips; Enter submits |
| `useFileDrop.ts` | Finder drops via Tauri's `onDragDropEvent` (absolute paths + cursor position in CSS px: on macOS wry reports NSView points and Tauri only labels them physical, so never divide by devicePixelRatio); a stack — only the newest *enabled* user gets hover + drops; no-op in the browser seat |
| `RecentlyDeleted.tsx` | "Trash (n)" → popover: thumb, name, folder, "until hh:mm", Restore / Restore all / Empty now (two-click); polls 5 s only while open |
| `trash.ts` | `softDelete(paths)` = `/api/library/delete` + a toast with **Undo** (restores exactly the `trashed` ids that call returned); `useTrash.version` re-counts the Trash button |

Plus `state/projectAssets.ts`: one `ProjectInfo` per show (`GET
/api/project` — assets, roles, folder map, canvas), polled every 3 s while
any component holds `useProjectInfo(show)` (refcounted), so a pin from
another seat or the wizard shows up live; after an app-side pin call
`refreshProjectInfo(show)`. `pinsByPath(info)` = path → asset names.

- **Why a refcount + layer stack instead of each dialog catching keys:**
  room shortcuts are window listeners registered once at boot; the only
  cheap, reliable gate is a module flag they check first (`shortcuts.ts`,
  Studio's handler). Esc is a single capture-phase window listener that
  calls the **topmost** layer and stops the event, so a Lightbox over a
  Modal closes alone. An open `<Popover>` (marked `data-popover`) beats
  every layer: its own listener closes it, the next Esc reaches the layer.
- **Z-order:** Modal `z-[52]` < Lightbox `z-[58]` < Popover `z-[60]` (a
  NamePrompt opened from a lightbox's ★ sits on top) < toasts `z-[90]` (an
  Undo stays clickable over a dialog). Studio's `KeyPrompt` is `z-50`; `ContextMenu` is `z-[70]`, the drag ghost (`pathDrag.ts`) `z-index:100`.
  `ConfirmDialog` is a Modal with `overPopovers` (`z-[75]`): it is asked from menus inside popovers (the effect picker's Delete), so it must cover them.
- **A press in a stacked menu isn't "outside":** a Popover ignores pointerdowns inside any
  `[data-popover]` element (a `ContextMenu` opened from it is portalled to `<body>`).
  Without that, the press closed the picker, the menu unmounted with it and the item's
  click never fired: the picker's Delete / Rename / Move to did nothing (fixed 2026-11-20).
  A dialog over popovers (`overPopovers` marks it `data-over-popovers`) counts as inside too, and
  while it is open Esc is its own (`Popover.tsx`, `modalState.ts`): else confirming a delete closed the picker.
- **Toasts can carry one action** (`store.toast(text, tone, {action:
  {label, run}, ms})`, 10 s by default with an action) — rendered by
  `TopBar.tsx::Toasts`.
- Modal, Lightbox, Popover and ContextMenu are portalled to `<body>` (`KeyPrompt` is a plain `fixed` box), a sibling of the page — never an
  ancestor painting over a `<NativeSlot>` (the hole rule); a modal simply
  covers the native image while open.

## Show setup wizard (`components/setup/`, show-setup W1, 2026-10-16)

The venue-day steps before anything renders, as one `Modal`
(`SetupWizard.tsx`, mounted once in `App.tsx` as `SetupHost`). **New show** goes through `state/setup.ts::startNewShow`: everything in a show
autosaves, so the only thing it can ask about is a scene edit the engine refused
(`sceneDirty` after `settleCommits`, never on disk by design); there's no "save"
to offer, only go back or continue. Entry
points: project menu **New show…** / **Show setup…**, ⚙ Setup → **Show
setup**. State: `state/setup.ts` — `openSetup({project?, step?, newShow?})`
/ `closeSetup()`, the wizard's **own `project`** (default = the open show;
reopening on the same show resumes the last step), and per-show drafts
(the last surface run + corners + sliders, the segmentation prompt fork +
settings, the regions on screen + their undo + typed ids/labels) so jumping between
steps loses nothing. The drafts are saved with the show (`<project>/.wzrd/setup.json`
via the app-only `setup_state`, debounced) and restored the first time the wizard
touches that show in a session (with the step it was last on, when it opens with no step asked for), before any step renders (else Regions'
auto-load of the saved pack would land over them); whatever points at a file
that's gone is dropped on the way in, and results equal to the saved pack's are
re-linked to it, because "no changes to build" compares by identity. The wizard
is tint-neutral: while it's open `:root[data-neutral]` pins `--deck` to grey
(it touches no leg, and its popovers portal to `<body>`). It passes its show on every call (a top-level `project` on
`startRender`, the tool's own `project` arg in `runTool`); the engine keeps
playing the open show. Steps are chips (✓ = that step's assets are pinned
in `assets.json`, read through `useProjectInfo`, so an agent's pins tick
them too), freely clickable once a show is picked.

**One page grammar (`common.tsx`), so the next click is always in the same
place.** Blue ↻ = tweak and retry: the right panel (`StepBody`, its `retry`
button pinned at the bottom) and `TweakBox` for a control that must sit on the
work (the crop on the photo). Green → = lock in: exactly one `StepCommit` per
step, portalled into the footer (`CommitSlot`), always bottom-right, named per
step (Make show / Use these photos / Lock in this crop / Lock in this map /
Build & open), with a line beside it saying what it locks in or
what's missing. Keep this split when adding a control: nothing that moves on
goes in the panel, and no second way to pin (galleries here run `allowPin={false}`,
a click chooses and `selectTone="ok"` rings the choice green). `tweakKey`
compares the current settings with what made the result on screen, so the footer
warns when a lock-in would ignore tweaks not run yet.

| Step | File | Calls |
|---|---|---|
| Show | `ShowStep.tsx` | pick a show (`existing_projects`) or name + canvas → `runTool('set_project', {name, canvas, clip_fill})`; the show's clip fill, changeable any time; a legacy show without a canvas can lock one; pinned-asset thumbs + the folder map (`info.layout`) |
| Photos | `PhotosStep.tsx` | slots **Lit** / **Ambient**, either alone is enough (a single daylight photo goes in Ambient and gets a crop rectangle in Surface): Finder drop (`useFileDrop`; drops go to the targeted slot, two files = lit + ambient), Choose file…, Newest from Downloads (`import_photos` without paths, count 1), or the `captures/` gallery → `import_photos {conform: false}` + `pinAsset(photo_lit \| photo_ambient)`. the step blanks the open show's output with `setTestPattern('black')` on mount (its clips keep running, off the wall); **Project white** toggles `white` ↔ `black` (hint + display buttons while OUTPUT is off); unmount (leave the step / close the wizard) sets `none`, putting the show back |
| Surface | `SurfaceStep.tsx`, `QuadEditor.tsx` | the photo (`photo_lit`, else `photo_ambient`) in one of two framings: **Find the projector's light** = a free 4-corner quad over the detected throw (18 px grab radius, ⇧ = ¼ speed, a 4× loupe while dragging, arrow keys nudge a clicked corner; corners sent only when moved by hand; **Snap to the light** sends the quad on screen to `snap_to_light` and moves the handles onto the light's edges before any run; `FoundNote` under the photo shows the finder's confidence + warnings from a snap or an auto run, cleared by a hand drag; `QuadEditor` clamps drags to the photo and hides a handle the light put off it), or **Crop a rectangle** (`lockAspect`) = a straight rectangle locked to the canvas shape, so nothing stretches — the only framing when just Ambient is pinned, and what a failed detection offers. A crop can be **levelled**: the **Tilt** slider (±10°, ± buttons step 0.05°) turns the photo under the rectangle (CSS rotate + zoom to the largest corner-free view, loupe follows), a 12×12 grid shows level, **Auto-level** pre-fills it from `estimate_tilt` with a note on how sure it is. The rectangle's corners stay in that levelled view (`draft.corners` + `draft.tilt`); `viewToPhoto` turns them into the turned quad sent as manual `corners`. Crop has three shapes (`draft.cropShape`): **Rectangle** (default), **Keystone** (the same rectangle pinched into a trapezoid by `draft.keystone` = [top vs bottom, right vs left], ±25 %, via `applyKeystone`: you move/resize the rectangle, the pinched quad is drawn, keyed and sent; for verticals that lean in on a tall building) and **Free corners** (four free corners, no tilt, stretched to the canvas; switching to it bakes the tilt + keystone into the corners, switching back fits a fresh rectangle). **Projector box** (Rectangle and Keystone; `ProjectorBoxRow`, calibration in `projectorBox.ts`): for a photo taken from the projector's spot before the projector is there, it sizes the rectangle to the projector's light box (Widest / Tightest + a zoom slider). The rectangle is the only state: the slider reads the zoom off its width, and a rectangle wider than the widest zoom gets a warning. Why the box's share of the photo doesn't depend on distance, the rig's numbers and how to recalibrate: the `show-prep` skill. The 4× loupe shows on every drag: a corner, or the grabbed point of a moved rectangle. The shade outside the crop overshoots the box inside the clipped photo layer (stopping at the edge left a bright anti-aliased sliver), and the box's frame is a `ring`, not a `border`, so the photo and the SVG overlay share one coordinate box. Both call `rectifySurface`. **The run on screen is the run in use:** a fresh run pins `surface_lit` + `surface` (+ `surface_ambient`, unpinned if the run has none) and clears Segmentation's picked input. The later steps read the pins, so without this a re-run silently fed them the previous crop; **Lock in this crop** re-pins the run if anything moved those pins, then moves on. The result shows **Lit** + **Darkened** (+ Ambient) tiles, named once by a corner tag (`MediaTile showName={false}`, no pin chips); double-click opens them full-screen (Lightbox `bigName`, no compare blend — the 50 % blend over the lit crop hid every darken change), ← → flips between them. No trials gallery: **Lock in this crop** calls `tidySetup(project, 'surface')` (hub `tidy_setup`), which trashes every run in `surfaces/` but the pinned one (and any file a deck slot uses, e.g. the alignment clip), so agents find one surface, not sixty. **Make these the default** saves the six sliders as this machine's Surface default (`saveSurfaceDefaults`, webview `localStorage` key `wzrd.setup.surfaceDefaults`, held in `useSetup.surfaceDefaults`): a show with no draft starts from it, and Defaults + slider double-click reset to it; **Factory reset** forgets it (back to `SURFACE_FACTORY` = the tool's own). **Lock in this crop** also starts the show's depth map in the background (`DepthStep.tsx::startDepth` → hub `/api/surface/depth`, mcp-server.md "Depth map"), so the model runs during Segmentation; a machine that can't run it gets an info toast. |
| Segmentation | `SegmentationStep.tsx` | input `AssetPicker` (default `surface_lit`); `useStaleSegmentation` (`setupShared.ts`) warns here and in Regions when the pinned map's record shows it was rendered from another crop, because its regions won't line up; prompt = a fork of `listPrompts('segmentation', project)` (show scope first, then WZRD), `{n_regions}` from the stepper via `fillPrompt`, Save to project / Save to WZRD (`NamePrompt` → `savePrompt`), Reset; count 1–8, 1K/2K, thinking minimal/medium; estimate + spend-cap confirm exactly like the Render panel (both run `studio/SpendLine.tsx::useCappedRender`, which drops an estimate answered for older args); **Generate** → `startRender('nano_banana', {…, aspect_ratio: 'auto', dest: <show>/segmentation}, count)`; a `MediaGallery` of that folder shows the job tiles; click chooses a map (`SegDraft.picked`), **Lock in this map** pins `segmentation` and, if the map changed, drops the old region extract, then `tidySetup(project, 'segmentation')` trashes the other maps in `segmentation/`; with no map (no Gemini key, or no wish for regions) **Skip: whole canvas →** moves on |
| Regions | `RegionsStep.tsx`, `RegionCard.tsx` (a card + its fixes and the swatch/menu row the map's piece menu shares; the region colours are `regionColors.ts`) | No segmentation map and no regions: the commit is **One region for the whole canvas & open** (`build_pack` with no masks makes one `wall` region; the engine needs a pack, so a show can't play without one). A show with a pack opens on it: `load_pack_regions` gives its regions, ids and labels as a run, so the cards below work the same and **↶ Back to saved** re-runs it (two clicks). `draft.origin` is what that pack holds; a draft whose `origin.pack` isn't the pack `scene.json` plays now (`/api/project` → `scene_pack`; something outside the wizard repointed the scene) reloads the saved regions, dropping its stale build note. screen = origin means the footer says **No changes to build**, because a rebuild would only add a duplicate pack folder (identity by object: undo gives back the same `result`). A newly pinned map still opens on the saved regions, with Extract again lit (`draft.newMap`). Otherwise: `segmentation` + `surface` pickers, the `extract_color_regions` sliders → `runTool` → the map (`RegionMap.tsx`: the lit surface under the region colours, a **Colours ↔ Photo** slider; hover a card to single one out) + a card per region (shape swatch, area %, **id** slug-unique, label) → per card **Merge into ▾** (hovering a target singles it out on the overview), **Fill holes** (a popover: **Seal gaps** + **Largest hole** dials, a live `preview_fill_holes` picture of what they add, then Fill), **Split**, **+ Pieces**, **✕**, a **+ New region** tile after the cards, plus **↶ Undo** (also ⌘Z: its own listener, since the app's ⌘Z stands down under a modal; not in text fields). **Pieces** = each disconnected blob of a region, plus grey colour on the map in no region (`region_pieces` sends a deflated label image, so hover and hit tests are local; pixels are read only from it, never from media URLs, which are another origin and taint the canvas; small pieces within 8 px of the cursor win over the big one under it). Click a piece → a menu of every region + **New region**; **+ Pieces** / **+ New region** = pick mode: clicks collect pieces, Enter/Add applies them as one `assign`, Esc cancels. **Brush** (the map's Click pieces | Brush toggle): a palette of the region colours plus **+** (new region), round dabs on a full-mask-size offscreen canvas in the target's colour, `[ ]` size; Enter/Apply sends the strokes as one `paint` (white-on-black PNG), Esc clears; after painting a new region the brush follows it. **Zoom**: ⌘/ctrl-wheel or pinch around the cursor, plain wheel pans once zoomed (unzoomed it scrolls the page), space- or middle-drag pans, **Reset view**; a CSS transform on the canvas box, so hit tests (which read the transformed rect) need no change, but anything positioned inside the box must divide screen offsets by the zoom (the piece menu's anchor does). The display canvas stays capped at 1400 px, so deep zoom looks soft; masks are exact. Ids and labels follow each region's `was` (each `runTool('edit_regions', …)`; undo goes back to a snapshot in the draft and calls `restore`; **Extract again** asks a second click once there are edits) → **Build & open** = `runTool('build_pack', {masks, mask_ids, surface_image, surface_lit_image, source_capture: photo_lit, tags: {regions: {id: {label}}}, pack_name})`; then (the scene always takes the pack; a `note` names layers whose region is gone, moved to the whole wall, and is toasted) `tidy_setup {step: 'regions', regions_dir, ids, labels}` rewrites the built run as `regions/<pack>/` (current regions only, renumbered, ids + labels in its `islands.json`) and trashes every other run and every pack the scene no longer uses; the draft's `result` + `origin` move to it and the undo stack is cleared (its files are gone); then `openProject` and the wizard closes. **Build only** keeps the open show on the wall (G1's promise for preparing another show mid-gig); then the footer button is **Open show** (two clicks) until a region, id, label or pack name changes |
| Depth | `DepthStep.tsx` | tunes the depth model's map into the show's depth + relief maps (mcp-server.md "Depth tuning"). Waits for the depth job (polls the preview route every 1.5 s); a show with a crop and no map gets **Compute the depth map**. Main area: the tuned **Depth** and **Relief** pictures side by side (Relief: Lit / In-out), and under them the double-ended **Range** track drawn on the histogram of offsets from the wall's plane (left handle = far, right = near; parked on its end or double-clicked = no cut). Side panel: **Flatten**, **Relief size**, **Smooth**, Defaults, Back to saved. Every change asks the hub for new pictures (one request in flight, the newest replaces a queued one), so the step holds no image maths. The unsaved dials live in `useSetup.depthDraft[project]` (`setDepthDraft`), so they survive a visit to another step; a new crop's lock-in drops them. Nothing is written until **Lock in this depth** (`tuneDepth` → app-only `tune_depth`, which also copies the maps into the crop's packs), which closes setup (**Done** when nothing changed). It is the last step, after Regions (Xander: regions belong right after segmentation): Regions' **Build & open** opens the show and lands here instead of closing, so a lock-in changes the wall that is already playing. ✓ = `depth` + `relief` pinned. |

## Mechanisms worth knowing

- **Shared desk primitives (`ui/`)** before writing another copy: `primitives.tsx`
  (`Btn` (a `square` symbol button gets its `title` as `aria-label`), `Seg`, `Panel`,
  `Kbd`, `Dot`, `InlineEdit` (an always-there editable label), `RenameField` (a
  one-shot rename swapped in for a label: `onDone` once, null on Esc / unchanged,
  so an unmount blur after Enter can't commit twice), `MenuRow` (a popover menu
  choice: title, sub-line, lead/trail marks)), `useStoredChoice.ts` (a per-machine
  choice in localStorage), `trackPointer.ts` (a pointer gesture to its end:
  move / up / cancel + the page cursor), `Fader` / `RangeFader` (a modulation
  range is `RangeFader`, the Fader has no mod overlay).
- **Hover text (`ui/tooltip.ts`, installed in `main.tsx`).** Give anything a tip
  with a plain `title=`: one document listener shows it as a styled tip after the
  pointer rests 1 s (`\n` breaks lines), and suppresses WebKit's native one by
  moving the attribute to `data-tip` while hovered and back on leave. A press,
  key, scroll or wheel hides it until the pointer moves to another element. Code
  that reads an element's title from the DOM must also read `data-tip`
  (`api/breadcrumbs.ts` does).
- **Right-click (`ui/AppContextMenu.tsx`).** WebKit's own menu never opens
  outside text fields and selected text, because its image items (Open in New
  Window, Download) do nothing in a webview. Tag an element
  `data-folder-path` / `data-media-path` to give it the folder / file menu;
  those go through `library_open`, which refuses paths outside the library's
  allowed dirs. A component with its own menu calls `preventDefault` in
  `onContextMenu` and wins.
- **Copy for agent (`ui/agentRef.ts`).** Every piece the operator may name to
  an agent ("a version of this shader but…") copies a few labelled lines: what
  it is, effect id + absolute `shader.wgsl` (from `read_effect`'s `path`), the
  `view_media` ref, its tile dials / clip file + render id, deck + layer id, and
  the show's scene + `decks.json` paths. On a generator/FX tile's menu, the
  clip settings panel, a row header's menu, an effect card's menu and the FX
  stack's dials bar.
- **Layer mixer = reserved overrides.** Opacity / mute / solo are §5.5
  overrides under `@opacity` / `@mute` / `@solo` on the layer (engine
  folds them into the per-pass `layer.opacity`, render-engine.md §2.5). So
  they're per leg, zero-rebuild, persisted in `session.json`, copied by
  TAKE/CLEAR. The store mirrors both legs' override tables
  (`store.overrides`, hydrated from `param.list`, patched optimistically by
  `actions.pin`). Only opacity has a control on a deck row (mute stays on the feed
  pieces); mute / solo pins are still read. The per-layer `@wall` pin is retired:
  the engine drops it from an old `session.json` at load, the UI never writes it
  (the WALL master, wall correction, is a different feature).
- **Clear memory.** A layer whose effect keeps a memory (`fn update`: trails, echo,
  ink; the catalog's `memory: true` from `effect.describe`) gets **Clear memory** in its row
  header's right-click menu (the header's top line holds the blend dropdown). It wipes the layer's memory so
  the piece regrows from empty, on the aimed leg (`controlLeg()`: the wall or the draft), through `actions.ts::clearLayerMemory` → `layer.clearMemory`
  (render-engine.md §2.3). A runtime act like a clip pause: no scene write, no undo entry.
  Its use on a cue: preview how a piece grows from empty, which is what a TAKE shows for a
  layer the wall doesn't play yet. Inline shaders (not in the catalog) and feed rows
  (`FeedPieces`) don't get it.
- **Pins vs scene values.** On the wall, dragging a scalar *pins* it (amber
  `PINNED`, tick at the scene value, double-click releases) and saves the value
  into the draft (the Show room's "Wall dial tweaks are saved"). On a cue the same
  fader writes scene.json (a pin that came over from the wall shows amber there;
  moving the dial replaces it). `bakeDesignPins` (⌘S) writes design pins into the
  scene and clears them.
- **Modulation** is a driver with `range: [from, to]` and, for clocks, a
  `shape` (render-engine.md §2.1 "Clock shapes"). `modSources` in
  `actions.ts` maps VJ words (Kick/Snare/Hats = `audio.onset`
  low/mid/high, Bass/Mids/Highs = `audio.band`, **Tempo** = `clock.bars`/
  `clock.beats`, **Free** = `clock.phase`) to driver specs. **The Audio list
  is open-ended:** those six plus one button per value of whatever else the
  server broadcasts (`audio_features` channel → `audio.feature` driver, name
  prettified from the address), so a feature added to the server needs no change
  here. An event appears the first time it fires. New clock routings default to
  `DEFAULT_MOD_SHAPE = 'pingpong'` at 4 bars / 128 s (`DEFAULT_FREE_PERIOD`, the slowest Free choice: the operator wants slow drift on every effect; the engine default
  without `shape` stays `saw`, for old scenes). UI: the row's `ModChip`
  opens `ModEditor.tsx`: a 4 s scope of the dial's value, source grid, 6 shape glyphs, cycle (`TEMPO_RATES` / `FREE_RATES`), onset
  decay, ⇄ invert (swaps the range ends), remove. `RangeFader` edits
  rest→peak (gradient dim→bright) with the live value riding inside.
  The scope is a canvas loop (30 fps) that exists only while the popover is open on a driven dial and reuses the row's `drivers` demand.
  **A clock chip carries a tiny ⏸ / ▶ at its left** (2026-11-20, Xander: pause a moving effect and restart it from the same spot; inside the chip, no new column). `actions.ts::toggleModPause` reads the leg's clock from `transport.set {}`'s reply (beats, and `sec` for Free), then writes `hold` (pause: the cycle position now) or swaps it for `offset` (play: carries on from that position) through `patchMod`, so it works on either leg like any modulation edit. Paused, the chip's label dims. Picking a source again drops the pause.
  **Both legs edit it** (`actions.ts::writeModParam`). On a cue: a scene edit.
  On the wall: `live.setParam` swaps the driver on the wall with no rebuild, and the
  value also goes on the draft when that layer runs the same effect, so the next
  TAKE keeps it and the draft doesn't read as changed (the same reasoning as `pin`).
- **Layer delete** (`actions.ts::deleteLayer` / `deleteLayerOnHands`):
  a row header's right-click and the side panel's ⋮ Delete, on the aimed leg; the ⌫ key only on a
  cue (on the wall it says how instead). **Every path asks first** (`ui/ConfirmDialog.tsx::askConfirm`,
  the app's one confirm dialog, mounted in `App.tsx`; Enter confirms, Esc cancels) — Xander's call,
  overriding "no confirm dialogs mid-set" for layer deletes only. ⌘Z brings it back like any draft edit
  (below). The layer's row stays **dormant** (in neither leg, kept by `decks.json`'s `layers` with its
  clips); a dormant row's right-click offers only Delete layer, which drops the row and its clips from
  every deck (`decks.ts::forgetDormantRow`; files stay in the library; not undoable).
- **Draft undo** (`state/history.ts`, `components/HistoryButton.tsx`; a row reorder is a "Reordered layers" entry; layer display names live in `decks.json`, outside undo; edits made while an undo's push is in flight are recorded): ⌘Z / ⇧⌘Z
  in the Show room (aimed at the wall a toast says it changed the draft), the ↶ Undo + `▾ n` history popover in the stage
  header (click a row = jump there). An entry holds a **scene** snapshot (text
  before + after), **Design pins** (each touched `layer/param`'s old + new value,
  dials and the mixer's `@opacity`/`@mute`/`@solo`), or both. Scene: `sceneCommit`
  reports every commit (`observeCommits`), so **a draft write that bypasses
  `sceneCommit` isn't undoable** (and a wall edit the engine refused is scrubbed out of
  the recorded snapshots, `observeRollbacks`) — the two that do (CLEAR's `resyncDesign`, the
  reverse-sync of non-`ui` `changes` in `state/telemetry.ts`) call `recordSceneChange`
  themselves; an agent's edit is an `Agent:` entry, a watcher reload an
  `On disk:` one. Pins: `actions.ts::pin` calls `recordPin` for `leg === 'design'`
  only (the wall's pins and the live → design copy aren't recorded); undo writes
  back only the keys the entry touched, through `setPinWriter`. Merging:
  everything recorded in one task joins one entry (an option pick that clears a
  pin + edits the scene); a drag on the same dial
  merges while moves keep coming within 1 s (scene: 1.2 s, same diff key).
  Labels come from a diff. 40 entries, cleared on re-root (`resetActionState`),
  baseline set at hydrate. Undo never touches the wall; groups/labels, decks and
  alignment aren't in it. **Trap:** two UI clients on one engine (the Tauri
  window + the browser at `:1420`) each see the other's persists as `On disk:`
  reloads and fight over the draft — test undo in one client at a time.
- **Selection**: the aimed layer is `selectedLayerId` (a row header, a tile, the stage's "lit by", `actions.ts::aimLayer`); a dark region picked on the stage is `selectedRegionId`. An empty map spot, the margin round the canvas or Esc (`actions.ts::clearSelection`) clears both.
- **A layer has a fixed id and a display name** (`decks.ts::layerName` / `useLayerName` / `useLayerNames`, `setLayerLabel`): the label in `decks.json` `layers[id].label`, else `prettify(id)`, the same pattern as effects' `labels`. Every place the UI names a layer reads it (row header, side panel header, "lit by", TAKE's hover via `pendingRows`, undo entries, toasts), so a name never reads two ways; `get_scene_context` prints it in quotes and takes it in `ids` (`engine_tools.py::_layer_labels`). Why not rename the id: the wall's pins, deck rows and agents' edits are keyed by it, so an id rename on the wall would land its faders on a new key and jump a faded layer back in front of the crowd. Known gap: `tidy` forgets the record (and label) of a layer that is gone with no clips on its row, so ⌘Z of such a delete brings the layer back under its default name. It is described by where it lights (`LayerRowHeader.tsx::lightsLabel`: `layerTitle` + `layerHow`).
- **Row order is display only** (light adds up): the draft's scene order, wall-only layers after the layer they follow. A row drag reorders **the draft alone, whatever the aim**, and `actions.ts::legKey` sorts layers by id, so a reorder never arms TAKE (the wall takes the order at the next TAKE) and ⌘Z restores it. Writing both legs was rejected: a `live.load` rebuild in front of the crowd for nothing visible, and undo (draft only) would then arm TAKE. If layer order ever starts to matter to the picture (the engine's planned `post` / `layerRef` cross-layer reads), `legKey` must compare order again.
- **Multiple layers on one target only add light; they can't process each other.**
  "Clip → kaleido → strobe" is a chain, not more layers: `docs/TODO/render-engine-roadmap.md` §5.15.
- **A clip effect with no clip is dark without an error**, as is a new layer
  (`videoClip`, no clip) until a clip fires on its row.
- **Groups** (`GroupPicks.tsx`): ⇧-click regions on the map to build a
  set, then "Group N regions…" names one: it floats on the map and fills the
  inspector, because a toolbar button in the map's corner went unnoticed. "+ New layer"
  also makes groups (a ticked set that is no region, no group and not all), and its
  group presets carry rename / delete (right-click). With a group selected
  (`selectedGroupId`), ⇧-click toggles membership. Naming a set an existing group
  already has selects that group instead (`createGroup`). Written through
  `identity.setGroups` to `identity.json`, like region names. Rename and
  delete refuse while LIVE names the group; delete also refuses while a design
  layer does, with a toast action that deletes those layers + the group, and an
  Undo that restores the group before its layers (the engine refuses a layer
  naming a missing group); rename rewrites design selectors and the dormant
  rows' saved targets (`decks.ts::renameGroupRows`); delete sends a dormant row on it to
  Unassigned. How a layer takes a group's members (each separately | as one surface
  (`merge: true`, clears `pick`) | one, new every 4 bars | one, fixed; a pick mode clears
  `merge`) is in the target popover (the row's lights chip). A member edit on a group LIVE uses leaves
  the scene JSON unchanged, so it sets `store.groupsPending`, which arms TAKE. Studio's Render panel "Made for" lists groups too; size and
  auto-crops follow the group's box.
- **Edge fade** (`components/EdgeFade.tsx`, `actions.ts::setEdgeFade`): a share of
  the canvas size, not pixels, and on the same scale as the OUTPUT popover's edge
  fade for the whole image (`alignment.json`, `render-engine.md` §2.8). The slider
  in the side panel for the selected region or group (hidden for an All
  layer, which has no one target). It belongs to the target, not the layer: saved
  in `identity.json`, and it reaches the wall at once on both legs, so TAKE has
  nothing to arm. A drag sends latest-wins writes. Group rename and delete's Undo
  carry the group's fade over by hand. Engine rules: `render-engine.md` §2.2.
- **Old scenes** are normalised at the one parse point
  (`state/scene.ts::parseScene`: `bindings` → `layers`, selector `id`/`tag` →
  `region`/`group`), so `designDiffers` and every mutation only see new keys.
- **Region rename** (`actions.ts::renameRegion`, the ✎ on a region
  rows): writes the label through
  `identity.setGroups` to the pack's `identity.json`, not `sceneCommit` — a
  name is pack identity, not scene content, and the id everything points at
  never changes. A rebuilt pack is a new folder, so it starts without those
  names. `ui`-actor changes aren't re-pulled (`state/telemetry.ts`), so the caller
  applies the reply's `pack` itself.
- **The Code window saves per file** (`MonacoPanel.tsx`): ⌘S in the editor /
  the Save button saves the *open tab* — a shader through `effectUpsert`
  (engine validates before writing; red strip with line-mapped errors,
  amber on an orange probe), scene.json through `commitSceneNow`. Dirty ●
  per tab; unsaved shader buffers live in a module store per project, so
  closing the window keeps them. One Monaco model per file (`path`).
- **Saving `layoutSplit.tsx` blanks every room until a page reload** (dev only):
  hot reload gives `Pane` a new identity, so `Split`'s `c.type === Pane` drops every
  child, with no error.
- **Panel layout** (`ui/layoutSplit.tsx`, `ui/layoutStore.ts`,
  hand-rolled, no dependency): each `Split` has one `fill` pane; others
  have a CSS default (`'248px'`, `'36%'`) until dragged, then a stored px
  size. Dragging an edge resizes the pane on the far side from the fill;
  double-click an edge = default. Unlocked, a ⠿ grip drags a pane onto a
  sibling to swap (keyed, no remount). **Locked by default** (⚙ Setup →
  Lock layout; an amber "LAYOUT UNLOCKED · LOCK" chip shows while off;
  Reset per room / all). Persisted per project in
  `<project>/ui_layout.json` (`{schema:1, locked, sizes:{"perform.cols/side":340},
  order:{"perform.cols":["side","main"]}}`, absent key = default) via
  `ui_layout_read/write {scenePath}` (`src-tauri/src/layout.rs`, atomic,
  devport twins, debounced 400 ms, flushed before a project switch). Not
  in `project.json`: the MCP rewrites that from another process, and one
  writer per file keeps the locked canvas safe.
- **TAKE disarmed fades out** (`DeckPanel.tsx`, opacity 30 %): with nothing to take it shouldn't ask for a press; it stays clickable.
- **TAKE arming** compares the two legs as `actions.ts::legKey` writes them
  (key-sorted scene, `transport` ignored because TAP moves both legs live, dial
  pins folded in as values, mixer `@` overrides with neutral entries and solo
  dropped) — a design-only mute is a pending TAKE. Only overrides the store knows about count: it's patched by
  `actions.pin` and re-read by `hydrateOverrides` (hydrate, take, pull), so
  a `param.set` from an external client (MCP, raw WS) isn't seen until the
  next hydrate.
  Live JSON is re-read after every ramp completes (`deck` channel → idle).
  The check parses and canonicalises both scenes, so only `DeckPanel::useDraftDiffers`
  runs it (TAKE and the stage), memoised per leg: a fader drag re-keys one leg. Same rule for
  the row headers' tags (`Show.tsx::rowTags`): computed per layer structure, not per render.
- **Looks are gone** (saved scenes, their strip, GO, the looks-walking auto-pilot, the shell's `looks_*` commands). Old shows' `looks/` folders stay on disk, untouched: since 2026-11-10 autosave, fork (Save as…) and relink no longer carry them (an old autosave snapshot that names them still writes them back). Row auto-pilot replaced theirs ("Clip decks").
- **Shared mask assets** (`state/masks.ts`): each region's mask is loaded
  once → tinted overlay, 256-px pick map, silhouette thumbnail (the region
  glyphs in every list) + the pack's `surface.png` for the map's photo mode.
- **The native image lives *under* the page** (the underlay, host side in
  [render-engine.md](render-engine.md) §1b). `<NativeSlot params>`
  (`NativeSlot.tsx`) is a hole: it measures itself and the engine draws
  there, beneath a transparent webview, so anything inside or over it
  (mask overlays, the warp grid, dropdowns, modals) composites on top.
  Three users, differing only in `PreviewParams`: the stage's WALL view
  (`Stage.tsx`, source `live`), its PREVIEW view (`Stage.tsx`, source `design`; the
  `SurfaceMap` canvas only draws region overlays, cleared transparent). The stage
  carries a **surface** slider and a **dark ↔ lit** fader (`ui/SurfaceSlider.tsx`), tuned
  independently per view in localStorage (surface 0.5 / 0, lit 1 / 0; the views keep
  the old rooms' keys, PREVIEW's `wzrd.surface.prepare`), so WALL defaults to pure projector output →
  `PreviewParams.surface` + `surface_lit`, the engine's wall model
  (`render-engine.md` §1b): surface = how much wall is simulated, dark ↔ lit = only
  how bright the room is. PREVIEW defaults lit because the dark surface is too dim to
  author on. A pack without the
  bright crop says "Dark only" until it's rebuilt. The third user is Align's `WarpCanvas` (the
  program view — the projector's exact output incl. local corrections,
  dimmed 0.55, over the projector rect). The mode is resolved once at boot
  (`api/previewMode.ts`): `underlay`, `window` (`WZRD_PREVIEW=window`, the
  old child window — the WALL view only, PREVIEW/Align draw the JPEG) or `none`
  (browser — JPEG everywhere, approximate). Components branch on
  `nativeUnderlay()`. The JPEG `preview` channel is demand-gated like
  every streaming channel (next bullet); never hold it by default — that
  kept the JPEG readback and the design leg running in every room.
- **The webview measures its own frames** (`api/frameMonitor.ts`, started
  from `main.tsx`, invisible, every build): rAF intervals in a fixed typed
  ring plus main-thread stalls (50 ms timer drift), sent once a second as
  `perf.ui_report` and read back as `perf.snapshot`'s `ui.webview`
  ([render-engine.md](render-engine.md) §2.9 "Frame-watch"). Paused while
  the document is hidden. Not an operator action, so not in `actions.ts`.
- **Stall recorder: a UI freeze names its cause in the app log** (`ui-stall:` lines, every build;
  read them with `uv run scripts/ui_stalls.py`, also `wzrd stalls`: per launch, operator marks
  first, each with the 20 s of log before it). The page's meter lives in WebKit's content
  process, so it cannot see the app's **main thread**, which carries every click and drag to the
  page and every plain command; when that blocks, the operator's hands freeze and the page's
  frames stop while its own thread is free and the engine holds 60 Hz. Four sources, one prefix:
  `stallwatch.rs::timed` wraps the invoke handler (`command X held the main thread N ms`, from
  8 ms); its watchdog pings the main dispatch queue every 100 ms (`main thread blocked N ms: no
  command running…` = AppKit, WebKit or Tauri work; `WZRD_STALL_SAMPLE=1` also writes that
  stall's stacks to `~/WZRD/logs/stall-*.txt`, off by default because `sample` pauses the render
  thread); the frame monitor sends `webview page thread blocked N ms` or `webview frames stopped
  N ms with the page thread free`, each with what was pressed or called in the 400 ms before
  (`api/breadcrumbs.ts`: presses, keys, drops, shell calls ≥ 30 ms or still out, telemetry
  batches ≥ 8 ms); and the top bar's **⚑ Lag** button (`TopBar.tsx::LagButton` →
  `frameMonitor.ts::markFreeze` → `ui_freeze_mark`) writes `ui-stall: MARK …`, the operator's own
  "that froze": the last 15 s of page frames, presses and calls, plus the main thread's slowest
  ping answer and slowest command. It is named Lag because Z's FREEZE is a look.
  **The recorder must not cause what it records:** no line is written on the main thread
  (`note` hands it to the `ui-stall-log` thread, which writes at most 4 a second and then one
  line counting the rest with the longest of them; marks are exempt), a plain command pays
  about 90 ns of bookkeeping, a tracked page call about 130 ns. `WZRD_STALLWATCH=0` turns both
  halves off (the page asks `ui_stall_enabled` once), for an A/B. **Traps:** a new high-rate
  call or long-poll through `transport.call` shows up in every line; long-polls (`wait=` in a
  hub path) are skipped in `trackCall`. The app keeps ten days of logs, so a mark worth chasing
  is copied into `docs/TODO/backlog.md` "UI freeze hunt" before it ages out. On a dev build the
  whole top bar is tinted amber, with the reason in the logo's tooltip (`TopBar.tsx::useDevBuild`): it shows when the shell is a debug build or the page comes
  from Vite's dev server (`tauri dev --release` is a release engine under a dev-mode React).
- **Telemetry is demand-driven and batched** (`api/telemetryDemand.ts`,
  shell `engine.rs::ChannelDemand` + `telemetry_loop`). Sticky channels
  (`deck`, `masters`, `fps`, `hot_reload`, `changes`, `alignment`, …) and
  `log` always flow. The streaming ones — `preview`, `audio`, `transport`,
  `drivers`, `frame_stats`, `perf` — reach the webview only while a mounted
  component holds `useTelemetryDemand(channel, active)` (or
  the shell's batching, which the browser bridge copies): Tempo → `transport`, a driven `LayerParams` row → `drivers`, Debug → `frame_stats` +
  `drivers` + `perf`, JPEG fallbacks → `preview`. The webview refcounts
  and sends the shell the *union* (`telemetry_demand {channels}`, once per
  microtask, only on change — a reload can't leak demand). The engine
  skips the work behind an unsubscribed channel (`audio`/`transport`/
  `drivers` payloads, the JPEG readback + design leg). A component that
  shows a streaming channel without demanding it just sees stale data.
  The shell emits `engine:telemetry` as an array, at most once per ~33 ms
  (one Tauri emit = one webview eval); within a batch a streaming channel
  keeps only its newest frame. `state/telemetry.ts::ingestTelemetry` turns
  a batch into **one** store write (a channel → handler table; log and
  reload history appended once per batch), so selectors run once per batch,
  not per frame; the telemetry slices have no setters. Boot replays the
  sticky channels through it too (`App.tsx::replaySticky`). Select primitives
  from these slices (`LayerParams` reads the row's `value`, not the row
  object; Tempo the integer beat) or every batch re-renders the subscriber.
- **One stage, no side-by-side monitors, on purpose.** On a projection gig the building is the WALL monitor; a second PREVIEW picture (or a sampled JPEG thumbnail of the draft) wakes the design leg in the normal show posture. What's queued shows as TAKE's pulse, CUED tiles and the side panel's badge; the stage shows PREVIEW while you work a cue. A second native view (show-room E3) only if that proves not enough.
- **Idle-cost rules for animations:** animate only `opacity`/`transform`.
  Glows are pre-painted shadows whose opacity moves (`.arm-glow` on the
  armed TAKE — the element must not clip, so its fill lives in an inner
  wrapper); the
  beat lamps re-render once per beat and decay via `animate-beat`.
- **The hole rule: nothing between a `<NativeSlot>` and the page root may
  paint a background over it**, or the image silently vanishes. `html`,
  `body`, `#root` go transparent under `:root[data-underlay]`; a `Panel`
  holding a slot takes `hole` (no `bg-panel`); `.dim-grid` stays off the
  slot (Align draws its grid in the SVG, around the projector rect). In dev
  the slot walks its ancestors on mount, `console.error`s and outlines any
  that paint a background red. Siblings may paint freely.

## Logo and icons

`scripts/brand_assets.py <source.png>` regenerates all of them from one flat-colour additive image: `public/wzrd-logo.svg` (TopBar), `wzrd-logo.webp`, `favicon.*`, `src-tauri/icons/*`, and it keeps the source in `brand/`. Tauri embeds the icons at compile time, so a new Dock icon needs a rebuild. In `tauri dev`, macOS takes the Dock icon from the first `.icns` in `tauri.conf.json`'s `bundle.icon`, and the window icon from the first `.png`; `icon.png` is listed first because it's the largest.

## Effect clicks and the main thread

A click on an effect card pushes with `commitSceneMutationNow` (no 150 ms
debounce: nothing to collapse). A plain `#[tauri::command]` runs on the **main
thread**, so one that waits on the engine freezes the whole webview; commands
whose reply can defer through a design apply (`scene_load`,
`effect_upsert`/`remove`) are `#[tauri::command(async)]`. Those no
longer run in strict arrival order, so anything that must follow an apply
awaits it (`commitSceneNow`), never just calls next. Every engine method that
waits on the render thread runs under the command's timeout (5 s, 15 s for
applies) on a helper thread; only the methods in `engine.rs::INLINE_METHODS`
(reads, `param.set`, `master.set`, alignment) answer on the caller. A new
engine method is timed out by default; add it there only if `rpc::dispatch`
answers it without a reply channel.

**No queued engine command runs on the main thread** (2026-11-08). The four
that did, and stalled the laptop UI a frame or more each (`preview_set_source`
on every aim flip, `live_set_param` every 25 ms of a wall-modulation drag,
`transport_set`, `preview_file`), are `command(async)`. Their order, which the
main thread used to give for free, is `api/ipc.ts::serial`'s job: one call in
flight per lane (`live_set_param` per layer + param, one `transport` lane, one
each for the preview source and the Studio file), the rest sent in order, and a
waiting call with the same merge tag replaced by the newer one (both callers get
its answer; a tempo resync never merges into bpm moves). The helper threads are
capped at 32 (`MAX_RPC_HELPERS`; past it a call fails "engine busy" instead of
stranding another thread on a wedged render thread), and a queued call that does
wait more than 2 ms from the main thread logs a warning naming it.

## Browser bridge (dev harness)

The same Vite build runs in a plain browser: `src/api/transport.ts` picks
Tauri `invoke`/`listen` inside the shell, else `wsBridge.ts` — JSON-RPC to
the engine's WS (`ws://127.0.0.1:9123`, `?ws=` overrides; declares
`hello {actor:"ui"}`) plus, for everything the shell does itself (files,
projects, clips, engine restart, hub + library), the shell's **debug-build-only
HTTP twin** `src-tauri/src/devport.rs` on `127.0.0.1:9124`
(`WZRD_DEVPORT`), reached through Vite's `/__shell` proxy. It calls the
same Rust command functions on the main thread (the `hub_*` /
`library_*` twins run on the connection thread instead — a hub call can
block for seconds — and `GET /file?path=` serves library media), so a browser seat follows
project switches (the old Vite file middleware was pinned to
`WZRD_SCENE`). A switch shows up in the browser as an engine-socket
reconnect → hydrate. Use it to drive and screenshot the UI with browser
tooling while `pnpm tauri dev` runs. Two seats are independent: edits from
one aren't mirrored into the other's store (both declare actor `ui`).
**A seat without the app:** a windowless `render-core --bench <scenario> --ws-addr` on a free port,
`WZRD_DEVPORT=<stub> pnpm exec vite --port <free> --strictPort`, and `?ws=ws://127.0.0.1:<port>`.
The stub answers `POST /cmd/<name>` with `{result}` or a 500 `{error}`: `project_current`,
`engine_status`, `read_mask_png`, `list_effects`, `decks_read` (`{doc, mtime_ms, missing}`) and the
file reads and writes are enough for the show rooms. Without `WZRD_DEVPORT`, Vite proxies to the running app.
The JPEG monitor can stay on "no preview frames" after a page load (a demand race in the bridge, seen
only here; a second reload clears it), so judge the picture with `preview.snapshot`.
Browser-tooling traps (Claude in Chrome): CDP's synthetic mouse drag
doesn't fire HTML5 drag-and-drop (deck drags are pointer drags, so they work,
but only Chrome has exercised them, not the shell's webview); and the screenshot's coordinate frame can
differ from the page's CSS viewport (seen: 1456 vs 1543 px), so
coordinate clicks miss — click via element refs (`find`). In dev, the
modules are importable from the page (`await import('/src/state/store.ts')`)
to read store state as evidence.

**Driving the Tauri webview itself (agents).** The native underlay is
invisible to the browser seat and to webview screenshots. Two devport hooks
cover it without taking the operator's keyboard focus: `POST
/cmd/webview_eval {js}` runs a script in the app's own webview (e.g.
`import('/src/state/store.ts').then(m => m.useStore.getState().setRoute('align'))`
to switch rooms — not `localStorage` + reload: a stored `align` route boots
into Show; the afk-session `room` helper does this), and `POST /cmd/debug_log {msg}` (callable from that script via
`/__shell/cmd/debug_log`) writes `[webview] …` into the app log — the way
to read a value back. After a hot reload `import('/src/state/store.ts')` is a second,
stale store: Vite serves the live one as `store.ts?t=…`, so take that URL from
`performance.getEntriesByType('resource')`. To check a UI state without touching the
operator's draft, `setState` a fixture `sceneJson` in a browser seat: it has its own store
and nothing reaches the engine until a commit. The engine's `preview.snapshot` RPC returns exactly
what the native slot shows; `screencapture -l <windowid>` grabs the real
window (underlay included) even when it is covered.

## Show build: `wzrd-show`

**Shows run a release build**, never `pnpm tauri dev` (the gig of 2026-11-07 ran
dev: debug assertions everywhere, render-core at opt 1, React's dev build under
StrictMode rendering twice, and a relaunch or reload on any agent's edit).
`cd wzrd-app && pnpm gig [--scene …]` runs `tauri build --no-bundle` (opt 3,
`dist/` embedded) and execs `src-tauri/target/release/wzrd-app` with the args;
env vars (`WZRD_OUTPUT`, `WZRD_UI_HZ`…) work as in dev. `wzrd-show` (`scripts/wzrd show`, also `build`; `scripts/wzrd setup` links
it onto the PATH as `wzrd-show` and `wzrd`, the latter = dev) is the same app without
the wait: it rebuilds only when a file the binary is made of is newer than the
binary (the list is in the script: a new embedded input goes there too, or the
built app silently runs old code), `--rebuild` forces it. Build from a tree with no
in-flight TS error (`tsc -b` runs first). What differs from dev: no devport
(:9124, so no browser bridge / `gig_sim.py`); the hub repo, projects root and
shipped effects still resolve through `CARGO_MANIFEST_DIR` (this checkout), and
`uv` / `cargo` are absolute paths, so a Finder launch works too. A debug build
logs a WARN at each engine boot, and `engine_status.build` says `debug` |
`release`. Dev keeps debug assertions except in `objc2` (a signature check on
every `msg_send`, hundreds per frame through wgpu's Metal backend) and
`wgpu-core` (a lock trace per snatch lock): `Cargo.toml` profile overrides.

## Traps

- **A fully covered window is a hidden page to WebKit**, which suspends its process, holds
  timers to one tick a second and stalls them for ~10 s at a time: auto-play lives there.
  `backgroundThrottling` (tauri.conf.json) and `lib.rs::keep_covered_page_running` (two private
  WebKit preferences, a log line when they are missing) switch that off. `document.hidden` is
  still true and `requestAnimationFrame` still stops, so nothing the wall needs may hang on
  either. A web process that dies is reloaded.
- **The app has no UI tests; its small pure rules are pinned by node-run checks.** `pnpm check:deck-rows` (the filing rule's vectors, also run by `test.py mcp`) and `pnpm check:rules` (`needsClip`, the target helpers, `sceneJsonFor`, `isActiveJob`; also run by `test.py mcp`, right after the deck-row check). The modules they import (`scene.ts`, `deckRows.ts`, `api/jobStatus.ts`) may import the store only as types, or node can't load them. Change a pinned rule and its vectors together.
- **HTML5 drag-and-drop doesn't work inside the shell.** Tauri's native
  drag-drop stays on (Finder drops into show setup, `useFileDrop.ts`), and
  on macOS WKWebView it swallows in-page HTML5 drags — `drop` never reaches
  the page (the grid → tray drag silently did nothing).
  Drag between panels with `ui/media/pathDrag.ts` (pointer events), and
  never set `draggable` on a pointer-drag source: a native drag session
  would cancel the pointer stream.

- **Anything that can move a `<NativeSlot>` without resizing it must call
  `layoutStore.notifyLayout()`** (fires `wzrd:layout`, which NativeSlot
  listens to) — a ResizeObserver misses a pure move. `layoutSplit` already
  covers drags, swaps and panes mounting/unmounting.
- **Preview-slot configs and engine commands travel on different
  channels** (`preview_set_slot` → the host's preview-cfg channel; RPCs
  like `preview.file` → the engine command queue, drained first). React
  StrictMode's dev double-mount sends a hidden "main" slot config between
  `preview.file` calls, so the engine only drops the Studio file when a
  *visible* non-file slot takes over — never on a hidden one (2026-10-15).
- **`tauri dev` doesn't watch `render-core/`**: after an engine edit,
  `touch wzrd-app/src-tauri/src/lib.rs` to make it rebuild.
- **`import('/src/…')` from a page can get a second module instance**
  after Vite HMR updated that module (`?t=` URLs): calling `setRoute` on it
  does nothing. Drive the UI through DOM clicks, or reload first.
- **Monaco `onChange` must route by the changed model's URI, never by
  `activeTab`**: on a tab switch `@monaco-editor/react` can fire a change
  for the new (transient `loading`) model through the previous render's
  closure — routing by tab wrote "// loading…" into `sceneJson` and blanked
  every layer (found 2026-10-14). Same family: `onMount` runs once, so
  anything registered there (the ⌘S command) calls through a ref.
- **The full-frame "background" region** means almost every map click hits
  a region; deselect relies on clicking the selected thing again or Esc.

- **No emitted `vite.config.js`.** Vite resolves `.js` before `.ts`; a
  `tsc -b`-emitted copy silently pinned a stale config (found 2026-10-09).
  `tsconfig.node.json` now emits to `node_modules/.tmp/`.
- **Monaco is bundled, not CDN-loaded** (`monacoSetup.ts`: editor core +
  JSON only, local workers, `wzrd` theme). The CDN default rendered a blank
  editor offline — venues are often offline.
- `pnpm add` under a running dev server breaks Vite's resolved paths;
  restart `pnpm tauri dev`.
- A Rust edit makes `tauri dev` restart the app before the old process
  has let go of its ports: the dev port retries its bind, but the engine
  WS (9123) can lose the race — the app then comes up with the engine
  down and the banner's "Restart engine" fixes it.
- Colour defaults from `effect.describe` arrive as float arrays — convert
  with `LayerParams.tsx::toHex` before writing a scene.
- **Never use `<input type="color">`**: in the Tauri webview it opens macOS's
  fixed swatch grid, which never marks the current colour. Colour rows open
  `ui/ColorPicker.tsx` (a popover: saturation/value field + hue strip with
  markers on the active colour, before → now swatches, hex field, presets).
- **A page reload skips React unmount cleanups**, so a `<NativeSlot>` never
  gets to hide itself; `initPreviewMode` resets the slot to hidden at every
  boot. Same family: an effect that only measures on mount misses a
  component that renders a "waiting" stub first (`WarpCanvas` re-measures
  once the alignment doc arrives — before that fix, loading straight into
  Align drew infinitely large handles).

## Keyboard (single keys, ignored while typing)

T take · ⇧T clear (by the shift key, so caps lock can't swap them) · B blackout ·
F (hold) flash · Z freeze · Tab tap · `` ` `` bar line · ←/→ walk the row and cue
· ⏎ fire the cursor tile (not while a button has focus) · ⌫ cut it from the deck (only after a press on the
grid; ⌫ elsewhere deletes the aimed layer, on a cue only) · ↑/↓ previous / next row (aims its layer) · ⌘N + New layer ·
1–9 fire / ⌥1–9 cue slot N of the row · P update the cursor tile's thumbnail · M ■ stop the aimed row (its leg, faded over CLIP) · [ ]
its opacity · ⌘S save the draft (inside the Code window: save the open file) · ⌘Z /
⇧⌘Z undo / redo a draft edit (⌘Z also restores removed deck tiles) · Esc: help, deck selection, then the
selection (with a popover open, Esc only closes it) · ⌘0 Studio · ⌘1 Show (⌘2 too) · ⌘3 Align · ⌘4 Debug · ? help. **Held keys don't repeat** except ←→↑↓ and [ ] (a held B flickered blackout, a held ⌫ deleted layer after layer). Window key handlers check `ui/typingTarget.ts::isTypingTarget` + `modalOpen()`; Align's arrow nudges also stand down under a popover or with ⌘/⌃/⌥ held. Studio has its own
single keys (see "Studio + the hub"); none of the above fire there.
**While a modal or lightbox is open nothing here fires** (not even ⌘0–4;
`ui/media/modalState.ts::modalOpen()`, show-setup G11) — digits in a
dialog must not select layers, T must not TAKE.
Faders: press = jump, ⇧-drag = fine, double-click = reset; a dial's descriptor `ui.curve`
tapers its bar (value = min + span · position^curve, `ui/faderScale.ts::taper`, also in `RangeFader`). **No mouse
wheel** — the wheel always scrolls the panel. A hardware controller drives
faders through the same `actions.ts` calls ([midi.md](midi.md)).
