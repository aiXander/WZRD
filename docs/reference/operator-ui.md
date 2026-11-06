# Operator UI — the `wzrd-app` webview

> How the human-facing control surface is organised and why. Engine
> contracts it talks to (RPC, telemetry, legs, alignment) live in
> [render-engine.md](render-engine.md) — §2.x pointers below go there. The
> north star is [user_design_spec.md](user_design_spec.md). Redesigned
> 2026-10-09 (Resolume-style revamp); the previous rack/inspector UI is gone.

## The three rules every control obeys (`src/state/actions.ts`)

1. **The room decides what your controls touch.** There is no leg switch.
   `controlLeg()` / `useControlLeg()` read the route: Live = the wall, every
   other room = the draft. Layer faders, mute/solo and dial pins write that leg.
   `<html data-deck>` follows the room too (cyan Design, red Live and Align), so
   the mode is visible from across the booth. `deck.preview_source` is engine
   plumbing now, not a control: `App.tsx` sets it from the show room (other rooms leave it, so Debug reports the leg of the room you came from), and the monitor pins its
   own `source`. **Changing rooms never changes the wall.**
2. **Masters are the room, not a leg.** `setMaster` writes **both** legs;
   `App.tsx::lockLegs` copies live's masters onto design and calls
   `transport.set {sync}` at hydrate. With identical speed masters the two
   clocks then stay in lockstep, so a TAKE (which copies design's control
   state + clock into live) never jumps the wall's brightness, speed or bar
   grid. Don't reintroduce per-leg master writes.
3. **Structure is authored in Design**, with one exception: Live's side panel
   has the same Effects | Generators | Masters switch as Design (Xander,
   2026-11-06), so effect choice, targeting, duplicate and delete from the
   inspector reach the wall at once through `commitToWall` below. Colours stay
   Design-only: in Live they render read-only with an "edit →" jump
   (`actions.ts::editInDesign`), and renaming a layer refuses (its wall pins are
   keyed by the id and would be orphaned); scalar faders stay playable
   as pins, modulation stays fully editable (it's playing, not authoring: see
   "Modulation" below). **Live has no TAKE: whatever you do there plays on the
   wall now** (Xander, 2026-11-03). A scene edit made in Live (a clip click or
   stop, a re-file, clip settings) goes through `sceneCommit.ts::commitToWall`:
   the same mutator runs on the live scene → engine `live.load` (one in flight,
   latest wins) **and** on the draft, so a later TAKE from Design can't undo it.
   `live.load` never compiles: a shader the cache hasn't cleared comes back
   `needs_probe`, the draft's probe clears it, the wall retries. A look clicked
   in Live always GOes (`recallLook`). Edits whose wall half went another way
   use `commitDraftMutation` (the `live.setParam` mirror, the tempo copy):
   routing those through `commitSceneMutation` in Live would rebuild the wall
   for nothing. Deck housekeeping never touches the wall: removing a playing
   tile stops it on the draft only (`stopSlot(…, draftOnly)`); it stays an OFF
   DECK tile to stop from. There is no hard CUT anywhere: FADE at the far left
   is the fastest change.

Live writes are **throttled (leading + trailing), never debounced**
(`actions.ts::throttled`, 25 ms: pins, masters, shared `ui.slider` knobs via
`setSharedKnob`, feed dials, live modulation). The old rack used a 25 ms *debounce*,
which never fired mid-drag (pointer events arrive every ~16 ms) — faders only
"landed" when the hand paused. That was half of "the sliders don't do much";
the other half was guessed ranges (e.g. `scale: 50` on a 0.5–8 control).
Every scalar now uses the effect descriptor's `min`/`max` (`LayerParams.tsx
::rangeFor`, extended to include an out-of-range scene value). A descriptor's `ui` blob
adds dropdowns, headings and dials that hide by mode ([effects-library.md](effects-library.md));
visibility follows pins too, because a mode dial pins in Live like any fader.

**A Design dial drag must not re-render the room.** It writes the scene on every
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
`TargetRow`/`SlotTile` are `memo`'d on a stable `header` and per-row clip lists
(`useClipsByTarget`). **Trap:** a layer from `layerStructure` has no dial values;
read those from the scene (`LayerParams` subscribes itself), and keep `header`
and `onEffectDrop` stable (`onEffectDrop` is a context: a fresh closure
re-renders every tile past `memo`).

## Rooms (`src/routes/`, ⌘0 Studio · ⌘1 Design · ⌘2 Live; Align ⌘3 + Debug ⌘4 via ⚙)

| Room | What it's for | Key files |
|---|---|---|
| **Studio** | Make, browse and label content (studio plan A2): library roots + folder tree, a folder grid of static thumbs, the preview monitor + the focused item's record and labels, the style tray. Full map: "Studio + the hub" below. | `Studio.tsx`, `components/studio/*`, `state/studio.ts` |
| **Design** / **Live** | The two show rooms, one component: see "The show frame" below. | `Show.tsx`, `Stage.tsx`, `DeckPanel.tsx` |
| **Align** | §2.8 warp; side panel with the "projector bumped?" recovery hint, test patterns, background (lit-background warning). | `Align.tsx`, `WarpCanvas.tsx`, `state/alignment.ts` |
| **Debug** | Engine internals (unchanged content, restyled), plus the plain "Performance (frame profiler)" readout of the `perf` / `perf_spike` channels — headroom, stage p95 table, threads, clips, last spike ([render-engine.md](render-engine.md) §2.9). | `Debug.tsx` |

## The show frame: Design and Live are one layout

`routes/Show.tsx` renders both rooms. What they share is **the same mounted component in the same place**, so nothing moves or blinks on a switch; only what differs swaps, inside its own panel. Don't split them back into two routes, and don't give a shared element a room-specific position, size or split id: a shared `show.*` layout is the point (one `ui_layout.json` entry for both).

| Slot | Both rooms | Design only | Live only |
|---|---|---|---|
| Stage (`Stage.tsx`) | The image at one rect; header in fixed order and widths: room tag, surface, dark ↔ lit, Regions; ⤢ Stage at the right | Tinted regions by default, a click aims the inspector; ↶ Undo, Code | Regions off by default, a click aims the dials; source pinned to `live` |
| Looks strip | `LooksBank` | AUTO disabled | AUTO |
| Bottom panel | Clips \| Layers tab (one remembered choice); same clip tile size and row-label width | Row labels are the target list (`TargetHeader.tsx`: layer chips, "+", group picks); effect cards drop on rows; a click plays on the draft | Plain row labels that aim the dials (red ring = the dials' layer, which may be a non-clip effect, so a ringed row can show no tiles); a click plays on the wall, no DESIGN marks |
| Side, top | Deck (`DeckPanel`): FADE, BAR/NOW | TAKE, PULL. **TAKE's only home** | No TAKE/PULL (nothing above FADE); FADE + BAR/NOW time a look's crossing |
| Side, middle | Masters at one rect; an Effects \| Generators \| Masters switch, remembered per room (`wzrd.show.designSide` / `wzrd.show.liveSide`, both open on Effects); the inspector shows the room's leg (Live: the wall's layers) | Effects = the **FX stack** (below; header row from `LayerInspector.tsx`, shared with the switch, its ▸ unfolding what rarely changes: target, Members, edge fade, Duplicate, Delete; per-machine `wzrd.inspector.details`). On the Effects tab the dials live in the stack's cards; the Generators and Masters tabs keep the dials dock (`LayerParams`) under them. Renaming a layer changes its id, so its draft pins move with it in the same undo step (`actions.ts::renameLayer`); a generator's layer keeps its id (it links the deck slot). New layer: **+ Add effect** with a layerless target picked, or a row's "+" | Inspector edits hit the wall at once; no rename, no new layers (Live never picks a bare region) |
| Side, bottom | Dials (`LayerParams`) with one header | Dials write the scene | Dials pin on the wall |

- **⤢ Stage folds the looks and bottom panel in both rooms** (per machine): a per-room fold would make the image jump on every switch.
- **Selection crosses rooms.** Live always keeps a layer aimed; if that displaced a draft-only layer, returning to Design restores it (`Show.tsx::displaced`).
- **Entering Design pauses auto-pilot** (`App.tsx`): it loads each look into the draft and would overwrite your edits. The wall holds its look.

**Clip transport (2026-11-03).** A clip layer's dials start with `components/ClipTransport.tsx`: ▶/❚❚, a scrub bar over the whole clip (outside the trim dimmed) and the time; ←/→ on the bar steps one frame. It acts on the control leg like a pin (Design moves the draft, Live the wall) through the engine's runtime `clip.transport` (render-engine.md §3), polled at ~12 Hz while shown; the scene never holds a pause. Writes go through `actions.ts::clipPause`/`clipSeek`: one in flight per layer + leg, queued seeks collapsed into the newest. Dragging pauses, then resumes on release if it was playing. A `videoClip` layer's panel header names the clip file instead of "No effect" (`plainClipName`), so the bar stands alone; any other effect with a clip keeps its "Clip" row above the bar. Stills get no bar.

**One click replaces the draft** in two places, a look tile and PULL, and there are no confirm dialogs mid-set: if the draft held edits, the toast offers Undo (`actions.ts::draftSnapshot`: scene + pins + cued look). A deck tab's ✕ shows only in Design. T and P only fire in Design, where TAKE is on screen; B, F and Z work in Debug too.

**TAKE sends the press.** Only what design holds when TAKE is pressed reaches the wall (engine side: render-engine.md §2.6). `actions.ts::take` therefore sends every throttled write and the debounced draft push first (`flushThrottled`, `sceneCommit.ts::settleDraft`, which also waits for a push still probing), then promotes; the look it marks live and the `groupsPending` flag it clears are read at the press, so a look cued or a group edited during the wait for the bar line goes with the next TAKE. The draft stays editable during the wait and the Design preview shows those edits at once (only during the fade itself does it show what is fading in); they never reach the wall with this TAKE. No repo test pins the UI half: keep the reads above the first `await`.

**Pins across TAKE.** The engine's promote copies design's overrides onto live, so `actions.ts::pin` mirrors a Live pin onto the draft when the draft has that layer. Without it, a TAKE of an unrelated clip jumps a faded layer back in front of the crowd, and every wall fader falsely arms TAKE. **Solo never crosses:** `take()` clears the draft's solos first (a carried solo would hide what the TAKE brings), and `overridesKey` ignores `@solo` when arming.

`TopBar.tsx` is shared and holds still in every room: project menu (`ProjectMenu.tsx`), rooms (Studio | Design | Live as fixed-width tabs — Align is a once-per-gig room, so it and Debug live in the ⚙ **Setup** menu with the panel-layout controls; while you're in one it shows as an extra active pill; a stored `wzrd.route=align` boots into Live),
tempo (beat lamps from the `transport` channel, BPM double-click/scroll,
TAP, `1` = bar line here), the **jobs pill** (running/queued renders per
TextureFlow backend + a thin aggregate progress bar · $ today; its popover
holds the render queue, `JobsPill.tsx`; **Studio only** — since 2026-11-04 nothing about renders in flight shows in Design/Live) and **hub lamp** (`HubLamp.tsx`) — both "Studio + the hub"
below — health (Audio / FPS / Engine — a restart button while the engine
is down; next to FPS the **load meter** `LoadMeter` — a bar filled with `perf.load.ratio` (share of the 16.7 ms budget the busier of GPU/CPU spends, ~2 s window), a tick at `peak`, the gradient pinned to the track so the tip goes amber → red; tooltip names GPU/CPU ms and the heaviest GPU passes. It holds `perf` demand for good (2 Hz, a few KB); the **Audio** cell, `AudioLamp.tsx` + `src-tauri/src/audio.rs`, starts the audio server on click, see below). **Things that come and go** (ADOPT for agent edits, "Error — kept last good" after a failed hot reload, the layout-unlocked chip) sit at the left end of the right-aligned cluster, so they never push the tempo or health around. It clips from its left edge below ~1200 px so ⚙ and `?` never fall off — help
overlay (`?`), toasts. While the engine is down a red banner under the bar
(`EngineDownBanner`) shows the reason and one "Restart engine" button.

## The Audio lamp and the audio server

The dot is the engine's OSC freshness, not the server's process state: a running server whose destination isn't the engine's :9000 stays red. The shell starts the server at every boot without its page (`WZRD_AUDIO=0` opts out; a missing checkout or failed start is silent until a click). A click attaches to or starts the server, then opens its page in a new tab of the default browser; a click during the boot start waits for it rather than spawning twice. The server's own `--open` isn't used because the FFT has to go off first. **The app never shows audio levels or onsets:** the lamp says connected or not, and tuning happens on the server's page.

- **Ports come from the checkout's `configs/main.yaml`, never constants.** They vary per machine, and 8765 (the server's default WS port) can belong to something else. "Is it running" fetches the page and checks its title, so a foreign process on the port leads to a failed spawn with the server's bind error in the popover, not to opening the wrong page.
- **The Rust engine lives on the audio repo's `rust-engine` branch; its default branch `master` has none.** A checkout counts only if it has `engine/server/Cargo.toml`, so a plain clone reads as "not found". The popover's clone command names the branch; drop that when the repo cuts over.
- **Rust binary, always through `cargo build --release -p server`** (under a second when unchanged, so a pulled checkout never runs stale). A failed rebuild falls back to the existing binary, for a venue with no network for the pinned toolchain. `pnpm tauri dev` leaks cargo's env into this process, which would override the audio repo's toolchain pin, so it is stripped.
- **FFT off goes over the WS (`set_fft`), not a CLI flag:** it works on any checkout with no change in that repo. The server persists it in its `main.yaml`, so the setting sticks for manual runs too. Only a server this app started gets it; one started by hand keeps its setting.
- **Mic permission belongs to whoever launched the app** (the terminal under `pnpm tauri dev`). Expect a denied mic to look like silence, not an error: green lamp, flat levels on the server's page.

## Feeds in the app: a reader and the piece behind it

A reader (`image: { feed }`, [render-engine.md](render-engine.md) §2.11) is an ordinary layer: its Layers-tab row is named by the feed ("Crowd feed", a FEED tag, "on <target>" under it), outlined in `--feed` (lime) and pinned to the top of the stack (`LayerStack.tsx`, so an operator finds it at a glance), its panel reads "Reads ✦ Feed crowd", and its fader, mute, solo, effect and dials work as on any layer. **`image.feed` must stand alone,** any other key is a load error, so nothing may spread into it: `ImageRow` is read-only, an effect switch carries the object whole, and `clips.ts` replaces `image` rather than merging.

- **A reader on `all` has no deck row,** so a deck click can't touch it, and the Console adds it that way. Aimed at a region or group by hand, it is that row's clipless clip layer, and a deck click there turns it into a clip layer.
- **A generator or `surfaceWarp` card drops its `image`** as on any layer, and TAKE then takes the feed off the wall. Accepted: picking one is a visible act and `reading` goes false.

**The section under the Layers tab's mixer** (`components/FeedPieces.tsx`) shows the piece playing on each feed, one mixer row per layer; a click unfolds its dials, stages included, and colours and clips aren't dials. It reads the sticky `feeds` channel (`store.feeds`, hydrated with `last_payload`), not a scene, so it is the same in both rooms, follows a piece change on its own, and isn't there when nothing plays. **Writes go through `actions.ts::pinFeedLayer`:** throttled like a pin, on no leg and never through `sceneCommit`, because these layers are in neither leg. They end with the piece. The section is keyed by piece id so a change ends a drag, and a trailing write for a piece that has left is dropped, or a layer id shared with the next piece would catch it. A modulated dial shows its rest value with a ∿ (the channel doesn't stream); dragging pins it for the turn, double-click releases.

## FX stack and effect picker: chains, groups, thumbnails, rename/delete

**The FX stack** (`components/FxStack.tsx`; chain model `state/fxChain.ts`, edits in `actions.ts` `*ChainEffect` / `setChainBypass`) is the picked layer's chain, top to bottom in signal order: a **Source** card (the clip the first effect reads, a plain-clip stage, or the generator the chain starts from), then one collapsible card per effect, the last being the layer's own ("last: lights the wall"). A card has its name, a modulation dot, **◉ on / ○ off** (the engine's `@bypass` pin, render-engine.md §2.1: zero rebuild, a wall pin in Live that lands on the draft too), ⋮ (move up/down, Replace…, Duplicate, Remove) and its dials. **+ Add effect** opens the picker below as a popover and appends; on a target with no layer it creates one. Folded cards are remembered per layer (`wzrd.fxstack.closed`). It works on the room's leg: Live's structure edits go through `commitToWall`. Rules the chain write keeps (`fxChain.ts` header): **the layer's id stays the chain's top**, so an effect moving into or out of the last place changes id and its pins (dials, `@bypass`, not the mixer's `@opacity`/`@mute`/`@solo`/`@wall`) move with it (`actions.ts::moveChainPins`); **the clip rides on the first effect**, re-seated on every reorder or removal, and **a clicked clip feeds the chain's first stage** (`clips.ts::isFilterStage`), so effects survive clip changes; **a source entry never moves**. The last effect off leaves a plain clip, or gives a deck generator back its own `gen_<id>` layer. A deck generator gaining its first effect becomes the source stage of a new `fx_<row>` layer (`switchLayerEffect`). **Trap (engine bug, backlog "Engine: stages"):** a stage that keeps a memory, fed by another stage, crashes the engine on a design rebuild, so a memory effect may only run first or last in a chain (`fxChain.ts::memoryInTheMiddle`, refused with a toast), and a deck generator played on a row whose chain holds a memory filter plays as its own layer.

The effect picker (`components/EffectPicker.tsx`, the stack's popover and the Generators tab's grid; state + disk in `state/effectLibrary.ts`, its only writer; menu `ui/ContextMenu.tsx`). Each card has a tiny **cost dot** (green / yellow / orange; hollow = not measured yet; tooltip gives ms): that effect's GPU cost judged alone (render-engine.md §2.6), so the operator weighs it against the live fps. The picker re-polls `effect.describe` while any effect is unmeasured.

- **Effects vs Generators:** one picker, two tabs (`kind`; the Generators tab is `components/GeneratorPanel.tsx`, Design only, beside Effects and Masters). The side is derived, never stored: a shader with a clip-needing `image` input is an effect, any other a generator (`scene.ts::needsClip`; the MCP's `_is_generator` is the same rule), so an agent's new shader lands in the right tab's New by what its descriptor declares, and editing the descriptor moves it. Groups aren't typed: one shows on a tab if it holds a card of that tab or nothing yet, so an empty group shows on both. A Generators card click plays on the picked row through that row's slot for the shader, adding one if needed (repeat clicks don't pile up slots; the active card stops it); a drop files a slot at the cursor without starting it, like a clip. Rejected: a `kind` field or an agent-chosen folder, which could disagree with what the shader actually reads.
- **Search box** (header row, sticky; matcher `state/effectSearch.ts`): while it has text the sections give way to one flat grid ranked by score, ignoring fold state; Enter takes the top hit (never toggling the running effect off), Esc clears. Every query word must hit the name, section, a dial or the descriptor's `description` (`effect.describe` carries it, built-ins have none). Typos only count when nothing matches without them: tried first-class, "print" ranked oilPaint (one letter from "paint") above halftone.
- **Sections:** **New** (effects no group lists — every agent-authored shader lands here until filed; hidden when empty), the operator's named, foldable **groups**, the agents' groups (`agent_groups.json`, read-only here, marked `agent`, polled every 2 s; a card the operator files in their own group leaves it), then unfiled **Built-in**. Groups + fold state live in `<effects>/library.json` (`{version, groups:[{id,name,collapsed,effects}], newCollapsed, builtinCollapsed}`; Tauri `effect_library_read/write`, the write names its scene path so a late write after a project switch is dropped). `<effects>` is one folder every show shares, `~/WZRD/effects` ([effects-library.md](effects-library.md)), so none of this is per project. A group holding only generators is hidden, or it would read as empty. **Writes run one at a time, latest doc wins** (`persist`): a new group + its first card is two edits at once, and two writes in flight landed out of order.
- **Drag a card onto a deck row** = click the row, then the card: an empty row gets a new layer, a row with layers switches the selected one (else its first), and the row ends up selected (`actions.ts::dropEffectOnRow`). The one difference: dropping the effect already there leaves it on. Drag onto a picker section to file it. Drag onto "+ Group" to start a group with it. A card lands at the cursor (bar marks the slot; a folded or fixed section takes it at the end / by name). A group's header drags to reorder groups (`effect-group:<id>`; deck rows must refuse that prefix). A `[data-drag-scroll]` panel (the deck grid's rows, the inspector, the generator panel) scrolls when the cursor nears its top or bottom edge, faster nearer the edge, and keeps scrolling while the cursor overshoots it by up to 120 px within its width (the deck tabs above the rows). All are pointer drags (`ui/media/pathDrag.ts`, payload `effect:<name>`): Tauri's native drop handler swallows HTML5 drags, so `draggable` never fires `drop` in the shell, only in a browser seat. Switching to an effect that reads the surface by itself drops the layer's clip (`switchLayerEffect`).
- **`videoClip` has no card** (`EffectPicker`'s `shown`): it is "no effect", labelled **No effect** everywhere (`displayName`); a plain clip's stack shows only its Source card. Rejected: a "Plain clip" card — redundant with removing the last effect, and picking it on a generator layer swapped the generator for an empty player, leaving a dead ✦ slot.
- **Clip effects are dark without a clip:** an effect with an `image` input samples transparent until a clip is bound, with no error. Its card says "needs clip", and a layer using one with no clip gets a notice pinned to the bottom of the inspector.
- **Right-click a card:** Rename · Update thumbnail · Make current settings default · Move to ▸ (groups / New group…) · ✕ Delete (red, no confirm, Undo toast that re-upserts the saved source — the thumbnail isn't restored). Built-ins get Move only (their defaults item is greyed: no file to save into).
- **Make current settings default** (`makeSettingsDefault`): writes the dials of the layer showing the effect (selected layer first; design pins count) into the `default`s of its `descriptor.json` through `effect.upsert`, with an Undo toast. So agents and the Fader's double-click see them too, in every show; the repo's `library/effects/` keeps its own. A modulated dial keeps its old default (the toast names it): a descriptor default is one value. **An effect switch carries only dials moved off the old effect's default** (`movedDials`, plus the clip), otherwise `gain`, on all 29 library effects, would never reach a saved default; turning the effect off still keeps everything, as above. Right-click / double-click a group header: rename, delete (its effects fall back to New). New groups go on top.
- **Id and display name:** a shader's id is its folder name and never changes after it's made: scenes, looks and every show's decks link to it. Rename only writes `labels` in `library.json` (`renameEffect`; show names through `displayName` / `effectLabel`, never a raw id), so it works mid-show and can't break a link in any show. Names are unique across the catalog, because an agent resolves "change the burning flame" against them; `engine_tools.py::_effect_labels` reads the same file (pinned by `test.py effect_labels`). Rejected: renaming the folder and rewriting what links to it, because decks and looks live per show, so other shows broke and the set of writers kept growing. New ids stay readable rather than random, so `upsert_effect` guards them: creating refuses an id or display name already taken (ignoring case and punctuation: `_name_clash`, `test.py effect_labels`), and changing one takes `update=True`. Without that an agent's generic `fire` silently overwrites the shared shader in every show. Not guarded: reusing a deleted id wakes other shows' "shader gone" slots. The engine's `effect.rename` RPC and the shell's `effect_rename` command remain, with no UI caller.
- **Delete acts on the folder** (`effect.remove`, render-engine.md §2.3 RPC table). It refuses while the **live** leg or a design layer uses the effect (toast names the layers). Its slots in other shows read "shader gone".
- **Thumbnails:** `effects/<name>/preview.jpg` (same file the global effects library ships), read as data URLs by `effect_thumbs`. "Update thumbnail" = `effect.thumbnail` on the selected layer if it shows that effect, else the first design layer that does. `useAutoThumbs()` (mounted in Design) captures one automatically 1.5 s after a design layer first shows a thumbnail-less project effect — i.e. at the defaults `switchEffect` sets, or the agent's params — once per effect per session.

## Map picker: a dial that picks a conditioning map (2026-11-04)

A dial with `ui.picks: "map"` (the `map` dial of every effect's surface-map trio, [effects-library.md](effects-library.md)) renders in the inspector as a picker, not a fader (`LayerParams.tsx::MapRow`). Its value is a catalog index into `library/conditioning_maps.json`.

- **Closed:** ‹ [thumbnail + short name ▾] ›. ‹ › and the arrow keys (while the control or the open list has focus) step through the maps the show has, in catalog order, wrapping; the keys stop propagation so ↑↓ don't select layers. **No mouse wheel**, like the faders (the wheel scrolls the panel). The list stays open on a click, so clicking down it auditions each map; Esc / outside click closes it. Writes go through `useSteppedDial`, shared with `OptionRow`: Design writes the scene, Live pins.
- **Data** (`state/conditioningMaps.ts`): the catalog is **compiled in** (imported JSON, as the engine `include_str!`s it), so app and engine agree on every index; short labels live in its `LABELS` table (a new catalog id shows its prettified id until one is added); a show's own slots (`growth_show_<n>`, `source: "show"`) take the show's name for them from maps.json `labels` (`mapLabel`), and empty slots never appear in the footer's "not in this show"; `what` is the tooltip. Which maps the show has: `<project.dir>/conditioning/maps.json`, fetched through `hub.ts::mediaUrl` (asset protocol in the shell, the devport's `/file` in a browser seat). Thumbnails: each `<id>.png` shrunk once to a 128 px data URL, cached per show.
- **Missing:** a held map the show lacks (the default `surface_mask` on a show built before it existed, depth maps without depth) still shows, struck through and marked "missing"; the list's footer names the catalog maps the show doesn't have. maps.json unreadable (403, no shell): the whole catalog is offered, thumbnails that fail stay blank.
- **Refresh:** on a show or pack change, and maps.json is re-read each time the list opens (the hub rewrites it when a depth map lands). Trap: PNGs remade in place with an identical maps.json keep their old thumbnails until the pack reloads; there is no file watcher on purpose.
- **Dimmed** (`Dials`): `map` and `map_mode` at half opacity while `map_amount` is 0 and not modulated (they do nothing then); still playable.
- `vite.config.ts` `server.fs.allow` lists `../library/conditioning_maps.json`, or the dev server refuses the import from outside the package root (a build doesn't care).

## Projects + engine restart (gig A1)

A **project** is a folder with a `scene.json` under the projects root
(`WZRD_PROJECTS_ROOT`, else `projects_root` in settings, else
`<repo>/projects` — the MCP's default). The engine's scene dir is fixed at
boot, so **opening a project re-roots the in-process engine** (shutdown +
boot on the same windows, ~150–250 ms; host side in
[render-engine.md](render-engine.md) §1b "Re-rooting"). Each project brings
its own pack, effects, looks, `alignment.json` and `session.json`
(masters, knobs) back. "Restart engine" is the same move on the current
scene — the crash recovery.

- Shell: `src-tauri/src/projects.rs` (`projects_list`, `project_current`,
  `project_open`, `engine_restart`). A failed open re-opens the previous
  project and returns the error; a failed boot leaves the shell up with
  the reason (`engine_status.last_error`) instead of dying.
- **Per-machine `settings.json`** in the Tauri app config dir
  (`~/Library/Application Support/build.gigabrain.wzrd/`): `recent`
  (scene paths + `opened_ms`), optional `projects_root`; unknown keys are
  preserved (MIDI's machine default lands here later). With no
  `WZRD_SCENE` / `--scene` the app boots the most recent project — a
  Finder launch works.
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
  project), `packs/`, `looks/` and the design draft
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
  at every deck slot, every `"clip"` in the design scene the UI passes and
  in `looks/*.json`; per missing file: same render id (same extension) in
  `library.db` → same fingerprint → a walk of the library roots + the
  projects root (stat everything, fingerprint only size matches) → for a
  file the library never saw (no id/fp), its file name. It rewrites
  `decks.json` (under the decks write lock) and the looks itself; the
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

The UI refreshes at 30 Hz: native preview and telemetry batches
(`UI_REFRESH_HZ` in `engine.rs`);
CSS animations stay at display rate. Why and what it saves:
[render-engine.md](render-engine.md) §2.5.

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
  back); use **Window** for single-screen testing.
- **Persistence:** the target is never saved — output is off at every
  launch. Per machine (`settings.json` → `output`): last display **by
  name** (indices shuffle on replug; duplicates get ` (2)`), `hide_cursor`,
  `keep_awake` (an `NSActivityIdleDisplaySleepDisabled` assertion held only
  while live). **Flips + fit + edge fade** live in the project's `alignment.json`
  (render-engine.md §2.8 — they describe the install) and are written via
  `state/alignment.ts::setOutputTransform`, not by `output.rs`.
- A watcher thread re-lists displays every 2 s; a vanished target display
  turns the output **off** (never onto the operator's screen) and the pill
  goes red with `lost`. A display not in its native mode (CoreGraphics
  `kDisplayModeNativeFlag`) gets an amber dot and a "set it to native"
  note.
- Closing the output window (window mode) = output off, not quit.
- Scripted launches: `WZRD_OUTPUT=window` or `display:<idx>`
  (`WZRD_DISPLAY=<idx>` still works) turn it on at boot — AFK fps gates
  need this, a hidden window measures offscreen frames.

## Clip decks (studio plan D1, 2026-10-15; was the gig's clip grid)

**Clip fade master:** the Masters panel's **Clip** fader + mode dropdown set how a
row changes what it plays, clip or shader clip (engine side: `render-engine.md` §2.4).
It is engine-wide like TAKE's FADE and shares its scale (`ui/fadeTime.ts`). The
fader is `ui/MasterFader.tsx`, a vertical `Fader` with an optional dropdown under
it; pass `reserveMode` to the others in that bank so the tracks line up.
The **Wall** fader beside it is the Wall correction master (0–100 %, engine-wide,
saved in the show's `session.json`; `actions.ts::setWallCorrection`): what it does is
[wall-model.md](wall-model.md) "The inverse".

Resolume's clip stacks, per show, in `<project>/decks.json` (contract L6:
`{"schema":1,"active":name,"decks":[{"name","rows":{target|"_unassigned":
[{path,id,fp,settings?,source?}|null…]}}]}`, a target = `<region id>` | `group:<id>`). Slots reference **library files in place by
absolute path** (+ render id + fingerprint for Relink) — a clip from
another show's folder plays without a copy. One deck is shown at a time;
**switching decks never changes what plays**. A slot can also hold a **generator** (`{path:"generator:<id>",generator:<effect>,params}`): any effect with no clip-needing `image` input, added from a row's ✦ and played like a clip. Its `path` is an identity, not a file (`decks.rs::is_generator` exempts it from missing/relink); while it plays, its layer is `gen_<id>`, which is how the grid knows which slot is on and why knob overrides stay with the slot; the layer's params mirror back into the slot. **On a row with a clip effect it plays as that layer's stage instead** (same id, `render-engine.md` §2.1), so an effect keeps working across clips and generators: `playGeneratorOn` finds the reader, skipping `videoClip` and effects that read the surface by themselves, and with none the generator stays a layer of its own at no offscreen cost. A clip replaces the stage on the same effect, ■ leaves the effect dark. Adding a clip effect to a playing generator wraps it in a new `fx_<row>` layer and removing the last effect gives it back (`switchLayerEffect` / `fxChain.ts`, which return the layer to select). The FX stack shows each stage as its own card. A stage is never the selected layer; `mutateLayer` and `writeModParam` find its params through `findLayerOrStage`, so an edit that assumes every id is in `scene.layers` silently misses a stage's dials. The library's generators live on the Generators tab ("FX stack and effect picker" above), so removing a slot loses only its dials. The tile has a violet border and ✦ so it reads as a shader; the ModEditor's Clip section binds `clip.energy` to a row. `ClipGrid.tsx` (the Clips tab of both show rooms) + `state/decks.ts` + shell
`src-tauri/src/decks.rs`.

- **Full frame row first** (`CANVAS_TARGET = '_canvas'`, `state/scene.ts`): plays through the engine's `{ canvas: true }` selector, the whole frame with no region mask (render-engine.md, `canvas` selector), for calibration. A static header like Unassigned. Show setup's **Make an alignment clip** checkbox (Surface step, on by default; `components/setup/AlignmentOptions.tsx`, with a checkbox + thumbnail per map from the hub's catalogue: each thumbnail is that map simulated on this show's wall (`/api/surface/alignment/previews`, cached per crop), click = full-screen Lightbox (`bigName`, ← →) whose top bar carries the same checkbox; the pick saved per machine in `useSetup.alignment`, localStorage `wzrd.setup.alignmentClip`, at least one map) makes "Lock in this crop" call `decks.ts::startAlignmentClip`: the hub's `/api/surface/alignment` starts the `alignment_clip` job, and the shell's `deck_place {dir, row, slot, replaceSuffix}` (`decks.rs::place_in`, any show's folder, not just the open one; deck "Main", else the active one) puts its slot first on that row, dropping the previous `*_alignment.mov`. The slot reads "converting" from the job feed (`useConversions` counts `alignment_clip` jobs).
- **Rows = targets: the pack's groups (`group:<id>`), then regions, then
  Unassigned; each row is a radio group** (one clip per target on DESIGN).
  Rows are independent: a group's clip and a member region's own clip play
  at once and add up (stopping the whole group because one window got a
  clip would leave the others dark). Leading ■ = NONE/STOP. Click a slot =
  `state/clips.ts::playSlot(slot, target)`, clip or generator alike (a clip sets `params.image.clip` on
  the target's first `image`-input layer, else appends `clip_<target>`
  with `videoClip`, via `commitSceneMutation`; on a group the layer is
  exactly that group + `merge: true`); click the playing one or ■
  = `stopSlot` (a `videoClip` layer is removed, any other effect just
  loses `image`). TAKE as usual. DESIGN = design-colour ring, LIVE = red
  top bar (`clipsByTarget` over both legs, always absolute paths, so it compares
  directly to a slot's `path`). **Whatever a row's layers play shows on that row,
  however a group's members light** ("each" and "random" count: an invisible clip
  made pixels no tile explained, with ■ saying NONE). A clicked tile replaces what
  the row plays and keeps its "each"; what the row plays with no tile in this deck
  (its layer moved here, the deck tab changed, or its slot was ✕-removed while live) gets a dashed `OffDeckTile` after
  the slots, so slot columns hold still; click stops it on DESIGN, or, when only the wall plays it,
  puts it back on the deck (`decks.ts::restoreToDeck`: a generator keeps its path, shader + dials
  from the live layer). Neither touches LIVE: only TAKE does, so ✕ on a live tile says so (tooltip + toast). **Every scene edit a slot makes is `stopOn` / `playOn` in
  `clips.ts`**, one commit per act; don't write `image.clip` from anywhere else.
- **Deck tabs:** create (+), rename (double-click), reorder (drag),
  delete (✕ then "delete?" within 2.5 s; Design only; a show keeps ≥ 1).
- **Filling:** Studio "+ Deck" button / `D` key (the selection, each into
  its render's target row if this pack has it, else Unassigned; a video the engine can't play
  goes through the Finder-drop import below). Agents append into any deck,
  by default their own `agent_<topic>` tab (`add_to_deck`, [mcp-server.md](mcp-server.md)
  "Agent shelves"); they never remove, reorder, switch the shown tab or play. Their
  slots carry **`new: true`**: an amber dot on the tile, "· N" on the deck tab
  (`ClipGrid.tsx::NewCount`), cleared by the first click that plays it, cue or fire
  (`decks.ts::markSeen`, also from a Generators card). Nothing auto-plays deck clips
  today; a future row auto-pilot must skip NEW tiles. **"More like this ×N"** in a
  clip's settings panel re-runs its render (`state/moreLike.ts`, shared with Studio's
  record footer; a paid one shows the estimate and needs a second click) and files
  the jobs into this deck and row through `add_to_deck`'s job ids. The selected
  tiles + last clicked tile (`useDecks.cursor`) are mirrored to the hub for agents
  ("this one"). There is no INCOMING strip any more (renders belong in Studio; the
  shell's `library_incoming` command is unused). Drag a
  slot to another row / slot to re-file (all deck drags — slot,
  deck tab — are pointer drags, `ui/media/pathDrag.ts`). A slot playing on DESIGN
  plays on the row it lands on and stops on the old one, in one scene write; to
  Unassigned it just stops; an idle slot stays idle; the wall follows at TAKE (in Live the
  move is on the wall at once). **This
  lives in `decks.ts::editDecks` (`followRefiled`, a before/after diff of the deck on
  show), not in the drag**, so every edit that changes a slot's row gets it, a Finder
  re-drop included. ✕ on hover removes it (the file
  stays) and stops it on DESIGN if it was playing there (`removeSlot` → `stopSlot`, draft
  only even in Live).
- **Selection + clipboard, Finder-style** (`decks.ts`, "selection + clipboard"):
  ⇧/⌘-click toggles a tile into the selection **without playing it** (a plain click
  still plays and selects just that one); ⌘A, ⌘C, ⌘X, ⌘V, ⌘⌫ and Esc act on it;
  dragging a selected tile moves the whole selection (`moveSlots`). The ⌘-keys
  only fire while the last press landed in `[data-deck-grid]` (`trackGridFocus`),
  so ⌘A / ⌘C elsewhere keep their usual meaning. The clipboard is in-app (slots,
  not files) and survives a deck switch: that is how clips get copied between
  decks. A path sits in a deck once, so pasting a clip the deck already holds is
  skipped with a toast (cut + paste moves it); a copied generator gets a fresh
  `generator:<id>` (sharing the path would link both slots' dials through
  `mirrorGenerators`), a cut one keeps its own. ✕, ⌘X and ⌘⌫ all go through
  `removeSlots`, whose toast Undo puts the slots back in their columns (deck only:
  a clip it stopped stays stopped until ⌘Z). Decks are still outside `history.ts`.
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
  `settings` are the clip's own `image` param (fit, frame, speed, loop, trim,
  trigger, transform; §2.1 of [render-engine.md](render-engine.md)) plus `gain`.
  `clips.ts::playSlot` writes them when the clip is triggered, so a row's clips
  never inherit each other's settings; `updateClipSettings` also applies them to
  a clip playing on DESIGN (it never restarts: the stream carries over) and
  trails the file write by 250 ms for slider drags. A slot with no settings is a
  render made for its surface: engine defaults, which line up with the wall.
  Footage that isn't gets `DROP_DEFAULTS` (fill the target's tight rectangle,
  restart on trigger), and keeps fitting when moved, because `bounds` is per
  target. **Level** sets the layer's gain only once touched, so a dial tuned on
  the layer survives the next trigger. "Loop in N bars" computes a rate at the
  current BPM; it doesn't follow later tempo changes.
- **Smooth** (same panel, hidden unless `GET /api/clips/smooth` says available):
  `decks.ts::smoothClip` runs the job, then `swapSlots` re-points every slot of the
  show and the DESIGN layer at `<stem>_smooth<N>x.mov`, settings kept, with
  `slot.original` for Off. Same duration, so a rate and trim carry over. Two seats
  editing at once race on the scene: a seat mid-edit can write the old path back.
- **One writer, several seats.** Only the app writes it, the whole doc with
  a compare-and-swap on the file's mtime (`decks_write {doc, baseMtimeMs}` →
  `"changed"` if another seat — webview, browser seat — wrote in between →
  re-read, re-apply the op, retry once). While a grid is mounted the file
  is re-read every 2 s (refcounted `useDecksLivePoll`), so another seat's
  edit shows up without a reload. `decks_read` also returns `missing` (slot
  paths not on disk) → amber dashed "⚠ missing" tile.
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
  new slots), `library_items {paths}` (thumbs/labels for slots),
  `library_incoming {project, limit}` (unused since the strip went); all have devport twins.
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
  `PATH`) `run --directory <repo> --extra mcp --extra engine --extra
  islands python -m wzrd_mcp`, own process group, output appended to
  `.wzrd/hub.log`, a reaper thread so no zombie. The hub **outlives the
  app** and exits itself after 1 h idle; the monitor re-checks every 3 s
  and emits `hub:status`, but never respawns on its own — "Start hub" /
  "Restart hub" (SIGTERM the pid, wait ≤ 30 s for it and the port —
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
  shell's `library_roots` flags the latter) — "+ Add folder…" = a new root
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
  with a × to clear (`Clearable`) (those two rows use a `<div>` group, not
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
  render: the lane drains down to the limit. Hidden on a hub that sends no `max_slots`. `/api/estimate` (debounced) shows ≈ cost vs today's spend;
  over the cap → confirm → `allow_over_cap`. Go = `POST /api/render`
  (`wait=false` jobs, `by: app`), landing in the open folder — the hub
  pins it at submit. Job tiles carry ✕ = `/api/jobs/cancel`.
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
  folder's "Make playable (n)" for every video without a playable sibling)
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
  "Make playable". Unmount sends `preview.file null`.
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
  `N` notes (⌘Enter), `D` add to the open show's active deck, `U` upscale the
  selected TextureFlow drafts (`state/drafts.ts::upscaleDrafts`), `M` move (folders the tree knows, or a typed
  absolute path), `⌫` delete media — **soft** (show-setup G6: the hub
  moves the files to a trash for 30 min; the toast carries **Undo**, the
  grid's Trash button restores later; records kept — S7; a
  multi-selection needs a second ⌫ within 2 s), Esc deselects. Keys act on the selection,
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
  Undo stays clickable over a dialog). Studio's `KeyPrompt` is `z-50`.
- **Toasts can carry one action** (`store.toast(text, tone, {action:
  {label, run}, ms})`, 10 s by default with an action) — rendered by
  `TopBar.tsx::Toasts`.
- Everything is portalled to `<body>`, a sibling of the page — never an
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
| Show | `ShowStep.tsx` | pick a show (`existing_projects`) or name + canvas → `runTool('set_project', {name, canvas})`; a legacy show without a canvas can lock one; pinned-asset thumbs + the folder map (`info.layout`) |
| Photos | `PhotosStep.tsx` | slots **Lit** / **Ambient**, either alone is enough (a single daylight photo goes in Ambient and gets a crop rectangle in Surface): Finder drop (`useFileDrop`; drops go to the targeted slot, two files = lit + ambient), Choose file…, Newest from Downloads (`import_photos` without paths, count 1), or the `captures/` gallery → `import_photos {conform: false}` + `pinAsset(photo_lit \| photo_ambient)`. **Project white** = `setTestPattern('white')` on the open show's output (hint + display buttons while OUTPUT is off); turned off when the step unmounts (leave the step / close the wizard) |
| Surface | `SurfaceStep.tsx`, `QuadEditor.tsx` | the photo (`photo_lit`, else `photo_ambient`) in one of two framings: **Find the projector's light** = a free 4-corner quad over the detected throw (18 px grab radius, ⇧ = ¼ speed, a 4× loupe while dragging, arrow keys nudge a clicked corner; corners sent only when moved by hand; **Snap to the light** sends the quad on screen to `snap_to_light` and moves the handles onto the light's edges before any run; `FoundNote` under the photo shows the finder's confidence + warnings from a snap or an auto run, cleared by a hand drag; `QuadEditor` clamps drags to the photo and hides a handle the light put off it), or **Crop a rectangle** (`lockAspect`) = a straight rectangle locked to the canvas shape, so nothing stretches — the only framing when just Ambient is pinned, and what a failed detection offers. A crop can be **levelled**: the **Tilt** slider (±10°, ± buttons step 0.05°) turns the photo under the rectangle (CSS rotate + zoom to the largest corner-free view, loupe follows), a 12×12 grid shows level, **Auto-level** pre-fills it from `estimate_tilt` with a note on how sure it is. The rectangle's corners stay in that levelled view (`draft.corners` + `draft.tilt`); `viewToPhoto` turns them into the turned quad sent as manual `corners`. Crop has three shapes (`draft.cropShape`): **Rectangle** (default), **Keystone** (the same rectangle pinched into a trapezoid by `draft.keystone` = [top vs bottom, right vs left], ±25 %, via `applyKeystone`: you move/resize the rectangle, the pinched quad is drawn, keyed and sent; for verticals that lean in on a tall building) and **Free corners** (four free corners, no tilt, stretched to the canvas; switching to it bakes the tilt + keystone into the corners, switching back fits a fresh rectangle). The 4× loupe shows on every drag: a corner, or the grabbed point of a moved rectangle. The shade outside the crop overshoots the box inside the clipped photo layer (stopping at the edge left a bright anti-aliased sliver), and the box's frame is a `ring`, not a `border`, so the photo and the SVG overlay share one coordinate box. Both call `rectifySurface`. **The run on screen is the run in use:** a fresh run pins `surface_lit` + `surface` (+ `surface_ambient`, unpinned if the run has none) and clears Segmentation's picked input. The later steps read the pins, so without this a re-run silently fed them the previous crop; **Lock in this crop** re-pins the run if anything moved those pins, then moves on. The result shows **Lit** + **Darkened** (+ Ambient) tiles, named once by a corner tag (`MediaTile showName={false}`, no pin chips); double-click opens them full-screen (Lightbox `bigName`, no compare blend — the 50 % blend over the lit crop hid every darken change), ← → flips between them. No trials gallery: **Lock in this crop** calls `tidySetup(project, 'surface')` (hub `tidy_setup`), which trashes every run in `surfaces/` but the pinned one (and any file a deck slot uses, e.g. the alignment clip), so agents find one surface, not sixty. **Make these the default** saves the six sliders as this machine's Surface default (`saveSurfaceDefaults`, webview `localStorage` key `wzrd.setup.surfaceDefaults`, held in `useSetup.surfaceDefaults`): a show with no draft starts from it, and Defaults + slider double-click reset to it; **Factory reset** forgets it (back to `SURFACE_FACTORY` = the tool's own). **Lock in this crop** also starts the show's depth map in the background (`startDepth` → `api/project.ts::startDepthMap` → hub `/api/surface/depth`, mcp-server.md "Depth map"); it is pinned as the `depth` asset when it lands, and a machine that can't run the model gets an info toast. |
| Segmentation | `SegmentationStep.tsx` | input `AssetPicker` (default `surface_lit`); `useStaleSegmentation` (`common.tsx`) warns here and in Regions when the pinned map's record shows it was rendered from another crop, because its regions won't line up; prompt = a fork of `listPrompts('segmentation', project)` (show scope first, then WZRD), `{n_regions}` from the stepper via `fillPrompt`, Save to project / Save to WZRD (`NamePrompt` → `savePrompt`), Reset; count 1–8, 1K/2K, thinking minimal/medium; estimate + spend-cap confirm exactly like the Render panel (both run `studio/SpendLine.tsx::useCappedRender`, which drops an estimate answered for older args); **Generate** → `startRender('nano_banana', {…, aspect_ratio: 'auto', dest: <show>/segmentation}, count)`; a `MediaGallery` of that folder shows the job tiles; click chooses a map (`SegDraft.picked`), **Lock in this map** pins `segmentation` and, if the map changed, drops the old region extract, then `tidySetup(project, 'segmentation')` trashes the other maps in `segmentation/` |
| Regions | `RegionsStep.tsx`, `RegionCard.tsx` (a card + its fixes, the region colours and the swatch/menu row the map's piece menu shares) | A show with a pack opens on it: `load_pack_regions` gives its regions, ids and labels as a run, so the cards below work the same and **↶ Back to saved** re-runs it (two clicks). `draft.origin` is what that pack holds: screen = origin means the footer says **No changes to build**, because a rebuild would only add a duplicate pack folder (identity by object: undo gives back the same `result`). A newly pinned map still opens on the saved regions, with Extract again lit (`draft.newMap`). Otherwise: `segmentation` + `surface` pickers, the `extract_color_regions` sliders → `runTool` → the map (`RegionMap.tsx`: the lit surface under the region colours, a **Colours ↔ Photo** slider; hover a card to single one out) + a card per region (shape swatch, area %, **id** slug-unique, label) → per card **Merge into ▾** (hovering a target singles it out on the overview), **Fill holes** (a popover: **Seal gaps** + **Largest hole** dials, a live `preview_fill_holes` picture of what they add, then Fill), **Split**, **+ Pieces**, **✕**, a **+ New region** tile after the cards, plus **↶ Undo** (also ⌘Z: its own listener, since the app's ⌘Z stands down under a modal; not in text fields). **Pieces** = each disconnected blob of a region, plus grey colour on the map in no region (`region_pieces` sends a deflated label image, so hover and hit tests are local; pixels are read only from it, never from media URLs, which are another origin and taint the canvas; small pieces within 8 px of the cursor win over the big one under it). Click a piece → a menu of every region + **New region**; **+ Pieces** / **+ New region** = pick mode: clicks collect pieces, Enter/Add applies them as one `assign`, Esc cancels. **Brush** (the map's Click pieces | Brush toggle): a palette of the region colours plus **+** (new region), round dabs on a full-mask-size offscreen canvas in the target's colour, `[ ]` size; Enter/Apply sends the strokes as one `paint` (white-on-black PNG), Esc clears; after painting a new region the brush follows it. **Zoom**: ⌘/ctrl-wheel or pinch around the cursor, plain wheel pans once zoomed (unzoomed it scrolls the page), space- or middle-drag pans, **Reset view**; a CSS transform on the canvas box, so hit tests (which read the transformed rect) need no change, but anything positioned inside the box must divide screen offsets by the zoom (the piece menu's anchor does). The display canvas stays capped at 1400 px, so deep zoom looks soft; masks are exact. Ids and labels follow each region's `was` (each `runTool('edit_regions', …)`; undo goes back to a snapshot in the draft and calls `restore`; **Extract again** asks a second click once there are edits) → **Build & open** = `runTool('build_pack', {masks, mask_ids, surface_image, surface_lit_image, source_capture: photo_lit, tags: {regions: {id: {label}}}, pack_name})`; then, when the scene took the pack (no `note`), `tidy_setup {step: 'regions', regions_dir, ids, labels}` rewrites the built run as `regions/<pack>/` (current regions only, renumbered, ids + labels in its `islands.json`) and trashes every other run and every pack the scene no longer uses; the draft's `result` + `origin` move to it and the undo stack is cleared (its files are gone); then `openProject` and the wizard closes. **Build only** keeps the open show on the wall (G1's promise for preparing another show mid-gig); then, or when the scene couldn't take the pack (`note`, shown at the top; opening would show the old pack), the footer button is **Open show** (two clicks) until a region, id, label or pack name changes |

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
- **Right-click (`ui/AppContextMenu.tsx`).** WebKit's own menu never opens
  outside text fields and selected text, because its image items (Open in New
  Window, Download) do nothing in a webview. Tag an element
  `data-folder-path` / `data-media-path` to give it the folder / file menu;
  those go through `library_open`, which refuses paths outside the library's
  allowed dirs. A component with its own menu calls `preventDefault` in
  `onContextMenu` and wins.
- **Layer mixer = reserved overrides.** Opacity / mute / solo are §5.5
  overrides under `@opacity` / `@mute` / `@solo` on the layer (engine
  folds them into the per-pass `layer.opacity`, render-engine.md §2.5). So
  they're per leg, zero-rebuild, persisted in `session.json`, copied by
  TAKE/PULL. The store mirrors both legs' override tables
  (`store.overrides`, hydrated from `param.list`, patched optimistically by
  `actions.pin`). Solo click is exclusive, ⇧-click additive. **`@wall`**
  (0–1, default 0 = off: `setWall`, the slim stone-grey `WallFader` stacked
  under the opacity fader in `LayerStack` and `FeedPieces`) confines the
  layer's light to where the wall returns it; 0 clears the pin, so
  `overridesKey` treats it as neutral like `@opacity` 1.
- **Clear memory (`↺`).** A layer whose effect keeps a memory (`fn update`: trails, echo,
  ink; the catalog's `memory: true` from `effect.describe`) gets a `↺` on its `LayerStack`
  row, left of M/S so those stay aligned with other rows. It wipes the layer's memory so
  the piece regrows from empty, on the room's leg (`controlLeg()`: Live clears the wall,
  Design the draft), through `actions.ts::clearLayerMemory` → `layer.clearMemory`
  (render-engine.md §2.3). A runtime act like a clip pause: no scene write, no undo entry.
  Its Design use: preview how a piece grows from empty, which is what a TAKE shows for a
  layer the wall doesn't play yet. Inline shaders (not in the catalog) and feed rows
  (`FeedPieces`) don't get it.
- **Pins vs scene values.** In Live, dragging a scalar *pins* it on the
  control leg (amber `PINNED`, tick at the scene value, double-click
  releases). In Design the same fader writes scene.json (a pin that came over from the wall shows amber there; moving the dial replaces it).
  `bakeDesignPins` (⌘S, and every Save look) writes design pins into the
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
  `DEFAULT_MOD_SHAPE = 'pingpong'` at 4 bars / 8 s (the engine default
  without `shape` stays `saw`, for old scenes). UI: the row's `ModChip`
  opens `ModEditor.tsx`: a 4 s scope of the dial's value, source grid, 6 shape glyphs, cycle (`TEMPO_RATES` / `FREE_RATES`), onset
  decay, ⇄ invert (swaps the range ends), remove. `RangeFader` edits
  rest→peak (gradient dim→bright) with the live value riding inside.
  The scope is a canvas loop (30 fps) that exists only while the popover is open on a driven dial and reuses the row's `drivers` demand.
  **Both rooms edit it** (`actions.ts::writeModParam`). Design: a scene edit.
  Live: `live.setParam` swaps the driver on the wall with no rebuild, and the
  value also goes on the draft when that layer runs the same effect, so the next
  TAKE keeps it and the draft doesn't read as changed (the same reasoning as `pin`).
- **Layer delete** (`actions.ts::deleteLayer` / `deleteLayerOnHands`):
  × on the Layers tab's rows, the inspector header, and Delete/⌫. In Live it deletes nothing and moves you to the Design room (a
  structural edit). ⌘Z brings it back like any draft edit (below).
- **Draft undo** (`state/history.ts`, `components/HistoryButton.tsx`): ⌘Z / ⇧⌘Z
  in Design and Live, the ↶ Undo + `▾ n` history popover in Design's stage
  header (click a row = jump there). An entry holds a **scene** snapshot (text
  before + after), **Design pins** (each touched `layer/param`'s old + new value,
  dials and the mixer's `@opacity`/`@mute`/`@solo`), or both. Scene: `sceneCommit`
  reports every commit (`observeCommits`), so **a draft write that bypasses
  `sceneCommit` isn't undoable** — the two that do (PULL's `resyncDesign`, the
  reverse-sync of non-`ui` `changes` in `state/telemetry.ts`) call `recordSceneChange`
  themselves; an agent's edit is an `Agent:` entry, a watcher reload an
  `On disk:` one. Pins: `actions.ts::pin` calls `recordPin` for `leg === 'design'`
  only (the wall's pins and the live → design copy aren't recorded); undo writes
  back only the keys the entry touched, through `setPinWriter`. Merging:
  everything recorded in one task joins one entry (an option pick that clears a
  pin + edits the scene, exclusive solo, a look recall); a drag on the same dial
  merges while moves keep coming within 1 s (scene: 1.2 s, same diff key).
  Labels come from a diff. 40 entries, cleared on re-root (`resetActionState`),
  baseline set at hydrate. Undo never touches the wall; groups/labels, decks and
  alignment aren't in it. **Trap:** two UI clients on one engine (the Tauri
  window + the browser at `:1420`) each see the other's persists as `On disk:`
  reloads and fight over the draft — test undo in one client at a time.
- **Selection** (Design): clicking a region selects it + the first layer
  lighting it; clicking it again steps through its layers, then
  deselects; clicking the selected layer chip again, an empty map spot, the
  margin round the canvas or Esc (`actions.ts::clearSelection`) clears
  both. Live always re-selects a layer, so Esc only
  deselects in Design.
- **Design's target list** (`TargetHeader.tsx`, passed to `ClipGrid` as
  `header`/`after`; Live passes plain labels of the same width): the Layers and
  Regions panels merged into the deck's row labels, because they listed the same
  targets. A row's chips are its layers. A layer sits on its target's row however
  its members light ("each" / "random" group layers are tagged); layers with no row (`all`, a target the
  pack lost) get an extra row only while they exist. Row clicks step through that
  row's own chips, while map clicks step through every layer covering the region
  (a region's row must not wander off to its group). A clip click only plays or
  stops, because stopping a plain clip deletes its layer: selecting lives on the
  label. A double-click creates nothing (it used to, and clicking twice steps
  through a row's layers, so layers appeared by accident).
- **Clips and Layers are one model seen two ways.** Clips lists targets, Layers
  lists layers, so a group with two layers is one row there and two here. Both use
  the row order (`scene.ts::layersInRowOrder`, display only since light adds up, and
  the ↑↓ keys follow it) and one description (`layerTitle` + `layerHow` +
  `effectLabel`): a layer is named by where it lights. Never show its id: `clip_region_1`
  outlives its clip and its plain `videoClip`, because stopping an author's effect keeps the layer.
  Regions sit under a "Regions" heading and a selected group only tints its members:
  flat rows under a group otherwise read as nested in it.
- **Multiple layers on one target only add light; they can't process each other.**
  "Clip → kaleido → strobe" is a chain, not more layers: `docs/TODO/render-engine-roadmap.md` §5.15.
- **A clip effect with no clip is dark without an error**, so Layers says "no clip,
  dark" and such a layer doesn't count as "lit by" on its member rows. A new layer on
  a group row starts as one (its clips can't play otherwise), and `clips.ts::playSlot`
  turns a clipless "each" clip effect on that group into as one rather than adding a
  second layer beside it.
- **Groups** (`TargetHeader.tsx`): ⇧-click regions (map or deck row) to build a
  set, then "Group N regions…" names one: it floats on the map and fills the
  inspector, because a toolbar button in the map's corner went unnoticed. With a
  group row selected, ⇧-click toggles membership. Naming a set an existing group
  already has selects that group instead (`createGroup`). Written through
  `identity.setGroups` to `identity.json`, like region names. Rename and
  delete refuse while LIVE names the group; delete also refuses while a design
  layer does, with a toast action that deletes those layers + the group, and an
  Undo that restores the group before its layers (the engine refuses a layer
  naming a missing group); rename rewrites design selectors and deck row
  keys, not looks. Inspector **Lights up** = Region | Group | All; **Members** =
  Each separately | As one (`merge: true`, clears `pick`) | One / 4 bars | One
  (a pick mode clears `merge`). A member edit on a group LIVE uses leaves
  the scene JSON unchanged, so it sets `store.groupsPending`, which arms TAKE. Studio's Render panel "Made for" lists groups too; size and
  auto-crops follow the group's box.
- **Edge fade** (`components/EdgeFade.tsx`, `actions.ts::setEdgeFade`): a share of
  the canvas size, not pixels, and on the same scale as the OUTPUT popover's edge
  fade for the whole image (`alignment.json`, `render-engine.md` §2.8). The slider
  in Design's inspector for the selected region or group (hidden for an All
  layer, which has no one target). It belongs to the target, not the layer: saved
  in `identity.json`, and it reaches the wall at once on both legs, so TAKE has
  nothing to arm. A drag sends latest-wins writes. Group rename and delete's Undo
  carry the group's fade over by hand. Engine rules: `render-engine.md` §2.2.
- **Old scenes** are normalised at the one parse point
  (`state/scene.ts::parseScene`: `bindings` → `layers`, selector `id`/`tag` →
  `region`/`group`), so `designDiffers` and every mutation only see new keys.
- **Region rename** (`actions.ts::renameRegion`, the ✎ on Design's region
  rows): writes the label through
  `identity.setGroups` to the pack's `identity.json`, not `sceneCommit` — a
  name is pack identity, not scene content, and the id everything points at
  never changes. A rebuilt pack is a new folder, so it starts without those
  names. `ui`-actor changes aren't re-pulled (`App.tsx`), so the caller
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
- **TAKE arming** compares design vs live scene JSON (`designDiffers`,
  key-sorted, ignoring `transport` because TAP moves both legs live) **and**
  the two legs' override tables in the store (mixer `@mute`/`@opacity`/
  `@solo` + pins; neutral entries ignored) — a design-only mute is a
  pending TAKE. Only overrides the store knows about count: it's patched by
  `actions.pin` and re-read by `hydrateOverrides` (hydrate, take, pull), so
  a `param.set` from an external client (MCP, raw WS) isn't seen until the
  next hydrate.
  Live JSON is re-read after every ramp completes (`deck` channel → idle).
  The check parses and canonicalises both scenes, so only `DeckPanel::TakeButton`
  runs it (Design only), with the scene half memoised apart from the pins
  (`overridesDiffer`): a fader drag changes only the pins. Same rule in
  `LayerStack`: its NEW / EDITED tags are computed per scene, not per render.
- **Looks** are plain scene files in `<scene_dir>/looks/<name>.json` + a
  `.jpg` thumbnail (Tauri commands `looks_list/look_read/look_write/
  look_delete` in `src-tauri/src/rpc.rs`). Click = cue into DESIGN, double
  click / ▶ = cue + TAKE (`recallLook` awaits the design apply first via
  `commitSceneNow`, so GO never fades to the previous design).
- **Auto-pilot** (`state/autopilot.ts`) walks the looks bank every N bars:
  recall 2 beats before the boundary, bar-quantized TAKE lands on the line.
  UI-driven stopgap; it stops when the app closes (the engine playlist in
  the roadmap §5.6 supersedes it).
- **Shared mask assets** (`state/masks.ts`): each region's mask is loaded
  once → tinted overlay, 256-px pick map, silhouette thumbnail (the region
  glyphs in every list) + the pack's `surface.png` for the map's photo mode.
- **The native image lives *under* the page** (the underlay, host side in
  [render-engine.md](render-engine.md) §1b). `<NativeSlot params>`
  (`NativeSlot.tsx`) is a hole: it measures itself and the engine draws
  there, beneath a transparent webview, so anything inside or over it
  (mask overlays, the warp grid, dropdowns, modals) composites on top.
  Three users, differing only in `PreviewParams`: the Live stage
  (`Stage.tsx`, source `live`), the Design stage (`Stage.tsx`, source `design`; the
  `SurfaceMap` canvas only draws region overlays, cleared transparent). The stage
  carries a **surface** slider and a **dark ↔ lit** fader (`ui/SurfaceSlider.tsx`), tuned
  independently per room in localStorage (surface 0.5 / 0, lit 1 / 0; Design keeps
  its old `wzrd.surface.prepare` key), so Live defaults to pure projector output →
  `PreviewParams.surface` + `surface_lit`, the engine's wall model
  (`render-engine.md` §1b): surface = how much wall is simulated, dark ↔ lit = only
  how bright the room is. Design defaults lit because the dark surface is too dim to
  author on. A pack without the
  bright crop says "Dark only" until it's rebuilt. The third user is Align's `WarpCanvas` (the
  program view — the projector's exact output incl. local corrections,
  dimmed 0.55, over the projector rect). The mode is resolved once at boot
  (`api/previewMode.ts`): `underlay`, `window` (`WZRD_PREVIEW=window`, the
  old child window — Live's stage only, Design/Align draw the JPEG) or `none`
  (browser — JPEG everywhere, approximate). Components branch on
  `nativeUnderlay()`. The JPEG `preview` channel is demand-gated like
  every streaming channel (next bullet); never hold it by default — that
  kept the JPEG readback and the design leg running in every room.
- **Telemetry is demand-driven and batched** (`api/telemetryDemand.ts`,
  shell `engine.rs::ChannelDemand` + `telemetry_loop`). Sticky channels
  (`deck`, `masters`, `fps`, `hot_reload`, `changes`, `alignment`, …) and
  `log` always flow. The streaming ones — `preview`, `audio`, `transport`,
  `drivers`, `frame_stats`, `perf` — reach the webview only while a mounted
  component holds `useTelemetryDemand(channel, active)` (or
  `demandChannel` imperatively): Tempo → `transport`, a driven `LayerParams` row → `drivers`, Debug → `frame_stats` +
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
- **Live has no picture of the draft, on purpose.** A sampled JPEG thumbnail was low-res, low-rate and duplicated the Design stage, and it woke the design leg about once a second in the normal show posture. What's queued shows as TAKE's pulse, the look's CUED tag and the clip tile's ring; to see it, press `D`.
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

## Browser bridge (dev harness)

The same Vite build runs in a plain browser: `src/api/transport.ts` picks
Tauri `invoke`/`listen` inside the shell, else `wsBridge.ts` — JSON-RPC to
the engine's WS (`ws://127.0.0.1:9123`, `?ws=` overrides; declares
`hello {actor:"ui"}`) plus, for everything the shell does itself (files,
looks, projects, clips, engine restart, hub + library), the shell's **debug-build-only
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
into Live; the afk-session `room` helper does this), and `POST /cmd/debug_log {msg}` (callable from that script via
`/__shell/cmd/debug_log`) writes `[webview] …` into the app log — the way
to read a value back. After a hot reload `import('/src/state/store.ts')` is a second,
stale store: Vite serves the live one as `store.ts?t=…`, so take that URL from
`performance.getEntriesByType('resource')`. To check a UI state without touching the
operator's draft, `setState` a fixture `sceneJson` in a browser seat: it has its own store
and nothing reaches the engine until a commit. The engine's `preview.snapshot` RPC returns exactly
what the native slot shows; `screencapture -l <windowid>` grabs the real
window (underlay included) even when it is covered.

## Traps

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

D / L rooms · T take · P pull (both Design only) · B blackout · F (hold) flash · Z
freeze · Tab tap · `` ` `` bar line · ↑↓ / 1–9 select layer · M / S mute /
solo · [ ] opacity · ⇧1–9 cue look (⇧⌥ = GO) · ⌘S save design (inside the
Code window: save the open file) · Delete/⌫ delete selected layer · ⌘Z /
⇧⌘Z undo / redo a draft edit or Design dial · Esc deselect (Design) · ⌘0 Studio · ⌘1
Design · ⌘2 Live · ⌘3 Align · ⌘4 Debug · ? help. Studio has its own
single keys (see "Studio + the hub"); none of the above fire there.
**While a modal or lightbox is open nothing here fires** (not even ⌘0–4;
`ui/media/modalState.ts::modalOpen()`, show-setup G11) — digits in a
dialog must not select layers, T must not TAKE.
Faders: press = jump, ⇧-drag = fine, double-click = reset; a dial's descriptor `ui.curve`
tapers its bar (value = min + span · position^curve, `Fader.tsx::taper`, also in `RangeFader`). **No mouse
wheel** — the wheel always scrolls the panel (a future MIDI bridge drives
faders through the same `actions.ts` calls; gaps listed in
[midi-controller.md](../TODO/midi-controller.md)).
