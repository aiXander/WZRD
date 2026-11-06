# Show room redesign: one room, fire/cue clicks, layers as rows, the FX stack

**Status: agreed with Xander (grilled 2026-11-06, plus a workflow review the same
day). Phases 1, 1b (agents file into decks, as `add_to_deck`) and 2 shipped; next is
phase 3.** Binding where it contradicts
[operator-ui.md](../reference/operator-ui.md) / [mcp-server.md](../reference/mcp-server.md)
once each phase ships; until then the references describe the app as it is. Order:
phase 1 now, then 1b (agents file into decks), then 2 → 4 before the ~21 Nov live-video
gig; the 7 Nov chateau show runs today's app plus phase 1.

**The set this is designed for** (Xander): a couple of Claude Code chats beside the app
make clips, generators and shaders through the `wzrd` tools and **drop them straight
into decks** (an existing one or one they create); Xander stays in the WZRD UI the whole
gig, previews the arrivals, deletes the bad ones and fires the good ones, while the
music plays and the wall must never go wrong. He never opens a file browser mid-set.

**Bottom line.** Merge the Design and Live rooms into one **Show** room. A clip tile
gets two click zones, as in Resolume: the top **fires** it on the wall now, the
bottom strip (or ⌥-click) **cues** it in the draft and shows it on the stage. Whatever
you clicked last is what the side panel and the dials work on (the **aim**), with its
leg shown by colour, so the room no longer decides which leg your hands are on. The
deck's rows become **layers** (Resolume's grid) instead of targets, the mixer moves
into the row headers, and a **+** at the end of the rows makes a new layer through a
small popover that lights every region by default. The side panel becomes the aimed
layer's **FX stack**: one collapsible card per effect in its chain, signal order,
dials inside. **Looks go**; **auto-pilot** becomes a per-row setting that auto-plays
that row's clips. Wall dial tweaks are **saved** in the show. The engine's two legs,
TAKE, PULL (renamed CLEAR) and `live.load` stay exactly as they are. **Agents file
their work into decks** through a new tool (D10): arrivals append to their row marked
NEW, never play, never take the aim; the operator walks them with the arrow keys (each
step cues one onto the stage), ⌫ cuts, Enter fires (D11). Agents can read what's on the
wall and what the operator has picked, so "three more like this one" needs no file
path (D12).

## Decisions (grill, 2026-11-06)

| | Decision | Why |
|---|---|---|
| 1 | **Phase order:** phase 1 now; 2 → 3 → 4 before the ~21 Nov gig. **The VJ-toolbox hold is lifted for phase 2** (its T2a bypass + T2c stack UI), only that part | The 21 Nov gig gets the new desk with a dry run first; tomorrow's show keeps its muscle memory |
| 2 | **Rows = layers** (D4) | The "+ all regions" layer needs a row, and P2/P3/P6 all come from a row holding several layers |
| 3 | **One stage that follows the aim** (D3); side-by-side monitors (E3) only if missed | On a projection gig the building is the output monitor |
| 4 | **Bottom ~25 % strip cues, top fires, ⌥-click anywhere cues** (D2) | Resolume muscle memory; ⌥ means the strip is never a precision target |
| 5 | **A new layer lands on the wall, dark** (no effect) (D5) | Harmless in front of the crowd; the first fired clip lights it without a TAKE |
| 6 | **A region set that isn't one region / one group / all becomes an auto-made group** (D5); no region-list selector | No engine change (Xander's pick over the cleaner `identity.json`) |
| 7 | **Agent edits show as cues tagged AGENT; TAKE fires them with yours; TAKE's hover lists every row it will fire** (D4) | One draft leg, no third copy of the scene |
| 8 | **Looks are removed** (strip, recall, cue/GO, `LooksBank`, the shell's `looks_*` commands). Saved look files stay on disk, unread | Xander doesn't use them |
| 9 | **Auto-pilot becomes per row, Resolume-style** (D9): auto-plays the row's clips, the layer's effects kept | What Xander wants auto-pilot for; the looks-walking version goes with looks |
| 10 | **Wall dial tweaks are always saved in the show** (D3), no "keep" button | Xander's pick; a mid-set tweak is a decision, not an experiment |
| 11 | Defaulted: **no per-clip effects** (Resolume's clip FX) for now | The layer chain already carries across clip changes, the VJ-friendly half |
| 12 | **Agents file into decks** with an agent-visible tool (D10; shipped as `add_to_deck`, not a second `file_to_deck`). **Append-only**: removing, reordering, re-filing and deleting decks stay the operator's | During a gig Xander only looks at the WZRD UI. It already works off-MCP: told "drop your new clips as DXV into the 'test' deck", a chat edited `decks.json` directly and the app showed them (2026-11-06). The tool makes that path the easy one: no schema to know, NEW marks, row picked from the render record, conversion handled, the app's compare-and-swap respected. Filing is the agent's delivery, not curation, so it's an exception to "the app gets hands" (rule 4), the way `add_to_deck` (removed 2026-10-26) was not |
| 13 | **Agents can file into any deck and create any new deck** (Xander, 2026-11-07, supersedes the "Agent…"-only rule `add_to_deck` shipped with and the standing Incoming deck). **Default, unless the operator said where: a new deck with an `agent_` prefix** (e.g. `agent_moss`), made at the end of the tabs. Filing stays append-only and never switches the active deck | Xander: a couple of dedicated decks, plus agents make their own; told "put them in Moss", they do |
| 14 | **Mid-set, agents deliver to decks and test off-draft, by convention** (skills), nothing enforced; decision 7 stays as the safety net. `view_media(effect:<id>)` gains a clip input so clip effects can be checked headless too | The draft is the operator's cue space; an agent's test layer would change his PREVIEW and ride his next TAKE |
| 15 | **Phase 1b (agent filing) right after phase 1**, before the FX stack | It is the core loop of the set and needs no room merge; it gets the most rehearsal |
| 16 | Defaulted: **the hub writes `decks.json` itself** with the app's mtime compare-and-swap (as the shell's `deck_place` already does); the app's 2 s re-read shows it | Rejected: a hub queue the app drains and writes. More moving parts against a race a few ms wide at human pace |
| 17 | Defaulted: **filed tiles carry NEW** until first cued or fired; the deck tab counts them; **row auto-pilot skips NEW tiles** | Arrivals visible but never on the wall without a human act |
| 18 | Defaulted: **triage keys**: ←/→ walk the aimed row's tiles and cue each, Enter fires it, ⌫ removes it from the deck (Undo toast; the file stays in the library) | Reviewing a batch of 10 is ~10 key presses with the eyes on the stage, not the grid |
| 19 | Defaulted: **agents can read the wall** (read-only) and **the operator's pick** (aimed layer, cursor tile, selected tiles) | "This one" and "the clip on the wall" without pasting a path; still no agent write to live |
| 20 | Defaulted: **"More like this ×N" on a deck tile** (clip settings panel), filing the results into the same deck and row as NEW | The no-agent path for the most common ask; reuses Studio's record-footer re-run |
| 21 | Defaulted: **the side panel loses its Generators tab**: one picker popover (FX \| Generators) serves "+ Add effect", a source card's Replace and a row's ✦ | One fewer side-panel mode; the side panel is the FX stack only |
| 22 | Defaulted: **a fired tile whose shader fails the probe shows ⚠ + the reason on the tile**; the wall keeps what it had | `live.load` already never compiles; the operator just needs to see why nothing changed |

---

## 1. Why: a set, played with the current app

A walkthrough of a gig on a 12-region façade with three groups, music playing, as the
code stood on 2026-11-06.

| # | What you try to do mid-set | What it takes today | Where in the code |
|---|---|---|---|
| P1 | Try the next clip without the crowd seeing it | ⌘1 (Design), click the tile, look, T. Every switch flips the stage, the side panel, the dials and their meaning. You VJ with one eye on which room you're in | `actions.ts::controlLeg` and `sceneCommit.ts::editsTheWall` both read `route === 'live'` |
| P2 | See which effects run on what's playing | In Live the side panel opens on **Masters** (`wzrd.show.liveSide`), so first click **Effects**. The inspector is the ~60-card picker with the current card ringed; stacked effects (stages) appear only as headings inside the dials panel below it. A row can hold several layers, and a group or `all` layer on another row lights the same region | `Show.tsx` side switch; `LayerInspector.tsx`; `LayerParams.tsx` (stage headings); `clips.ts::clipsByTarget` |
| P3 | Know which layer the dials are on | Clicking a row label or a map region **cycles** through that target's layers, and past the last one it deselects. Live also re-aims on its own (`Show.tsx::displaced`) | `Show.tsx::stepThrough`, `onLiveRegionClick` |
| P4 | Add a layer | Design only: a row's "+" (one target, one region or group), or click a card with a layerless target selected. Its effect is `defaultEffect()`, the alphabetically first user effect, so a new layer lights up with whatever that is. "Everything except the door" means ⇧-clicking regions into a group first. An `all` layer has no deck row, so no clip can play on it | `actions.ts::createLayer`, `defaultEffect`; `TargetHeader.tsx`; `scene.ts::rowOfSelect` (null for `all`) |
| P6 | Fire a clip and ride its opacity | Clips and the layer mixer (opacity, M, S) are two tabs of the bottom panel | `Show.tsx` Clips \| Layers; `LayerStack.tsx` |
| P7 | Change a colour on the wall | Read-only in Live, "edit →" jumps to Design and offers a PULL; then TAKE | `LayerParams.tsx::ColorRow`, `actions.ts::editInDesign` |
| P9 | Get an agent's fresh renders onto the wall | ⌘0 Studio, open the target folder, select, D (+ Deck), ⌘1, then per clip a click, a look, ✕ or T. Or tell a chat to put them in a deck: with no MCP tool for it (`add_to_deck` was removed), it edits `decks.json` itself, which works (the app re-reads it every 2 s) but each chat has to work out the schema, the HAP/DXV conversion and the row. In Design/Live nothing shows that renders are in flight | `studio_tools.py` (read-only), `decks.ts::editDecks`, `JobsPill.tsx` (Studio only) |
| P10 | "Make three more like the one on the wall" | The agent reads only the draft (`get_scene_context` → `scene.getState`, design leg), so it can't see the wall, and nothing tells it which tile you mean: you paste a file name from the side panel's header | `engine_tools.py::get_scene_context`, `studio_selection` (Studio grid only) |
| P11 | An agent tests a shader while you play | `upsert_layer` writes the draft, your cue space: PREVIEW changes under you, TAKE arms, the agent's row rides your next T | §2.7 of [render-engine.md](../reference/render-engine.md) |

Two observations drive the design:

- **On a projection gig the building is the output monitor.** The in-app stage is
  worth most as a **preview** (the draft over the surface photo) and as the map you
  click regions on.
- **The legs are already right; only the room → leg coupling hurts.** Since
  2026-11-03, Live writes go straight to the wall (`commitToWall`: wall via
  `live.load` plus the same mutation on the draft), and since 2026-11-06 Live's
  inspector switches effects on the wall. So "fire" exists already. What's missing is
  "cue without leaving the room", and a panel that shows what's active.

## 2. What stays

- **The engine's two legs and every RPC**: design/live plans, `promote` (TAKE,
  bar-quantized crossfade), `pull`, `live.load` (never compiles; `needs_probe` →
  the draft's probe clears it, then the wall retries), per-leg control state, probe
  gating, demand-gated design rendering ([render-engine.md](../reference/render-engine.md) §2.6).
- **`sceneCommit.ts` as the single scene path** (rule 2), including `commitToWall`'s
  wall-plus-draft mirror and `commitDraftMutation`.
- **Masters write both legs** (`setMaster`; operator-ui.md rule 2).
- **Agents write only the draft** and never promote (render-engine.md §2.7); the
  ADOPT pill still persists their scenes.
- **FADE / BAR-NOW, clip transport, clip settings, decks as tabs, Studio, Align,
  Debug.**
- **Additive light, so row order is only for finding things** (`LayerStack.tsx`
  header). No z-order or blend-mode work is needed.

## 3. The design

### D1. One Show room

`Show.tsx` already renders both rooms in one layout; the `room` prop goes away. The
TopBar reads **Studio | Show** (⌘0 / ⌘1; Align and Debug stay under ⚙). The whole-room
cyan/red tint (`<html data-deck>`) goes; leg colour moves onto the things that carry
a leg (D2, D3). A stored `wzrd.route` of `design` or `live` boots into Show. The Looks
strip's slot in the show frame goes with looks (D9); the stage takes the height.

### D2. Fire and cue: two zones on every tile

| Zone | Click does | Path |
|---|---|---|
| **Top ~75 %: FIRE** | Plays on the wall now (the row's clip fade applies), mirrored onto the draft | `commitToWall`, as Live today |
| **Bottom strip ~25 %, or ⌥-click anywhere: CUE** | Plays in the draft only; the stage switches to PREVIEW | `commitDraftMutation` |

- Click the tile that's playing: top = stop it on the wall, bottom = stop the cue.
- A cued tile gets a **cyan ring**, a tile on the wall a **red top bar** (both marks
  exist today: `SlotTile` `onDesign` / `onLive`). Hovering shows which zone you're
  over: the strip lights cyan with "CUE", the top gets a red edge. These, ⌥ and the
  side panel's red/cyan header (D3) are the guard the red Live room used to be.
- **TAKE fires everything cued** (unchanged promote). It sits in the deck panel and
  arms (lit) only while the draft differs from the wall (`actions.ts::designDiffers`).
  Its hover lists every row it will fire, AGENT rows included. **CLEAR** (today's
  PULL) drops all cues: the draft becomes the wall again, with the existing Undo toast.
- Firing one row while other rows are cued fires only that row; the mirror carries it
  into the draft, so the draft stays "the wall + your cues".

### D3. The aim, and a stage that follows it

Replace "the room decides the leg" with one piece of state, the **aim**:
`{ layer: id, leg: 'wall' | 'cue', tile? }`, where `tile` (deck, row, slot) is the
last tile clicked or arrowed onto: the **tile cursor** the triage keys move (D11) and
what an agent reads as "this one" (D12).

- A FIRE click aims at that row's layer on the **wall**; a CUE click aims at it on
  the **cue** (the draft). A row-header click aims at the layer on the leg its last
  tile click used (wall if none).
- The side panel's header carries the leg in words and colour: **red "ON THE WALL"**
  or **cyan "CUED: not on the wall"**, with a one-click flip between the two for the
  same layer when it exists on both.
- `controlLeg()` and `editsTheWall()` read the aim instead of the route. Everything
  downstream (pins, `mutateLayer`, `stackLayerEffect`, `LayerParams`, the clip
  transport) already takes a leg, so most of the ~150 leg references follow through
  these two functions.
- **Everything is editable on both legs.** Aim = cue: everything writes the draft.
  Aim = wall: structure (effect choice, stack, colours, target) goes through
  `commitToWall`. Colours stop being draft-only; renaming a layer still refuses on the
  wall (its pins are keyed by id).
- **Wall dial tweaks are saved** (decision 10). A scalar on the wall still plays as a
  pin (zero rebuild), and the same value is written into the draft's scene params
  (`commitDraftMutation`, per frame), so it reaches `scene.json`. `designDiffers` must
  treat a wall pin and the equal draft value as the same, or every wall fader arms
  TAKE. At TAKE the live scene takes the value and the pin clears.
- **The stage follows the aim**: cue → **PREVIEW** (the draft over the surface photo,
  regions tinted, cyan frame); wall → **WALL** (live, red frame). A pin button holds
  it on one. While nothing is cued the preview equals the wall, so the stage shows
  WALL and the design leg stays idle (zero GPU, as today).

### D4. Rows are layers (the mixer moves into the deck)

**One row per layer**, as in Resolume.

```
┌ row header (188 px) ──────────────────────┬ slots ───────────────────────────┐
│ ▣ Windows glow   [3 fx]  CUED   ⟳ next   │ [clip][clip][gen ✦][clip] ...    │
│ lights: 6 windows (group)   M S ━━━●━━   │                                  │
└───────────────────────────────────────────┴──────────────────────────────────┘
  + New layer
```

- **The header** shows the layer's name, a target glyph + "lights: …" (one region, a
  group, *all*), an **FX count badge** with the chain's names on hover (click = aim +
  open the FX stack), the auto-pilot setting (D9), M / S, and the opacity fader with
  the slim wall fader under it (today's `LayerStack` strip). A **CUED / NEW / EDITED**
  tag when the draft's copy differs from the wall's, and an **AGENT** tag when an
  agent made that difference (the §2.7 `changes` channel's actor). This **merges the
  Clips and Layers tabs**.
- **A row's slots play into that layer's chain** (its source: the first stage, or
  the layer's `image`), so changing clips keeps the effects, as `feedChain` /
  `playClipOn` do for a target's first clip layer today. A generator slot becomes the
  layer's source stage (as `playGeneratorOn` does for a reader).
- **Row set** = layers in the wall ∪ layers in the draft ∪ dormant rows saved in
  `decks.json`. A **dormant row** (its layer isn't in either scene: it was removed, or
  an agent's edit dropped it) keeps its clips and a saved target, shows dimmed, and
  firing one of its clips recreates a plain clip layer on that target. Keep its look
  quiet: it is a third grid state next to wall and cued.
- **Clicking a region on the stage** aims its topmost layer; with more than one layer
  lighting it, a small popover lists them ("lit by: Windows glow · All wash"), one
  click each. No more cycling, no auto-deselect.
- **Studio "+ Deck" filing** goes to the first row whose layer targets exactly the
  render's region, else a new dormant row for that region, else Unassigned.

### D5. "+ New layer": a popover, all regions by default

A **+** under the last row (and ⌘N) opens a small popover beside it:

- **Name** (prefilled "Layer N", editable).
- **Regions**: a checklist with the region glyph per row, **all checked by default**;
  All / None; the show's **groups as one-click presets** ("windows" checks its six);
  clicking regions on the stage while the popover is open toggles them too.
- **As one surface ↔ each separately** (`merge`), shown once more than one region is
  checked.
- **Create** makes the row **on the wall**, aims it there (it's dark until a clip
  plays, so nothing changes in front of the crowd) and leaves the FX stack open with
  "+ Add effect". The new layer starts with **no effect** (`videoClip`, dark until a
  clip), replacing `defaultEffect()`'s alphabetical pick.

Selector it writes: all checked → `{ all: true }` (regions added to the pack later
join it); one → `{ region }`; exactly an existing group's members → `{ group }` of
that group; any other set → **a new group, named after the layer**, written through
the same path as today's group edits (`identity.json`), then `{ group }`. The same
popover edits an existing layer's target from its header ("lights: …"), replacing the
inspector's Region / Group / All switch.

### D6. The FX stack: one collapsible card per effect

**Shipped in phase 2** (operator-ui.md "FX stack"; `FxStack.tsx`, `state/fxChain.ts`): the
Effects tab is the picked layer's chain (Source card, a card per effect with bypass, ⋮
move up/down · Replace · Duplicate · Remove, dials inside), "+ Add effect" as a picker
popover, on the room's leg. ⇧-click stacking and the picker-as-inspector are gone.

**Left, lands with phase 3** (it rebuilds the side column anyway, D7):
- The Effects | Generators | Masters switch goes; the side panel is the stack only. **One
  picker popover with FX | Generators tabs** (decision 21) serves "+ Add effect", a source
  card's ⋮ → Replace (a clip ↔ a generator) and a row's ✦ (add a generator slot);
  `GeneratorPanel.tsx`'s card behaviour (click plays on the row through its slot, drop
  files a slot) moves into the ✦ popover. Until then the Generators and Masters tabs keep
  the old dials dock under them.
- An agent's new shader shows in the picker's New group with a NEW dot on "+ Add effect"
  until opened.
- From phase 3 the stack works on the aim's leg instead of the room's.

### D7. Masters out of the tab

Masters are "the room", so they shouldn't hide the inspector. Move the master strip
(brightness, speed, saturation, Clip fade, Wall, blackout, freeze) into a compact
fixed bank at the top of the side column under the deck panel, collapsible per
machine.

### D8. Keyboard

T = TAKE (no longer Design-only), ⇧T = CLEAR (was P), ↑↓ = aim the previous/next row
(the tile cursor keeps its column), ←→ = move the tile cursor along the aimed row and
**cue** that tile, Enter = **fire** the cursor tile, ⌫ = remove it from the deck (D11),
⌥1–9 = cue slot N of the aimed row, 1–9 = fire it (today 1–9 selects a layer; ↑↓ keeps
that job), ⌘N = new layer, Esc = close popovers, then un-pin the stage. M / S / [ ]
act on the aimed layer's leg. Remove D / L (rooms) and any look keys. ←→ on a focused
clip-transport bar keep stepping frames. Today's deck ⌘⌫ (selection) stays; plain ⌫
acts on the cursor tile only while the last press landed in the grid
(`trackGridFocus`), so it never deletes from a text field or the FX stack.

### D9. Looks out; auto-pilot per row

- **Delete looks**: `LooksBank.tsx`, `recallLook`, the cue/GO paths, `draftSnapshot`'s
  cued-look part, the shell's `looks_list / look_read / look_write / look_delete`
  (`src-tauri/src/rpc.rs`), and the looks-walking `state/autopilot.ts`. Saved look
  files stay on disk; nothing reads them (no read path to keep: rule 11 is about
  formats still in use). Lands with phase 3, which rebuilds the show frame anyway.
- **Row auto-pilot** (Resolume's): a setting in the row header, **Off / Next /
  Random**. When the playing clip finishes one loop, the row plays the next (or a
  random) slot of the row; a generator slot, which has no end, advances every 8 bars.
  It acts on the leg the row is playing (wall if fired, draft if only cued), through
  the same `playSlot` path as a click, so the layer's FX chain stays. Stored per row
  in `decks.json`. Missing / "converting" slots are skipped, and so are **NEW** slots
  (D10): an agent's arrival never reaches the wall without a human act. It walks the
  deck that was active when it was switched on; switching decks doesn't change it
  ("switching decks never changes what plays"). Lands with phase 4 (it
  needs rows = layers). Detecting "finished a loop" uses the clip transport the engine
  already reports (`clip.transport`, polled today only while shown): the row needs it
  polled while auto-pilot is on.

### D10. Agents file into decks: shipped as `add_to_deck`

Done in phase 1b, see [mcp-server.md](../reference/mcp-server.md) "Agent shelves" and
[operator-ui.md](../reference/operator-ui.md) "Clip decks": any deck or a new
`agent_<topic>` one, append-only, NEW marks (dot + tab count, cleared on first play),
job ids filed when the job finishes, `show_info` decks, skills teach the loop.

**Left:**
- **Phase 4:** the row rule re-points onto layer rows (D4's filing rule, implemented in
  the hub and `decks.ts`, pinned by shared test vectors, as `group_box` is). Today an
  item without `row` goes to its render record's region, else Full frame (`_canvas`).
- **Row auto-pilot (D9) must skip `new` slots** when it lands; nothing auto-plays deck
  clips today.
- Not built: a generator item's own dials (`effect:<id>` files at default dials; the
  plan's `params={…}`). Add when an agent needs it.

### D11. Triage: walk, cut, fire

Reviewing a batch mid-set, with the eyes on the stage:

1. A deck tab reads "agent_moss · 6". Click it (switching decks never changes what plays).
2. Click the first NEW tile's cue strip (or ⌥-click it): it cues on its row, the stage
   shows PREVIEW, and the tile cursor sits on it.
3. → steps the cursor to the next tile and cues it in place of the last (same row: one
   cue replaces the other). ⌫ removes the bad one from the deck and the cursor moves on
   (Undo toast; the file stays in the library, where Studio's delete-by-score cleans
   up). Enter fires the good one on the wall. ↑↓ change row.
4. When done, ⇧T (CLEAR) drops any cue left behind.

Each step is one key, and only the stage needs watching. The cursor tile has a white
outline, distinct from the cyan cue ring and the red wall bar. Before phase 3 (two rooms
still) the same pass works with clicks: a Design click previews, ✕ removes, T takes.

### D12. Telling an agent "this one"

Done in phase 1b (mcp-server.md "Agent shelves"): the deck's selected tiles + last
clicked tile reach `studio_selection` as `deck.this`; `get_scene_context` reads the
wall; "More like this ×N" sits in a tile's clip settings panel.

**Left, with phase 3:** mirror the **aim** (layer + leg) too, and use the tile cursor
(D3) instead of the last-clicked tile once it exists.

### Set loops, counted

| Loop | Agreed design before this review | Now |
|---|---|---|
| Review 8 agent renders | ⌘0 Studio, find folder, select, D, ⌘1; per clip ⌥-click, look, ✕ or fire (~4 acts × 8 + 5) | Tab click, then one key per clip (→ / ⌫ / Enter): ~10 acts, eyes on the stage |
| Variation of the wall's clip | Read the clip name off the FX stack, paste it to the agent; the agent can't see the wall | Click the tile, say "three more like this": the agent reads the pick. Or tile panel → More like this ×3 |
| Agent tests a shader mid-set | Lands in the draft: PREVIEW changes, TAKE arms, the AGENT row rides T | Headless `view_media`; arrives as a NEW generator tile |
| Auto-pilot over a long night | Would play an unreviewed arrival on the wall | Skips NEW tiles |
| Fired a broken generator | Nothing changes on the wall, no reason given | ⚠ + reason on the tile (decision 22) |

## 4. Engine and shell changes

| | Change | Needed by | Notes |
|---|---|---|---|
| **E2** | **Per-stage bypass: done** (render-engine.md §2.1 `@bypass`, bench `stage-bypass`) | D6 bypass toggle | Saving a wall bypass into `scene.json` waits for D3's "wall tweaks saved" (phase 3); today it is a pin on both legs |
| **E3** | A **second native preview view**, for side-by-side PREVIEW + WALL monitors | Phase 5 only, if missed | Today there is one underlay view, and rooms take turns using it (`src-tauri/src/engine.rs::PreviewSlot`). Sketched in [native-preview-underlay.md](native-preview-underlay.md) "Stretch". Costs a design composite every frame while visible |

Rule 12 applies: E3 carries the perf gate's quick check plus its scenarios.

**Hub / MCP changes**: done in phase 1b (D10, D12, `view_media(effect:…, clip=)`). The
jobs pill stays Studio-only: arrivals, not renders in flight, are what the show room shows.

## 5. Data and compatibility (rule 11)

- **`decks.json` rows are keyed by target today** (`<region>`, `group:<id>`,
  `_canvas`, `_unassigned`). D4 keys them by **layer id** and stores each row's target
  + label (+ auto-pilot mode, D9) so dormant rows can come back. Read path: an old
  target row maps to the layer that targets it exactly (else a dormant row on that
  target). `decks.rs` (shell) and `decks.ts` both read the file; the shell's
  `deck_place` (alignment clip) writes a target row and needs the same mapping.
- **Slots gain `new: true`** (D10), and the hub's selection gains a `deck` field
  (D12): additive, old files and old app builds ignore them. `decks.rs` keeps slots as
  untyped JSON, so the shell round-trips the field; `decks.ts::Slot` adds it.
- **Generator layers keep `gen_<id>`** as the source stage's id, so slot ↔ layer and
  its pins stay linked.
- **`scene.json` doesn't change shape**; E2's pin isn't in the scene. Auto-made groups
  (D5) are ordinary `identity.json` groups.
- **Old stored UI keys** (`wzrd.show.designSide` / `liveSide`, `wzrd.route`) map or
  drop silently.

## 6. Phases (each ships alone, in this order)

1. **Quick fixes. Done:** Live's clip-panel hint reads "click = play on the wall", the
   `Show.tsx` header comment matches, and Live's side panel opens on Effects
   (`wzrd.show.liveSide` default). See [operator-ui.md](../reference/operator-ui.md).
1b. **Agents file into decks (D10, D12, decision 15). Done** as `add_to_deck`
   (`shelf_tools.py`), with the NEW mark (`decks.ts::markSeen`, `ClipGrid.tsx`), the
   deck pick in `studio_selection`, the wall in `get_scene_context`, `view_media` clip
   input, "More like this ×N" (`state/moreLike.ts`) and the skills. Gate passed in
   `test.py mcp` (`_agent_shelves`); the on-screen part (arrival while firing) is AFK
   block B24. Leftovers: D10 "Left", D12 "Left".
2. **The FX stack (D6) + E2. Done** (see D6 for what's left). Engine gate passed (perf
   `stage-bypass`); the on-screen gate (clip → kaleido → lightTrails, bypass on the wall,
   remove) is AFK block B25.
3. **One room (D1, D2, D3, D7, D8) + looks out (D9).** The aim replaces the route in
   `controlLeg` / `editsTheWall`; tiles get the two zones; TAKE / CLEAR move into the
   one deck panel; the stage follows the aim; wall tweaks save. Rows are still targets
   in this phase. The triage keys (D11) and the tile cursor land here. Gate: a
   10-minute dry run mixing fires, cues and a TAKE without opening another room, plus a
   triage pass over 8 agent arrivals by keys only; `pnpm build`; an AFK block for the screen-bound check.
4. **Rows = layers + "+ New layer" + row auto-pilot (D4, D5, D9).** The biggest UI
   change: `clips.ts` play/stop rules re-expressed around "the row's layer" instead of
   "the target's first clip layer", `decks.ts` row keys + read path, `ClipGrid` /
   `TargetHeader` / `LayerStack` fused into one row component. Gate: removing a layer
   leaves its row dormant with its clips; an old show's `decks.json` opens with every
   clip on a sensible row; a row on Next auto-pilot steps through three clips with its
   FX kept and skips a NEW one; `add_to_deck` files onto layer rows by the D4 rule.
5. **Optional: side-by-side monitors (E3).** Only if the single following stage isn't
   enough in practice.

## 7. Risks

- **Mis-fire.** One room loses the red room as a guard. The zone affordance (hover
  colour), ⌥-click = cue, and the side panel's red/cyan header have to carry it;
  phase 3's dry run is where that gets judged.
- **Agent edits ride a TAKE.** Decision 7 accepts it; the AGENT tag and TAKE's hover
  list are the mitigation, CLEAR the escape. Decision 14 makes it rare mid-set: agents
  deliver to decks, by convention only, so a chat that ignores its skill still lands
  in the draft.
- **Deck tabs overflow** once every batch gets its own deck. Not handled now; the
  survey's hidden decks + jump-to-deck menu ([vj-tool-feature-survey.md](vj-tool-feature-survey.md)
  top pick 8b) is the fix if it bites.
- **Two writers on `decks.json`** (app + hub). Both compare-and-swap on the mtime; the
  residual window is between the hub's re-check and its rename (ms, at human pace).
  Accepted (decision 16); if a write is ever lost, the fix is the app-drained queue.
- **The selection code is old and subtle** (`displaced`, `stepThrough`,
  `selectLayerOn`). Phase 3 deletes more of it than it adds; don't port it.
- **MIDI hold untouched**, but the aim gives the MIDI plan an obvious target ("the
  aimed layer's dials").
