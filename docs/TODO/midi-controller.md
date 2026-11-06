# MIDI controller — map mode, control ids, profiles, robust resolution

> **Status: ON HOLD (Xander, 2026-10-12)**: an agreed spec with nothing
> built. Don't start it until the hold is lifted. **Refreshed 2026-11-03**
> against the current app: decks replaced the clip grid, there is undo
> history, and the effects library moved to `~/WZRD`. This refresh also
> added **map mode** (the highlight-and-touch mechanic) and the
> **control-id contract** that map mode needs. This is the canonical plan
> for hardware-controller support; [vj-toolbox.md](vj-toolbox.md) phase 6 and
> roadmap §5.12 point here. App-only work (`wzrd-app/`), with no engine or MCP
> changes. The current UI rules it must obey are in
> [../reference/operator-ui.md](../reference/operator-ui.md).

## What Xander wants

1. Plug a MIDI controller into the Mac (today an Akai "mini", the APC mini
   mk2 or MPK mini mk3). The design must not care which.
2. **Turn on "MIDI map mode" from the ⚙ Setup menu, then click any button,
   fader, toggle or pad in the UI and touch a knob, fader or pad on the
   controller.** The two are now mapped. Keep clicking and touching until done,
   then press Esc.
3. The mapping is saved as a file that **auto-loads on project start** and is
   **reusable across projects**.
4. **Robust to UI change:** when a later UI renames or removes a control,
   the mapper warns visibly, so it can be fixed, and keeps every other
   mapping working. It never crashes and never silently drops a mapping.

## Decisions

| # | Decision | Why |
|---|---|---|
| M1 | **MIDI input in Rust** (`midir` in `src-tauri/src/midi.rs`), forwarded to the webview as a Tauri event `midi:message {port, bytes, t}`. The mapper runs in the webview | WKWebView has no Web MIDI. Targets are operator actions, and those live in the webview |
| M2 | **A mapping applies through the state layer only**: `state/actions.ts`, or the module that owns the write (`state/clips.ts`, `state/decks.ts`, `state/autopilot.ts`). It never makes an IPC call and never sets component state. A UI control whose value MIDI can change must read that value from the store, not hold a local copy | The UI rules come for free: hands follow the room's leg, masters write both legs, live writes are throttled (25 ms leading + trailing), and Design writes land in undo history. A local copy would leave the screen showing a stale value after a MIDI move |
| M3 | A **control registry** (`src/state/controls.ts`) holds one typed table of every MIDI-addressable control. Each entry has a **stable string id**, a kind, a range, `aliases`, a `get()` and an `apply(value)`. Mappings and the DOM both refer to registry ids, never to component names, labels or DOM paths | This is the robustness seam. The UI can be rebuilt freely as long as registry ids survive or are aliased |
| M4 | **Two files: a reusable profile plus a thin project overlay.** Profiles live in **`~/WZRD/midi/`** (`WZRD_MIDI_ROOT` overrides it), seeded from the repo's `library/midi/` starter profiles the way `effects_home.rs` seeds `~/WZRD/effects`. The project's `midi.json` names a profile and adds project-only mappings | Reuse across projects is the default, and per-project tweaks don't fork the profile. The home folder matches the effects library, and a Finder-launched app needs no repo path |
| M5 | **Map mode is the setup routine** (below). The old five-step walkthrough is gone. The hardware inventory builds up as you map: the first touch of an unknown control adds it to the profile | One gesture, the one Xander asked for. The same rhythm as Resolume's MIDI map mode |
| M6 | **Position by default, "this item" on request.** A per-row, per-slot or per-dial control carries two ids: positional (`mixer.3.opacity`) and identity (`layer:fabric_left.opacity`). A positional mapping goes into the profile, an identity mapping into the project overlay. Map mode has a scope switch | Positional targets mean something in every show. Identity targets exist in only one show |
| M7 | **Unresolvable mappings are kept, flagged and inert**: never deleted, never thrown. One toast per load ("3 MIDI mappings need attention"), an amber MIDI lamp in the TopBar health row, and a fix-it list in the MIDI popover | Requirement 4 |
| M8 | **Soft takeover (pickup)** is the default for absolute knobs and faders: the hardware takes over only once it crosses the current value. The popover shows the gap | Design spec §4: "a knob never jumps under my finger". It matters doubly after TAKE copies design's values live |
| M9 | The mapper's MIDI handler **never throws**. Each message's resolve + apply is wrapped, and a failure is logged (rate-limited) and counted on that mapping's row | A bad mapping mid-set must not stop the other forty |
| M10 | **Ids are leg-agnostic.** The leg is picked at apply time by `controlLeg()`, the room you're in. A fader mapped in Design also drives the same fader in Live | Design and Live are one component (`routes/Show.tsx`); only the room decides the leg. A per-mapping "always live" pin is a later option, not v1 |

## Control ids: every mappable control gets one

**The id is the control's function, not its DOM node.** `master.brightness`
is one id even though the master fader renders in both Design and Live. The
same id may render more than once (only one room is on screen at a time).
Two *different* functions can never share an id.

**Ids are built only by typed builders** in `controls.ts`, never by
hand-typed strings, so a typo is a compile error:

```ts
ctl.master('brightness')        // 'master.brightness'
ctl.mixer(3).opacity            // 'mixer.3.opacity'      (positional)
ctl.layer('fabric_left').opacity // 'layer:fabric_left.opacity' (identity)
ctl.dial(2)                     // 'selected.dial.2'
ctl.param('fabric_left', 'speed') // 'param:fabric_left/speed'
ctl.slot(2, 4)                  // 'deck.row.2.slot.4'
```

**The DOM carries them.** The shared primitives take a
`control: ControlTag | null` prop, where
`ControlTag = { id: ControlId; item?: ControlId }` (positional + identity).
They render it as `data-control` / `data-control-item`. The primitives are
`Fader`, `MasterFader`, `Btn` and `Seg` (`ui/Fader.tsx`, `ui/MasterFader.tsx`,
`ui/primitives.tsx`). The prop is **required** on `Fader`, `MasterFader` and
`Seg`, so every new fader or switch has to decide: `null` means deliberately
unmappable. It is optional on `Btn`, because most buttons (rename, delete,
open) aren't performance controls. Raw elements that are performance
controls get the same attributes from a `ctlAttrs(tag)` spread: the TAKE and
FLASH buttons, the LayerStack M/S buttons, look tiles, deck slots and the ■
stop tiles. Map mode only sees elements that carry `data-control`.

**One ordering, used twice.** A positional index means the same thing on
screen and in the resolver because both call the same function:
- mixer rows: `scene.ts::layersInRowOrder`;
- dials: `LayerParams`'s `inputsFor` order, which moves into `state/`;
- deck rows: ClipGrid's row order (groups in pack order, then regions, then
  `_unassigned`), which moves into `state/decks.ts`;
- looks: `s.looks` order.

A vitest test pins this: for a fixture scene, the n-th row the component
would render is the one `controls.ts` resolves for `mixer.n`.

**Guards:**
- A test asserts every id in the shipped starter profiles resolves `ok`.
  Renaming a registry id without adding an alias fails the test.
- A test asserts every builder output resolves.
- In map mode (dev builds), two different elements in one view carrying the
  same `data-control` raise a console warning.

## Map mode (the setup routine)

**Turning it on:** ⚙ Setup menu → **MIDI** section: a **MIDI controller**
checkbox (per machine; off = no port opened, no lamp) and **Map controls**
(⌘⇧M; ⌘M is macOS minimize). The MIDI lamp's popover has the same button.
With no controller connected, map mode still opens and says "no controller —
plug one in".

**What you see:** a slim HUD bar under the TopBar reads "MIDI map — click a
control, then touch the hardware · Scope: [Position | This item] · ⌫ clear ·
Esc done". Every element with `data-control` gets an outline:
- unmapped: a faint outline;
- mapped: cyan, with a badge naming the hardware ("F1", "Pad 3·2");
- one hardware control driving several targets: the badge carries a count
  ("F1 ×2") on each of them;
- a mapping that doesn't resolve (M7): amber.

Everything else is dimmed and not clickable. A transparent capture layer
over the app does this, so clicks never operate the UI underneath.

**The gesture:**
1. **Click a control.** It's selected (pulsing outline). The click does not
   operate it.
2. **Touch the hardware.** The next MIDI message binds the selected control
   to that hardware control:
   - an unknown hardware control is first added to the profile's inventory.
     Its type is inferred from ~300 ms of messages: a note on/off, or a CC
     that only sends 0/127, is a `button`; a CC sending values clustered at
     1/127 or 63/65 is a relative encoder; any other CC is `absolute`;
   - the kind check runs now. An incompatible pair is refused with the
     reason in the HUD ("a pad can't drive a fader without a range — use
     This item ▸ value") and is never saved broken;
   - the binding saves immediately (debounced atomic write).
3. The selection stays, so touching other hardware re-binds it. Click the
   next control to move on.

**Rules:**
- **One hardware control, one target, by default.** Binding hardware that is
  already mapped elsewhere *moves* it, with a toast: "Fader 1 moved from
  Master → Row 3 opacity · Undo". To make one knob drive several targets,
  ⇧-click the target: the binding is added instead of moved.
- **Reverse lookup:** touch the hardware with nothing selected and its
  target(s) pulse ("what does this knob do?").
- **⌫** clears the selected control's mappings. **Esc** (or ⌘⇧M again)
  leaves map mode.
- **Scope switch (M6):** Position (default) writes the positional id into
  the profile. This item writes the identity id into the project overlay.
  Singletons (masters, TAKE…) ignore it and always go to the profile.
- **In map mode, MIDI never applies and the keyboard shortcuts are off**,
  apart from Esc, ⌫, ⌘⇧M, and ⌘1/⌘2 to switch rooms. Map mode works in
  Design, Live and the TopBar. Studio, Align and Debug have nothing to map.
- **No profile yet?** The first binding creates
  `~/WZRD/midi/<port name>.midi.json` and makes it this machine's default for
  that device. Nothing to name, nothing to save.
- A mapping edit is not a draft edit: it never enters ⌘Z history. Its undo
  is the toast.

## The MIDI lamp and popover

The **MIDI** lamp sits in the TopBar health row, next to Audio. It is grey
with no device, green when mapped and live, and amber when mappings need
attention. Clicking it opens a popover with:
- **Port** picker plus a live monitor. The monitor shows each message as
  hardware → target → value, and the soft-takeover gap ("fader at 0.20, target
  at 0.65 — move up to pick up").
- **Profile:** which one is loaded, Save as…, Switch, and "start from the
  APC mini template?" when a starter profile's `device.match` fits the port.
- **Health list:** every mapping with its resolution state. A non-`ok` row
  has a **re-pick** button that opens map mode with that hardware control
  armed.
- Per-mapping options (range, invert, curve, takeover, button behavior),
  edited from the selected row.

## Control registry (`src/state/controls.ts`)

```ts
type ControlKind = 'continuous' | 'trigger' | 'momentary' | 'toggle' | 'select';
interface ControlDef {
  id: string;            // stable forever, e.g. 'master.brightness'; patterns for families
  kind: ControlKind;
  label: string;         // shown in badges and the health list; free to change
  group: 'Masters' | 'Deck' | 'Mixer' | 'Selected layer' | 'Looks' | 'Clips' | 'Tempo' | 'Rooms' | 'Project';
  range?: [number, number];
  options?: number;      // 'select': how many choices; a knob sweeps through them, a pad steps
  aliases?: string[];    // old ids that resolve here (renames)
  get?(): number | boolean | null;   // current value: soft takeover + LED feedback
  apply(v: number | boolean): void;  // state layer only (M2)
}
```

**v1 set:** everything the Show rooms and the keyboard already do, so MIDI
never has a capability the UI lacks. The "Calls" column is the write path
today.

| Group | Ids | Kind | Calls |
|---|---|---|---|
| Masters | `master.brightness` / `.saturation` / `.speed` / `.audioListen`, `master.clipFade` | continuous | `setMaster`, `setClipFade` |
| | `master.clipFadeMode` (Alpha/Add/Luma) | select | `setClipFadeMode` |
| | `fx.blackout`, `fx.freeze` (toggle), `fx.flash` (momentary) | — | `toggleBlackout`, `toggleFreeze`, `flash` |
| Deck (TAKE) | `deck.take`, `deck.cut`, `deck.pull` | trigger | `take`, `take({cut})`, `pullLive` |
| | `deck.fade` (crossfade time, log) | continuous | `setCrossfade` |
| | `deck.quantize` (BAR/NOW) | toggle | `setQuantize` |
| Mixer (positional) | `mixer.<n>.opacity` | continuous | `setOpacity` |
| | `mixer.<n>.mute` / `.solo` | toggle | `toggleMute` / `toggleSolo` |
| | `mixer.<n>.select` | trigger | a new `selectLayer` action |
| Selected layer | `selected.dial.<n>` (n-th dial in descriptor order; option dials → select), `selected.next` / `.prev`, `selected.mute` / `.solo` / `.opacity` | — | `pin` (Live) / `setSceneParam` (Design), as the dial does |
| Looks | `look.<n>.cue`, `look.<n>.go` | trigger | `recallLook(name)`, `recallLook(name, true)` |
| | `autopilot.toggle` | toggle | `autopilot.ts` |
| Clips (positional) | `deck.row.<r>.slot.<s>` (play; play again = stop, like a click) | trigger | `clips.ts::playSlot` / `stopSlot` |
| | `deck.row.<r>.stop` (the ■ tile), `decktab.<n>` (switch deck tab) | trigger | `stopSlot`, `decks.ts::setActive` |
| Tempo | `tempo.tap`, `tempo.resync` | trigger | `tapTempo`, `resyncBeat` |
| Rooms | `room.design`, `room.live` | trigger | `setRoute` |
| Project (identity, overlay only) | `layer:<id>.opacity` / `.mute` / `.solo`, `param:<layer>/<param>`, `edgefade:<region\|group:id>`, `deck.target:<target>.slot.<s>` | — | as above, plus `setEdgeFade` |

**Clip rows are fragile by position:** rows shift whenever a group or region
is added. A profile's `deck.row.<r>` is fine for a fixed rig; a show that
gets re-segmented should map its rows with This item (`deck.target:<id>`).

**Not mappable in v1** (`control={null}`): the ModEditor (source, shape,
rate, decay, the two-ended range), ClipSettingsPanel (per-slot speed, trim,
zoom…), the inspector header's target/members/duplicate, the effect picker, the
OutputPill, and Crowd's feed pieces. Crowd's layers inside a piece are not
mappable, and "Add reader to draft" appends the reader last, so positional
mixer mappings don't shift. Adding any of these later = a registry entry +
a `control` tag. That is the whole job of "make X MIDI-mappable".

**The keyboard shortcuts may later move onto the same registry** (one table
for keys and MIDI). That is optional, not part of this plan.

### Gaps to close first (checked 2026-11-03)

Mouse-wheel fader nudging is gone (the wheel always scrolls), so MIDI is the
only non-pointer path to most faders. These writes don't go through the
state layer yet, or hide their range or value inside a component:

1. **The shared-knob fader** in `LayerParams` calls the `paramSet` IPC
   directly, and its value has no store home (only `s.drivers` telemetry).
   It needs an action plus a store value.
2. **A dial's min/max** is computed inside `LayerParams` (`rangeFor`, also
   imported by `FeedPieces`). It moves to `state/` so `selected.dial.<n>` can
   reach it, and the dial order (`inputsFor`) moves with it.
3. **LayerStack's "only on the leg your hands are on" guard** on the opacity
   fader lives in the component. It moves into `setOpacity`, or the
   registry's `apply` repeats it.
4. **BAR/NOW** keeps a local `useState` copy of the quantize setting. It
   moves into the store so a MIDI toggle shows.
5. **Row select** sets the store directly (`setSelectedLayerId` +
   `clearSelection`). It becomes one `selectLayer` action, shared by
   LayerStack, the Live row header and `mixer.<n>.select`.
6. **Autopilot** toggles go straight to the `useAutopilot` store. That's
   fine under M2; it only needs a `get()`.
7. **Deck-row order** lives in `ClipGrid.tsx`. It moves to `state/decks.ts`
   (see "One ordering, used twice").

`get()` already exists for masters (`s.masters`), the mixer (`mixOf`), pins
(`s.overrides[leg]`), quantize (`getQuantize`), looks (`s.looks`,
`s.cuedLook`, `s.liveLook`) and decks (`useDecks`, `clipsByTarget`).

**Undo:** nothing special is needed. In Design, a CC sweep lands in ⌘Z
history through the same actions and merges into one entry per dial through
`history.ts`'s sliding window (scene 1.2 s, pin 1.0 s). In Live, masters and
pins skip history, as they do for the mouse.

## File formats

**Profile**: `~/WZRD/midi/<name>.midi.json`, reusable:

```jsonc
{
  "schema": 1,
  "name": "apc-mini-vj",
  "device": { "match": "APC mini" },          // substring of the MIDI port name
  "controls": [                                // the hardware inventory, built up by map mode
    { "id": "fader1", "label": "Fader 1", "msg": "cc",   "channel": 0, "number": 48, "type": "absolute" },
    { "id": "pad11",  "label": "Pad 1·1", "msg": "note", "channel": 0, "number": 0,  "type": "button" },
    { "id": "enc1",   "label": "Knob 1",  "msg": "cc",   "channel": 0, "number": 70, "type": "relative-2c" }
  ],
  "mappings": [
    { "control": "fader1", "target": "mixer.1.opacity", "takeover": "pickup" },
    { "control": "fader9", "target": "master.brightness", "range": [0, 1], "curve": "lin" },
    { "control": "pad11",  "target": "look.1.go" },
    { "control": "pad12",  "target": "fx.flash", "behavior": "momentary" }
  ]
}
```

**Project overlay**: `<show>/midi.json`, app-owned like `decks.json`; "Save
as…" (`fork.rs`) copies it with the show:

```jsonc
{ "schema": 1, "profile": "apc-mini-vj",
  "mappings": [ { "control": "enc1", "target": "param:fabric_left/speed" } ] }
```

Overlay mappings win per hardware control. Hardware is described once, in
the profile's `controls`, and mappings reference control ids, so re-learning
a control's CC number never touches the mappings.

**Machine settings**: a `midi` key in the per-machine `settings.json`
(`projects.rs::read_settings`/`write_settings`, which keep unknown keys):
`{ "enabled": bool, "port": "<last port>", "defaults": { "<device.match>":
"<profile name>" } }`, read and written by `midi_settings_get` /
`midi_settings_set` in `midi.rs`.

**Per-mapping options:** `range` (a sub-range of the target), `invert`,
`curve` (`lin` | `log`), `takeover` (`pickup` default | `jump`),
`behavior` for buttons (`trigger` | `momentary` | `toggle` | `value`, where
press sets `range[1]` and a toggle flips between the ends), `sensitivity`
for relative encoders, and `threshold` (default 64) when a knob drives a
trigger.

**Round-trip rule:** unknown fields and unknown mapping options are kept on
save, so a newer app's file opened in an older app loses nothing. A file
with a higher `schema` than the app knows loads what it understands and
warns. A file that failed to parse is never overwritten: saves go to
`<name>.midi.json.bak-<ts>` instead.

## Resolution and robustness (M3, M7, M9)

Every mapping is resolved on load, on project switch, and whenever the
scene, pack, decks or looks change. It ends up in one of these states:

| State | Meaning | What happens |
|---|---|---|
| `ok` | the target id (or one of its `aliases`) exists, kinds compatible | active |
| `migrated` | resolved through an alias | active; the next save rewrites the new id; an info line in the popover |
| `unknown-target` | id not in the registry (renamed without an alias, or removed) | inert, kept, warning |
| `empty` | a positional target with nothing there now (mixer row 7 in a 4-layer show, an empty deck slot, look 9 of 5) | inert, **no warning**: normal across shows |
| `stale` | an identity target whose layer, param, region or deck target no longer exists in the show | inert, kept, warning; it comes back to life if the target returns |
| `incompatible` | control and target kinds can't combine (below) | inert, kept, warning |
| `no-device` | the profile's device isn't connected | inert; the lamp is grey, not amber |

**Kind compatibility:**
- absolute/relative → continuous ✓.
- absolute → select ✓: the knob sweeps through the options.
- button → trigger / momentary / toggle ✓.
- button → select ✓: each press steps to the next option.
- absolute knob → trigger ✓, via `threshold`.
- button → continuous ✓ only with `behavior: value` or `toggle` and a
  `range`.
- Anything else is `incompatible`. Map mode refuses it at bind time.

**Device unplugged mid-show:** the mappings go inert and a toast appears.
The device auto-reconnects by port-name match when it returns. Nothing else
changes.

## Auto-load order (project start and every project switch)

1. The project's `midi.json`: its named profile plus the overlay.
2. Otherwise, the machine default for a connected device
   (`settings.json` → `midi.defaults`).
3. Otherwise, if a controller is connected: one toast, "MIDI controller
   detected — no mapping (⌘⇧M to map)". Nothing else.

## LED feedback (phase 2)

Controllers with addressable LEDs can show state. The APC mini mk2 has RGB
pads set by note-on velocity; the MPK mini's pads are not addressable. LEDs
can show mute/solo lit, the active look, TAKE armed, the playing deck slot,
and the leg colour (cyan DESIGN / red LIVE, matching the room tint). The
profile gains `"feedback": {"<control>": {"on": <vel>, "off": <vel>}}`.
Values come from each registry control's `get()`, subscribed to the store,
so changes made from the UI or by an agent light the pads too, not only
MIDI's own writes. The output port also goes through `midir`. It stays out
of phase 1 because it's device-specific.

## Build order

0. **Make the UI addressable** (no MIDI needed, useful on its own): close
   the gaps above, add `controls.ts` with its builders and `get`/`apply`, add
   the `control` prop on the primitives plus `ctlAttrs` on raw elements, and
   move the orderings into `state/`. Add **vitest** scoped to `src/state/`
   (the app has no test runner yet), with the ordering, builder and resolver
   tests.
1. **Rust bridge**: `midir` input in `src-tauri/src/midi.rs`, port list plus
   hot-plug, the `midi:message` event, `midi_settings_get`/`_set`, and
   profile/overlay file I/O (mirror `looks_list`/`look_read`/`look_write` in
   `rpc.rs`). The `~/WZRD/midi` seeding mirrors `effects_home.rs`. In the
   browser bridge, the dev harness in Chrome uses Web MIDI behind the same
   `src/api/transport.ts` split, so scripted UI tests can drive MIDI.
2. **Mapper + resolver**: a pure resolver (no React) plus the message →
   `apply` loop with soft takeover. Tests cover aliases, unknown, empty,
   stale, incompatible, round-trip preservation and a malformed file.
3. **Map mode, the MIDI lamp + popover, and the ⚙ Setup MIDI section.**
4. **Starter profiles** for the APC mini mk2 and MPK mini mk3 (inventory
   plus sensible default mappings), committed into `library/midi/`. The
   feature survey suggests a MIDI Fighter Twister (endless encoders) as a
   third.
5. **Phase 2:** LED feedback.

**Gates:**
- Map a full controller from scratch in map mode in under 10 minutes.
- Restart the app → the mapping is live with no clicks.
- Rename one registry id with an alias → `migrated`. Without one → exactly
  that badge and row turn amber and everything else still plays.
- Open a show with fewer layers → the extra mixer faders are `empty`, with
  no warning.
- Unplug and replug mid-set → it recovers with no restart.
- A test sequence through macOS's IAC virtual MIDI port, sent by a small
  `mido` script, drives masters, TAKE, a deck slot and a look recall end to
  end.

## Non-goals

- **MIDI as a scene modulation source**: a `midi.cc` / `midi.note` driver in
  `scene.json`, the "rock wakes up on a MIDI note" target scene in reference
  render-engine.md. That is engine work, kept separate; this plan is
  operator control only.
- MIDI clock / tempo sync. Live BPM tracking is a rejected approach
  (reference §7).
- OSC control surfaces (TouchOSC etc.). They would reuse the registry later.
- Multiple controllers at once. v1 supports one active profile; the format
  doesn't block more (`device.match` per profile).
