# MIDI controllers

A hardware controller (first: the Akai APC mini) plays the Show room. The shell opens
the MIDI ports and forwards raw messages; the webview maps them to the same actions
the mouse and keyboard call, and sends light values back for the pads and buttons.
The mapping is machine-wide (`~/WZRD/midi.json`), not per show. A controller the repo
has a template for starts from that template's preset; any other controller starts
empty, without lights. The operator edits the mapping two ways: **MIDI setup mode**
(click a control on screen, touch the hardware) and the **MIDI mapping** window (a
drawing of the controller). Both are in the ⚙ menu.

## Where the code lives

- `wzrd-app/src-tauri/src/midi.rs`: the port thread (`midir`; rescans every second, so
  a replugged controller reconnects), events `midi:message {port, bytes}` and
  `midi:ports`, commands `midi_send`, `midi_config_read` / `_write`, `midi_templates`.
- `wzrd-app/src-tauri/src/midi_relay.rs`: the relay for a mode that hands the
  controller to the LED server (below).
- `library/midi/<id>.json`: a controller template: port-name `match`, the hardware
  `controls` (id, label, kind, LED type, place on the drawing), the `leds` palette
  (light name → velocity), the `shift` control, and the preset `modes` + `bindings`.
  Compiled into the shell (`include_str!`); add a file to `TEMPLATES` in `midi.rs`.
- `wzrd-app/src/state/midiControls.ts`: the registry: target id → what it does now
  (`resolve`), its words (`describe`), the picker's catalog (`TARGET_GROUPS`). The id
  grammar is in its header.
- `wzrd-app/src/state/midi.ts`: the mapper: config store, binding lookup, shift,
  pickup, setup-mode learning, LED sync, saving.
- `components/MidiSetup.tsx` (setup mode's outlines + HUD), `components/MidiConfig.tsx`
  (the mapping window and the top bar's lamp).

## The model

- A hardware control is `note:<n>` (a button) or `cc:<n>` (a fader); the MIDI channel
  is ignored.
- A **binding** is `{hw, target, mode?, shift?}`. No `mode` = every mode. The active
  mode's binding wins over the every-mode one, so a mode only lists what it changes.
- **Modes** are an ordered list in the config (name + colour). `mode.next` and
  `mode.<n>` are targets like any other.
- **Shift** (the template's `shift` control) is a modifier with a tap: held, it selects
  the `shift` bindings; pressed and released alone, it runs its own binding.
- **Target ids are positional** (`layer.3.opacity`, `slot.2.5`): the n-th deck row, the
  c-th column, as on screen. One mapping fits every show; a control with nothing
  behind it (row 7 of a 4-layer show) is inert, silently.
- A fader's value is a position 0..1 on the on-screen fader's scale (the speed and brightness curves
  live in `state/masterScale.ts` for that reason).

## The LEDs mode (relay to ledctl)

A mode with `relay: "ledctl"` hands the controller to the LED server (the `ledctl`
app in the `animated_LED` repo, on this Mac or a Raspberry Pi). Every control except
the mode's `keep` list (the mode buttons, Shift, fader 9) is forwarded raw and does
nothing in WZRD; ledctl owns their mapping and their lights. The contract is ledctl's
(**C-MIDI v1**, its `docs/reference/midi-input.md`): one WebSocket
`ws://<host>:<port>/ws/midi`, out = one binary frame of 3 MIDI bytes per message,
in = `[0x90, note, value]` light frames, a new connection gets every light, the
password is the cookie `ledctl_auth`. A change is made in both repos or not at all.

- The webview only says when (`midi_relay {active, device, keep}`, from
  `midi.ts::syncRelay`). The forwarding is in the shell: the input callback asks
  `Relay::take` per message, so a pad press never crosses the webview.
- The relay connects on entering the mode and hangs up on leaving it, so every entry
  gets ledctl's lights fresh. WZRD first darkens its own lights on ledctl's controls;
  on leaving it repaints all of them.
- Setup mode suspends the relay, so every touch reaches the mapper.
- The target is per machine in the app's `settings.json` → `led_midi {host, port,
  password}` (edited in the mapping window on the LEDs mode's tab). No host = the LED
  link's host; port 8000. The password is write-only for the webview and never logged.
- Status: event `midi:relay {state: off | connected | down, detail}`; the lamp's dot
  pulses amber while the mode is active and ledctl isn't answering.

## Why it's built this way

- **MIDI in Rust, mapping in the webview.** WKWebView has no Web MIDI, and the targets
  are operator actions, which live in the webview. The shell decides nothing.
- **Writes go through `actions.ts` / `decks.ts` only**, so the aim, the throttling and
  undo behave as on screen. A pad fires on the wall (`fireSlot`), shift + pad cues.
- **Setup mode reads the DOM instead of asking components to render anything.** A
  control carries `data-midi="<id>"` (`Fader`'s `midi` prop; `#` = the number of the
  `[data-deck-row]` it sits in); clip tiles need no tag, their id comes from
  `data-deck-row` / `data-deck-slot`. To make a control mappable: a registry entry, a
  tag, and a `TARGET_GROUPS` entry.
- **One machine-wide file** (Xander, 2026-11-20): no per-show overlay, no identity ids
  ("this layer" rather than "row 3"), no alias migration. The older, larger design is
  what `docs/TODO/midi-controller.md` keeps as open ideas.
- **Rejected: the mode colour on the APC's Shift button.** It has no LED (mk1 and
  mk2). The four FADER CTRL buttons select the modes and the lit one is the active
  mode; the colour shows on screen (the lamp).

## Invariants and traps

- **Only the configured device's ports are heard and lit** (`config.device`, a
  port-name substring). Without that, another app's virtual bus would fire clips, and
  LED notes would play in a DAW.
- **Pickup**: a fader moves its target only once it crosses the target's value or
  lands exactly on it (`midi.ts::ride`); there is no "close enough" window (Xander,
  2026-11-20: a fader changes nothing in the engine before it passes the value).
  Anything that makes a hardware fader "do nothing" after a mode switch is this,
  working. The fader's last position (`faderAt`) outlives a mode switch, so the first
  move in a new mode can already cross. A fader not moved since the app started has
  no known position: its first message only records where it is. It relies on
  `Target.get` returning what `set` just wrote, so nothing may put an older value
  back in the store mid-drag: the engine's echo of each master write is held off for
  300 ms after a desk write (`actions.ts::mergeMastersEcho`). Without it a fast
  fader stopped after a few percent while a slow one worked.
- **A button's release goes to the target its press went to** (`held`), so a held
  FLASH survives a mode switch or Shift coming up first.
- **In setup mode nothing on screen operates**: a window capture listener takes every
  pointer and key event. An element outside `[data-midi-hud]` that must stay live
  there would need that attribute.
- **LEDs are derived from the unshifted binding** and re-sent only when their value
  changes; a port list change resends all (a replugged controller comes up dark).
- **A `midi.json` that doesn't parse is never written over** (`unsaved`): the preset
  loads in memory and the window says so.
- **Never make a CoreMIDI client per scan.** The backend (`coremidi` crate) never
  disposes a client; two new ones a second made the MIDI server stop delivering the
  hardware port after a minute or two, with the lights still on (no error anywhere).
  `midi.rs::run` keeps one listing client per direction; a connection costs one more.
  If the controller goes deaf again: `killall MIDIServer`, restart the app.
- **CoreMIDI hot-plug needs a client made on the main thread** (`Midi::start`); a port
  thread alone never sees the list change.
- The browser seat (`localhost:1420`) has no MIDI: `initMidi` returns outside Tauri.
- **Exactly one mapper may run.** Its mode, pickup and sent-lights state are module
  scope in `midi.ts`, and its listeners live as long as the page. On `tauri dev` a hot
  update of `midi.ts` or anything it imports (`actions.ts`, `decks.ts`) starts a new
  copy; the old one stops in `import.meta.hot.dispose` and hands its mode over. A new
  listener or subscription in `initMidi` goes through `keep(...)`, or the old copy
  keeps acting on every touch: two mode buttons lit, pads firing twice or dead.
- **Relay calls to the shell go through `toShell`** (one after the other), so a mode
  left right after it was entered can't leave the shell forwarding pads to ledctl.

## Runbook

- **Controller does nothing**: the app log has `midi: in [...]` with the port names;
  the port must contain `config.device` from `~/WZRD/midi.json` (pick the port in the
  mapping window's dropdown).
- **Two mode buttons lit, or pads dead outside the LEDs mode**: the shell still
  forwards to ledctl (the log's last `midi relay:` line isn't `off`) or two mappers
  run. Enter and leave the LEDs mode once; if that doesn't clear it, reload the page.
- **Start over**: mapping window → Reset to preset, or delete `~/WZRD/midi.json`.
- **Test without hardware**: a virtual port whose name contains the device string
  (python `mido` + `python-rtmidi`, `open_output(name, virtual=True)`) is heard like
  the controller; a virtual input of the same name receives the LED notes.
