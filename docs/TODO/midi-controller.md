# MIDI controller — what is left

> The first version is built (2026-11-20): Rust bridge, machine-wide mapping with
> modes and a shift layer, pickup, pad LEDs, MIDI setup mode, the mapping window, and
> the APC mini preset, and the LEDs mode that hands the controller to ledctl. Done — see [../reference/midi.md](../reference/midi.md).
> Everything below is open. Nothing here is agreed in detail: each is a proposal
> until Xander picks it up.

## To check on the hardware (Xander, at the controller)

Verified so far against a simulated APC on a virtual port, in a dev build. Not yet
checked with hands on the real one:

- every pad, side button, bottom button and fader arrives as the template says;
- LED colours on the real pads (loaded = yellow, on the wall = green, cued = yellow
  blink) and the lit mode button;
- the LEDs mode (Device button) against the real ledctl: pads reach it, its lights
  show, leaving the mode brings WZRD's lights back; then the same against the Pi
  with its password;
- unplug and replug mid-session: it reconnects and relights with no restart;
- the release build (`wzrd build`), not only `tauri dev`.

## Open ideas, most useful first

1. **A "Dials" mode**: faders 1–8 = the aimed layer's focused effect's dials. Needs
   the dial write path out of `LayerParams.tsx::ScalarRow` (scene value on the draft,
   pin on the wall, a modulated dial's range) and the focused entry (`FxStack`'s
   `focusOf`) into `state/`, plus `dial.<n>` in the registry.
2. **Grid paging**: the 8×8 pads show rows 1–8 and columns 1–8 of the shown deck. A
   show with more needs an offset (`▲▼` with shift, say) that the slot ids add.
3. **On-screen pickup hint**: where a fader has to travel before it takes over (the
   on-screen fader could show the hardware position as a tick).
4. **TAKE-armed and blackout lights**: `take` blinking while the draft differs
   (`DeckPanel.tsx::draftDiffers` would move into `state/`), `blackout` lit while dark.
5. **Per-show overlay and "this layer" ids** (`layer:<id>.opacity`), for a show whose
   row order changes. Machine-wide positional ids were chosen for now.
6. **More templates**: APC mini mk2 (RGB pads, other note numbers for the buttons),
   MPK mini, a knob unit (relative encoders need a new hardware kind).
7. **Button behaviours beyond press**: toggle / set-a-value on a fader target, a knob
   stepping through an option dial.
8. **A scripted end-to-end check** through a virtual port (see the runbook in the
   reference doc), if the mapper grows enough to need one.

Non-goals stay: MIDI as a modulation source in `scene.json` (engine work), MIDI clock,
OSC surfaces, several controllers at once.
