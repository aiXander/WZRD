# LED link: what is still open

> For the gig on 21 Nov 2026. The link is built: while it is on, WZRD measures its live picture
> every frame and sends the wall's colours, light level and masters over OSC to the LED runner
> `ledctl` (contract C-LED v2). What remains needs a screen, the rig or the venue.
> Counterpart plans: `~/Documents/GitHub/animated_LED/docs/TODO/wzrd-input.md` (the Pi day) and
> `~/Documents/GitHub/Realtime_PyAudio_FFT/docs/TODO/audio-level.md` (the audio server's gig
> runbook). WZRD builds nothing for audio: one audio server on the Mac sends to both machines.
>
> **Settled by Xander (2026-11-13), do not reopen:** ~~"link on" persists across restarts~~
> (reversed by Xander 2026-11-23: every launch starts off, the lamp asks for the controller's IP;
> only the IP is saved, and "on" holds only within one run of the app; the same popover now
> runs the rig check that `scripts/rig_connect.sh` used to, see `operator-ui.md`);
> alignment test patterns never reach the LEDs; the link counts as demand for the live leg
> while the OUTPUT switch is off; master brightness and saturation travel to the LEDs (each
> switchable on the `ledctl` side); flashes reach the LEDs two ways (the shared audio onsets,
> and the contract's unsmoothed `level` at frame rate).

## Open: screen-bound checks (AFK block B39 in `afk-test-session.md`)

Not checkable without a visible app, so they wait for Xander's next AFK window:

- the link setting survives an app restart, a project switch and an engine restart;
- the lamp in the top bar follows the engine's `led` status;
- `ledctl`'s simulator follows the wall end to end from the real app;
- a TAKE with a 2 s fade made while the OUTPUT switch is off crossfades on the LEDs. This is
  the one code path the proof script cannot reach: `--bench` drives `Core::redraw`, and the
  stale-mix fix lives in `render_offscreen_frame`.

## Open: gates that need the rig and the venue

- **Rehearsal with the rig, before the gig:** the LEDs read as the wall's colours, a beat flash
  on the wall and on the LEDs land together, BLACKOUT darkens the room.
- **Venue network:** Mac and Pi on the phone hotspot. The Pi's address is typed in two places
  on the Mac: the LED lamp (port 9100), and the audio server's `osc.destinations` (port 9000).
- **Never built or run on Linux:** `led_out.rs` uses only core wgpu and std UDP, with no
  platform call, but rule 1 is unproven for it until a Linux build runs.

## Later, not for the gig

- Per-zone colours from the same 32 x 18 grid ("the left of the wall drives the LEDs on the
  left").
- 60 packets a second while the output is hidden (lower the 33 ms pace while the link is on).
- A reply from the Pi so the lamp can say "received".
- The same colour features as a driver source inside WZRD.

## Shipped

`render-core/src/led_out.rs` (link state, the two-pass colour tap with pooled readback, the
extractor, the `led-out` sender and `led-resolve` threads); `led.get` / `led.set` and the
`led` connectivity cell; the setting in `settings.json` (`wzrd-app/src-tauri/src/led.rs`); the
lamp (`LedLamp.tsx`, `state/ledOut.ts`); `scripts/led_link_check.py`; the `led-out` perf
scenario. The capture floor is 10 ms, not the first draft's 14: frame times on a 60 Hz output
jitter between 13 and 20 ms, and 14 ms dropped one frame in ten. Checked on the Mac against a
locally running `ledctl`: 60 colour packets a second, and the contract's five test pictures
read the same on both sides.

Done — see [reference/render-engine.md](../reference/render-engine.md) §2.15 (it owns contract
C-LED v2, the tap, the traps and the recipe for running `ledctl` beside WZRD) and
[reference/operator-ui.md](../reference/operator-ui.md) "The LED lamp".
