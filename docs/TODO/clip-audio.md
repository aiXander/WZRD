# Clip audio — marked clips play their own sound on the live leg

> **Status: planned, after the November 2026 gigs.** Nothing built beyond
> the file format: since 2026-11-05 `wzrd/clips.py::encode_clip` keeps a
> source's first audio track in the `.mov` as PCM (`pcm_s16le`, the source's
> rate and channels). The engine still reads only the video track
> (`render-core/src/video.rs`, the `hdlr == "vide"` scan), so playback is
> unchanged. Clips made before that date are silent: re-run `make_playable`
> on the mp4 to get the sound back.

## What Xander wants

Some animations (Pika renders above all: they come with generated sound)
should play their sound through a speaker. **Most clips stay silent**,
generators and shaders always: sound is opt-in per clip. Audio reactivity is
unchanged: the audio feature server listens to a line-in fed from the DJ
mixer (record/booth out) or a mic next to the DJ speaker.

## Decisions (settled in chat, 2026-11-05)

| # | Decision | Why |
| --- | --- | --- |
| A1 | Sound is opt-in per clip; silent by default. | A show layers many clips at once, mostly looping; their soundtracks would pile up. |
| A2 | The clip `.mov` carries the audio as PCM (done). | What Resolume writes next to DXV; the player needs no AAC decoder; ~190 KB/s is noise next to DXV. |
| A3 | Only the **live** leg makes sound. | Design is the draft room; a draft must never be heard. |
| A4 | Not a general audio tool: no audio effects, VST, mixing desk, standalone audio files. | The survey's "WZRD isn't an audio tool" still holds outside a clip's own sound ([vj-tool-feature-survey.md](vj-tool-feature-survey.md)). |

## Design (proposed, open to change at build time)

**Where it plays: the engine** (`render-core/`), next to the clip decoder.
Only the engine knows each layer's playhead per frame (trim, `loop`/`bounce`,
`rate`, pause, seek, TAKE carry-over, deck switches: current contracts in
[render-engine.md](../reference/render-engine.md) §2.4 and the
`clip.transport` RPC). An app-side player would have to mirror all of that.
Rule 1 holds: use a portable output crate (e.g. `cpal`: CoreAudio on macOS,
ALSA/Pulse on Linux), no AppKit; headless `--still` / `--simulate` and the
perf gate never open an audio device.

1. **The flag.** A layer's clip binding gains an optional
   `"sound": true` (`params.image = {clip, …, sound}`); absent = silent, so
   old scenes load unchanged (rule 11: `parseScene`, `scene.rs`). The operator
   sets it per deck slot (`decks.json`), and playing the slot writes it into
   the layer, like the slot's other clip settings.
2. **Reading the audio.** Extend the `moov` scan to also take the first
   `soun` track's sample table (PCM only; any other codec = silent + one
   warning). Audio chunks are interleaved with video in the file; read them
   by offset like video samples.
3. **Sync: video is the master clock.** The audio thread follows the
   layer's playhead; it doesn't drive it. Drift past a small threshold (one
   video frame) → resync by skipping/padding; never retime video to audio.
   - `rate` ≠ 1: varispeed (resample, pitch moves with speed; a VJ expects
     that). Negative rate / the reverse half of `bounce`: play reversed or
     mute. Open question Q2.
   - Loop seam / trim seam / seek / clip switch: a few-ms crossfade, so
     no clicks.
   - Pause = silence; a deck switch fades the old clip's sound out.
4. **Level.** Clip gain × the layer's mix level (its opacity: whatever
   fades the picture also fades the sound) × a new
   **audio master** (a fader in Masters) × blackout = mute.
5. **Output settings (per machine, not per show).** Output device, audio
   master, and an **AV delay** in ms (the projector shows the image
   ~50–100 ms late; delay the sound to match). Engine RPC, e.g.
   `audio.output {device?, delay_ms?, volume?}` + a `devices` list; the app
   shows it in ⚙ Setup. If the device disappears: silent, warn once, keep
   rendering.
6. **UI.** A speaker toggle on the deck slot (only shown when the file has
   an audio track; `make_playable`'s result and the media library can report
   `audio: bool`), a level meter on the layer row while it sounds, the audio
   master fader.
7. **Perf.** Mixing runs on its own thread; the render thread never waits
   on it. New `perf::Stage` for the audio thread's CPU, and a perf scenario
   "clips-7 with 2 sounding" (rule 12) with `--update-baseline --reason`.

## Open questions (ask Xander before building)

- **Q1 — More than one sounding clip at once:** mix them all, or the newest
  sounding layer wins (others duck)? Recommendation: mix, the flag is rare.
- **Q2 — Reverse playback:** reversed audio or mute?
  Recommendation: mute on reverse (reversed speech is rarely wanted).
- **Q3 — Agents:** may an agent set `sound` on a design layer? It's
  harmless (design is silent; the operator's TAKE makes it audible).
  Recommendation: yes, same path as any other layer param.

## Rig note (not code)

If the clip sound is routed into the DJ mixer, the mixer's record/booth out
feeds that sound back into the audio feature server, so the shaders react
to the clip's soundtrack too. Want them to react to the DJ only → feed the
line-in from a point before the clip channel (a mic at the DJ speaker, with
the clip speaker elsewhere, or a mixer that sends a channel subset).

## Done when

A marked Pika clip on the live leg plays its sound in sync on the wall
(checked with a clap/flash test clip at the AV delay setting, an AFK runbook
block), loops without a click, fades with its layer, stays silent on design
and in every headless mode, and the perf gate passes.
