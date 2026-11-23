# wzrd-app — single-process control shell

The control surface that wraps `render-core` for humans — a Resolume-style
VJ desk. **Studio** (⌘0: the media library, renders) and one **Show** room
(⌘1: decks, FX stack, masters, the stage) that plays both legs, with
**Align** (⌘3, §2.8 output warp, a once-per-gig step) and **Debug** (⌘4) in
the ⚙ Setup menu, next to the per-project panel-layout lock. How it's organised and why:
[`../docs/reference/operator-ui.md`](../docs/reference/operator-ui.md).
The headless agent path
(`render-core --scene foo.json`, standalone binary) is unchanged; this shell
is purely additive.

Since the §5.6 two-deck landing (2026-07-12) the shell drives a **two-leg**
engine, and **the aim decides the leg**: a tile's top FIREs on the wall, its
bottom strip CUEs on the draft, and the aimed leg is the one the FX stack's
dials drive (cyan on a cue, red on the wall). A structural edit on a cue lands
on the *design* leg only (the projector keeps playing the live leg untouched
until TAKE); one on the wall plays at once and is written to the draft too. Masters deliberately write both legs. **TAKE**
(engine verb `promote`) crossfades the projector onto the
design content (bar-quantized by default) and copies the design tuning
live — what you previewed is what the crowd gets. **CLEAR** resets the draft
back to the wall (content + controls). New shaders entering design are pre-flight
probed; verdicts (green/yellow/red + predicted full-res p95) surface in the
Debug hot-reload history, with the A/B thresholds editable in Debug. Full
contract: `../docs/reference/render-engine.md` §2.6.

## Architecture (single-process since 2026-07-12)

```
┌──────────────────── wzrd-app process (Tauri) ────────────────────┐
│                                                                  │
│  React + TS webview ◀─Tauri invoke─▶ Rust commands (src-tauri/   │
│  (4 rooms, Monaco)                   rpc.rs) → rpc::dispatch     │
│      + native preview NSView *under*      │      (direct call)   │
│        the transparent webview            ▼                      │
│  engine-render thread: render_core::Core                         │
│    engine output window (wgpu) ───────────────▶ projector        │
│    native preview blit (same GPU device/composite)               │
│                                                                  │
│  WS server ws://127.0.0.1:9123 — same §3.11 dispatch, for        │
│  external MCP / remote operator clients only                     │
└──────────────────────────────────────────────────────────────────┘
```

The engine runs **in-process** as a library (app-collapse Steps 2–3;
current-state residue in `../docs/reference/render-engine.md` §1b): the
shell owns the engine output
window and a native preview view beneath the (transparent) webview —
`WZRD_PREVIEW=window` falls back to the old preview child window — and
drives `Core` on a render thread. Local UI calls skip the WS hop entirely; the WS server remains for
external clients.

## Dev workflow

```bash
wzrd          # = cd wzrd-app && pnpm tauri dev (on the PATH after `scripts/wzrd setup`)
```

No separate engine build step — `render-core` compiles in as a Cargo path
dependency. The scene path comes from `WZRD_SCENE` env var or
`--scene <path>` passed through to `wzrd-app`; with neither, the app opens
the most recently opened project (per-machine `settings.json` in the app
config dir), and on a first run the example show (`library/shows/fey`,
copied to `projects/fey`). Switch projects or restart a crashed engine from the TopBar
project menu — the engine re-roots in-process in a few hundred ms.
`uv run python wzrd-app/scripts/fixture_projects.py` (from the repo root)
builds two test projects with HAP clips for the project menu and the clip
grid. The projector output starts **off** — turn it on from the TopBar
OUTPUT pill; `WZRD_OUTPUT=window` or `WZRD_OUTPUT=display:<idx>` (older:
`WZRD_DISPLAY=<idx>`) turns it on at boot;
`WZRD_SPIKE=panic|device_loss` deliberately crashes the render thread ~5 s
in (crash-containment test hook).

The shell starts the audio feature server at every boot (the Rust binary in a
`Realtime_PyAudio_FFT` checkout, `engine/target/release/audio-server --no-fft`, built first) without opening its page; `WZRD_AUDIO=0`
opts out. The TopBar **Audio** lamp starts it if it isn't running and opens its page
in a new tab of the default browser. A server the app started is killed with it. Finding the checkout:
`WZRD_AUDIO_DIR`, else the folder linked from the lamp's popover (`audio_server_dir`
in `settings.json`), else the usual code folders. Log:
`~/WZRD/media/.wzrd/audio-server.log`.

## Driving it from a browser (dev)

With `pnpm tauri dev` running, open `http://localhost:1420` in Chrome: the
same UI talks to the engine's WebSocket plus the shell's debug-only HTTP
port (`src-tauri/src/devport.rs`, 127.0.0.1:9124, behind Vite's `/__shell`
proxy) for files, projects and clips — details in `operator-ui.md`,
"Browser bridge". Handy for
scripted UI testing and screenshots; the native preview is replaced by the
JPEG design feed there.

## Telemetry channels

Subscribed in-process off the engine's telemetry bus; relayed onto the
webview's `engine:telemetry` event as **batches** (an array of frames, at
most one emit per ~33 ms). The streaming channels (`preview`, `audio`,
`transport`, `drivers`, `frame_stats`, `perf`) flow only while a mounted
component demands them (`src/api/telemetryDemand.ts` →
`telemetry_demand`); see `docs/reference/operator-ui.md`.

| channel | rate | consumer |
|---|---|---|
| `preview` | ~15 fps | the JPEG stand-in for the native preview (browser mode, `WZRD_PREVIEW=window`): Show's stage, the surface map, Align's warp canvas |
| `hot_reload` | event | top-bar health + Debug history |
| `audio_freshness` | 1 Hz heartbeat + transitions | top-bar Audio dot |
| `fps` | 2 Hz | top-bar FPS + Debug render-stats |
| `frame_stats` | 2 Hz | Debug render-stats |
| `perf` | 2 Hz | Debug performance readout |
| `audio` | 30 Hz (when present) | no consumer demands it today |
| `transport` | 30 Hz | top-bar beat lamps + BPM; the row auto-pilot's 8-bar steps |
| `drivers` | 10 Hz | live values inside the dials (modulated params) + Debug |
| `masters` | on change | the masters panel, the deck panel's TAKE crossfade |
| `connectivity` | ad-hoc | Debug connectivity |
| `log` | ad-hoc | Debug log stream |
| `deck` | transitions + ~10 Hz while a fade ramps | TAKE progress, the two-leg state |
| `alignment` | boot + every accepted mutation + output resize | Align room (§2.8 document, output size, handle cap) |

Sticky channels (`hot_reload`, `audio_freshness`, `connectivity`, `fps`,
`masters`, `deck`, `alignment`) are replayed to new subscribers so a freshly-opened
webview shows the right pills immediately.
