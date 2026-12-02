# WZRD — an AI-native VJ tool for projection mapping

WZRD is a VJ tool in the spirit of Resolume, built to be played by a human operator **and** an AI agent at the same time. At its core is a realtime engine written in Rust, driven from a full operator desk. Beside it runs an MCP server that lets an agent see what is on the wall, generate new material for it, write shaders, and edit the show with you.

![The Show room: the wall preview, clip decks per layer, masters and the FX stack](assets/screenshots/show-room.webp)

## What makes WZRD different

### A realtime engine with full operator control

The engine (`render-core/`, Rust + wgpu) composites the show at 60 Hz: each region of the surface is its own layer, with HAP/DXV clip playback, audio-reactive WGSL effects that hot-reload on save, and 100+ shipped effects and generators. The desk (`wzrd-app/`, Tauri + React) has what you expect from a VJ tool: clip decks per layer, an FX stack, masters, BPM, MIDI controller mapping, and a draft ("cue") beside the wall ("live"), so you build the next look while the projector plays the current one. Everything works without an agent; the agent is an extra pair of hands, never a dependency. The engine also runs headless from a `scene.json`.

### An agent that sees the show and works in it

The MCP server (`wzrd_mcp/`, the **hub**) connects Claude Code, Claude Desktop or any MCP client to the show open in the app. Through it the agent can:

- **See.** Read the scene (regions, layers, effects, live audio values), and look at any clip, shader, layer or the whole draft as a contact sheet, optionally simulated on the photographed surface to judge how the light lands on the real materials.
- **Write shaders.** Author new WGSL effects and generators that load straight into the running engine. Every edit comes back with compile diagnostics, a GPU-cost verdict and a thumbnail, so the agent iterates until it looks right. Finished shaders land in the operator's effect picker.
- **Edit the show.** Add layers, tune dials, name and group regions, all on the draft. Going live stays the operator's act: the wall only changes when you press **TAKE**.
- **Deliver.** Generated clips arrive as NEW tiles in a deck, ready to fire.

How to do each job well (prompt formulas, shader conventions, story and character workflows) lives in skills the agent loads on demand.

### Generative models, wired in

The agent drives hosted generators through the same server. Each needs its own API key ([API keys](#3-api-keys-optional)):

- **Nano Banana** (Google Gemini): keyframes painted onto the surface photo, and the segmentation maps show setup starts from.
- **Kling** (via FAL) and **Pika**: image → video, to turn keyframes into a story or a creature moving across the surface.
- **TextureFlow**: abstract looping textures, region fills and light that grows across the surface, shaped by the surface's own maps.

Free local tools work alongside them: cutting a generated clip down to just the light it adds, a character that walks the surface and passes behind nearer parts, and phone photos of drawings mapped back onto the spot where they were drawn.

### Show setup: one photo in, a mapped show out

The **Show setup** wizard starts from a single photo of the projection surface and builds everything the shaders and generators use. An AI segmentation map splits the surface into regions you name, merge, split and fix; each region is a target for layers and clips:

![Show setup, Regions step: the surface split into named regions (background, cloth, speakers, plant)](assets/screenshots/setup-regions.webp)

A depth model (Apple's Depth Pro 2, or MoGe-3) reads the surface's 3D shape, and four dials fit it into a depth map and a relief map:

![Show setup, Depth step: the depth map, the relief map and the range histogram](assets/screenshots/setup-depth.webp)

From the regions and depth, WZRD derives about fifteen **conditioning maps** of the surface: edges and line art, region outlines and distance fields, surface normals, depth contours, fine relief, how much light each spot reflects, and orders in which light can grow across it. Shaders read every one of them at runtime, so an effect can run parallax off the depth, rake light across the relief, trace lines along real edges or grow light through the regions. The generators take the same maps as input (`map:<id>`), so generated content follows the surface's shapes. The same steps also run as standalone Python modules (`wzrd/`).

---

## Platform

**macOS on Apple Silicon** is the platform WZRD is built and played on. The engine and the Python toolkit are written to stay portable to Linux + NVIDIA (`render-core` type-checks for Linux and Windows), but no one has built or run the app there yet. Two features are Apple-only today: frame interpolation ("Smooth", macOS 15.4+) and the default depth model's fast path (it also runs on CUDA).

## Install

### 1. Prerequisites

| Tool | Why | How (macOS) |
|---|---|---|
| Xcode Command Line Tools | compilers for Rust and Tauri | `xcode-select --install` |
| [uv](https://docs.astral.sh/uv/) | Python 3.10+ and its packages | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Rust via [rustup](https://rustup.rs) | the engine and the app shell | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh` — `rust-toolchain.toml` pins the version, rustup fetches it on the first build. Use rustup's `cargo`, not Homebrew's. |
| Node 20+ and [pnpm](https://pnpm.io) | the app's UI | `brew install node pnpm` |
| FFmpeg **with the `hap` encoder** | video I/O and making clips playable | `brew install ffmpeg-full && brew link --overwrite --force ffmpeg-full` (it is keg-only, so without the link there is no `ffmpeg` on your PATH; Homebrew's plain `ffmpeg` lacks `hap`, and `brew unlink ffmpeg` first if it is installed). Check: `ffmpeg -hide_banner -encoders \| grep hap` |

### 2. Clone and install

```bash
git clone https://github.com/aiXander/WZRD.git
cd WZRD
scripts/wzrd setup
```

`setup` checks the prerequisites, installs the Python toolkit and the app's packages, creates your `.env` (step 3), and puts two commands on your PATH (in `~/.local/bin`): **`wzrd-show`** and **`wzrd`**. Run it again after a pull that changes dependencies.

### 3. API keys (optional)

The app, the engine, show setup and every free tool work with **no keys at all**. Keys unlock the AI generators the agent uses; a generator whose key is missing returns an error naming it. Put them in `.env` (gitignored; a key already set in your shell wins).

| Key | Unlocks | Get one |
|---|---|---|
| `GEMINI_API_KEY` | `nano_banana` (images, segmentation maps in show setup) | [Google AI Studio](https://aistudio.google.com/apikey) |
| `FAL_KEY` | `kling_*` image → video | [fal.ai](https://fal.ai/dashboard/keys) |
| `PIKA_API_KEY` | `pika_h3_image_to_video` | [dev.pika.art](https://dev.pika.art/keys) (prepaid) |
| `VERTEX_API_KEY` + `GOOGLE_CLOUD_PROJECT` | fallback for `nano_banana` when `GEMINI_API_KEY` is unset | Google Cloud console |

Paid generators share a daily spend cap. **TextureFlow** (`texture_flow`: abstract looping textures and region fills) runs on a [Modal](https://modal.com) app deployed from a separate repo that isn't public yet, so it won't work out of the box.

### 4. Audio reactivity (optional)

The engine doesn't capture audio itself. Bass, mids, onsets and the like arrive over OSC on `127.0.0.1:9000` from the companion audio server, [Realtime_PyAudio_FFT](https://github.com/aiXander/Realtime_PyAudio_FFT). Clone it **next to this repo**:

```bash
cd ..   # the folder that holds WZRD
git clone https://github.com/aiXander/Realtime_PyAudio_FFT.git
```

The app starts it at every boot and stops it on close. It looks for the checkout next to WZRD (or in `~/GitHub`, `~/Developer`, `~/code`, `~/dev`, `~/src`, `~/projects`, `~/Documents/GitHub`); set `WZRD_AUDIO_DIR=/path/to/Realtime_PyAudio_FFT` if yours lives elsewhere, or `WZRD_AUDIO=0` to skip it. Without it, everything runs and audio drivers read 0.

---

## Run it

### The app

```bash
wzrd-show   # the app: start here, and play every show on it
wzrd        # the app in development mode (hot-reloading UI), for working on WZRD itself
```

The first `wzrd-show` compiles the app, which takes a while; after that it rebuilds only when the code changed. `wzrd help` lists the rest. Play real shows on `wzrd-show`, never on `wzrd`: the development build is much slower.

The first launch opens the **example show**, *fey*: a real facade with its surface photo, seven regions, a depth map, conditioning maps, a scene and two decks of generators, ready to play. It ships in `library/shows/fey/`; the app copies it to `projects/fey/` and opens that copy, so your edits never touch the tracked folder. After that the most recent show opens, or the one `WZRD_SCENE=path/to/scene.json` names. The **projector output starts off**: switch it on with the OUTPUT button in the top bar, or at boot with `WZRD_OUTPUT=window wzrd-show` (a window) or `WZRD_OUTPUT=display:1 wzrd-show` (fullscreen on a second display).

The rooms: **Studio** (`⌘0`: the media library and renders), **Show** (`⌘1`: decks, FX stack, masters), **Align** (`⌘3`: warp the output onto the real surface, once per venue) and **Debug** (`⌘4`). In the Show room, a clip tile's top half **fires** it on the wall, its bottom strip **cues** it on the draft, and **TAKE** sends the cues to the wall.

### Your own show

Project menu → **New show…** opens the **Show setup** wizard (the screenshots above):

1. **Show** — a name and the canvas size (fixed once chosen).
2. **Photos** — a photo of the surface with the projector showing white (**Project white** does that), one in ambient light, or both. A single daylight photo also works.
3. **Surface** — drag four corners onto the projector's light box (or let it snap to the light); the crop becomes the show's canvas.
4. **Segmentation** — an AI segmentation map of the surface in flat colours (`nano_banana`, needs `GEMINI_API_KEY`). No key: paint the map yourself (flat colours over the crop, in any image editor) and pick it with **Choose file…** in the Regions step, or **Skip** to play the whole canvas as one region.
5. **Regions** — name, merge, split and fill the regions; these ids are what layers and clips target.
6. **Depth** — a depth model reads the surface. The first run downloads it into a throwaway environment (a few minutes, ~1.4 GB). The default, Apple's Depth Pro 2, has **research-only weights**; MoGe-3 (MIT) is selectable.

A show is a folder under `projects/` (gitignored; move the root with `WZRD_PROJECTS_ROOT`). Clips, generated media and the media library (`~/WZRD/media`, `WZRD_MEDIA_ROOT`) never leave your machine, except that a local file passed to a FAL or Pika tool is uploaded to that vendor so its workers can read it.

### Headless engine

No UI: for quick shader iteration, or a show that runs from a file.

```bash
[ -d projects/fey ] || { mkdir -p projects && cp -R library/shows/fey projects/fey; }   # once, from the repo root (the app does this on first launch)
cd render-core
cargo run --release -- --scene ../projects/fey/scene.json --effects ../library/effects --windowed --no-osc
```

Play a copy, not `library/shows/fey/` itself: the engine writes `session.json` and `alignment.json` next to the scene.

- `--windowed` opens a window instead of borderless fullscreen; `--display 1` picks a monitor.
- `--no-osc` skips the audio server: clocks still tick, `audio.*` drivers return 0.
- `--ws-addr 127.0.0.1:9123` opens the control surface the agent tools talk to (the app always opens it).
- `--pack dir/`, `--effects dir/`, `--osc-addr`, `--frame-cap-hz`; `cargo run -- --help` lists them all.
- `--still --scene piece.json --at 0,2.5,5 --out out/` renders stills instead of opening a window.

WGSL under `<scene_dir>/effects/<name>/` and inline WGSL in the scene hot-reload the instant you save. `cargo build` doesn't put `render-core` on your PATH: launch it with `cargo run --` or `./target/release/render-core`.

---

## Working with an AI agent

The agent server (the **hub**) runs on `http://127.0.0.1:8787/mcp`. The app starts it; by hand it's `uv run python -m wzrd_mcp`. The agent always works on the show open in the app.

- **Claude Code:** the repo's `.mcp.json` registers it, so a Claude Code session opened in this folder connects as soon as the hub is up (if you started Claude first: `/mcp` → reconnect). Any other MCP client: point it at the same URL (Streamable HTTP).
- **Claude Desktop:** speaks stdio and spawns the server itself; see [Connecting Claude Desktop](#connecting-claude-desktop).

The agent's edits go to the **draft** (the design leg): they show in the Show room's preview, the wall is untouched until you hit **TAKE**, and they reach `scene.json` only when you click **✦ AI edit · ADOPT** in the top bar. Finished clips and shaders land as NEW tiles in a deck and in the effect picker; the agent never reorders or removes yours.

| Say | Tool | What comes back |
|---|---|---|
| "what's on the surface right now?" | `get_scene_context` | regions with labels and groups, layers, effects, live driver values |
| "call the big center region 'trunk'" | `set_labels` / `set_groups` | "the trunk" resolves from then on |
| "make the trunk pulse purple on the bass" | `upsert_layer` / `upsert_effect` | shader diagnostics, a perf verdict and a thumbnail of the draft, so the agent self-corrects |
| "show me what it looks like on the wall" | `view_media` | a contact sheet of a layer, a generator or the whole draft, optionally simulated on the real surface |

Workflows and prompt craft live in skills (`wzrd_mcp/skills/`) the agent loads on demand; the engine tools return `engine unreachable` if no engine is running on `ws://127.0.0.1:9123` (`WZRD_ENGINE_WS` overrides).

```bash
uv run python -m wzrd_mcp                # the hub: HTTP on 127.0.0.1:8787 (loopback only)
uv run python -m wzrd_mcp --port 8000    # another port
uv run python -m wzrd_mcp --stdio        # stdio, for clients that spawn the server
```

To browse the tools by hand: `npx @modelcontextprotocol/inspector`, transport **Streamable HTTP**, URL `http://127.0.0.1:8787/mcp`. Per-tool switches and timeouts are in `wzrd_mcp/tools_config.json`.

### Connecting Claude Desktop

Desktop launches local servers itself over stdio, so there's no server to start.

1. **Smoke-test stdio** from the repo root; expect one line of JSON with `"serverInfo":{"name":"WZRD"`:

   ```bash
   echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"probe","version":"1"}}}' \
     | uv run python -m wzrd_mcp --stdio
   ```

2. **Print your config block** (from the repo root; both paths must be absolute, because Desktop starts from Finder and never reads your shell profile):

   ```bash
   printf '{\n  "mcpServers": {\n    "wzrd": {\n      "command": "%s",\n      "args": ["--directory", "%s", "run", "python", "-m", "wzrd_mcp", "--stdio"]\n    }\n  }\n}\n' "$(which uv)" "$(pwd)"
   ```

3. **Paste it** via the macOS menu bar → Claude → Settings → Developer → Edit Config (`~/Library/Application Support/Claude/claude_desktop_config.json`), merged into any existing `mcpServers`. Then quit Desktop with ⌘Q and reopen it.

4. **Check** the **/** menu by the message box → Connectors: `wzrd` should list its tools.

| Symptom | Fix |
|---|---|
| Server missing after restart | `command` isn't absolute. Use the output of `which uv`. |
| Connects, then drops on the first tool call | something printed to stdout, which carries the protocol. Run the config's command by hand to see it. |
| Import errors | keep `--directory`: it's what makes `uv` use this repo's environment and `.env`. |
| Need the actual error | `tail -n 30 -f ~/Library/Logs/Claude/mcp-server-wzrd.log` |

Don't use Settings → Connectors → *Add custom connector*: it only takes remote `https` servers.

---

## Python toolkit

Every module runs standalone: `uv run python -m wzrd.<module> --help` (except `utils`, `throw` and `depth_worker`). The app's show setup drives the same code.

```bash
# Find the projector's light box in a photo of the lit surface
uv run python -m wzrd.detect photo.jpg -o cropped.png --margin 0.02 --aspect-ratio 16:9

# Lit (+ ambient) photo → rectified lit crop, dark surface, aligned ambient
uv run python -m wzrd.prepare_surface lit.jpg ambient.jpg --size 1376x768 -o surfaces/

# Darken a lit photo into a faint guide image for AI generation
uv run python -m wzrd.darken surface.jpg -o dark.png --max-brightness 0.25 --aspect 16:9

# A render of the surface (still or video) → only the light the projector must add
uv run python -m wzrd.subtract animation.mp4 background.png -o light.mp4 --threshold 10 --codec libx264

# Projector light → what the audience will see on this surface
uv run python -m wzrd.wall_model light.png --lit surface_lit.png --dark surface.png -o wall.jpg

# Segment into colour regions, then author the pack the engine plays
uv run python -m wzrd.islands segmentation.png -o regions/ --max-colors 6 --surface surface.png
uv run python -m wzrd.pack masks_dir/ --surface surface.png --tags tags.json -o pack/

# Any video → an engine-playable HAP clip
uv run python -m wzrd.clips clip.mp4 --codec hap_q
```

```python
import wzrd

light, mask, info = wzrd.subtract_background(generated, background, threshold=10, ramp=20, gamma=0.85)
wzrd.subtract_media("video_or_still.mp4", "background.png", "output.mp4", threshold=10, codec="libx264")
wzrd.simulate("light.mp4", wzrd.WallModel(lit="surface_lit.png", dark="surface.png"), "wall.mp4")
```

Subtraction tips: start `--threshold` low (5–10) and raise it if the background bleeds through; `--ramp` softens the cutoff; gamma below 1.0 brightens the extracted light.

---

## Tests and repo map

```bash
uv run python test.py --all            # smoke tests (paid APIs are faked); or a subset: test.py subtract mcp
cd wzrd-app && pnpm build              # type-check + build the UI
cd render-core && cargo test
```

| Path | What |
|---|---|
| `wzrd-app/` | the VJ desk: `src/` React UI, `src-tauri/` the Rust host. [README](wzrd-app/README.md) |
| `render-core/` | the engine and its WGSL (`src/shaders/`). [README](render-core/README.md) |
| `wzrd/` | the Python image/video toolkit |
| `wzrd_mcp/` | the agent server: tools, skills, the media library |
| `library/` | shipped content: effects, MIDI controller templates, prompt templates, recipes |
| `crowd/` | an optional add-on where an audience sends ideas from their phones (needs its own hosting; not covered here) |
| `docs/reference/` | how each part works, in depth (written for the agents that build WZRD, but readable) |

## License

WZRD is source-available under the [Functional Source License 1.1, Apache 2.0 future licence](LICENSE.md) (FSL-1.1-ALv2). You may use, modify and share it for any purpose, including paid gigs and shows, except offering it, or a product built on it, that competes commercially with WZRD. Two years after each version is released, that version also becomes available under the Apache License 2.0.
