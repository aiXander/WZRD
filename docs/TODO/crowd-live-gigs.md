# Crowd — the audience paints the wall (spec)

> **Status: agreed with Xander (grilled 2026-11-02), being built. First show: Saturday 7 Nov 2026 at the chateau.**
> **Hard rule: read "The add-on rule" below before putting anything outside `crowd/`.**
> **Scope:** everything in this spec gets built for that show (Xander, 2026-11-02). There is no reduced fallback night.
>
> **Built (2026-11-03):** the whole loop in code: phone page, Conductor, real Makers, Gate, Console, feeds, `--still`, overlay,
> per-layer controls ([crowd.md](../reference/crowd.md); engine [render-engine.md](../reference/render-engine.md) §2.11–§2.13).
> **Open:** rehearsal tooling (`crowd simulate --rate`), then everything only the real wall can answer: keys + hub cap, Maker tuning
> on real ideas, a real Kling story, on-screen checks, iPhone, QR scan. Status per package: "Work packages" below.

## The idea

During a show, people scan a QR code and land on a phone page with no login. They send an **idea**: a prompt, images,
or both, and they can name parts of the building ("the tiger starts in the left tower, walks down to the door and
jumps to the right tower"). An AI agent turns it into a **piece**: a full composition across the surface, with several
regions, clips and shaders working together, activated in one go. Pieces wait in a public queue and take turns on the
wall through the native engine, so the VJ can modulate, tweak or kill them while they play. Everyone sees the queue,
their place in it with an ETA, and the raw inputs behind any piece. Each piece is an artwork made by a person and the
agent together.

The agent has the whole instrument: every region and group, keyframes and video, library effects, new shaders, audio
reactivity. **A piece is a scene fragment, not a video.**

## Settled with Xander

| Topic | Decision |
|---|---|
| First test | A small, low-stakes residency show on a chateau facade, with a trusted room. |
| Safety | Not in v1: no curator, and raw inputs are public immediately. Comes back before any open public gig (D12). |
| The feed | Build the engine primitive in v1, no TAKE-based shortcut. |
| Quality | Full quality always; no drafts, no quality tiers. |
| Tools | The Maker picks per story, prompt and theme; no form is the default. Shaders are nice but limited, and the truly impressive animations will likely need a video model: Nano Banana keyframes + Kling start→end frames today, possibly MiniMax H3 too (D6). TextureFlow only where inputs are abstract (shapes, logos as control inputs). |
| The output | Multiple regions, clips and shaders composed into one scene that goes on the wall together. |
| Ideas per person | More than one allowed. Keen people must not block others; newcomers get priority. |
| Region names | Shown in the web UI so people can refer to them. Tap-to-place is optional. The agent must have the same names. |
| Budget | Xander sets limits on the Kling and Google API keys; WZRD must make spend easy to track. |
| Claude | Makers run on Xander's Max login, for the whole show. **Accepted risk** (D5). No Anthropic API key. |
| Whole-piece effect | **Required before the first test.** The VJ must be able to put one effect over a whole piece (D7). |
| Active show | Landed: agents only see the show open in the app. |
| Add-on | Crowd is an add-on. WZRD must work unchanged with it off (see "The add-on rule"). |
| Wait target | None in v1. The agent does its best; timing gets optimized later. |
| Time per piece | One Console setting (e.g. 60 s). Each piece loops until it's up, then the queue advances. Makers aim for short clips (~10 s), not turn-length ones. |
| Between new pieces | Replay earlier pieces. The operator can remove or deprioritize pieces in the replay list and take over at any time. |
| Show flow | Xander VJs normally with the QR on the wall. Xander starts the first piece by hand from the Console and brings it up at the mixer; turns then advance on their own (D7). In Crowd mode Xander mostly just adjusts effects and masters. |
| QR | An always-on overlay with a Console checkbox and x, y, size and opacity (D7). |
| Defaults accepted | Maker model Opus 5.5. No credit on the wall. Uploads deleted after 30 days, no permanent gallery. `*.vercel.app` to start. |
| Later, not v1 | Chain mode. Agent rejection. Modulation on one layer's dials inside a piece. Copy a piece to the draft. |

## The add-on rule


**Xander's hard requirement: as little bespoke code in the WZRD engine as possible, and WZRD works fine with Crowd off.**

- **Everything specific to Crowd lives in `crowd/`.** It talks to WZRD only over HTTP, WebSocket and MCP. WZRD never
  imports from it or names it.
- **What goes in the engine is general-purpose.** Feeds, the overlay and `--still` know nothing about crowds, phones,
  pieces or queues, and each is useful without Crowd. Feed code sits in its own module.
- **Reach for an existing control first.** The whole-piece fader, mute and effect are the reader layer's own. Queue, replay and fairness logic stays in
  the Conductor.
- **Off means:** the Conductor isn't running and no scene has a reader. No build flag and no scene-level switch: a
  reader is just a layer, so opt-in costs nothing to carry.

**Acceptance test:** with `crowd/` deleted and an existing show open, the engine, app and tests behave as before, and
existing perf baselines pass without an update. Feed costs get their own new scenarios.

## Traps already known

- **`FAL_KEY` isn't in this machine's `.env`** (checked), so every Kling call fails until it's added.
- **Skills name tools a Maker doesn't have.** `shader-craft` and `projection-story` send it to `upsert_effect` and `get_preview`.
  `maker.md` must say what replaces them (`crowd_layer`, `crowd_preview`), or Makers burn turns on denied calls.
- **Accepted, no guard:** `allow_over_cap` is a render tool arg a Maker could set. The key limits are the hard stop and the
  Conductor stops a run at `piece_usd`, so a hub change isn't worth it for a trusted room. Revisit with D12.
- **Accepted, no filter:** a piece's HAP clips show up in the INCOMING strip (`library_incoming`, every playable render of
  this show), since Makers render against the open show. In Crowd mode that strip is rarely in use, and any filter would
  be WZRD code that knows about Crowd.
- **Picking the wrong effect unbinds a reader.** `switchLayerEffect` keeps `image` across clip effects, but an effect with no
  clip input (a generator) or one with a surface default (`surfaceWarp`) drops it, and TAKE then takes the feed off the
  wall. `reading` goes false and the Console says so; "Add reader to draft" puts it back.
- **Crowd renders share the render queues** with the operator's Studio renders. Reorder exists.
- **A piece's clip starts as its turn's fade starts**, so a story should open dark or quiet, or the fade eats its
  first second.
- **A Finder-launched process has no shell PATH.** `claude`, `uv` and `ffmpeg` need absolute paths; here `claude`
  resolves into the c11 app bundle. A Conductor setting.
- **A running hub keeps old code** until restarted from its lamp.
- **One Max window for the night.** Two Opus 5.5 Makers at once share the account's 5-hour window with everything else
  on it. In the hand phase, read the usage meter before and after each piece to learn how many pieces a window buys; if
  that is fewer than a night needs, set `model` to Sonnet 5.5 for shader and still pieces and keep Opus for stories.
- **Input files are untrusted.** Validate and re-encode downloaded images with Pillow before a Maker sees them.
- **Perf rule:** feed code is under `render-core/`, so the quick gate plus the new scenarios apply.

## Found while building, not fixed yet

- **`turn_range_s` starts at 30,** so a 10 s "one-pass" story still loops. `maker.md` therefore demands a clean restart on every clip.
- **Claude Code runs non-read-only MCP calls one at a time,** so blocking renders in one message don't parallelise: `wait=false` everywhere but the slowest.
- **A region's `shape` comes from `surface_lit`,** so region keyframes and subtraction run on a lit photo. Tune on the wall.
- **`upsert_layer`'s schema says `effect` is a string,** though an inline object passes. Widen it.
- **Stale docs:** `video-prompting` says to subtract against the start frame, which has the subject baked in (use the surface); the `texture_flow` `backend` doc says a dead desktop fails fast, while the queue holds it as `waiting_backend`; `hosted-models.md` and the `fal_tools` / `google_tools` docstrings say outputs go to the project, not the library.
- **`gpu.stages` telemetry always reads 0** (`collect_frame` order). Existing bug.
- **Usage gauge:** only `seven_day` appeared in the real stream, once per run and coarse, so the "5h" gauge may stay empty and per-piece usage won't show.
- **A silent audio input** fails preflight, but Makers still get `AUDIO: live`, because only freshness is watched.
- **`crowd simulate` doesn't load `gig.yaml`,** so a real gig file's parse bug can't show there (one already did: YAML reads `on:` as `True`). Rehearsal must run the real file.
- **A reader aimed by hand at a region or group** becomes a clip layer on a deck click. The Console's `all` reader is immune.
- **`maker.md` is at 2,645+ words,** over its 2,500 target.

## The first surface (proposal; the real list is made on site in the show-setup wizard)

A U-shaped courtyard facade with a central pavilion and wings angled forward. Regions that would give a Maker a real
vocabulary:

| Group | Regions | Light behaviour |
|---|---|---|
| `centre` | `clock` (round face, its own region: an eye, a moon, a portal), `gable`, `pediment`, `door`, `brick_centre_l`, `brick_centre_r` | Pale stone is bright. Glass door is dead. |
| `dormers` | `dormer_1`…`dormer_4`, `dormer_tower`, `dormer_wing` | Natural row for sequences left to right. |
| `shutters` | one per window, ground floor | White: the brightest thing on the wall. Check whether they stay open at night, since closed shutters change the shapes. |
| `brick` | `brick_l`, `brick_r` | Red brick reflects warm light; cold colours die. Put this in `brief.md`. |
| `roof` | `roof_l`, `roof_r` | Dark slate, a huge area: needs strong, simple, large shapes. |
| `walls` + `tower` | `wall_l`, `wall_r`, `wing_l`, `tower_r` | Stone, good reflectors. |
| Void | sky, glass, plus gravel and café tables in the foreground | Sky takes no light; don't plan on it. |

Worth checking on site: the show's canvas is already locked at 1376×768 (16:9) while the facade is about 2.2:1 in the
photo, so some frame goes to sky and gravel. The only photo pinned is a daytime one; the wizard wants a lit one with
the projector on white.

## Order of work (dependencies, not dates)

Xander chose to build everything first and test after (2026-11-03), so tuning happens through the real pipeline: `crowd/agent/hand-phase.md`.

1. Rehearsal tooling: `crowd simulate --rate N` through the real web and engine, with the real `gig.yaml`, and the small fixes above.
2. **Keys + cap:** add `FAL_KEY`, raise the hub's daily cap above the night's budget.
3. **A real story:** one Kling piece end to end. Nothing has exercised `crowd_wait` on a real job, `to_hap` with `wait=false`, or the real usage-limit stream.
4. **Tuning:** 5 ideas written by other people; `maker.md` counts as tuned when at least 3 are good enough for the wall unedited. Set `makers`, `horizon` and turn length from the measured time and Max usage per form.
5. **On the wall:** `docs/TODO/afk-test-session.md` block B14 (per-layer controls through the real shell), QR scan from the farthest spot, brief filled in, real iPhone send.

## Work packages

Each is one agent's job; split or merge freely. `Needs` means the contract, not the finished code, except where marked.

| Package | Status | What's left |
|---|---|---|
| CR0 Surface + keys | Regions named | `FAL_KEY` (missing from `.env`), hub cap. Six regions is a small vocabulary: no "left tower". |
| CR1 Maker tuning | Runbook written; one shader piece made | Quality bar above. |
| CR2 Active show, CR3 `--still`, CR4 Feeds, CR5 Overlay | Done | Never run on a real projector. |
| CR6 App + per-layer controls | Done in a browser against a windowless engine | Block B14 through the real shell. |
| CR7 Conductor core, CR8 Makers + Gate, CR9 Console | Done | Real Kling story; Console on the real screen. |
| CR10 Web | Done | Real iPhone; first git-driven deploy. |
| **CR11 Rehearsal** | **Open** | `crowd simulate --rate`; all of the above on the real show. |

## How this meets the other plans

Checked against the roadmap, the toolbox, MIDI, perf, Studio and render-queue plans. Nothing has to change now. **A
reader is a normal layer, so anything built for layers reaches it for free. What's owed is at the feed's plan, because it
sits outside the legs.**

| Later work | Fit | Owed when it lands |
|---|---|---|
| Effect stack UI + `@bypass` (§5.15, toolbox T2) | Whole-piece stacks with no feed code. | The stack UI's "add a filter" must move `image` down to stage 0, for a clip as well as a feed. |
| Feedback (§5.16) | `feedback: true` on the reader gives whole-piece trails, with history per leg. Inside a piece it's per plan, cleared by a new piece. | A retiring plan must keep its feedback running through the fade. |
| Global `post` (§5.16) | Runs over each leg's composite, so it covers the reader too, and its dark-stays-dark clip is the reader's own mask. A piece can't carry `post`: the Conductor writes only `layers`. | To let a piece carry one, apply `post` per plan rather than per leg. |
| TAKE transitions (§5.17) | Both legs hold the same picture, so a region cascade animates only what really differs. | Nothing. A shader transition **between pieces** is new work: a fade draws both into one target, a wipe needs two. |
| Probation window (§5.11, on hold) | The Gate's cost check stays the first net. | `feed.go` must count as a swap, or a heavy piece gets blamed on the last TAKE. Revert = the Conductor skips. |
| Recovery contract (§5.11) | Scene, faders and masters restore as usual; the reader reads nothing until the Conductor re-cues. | Nothing. |
| Engine-side auto-pilot (T6) | A look with no reader pauses the queue, as for a human. | Nothing. Looks meant for Crowd need a reader. |
| Look recall that spares chosen layers (feature survey) | A per-layer hold would stop a recall dropping the reader, and is the proper fix if that keeps biting. | Nothing. |
| Layer object, per-region intensity (§5.7) | A merged reader still draws one pass per region with its own slice, so a per-pass gain reaches a piece. | Build it per pass, not per layer. Chases across regions (survey) get the same seam. |
| `#import` (§5.5) | Inline shaders and `--still` get it through the effects dir. | Nothing. |
| MIDI (on hold) | `binding:<id>.opacity` and the mixer's positions work on a reader. | "Add reader to draft" appends the reader last, so positional mappings don't shift. Layers inside a piece aren't mappable. |
| Per-layer profile (perf PM4), adaptive frame cap (§5.8) | `perf.profile` is per leg; the cap counts clock-driven layers. | Add feeds to both, or a piece goes unprofiled and a wall showing only a reader reads as static. |
| Studio, decks, Save as, Relink | The `feed` key is no file path, and `all` has no deck row, so a deck click can't overwrite the reader. | Nothing. |
| Agent chat (toolbox phase 7), authoring tools | Agents see the reader in the draft and can't promote; `_fmt_param` prints it raw. | Nothing. |

## Beyond v1

Ranked by what a night would gain. Each uses something that exists.

1. **Timed cues inside a piece.** Layers that enter at set moments ("the tower lights, then the clock, then the door"),
   sent by the Conductor as a sequence of feed updates. The natural next step for choreography across regions, and the
   engine's docs already treat cues as external (§2.1).
2. **Open calls and acts.** The brief has acts ("the forest burns") and the phone shows the current call to the room, so
   a night has an arc and the agent prompts people as well as listening to them.
3. **Riff.** A button on any piece opens the composer with its inputs. Shows lineage. How people learn from each other.
4. **Operator whisper.** One line to a queued piece ("colder, less busy"), sending it back to its Maker.
5. **Agent rejection with a rewrite.** The Maker or Curator says "not tonight, try this", with one-tap resend.
6. **Encore + souvenir.** ★ kept pieces fill the replay list first, and go into a "Crowd" deck; a permanent gallery with
   stills or a phone recording.
7. **Chain mode.** Each piece starts from the last one's final frame (`extract_frames` "last" → Kling), so the wall
   morphs through the night. Renders go serial. Maybe.
8. **Tap to place.** Tap a spot on the map to mark where a thing starts; sent as coordinates in the idea.
9. **Several feeds at once.** Ideas sharing the wall, each owning part of the building: one reader per feed, each with a
   narrower `select`. Needs nothing new in the engine. **App trap:** a reader on a region or group sits on a deck row, so
   a deck click replaces its `image` (`clips.ts`); `playClipOn`'s row logic must skip readers first.
10. **Keep good shaders.** A ★ that moves a piece's inline shader into the shared effects library for later shows.
11. **Captions.** A nickname still on the wall, via the overlay.
12. **Modulation on one layer's dials inside a piece, and copy a piece to the draft.** Cut from v1 because Crowd mode is
    mostly hands-off. The copy is cheap since `piece.json` is already a scene file.
13. **A short domain.** Makes a less dense QR, which matters more now it's on the wall.
