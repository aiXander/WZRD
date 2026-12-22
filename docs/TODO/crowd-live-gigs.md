# Crowd — the audience paints the wall (open work)

> **Status: agreed with Xander (grilled 2026-11-02), being built. First show: Saturday 7 Nov 2026 at the chateau.**
> **Hard rule: read "The add-on rule" below before putting anything outside `crowd/`.**
> **Scope:** everything in this spec gets built for that show (Xander, 2026-11-02). There is no reduced fallback night.
>
> **Built (2026-11-03):** the whole loop in code: phone page, Conductor, real Makers, Gate, Console, feeds, `--still`, overlay,
> per-layer controls. How it works: [crowd.md](../reference/crowd.md); engine: [render-engine.md](../reference/render-engine.md) §2.11–§2.13.
> Local `main` is ahead of GitHub; nothing since the engine commit `297e3d1` has been pushed.
>
> **Direction agreed with Xander (2026-11-13), not built:** [crowd-row-piece-tiles.md](crowd-row-piece-tiles.md)
> moves playing the pieces from the Console onto the desk (pieces as deck tiles on the crowd row, the row's
> auto-play runs the turns, the Conductor delivers pieces and may adjust their settings, a turned-down crowd layer
> lets nothing through, a piece can be cued on PREVIEW before it goes live). Until it ships, the wall behaviour described here is what runs; it absorbs "Beyond v1"
> items 6, 9 and 12.

## Next steps (pick up here)

**Xander wants everything built before testing, so step 1 comes first.** Tuning then happens through the real pipeline.

1. ~~Rehearsal tooling (CR11)~~ **dropped** (Xander, 2026-11-04): he tests as the audience himself, through the real pipeline. Still open from "Found while building, not fixed yet": `upsert_layer`'s schema, the stale docs.
2. **Xander: cap.** Raise the hub's daily cap above the night's budget (default $20 against `budget.gig_usd` $100). Video is Pika H3 (Xander, 2026-11-04): `gig.yaml` lists `pika_h3_image_to_video`, not Kling, so `FAL_KEY` isn't needed; preflight checks `PIKA_API_KEY`.
3. ~~Publish the gig~~ **done 2026-11-04:** `gig push` ran, title "GLITCH the Chateau", open 4 Nov 18:00 → 8 Nov 09:00 for testing (tighten to show hours later), `show: follow` (the show open in the app; a switch re-sends the wall and regions to phones on its own). The gig's state is a separate switch: **Open** in the Console, or phones can't send. The phone page got the GLITCH restyle the same day; audience-facing copy calls the agent "WZRD".
4. **The real surface.** The regions have real labels, but `photo_lit` and `photo_ambient` are still the same daytime photo; the wizard wants a lit one with the projector on white. Decide there whether seven regions are enough: there's no "left tower" to name (see "The first surface"). A redone pack reaches Makers and phones on the next sync by itself (`show: follow`). The labels are now public: a tap on the phone's wall shows and copies them, so `facade_bright` and `facade_dark` need names people would say.
5. **A real story, Xander's go-ahead (it spends money and Max).** One Pika piece end to end. Never exercised for real: `crowd_wait` on a real job, `make_playable` with `wait=false`, a Pika clip through the Gate's `loop_seam` check, a real usage-limit stream.
6. **Tuning, on the wall.** `crowd/agent/hand-phase.md`: 5 ideas written by other people, `maker.md` counts as tuned when at least 3 are good enough unedited. `brief.md` is filled (2026-11-07: Room Service, GLITCH's last night, light context only, the idea leads); still open: every `[confirm]` on the wall, and the music once known. Record numbers under "Measurements", then set `makers`, `horizon`, turn length and `model` from them.
7. **On-screen and on-site checks.**
   - `docs/TODO/afk-test-session.md` blocks B14 (per-layer controls through the real shell) and B15 (a feed and the QR on the real output window). Nothing has run on a real window or projector.
   - The Console on the real screen, in the dark.
   - QR scanned on the wall from the farthest spot: pale flat stone, opacity below 1 lets the piece show through the dark squares. A code scans from about 10× its width, and each module should be about 5 projector pixels or more. `size` is a fraction of canvas width, so measure the projected width. The size sliders allow one that runs off the canvas.
   - A real iPhone: send with photos, Wake Lock while a ticket is active, Safari's WebP fallback. Test page: `https://wzrd-crowd.vercel.app/g/<slug>`, with `<slug>` from `CROWD_TEST_GIG` in the untracked `crowd/web/.env.local` (kept out of git; the repo is private, but the slug is the only lock on the page), and `node scripts/fake-conductor.mjs run --gig <slug>` running from `crowd/web`, or it shows the stale banner.
   - `feed-go` with Maker load running (`subtract_background`, `make_playable`, `--still` all run on this Mac). Only if it misses, lower `subtract_background`'s priority.
8. **Rehearsal on the real show,** then the show. No other agents on the Max account that night.

## Open decisions

| Decision | Default until Xander says otherwise |
|---|---|
| **Console Origin check.** Any web page open in the same browser could POST to `127.0.0.1:8790/api/action/*`, including KILL. Very unlikely in a trusted room; a few lines to fix. | Not built for 7 Nov. |
| **Slug in the repo.** `crowd/gigs/chateau-2026-11/` puts the phone page's URL in git, with no curator in place; the repo is private, so only people with access can find it. Real gigs now live in the gitignored `projects/<show>/gigs/`. | Accepted for a trusted room. Rename the folder before pushing to change it. |
| **MiniMax H3,** a second video model. It would be an ordinary hub tool with a `hosted-models.md` entry. Third-party listings put it on FAL at about $0.08/s at 768p and $0.16/s at 1080p, against Kling's $0.07/s, with an end frame. Confirm on FAL's page, and measure speed: that, not price, looks like the reason to add it. | Not built. Add only if Kling is too slow in step 5. |

## Measurements

Fill these from real runs, per form. They decide how much of a night is new pieces rather than replays. A turn is about a minute, so with `makers: 2` Makers will finish fewer pieces than the wall shows when stories cost several minutes of renders.

| Form | Time to ready | Render cost | Claude estimate | Max used | Wall-ready unedited? |
|---|---|---|---|---|---|
| Shader (1 run: the clock as an amber eye) | 281 s, 22 turns | $0 | $1.36 | `seven_day` 0.2 → 0.2, too coarse to read | Strong in stills; not seen on the wall |
| Story (keyframe + Pika + subtract + playable; 1 run on Opus 5.5: a face over the doorway, 5 s) | 193 s, 16 turns | ~$0.15 | $0.56 | | Passed the Gate and the preview; not seen on the wall |
| Keyframe + inline shader | | | | | |

List prices: Nano Banana 1K keyframe ~$0.05 and ~18–30 s; Kling $0.35 per 5 s, $0.70 per 10 s. A `check_claude` preflight costs about $0.25 estimated, so a pass is kept 30 minutes.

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
| Safety | Not in v1: no curator, and raw inputs are public immediately. Comes back before any open public gig (below). |
| The feed | Build the engine primitive in v1, no TAKE-based shortcut. |
| Quality | Full quality always; no drafts, no quality tiers. |
| Tools | The Maker picks per story, prompt and theme; no form is the default. Shaders are nice but limited, and the truly impressive animations will likely need a video model: Nano Banana keyframes + Kling start→end frames today, possibly MiniMax H3 too (see "Open decisions"). TextureFlow only for abstract vibes (it keeps a picture's colours and textures, never its content). A character that only needs to roam the building is a character walk (`walk_character`, in the gig's tools since 2026-11-07), not a chain of Pika clips. |
| The output | Multiple regions, clips and shaders composed into one scene that goes on the wall together. |
| Ideas per person | More than one allowed. Keen people must not block others; newcomers get priority. |
| Region names | Shown in the web UI so people can refer to them. Tap-to-place is optional. The agent must have the same names. |
| Budget | Xander sets limits on the Kling and Google API keys; WZRD must make spend easy to track. |
| Claude | Makers run on Xander's Max login, for the whole show. **Accepted risk** ([crowd.md](../reference/crowd.md)). No Anthropic API key. |
| Whole-piece effect | **Required before the first test.** The VJ must be able to put one effect over a whole piece. Built: the reader's own effect. |
| Active show | Landed: agents only see the show open in the app. |
| Add-on | Crowd is an add-on. WZRD must work unchanged with it off (see "The add-on rule"). |
| Wait target | None in v1. The agent does its best; timing gets optimized later. |
| Time per piece | One Console target (e.g. 60 s), rounded per piece to whole loops of its clip (2026-11-05; [crowd.md](../reference/crowd.md) "Turns are whole loops"). Then the queue advances. Makers aim for short clips (~10 s), not turn-length ones. |
| Between new pieces | Replay earlier pieces. Built: the Console's piece library switches any piece off or on and sets its own loop count (seconds for a piece with no clip); deprioritize and Play next stay; a new piece lingers, returns every few turns for a while and cuts replays short ([crowd.md](../reference/crowd.md) "A new piece gets the floor"). |
| Show flow | Xander VJs normally with the QR on the wall. Xander starts the first piece by hand from the Console and brings it up at the mixer; turns then advance on their own. In Crowd mode Xander mostly just adjusts effects and masters. |
| QR | An always-on overlay with a Console checkbox and x, y, size and opacity. |
| Defaults accepted | Maker model Sonnet at medium effort (Xander, 2026-11-04; the alias `sonnet`, always the newest, since 2026-12-22; `model` + `effort` in `gig.yaml`). No credit on the wall. Uploads deleted after 30 days, no permanent gallery. `*.vercel.app` to start. |
| Later, not v1 | Chain mode. Agent rejection. Modulation on one layer's dials inside a piece (dials, fader and mute are built). Copy a piece to the draft. |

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

- **`FAL_KEY` isn't in this machine's `.env`**, so Kling would fail; the gig uses Pika instead.
- **Skills name tools a Maker doesn't have.** `shader-craft` and `projection-story` send it to `upsert_effect` and `view_media(["layer:<id>"])`.
  `maker.md` says what replaces them; a Maker that burns turns on denied calls means that wording needs sharpening.
- **Accepted, no guard:** `allow_over_cap` is a render tool arg a Maker could set. The key limits are the hard stop and the
  Conductor stops a run at `piece_usd`, so a hub change isn't worth it for a trusted room. Revisit before an open public gig.
- **Accepted, no filter:** a piece's HAP clips land in the media library with every other render of this show, since
  Makers render against the open show (the INCOMING strip and its `library_incoming` command are gone; renders show in
  Studio). Any filter would be WZRD code that knows about Crowd.
- **A clip or generator played on the reader's row unbinds it** (`clips.ts::playClipInto` / `playGeneratorInto`: a deck
  click there, the Source card's Replace…, the picker's Generators tab, ✦), and TAKE then takes the feed off the wall.
  `reading` goes false and the Console says so; "Add reader to draft" puts it back. An effect added to the chain is
  safe, `surfaceWarp` included: the chain write keeps the feed on the first effect. Closed by D10 of
  [crowd-row-piece-tiles.md](crowd-row-piece-tiles.md).
- **Crowd renders share the render queues** with the operator's Studio renders. Reorder exists.
- **A piece's clip starts as its turn's fade starts**, so a story should open dark or quiet, or the fade eats its
  first second.
- **A Finder-launched process has no shell PATH.** `claude`, `uv` and `ffmpeg` need absolute paths. The Conductor defaults to `~/.local/bin/claude` (`CROWD_CLAUDE`).
- **A running hub keeps old code** until restarted from its lamp.
- **One Max window for the night.** Two Makers at once share the account's 5-hour window with everything else
  on it. In tuning, read the usage meter before and after each piece to learn how many pieces a window buys; if
  that is fewer than a night needs, set `model` to `sonnet` for shader and still pieces and keep Opus for stories.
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
- **Makers load the shared skills** instead of inlining recipes. The Nov 4 runs showed what that costs: a shader Maker loaded `shader-craft` + `live-engine` twice (~10k tokens), and denied calls to `set_params` and short tool names. `maker.md` now says each skill once, lists `set_params`, `add_to_deck`, `report_feedback` as not theirs, and the preview's 6-moment cap. Check on the next real runs that these stopped.
- **The `fallow` complexity gate flags `FeedPieces.tsx`** (`FeedLayerRow`, one arrow function), with no unit tests behind it. Other findings in that audit predate it.

## The first surface

**On `fey` now (`packs/main`, canvas 1376×768, depth map and conditioning maps made):** `roof`, `facade_bright`, `windows`, `doorway`, `clock`, `facade_dark`, `bushes`, ids `region_1`..`region_7`, no groups beyond `all`. Worth checking: the canvas is 16:9 while the facade is about 2.2:1 in the photo, so some frame goes to sky and gravel.

**A larger vocabulary, if six proves too few on the wall.** The building is a U-shaped courtyard facade with a central pavilion and wings angled forward:

| Group | Regions | Light behaviour |
|---|---|---|
| `centre` | `clock` (round face: an eye, a moon, a portal), `gable`, `pediment`, `door`, `brick_centre_l`, `brick_centre_r` | Pale stone is bright. Glass door is dead. |
| `dormers` | `dormer_1`…`dormer_4`, `dormer_tower`, `dormer_wing` | Natural row for sequences left to right. |
| `shutters` | one per window, ground floor | White: the brightest thing on the wall. Check whether they stay open at night, since closed shutters change the shapes. |
| `brick` | `brick_l`, `brick_r` | Red brick reflects warm light; cold colours die. Put this in `brief.md`. |
| `roof` | `roof_l`, `roof_r` | Dark slate, a huge area: needs strong, simple, large shapes. |
| `walls` + `tower` | `wall_l`, `wall_r`, `wing_l`, `tower_r` | Stone, good reflectors. |
| Void | sky, glass, plus gravel and café tables in the foreground | Sky takes no light; don't plan on it. |

## Before an open public gig

Not needed for a trusted room, required before anything open:

- **A Curator:** one tool-less vision call before an idea goes public or reaches a Maker: verdict, friendly reply, a rewritten idea to resend, raw inputs hidden until accepted, and a look at output frames in the Gate. Its slot is between `submitted` and `waiting`.
- **Revisit the Max login** ([crowd.md](../reference/crowd.md)), `allow_over_cap` on render tools, the Console Origin check, the public slug.
- Optionally a LAN bind with a token for the Console, to run it from a phone or give a helper moderation.

## Work packages

| Package | Status | What's left |
|---|---|---|
| CR0 Surface + keys | Regions named | `FAL_KEY`, hub cap, a lit photo. |
| CR1 Maker tuning | Runbook written; one shader piece made | Quality bar in step 6. |
| CR2 Active show, CR3 `--still`, CR4 Feeds, CR5 Overlay | Done | Never run on a real projector (B15). |
| CR6 App + per-layer controls | Done in a browser against a windowless engine | Block B14 through the real shell. |
| CR7 Conductor core, CR8 Makers + Gate, CR9 Console | Done | Real Kling story; Console on the real screen. |
| CR10 Web | Done | Real iPhone; first git-driven deploy. |
| **CR11 Rehearsal** | Tooling dropped | Xander rehearses as the audience on the real show. |

## How this meets the other plans

Checked against the roadmap, the toolbox, MIDI, perf, Studio and render-queue plans. Nothing has to change now. **A
reader is a normal layer, so anything built for layers reaches it for free. What's owed is at the feed's plan, because it
sits outside the legs.**

| Later work | Fit | Owed when it lands |
|---|---|---|
| Effect stack UI + `@bypass` (§5.15, toolbox T2): **built** (operator-ui.md "FX stack") | Whole-piece stacks with no feed code. | Paid: the chain write keeps the clip or feed on the first effect (`fxChain.ts`); feeds take `@bypass` on a layer or stage. |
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
   narrower `select`. Needs nothing new in the engine. **App trap:** a reader is a layer, so it has its own deck row and
   a deck click there replaces its `image` (`clips.ts::playClipInto`). Filing never targets it (no render is made for
   a reader's selector); a narrower reader on a region would be the first clip-capable layer on that region, so the
   filing rule (`deckRows.ts`) must skip readers first.
10. **Keep good shaders.** A ★ that moves a piece's inline shader into the shared effects library for later shows.
11. **Captions.** A nickname still on the wall, via the overlay.
12. **Modulation on one layer's dials inside a piece, and copy a piece to the draft.** Cut from v1 because Crowd mode is
    mostly hands-off. The copy is cheap since `piece.json` is already a scene file.
13. **A short domain.** Makes a less dense QR, which matters more now it's on the wall.
