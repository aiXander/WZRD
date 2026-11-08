# Crowd

During a show, people scan a QR code and send an **idea** from a phone page with no login. A local **Conductor** runs one fresh AI agent, a **Maker**, per idea to compose a **piece**: a set of scene layers plus assets. Pieces take turns on the wall through an engine **feed**, shown by one ordinary scene layer, the **reader**. Three parts talk over HTTP, WebSocket and MCP only: `crowd/web` (Vercel), `crowd/conductor` (this Mac) and the engine (generic feeds, overlay, `--still`, documented in [render-engine.md](render-engine.md) §2.11–§2.13). Off means the Conductor isn't running and no scene has a reader; there is no build flag.

Vocabulary: **gig** (one event, one folder), **turn** (a piece's time on the wall), **wall queue**, **Gate** (coded checks at hand-in), **Console** (the operator's local page). Avoided on purpose: slot, lane, stage, job, which already mean something here. Open work: [crowd-live-gigs.md](../TODO/crowd-live-gigs.md).

## Where the code lives

**`crowd/conductor/crowd_conductor/`**

| File | Role |
|---|---|
| `fairness.py`, `wall.py` | Pure functions: which idea starts next; which piece plays next, the turn clock, replay order. Start here for behaviour. |
| `conductor.py` | Wires everything; `state()` is the Console's one read. |
| `actions.py` | Every operator verb as a function; `dispatch(verb, params)` backs `/api/action/<verb>`. |
| `dispatcher.py` | Applies fairness, `makers`, `horizon`, budgets, preflight state; the `Maker` interface (`async run(job) -> MakerResult`). |
| `scheduler.py` | Ties `wall` to `engine`: cue before turn end, `go` at turn end, re-cue on reconnect. Every turn change is `feed.go` with `mode: "black"` (`TURN_FADE`): over `fade_s` (the Console's "Fade through black between pieces") the old piece fades out, the wall holds black, the new one fades in. KILL stays a cut. |
| `engine.py` | WS client on :9123. `sync.py`: the cloud call. `hub.py`, `ledger.py`: hub jobs and per-piece spend. `surface.py`: the Maker's region map + `regions.md`, the phones' wall photo + traced outlines, QR image. |
| `store.py` | `gig.sqlite`, the only code that touches it. `settings.py`: `gig.yaml` + Console overrides. |
| `maker.py` | One `claude -p` per idea: exact flags, `runs/<idea>.jsonl`, the `system/init` check, classifying the end. Comments there hold the CLI's traps. |
| `maker_tools.py` | `crowd_status`, `crowd_layer`, `crowd_preview`, `crowd_submit`, `crowd_wait` at `/mcp/<run token>`; token → idea. |
| `archive.py` | Keeps every settled idea (not withdrawn) in the show: `<show>/crowd/<gig>/<MMDD-HHMM>-<title>-<id>/` = piece media (hard-linked), `piece.json` from the stored draft, `person/` images, `maker-log.jsonl`, `idea.json`, and each inline shader as an `effects/<id>/` library folder. Runs on every run end and, as a sweep, whenever the show is (re)loaded, so a crash or older night is caught up; never copies into `~/WZRD/effects` (audience-made shaders reach the picker only by hand). Pinned by `tests/test_archive.py`. |
| `gate.py`, `still.py` | Hand-in checks; `--still`, one at a time, under `nice`. |
| `console.py`, `console.html`, `preflight.py` | The local page (one file, no bundler) and the pre-show checks, each `{ok, detail, fix}`. |
| `logview.py` | The Makers' logs at `/log` (the card's Open log lands on `/log#<idea>`, opened): every idea with a run, newest start first, folded to who + prompt + input images + running time (ticks client-side from the server's `X-Now`). Unfolding fetches `/log/<idea>`: tool calls paired with results and durations, images inline, stream noise dropped, all stream text escaped. The list polls every 5 s; an open running job re-fetches. Raw stays at `/api/log/<idea>`. |
| `simulate.py`, `fakes.py` | A night on a compressed clock with fake engine, cloud and hub; its own 29 checks read the outcome from the outside. |

`scripts/`: `real_engine_check.py` (client + `add_reader` on a windowless engine, judged on pixels), `real_gate_check.py` (real hub, binary and engine), `real_maker_check.py` (one real Maker, **spends the Max window**), `console_dev.py` (the page on fakes), `windowless.py`.

**`crowd/web/`**: `src/app/g/[slug]` the page; `src/app/api/g/[slug]/*` the audience routes; `src/app/api/conductor/*` bearer-only; `src/lib/` the shared guards and schema. **`crowd/agent/`**: `maker.md`, `hand-phase.md`.

**Env.** Conductor: `CROWD_WEB_URL` (not stored anywhere: export it), `CROWD_CONDUCTOR_TOKEN` (in the untracked `crowd/web/.env.local`; the commands are in `crowd/CLAUDE.md`), `CROWD_ENGINE_URL`, `CROWD_HUB_URL`, `CROWD_DATA_ROOT`, `CROWD_GIGS_DIR`, `CROWD_CLAUDE`, `CROWD_RENDER_CORE`, `CROWD_EFFECTS_DIR`, `CROWD_TOOLS`, `CROWD_LOG`. Without a web URL and token the Conductor runs offline. Web: `DATABASE_URL`, `DATABASE_URL_UNPOOLED`, `BLOB_READ_WRITE_TOKEN`, `CROWD_COOKIE_SECRET`, `CROWD_CONDUCTOR_TOKEN`.

**Provisioned:** Vercel project `wzrd-crowd` (`fra1`, git-connected, root `crowd/web`), Neon project `wzrd-crowd` (Gigabrain org, Frankfurt), public Blob store `wzrd-crowd-media`. Preview URLs are SSO-protected, so phones need the production alias. CLI deploys from `crowd/web` fail: deploy by git push.

**Code comments cite decisions as D1–D12** from the original spec, whose text now lives here or in the code:

| Key | Topic | Now in |
|---|---|---|
| D1, D2, D3 | Cloud stack; phones polling one JSON; identity + fairness | "Why it's built this way"; `fairness.py` |
| D4 | Gig settings: `gig.yaml` seed, Console overrides | `settings.py` |
| D5, D5a | Fresh agent per idea, CLI flags and traps; Conductor internals | `maker.py`, this doc |
| D6 | What a Maker gets: surface kit, first prompt, recipes | `surface.py`, `maker.py`, `crowd/agent/maker.md` |
| D7 | Feeds, `--still`, overlay; arming | [render-engine.md](render-engine.md) §2.11–§2.13, this doc |
| D8, D9 | Gate; Console verbs | `gate.py`; `console.py`, `actions.py` |
| D10 | Queue and timing | `wall.py`, `dispatcher.py` |
| D11 | Web routes, sync contract, phone flow | `crowd/web/src/lib/contract.ts`, `src/app/api` |
| D12 | Safety, the Curator | "Before an open public gig" in the plan |

The full original text: `git show 297e3d1:docs/TODO/crowd-live-gigs.md`.

## Why it's built this way

- **Plain daemon, one fresh agent per idea.** One long session polling would fill its context and spend tokens on polling. Rejected.
- **Vercel + Neon + Blob, no inbound path to the wall Mac.** The Conductor makes one outbound call every ~2 s. Rejected: a tunnel (exposes the machine, ties phones to venue internet), a Modal API + Volume (more code, no CDN), images in Postgres. Phones upload straight to Blob because a Vercel Function body caps at 4.5 MB.
- **Phones poll one cached JSON** every ~3 s, cached 2 s at the CDN, holding all tickets by idea id. Times are absolute so phones count down locally. Rejected: websockets, SSE, Pusher, since nothing needs sub-second updates.
- **One fairness rule:** the next idea comes from the device with the fewest ideas started, ties to oldest; the order locks at `started_seq`. That gives newcomers priority and lets keen people stack without blocking anyone. No per-IP limit, because venue Wi-Fi puts everyone behind one address.
- **Makers run on Xander's Max login, an accepted risk** he was told about: Anthropic's terms limit that login to ordinary use, not requests on behalf of users. So no other agents on the account during a show, hitting a limit is not a Maker failure, and this gets revisited before an open public gig. There is no Anthropic API key.
- **Makers get limits by flag, not by trust:** `--strict-mcp-config`, `--tools ""`, an allow-list, `--setting-sources ""`, an empty cwd. They never get `upsert_layer`, `upsert_effect` or anything acting on the operator's draft or the shared effects library, and they compose in the Conductor's draft through `crowd_layer` so they don't re-type every shader. Audience text reaches a tool-bearing agent, so this holds even in a trusted room.
- **Render counts are told, not enforced.** `agent.renders` (default 5 keyframes, 4 video renders, 1 reroll per keyframe, 0 per video; settable in the Console) reaches the Maker on its `LIMITS` line. Only money is a hard stop (`piece_usd`): the hub runs the renders, so counting them per piece would mean the Conductor intercepting hub calls.
- **Makers get their craft from the hub, like any WZRD agent:** server instructions and `load_skill`, with `show_info` for the wall's reading. `maker.md` holds only what differs on a live night (audience safety, forms, turns, the loop, a table of where a skill's advice doesn't apply), so there is no second copy to keep in step. New craft goes in a skill. It costs tokens on the shared window: a story Maker reads about 60 % more than when `maker.md` inlined its recipes.
- **Arming is human.** Nothing reaches the wall unless the operator TAKEs a scene with a reader and arms the queue, and the first `feed.go` needs **Start**. The Console calls arming **Auto-play** (code, store key and verbs keep `armed` / `arm` / `disarm`): off, the piece on the wall loops and the clock stands, but **Skip** still works, because it is the operator's own move. Light adds up, so the operator pulls their own layers down by hand; no code touches them. If the Conductor dies the engine keeps looping the last piece: holding is the failure mode, never black.
- **A slow piece never stalls the wall.** Running dry is normal: replays are a fixed cycle, the piece off the wall longest first (`wall.replay_order`), deprioritized last, removed or switched off never. Not least-replayed first: that put a new or re-enabled piece back on every other turn until its count caught up with the others (seen live: a fresh piece alternating with each old one). Makers run only for the next `horizon` turns, so nobody pays for unseen pieces.
- **A new piece gets the floor, then joins the cycle** (`wall.Fresh`, the Console's "New pieces first", gig key `fresh:`): whoever sent it is probably at the wall, and on an unattended night nothing else would favour them. Three rules, each off on its own: its first turn aims for `linger_x` × the normal length while nothing else new is ready; then it is the **spotlight** (`wall.spotlight`: the newest piece shown, until a newer one plays or `window_min` passes) and comes back every `every`-th turn; and a ready new piece cuts a *replay* short after `cut_in_s`, at a loop's end. A new piece's own first turn is never cut below normal, so two people arriving together each get a full turn. The spotlight's returns are normal-length turns, so a quiet night doesn't loop one piece for minutes. The cut end (`wall.contested_length`) is computed from how far into the turn the new piece became ready (`Scheduler._contested_at`, memory only), not from the running clock: a target that moved with the clock would keep sliding past the cue and never go. The turn on the wall reports its stretched or cut length everywhere (`turn_len`), so phone ETAs follow. Tests and the rig run the plain cycle (fresh off); `test_wall.py` / `test_scheduler.py` pin the rules, and `crowd simulate` runs a night with them on ("a replay is cut short only for a new piece").
- **Console on localhost, not a hidden URL:** it must keep working when venue internet dies, and budgets stay on the machine.
- **The Console is one go-live spine, then the ideas, then folded settings.** Before Start, the top is a five-step checklist (Crowd layer in the draft, TAKE in the app, Arm, a piece ready, Start) ticked from `state()`, with only the next step's action lit; once a piece is on the wall that space becomes the wall view (time left, Hold/Skip, next up). Below is the floor: the **piece library** (wide, every finished piece as one row of a scrolling list with All / Active / Off filters, newest first; the row's controls wrap under it when the column is under 900 px, a container query) beside one narrow queue column (ready, being made, waiting, top to bottom, each card unfolding for full text, images and its actions). The queue is stacked rather than four side-by-side columns because most of a night three of those lists are empty, and an empty list should cost a line, not a screen. Health and money stay a quiet line in the top bar; only a real problem gets a coloured chip or a red band. Step 1's tick is the page's own memory (an `add_reader` reply, or `wall.reading`), because `state()` doesn't read the design leg: a reloaded page shows it unticked until the reader is live, and pressing it again is harmless (`already`). Operator copy says "Crowd layer"; code and RPC keep "reader".
- **Turns are whole loops.** A piece's loop is its longest clip's period as bound (trim, `rate`, twice for `bounce`), measured with ffprobe at hand-in and for any older piece at start (`loops.py`, `pieces.loop_s`: NULL unmeasured, 0 no clip). A turn plays the whole-loop count nearest its target (the operator's seconds, else the Maker's `turn_s` hint clamped to `turn_range_s`, else `turn_s`), at least one; the operator can set the count (`pieces.operator_loops`, verb `set_loops`, 1 to 99). A piece with no clip plays plain seconds. Clips of different lengths share no period, so the longest sets the turn. For the turn to end on a loop's end, turn changes go with `quantize: "now"` (not the bar) and a turn is n loops plus `0.2 × fade_s` (`scheduler.turn_tail_s`): in the black dip the engine starts the new piece 0.6 × `fade_s` after its go (its clips at their in point, its shader `time` at 0; render-engine.md §2.11), and the next go comes 0.4 × `fade_s` before its last loop ends, so the old piece is gone just as that loop ends. Hold or Auto-play off stop the clock while the clip keeps looping, so after one the swap no longer lands on a loop's end.
- **The piece library is curation, not a second queue.** Each row has an Active/Off switch and its own length: loops for a piece with a clip, seconds otherwise. Off is the
  same `pieces.removed` flag Remove sets, so every queue and replay path already honours it, but `set_active` leaves the idea's
  state and the person's phone alone, so it can be switched back; a piece switched off while on the wall plays out its turn
  (or Skip). The seconds (`pieces.operator_turn_s`, verb `set_turn`, 5 to 3600) beat the piece's own `turn_s` hint and are
  not clamped to `turn_range_s`: the hint is the Maker's guess, the operator's number is a decision. It applies to the turn
  on the wall at once. Remove stays for ideas not yet on the wall, where it also tells the person.
- **Sync has no cursor.** An idea with no `idea_state` row is re-sent until acknowledged, so a lost response can't lose one.

## Contract details beyond the plan

- **Web bodies:** `/gig` takes `{gig, public?, regions?, map_url?, state?}`, with `public` required to create; new gigs start `before`. `/asset` is multipart `gig` + `file` (png, jpeg, webp, 4 MB) → `{url}`. `/purge` takes `{gig}`. Sync 404s until `crowd gig push` has run.
- **The phone's wall:** `map_url` is the clean photo (`wall.jpg`: the pack's lit surface, else the dark one), never the Maker's `regions_map.png` with names burned in. Each `regions[]` entry adds `shape` (SVG path) and `at` (its name's point), both 0-1000 on each axis so they need no canvas size, biggest region first so small ones stack on top. `shape` rides in the 3 s state poll, about 1.2 KB gzipped for six regions: trace coarser (`surface.py::_GRID`) if a pack makes that grow. `crowd gig surface <slug> <show dir>` publishes these without a running Conductor, which otherwise pushes them once per surface build.
- **The phone page's look** is the GLITCH residency's "Chrome Signal" (from motherbrain's `glitch` world): near-black, Sixtyfour pixel display type with a magenta/cyan RGB split, Space Grotesk body, Space Mono HUD labels, scanlines and rare tears. Magenta means "yours" or "act", cyan is the wall's own signal. The wall photo is dimmed toward the palette so a tapped region lights in true colour; regions are picked on the photo itself (no list of names under it). Because Wake Lock keeps screens on, every looping animation is transform/opacity only, confined to small boxes (never full-screen), and off under `prefers-reduced-motion`. Component classes live in `@layer components` in `globals.css` so utilities still win.
- **Which show, and when the kit rebuilds:** `gig.yaml`'s `show:` names one show, or `follow` takes whichever the app has open (Makers stop only when none is). Every sync (2 s) stats the pack's files (`surface.py::surface_stamp`: the scene's pack dir, its files and `masks/`); a switched show, a rebuilt pack, new labels (`identity.json`) or a new surface crop rebuilds the kit and re-sends it to the phones, with no Console action. Scene edits don't count, so layer work never triggers a re-upload. Under `follow`, pieces already made for the previous show stay in the queue and replays: they target that show's region ids.
- **Names:** a person types a name before getting in, except on a closed gig. It can't be changed afterwards, so nobody trolls under a fresh name. It stays in `localStorage` per gig for 24 hours, not a cookie: a cookie would travel on every state poll. The ideas route still falls back to "Someone". **A name belongs to the first phone that sends under it** in the gig (case and spaces ignored; `lib/names.ts::assertNameFree`): the name screen asks `POST /api/g/<slug>/name` before letting a phone in, and the ideas route refuses a taken name with 409 `name_taken`, which sends that phone back to the name screen with its draft kept. Nothing is reserved at the name screen, so two phones that pick the same name before either sends find out on the later one's first send; no unique index, so no migration.
- **State JSON additions:** `gig.starts_at`, `gig.ends_at`, `last_call`, and `ideas[].stills` when closed.
- **Engine replies:** `feed.get` and `feeds` are `{<name>: {playing, cued, reading}}`. `feed.cue` → `{ok, name, id, warnings, ms}`. `feed.go` → `{ok, state: pending|now|playing}`. A failed cue can leave `cued` set; the scheduler skips that piece and overwrites it with the next cue.
- **Conductor additions:** verbs `resume`, `refresh_surface`, `set_active`, `set_turn`, `set_loops`; columns `ideas.inbox`, `rev`, `synced_rev`, `pieces.operator_turn_s`, `operator_loops`, `loop_s` (added on open to an older `gig.sqlite`, pinned by `test_a_gig_file_from_before_the_piece_library_opens_and_takes_a_set_time`). A removed idea or a failed cue becomes `failed`.

## Invariants and traps

- **The state route never sets or reads a cookie.** A `Set-Cookie` stops CDN caching and every phone's poll reaches the database. Pinned by `scripts/check-guards.mjs`.
- **Turn clock runs only while `reading`**, and nothing different to play means no `go`. Pinned in the `wall` tests.
- **An engine without `feed.*` burns nothing:** `feeds_ok` stays false and no piece is spent. Pinned by a Conductor test.
- **No loop dies quietly.** The five loops (engine, scheduler, dispatcher, sync, ledger) log an unexpected error and carry on: a dead Ledger would end every budget for the night, a dead engine client the wall's turns. Sync checks the hub and calls the cloud in separate tries, so a pack that breaks the kit build can't cut the phones off. A `spawn`ed task's error is logged as a `background_error` event. A Maker run that raises anything mid-stream stops its `claude` before the error goes on (`maker.py`), so no orphan keeps rendering next to the retry. Pinned by tests in `test_ledger.py`, `test_scheduler.py`, `test_sync.py`, `test_real_maker.py`.
- **Restart path:** a `making` row with no live run gets a fresh one and no attempt charged, after its jobs are cancelled (`test_restart.py`). A live orphan `claude -p` may still finish after a Conductor restart. `Conductor.stop()` deliberately leaves the store as a crash would.
- **Root `.gitignore` ignores `lib/`.** `crowd/web/.gitignore` re-includes `src/lib/`; lose that and the Vercel build fails.
- **`arm` refuses until regions are labelled,** because preflight checks labels. Unlabelled packs need the explicit override.
- **Double-tap race, accepted:** two simultaneous posts can both pass the cooldown. The button disables; there's no server guard.
- **Slug = URL, and the repo is public.** A committed `crowd/gigs/<slug>/` tells anyone reading GitHub how to reach the page. Accepted for a trusted-room show; revisit with the curator work before an open public gig.
- **Check every run's first event.** An invalid `--mcp-config` entry is skipped and the run still exits cleanly, and without `--strict-mcp-config` the account's claude.ai connectors leak in. `--bare` breaks the subscription login. Pinned by `tests/test_maker_stream.py`.
- **Infrastructure failure keeps the idea's place,** a Maker failure retries once. Submitted is success whatever else the stream says. The real usage-limit stream has never been observed; these signals come from docs, and an unrecognised `is_error` counts as infrastructure.
- **Use `~/.local/bin/claude`, not c11's wrapper:** the wrapper injects flags inside c11 and can't find the real binary with no PATH. Don't update the CLI on show day. A Finder launch has no PATH at all, hence `CROWD_CLAUDE`.
- **`loop_seam`:** the Gate refuses a clip whose status is `fail` with a jump of 20/255 or more, because `loop: "bounce"` fixes it for free. Tuned on TextureFlow clips and synthetic restarts; no real video-model clip (Pika or Kling) has been through it.
- **`wgsl.validate` only parses.** `--still` is what catches a missing return, so the Gate relies on it. `gpu_ms` can be null; gate on `total`.
- **Region ids are `region_N`; the real names are labels.** A preflight `claude` check is a real run, about $0.25 estimated, so a pass is kept 30 minutes.
- **Tests can't spend.** An autouse fixture in `tests/conftest.py` (`_no_real_spend`) points `CROWD_CLAUDE` at a binary that exits 97, and the hub and engine URLs at a port nothing listens on. A test that forgets its fake fails instead of falling through to the real `~/.local/bin/claude` and the hub's paid generators.
- **A paused Dispatcher needs `resume`,** and its alert stays until then. `resume` also ends a usage-limit wait (`infra_until`), because the real limit stream has never been seen and a misread one could stop Makers for days: its red line has the Resume button. Under a real limit the next run hits it at once and sets the wait again (one short run per Maker slot per press, the idea keeps its place, no attempt charged). An unrecognised `is_error` counts as infrastructure only once per signature, so a second one after a Resume charges an attempt.
- **The Console has no Origin check,** so a web page open in the same browser could POST to `/api/action/*`.
- **QR images need many pixels per module:** the overlay samples with a linear filter and no mipmaps, and the Live and Design monitors don't show it, only the projector and program view.

## Runbook

| What | What happens |
|---|---|
| Venue internet dies | Ready pieces keep playing; Makers can't reach Pika, Google or Claude, so replays carry the wall. Console keeps working; phones show the banner. |
| Conductor crash | Engine holds the last piece. Restart resumes from `gig.sqlite`. |
| Engine restart | Feeds are runtime-only: the Conductor re-cues and re-sends the overlay on reconnect. |
| Hub down | Dispatcher waits for `/api/hello`. A running hub keeps old code until restarted from its lamp. |
| Claude down or Max limit hit | Ideas wait and keep their place; the wall replays. Resume on the red line tries again now. |
| Hub's daily cap hit | Renders refused mid-show: raise it before a gig (default $20, global). |
| TAKE of a look with no reader, or a generator or `surfaceWarp` picked on the reader | The feed stops being read and the turn clock waits. Console shows it; "Add Crowd layer to draft" puts it back. |
| Operator opens another show | Dispatcher pauses, Console turns red. Feeds resume when the right show returns. |
| Bad piece | Skip or KILL, one click. Switch it Off in the library so it never replays. |
