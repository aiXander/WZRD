# Crowd

During a show, people scan a QR code and send an **idea** from a phone page with no login. A local **Conductor** runs one fresh AI agent, a **Maker**, per idea to compose a **piece**: a set of scene layers plus assets. Pieces take turns on the wall through an engine **feed**, shown by one ordinary scene layer, the **reader**. Three parts talk over HTTP, WebSocket and MCP only: `crowd/web` (Vercel), `crowd/conductor` (this Mac) and the engine (generic feeds, overlay, `--still`, documented in [render-engine.md](render-engine.md) §2.11–§2.13). Off means the Conductor isn't running and no scene has a reader; there is no build flag.

Built so far: the web, the Conductor's core against fakes and the real engine's RPC, and the first Maker draft. Real Maker runs, the Gate and the Console aren't built: [crowd-live-gigs.md](../TODO/crowd-live-gigs.md).

## Where the code lives

**`crowd/conductor/crowd_conductor/`**

| File | Role |
|---|---|
| `fairness.py`, `wall.py` | Pure functions: which idea starts next; which piece plays next, the turn clock, replay order. Start here for behaviour. |
| `conductor.py` | Wires everything; `state()` is the Console's one read. |
| `actions.py` | Every operator verb as a function; `dispatch(verb, params)` backs `/api/action/<verb>`. |
| `dispatcher.py` | Applies fairness, `makers`, `horizon`, budgets, preflight state; the `Maker` interface (`async run(job) -> MakerResult`). |
| `scheduler.py` | Ties `wall` to `engine`: cue before turn end, `go` at turn end, re-cue on reconnect. |
| `engine.py` | WS client on :9123. `sync.py`: the cloud call. `hub.py`, `ledger.py`: hub jobs and per-piece spend. `surface.py`: region map + `regions.md`, QR image. |
| `store.py` | `gig.sqlite`, the only code that touches it. `settings.py`: `gig.yaml` + Console overrides. |
| `simulate.py`, `fakes.py` | A night on a compressed clock with fake engine, cloud and hub; its own 29 checks read the outcome from the outside. |

`scripts/real_engine_check.py` runs the real `EngineClient` and `add_reader` against a windowless engine, judged on rendered pixels. **Plug-in points still empty:** `build_maker` in `maker.py`, `build_app(conductor, extra_routes)` with `/mcp/{token}` reserved, `preflight_checks.append(fn)`.

**`crowd/web/`**: `src/app/g/[slug]` the page; `src/app/api/g/[slug]/*` the audience routes; `src/app/api/conductor/*` bearer-only; `src/lib/` the shared guards and schema. **`crowd/agent/`**: `maker.md`, `hand-phase.md`.

**Env.** Conductor: `CROWD_WEB_URL`, `CROWD_CONDUCTOR_TOKEN` (in the untracked `crowd/web/.env.local`), `CROWD_ENGINE_URL`, `CROWD_HUB_URL`, `CROWD_DATA_ROOT`, `CROWD_GIGS_DIR`. Without a web URL and token the Conductor runs offline. Web: `DATABASE_URL`, `DATABASE_URL_UNPOOLED`, `BLOB_READ_WRITE_TOKEN`, `CROWD_COOKIE_SECRET`, `CROWD_CONDUCTOR_TOKEN`.

**Provisioned:** Vercel project `wzrd-crowd` (`fra1`, git-connected, root `crowd/web`), Neon project `wzrd-crowd` (Gigabrain org, Frankfurt), public Blob store `wzrd-crowd-media`. Preview URLs are SSO-protected, so phones need the production alias. CLI deploys from `crowd/web` fail: deploy by git push.

## Why it's built this way

- **Plain daemon, one fresh agent per idea.** One long session polling would fill its context and spend tokens on polling. Rejected.
- **Vercel + Neon + Blob, no inbound path to the wall Mac.** The Conductor makes one outbound call every ~2 s. Rejected: a tunnel (exposes the machine, ties phones to venue internet), a Modal API + Volume (more code, no CDN), images in Postgres. Phones upload straight to Blob because a Vercel Function body caps at 4.5 MB.
- **Phones poll one cached JSON** every ~3 s, cached 2 s at the CDN, holding all tickets by idea id. Times are absolute so phones count down locally. Rejected: websockets, SSE, Pusher, since nothing needs sub-second updates.
- **One fairness rule:** the next idea comes from the device with the fewest ideas started, ties to oldest; the order locks at `started_seq`. That gives newcomers priority and lets keen people stack without blocking anyone. No per-IP limit, because venue Wi-Fi puts everyone behind one address.
- **Console on localhost, not a hidden URL:** it must keep working when venue internet dies, and budgets stay on the machine.
- **Sync has no cursor.** An idea with no `idea_state` row is re-sent until acknowledged, so a lost response can't lose one.

## Contract details beyond the plan

- **Web bodies:** `/gig` takes `{gig, public?, regions?, map_url?, state?}`, with `public` required to create; new gigs start `before`. `/asset` is multipart `gig` + `file` (png, jpeg, webp, 4 MB) → `{url}`. `/purge` takes `{gig}`. Sync 404s until `crowd gig push` has run.
- **State JSON additions:** `gig.starts_at`, `gig.ends_at`, `last_call`, and `ideas[].stills` when closed.
- **Engine replies:** `feed.get` and `feeds` are `{<name>: {playing, cued, reading}}`. `feed.cue` → `{ok, name, id, warnings, ms}`. `feed.go` → `{ok, state: pending|now|playing}`. A failed cue can leave `cued` set; the scheduler skips that piece and overwrites it with the next cue.
- **Conductor additions:** verbs `resume` and `refresh_surface`; columns `ideas.inbox`, `rev`, `synced_rev`. A removed idea or a failed cue becomes `failed`.

## Invariants and traps

- **The state route never sets or reads a cookie.** A `Set-Cookie` stops CDN caching and every phone's poll reaches the database. Pinned by `scripts/check-guards.mjs`.
- **Turn clock runs only while `reading`**, and nothing different to play means no `go`. Pinned in the `wall` tests.
- **An engine without `feed.*` burns nothing:** `feeds_ok` stays false and no piece is spent. Pinned by a Conductor test.
- **Restart path:** a `making` row with no live run gets a fresh one and no attempt charged, after its jobs are cancelled (`test_restart.py`). A live orphan `claude -p` may still finish after a Conductor restart. `Conductor.stop()` deliberately leaves the store as a crash would.
- **Root `.gitignore` ignores `lib/`.** `crowd/web/.gitignore` re-includes `src/lib/`; lose that and the Vercel build fails.
- **`arm` refuses until regions are labelled,** because preflight checks labels. Unlabelled packs need the explicit override.
- **Double-tap race, accepted:** two simultaneous posts can both pass the cooldown. The button disables; there's no server guard.
- **Slug = URL, and the repo is public.** A committed `crowd/gigs/<slug>/` tells anyone reading GitHub how to reach the page. Accepted for a trusted-room show; revisit with the curator work before an open public gig.
- **QR images need many pixels per module:** the overlay samples with a linear filter and no mipmaps, and the Live and Design monitors don't show it, only the projector and program view.
