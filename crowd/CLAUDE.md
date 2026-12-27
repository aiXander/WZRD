# crowd/

Crowd is an **add-on** to WZRD: during a show the audience sends ideas from a phone, a local Conductor runs one AI agent
(a Maker) per idea to compose a piece, and pieces take turns on the wall through an engine feed. Next steps and open work:
[`docs/TODO/crowd-live-gigs.md`](../docs/TODO/crowd-live-gigs.md). What's built and why: [`docs/reference/crowd.md`](../docs/reference/crowd.md).

## The blast radius

- **Live:** `crowd/web` deploys to production `wzrd-crowd.vercel.app` on any git push touching it, with its own Neon
  project and Blob store (never Zwerm's database: motherbrain's `.env` points at live prod). Ask before changing production data or env.
- **Paid or shared:** a real Maker (`real_maker_check.py`, `crowd conduct` with real ideas) spends Pika, Google and Modal (`texture_flow`) money, whichever of them the gig's `tools:` in `gig.yaml` turns on, and the shared Max window. Ask before a real run. Nothing but the operator's own arm + Start reaches the wall.
- **Free to run:** unit tests, `crowd simulate --fake-maker` and `console_dev.py` (fakes, temp data root), `real_engine_check.py`, `real_gate_check.py` (windowless, own port). Never send to the app's :9123.

## Layout

| Folder | What | Trap |
|---|---|---|
| `conductor/` | Local uv project, one asyncio process: wall logic, Makers, Gate, Console at `127.0.0.1:8790` | No imports from `wzrd` or `wzrd_mcp`: only HTTP, WS and MCP |
| `web/` | Next.js phone page, standalone pnpm app | `GET state` must never touch a cookie, or the CDN stops caching it and every phone hits the database |
| `agent/` | `maker.md` (the Maker's instructions) + `hand-phase.md` (tuning runbook) | Every word costs every Maker, on a shared Max window |
| `gigs/<slug>/` | Test gigs only. A real gig lives with its show, `projects/<show>/gigs/<slug>/` (gitignored): `gig.yaml` (seed settings) + `brief.md` (the night's direction, re-read per Maker). `paths.py::gig_folder` looks there first | The folder name is the public URL slug. Treat everything committed as public: no secrets, and a slug in git tells every reader how to reach the page |

## The rules

1. **The add-on rule.** Everything Crowd-specific stays in this folder, except a real gig's settings, which sit in its show folder as data WZRD never reads. WZRD never imports or names it, and works unchanged with it off. What goes in the engine is general-purpose.
2. **Audience text never goes through a shell**, and never reaches a tool-bearing agent as instructions.
3. **One writer per table:** the web writes ideas and withdrawals; the Conductor writes the snapshot and idea state. The Conductor never takes inbound calls.
4. **No agent promotes to the wall.** TAKE and arming stay human.

## Commands

```bash
make crowd                               # repo root: the Conductor for the night's gig, URL + token filled in, opens the Console in the browser (GIG=<slug> for another)
cd crowd/conductor
uv run python -m pytest -q && uv run ruff check
uv run crowd simulate --fake-maker       # a whole night on fakes, self-checking
# To reach the phone page (without these the Conductor runs offline and `gig push` refuses):
export CROWD_WEB_URL=https://wzrd-crowd.vercel.app
export CROWD_CONDUCTOR_TOKEN=$(grep '^CROWD_CONDUCTOR_TOKEN=' ../web/.env.local | cut -d= -f2- | tr -d '"')
uv run crowd conduct <slug>              # Console at http://127.0.0.1:8790
uv run crowd gig push <slug>             # publish gig.yaml's public: section, no redeploy
uv run crowd gig surface <slug> <show dir>   # the wall photo + regions on the phones, before the Conductor runs
uv run crowd gig state <slug> open|closed     # a collect gig (public.mode: collect): the page only takes in drawings for a later show
uv run crowd gig pull <slug>             # …and its drawings land in <gig folder>/drawings/<id>/ (photo.jpg + idea.json); withdrawn ones move to _withdrawn/
uv run crowd gig lights <slug>           # …and what was read off each photo goes to the hidden drawings page
uv run crowd gig purge <slug>            # delete the gig's blobs and rows
uv run python scripts/console_dev.py --port 8791   # the Console on fakes
uv run python ../../scripts/perf_lock.py run --label "crowd engine" -- uv run python scripts/real_engine_check.py

cd crowd/web
# Deploys by `git push` from the repo root, only when crowd/web changed. `vercel` from this folder fails (the project's root directory).
pnpm build && pnpm exec tsc --noEmit
pnpm exec drizzle-kit migrate            # DATABASE_URL_UNPOOLED from .env.local
node scripts/check-guards.mjs            # the route guards, against the deployment
node scripts/fake-conductor.mjs run --gig <test slug>
```

## Done means

Tests above pass; anything crossing a contract (feed RPC, sync, `still.json`) was run against the real other side at least once; `docs/reference/crowd.md` and the plan are current.
