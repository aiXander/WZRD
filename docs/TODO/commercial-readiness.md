# Commercial readiness — what a paying event needs from WZRD (open work)

> **Status: agent proposal, not agreed with Xander** (from his voice memo of 2026-11-08; not grilled). Business side
> (customers, prices, partners, licence): vault `WZRD/sales_strategy.md`. Only what constrains code is here.
> **Builds on, doesn't restate:** [crowd-live-gigs.md](crowd-live-gigs.md) "Before an open public gig" (Curator, the
> Max login, `allow_over_cap`, Console Origin check, public slug) and its "Beyond v1" list. Current Crowd behaviour:
> [crowd.md](../reference/crowd.md). Releasing it as open source to other VJs instead: [open-source.md](open-source.md).

## Why

Xander wants to sell WZRD to events and festivals through partners: first as a **managed night** (setup, the wall, the
QR, an operator), later as an **operator licence** where another VJ runs nights while the backend stays with Xander.
Open prompting by strangers gives slop most of the time (his estimate: ~80 %), so the product line is **the crowd
writes the story, the artist owns the look**. The packages below are what that needs from the software. Crowd's
add-on rule holds: CM1, CM2 and CM5 live in `crowd/` only.

## Proposed order

1. **CM2 and CM1** block any paid public night.
2. **CM4** is the checklist to clear before the first paid night.
3. **CM5** comes with the first client.
4. **CM3** only once a second operator is real.

## Work packages (proposed)

### CM1 — Prompting modes and style frames (`crowd/`)

- **A gig `mode`:** `open` (as built) · `guided` (proposed client default) · `approved` · artist-only (= the gig closed
  or the Conductor off; nothing new to build).
- **A style frame** is the gig's `brief.md` grown into a reusable, named set: palette, the surface's materials, which
  forms are allowed (the gig's `tools` list already does this), style recipes (`list_recipes`), prompt templates,
  reference and brand images, an avoid-list. A gig names one frame. A frame is something the artist designs once
  and reuses at the next gig, and something to sell.
- **The Curator** (spec in crowd-live-gigs.md "Before an open public gig") reads the frame. In `guided` mode it
  rewrites each idea into the frame before a Maker sees it, keeping the person's story, and returns a friendly reply.
- **`approved` mode:** a piece that passed the Gate waits for the operator's OK in the Console before it enters the wall
  queue. The library's Active/Off switch is the nearest existing control.
- Fold in "Beyond v1" #2 (open calls and acts) and #5 (rejection with a rewrite): both are about better input, not
  stricter output.
- **Gate:** record the share of pieces good enough to show unedited, per mode, in the crowd plan's "Measurements".

### CM2 — Makers off the personal Max login

Anthropic's terms limit the Max login to ordinary use (accepted risk for trusted rooms: [crowd.md](../reference/crowd.md)
"Why it's built this way"). A paid night needs an API key. Then Claude cost becomes real money per piece, so the
Ledger must count it toward `piece_usd` and `gig_usd`, not only the renders. Check `maker.py`'s flag traps with an API
key (e.g. `--bare` broke the subscription login; it may behave differently with a key).

### CM3 — A licensed operator who isn't Xander

The goal: another operator runs nights without Xander's keys or the repo, and every night is metered.

- **Paid generator calls behind a hosted gateway** that holds the keys and meters spend per operator and gig. Today the
  hub calls Google, Pika and FAL with keys from the operator's own `.env`. The parked cloud MCP deploy (backlog,
  "Revive the cloud MCP deploy") hosts the whole hub. That is a different, bigger thing.
- **`crowd/web`:** per-operator gigs and Conductor tokens. Today there is one `CROWD_CONDUCTOR_TOKEN`.
- **An installable, signed app build.** Today an operator builds from the repo.
- **A usage report per night** (ideas, pieces, spend) for billing.
- **No licence-key DRM** unless Xander asks: the hosted parts are the enforcement.

### CM4 — Reliability for a paying client (checklist, specs live elsewhere)

- The open bug "a layer goes dark and won't take fires" ([backlog.md](backlog.md)).
- E2, the post-swap probation window (on hold until Xander lifts it).
- Console Origin check, public slug, `allow_over_cap`, a short domain (crowd-live-gigs.md).
- **A fallback set per frame:** a few pre-made pieces, so a night opens with something on the wall and survives dead
  venue internet. Replays already carry the wall once pieces exist (crowd.md "Runbook").
- Setup day run by someone other than Xander: the `run-sheet` skill followed cold.
- **Depth model licence:** the default depth model, Depth Pro 2, has research-only weights. A paid night run by a
  licensed operator switches `wzrd/depth.py::default_backend` back to MoGe-3 (MIT) ([depth-pro-2.md](depth-pro-2.md)).

### CM5 — What the client takes home (`crowd/`)

- **Per-client phone-page skin.** The GLITCH restyle shows where the seam is (crowd.md "The phone page's look").
- **A souvenir gallery or after-movie from the archive** (`archive.py` already keeps every piece; "Beyond v1" #6).
- **A privacy notice on the phone page** for public EU events: it collects names and photos. Uploads are already
  deleted after 30 days.

## Open decisions (Xander)

| Decision | Proposal until he says otherwise |
|---|---|
| Default mode for client nights | `guided` |
| Where frames live (`crowd/frames/<name>/` vs `library/`) | `crowd/`, per the add-on rule |
| Build CM3's gateway before a second operator exists | No |
