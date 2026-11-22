# Hosted TextureFlow API — other VJs buy credits and render on Xander's Modal app

> **Status: agent proposal, not agreed with Xander** (asked for a plan 2026-11-22; not grilled). Part of the
> open-source path ([open-source.md](open-source.md), step OS2). The gateway is built and deployed from
> `textureflow-lab`, never from this repo (CLAUDE.md blast radius); this repo only gains a client backend.
> Current TextureFlow client, backends and queue: [textureflow.md](../reference/textureflow.md).

## Goal

A WZRD user with no Modal account sets `TEXTUREFLOW_BACKEND=hosted` + `TEXTUREFLOW_API_KEY`, and `texture_flow`
works exactly as it does for Xander: same args, same progress bar, same outputs, paid from prepaid credits.

## Shape

```
WZRD hub ──Bearer key──▶ gateway  (@modal.asgi_app in the textureflow app, CPU-only, always public URL)
                           auth → limits → reserve credits → TextureFlow.render.spawn → settle
payment provider ──signed webhook──▶ gateway: add credits
```

- **Wire contract = the local job server's v1** (`wzrd_mcp/textureflow_local.py` docstring): `GET /v1/health`,
  `POST /v1/render` (multipart), `GET /v1/jobs/{id}?wait=`, `/result`, `/files/{name}`, `POST /cancel`. Plus two
  additive routes: `GET /v1/spec` (the args spec `tf_spec.py` today reads from Modal directly) and
  `GET /v1/account` (balance, recent jobs, limits). `/v1/queue` and `/v1/queue/order` stay unimplemented (404 is
  already handled as "older server").
- **Progress** comes from the existing `textureflow-progress` Modal Dict, read gateway-side and returned by the
  long-poll; the client code path is the local backend's.
- **Outputs** served by the gateway (or short-lived signed URLs), deleted after a retention window (proposal: 24 h).

## Work packages

### H1 — Gateway skeleton (textureflow-lab)
FastAPI app beside the `TextureFlow` class: the v1 routes over `render.spawn` / `FunctionCall.from_id`, job ids
mapped to Modal call ids and owner key. One hard-coded test key. Done when the WZRD client renders through it.

### H2 — Keys and the credit ledger
- Keys: random 32-byte tokens shown once, stored as SHA-256 hashes; revocable; prefix `tfk_` so leak scanners
  catch them.
- Store: a small Postgres (Neon/Supabase) rather than `modal.Dict` — the ledger needs transactions.
- Ledger rows: `reserve` at submit (estimate from the render's steps/size, the same model as `tf_eta.py`, plus a
  margin), `settle` on finish from the container's measured GPU seconds, `refund` the difference or all of it on a
  failure or cancel before start. Balance never goes negative: refuse at submit.
- Price: credits per GPU-second, set above Modal's rate (`_TF_USD_PER_S` in `tools.py` is the current list price)
  to cover cold starts, failed jobs and payment fees.

### H3 — Limits (ship with H2, never later)
Per key: max concurrent jobs (proposal 2), submits per minute, max upload size, max frames/resolution per render.
A global daily GPU-spend kill switch on the gateway. Modal `max_containers` on the class as the hard ceiling.

### H4 — Payments
A merchant of record (Paddle or Lemon Squeezy) so EU VAT and card fraud are theirs. Checkout link → signed webhook
(verify the signature) → credits added. A tiny account page: sign in by email magic link, buy credits, create/revoke
keys, see usage.

### H5 — WZRD client (this repo)
- `TEXTUREFLOW_BACKEND=hosted` in `tools.py::_tf_backend`, reusing `textureflow_local.py` with a different
  URL/key (`TEXTUREFLOW_HOSTED_URL` default baked in, `TEXTUREFLOW_API_KEY`); rename the module's concept from
  "local" to "HTTP job server" where it touches both.
- `tf_spec.py` reads `/v1/spec` when hosted.
- `est_usd` from the gateway's reservation, so the hub's daily spend cap (`provenance.check_spend`) keeps working.
- Clear refusals: no key, 401, 402 out of credits (with the top-up URL), 429 limited.
- `test.py mcp`: one test against a faked gateway covering submit → progress → result and the 402 path.

### H6 — Before the first paying user
- Every model TextureFlow loads: licence allows commercial hosting (FLUX.1-dev-style non-commercial weights don't).
- Terms of use + privacy note (uploads are user images; retention stated).
- Abuse: log prompts/inputs per key for the retention window; key revocation tested.

## Security

New public, money-spending surface. Unauthenticated callers get only `/v1/health`. A leaked key can spend at most
its balance under its rate limits; the global kill switch caps a bug. Webhook without a valid signature is
rejected. Keys never in URLs or logs.

## Open decisions (Xander)

| Decision | Proposal until he says otherwise |
|---|---|
| Ledger store | Neon Postgres (free tier) |
| Payment provider | Lemon Squeezy (merchant of record, simple checkout links) |
| Price per GPU-second | ~2× Modal's rate to start |
| Free trial credits | A small amount per new account, enough for a few renders |
| Output retention | 24 h |
