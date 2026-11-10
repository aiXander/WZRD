# Tuning the Maker on the real wall

Tuning happens after the build, through the real pipeline: an ordinary `crowd conduct`, real ideas from the phone page, a real `claude -p` per idea, the Gate, the feed. Nobody plays the Maker by hand on the operator's draft. It answers one question: does an agent compose something beautiful on this wall, at a bearable cost? Outputs: a tuned `maker.md` and `brief.md`, the log below, and how each form reads on the wall.

## Before the first idea

- The gig's show (`agent.show` in its `gig.yaml`) is open in the app, its pack has real labels, the projector is aligned. The hub lamp is on.
- The video tool's key is in `.env` (`PIKA_API_KEY` for Pika, `FAL_KEY` for Kling; preflight checks whichever the gig's `tools:` use; Nano Banana's is `GEMINI_API_KEY`, else the hub's fallback `VERTEX_API_KEY`, which preflight can only see is set) and the hub restarted since. The hub's daily cap is above the night's budget (`/api/spend`, default $20).
- Audio server on if you want `AUDIO: live`. No other agents on the Max account, or the usage reading means nothing.
- 5 ideas written by other people, typed on the phone page by them or pasted exactly as written.

## Start

```bash
cd crowd/conductor
uv run crowd conduct chateau-2026-11     # Console at http://127.0.0.1:8790
```

In the Console: run preflight, fix what's red, **Add reader to draft**. TAKE in the app. Arm. Send the ideas one at a time, with Makers at once set to 1, so each piece gets its own usage reading. **Start** when the first piece is ready.

## During and after

Don't help and don't edit. The stills reach the Console as soon as the Gate passes, and the piece reaches the wall on its turn. Look at the stills first, then at the wall from where the audience will stand, through at least one restart, with music if the piece listens. Then fill in the log.

| Idea | Form used | Time to `ready` | Turns | Render cost | Max usage before → after | Gate refusals | Wall-ready unedited? | What it got wrong |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

- **Render cost:** the Console's ledger, per piece.
- **Max usage:** the Console's gauge, which is the latest `rate_limit_event` per window. It moves in coarse steps, so read it over a few ideas rather than per piece if one piece doesn't move it.
- **Time and turns**, with the Claude cost estimate (on Max an estimate rather than a bill):

  ```bash
  sqlite3 ~/WZRD/media/crowd/chateau-2026-11/gig.sqlite \
    "select idea, attempt, outcome, turns, round(claude_usd, 2), round(ended - started) from runs order by id"
  ```

- **What it did:** `~/WZRD/media/crowd/chateau-2026-11/runs/<idea>.jsonl` is the whole stream. Denied tool calls, renders it repeated and Gate refusals show there, and each is a line of `maker.md` to sharpen.
- **Its eye:** a still is your light on the half-lit wall photo with audio pinned at its peak, not the wall at night. When the stills looked right and the wall didn't, the fix goes in the brief (what this material does with light), not in the recipes.

## Change something, then run the next idea

`maker.md` and `brief.md` are read fresh for each Maker, so an edit steers the next idea with no restart. Remove a failed piece from the replay list in the Console. Every word in `maker.md` costs every Maker, so lines the agent ignored get sharper or go.

## The quality bar

5 ideas by other people, one version of `maker.md`, the same judge (Xander at the wall). **Tuned when at least 3 of the 5 are good enough for the wall unedited.** Fix what failed, then re-run on ideas that version hasn't seen, or the bar stops measuring anything. This gates the tuning only; the rest of the build carries on beside it.

If a piece buys too much of the Max window, try Sonnet 5.5 on shader and still pieces and keep Opus for stories: `model` in the Console's settings applies from the next Maker.

## What to bring back

- Tuned `crowd/agent/maker.md` and `crowd/gigs/chateau-2026-11/brief.md`.
- The log, per form, for `docs/TODO/crowd-live-gigs.md` ("Measurements"): it sets `makers`, `horizon` and the turn length, and shows how many pieces a Max window buys.
- How each form reads on this wall, as lines for the brief.
- A piece worth keeping is already saved: `~/WZRD/media/crowd/chateau-2026-11/pieces/<idea>/piece.json` is a plain scene file, with its clips beside it.
