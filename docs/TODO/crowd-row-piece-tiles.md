# Crowd on the desk: a feed row whose tiles are pieces

> **Status: direction agreed with Xander (2026-11-13), nothing built.** His ask: the crowd layer looks nothing like
> the other layers, he can't VJ on it, and everything about it is run from the Console page. **R1–R4 below are his
> decisions and binding.** Everything else (the D-table, the mechanics, the contracts) is agent defaults he hasn't
> reviewed line by line: follow them, and ask before reversing one. Building starts on his word.
>
> **Checked against the code the same day** (engine `feeds.rs`, the desk's `state/`, the hub, the Conductor). The
> first draft assumed several things the code doesn't do; what the code really does is under "What the code does
> today". The three questions below are open for Xander; each has a default the plan is written to.
>
> Current behaviour: [crowd.md](../reference/crowd.md), [operator-ui.md](../reference/operator-ui.md) "Feeds in the
> app" and "Clip decks", [render-engine.md](../reference/render-engine.md) §2.11. The crowd plan this changes:
> [crowd-live-gigs.md](crowd-live-gigs.md).

## Open for Xander (defaults in force until he answers)

| # | Question | Default, and why |
|---|---|---|
| Q1 | **Who may put a piece on a feed row?** R3's "new first" mode plays a new tile with no click. Today nothing an agent files plays without a human act (the auto-pilot skips NEW tiles; root rule 4; the north star's "the AI only ever touches Design"). | **Only the Conductor's path.** The two new hub tools are hidden from `/mcp` (`app_only`), so no chat agent and no Maker can file or re-time a piece. "Any agent delivers pieces" stays under "Later" and needs its own review rule and its own cost check first. |
| Q2 | **Start before or after the 21 Nov gig?** That gig has no crowd, but phase 1 edits `actions.ts::take`, the deck grid and every deck lookup, which that gig plays on. | **After.** If earlier: re-run the Show-room dry run (AFK block B26) before the gig. |
| Q3 | **TAKE of a cued piece loads it a second time.** The engine can't move a piece from the cue's feed to the wall's, so TAKE cues it again there (shaders recompile, clips reopen) and the piece starts from its beginning. With BAR the wait mostly hides in the wait for the bar. | **Build it without an engine change and measure the wait in phase 1's gate.** Only if it is felt: a small general engine addition, `feed.go {from: "<other feed>"}`, that moves the piece instead of reloading it. |

## What is wrong today

The crowd shows up in three places, none of which is a deck row you can play:

1. **The reader's row** (layer `feed_crowd`, FEED tag): a normal row with a fader and an FX chain, but no tiles. Its
   ■ is disabled (it only knows clips), and a deck click or a generator pick there replaces the feed.
2. **`FeedPieces`** under the rows: a raw piece id (`01M78PR4…`), a second "Crowd" fader, and the playing piece's
   inner layers as old mixer rows whose values reset at the next piece.
3. **The Console** (browser, `127.0.0.1:8790`): which pieces exist, their stills, order, on/off, loops or seconds,
   time left, Hold, Skip, KILL, Arm, Start. All of it out of reach of a hand on the desk.

So the operator cannot see the pieces, fire one, or pace them without leaving the instrument.

## The idea

**A piece becomes a deck tile, and the crowd layer becomes an ordinary row that plays piece tiles.** The row's
auto-play runs the turns. The Conductor stops deciding what plays: it *delivers* each finished piece into a deck
and reads back what the desk plays, so phones still get their place and ETA.

```
┌──────────────────────────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
│▌Crowd  PIECES          2 fx  │ │▀▀LIVE▀▀▀│ │  CUED   │ │ ● NEW   │ │   OFF   │
│ lights [Everything ▾]        │ │ [still] │ │ [still] │ │ [still] │ │ [still] │
│ ▶ Auto · new first  0:42  ⏭ │ │ Tiger   │ │ Moon    │ │ The eye │ │ Blob    │
│ ■  ▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬  100   │ │ Mila·3× │ │ Joris   │ │ An      │ │ Tom     │
└──────────────────────────────┘ └─▰▰▰▱▱▱▱─┘ └─────────┘ └─────────┘ └─────────┘
```

Same header as every row (name, tags, `N fx`, lights chip, auto-play, ■, fader). What marks it as different: the
feed accent on its left edge, a PIECES tag, tiles drawn as a stacked card (several layers in one) with title and
sender, and a turn countdown. Effects go on it like on any row: the FX stack's chain write already keeps the feed
on the chain's first effect (`fxChain.ts`).

## Settled with Xander (2026-11-13)

**R1. The desk runs the turns. The agent delivers finished pieces into the deck and may adjust settings, and
everything it does is visible natively in the WZRD UI.** The app cues and goes; the Conductor stops scheduling.
The wall keeps cycling if the Conductor dies (today it freezes on one piece). The turn rules (`wall.py`, pure) are
ported to the app and the Conductor's scheduler is deleted after a rehearsal. Rejected: the Conductor stays the
scheduler with the app as its remote (the app would talk to `:8790`, which breaks the add-on rule).
- **What "adjust settings" covers** (agent's reading of his sentence; ask if a case falls outside): a tile's play
  time, on/off, title and note, and the row's timing (time per piece, fade, the new-piece options). **Never:**
  firing or cueing, the auto-play switch or its mode, the fader, the row's effects, removing or reordering tiles.
  Those stay hands (rule 4, crowd rule 4).
- **Visible natively:** there is no setting that exists only in the Conductor or its Console. Every agent-set
  value shows where the operator would set it himself, marked as the agent's (the AGENT tag's colour on the
  number), and lands in `decks.json`.
- **The operator's number is a decision:** a field he has set is his (`set_by`); a later agent write to it is
  dropped and reported back to the caller, never applied.

**R2. Pieces live in their own deck, and the crowd row shows that deck's tiles in every tab.** So the strip never
disappears while Xander plays from `Main`. The Conductor names the deck.
- **This is not free** (the first draft said it was): the grid, NEW marks, the tile cursor and keys, select-all,
  copy/cut/paste, ⌫ and tile moves all read the *shown* deck (`decks.ts::activeDeck`). Only Relink and the tab's
  "· N" count work across decks. Phase 1 adds one resolver ("the deck a row shows": the feed row's own, else the
  shown one) and sends every one of those through it; `decks.ts::markSeen` is the one that fails silently if
  missed (a piece's NEW dot would never clear while `Main` is shown).

**R3. A new piece goes straight on, but only while the crowd layer is on. Turned down, nothing pushes through
it, not even a finished piece.**
- **On** = the engine reports `reading` for the feed: a reader is in the wall's scene and draws with a level above
  0. That one flag covers the fader at 0, an old-session mute, another layer's solo and a missing reader. Blackout,
  master brightness and the output window being off don't change it.
- **On**, the mode "new first" plays new tiles without a click; choosing that mode is the human act that arming
  is today.
- **Down:** no `feed.go` is sent, the turn clock stands, and arrivals pile up as NEW tiles. Nothing raises the
  level or un-mutes: not auto-play, not an arrival, not a settings write, not a TAKE. A reader he removed is not
  put back by a running auto-play; the row says "no layer on the wall" with a button, which is his hand.
- **Partly down:** pieces keep taking turns at the level he left. The level is only ever his hand's.
- **Back up:** the piece that was on finishes what was left of its turn, then the waiting new tiles play in the
  order they arrived. A FIRE while down changes what is behind the fader; it never raises it.
- The other mode, **"I review new"**: a new piece waits, dotted, until the operator has looked at it once (a cue
  on PREVIEW counts, as `decks.ts::markSeen` has it), then it gets its first turn; switching it OFF instead
  rejects it. Moderation for free, and the lever for "the crowd writes the story, the artist owns the look"
  ([commercial-readiness.md](commercial-readiness.md), its `approved` mode).
- **Pinned by a rule vector** (phase 2): a new tile filed while the feed isn't `reading` produces no go; once it
  reads, it plays.

**R4. A piece can always be reviewed on the cue before it shows live** (Xander, same day), in every mode and
whatever the wall is playing. So a piece tile's cue zone is a real cue, like a clip's: the piece plays on PREVIEW,
the wall doesn't change, TAKE sends it and CLEAR drops it. The wall keeps taking turns while a piece is cued. How
it works is under "The cue, step by step".

## What the code does today (verified, so the next agent doesn't re-derive it)

- **Engine.** `feed.cue {name, id, dir, layers}`: the piece goes inline as `layers`, `dir` must be absolute, a
  `piece.json`'s `pack` is ignored (selectors resolve against the show's loaded pack). One `cued` slot per feed; a
  newer cue replaces it. `feed.go` refuses an id that isn't cued **on that feed**: a piece can't move between
  feeds, and a go sent before the cue's reply is an error. A missing clip is a `warnings` entry, not an error. A
  feed that still plays something is never freed: it needs `feed.go {id: null}`. Any feed name is accepted; each
  costs a canvas-sized RGBA16F texture. The `feeds` channel lists **every** feed, emits when a cue or a go lands
  and when `reading` flips, and carries no timestamps. `param.set {feed, …}` reaches only the playing piece.
- **Shell.** No Tauri command for `feed.cue` / `feed.go` / `feed.get` (only `param_override` with `feed`), none in
  the browser seat's `api/wsBridge.ts` map, no way for the webview to read a `piece.json`, and the default RPC
  timeout is 5 s (the Conductor allows a cue 30 s).
- **Disk.** `scene.json` is the **draft**, and it seeds **both** legs at boot and after an engine restart. The
  engine also autosaves the draft (`.wzrd/design.scene.json`) and restores it onto the design leg.
- **Desk.** A slot's `id` is the render id from the file's media tag, rewritten by Relink and the fingerprint
  backfill. Tile LIVE / CUED marks, the header's ■ and the auto-pilot all derive from clip paths
  (`clips.ts::clipsOfLayers`), which never see a feed. The row fader rides the aimed leg. A dormant row's record
  is `{select}` only; firing a tile on it rebuilds a plain `videoClip` layer at full level, and its header hides
  auto-play, ■ and the fader. `tidy` forgets a dormant row once no deck holds tiles on it. What drops a reader's
  feed is `clips.ts::playClipInto` and `playGeneratorInto` (a deck click, the Source card's Replace…, the picker's
  Generators tab, ✦), not an effect switch. `holdCrowdDown` matches readers by feed name, so a reader on another
  feed name escapes it.
- **Hub.** `add_to_deck` given a piece folder files every media file inside it as its own clip; given a
  `piece.json` it skips it. Its items are plain strings, its `row` must already exist, and it accepts clips onto
  a reader's row. `/api/tool` runs any non-destructive tool, hidden ones too, for any local caller, as `by: "app"`;
  the Conductor already uses it (`check_frames`, `rectify_drawing`). Every hub route sits behind `LocalOnly`
  (loopback Host, and an `Origin` only from the app). The selection mirror refuses unknown keys. The hub has no
  loop-length function; the Conductor's `loops.py` does, and it can't be imported (add-on rule).
- **Conductor.** The archive folder is written when the Maker's run ends and at start, **not at hand-in**. A piece
  turns `on_wall` / `played` from the Conductor's own successful go, not from the `feeds` channel. `horizon`
  counts ideas `making` + `ready`. Phone ETAs sum each waiting piece's turn length. Under `show: follow` the
  archive sweep copies a gig's pieces into each show that is opened.

## Defaults (agent's, not reviewed line by line)

| # | Topic | Default |
|---|---|---|
| D1 | Tile clicks | As on every tile (R4). Top = **FIRE**: the piece goes on the wall, over the row's fade, as soon as its cue has loaded (the tile shows "loading" meanwhile); on the LIVE tile it restarts the piece. Bottom strip or ⌥ = **CUE**: the piece plays on PREVIEW only; TAKE sends it, CLEAR drops it. ⏎, ←/→ (walk the row, cueing each), 1–9 and ⌫ work as on clip tiles (⌫ never cuts the LIVE tile, as today). **Play next** (at this turn's end) is in the tile's right-click menu. |
| D2 | Auto-play | One switch replaces Arm, Start and Hold. On with nothing playing = start. Off = the piece loops and the clock stands; on again resumes where it was. Two choices in its popover: **new pieces** "first" or "after I've looked" (R3), and **order** "row order" or "shuffle". After a new piece's turn the cycle resumes where it left off. A fresh feed row starts with auto-play **off**. |
| D3 | ■ | On the aimed leg, like every row. Aimed at the wall: `feed.go {id: null}` over the row's fade and auto-play off (the Console's KILL; a cut at fade 0). Aimed at the cue: drops the cued piece. |
| D4 | ⏭ | Skip to the next piece now (the Play-next pick, else the cycle's). Works with auto-play off. |
| D5 | The fader | The header fader is the old "Crowd" fader: it writes the wall's reader and mirrors onto the draft's, whatever the aim. The one header control that ignores the aim, so "pull the crowd down" never lands on a draft by mistake (today the row fader rides the aimed leg: a branch). While the row is down its header says why nothing plays ("down · 3 new waiting"). |
| D6 | Time per piece | Row default in the auto-play popover (seconds, rounded to whole loops of the piece's longest clip), plus fade through black (s). Per tile, in its settings panel: **Auto / N loops / N seconds**. A tile's own number is never clamped. Shown on the tile ("3× · 0:36") with a progress bar and countdown while LIVE. The agent may set both (R1): `gig.yaml`'s `turn_s`, `fade_s` and `fresh` seed the row once, and a Maker's `turn_s` hint becomes its tile's time. |
| D7 | Enabled | Per tile, a toggle (panel, right-click, key `X`): OFF tiles are dimmed and never auto-played; FIRE still works. Replaces the Console's Active/Off and Deprioritize (drag the tile later in the row instead). The agent switches a tile OFF when its person was banned; the tile says so. |
| D8 | Inner layers | The piece's layers (mute, fader, dials) move into the FX stack's **Source** card of the row: "Piece · Tiger · by Mila", one sub-row per layer, for the piece on the aimed leg (the wall's feed, or the cue's). `FeedPieces.tsx` goes; its `FeedLayerRow` / `FeedDials` are reused there. The Source card's **Replace…** is hidden on a feed row. |
| D9 | The reader | Filing the first piece makes a **dormant feed row** (new: today's dormant record and header can't do this). Three hand acts bring the reader layer on: a FIRE and switching auto-play on create it on both legs (`{select: all + merge, effect: videoClip, image: {feed}}`), a CUE on the draft only. No "Add Crowd layer", no TAKE. |
| D10 | A feed row keeps its feed | Clips and generators are refused there with a toast, at every door: a deck click, a drag or paste onto the row, the picker's Generators tab, ✦, and in the filing rule on both sides (app `deckRows.ts`, hub `deck_rows.py`, one new vector). A piece tile dragged or pasted onto a clip row is refused the same way. Closes the runbook trap "reader overwritten by a deck click or a generator". |
| D11 | Fresh-piece rules | Ported as options of "new pieces first": linger ×N, cut a replay short after N s at a loop's end. The spotlight (newest piece returns every Nth turn) is ported last, and dropped if a rehearsal doesn't miss it. |
| D12 | Per-tile play time on clip rows | **Built for clip rows** (row auto-play: per-row and per-tile Auto / N loops / N seconds, per-tile Skip, row order or shuffle; [operator-ui.md](../reference/operator-ui.md) "Row auto-play"). The feed row's piece clock stays its own module, but its popover and tile panel should reuse `components/AutoPlayControls.tsx` so the two read the same. |
| D13 | Who files | Q1's default: `file_piece` and `set_deck_settings` are `app_only` hub tools, reachable through `/api/tool` only. |
| D14 | One deck per feed, kept | The Conductor passes the same deck name every night (default `Crowd`), so last night's kept pieces open the next one. He prunes with ⌫ or OFF. No per-gig decks: a row pointed at a new deck by an agent would be an agent switching what he sees. |
| D15 | After a restart | Auto-play is saved with the row and resumes: after an engine restart the desk re-cues and re-goes the piece that was on (the Conductor's `_resync` today); after an app restart the cycle starts with the waiting new tiles, then the row's first. Staying up beats asking for a click (north star §9). |
| D16 | NEW and played | Two marks per tile. `new` (the dot): he hasn't looked; cleared by a cue, a fire, or its first turn on the wall. `played`: it has had a wall turn; set when the feed first plays it while `reading`. "New first" plays tiles without `played`; "after I've looked" plays those without `played` and without `new`. So a cue on PREVIEW never costs a piece its first turn. |

## What moves where

| Console today | After |
|---|---|
| Go-live steps: add reader, TAKE, Arm, Start | Auto-play on the row (D2, D9). The Console keeps one line: "played from the desk · on the wall: X · next: Y". |
| Wall view: time left, Hold, Skip, next up | The row: countdown, auto-play, ⏭, a NEXT mark on the tile that follows. |
| KILL | ■ on the row (D3). |
| Piece library: stills, Active/Off, loops or seconds, Play next, Deprioritize | The tiles (D1, D6, D7). |
| Remove a finished piece (tells the person) | ⌫ on the tile. The Conductor learns it from the mirror and tells the person as Remove does today. |
| Timing: time per piece, fade, "New pieces first" | The row's auto-play popover. Gone from the Console: a setting lives in one place, the desk (R1). |
| **Stays in the Console:** gig Open/Paused/Closed, the idea queue (waiting, being made), Makers and their logs, money, making preflight, regions, QR overlay, ban a device, remove an idea before it's made | Unchanged. These are about ideas and making, not about playing. |

## The cue, step by step (R4)

One texture per feed is shared by both legs, so the cue plays on a second feed, `<name>.cue`. No engine change.
All feed calls for one feed go through **one driver with one lock** in the app (fire, cue, TAKE, ⏭, ■ and
auto-play), because the wall's feed has a single cued slot and they would otherwise overwrite each other's cue.

- **CUE a tile:** `feed.cue` the piece on `<name>.cue`, `feed.go` it there (a cut), **then** point the *draft's*
  reader at `<name>.cue`. In that order, so the feed has a picture before PREVIEW reads it. The reader edit is an
  ordinary draft edit: TAKE arms and the row reads CUED with nothing new (`legKey`, `pendingRows`). The tile's own
  LIVE / CUED / NEXT marks are new: they come from `store.feeds`, not from clip paths.
- **TAKE** (`actions.ts::take`, only when a draft reader is on `<name>.cue`):
  1. `feed.cue` the piece on `<name>` and await the reply. This replaces auto-play's lead cue; auto-play cues
     again later.
  2. Put the draft's reader back on `<name>` and settle the draft. **Before `holdCrowdDown`**, which only caps
     readers on the wall's feed name.
  3. `promote(FADE, q)` and `feed.go {name, id, fade_s: FADE, quantize: q}`, back to back, so both land on the
     same bar.
  4. When `<name>` reports the piece playing: clear `<name>.cue` (`feed.go {id: null}`, a cut) and restart the
     turn clock. If step 1 fails, the tile gets ⚠ and the rest of the TAKE goes.
- **One reconciler keeps the pair true**, run on every draft or `feeds` change, instead of a hook in each of
  CLEAR, ⌘Z, ■, a second cue, boot and engine restart: no draft reader on `<name>.cue` while that feed plays →
  clear the feed; a draft reader on `<name>.cue` while that feed plays nothing → put the reader back on `<name>`.
- **A `.cue` reader never reaches `scene.json`.** That file seeds both legs at boot, so a saved one would start
  the *wall's* reader on an empty feed. The disk write maps `<name>.cue` back to `<name>` (one pure function,
  `scene.ts`, shared with TAKE's step 2 and the reconciler). The engine's own draft autosave can still hold one;
  the reconciler puts it back at boot.
- **Level:** PREVIEW shows the cued piece at the draft reader's level, which D5 keeps equal to the wall's.
- **Cost:** a second canvas-sized texture while a cue is up; the cued piece's clips are open twice during TAKE's
  step 1; a cue still opening its clips on `<name>` delays a ready one on `<name>.cue` (the engine finishes cues
  in name order). PREVIEW of any feed reader already renders the draft at 60 Hz today.

## Contracts

All of it general: nothing in `wzrd/`, `wzrd_mcp/`, `render-core/` or `wzrd-app/` names Crowd. Module and field
names below are suggestions; the shapes are the contract.

- **A piece on disk** is a folder with a `piece.json` (`{version, pack, layers}`, clip paths relative to the
  folder) and optional `stills/`. The Conductor's archive writes this into
  `<show>/crowd/<gig>/<stamp>-<title>-<id>/` (`archive.py`), so tiles point there and survive the gig's data root.
- **A piece slot** in `decks.json` (additive, rule 11): `{path: "<abs>/piece.json", id: null, fp, new?, played?,
  piece: {id, label, by?, note?, loop_s?, thumb?}, turn?: {loops} | {seconds}, off?, set_by?: {<field>: "agent" |
  "operator"}}`. The `piece` field is the kind mark (as `generator` is). **The piece id lives in `piece.id`, not
  in the slot's `id`**, which Relink and the fingerprint backfill overwrite. Relink finds a moved folder by the
  fingerprint of `piece.json`, so its bytes must stay the same once delivered.
- **A feed row** is a row whose layer reads a feed in either leg, or a dormant record that says so:
  `doc.layers[id] = {select, label?, feed: "<name>", deck: "<deck>", turns?: {auto, new: "first" | "review",
  order: "row" | "shuffle", turn_s, fade_s, linger_x?, cut_in_s?, set_by?}}`. `turns` is separate from the clip
  auto-pilot's `autopilot` key because it must survive auto-play being off. `tidy` records `feed` and `deck` as it
  records `select`.
- **Every place that treats a slot as a clip needs a piece branch** (a third kind beside clip and generator):
  `clips.ts::playSlot` and `actions.ts` fire / cue / retrigger → the feed driver; tile marks and the ■ enable →
  `store.feeds`; right-click → a piece panel (no fit, trim, Smooth, More like this, Delete from disk); paste,
  drag and `restoreToDeck` → D10's refusals; thumbnail and title → `piece.thumb` / `piece.label` (the library has
  no row for a `piece.json`); `usePlayedSignals` → skipped.
- **App → engine:** new Tauri commands with browser-seat twins: `feed_go`, `feed_get`, and `feed_cue_piece
  {name, id, path}`, which reads the `piece.json` in the shell and sends `{name, id, dir, layers}` with a 30 s
  timeout. A cue's `warnings` count as a failure, as in the Conductor. Turn changes use `mode: "black"`,
  `quantize: "now"` and the Conductor's numbers: a turn of n loops is n loops + 0.2 × `fade_s`, the piece starts
  0.6 × `fade_s` after its go lands. The clock runs on timestamps taken when the channel reports the go landed,
  and only while `reading`. The lead cue can be much shorter than the Conductor's 15 s; set it from phase 1's
  measured cue time.
- **Filing:** a new hub tool, `file_piece {folder, feed, deck, id, label, by?, note?, loop_s?, thumb?, turn?}`
  (`app_only`). It checks `<folder>/piece.json`, finds the row reading `feed` (scene layer, else a dormant record,
  else it writes a new dormant record on `all` + merge), appends the slot marked NEW, and creates the deck if
  missing. **Idempotent on `piece.id`:** a second call updates `label` / `by` / `note` / `thumb` / `loop_s` and
  nothing else, so the Conductor can retry. The caller measures `loop_s` (the hub has no loop rule and must not
  copy the Conductor's); none given = plain seconds. It refuses a `project` that isn't a show folder.
  `add_to_deck` stays a clip tool: it refuses a `piece.json` or a piece folder with a pointer to `file_piece`,
  and refuses a feed row as `row`.
- **Settings (R1):** a new hub tool, `set_deck_settings` (`app_only`, not annotated destructive), writes the
  fields R1 lists and nothing else: per tile (by `piece.id`) `turn`, `off`, `label`, `note`; per feed row
  `turn_s`, `fade_s`, `linger_x`, `cut_in_s`. It stamps `set_by: "agent"` on what it writes (`/api/tool` can't
  tell callers apart; the app writes `decks.json` itself and stamps "operator"). Its reply names every field it
  dropped because the operator owns it. It has no argument that plays, removes, reorders, switches auto-play or
  touches a fader, so R3 can't be broken through it.
- **Desk → hub mirror:** `POST /api/playlist {project, feed, sent_at, auto, holding?, playing, started_at,
  ends_at, next: [{id, turn_s}], tiles: [{id, off, played}], failed: {id: why}}`, `GET` for readers. A new route:
  the selection mirror can't carry it. `holding` says why the clock stands ("down", "auto-play off", "no layer on
  the wall"). Kept in the hub's memory, so the app posts on every change **and again when the hub comes back up**.
  `next` carries each turn's length because ETAs sum them; `tiles` lists every tile so a cut one shows by its
  absence.
- **Conductor:**
  - **Deliver** once the Gate has passed: run the archive for that idea then (it is idempotent and runs again at
    run end), wait for the loop measurement, then `/api/tool` `file_piece` with `project` = the show in the
    piece's `idea.json`, never the folder a `follow` sweep copied it into. Retry until acknowledged.
  - **State from the wall's feed only** (`feeds["<name>"]`; `<name>.cue` is in the same payload and is not the
    wall): `playing` changing to an id begins its turn and ends the previous one (new code: today its own go does
    that). A phone is told "on the wall" only while `reading`.
  - **ETAs** from the mirror; no mirror, a stale one, or `holding`: a place without a time.
  - **`horizon`** counts delivered pieces that are in `tiles`, not `off` and not `played`. So a row left down, or
    new pieces left unreviewed, stop Makers after `horizon` pieces, and an OFF tile never blocks them.
  - **A delivered id missing from `tiles`** was cut by the operator: the idea ends as Remove ends it today. **OFF
    and never played:** the ticket says it is held back, with no time.
  - `scheduler.py` and the wall half of `wall.py` go. Overlay re-send on reconnect stays.

## Phases

Each ends on a gate; the Conductor keeps scheduling until phase 3, behind a gig key `wall: conductor | desk`.

1. **Piece tiles, played by hand.** The slot kind and its branches, the row-deck resolver (R2), feed rows (D9,
   D10), the tile face, the feed driver with FIRE / CUE / TAKE / ■ / ⏭ (D1, D3, D4, R4), the reconciler and the
   disk rule, the Tauri commands, the header fader (D5), inner layers in the Source card (D8), `FeedPieces`
   removed, `file_piece`. *Gate:* file two archived pieces (`projects/fey/crowd/chateau-2026-11/` has seven) with
   `file_piece`; the three phase-1 tests below; `pnpm build`; `test.py mcp`; perf quick check plus a new scenario
   (two feeds, the wall reading one, a design preview reading the other; `--update-baseline --reason`); an AFK
   block in the real shell: fire one, cue the other, TAKE on BAR, CLEAR, quit with a cue up and reopen, and
   **write down the cue time and TAKE's wait** (Q3).
2. **Auto-play.** The turn clock in the driver: whole loops, lead cue, black dip, the two choices (D2, D16),
   per-tile time and OFF (D6, D7), countdown, restart (D15), the mirror post. The next-tile and turn-length rules
   are pure and share one vector file with `wall.py`'s tests while both exist (the `deckRows.vectors.json`
   pattern); R3's "down = nothing goes" is one of the vectors. *Gate:* the vectors pass on both sides; an AFK
   block: 5 pieces cycle on the real output for 10 minutes, each swap on a loop's end, **with the desk window
   fully covered for half of it** (the clock is a webview timer; a covered window may throttle it), and a piece
   filed with the fader at 0 stays off the wall until the fader comes up.
3. **The Conductor delivers.** `wall: desk`: delivery, `set_deck_settings` (and the agent's colour on what it
   set), reading the mirror, state from `feeds`, ETAs, `horizon`, `crowd simulate` against a fake desk. The
   Console loses its wall controls and its timing settings. *Gate:* `crowd simulate` green in desk mode; one
   rehearsal as the audience on the real show; then delete the scheduler and the gig key.
4. **Fresh-piece parity and polish** (D11): linger, cut-in, spotlight if missed; a tile's saved inner-layer tweaks
   (mute that one ugly layer for good): the app re-sends them after each go. An `overrides` field on `feed.cue`
   would be an engine change (`Cue` refuses unknown fields).

**Tests this plan adds, and what each catches** (no others without a reason):

| Phase | Test | Catches |
|---|---|---|
| 1 | `scripts/feed_ws_check.py`, extended: the design leg reads `x.cue`, the wall reads `x`; cue on `x`, go, clear `x.cue`; judged on pixels | The engine half of R4 breaking: the two legs showing the same piece, or a cleared cue feed not freed. |
| 1 | `check_rules.ts` vectors for the pure `.cue` mapping and TAKE's step order (written as a pure plan of steps, so `take()` needs no stubs) | A `.cue` reader promoted to the wall or written to `scene.json`. Silent: the wall's crowd goes dark at the next boot. |
| 1 | One new vector in `deckRows.vectors.json` (both halves) | A clip filed onto a feed row. |
| 2 | The turn-rule vectors, shared with `wall.py` | The port drifting from the rules a night was tuned on; R3. |
| 3 | `file_piece` filed twice, inside `test.py mcp`'s existing shelf tests; `crowd simulate` in desk mode | A retry duplicating a tile or re-marking it NEW; a person's ticket stuck after a cut. |

Order against other plans: nothing here is on the 21 Nov gig's path
([gig-2026-11-live-video.md](gig-2026-11-live-video.md)), but see Q2. Phase 1 depends on nothing.

## Traps and known edges

- **Two senders of `feed.go` fight.** The desk can't read `gig.yaml` (add-on rule), so it detects an outside
  driver: a cue or a go on the feed that its own driver didn't send switches the row's auto-play off with "played
  by an outside program", and FIRE stays the only act. In desk mode the Conductor never sends cue or go.
- **The turn clock lives in the webview.** A desk freeze delays a swap, it never blacks the wall (the piece
  loops). The hardening is the planned engine-side playlist ([vj-toolbox.md](vj-toolbox.md) T6); the slot and
  row shapes above are what it would read.
- **`reading` is live-leg only**, and stays true with the output window off, so a rehearsal with no projector
  still takes turns. The row must say why it waits when it isn't reading.
- **After Hold or a spell down, a swap no longer lands on a loop's end** (as today: the clock stood while the
  clip kept its own time).
- **A tweak on a cued piece's inner layer ends with that cue** (overrides belong to the piece on its feed), so
  it doesn't follow the piece to the wall until phase 4's saved tweaks.
- **A cue can fail** (a `warnings` entry for a missing clip, a shader error): skip the tile, mark it with ⚠ and
  its reason, go on. Never retry in a loop. The mirror reports it, so the Conductor can tell the person. "Missing"
  detection sees only `piece.json`, never the clips inside the folder.
- **Pieces target one show's regions.** Tiles live in that show's `decks.json`, so a show switch under
  `show: follow` can't play them on the wrong wall.
- **`decks.json` has two writers** (hub and app), each with its own mtime check and no shared lock. A write can
  be lost if both land within the same instant. Accepted: rare, and no worse than today; but here a lost delivery
  would read as "the operator cut it". If it is ever seen, the fix is the hub confirming the tile in the next
  mirror before the Conductor trusts an absence.
- **A piece from outside the Conductor has had no cost check.** Feeds have no engine probe; the Gate is what
  keeps a heavy shader off the wall. One more reason for Q1's default.
- **Audience text reaches the desk** (a piece's title, the sender's name, the note): render it as plain text and
  clamp its length.
- **Names in the app that say "crowd"** (`CrowdFader`, `holdCrowdDown`, `crowdCaps`, the "Crowd layer stays
  down…" toast) predate this; rename to feed-level words when touched.
- **Security:** no new surface off this Mac. The new route and tools sit behind the hub's `LocalOnly` like every
  other; any local process could already post there. Moving KILL, Skip and Start out of the Console shrinks what
  a web page in the same browser can reach through the Console's missing Origin check.

## Docs and plans to update as phases ship

- [operator-ui.md](../reference/operator-ui.md) "Feeds in the app" (rewritten), "Clip decks" ("nothing an agent files plays without a human
  act" gains R3's exception), "Pins across TAKE". [crowd.md](../reference/crowd.md): arming, the Console's spine,
  the runbook. [mcp-server.md](../reference/mcp-server.md): the two tools and the route.
  [render-engine.md](../reference/render-engine.md) §2.11: the two-feed preview pattern.
- Root `CLAUDE.md` rule 4 and `crowd/CLAUDE.md` rule 4 + blast radius ("nothing but the operator's own arm +
  Start reaches the wall") when phase 3 ships.
- [afk-test-session.md](afk-test-session.md) B14 and B36 are written against `FeedPieces` and the Console's
  steps; [midi-controller.md](midi-controller.md) names `FeedPieces` and "Add reader to draft".

## Later, same seam

- **Any agent delivers pieces:** a story across several regions lands as one tile instead of clips spread over
  rows. Needs Q1 answered, a cost check before a piece can be fired, and the hub measuring a piece's loop.
  **Save the draft as a piece** gives looks back as tiles.
- Absorbs from [crowd-live-gigs.md](crowd-live-gigs.md) "Beyond v1": 6 (encore: the deck *is* the kept list,
  D14), 9's app trap (D10), 12 (copy a piece to the draft: it is a scene file behind a tile).
