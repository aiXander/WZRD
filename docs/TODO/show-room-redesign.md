# Show room redesign: one room, fire/cue clicks, layers as rows, the FX stack

**Status: agreed with Xander (grilled 2026-11-06, plus a workflow review the same
day). Phases 1–4 shipped (one Show room, fire/cue, the aim, looks out, rows = layers,
"+ New layer", row auto-pilot: see [operator-ui.md](../reference/operator-ui.md) "The
Show room" and "Clip decks").** Binding where it contradicts the references.

**Open work, in order:**
- **Screen-bound gates** in [afk-test-session.md](afk-test-session.md): phase 3's dry run +
  8-arrival triage (B26; judge the mis-fire risk, §7, there) and phase 4's rows-as-layers
  run in the real shell (B27).
- **Small leftovers:** D12 (mirror the aim's layer + leg to the hub), decision 22 (⚠ +
  reason on a fired tile whose shader the wall refused; today a toast), D10's
  generator dials.

**The set this is designed for** (Xander): a couple of Claude Code chats beside the app
make clips, generators and shaders through the `wzrd` tools and **drop them straight
into decks** (an existing one or one they create); Xander stays in the WZRD UI the whole
gig, previews the arrivals, deletes the bad ones and fires the good ones, while the
music plays and the wall must never go wrong. He never opens a file browser mid-set.

## The design (shipped parts: the reference docs)

**Decisions 1–21 (grill, 2026-11-06) are built**; 22 (⚠ + reason on a fired tile whose
shader the wall refused) is the open one, listed above.

### D1–D9, D11: shipped (phases 1–4)

Reference: [operator-ui.md](../reference/operator-ui.md) "The Show room" and "Clip decks".
Decided while building phase 4, binding for what's left:
- **Rows file only onto layers that can play a clip** (a chain, `videoClip`, a clip
  effect). A layer whose effect makes its own picture keeps it; its target's clips get a
  dormant `clip_<target>` row, as the old app's separate clip layer. Same rule in the
  hub, the app and the old-file read path (`deckRows.ts` / `deck_rows.py`, shared vectors).
- **■ leaves the layer, dark** (a plain clip layer is no longer removed on stop): a row
  is a layer, with its faders.
- **A generator on a plain layer plays through `videoClip`** as a `gen_<id>` stage (one
  offscreen pass), so the row keeps its id; the old own-layer shape still plays.
- **Group rename / delete and region rename** moved into the "+ New layer" popover (their
  rows went); D5's popover never edits a group's members, only makes new ones.
- **The new layer's default is "as one surface"** (a clip spans the ticked regions).

### D10. Agents file into decks: shipped as `add_to_deck`

Done in phase 1b, see [mcp-server.md](../reference/mcp-server.md) "Agent shelves" and
[operator-ui.md](../reference/operator-ui.md) "Clip decks": any deck or a new
`agent_<topic>` one, append-only, NEW marks (dot + tab count, cleared on first play),
job ids filed when the job finishes, `show_info` decks, skills teach the loop.

**Left:**
- Not built: a generator item's own dials (`effect:<id>` files at default dials; the
  plan's `params={…}`). Add when an agent needs it.

### D12. Telling an agent "this one"

Done in phase 1b (mcp-server.md "Agent shelves"): the deck's selected tiles + last
clicked tile reach `studio_selection` as `deck.this`; `get_scene_context` reads the
wall; "More like this ×N" sits in a tile's clip settings panel.

**Left:** mirror the **aim** (layer + leg) too (`decks.ts::mirrorPick` + the hub's
`deck_pick`). The cursor already is the tile cursor (click or arrow).

## 4. Engine and shell changes

| | Change | Needed by | Notes |
|---|---|---|---|
| **E2** | **Per-stage bypass: done** (render-engine.md §2.1 `@bypass`, bench `stage-bypass`) | D6 bypass toggle | A wall bypass stays a pin on both legs (mixer-style `@` key); only dial values are saved into the scene |
| **E3** | A **second native preview view**, for side-by-side PREVIEW + WALL monitors | Phase 5 only, if missed | Today there is one underlay view, and rooms take turns using it (`src-tauri/src/engine.rs::PreviewSlot`). Sketched in [native-preview-underlay.md](native-preview-underlay.md) "Stretch". Costs a design composite every frame while visible |

Rule 12 applies: E3 carries the perf gate's quick check plus its scenarios.

**Hub / MCP changes**: done in phase 1b (D10, D12, `view_media(effect:…, clip=)`). The
jobs pill stays Studio-only: arrivals, not renders in flight, are what the show room shows.

## 5. Data and compatibility (rule 11)

Done: `decks.json` rows keyed `layer:<id>` + `doc.layers` (selector, auto-pilot); old
target rows filed by the D4 rule on read; slots carry `new`; `scene.json` unchanged.

## 6. Phases (each ships alone, in this order)

1–3. **Done.** Quick fixes; agents file into decks (`add_to_deck`, gate in `test.py mcp`,
   on-screen AFK B24); the FX stack + E2 (perf `stage-bypass`, on-screen AFK B25); one
   room + looks out (`pnpm build`, a browser-seat run of cue → TAKE → fire, wall dial
   saved without arming TAKE, ←/→/⏎/⌫ triage, ✦ generator cue, ⇧T CLEAR; on-screen
   dry run AFK B26).
4. **Done** (D4, D5, D9): browser-seat run of every gate (old show's `decks.json`, a
   removed layer's dormant row, Next auto-pilot over 3 clips skipping a NEW one with its
   FX kept, two layers on one region firing at once, `add_to_deck` in `test.py mcp`);
   on-screen AFK B27.
5. **Optional: side-by-side monitors (E3).** Only if the single following stage isn't
   enough in practice.

## 7. Risks

- **Mis-fire.** One room loses the red room as a guard. The zone affordance (hover
  colour), ⌥-click = cue, and the side panel's red/cyan header have to carry it;
  phase 3's dry run (AFK B26) is where that gets judged.
- **Agent edits ride a TAKE.** Decision 7 accepts it; the AGENT tag and TAKE's hover
  list are the mitigation, CLEAR the escape. Decision 14 makes it rare mid-set: agents
  deliver to decks, by convention only, so a chat that ignores its skill still lands
  in the draft.
- **Deck tabs overflow** once every batch gets its own deck. Not handled now; the
  survey's hidden decks + jump-to-deck menu ([vj-tool-feature-survey.md](vj-tool-feature-survey.md)
  top pick 8b) is the fix if it bites.
- **Two writers on `decks.json`** (app + hub). Both compare-and-swap on the mtime; the
  residual window is between the hub's re-check and its rename (ms, at human pace).
  Accepted (decision 16); if a write is ever lost, the fix is the app-drained queue.
- **MIDI hold untouched**, but the aim gives the MIDI plan an obvious target ("the
  aimed layer's dials").
