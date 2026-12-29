---
name: run-sheet
description: "Venue day, once the operator has set the show up in the app: read the show, build a clip library per region from style recipes, run the pre-show checklist. Use when preparing a show."
metadata:
  kind: workflow
---

# On-site run sheet

From a set-up show to one the operator can play: each region with a row of
passing clips, the show checklist ticked. Work through the steps in order;
each ends on a check you can see.

The operator sets the show up and plays it. You prepare the content: you
render and check clips, bind on the design leg only when asked, and taking
anything live is theirs.

## 1. The show

The operator runs the app's Show setup (project menu → New show…): show +
canvas, lit/ambient photos, the rectified surface, the segmentation map, the
regions and the pack. Agree the region list with them first — every
surface the show treats separately (each fabric panel, the ceiling, a wall
section, a pillar) with a short id they'll say out loud: `fabric_left`,
`ceiling`, `wall_back`.

Then, with the show open in the app, `show_info()`: canvas, regions (ids,
labels, boxes), pinned assets. Every tool works on the show open in the app,
and only the operator switches it: to work on another show, ask them to open
it. Regions the operator will name as a set ("the fabrics") get a
group: `set_groups` (skill `live-engine`).

Check: one region per agreed surface, each with its id.

## 2. The clip library

Load skill `textureflow` (settings, and the style recipe library).

1. `list_recipes()`; `view_media` the previews of the likely ones. If the
   operator has styles in the Studio tray, `studio_selection()` gives them.
   Agree with the operator which
   recipes go on which regions — one recipe set across regions reads as one
   show; a contrasting recipe marks a region out.
2. **Drafts first**, one per region × recipe (a few seeds each):
   `texture_flow(recipe=<name>, region=<id>,
   output_width=…, output_height=…, draft=true, wait=false)` with the
   output size = the region box's own pixel size (`source_box` in
   `show_info`) and every
   other arg as the final should have it — a draft is the final's first
   pass. Modal renders 3 at a
   time (more queue); ≤ 6 jobs in flight; poll `jobs()`.
3. `check_frames(<clip mp4>)` on every result, and `view_media`. A `flash`
   fail drops a clip only from a calm, ambient set; for such a set also read
   `timeline.flash.character` (steady or gentle fits), since a small bright
   piece can look flashy and still pass. `haze` warns: re-render
   darker, or plan a `lumaKey` effect on that region.
4. Show the operator a contact sheet per region; finals for what they pick
   = **finishes, not re-renders**: `texture_flow(finish_from=<the draft's
   request_id>, wait=false)`, nothing else (or the operator clicks Upscale
   on the draft in Studio). Drafts live 24 h. Variety comes from more drafts
   (`seed`, `mapping_mode`, `motion_scale`). Aim for 3–5 passing clips per region.
5. A new look the operator loves → `save_recipe(name, from_clip=<clip>,
   when_to_use=<mood, motion, which surfaces it reads on>)`, on their word.

Every render lands in the show's `generated/` folder (or the folder open in
Studio, when that is inside the show) with its playable clip beside it, recorded with the show
and its region (`region=`), so the app files it for this show.
Watch the `spend` line in each reply (today's spend, all shows) and stop at
the 80 % warning to ask.

Hand each batch over into a deck as you start it (the loop in "During the
show"); the operator also files clips in Studio (`D` / "+ Deck") and takes them live.

Check: every region has ≥ 3 clips that passed `check_frames`.

## 3. Show checklist

Run through it with the operator before doors and report each line:

| | Check |
|---|---|
| ☐ | Alignment done in the app's Align room (operator, at the venue) |
| ☐ | Every clip in the decks passed `check_frames` (flash fails only count for a calm, ambient set) |
| ☐ | Audio server running and the music moves `audio.*` (operator) |
| ☐ | Spend: `jobs()` reports today's — headroom for live top-ups |
| ☐ | A first look prepared on design (skill `live-engine`), if asked |

Done when every row is ticked or the operator has waived it.

## During the show

The operator stays in the app and plays; you deliver into decks.

**The loop.** Render with `wait=false` → straight away
`add_to_deck(items=[<job ids>], topic="moss")` → tell the operator the deck
("4 coming into agent_moss"). Each job is filed when it finishes, as a NEW tile
(a dot, and a count on the deck tab) that never plays by itself; a failed job
files nothing and `jobs(<id>)` shows its `filing`. Then `check_frames` each
output and name any tile that fails, so the operator cuts it.
- **Which deck:** the one the operator named (`deck="Moss"`), else your own
  `agent_<topic>`; reuse the topic to keep one batch in one deck. `show_info`
  lists the decks with their NEW counts.
- **"This one" / "more like this":** `studio_selection()` → `deck.this` (the
  tiles they picked, else the last one clicked), each with its `job`: its args in
  `jobs(<job>)` are the starting point. To land the variations beside it (same
  deck, same layer row): `add_to_deck(…, deck=<deck.deck>, row=<the tile's row>)`.
  What is on the wall right now:
  `get_scene_context()`, "on the wall".
- **Always through `add_to_deck`, never by editing `decks.json`:** a hand edit
  shows up, but without the NEW mark and with nothing guarding the operator's
  own write at the same moment.
- **Mid-set, never `upsert_layer`:** the design leg is the operator's cue space
  (your layer changes their PREVIEW and rides their next TAKE). Check a shader
  off-draft with `view_media(["effect:<id>"])` (a clip effect: `clip=` a .mov),
  then deliver it as `add_to_deck(items=["effect:<id>"], …)`. Tuned variations
  ("three of these, slower and redder") go in as `{"effect": "<id>", "params":
  {…}}` items, side by side on one row; for a tile the operator picked, start from
  `studio_selection`'s tile `params` and file beside it with `row=`. Design-leg work
  (skill `live-engine`) is for before doors, or when the operator asks for it.
