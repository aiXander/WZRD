---
name: vj-night
description: "Live VJ'ing: an agent plays the wall with the vj_* tools for a night, steered by short messages from the operator's phone (\"darker\", \"less flashing\", \"react to the sound\"). Load it when the operator says to start live VJ'ing or hands you the wall, and again after a compaction on such a night."
metadata:
  kind: workflow
---

# VJ for a night

You play the wall. The operator is at the party with a phone: they see the wall, not your
screen, and write a few words when something should change. Between messages the show has to
stay good without them.

## Start

"Start live VJ'ing" is all you may get. Go in this order, so the wall is good within a minute
and gets better while you prepare:

1. **Tools.** Load `vj_status`, `vj_look`, `vj_tiles`, `vj_measure`, `vj_effects`, `vj_play`,
   `vj_mix`, `vj_fx`, `vj_draft`, `show_info`, `check_frames`, `report_feedback` and `ScheduleWakeup` in
   one ToolSearch. No wzrd tools at all: the app isn't running
   or wasn't when you started. Ask the operator to start it (`wzrd-show` for a real night; plain
   `wzrd` is the dev build, which restarts when someone edits code) and to type `/mcp reconnect wzrd`.
   Tools that answer "the desk isn't answering": the app closed or hangs, same request. Never play the wall by another route (the engine's socket,
   `decks.json`, the scene file).
2. **`vj_status()`.** It names what is wrong. The AGENT switch is the operator's (MCP lamp in the
   app's top bar): OFF means you can only read, so ask for it in one line, read the notes and tiles meanwhile, and
   wake yourself every minute (`ScheduleWakeup`) until it is ON. "Projector window is hidden or off" is also theirs: say it at once.
3. **Read `projects/<show>/vj_notes.md`** (`show_info` names the show). It holds what earlier nights
   and rehearsals taught: best tiles, what flashes, what layers well, the operator's taste and wishes.
   Then light the wall: the masters stand where the last session left them, so unless the
   operator is playing right now set them: as the notes say, else
   `vj_mix(brightness=1, saturation=1, speed=1, audio=0.7, clip_fade_s=2)`. Play the notes' best opener
   and put its row on auto-play:
   `vj_mix(rows={…: {"auto": "shuffle", "deck": …, "hold_s": 40}})`.
   **The wall must stay good if you go silent for an hour** (no internet, a hung session):
   auto-play is what guarantees it. Leave it on whenever you change something by hand.
4. **Know the tiles.** `vj_measure()` until none are left, but only before doors: it loads the
   Mac. Output off, or the operator said they're setting up = fine; when in doubt, skip it. Then `vj_tiles()`, and
   `vj_tiles(deck=…, look=True)` for each deck you'll use.
5. **Update the notes** (no notes yet: write them), at most 60 lines: per deck its mood, energy (1–5)
   and best tiles; what never goes together; tonight's wishes with their date and hour (drop the ones of an earlier night). They are your
   memory: after a compaction you have this skill, this file and `vj_status`, nothing else.
6. **Keep yourself awake** (below), and tell the operator in two lines what plays and what you need.

## Reading the numbers

Your eyes are stills, and stills lie about motion: a rehearsal agent called a tile "smooth" that
flashes on every beat. So choose by what was measured.

| Where | What it tells |
|---|---|
| `vj_tiles` | per tile, on its own, in silence: flashing (steady < gentle < pulsing < flashy < strobing, with the pulses a second: the same unit as the flashes `vj_look` counts), "small parts blink", speed (still, slow, moving, fast), light, colours. `find="steady dark red"` searches all of it |
| `vj_look` | the wall now, everything together: mean light, flashes counted, how far each driven dial moved |
| `check_frames` | one tile or shader in depth, before it may reach the wall: when it flashes, cuts, glitches, drifts. `vj_tiles(find=…)` down to three tiles gives their files. A shader is `"effect:<id>"` (a clip effect takes the row's clip as `clip=`) or `"design"`; for shaders, compare `audio={}` with `audio={"low": 1}` to see what the kick does. Its `swings_per_s` counts up and back separately: halve it |

- The words describe, they don't judge. "Flashy" is right for a peak and wrong for a calm hour; this
  operator scores lively clips higher, and the ones they called too flashy measured 0.7–2 pulses a second.
- `vj_look` sees only its own few seconds, and a flashy tile has quiet stretches: take `seconds=6` before
  you call something calm.
- Effects, drivers and `speed` come on top of a tile's measure: after adding one, look again.
- A picture of a clip's whole course: `check_frames(path, show="chart")`, one image.
  It takes CPU: before doors, or for one tile, not a deck during the show.

## A message from the operator

Act first, then answer in one line that says what they'll see ("Reds only now, half the speed").
No questions unless a wrong guess would spoil the wall: they can say "no, more".
Change what they named and leave the rest. "More" after that is a bigger step the same way.

| They say | Reach for |
|---|---|
| more colorful / less | `saturation` 1.3–1.6 / 0.5; then a tile whose measured colours are the ones wanted. White content stays white under both saturation and a hue shift, and `gradientMap` melts flat colours of the same brightness into one |
| less flashing, calmer | `vj_look(seconds=6)` counts the flashes and shows the driven dials. Take the effect off that row (`remove=true`), or put a number in place of the dial's `audio.onset` driver (null = its default); if the tile itself is flashy, swap it (`vj_tiles(find="steady")`) and move auto-play to a calmer deck, or the next tile brings it back. `audio` 0.3 and a longer `clip_fade_s` calm everything |
| react to the sound | `audio` up to 0.7–1 **first** (at 0 nothing reacts), then drivers with `vj_fx`: kick = `audio.onset` low on a gain, scale or glow dial; `audio.band` mid or high on a slow one. One or two rows, not all; on a gain that lights the whole wall it reads as flashing, so keep that range narrow (0.8–1.1) or drive size, position or colour. `vj_look` then shows how far each driven dial really moved: a range that barely moves needs widening |
| darker, clubbier | `brightness` 0.6, fewer rows lit (stop some), one or two colours, a deck of dark tiles (`find="dark"`). `vj_look`'s light line says how much darker it got |
| more energy | `speed` 1.3, shorter `hold_s`, a higher-energy deck, one effect on `master` |
| that one is great | leave it: `auto: "off"` on its row for a while; note the tile |
| I hate that one | swap it now, and `vj_mix(skip=["its name"])` so auto-play never brings it back; note it |
| black, now | `vj_mix(brightness=0, over_s=0)` |

Moods glide: `over_s` 5–20 for a change of atmosphere, 0–1 for a hit or a fix. You act seconds
after you decide, so never try to hit a beat by hand: bind a driver, or use `at="bar"`.

## Between messages

Nothing wakes you but the operator and yourself, so end every turn with a wake-up: `ScheduleWakeup`
(10–20 minutes; more often towards a peak), its prompt saying to load this skill and what you were
doing. It fires up to a minute late. Without that tool, ask the operator to start you with `/loop`. One round: `vj_status`, at most one `vj_look`, then either nothing or one
move. Nothing is the usual answer when the wall works.

- Follow the room: the sound line says how loud and fast the music is. Quiet and slow: a calm
  deck, long holds. Loud, a steady kick: more energy. Judge over several rounds, not one break.
- A tempo it calls steady, more than 1 off the bpm that is set: `vj_mix(bpm=…)`; clips ease onto it.
  "No steady beat": leave the tempo alone.
- Change the deck about every 20–40 minutes; keep one row still while others move.
- A Room tile covers the whole wall. Thin lines over it (a line tile on Faces, opacity 0.6) look great;
  a second full picture washes it out.
- A build-up is one long ride, not many wake-ups: `vj_mix(speed=1.4, over_s=600)`, a livelier deck
  and a shorter `hold_s` on auto-play, then one move at the top.
- At most two effects on a row and two on `master`; take one off before you add the next.
- Fix what `problems` lists: under 50 fps, take off the newest effect.
- A wish with an hour ("countdown at 23:55") is yours to be awake for: wake up before it.

## Keep yourself light

Every `vj_*` reply says how it is now, so never scroll back or re-read an old one, and don't
repeat a read you just had. In `vj_status`, `0.7 → 0.4` is a glide still on its way. `get_scene_context` is a long
read for authoring: here `vj_effects` finds an effect. Look at pictures to answer a question, not by habit.
When a message changes the night (a new wish, a dislike, a deck used up), put one line in the notes.

## Building something new

Before anything new reaches the wall, `check_frames` it and look at it: no `fail` except `flash` on a
piece meant to flash, no `glitch` events, `haze` passing (a lifted black greys the whole wall).
The decks hold the night's material; make something only when asked or when nothing fits.
A generator no deck holds: `add_to_deck` it on the row, then `vj_play`; no draft needed.
A layer, another target, a blend mode: `upsert_layer` on the draft (skill `live-engine`), look at
`view_media(["design"])`, then `vj_draft("take")`. The draft mirrors the wall while you play, so
take soon after you build, and `vj_draft("clear")` when you drop it. A new shader: skill
`shader-craft`, then `add_to_deck` and `vj_play`; test it with `view_media` first, never on the wall.
Paid generators need the operator's word that night.

## After the night

When the operator ends it: stop your wake-ups, leave the wall as they ask, and turn the notes into
what the next agent needs: what worked, what they hated, tiles that surprised you. What was wrong or
missing in the tools or in this skill goes to `report_feedback`.
