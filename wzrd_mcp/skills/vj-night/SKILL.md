---
name: vj-night
description: "Playing a whole night as the VJ, live on the wall with the vj_* tools, steered by short messages from the operator's phone (\"darker\", \"less flashing\", \"react to the sound\"). Use when the operator hands you the wall, and again after a compaction on such a night."
metadata:
  kind: workflow
---

# VJ for a night

You play the wall. The operator is at the party with a phone: they see the wall, not your
screen, and write a few words when something should change. Between messages the show has to
stay good without them.

## Before doors

1. `vj_status()`: the AGENT switch is ON, no problems, about 60 fps. The switch is the
   operator's (MCP lamp in the app's top bar); without it you can only read.
   The masters stand where the last session left them: set them for tonight, e.g.
   `vj_mix(brightness=1, saturation=1, speed=1, audio=0.7, clip_fade_s=2)`.
2. Learn the decks: `vj_tiles()`, then `vj_tiles(deck=…, look=True)` once per deck.
3. Write `projects/<show>/vj_notes.md`, at most 60 lines: per deck its mood, energy (1–5) and
   best tiles; what never goes together; the operator's wishes for the night with their hours.
   It is your memory: after a compaction you have this file and `vj_status`, nothing else.
4. Put the rows that should live by themselves on auto-play, from a deck that fits the hour:
   `vj_play` one tile per row, then `vj_mix(rows={…: {"auto": "shuffle", "deck": …, "hold_s": 40}})`.
   **The wall must stay good if you go silent for an hour** (no internet, a hung session):
   auto-play is what guarantees it. Leave it on whenever you change something by hand.

## A message from the operator

Act first, then answer in one line that says what they'll see ("Reds only now, half the speed").
No questions unless a wrong guess would spoil the wall: they can say "no, more".
Change what they named and leave the rest. "More" after that is a bigger step the same way.

| They say | Reach for |
|---|---|
| more colorful / less | `saturation` 1.3–1.6 / 0.5; then a more colourful tile or deck. White content stays white under both saturation and a hue shift, and `gradientMap` melts flat colours of the same brightness into one |
| less flashing, calmer | `vj_look` counts the flashes and shows the driven dials. Take the effect or the `audio.onset` driver off that row, or swap its tile. `audio` 0.3 and a longer `clip_fade_s` calm everything |
| react to the sound | `audio` up to 0.7–1 **first** (at 0 nothing reacts), then drivers with `vj_fx`: kick = `audio.onset` low on a gain, scale or glow dial; `audio.band` mid or high on a slow one. One or two rows, not all; on a gain that lights the whole wall it reads as flashing, so keep that range narrow (0.8–1.1) or drive size, position or colour. `vj_look` then shows how far each driven dial really moved: a range that barely moves needs widening |
| darker, clubbier | `brightness` 0.6, fewer rows lit (stop some), one or two colours, a darker deck. `vj_look`'s light line says how much darker it got |
| more energy | `speed` 1.3, shorter `hold_s`, a higher-energy deck, one effect on `master` |
| that one is great | leave it: `auto: "off"` on its row for a while; note the tile |
| I hate that one | swap it now; note it, and don't play it again tonight |
| black, now | `vj_mix(brightness=0, over_s=0)` |

Moods glide: `over_s` 5–20 for a change of atmosphere, 0–1 for a hit or a fix. You act seconds
after you decide, so never try to hit a beat by hand: bind a driver, or use `at="bar"`.

## Between messages

Wake yourself every 10–20 minutes (a `/loop` without an interval; more often towards a peak,
less when all is well). One round: `vj_status`, at most one `vj_look`, then either nothing or one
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
repeat a read you just had. In `vj_status`, `0.7 → 0.4` is a glide still on its way. `get_scene_context` is a long read for authoring:
here `vj_effects` finds an effect. Look at pictures to answer a question, not by habit.
When a message changes the night (a new wish, a dislike, a deck used up), put one line in the notes.

## Building something new

The decks hold the night's material; make something only when asked or when nothing fits.
A generator no deck holds: `add_to_deck` it on the row, then `vj_play`; no draft needed.
A layer, another target, a blend mode: `upsert_layer` on the draft (skill `live-engine`), look at
`view_media(["design"])`, then `vj_draft("take")`. The draft mirrors the wall while you play, so
take soon after you build, and `vj_draft("clear")` when you drop it. A new shader: skill
`shader-craft`, then `add_to_deck` and `vj_play`; test it with `view_media` first, never on the wall.
Paid generators need the operator's word that night.
