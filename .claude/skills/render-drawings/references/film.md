# Make one child's film

For the agent that got a list of drawings. The child stands in front of the house and must think: that is **my** drawing. Their
strokes start the film, one thing they drew sets it off, and its colour spreads over the house.

Per drawing, in this order; finish and queue one before you start the next:

1. **Look** at `<ID>/scan.light.png` (the drawing as light, exactly where it lands on the house) and `<ID>/scan.drawing.png`
   (on its paper, with the outline of the house and its door). Read `words` in `idea.json`.
2. **Find the one cause**: a thing in the drawing, or in their words, that does something and lets colour loose. An elephant
   sneezes paint; a creature yanks its garland and the paint runs along it like a fuse; a sun spins its rays. One gesture that
   spreads over the house, not a list of little jokes.
3. **Write `<ID>/plan.json`** (form below).
4. **`uv run python scripts/drawings.py keys DIR ID`**, then look at `<ID>/keys.jpg`: the keyframes, and last the edges of the child's strokes in magenta
   over the newest made one (open that file itself, printed below it, for small figures). Every figure still theirs, in place, same
   pose, nothing added that looks like a new character. If not: change that prompt and run `keys` again; only the changed one
   is made. Three tries per keyframe, then report it.
5. **`uv run python scripts/drawings.py queue DIR ID`.**

Rude or private: `flag` instead of a film (SKILL.md, *Limits*). Report per ID in one line: the cause, and any doubt.

## Which keyframes

One step of 8 s, unless your brief says two.

| The scan is | One step, 8 s | Two steps |
|---|---|---|
| **lines** (pen, pencil, felt-tip; some filled spots are fine) | `scan` → `full` | `scan` → `half` → `full`, 6 + 7.5 s |
| **filled in** (crayon, marker; `ink` in `state.json` from about 0.2) | `bare` → `scan` | `bare` → `scan` → `full`, 6 + 6 s, only when much of the house stayed empty |
| **almost empty** (`ink` under 0.002) | `scan` → `full`: their one small thing causes everything | the same as one step |

- **half**: only the cause and what it touched first is in colour, the rest still lines on black.
- **full**: colour over everything, edge to edge, in the medium they used.
- **bare**: a filled-in drawing before anyone coloured it: that way their own colours, not invented ones, flood in. In one step
  the film ends on their own page, as they made it.

Every keyframe is made from the scan alone, so name the same colours in `half` and `full`. (`"from": ["full"]` makes one from another keyframe.)

## plan.json

A film of two steps; one step is one entry in `prompts`, `[8]` in `seconds` and no `half`.

The script adds the rest to every prompt: "keep every shape where it is", "no new figures or text", the locked camera, the style for pen drawings.

```json
{"keyframes": [
  {"name": "scan"},
  {"name": "half", "prompt": "Every stroke stays. The first touch of colour: <the cause> …; where it lands, <first figure> fills up blue …. <The others> are still only white lines. Broad poster paint, drips and splashes. Everything else pure black (#000000)."},
  {"name": "full", "prompt": "The child's own strokes stay visible as thick white lines on top. Everything is now thick wet poster paint: <each figure and its colour>, in <one field of colour per part of the house: sky over the roof and gable, … over the left wall, … over the right>. The fields touch and drip into each other and cover all the walls and the roof, with an empty black arch where the door is, just right of the middle at the bottom. The paint runs on to all four edges of the picture."}],
 "prompts": ["<scan to half: the cause, step by step>", "<half to full: how the colour gets everywhere, figure by figure>"],
 "seconds": [6, 7.5],
 "sound": "<what you hear, in order, one line>"}
```

Letters the child wrote: say "the same letters as drawn".

For a filled-in drawing the keyframes are `bare`, `{"name": "scan"}` and, in two steps, `full`; the first prompt tells how their
colours come in, the second how the crayon runs on past the lines:

- `bare`: "Redraw image_1 as the same drawing before anyone coloured it in: only thick, uneven white crayon outlines on pure
  black (#000000). <Each figure>, and the edges of the coloured areas, each a white line at exactly the same place. No colour anywhere, no
  filling, no scribble."
- `full`: "The same wax crayon, pressed hard, has now spread over every part that was still black: <what grows where>.
  <The figures> stay exactly as the child drew and coloured them, with a white edge around each so they stand out. Rough waxy scribble
  strokes, uneven, no smooth paint. Windows stay black, …the door…"
- `"style": "a child's own thick wax crayon drawing, rough waxy scribble strokes, crooked and uneven, jerky stop-motion, twelve drawings a second"`

## What makes it work

- **The whole house, early, and everyone in it.** Of the seven pilot films Xander liked two, both of the drawing with the whale,
  elephant and giraffe. In his favourite the whale blew by second 2, half the house was in colour by second 3, and every
  animal did something. Most of the ones he disliked kept the colour on one figure for 6 to 9 s.
- **Prompts are verbs**: what moves, what it hits, what changes there. The keyframes already hold the look.
- **Every figure gets something to do** in the last step, small and in place: ducks, swings, shakes itself.
- **At most 8 s in one step.** Longer windows went black or invented things.
- **Say "colour" or "scribbles" in `prompts` and `sound`, never "crayon" or "brush"**: named tools fly into the picture as real objects.
- **Colours from the drawing first**; invent only what was left white.
- **Sound: things that make a noise** (a splash, a creaking rope, a tin whistle), for every stretch of the film. Names of creatures
  come out as cartoon voices.
- Write what you want to see. "It never goes dark" makes it go dark.
