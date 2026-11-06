# Growth fields — organic shape filling as one image

**Status:** phases 1–3 shipped 2026-11-05. **Phase 4 (live seeds) is ON HOLD — don't start
it until Xander lifts the hold.** What shipped and how it works:
[mcp-server.md](../reference/mcp-server.md) "Growth maps and `growth_mask`",
[render-engine.md](../reference/render-engine.md) §2.4 (the map decode),
[effects-library.md](../reference/effects-library.md) (`growthBloom` / `growthReveal`),
[operator-ui.md](../reference/operator-ui.md) "FX stack" (+ Add effect runs it over the chain).

## Open (phases 1–3)

- **Look gate, Xander's call.** The three maps' seeds and costs are the prototype's best
  looks, frozen in `wzrd/conditioning.py` (`growth_regions` / `growth_wall` /
  `growth_rise`); retune there if the look asks for it (no config system). Sheets of
  `fey` and `kasbah_test2` were made; Xander hasn't judged them yet.
- **Territories leak a little of style 1.** In the `fey` territories render (3 seeds, very
  different styles) each seed got its own style, but thin patches of the "unclaimed" style
  showed where territories meet or clear. Unclear whether TextureFlow's k-means clusters
  per frame or over the clip; if it matters, test a hard-edged `territories_mask` vs the
  soft one, and a dark plain image as style 1.
- **`climb`** (cheaper upward moves in the graph) was dropped; `growth_rise` climbs from the
  ground by its seeds alone. Add it only if a look asks.
- Rejected (keep rejected): G/B channel packing of a part id / second clock (a psychedelic
  thumbnail, breaks white-is-the-feature for generators); a `fill` cycle for masks (ends
  grown: a whole-wall cut at the loop's wrap); Hit restarting a fill (a whole-wall flash per
  onset).

## Phase 4 — live seeds (ON HOLD — deferred)

**Don't start this until Xander lifts the hold.** Recorded so the design isn't lost.

**Goal:** growth that starts where and when something happens live. The operator clicks a
point on the wall in the app, an onset spawns a bloom on a pale spot, or an agent places
seeds, and the growth reacts at once, with several blooms overlapping. Phases 1–3 cannot do
this: their seeds are baked into the maps.

**Is a Rust port needed for speed?** No. scipy already solves a canvas in 0.2–0.4 s, and the
hub writes the maps. A port only matters if the engine itself must solve fields for seeds
that arrive live. Two designs:

**B (recommended first): the original algorithm as a GPU cellular automaton.** A library
effect with memory (`fn update`, render-engine.md §2.4 "Memory": `"memory": {"steps": 4,
"scale": 0.5}`) plus slots (`fn tick`) for seeds. A memory texel holds (filled, arrival
time, territory, –). Each step, an unfilled texel with a filled neighbour fills with
probability `speed × noise / cost`, where `cost` comes from the conditioning maps and the
noise is correlated (fbm, not per-pixel: the exploration showed IID noise makes boxy
fronts). Slots hold up to N seeds with their spawn times. `Hit` spawns one at a hash-picked
pale point (`wall_weight`), and `layer.clearMemory` restarts. Pros: **no engine change**,
truly live, audio-reactive speed. Cons: the front advances ≤ 4 memory texels per frame
(≈ 8 canvas px at ½ scale), so crossing `fey` takes ~3 s at 60 fps: fine for blooms, too
slow for whole-wall sweeps. Memory is bounded by the layer's box, so whole-wall growth
needs a canvas layer. And the ½-scale front is softer.

**A (only if B's front looks too blocky or slow): a Rust Dijkstra in the engine.** Port
`wzrd.growth.arrival` (a bucket/radix queue: ~30–80 ms at half canvas) as `render-core/src/growth.rs`.
It solves on the surface-loading worker threads from the conditioning maps the engine
already decodes on the CPU (`surface.rs`), keyed by (field recipe, seed set). It lands an
`R16Float` half-canvas texture like region distance (slot 13). Cost: a new engine resource,
a new binding slot, cache eviction, the perf gate and its scenario (rule 12). Seeds arrive
by RPC/dial, and growth starts a few frames after the click. Must stay portable
(rule 1: pure Rust, no platform calls).

**Either way it also needs:** an app path from a click on the preview to a seed (check
[operator-ui.md](../reference/operator-ui.md) for an existing preview-click path and
`vj-tool-feature-survey.md` for how other VJ tools trigger at a point), and a decision on
how many simultaneous seeds an operator really uses.

**Open questions for when the hold lifts:** is click-to-seed wanted at all, or is
knob-scrubbing baked fields (phase 2 Manual) enough on stage? Onsets spawning blooms, or
only the operator? And B's speed cap: acceptable, or is A needed from the start?
