// A layer's effect chain as the FX stack shows it: a source on top, then its effects
// in signal order (show-room-redesign D6). The scene keeps the engine's shape
// (`layer.stages[]` then the layer's own `effect`, render-engine.md §2.1); this module
// reads that into a card list and writes an edited list back, so every FX-stack edit
// (remove, move, bypass, duplicate, replace) is "edit a list" instead of a case per
// position. No store writes, no commits (`actions.ts` does those); it imports
// `clips.ts` for `isGeneratorLayer`, which pulls in the store, so node can't load it alone.
//
// The rules the write keeps:
// - **The layer's id stays the chain's top.** Whatever effect ends up last runs under
//   the layer's id (its fader, mute, deck link and pins hang on it); an effect that
//   leaves the top becomes a stage under a fresh id. `moves` says which ids changed,
//   so the caller can carry that effect's pins (dials, `@bypass`) along.
// - **The clip rides on the first effect.** With no source entry, the clip the chain
//   plays is the first effect's `image`: reordering or removing effects re-seats it.
// - **A source entry never moves.** A generator (a deck slot's `gen_<id>`, or any effect
//   that makes its own picture) or a plain-clip stage feeds the chain from the top.
// - **The layer stays a deck row** (show-room D4): with its last effect off, a generator
//   source plays through `videoClip` under the layer's own id (read back as `plain` over
//   the source), never as a layer of its own.

import { PLAIN_CLIP, effectName, needsClip, uniqueId, type Layer, type Stage } from './scene';
import { isGeneratorLayer } from './clips';
import type { EffectInput } from './store';

export type ChainEntry = { id: string; effect: any; params: Record<string, any> };

type Catalog = Record<string, { inputs: EffectInput[]; memory?: boolean }>;

export type Chain = {
  /** What the chain starts from when it isn't a clip read by the first effect: a
   *  generator, or a plain-clip stage. */
  source: ChainEntry | null;
  /** The `image` the first effect reads (no source entry); `undefined` = no clip. */
  clip: any;
  /** A plain-clip layer with no effects: the effect its clip (or its source) plays through. */
  plain: ChainEntry | null;
  /** The effects, first to last. The last one runs as the layer itself. */
  fx: ChainEntry[];
};

const entry = (e: Stage | Layer): ChainEntry => ({ id: e.id, effect: e.effect, params: { ...(e.params ?? {}) } });

/** An entry that makes the picture rather than filtering one. */
function isSource(e: ChainEntry, catalog: Catalog, lone: boolean): boolean {
  if (isGeneratorLayer(e.id)) return true;
  // A plain clip alone is "no effect" (`plain`); under effects it's the source stage.
  if (e.effect === PLAIN_CLIP) return !lone;
  return typeof e.effect === 'string' && !needsClip(catalog[e.effect]);
}

export function readChain(layer: Layer, catalog: Catalog): Chain {
  const all = [...(layer.stages ?? []).map(entry), entry(layer)];
  if (all.length === 1 && all[0].effect === PLAIN_CLIP) {
    return { source: null, clip: all[0].params.image, plain: all[0], fx: [] };
  }
  if (all.length === 2 && all[1].effect === PLAIN_CLIP && isSource(all[0], catalog, false)) {
    return { source: all[0], clip: undefined, plain: all[1], fx: [] };
  }
  const source = isSource(all[0], catalog, all.length === 1) ? all[0] : null;
  const fx = source ? all.slice(1) : all;
  return { source, clip: source ? undefined : fx[0]?.params.image, plain: null, fx };
}

/** An effect that keeps a memory may not read another stage: the engine crashes on
 *  it (wgpu binds its memory texture and writes it in one pass; backlog "memory stage
 *  over a stage"). So one may run first (reading the clip) or last (the layer's own),
 *  never in between. Returns the offending effect, or null. */
export function memoryInTheMiddle(chain: Chain, catalog: Catalog): string | null {
  const all = [...(chain.source ? [chain.source] : []), ...chain.fx];
  for (let i = 1; i < all.length - 1; i++) {
    const name = effectName(all[i].effect);
    if (catalog[name]?.memory) return name;
  }
  return null;
}

export type ChainWrite = {
  /** Old id → new id of every effect whose id changed (its pins move with it). */
  moves: Map<string, string>;
  /** Ids that are gone (their effect's pins go). */
  removed: string[];
};

/**
 * Write `next` back into `layers[i]` in place. `before` is the chain it was read as
 * (for `removed`), `taken` every id in the scene(s), `plainParams` the dials a plain
 * clip starts with when the last effect comes off.
 */
export function writeChain(
  layers: Layer[],
  i: number,
  before: Chain,
  next: Chain,
  taken: Set<string>,
  plainParams: Record<string, any>
): ChainWrite {
  const kept = new Set(entries(next).map((e) => e.id).filter(Boolean));
  const removed = entries(before).map((e) => e.id).filter((id) => id && !kept.has(id));
  return next.fx.length ? rewrite(layers[i], next, taken, removed) : collapse(layers, i, next, removed, plainParams);
}

const entries = (c: Chain): ChainEntry[] => [...(c.source ? [c.source] : []), ...c.fx];

/** `params` with the clip set to `clip` (`undefined` = none). */
function withClip(params: Record<string, any>, clip: any): Record<string, any> {
  const { image: _old, ...rest } = params;
  return clip === undefined ? rest : { ...rest, image: clip };
}

/** The last effect came off. */
function collapse(layers: Layer[], i: number, next: Chain, removed: string[], plainParams: Record<string, any>): ChainWrite {
  const b = layers[i];
  const moves = new Map<string, string>();
  // The layer's own pins were the removed top's: cleared, then the source's land.
  const gone = removed.includes(b.id) ? removed : [...removed, b.id];
  const src = next.source;
  if (src && isGeneratorLayer(src.id)) {
    // A deck generator keeps its stage (its id links its slot) under a plain layer.
    b.effect = PLAIN_CLIP;
    b.params = withClip(next.plain?.params ?? plainParams, undefined);
    b.stages = [{ id: src.id, effect: src.effect, params: src.params }];
    return { moves, removed: gone.filter((id) => id !== src.id) };
  }
  if (src) {
    if (src.id !== b.id) moves.set(src.id, b.id);
    b.effect = src.effect;
    b.params = src.params;
  } else {
    b.effect = PLAIN_CLIP;
    b.params = withClip(next.plain?.params ?? plainParams, next.clip);
  }
  delete b.stages;
  return { moves, removed: gone };
}

/** Effects remain: the last runs as the layer, the rest (and the source) as stages. */
function rewrite(b: Layer, next: Chain, taken: Set<string>, removed: string[]): ChainWrite {
  const moves = new Map<string, string>();
  // The clip rides on the first effect (a fed effect ignores a scene `image` anyway).
  const fx = next.fx.map((e) => ({ ...e, params: next.source ? { ...e.params } : withClip(e.params, undefined) }));
  if (!next.source && next.clip !== undefined) fx[0].params.image = next.clip;
  const all = [...(next.source ? [next.source] : []), ...fx];
  const top = all.pop()!;
  if (top.id && top.id !== b.id) moves.set(top.id, b.id);
  const stages: Stage[] = all.map((e) => ({ id: stageId(e, b.id, taken, moves), effect: e.effect, params: e.params }));
  b.effect = top.effect;
  b.params = top.params;
  if (stages.length) b.stages = stages;
  else delete b.stages;
  return { moves, removed };
}

/** A stage keeps its id; a new effect, or the layer's top moving down, gets a fresh one. */
function stageId(e: ChainEntry, layerId: string, taken: Set<string>, moves: Map<string, string>): string {
  if (e.id && e.id !== layerId) return e.id;
  const id = uniqueId(`${layerId}_${effectName(e.effect)}`, taken);
  taken.add(id);
  if (e.id) moves.set(e.id, id);
  return id;
}
