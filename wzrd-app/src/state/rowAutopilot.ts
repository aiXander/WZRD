// Row auto-pilot (show-room D9, Resolume's): a row set to Next or Random plays the
// next (or a random) slot of its row each time the playing clip finishes one loop; a
// generator, which has no end, every 8 bars. Set in the row header, kept per row in
// `decks.json` (`doc.layers[id].autopilot`, with the deck that was shown when it was
// switched on: switching decks doesn't change it).
//
// It acts on the leg the row plays (the wall if fired, the draft if only cued),
// through `clips.ts::playSlot` like a click, so the layer's FX chain stays; it never
// moves the aim or the selection. A wall step mirrors onto the draft like any fire, so
// while the operator has cued something else on the row (another clip, or a stop) it
// holds: the cue is their "next", and stepping would overwrite it without a word. It skips NEW slots (an agent's arrival never
// reaches the wall without a human act), missing or converting files and generators
// whose shader is gone. Nothing plays on the row: it waits for the first click.
//
// "Finished a loop" reads the engine's clip transport (`clip.transport`, a queued
// read) at 4 Hz for each row on auto-pilot: the position wrapping back is a loop; a
// bounce counts its out-and-back by time.

import { useEffect } from 'react';
import { clipTransport, type LegName } from '../api/ipc';
import { clipPlayerOf, clipsByLayer, isGeneratorPath, playSlot } from './clips';
import { followLayer, layerRow, rowRef, useDecks, type Slot } from './decks';
import { useStore } from './store';

const TICK_MS = 250;
const GENERATOR_BARS = 8;

type Watch = { leg: LegName; path: string; last: number | null; since: number; beats: number };

/** Where each auto-pilot row stood at the last tick. */
const watching = new Map<string, Watch>();
let busy = false;
/** Rows the operator just retriggered, until when: the jump back is not a loop. */
const retriggered = new Map<string, number>();

/** A tile's RETRIGGER (`actions.ts::fireSlot`) seeks a row's wall clip back to its
 *  in point: count its loop from there, not as one that just wrapped. */
export function autopilotRetriggered(layer: string) {
  retriggered.set(layer, performance.now() + 2 * TICK_MS);
}

const beatsOf = (leg: LegName) => useStore.getState().transport?.[leg]?.beats ?? 0;

/** The slots auto-pilot may play on a row: filled, reviewed (not NEW), playable now. */
function playable(slots: Slot[]): NonNullable<Slot>[] {
  const { missing } = useDecks.getState();
  const { catalog } = useStore.getState();
  return slots.filter((s): s is NonNullable<Slot> => !!s && !s.new && !missing.has(s.path) && (!s.generator || !!catalog[s.generator]));
}

/** The slot after `path` (Next) or another one at random; null when there is no other. */
function nextSlot(slots: NonNullable<Slot>[], path: string, mode: 'next' | 'random'): NonNullable<Slot> | null {
  const others = slots.filter((s) => s.path !== path);
  if (!others.length) return null;
  if (mode === 'random') return others[Math.floor(Math.random() * others.length)];
  const i = slots.findIndex((s) => s.path === path);
  return slots[(i + 1) % slots.length].path === path ? others[0] : slots[(i + 1) % slots.length];
}

/** Has the clip `w` watches finished a loop since the last tick? */
async function loopDone(w: Watch, layer: string): Promise<boolean> {
  const st = useStore.getState();
  const json = w.leg === 'live' ? st.liveSceneJson : st.sceneJson;
  const player = clipPlayerOf(json, layer);
  if (!player) return false;
  const t = await clipTransport(player, w.leg).catch(() => null);
  // After a retrigger (a read in flight may predate the seek): start counting afresh.
  if ((retriggered.get(layer) ?? 0) > performance.now()) {
    w.last = null;
    w.since = performance.now();
    return false;
  }
  retriggered.delete(layer);
  if (!t || t.paused || t.rate === 0 || t.duration_s <= 0) return false;
  if (t.bounce) {
    const loop = (2 * (t.out - t.in) * t.duration_s) / Math.abs(t.rate);
    return performance.now() - w.since >= loop * 1000;
  }
  const last = w.last;
  w.last = t.position_s;
  if (last == null) return false;
  return t.rate > 0 ? t.position_s < last - 0.05 : t.position_s > last + 0.05;
}

async function tick() {
  const { doc } = useDecks.getState();
  const st = useStore.getState();
  if (!doc || !st.sceneJson) return;
  const on = Object.entries(doc.layers ?? {}).filter(([, r]) => r.autopilot);
  for (const id of watching.keys()) if (!on.some(([layer]) => layer === id)) watching.delete(id);
  if (!on.length) return;
  const wall = clipsByLayer(st.liveSceneJson);
  const cue = clipsByLayer(st.sceneJson);
  for (const [layer, info] of on) {
    const deck = doc.decks.find((d) => d.name === info.autopilot!.deck);
    const live = wall[layer] ?? [];
    const draft = cue[layer] ?? [];
    const leg: LegName | null = live.length ? 'live' : draft.length ? 'design' : null;
    const cued = leg === 'live' && (draft.length !== live.length || draft.some((p, i) => p !== live[i]));
    if (!deck || !leg || cued) {
      watching.delete(layer);
      continue;
    }
    const path = (leg === 'live' ? live : draft)[0];
    const w = watching.get(layer);
    if (!w || w.path !== path || w.leg !== leg) {
      watching.set(layer, { leg, path, last: null, since: performance.now(), beats: beatsOf(leg) });
      continue;
    }
    const done = isGeneratorPath(path) ? beatsOf(leg) - w.beats >= GENERATOR_BARS * 4 : await loopDone(w, layer);
    if (!done) continue;
    const next = nextSlot(playable(deck.rows[layerRow(layer)] ?? []), path, info.autopilot!.mode);
    const ref = rowRef(layerRow(layer));
    if (!next || !ref) {
      // Nothing else to play: start counting the next loop.
      watching.set(layer, { ...w, since: performance.now(), beats: beatsOf(leg) });
      continue;
    }
    const id = playSlot(next, ref, leg);
    if (id && id !== ref.layer) void followLayer(ref.layer, id);
    watching.set(id || layer, { leg, path: next.path, last: null, since: performance.now(), beats: beatsOf(leg) });
  }
}

/** App-level: runs while any row is on auto-pilot, whatever the room. */
export function useRowAutopilot() {
  useEffect(() => {
    const timer = window.setInterval(() => {
      if (busy) return;
      busy = true;
      void tick().finally(() => (busy = false));
    }, TICK_MS);
    return () => window.clearInterval(timer);
  }, []);
}
