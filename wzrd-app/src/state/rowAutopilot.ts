// Row auto-play (show-room D9, Resolume's auto-pilot): a row switched on plays its
// next slot (row order) or a shuffled one (each tile once before any repeats, never
// the same twice in a row) each time the playing tile's play time is up. Set in the
// row header, kept per row in `decks.json` (`doc.layers[id].autopilot`, with the deck
// it steps through: the one shown when it was switched on, then the deck of each hand
// fire or cue on the row, `decks.ts::followDeck`; switching decks alone changes nothing).
//
// Play time: the tile's own (`Slot.auto.loops` / `.seconds`), else the row's
// (`autopilot.hold`), else Auto: one loop of a clip, 8 bars of a generator (it has no
// loop, so a "loops" time on a generator is Auto too; seconds work for both). A tile
// switched off (`Slot.auto.off`) is never picked, but plays out its time when fired by hand.
//
// It acts on the leg the row plays (the wall if fired, the draft if only cued),
// through `clips.ts::playSlot` like a click, so the layer's FX chain stays; it never
// moves the aim or the selection. A wall step mirrors onto the draft like any fire, so
// while the operator has cued something else on the row (another clip, or a stop) it
// holds: the cue is their "next", and stepping would overwrite it without a word. It skips NEW slots (an agent's arrival never
// reaches the wall without a human act; with the AGENT switch on that act was made), missing or converting files and generators
// whose shader is gone. Nothing plays on the row: it waits for the first click.
//
// "Finished a loop" reads the engine's clip transport (`clip.transport`, a queued
// read) at 4 Hz for each row on auto-play: the position wrapping back is a loop; a
// bounce counts its out-and-back by time.

import { useEffect } from 'react';
import { clipTransport, type LegName } from '../api/ipc';
import { clipPlayerOf, clipsByLayer, isGeneratorPath, playSlot } from './clips';
import { autoplayOn, followLayer, layerRow, rowRef, useDecks, type Slot } from './decks';
import type { Hold, RowInfo } from './deckRows';
import { agentLive } from './agentLive';
import { useStore } from './store';

const TICK_MS = 250;
const GENERATOR_BARS = 8;

type Watch = { leg: LegName; path: string; last: number | null; since: number; beats: number; loops: number; /** The tile auto-play stepped from. */ from?: string };
/** A refusal (its probe and the retry included) shows within this long. */
const REFUSED_WITHIN_MS = 15_000;

/** Where each auto-play row stood at the last tick. */
const watching = new Map<string, Watch>();
/** Shuffle's bag per row: the tiles played since it last ran out. */
const shuffled = new Map<string, Set<string>>();
let busy = false;
/** Per row, the tiles that didn't stay on when auto-play fired them (the engine refused one:
 *  too heavy, a broken file), until when to skip them. Else `next` would try the same one forever. */
const refused = new Map<string, Map<string, number>>();
const REFUSED_MS = 10 * 60_000;
/** Rows the operator just retriggered, until when: the jump back is not a loop. */
const retriggered = new Map<string, number>();

/** A tile's RETRIGGER (`actions.ts::fireSlot`) seeks a row's wall clip back to its
 *  in point: count its play time from there, not as a loop that just wrapped. */
export function autopilotRetriggered(layer: string) {
  retriggered.set(layer, performance.now() + 2 * TICK_MS);
}

const beatsOf = (leg: LegName) => useStore.getState().transport?.[leg]?.beats ?? 0;
const fresh = (leg: LegName, path: string): Watch => ({ leg, path, last: null, since: performance.now(), beats: beatsOf(leg), loops: 0 });

/** The slots auto-play may play on a row: filled, reviewed (not NEW, unless an agent runs
 *  the wall), not switched off, playable now. */
function playable(slots: Slot[]): NonNullable<Slot>[] {
  const { missing } = useDecks.getState();
  const { catalog } = useStore.getState();
  const trusted = agentLive();
  return slots.filter(
    (s): s is NonNullable<Slot> => !!s && (!s.new || trusted) && !s.auto?.off && !missing.has(s.path) && (!s.generator || !!catalog[s.generator]),
  );
}

/** The slot after `path` in row order (`next`) or the shuffle bag's pick; null when there is no other. */
function nextSlot(row: Slot[], path: string, mode: 'next' | 'random', layer: string): NonNullable<Slot> | null {
  const skip = refused.get(layer);
  const ok = playable(row).filter((s) => (skip?.get(s.path) ?? 0) < performance.now());
  const others = ok.filter((s) => s.path !== path);
  if (!others.length) return null;
  if (mode === 'random') {
    const bag = shuffled.get(layer) ?? new Set<string>();
    shuffled.set(layer, bag);
    bag.add(path);
    let pool = others.filter((s) => !bag.has(s.path));
    if (!pool.length) {
      bag.clear();
      bag.add(path);
      pool = others;
    }
    const pick = pool[Math.floor(Math.random() * pool.length)];
    bag.add(pick.path);
    return pick;
  }
  // From where `path` sits in the row, even when it is itself off or not on this deck (-1: from the start).
  const at = row.findIndex((s) => s?.path === path);
  for (let k = 1; k <= row.length; k++) {
    const s = row[(at + k) % row.length];
    if (s && s.path !== path && ok.includes(s)) return s;
  }
  return others[0];
}

/** Count the loops the clip `w` watches has finished (into `w.loops`). */
async function countLoops(w: Watch, layer: string): Promise<void> {
  const st = useStore.getState();
  const json = w.leg === 'live' ? st.liveSceneJson : st.sceneJson;
  const player = clipPlayerOf(json, layer);
  if (!player) return;
  const t = await clipTransport(player, w.leg).catch(() => null);
  if (!t || t.paused || t.rate === 0 || t.duration_s <= 0) return;
  if (t.bounce) {
    const loop = (2 * (t.out - t.in) * t.duration_s) / Math.abs(t.rate);
    w.loops = Math.floor((performance.now() - w.since) / (loop * 1000));
    return;
  }
  const last = w.last;
  w.last = t.position_s;
  if (last != null && (t.rate > 0 ? t.position_s < last - 0.05 : t.position_s > last + 0.05)) w.loops++;
}

/** Is the play time of what `w` watches up? */
async function timeUp(w: Watch, layer: string, hold: Hold): Promise<boolean> {
  if (hold.seconds) return performance.now() - w.since >= hold.seconds * 1000;
  if (isGeneratorPath(w.path)) {
    // A restarted engine counts beats from 0 again: so does the row, or it would wait hours.
    w.beats = Math.min(w.beats, beatsOf(w.leg));
    return beatsOf(w.leg) - w.beats >= GENERATOR_BARS * 4;
  }
  await countLoops(w, layer);
  return w.loops >= (hold.loops ?? 1);
}

type Clips = Record<string, string[]>;

/** One auto-play row, one tick: start watching what plays, or step when its time is up. */
async function stepRow(layer: string, info: RowInfo, wall: Clips, cue: Clips) {
  const pilot = info.autopilot!;
  const deck = useDecks.getState().doc?.decks.find((d) => d.name === pilot.deck);
  const live = wall[layer] ?? [];
  const draft = cue[layer] ?? [];
  const leg: LegName | null = live.length ? 'live' : draft.length ? 'design' : null;
  const cued = leg === 'live' && (draft.length !== live.length || draft.some((p, i) => p !== live[i]));
  if (!deck || !leg || cued) return void watching.delete(layer);
  const path = (leg === 'live' ? live : draft)[0];
  const w = watching.get(layer);
  // New to this clip, or just retriggered (a read in flight may predate the seek): count afresh.
  const restarted = (retriggered.get(layer) ?? 0) > performance.now();
  if (!w || w.path !== path || w.leg !== leg || restarted) {
    // Back on the tile it had just stepped from: the one it fired was refused.
    if (w?.from === path && w.leg === leg && !restarted && performance.now() - w.since < REFUSED_WITHIN_MS) {
      if (!refused.has(layer)) refused.set(layer, new Map());
      refused.get(layer)!.set(w.path, performance.now() + REFUSED_MS);
    }
    return void watching.set(layer, fresh(leg, path));
  }
  retriggered.delete(layer);
  const row = deck.rows[layerRow(layer)] ?? [];
  const own = row.find((s) => s?.path === path)?.auto;
  const hold: Hold = own?.loops || own?.seconds ? own : pilot.hold ?? {};
  if (!(await timeUp(w, layer, hold))) return;
  const next = nextSlot(row, path, pilot.mode, layer);
  const ref = rowRef(layerRow(layer));
  // Nothing else to play: start counting the next round.
  if (!next || !ref) return void watching.set(layer, fresh(leg, path));
  const id = playSlot(next, ref, leg);
  if (id && id !== ref.layer) void followLayer(ref.layer, id);
  watching.set(id || layer, { ...fresh(leg, next.path), from: path });
}

async function tick() {
  const { doc } = useDecks.getState();
  const st = useStore.getState();
  if (!doc || !st.sceneJson) return;
  const on = Object.entries(doc.layers ?? {}).filter(([, r]) => autoplayOn(r.autopilot));
  const ids = new Set(on.map(([layer]) => layer));
  for (const map of [watching, shuffled, refused]) for (const id of map.keys()) if (!ids.has(id)) map.delete(id);
  if (!on.length) return;
  const wall = clipsByLayer(st.liveSceneJson);
  const cue = clipsByLayer(st.sceneJson);
  for (const [layer, info] of on) await stepRow(layer, info, wall, cue);
}

/** App-level: runs while any row is on auto-play, whatever the room. */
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
