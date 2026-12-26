// What a hardware controller can drive: one id per control, resolved against the
// show as it is now. Every write goes through the same actions the mouse and the
// keyboard use (`actions.ts`, `decks.ts`), so the aim, the throttling and the undo
// history behave as they do on screen. The mapper (`midi.ts`) owns the hardware side.
//
// Ids are positional, so one mapping fits every show:
//
//   layer.<n>.opacity · .stop · .aim     the n-th deck row (rows are layers), 1-based
//   layer.prev · layer.next              move the aim a row up / down
//   slot.<r>.<c> · cue.<r>.<c>           fire / cue the tile in row r, column c
//   master.<name>                        brightness saturation speed audioListen
//                                        clipFade wallCorrection clipSound (old crossfade = clipFade)
//   mfx.<n>.strength · fx.<n>.strength   master effect n · the aimed layer's effect n
//   take clear blackout flash freeze tap resync
//   deck.prev · deck.next · deck.<n>     the deck tabs
//
// A fader's value is its position, 0..1, on the same scale as the on-screen fader.
// `mode.*` ids switch the controller's own modes and resolve in `midi.ts`.

import {
  aimLayer,
  clearCues,
  controlLeg,
  cueSlot,
  fireSlot,
  flash,
  fxStrength,
  legSceneJson,
  mixOf,
  resyncBeat,
  setChainStrength,
  setClipFade,
  setMaster,
  setMasterEffectStrength,
  setOpacity,
  setClipSound,
  setWallCorrection,
  stopRow,
  take,
  tapTempo,
  toggleBlackout,
  toggleFreeze,
} from './actions';
import { clipsByLayer } from './clips';
import { activeDeck, currentRows, setActive, useDecks, type DeckRow } from './decks';
import { readChain } from './fxChain';
import { BRIGHTNESS_CURVE, SPEED_CURVE } from './masterScale';
import { parseScene } from './scene';
import { useStore, type Masters } from './store';
import { posToSeconds, secondsToPos } from '../ui/fadeTime';

/** A pad or button light, in the colours an APC mini's pads have. A single-colour
 *  button shows any colour as on. */
export type Led = 'off' | 'green' | 'red' | 'yellow' | 'green_blink' | 'red_blink' | 'yellow_blink';

export type Target =
  | { kind: 'fader'; get: () => number | null; set: (pos: number) => void }
  | { kind: 'button'; press: (down: boolean) => void; led?: () => Led };

export type TargetKind = Target['kind'];

/** The last answer while the argument is the same one (scene JSON, by identity). */
function memo<A, R>(fn: (a: A) => R): (a: A) => R {
  let has = false;
  let key: A;
  let value: R;
  return (a) => {
    if (!has || a !== key) {
      key = a;
      value = fn(a);
      has = true;
    }
    return value;
  };
}

const clipsOn = { design: memo(clipsByLayer), live: memo(clipsByLayer) };
const layerIds = (json: string) => new Set((parseScene(json)?.layers ?? []).map((l) => l.id));
const idsOn = { design: memo(layerIds), live: memo(layerIds) };
const postIds = memo((json: string) => (parseScene(json)?.post ?? []).map((p) => p.id));

/** The shown deck's rows; a fader ride asks at message rate, so only rebuilt when the
 *  decks or a leg's scene changed. */
let rowsOf: { doc: unknown; design: string; live: string; rows: DeckRow[] } | null = null;
function rows(): DeckRow[] {
  const { doc } = useDecks.getState();
  const { sceneJson, liveSceneJson } = useStore.getState();
  if (!rowsOf || rowsOf.doc !== doc || rowsOf.design !== sceneJson || rowsOf.live !== liveSceneJson) {
    rowsOf = { doc, design: sceneJson, live: liveSceneJson, rows: currentRows() };
  }
  return rowsOf.rows;
}

/** The n-th row's layer (1-based), when it has one in a scene. */
const layerAt = (n: number): string | null => {
  const row = rows()[n - 1];
  return row && !row.dormant ? row.layer : null;
};

const onLeg = (layer: string) => idsOn[controlLeg()](legSceneJson(controlLeg())).has(layer);

/** The aimed layer's effects, in stack order, on the aimed leg. */
let fxOf: { json: string; layer: string | null; catalog: unknown; ids: string[] } | null = null;
function aimedFx(): string[] {
  const st = useStore.getState();
  const json = legSceneJson(controlLeg());
  if (!fxOf || fxOf.json !== json || fxOf.layer !== st.selectedLayerId || fxOf.catalog !== st.catalog) {
    const layer = (parseScene(json)?.layers ?? []).find((l) => l.id === st.selectedLayerId);
    fxOf = { json, layer: st.selectedLayerId, catalog: st.catalog, ids: layer ? readChain(layer, st.catalog).fx.map((e) => e.id) : [] };
  }
  return fxOf.ids;
}

// ---------- masters ----------

type Scale = { toPos: (v: number) => number; toValue: (p: number) => number; def?: number };
const linear = (max: number, def?: number): Scale => ({ toPos: (v) => v / max, toValue: (p) => p * max, def });
const fadeTime: Scale = { toPos: secondsToPos, toValue: posToSeconds };

/** A hardware fader has no double-click: near a master's resting value it lands on it. */
const DETENT = 0.012;

function legMaster(name: keyof Masters, scale: Scale): Target {
  return {
    kind: 'fader',
    get: () => {
      const v = useStore.getState().masters?.live[name];
      return v == null ? null : Math.min(1, scale.toPos(v));
    },
    set: (pos) => {
      const rest = scale.def == null ? null : scale.toPos(scale.def);
      setMaster(name, rest != null && Math.abs(pos - rest) < DETENT ? scale.def! : scale.toValue(pos));
    },
  };
}

function engineMaster(name: 'clipFade' | 'wallCorrection' | 'clipSound', scale: Scale, write: (v: number) => void): Target {
  return {
    kind: 'fader',
    get: () => {
      const v = useStore.getState().masters?.[name];
      return v == null ? null : scale.toPos(v);
    },
    set: (pos) => write(scale.toValue(pos)),
  };
}

const MASTERS: Record<string, () => Target> = {
  brightness: () => legMaster('brightness', { ...BRIGHTNESS_CURVE, def: 1 }),
  saturation: () => legMaster('saturation', linear(2, 1)),
  speed: () => legMaster('speed', { ...SPEED_CURVE, def: 1 }),
  audioListen: () => legMaster('audioListen', linear(1)),
  clipFade: () => engineMaster('clipFade', fadeTime, setClipFade),
  wallCorrection: () => engineMaster('wallCorrection', linear(1), setWallCorrection),
  clipSound: () => engineMaster('clipSound', linear(1), setClipSound),
};

// ---------- buttons ----------

const tap = (run: () => void): Target => ({ kind: 'button', press: (down) => down && run() });

const ACTIONS: Record<string, () => Target> = {
  take: () => tap(() => void take()),
  clear: () => tap(() => void clearCues()),
  blackout: () => tap(toggleBlackout),
  flash: () => ({ kind: 'button', press: flash }),
  freeze: () => tap(toggleFreeze),
  tap: () => tap(tapTempo),
  resync: () => tap(resyncBeat),
};

/** Move the aim `step` rows along the layers the scenes hold. */
function stepLayer(step: number) {
  const ids = rows().flatMap((r) => (r.layer && !r.dormant ? [r.layer] : []));
  if (!ids.length) return;
  const at = ids.indexOf(useStore.getState().selectedLayerId ?? '');
  aimLayer(ids[at < 0 ? (step > 0 ? 0 : ids.length - 1) : Math.min(ids.length - 1, Math.max(0, at + step))]);
}

function stepDeck(step: number) {
  const doc = useDecks.getState().doc;
  const names = doc?.decks.map((d) => d.name) ?? [];
  const at = names.indexOf(activeDeck(doc)?.name ?? '');
  if (names.length > 1 && at >= 0) void setActive(names[(at + step + names.length) % names.length]);
}

function slotTarget(r: number, c: number, cue: boolean): Target {
  const find = () => {
    const row = rows()[r - 1];
    const slot = row?.layer ? activeDeck(useDecks.getState().doc)?.rows[row.key]?.[c - 1] : null;
    return row?.layer && slot ? { row, layer: row.layer, slot } : null;
  };
  const plays = (leg: 'design' | 'live', layer: string, path: string) =>
    (clipsOn[leg](legSceneJson(leg))[layer] ?? []).includes(path);
  return {
    kind: 'button',
    press: (down) => {
      const hit = down ? find() : null;
      if (!hit) return;
      // A file that went missing can't play: the tile on screen says what to do.
      if (useDecks.getState().missing.has(hit.slot.path)) return useStore.getState().toast('That clip’s file is missing', 'warn');
      if (cue) cueSlot(hit.slot, hit.row.key, plays('design', hit.layer, hit.slot.path));
      else fireSlot(hit.slot, hit.row.key, plays('live', hit.layer, hit.slot.path));
    },
    led: () => {
      const hit = find();
      if (!hit) return 'off';
      if (plays('live', hit.layer, hit.slot.path)) return 'green';
      return plays('design', hit.layer, hit.slot.path) ? 'yellow_blink' : 'yellow';
    },
  };
}

function layerTarget(n: number, what: string): Target | null {
  if (what === 'opacity') {
    return {
      kind: 'fader',
      get: () => {
        const id = layerAt(n);
        return id && onLeg(id) ? mixOf(id).opacity : null;
      },
      set: (pos) => {
        const id = layerAt(n);
        if (id && onLeg(id)) setOpacity(id, pos);
      },
    };
  }
  const playsOnWall = () => {
    const id = layerAt(n);
    return !!id && (clipsOn.live(legSceneJson('live'))[id]?.length ?? 0) > 0;
  };
  if (what === 'stop') {
    return {
      kind: 'button',
      press: (down) => {
        const row = rows()[n - 1];
        if (down && row && playsOnWall()) stopRow(row.key, 'wall');
      },
      led: () => (playsOnWall() ? 'green' : 'off'),
    };
  }
  if (what === 'aim') {
    return tap(() => {
      const id = layerAt(n);
      if (id) aimLayer(id);
    });
  }
  return null;
}

function strengthTarget(id: () => string | undefined, write: (id: string, v: number) => void, leg: () => 'design' | 'live'): Target {
  return {
    kind: 'fader',
    get: () => {
      const e = id();
      return e ? fxStrength(useStore.getState().overrides[leg()][e]) : null;
    },
    set: (pos) => {
      const e = id();
      if (e) write(e, pos);
    },
  };
}

/** The control behind an id, or null when the id means nothing. A control with
 *  nothing behind it right now (row 7 of a 4-layer show) still resolves: its fader
 *  reads null and its button does nothing. */
export function resolve(id: string): Target | null {
  const [head, a, b] = id.split('.');
  const n = Number(a);
  const whole = Number.isInteger(n) && n >= 1;
  switch (head) {
    case 'layer':
      if (a === 'prev' || a === 'next') return tap(() => stepLayer(a === 'next' ? 1 : -1));
      return whole && b ? layerTarget(n, b) : null;
    case 'slot':
    case 'cue': {
      const c = Number(b);
      return whole && Number.isInteger(c) && c >= 1 ? slotTarget(n, c, head === 'cue') : null;
    }
    case 'master':
      // `crossfade` was the TAKE fade, merged into the clip fade: old mappings follow it.
      return MASTERS[a === 'crossfade' ? 'clipFade' : a]?.() ?? null;
    case 'mfx':
      return whole && b === 'strength'
        ? strengthTarget(() => postIds(useStore.getState().sceneJson)[n - 1], setMasterEffectStrength, () => 'design')
        : null;
    case 'fx':
      return whole && b === 'strength' ? strengthTarget(() => aimedFx()[n - 1], setChainStrength, controlLeg) : null;
    case 'deck':
      if (a === 'prev' || a === 'next') return tap(() => stepDeck(a === 'next' ? 1 : -1));
      return whole
        ? tap(() => {
            const name = useDecks.getState().doc?.decks[n - 1]?.name;
            if (name) void setActive(name);
          })
        : null;
    default:
      return a == null ? ACTIONS[head]?.() ?? null : null;
  }
}

/** What kind of hardware an id takes, without resolving it. */
export const kindOf = (id: string): TargetKind => (/^master\.|\.(opacity|strength)$/.test(id) ? 'fader' : 'button');

const MASTER_NAMES: Record<string, string> = {
  brightness: 'Master brightness',
  saturation: 'Saturation',
  speed: 'Speed',
  audioListen: 'Audio listen',
  clipFade: 'Clip fade',
  wallCorrection: 'Wall correction',
  clipSound: 'Clip sound',
};
const ACTION_NAMES: Record<string, string> = {
  take: 'TAKE',
  clear: 'CLEAR cues',
  blackout: 'Blackout',
  flash: 'Flash (hold)',
  freeze: 'Freeze',
  tap: 'Tap tempo',
  resync: 'Resync beat',
};

/** An id in words, for badges and the mapping window. */
export function describe(id: string): string {
  const [head, a, b] = id.split('.');
  switch (head) {
    case 'layer':
      if (a === 'prev') return 'Aim layer above';
      if (a === 'next') return 'Aim layer below';
      return b === 'opacity' ? `Layer ${a} opacity` : b === 'stop' ? `Stop layer ${a}` : `Aim layer ${a}`;
    case 'slot':
      return `Fire ${a}·${b}`;
    case 'cue':
      return `Cue ${a}·${b}`;
    case 'master':
      return MASTER_NAMES[a] ?? id;
    case 'mfx':
      return `Master FX ${a}`;
    case 'fx':
      return `Layer FX ${a}`;
    case 'deck':
      return a === 'prev' ? 'Previous deck' : a === 'next' ? 'Next deck' : `Deck ${a}`;
    default:
      return ACTION_NAMES[head] ?? id;
  }
}

const upTo = (n: number) => Array.from({ length: n }, (_, i) => i + 1);
const grid = (head: string) => upTo(8).flatMap((r) => upTo(8).map((c) => `${head}.${r}.${c}`));

/** Every id a control can be given, grouped for the mapping window's picker. */
export const TARGET_GROUPS: { group: string; ids: string[] }[] = [
  { group: 'Layers', ids: [...upTo(8).map((n) => `layer.${n}.opacity`), ...upTo(8).map((n) => `layer.${n}.stop`), ...upTo(8).map((n) => `layer.${n}.aim`), 'layer.prev', 'layer.next'] },
  { group: 'Masters', ids: [...Object.keys(MASTERS).map((k) => `master.${k}`), 'blackout', 'flash', 'freeze'] },
  { group: 'Master effects', ids: upTo(8).map((n) => `mfx.${n}.strength`) },
  { group: 'Aimed layer’s effects', ids: upTo(8).map((n) => `fx.${n}.strength`) },
  { group: 'Deck', ids: ['take', 'clear', 'deck.prev', 'deck.next', ...upTo(8).map((n) => `deck.${n}`)] },
  { group: 'Tempo', ids: ['tap', 'resync'] },
  { group: 'Fire a clip (row·column)', ids: grid('slot') },
  { group: 'Cue a clip (row·column)', ids: grid('cue') },
];
