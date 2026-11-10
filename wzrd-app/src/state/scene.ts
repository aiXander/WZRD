// Read-side helpers over the design scene + pack: parse once, name things in
// surface-language, resolve selectors, read effect descriptors.

import type { LegName, PackInfo, Region } from '../api/ipc';
import type { EffectInput } from './store';
import { CANVAS_TARGET, groupTarget, targetGroup } from './deckRows';

export type Layer = {
  id: string;
  select: any;
  effect: any;
  params?: Record<string, any>;
  /** What this layer's effect reads as its `image`, first to last (roadmap §5.15
   *  chains): each renders offscreen into the next, and `effect` is the last stage,
   *  the only one that lights the wall. */
  stages?: Stage[];
};
/** One effect upstream of a layer's own. Its id shares the scene's layer ids, so its
 *  pins and dial telemetry are keyed like a layer's. */
export type Stage = {
  id: string;
  effect: any;
  params?: Record<string, any>;
};
export type Scene = {
  version?: number;
  pack?: string;
  transport?: { bpm?: number };
  layers?: Layer[];
  /** The master effects (render-engine.md §2.1 `post`): filters over the whole
   *  composite, first to last, cut to the regions' union. Room-wide like the masters:
   *  the app writes them to both legs at once (`actions.ts::setMasterEffects`). */
  post?: Stage[];
  [k: string]: any;
};

/** Rename a key where it stands (key order is what a person reads in the code
 *  panel); if both exist the new one wins. */
function renamedKey(o: Record<string, any>, from: string, to: string): Record<string, any> {
  if (!(from in o)) return o;
  if (to in o) {
    const { [from]: _old, ...rest } = o;
    return rest;
  }
  return Object.fromEntries(Object.entries(o).map(([k, v]) => [k === from ? to : k, v]));
}

/** Old files (scene.json, looks, drafts) stay loadable forever: their `bindings`,
 *  `select.id` and `select.tag` become `layers`, `select.region` and `select.group`
 *  here, so everything past parseScene only ever sees the new keys. The same aliases
 *  live in render-core/src/scene.rs and wzrd_mcp/compat.py — keep in step. */
function normalizedScene(parsed: any): Scene {
  if (parsed === null || typeof parsed !== 'object') return parsed;
  const scene = renamedKey(parsed, 'bindings', 'layers');
  if (Array.isArray(scene.layers)) scene.layers = scene.layers.map(normalizedLayer);
  return scene;
}

function normalizedLayer(l: any): any {
  if (typeof l?.select !== 'object' || l.select === null) return l;
  return { ...l, select: renamedKey(renamedKey(l.select, 'id', 'region'), 'tag', 'group') };
}

/** The one way to read a scene: every reader and mutation funnels through here. */
export function parseScene(json: string): Scene | null {
  try {
    return normalizedScene(JSON.parse(json));
  } catch {
    return null;
  }
}

/** A layer as the views that draw a scene's structure see it (rows, chips, the
 *  map, the inspector header): params cut down to the bound clips and feeds, so a
 *  dial moving doesn't change it. Never read a dial value from one. */
function structureOf<T extends Layer | Stage>(l: T): T {
  const out: any = { ...l };
  if (l.params) out.params = Object.fromEntries(Object.entries(l.params).filter(([, v]) => imageIsBound(v)));
  if (Array.isArray((l as Layer).stages)) out.stages = (l as Layer).stages!.map(structureOf);
  return out;
}

/** A store selector over one leg's scene text: its layers' structure, the same
 *  array back while only dial values change, so a dial drag doesn't re-render
 *  what subscribes through it. Each instance remembers one scene: one per leg. */
export function layerStructure(): (json: string) => Layer[] {
  let lastJson: string | null = null;
  let lastKey = '';
  let last: Layer[] = [];
  return (json) => {
    if (json === lastJson) return last;
    lastJson = json;
    const next = (parseScene(json)?.layers ?? []).map(structureOf);
    const key = JSON.stringify(next);
    if (key !== lastKey) {
      lastKey = key;
      last = next;
    }
    return last;
  };
}

const sortKeys = (v: any): any =>
  Array.isArray(v)
    ? v.map(sortKeys)
    : v && typeof v === 'object'
    ? Object.fromEntries(
        Object.keys(v)
          .sort()
          .map((k) => [k, sortKeys(v[k])])
      )
    : v;

/** Stable key-sorted serialization, for "is design == live?" checks. */
export function canonical(json: string): string {
  try {
    return JSON.stringify(sortKeys(JSON.parse(json)));
  } catch {
    return json;
  }
}

// ---------- taking one edit back out of a scene that moved on ----------

const sameValue = (a: unknown, b: unknown) => a === b || JSON.stringify(sortKeys(a)) === JSON.stringify(sortKeys(b));
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
/** An array whose items are all objects with distinct string ids (layers, stages). */
const isIdList = (v: unknown): v is { id: string }[] =>
  Array.isArray(v) && v.every((x) => isObject(x) && typeof x.id === 'string') && new Set(v.map((x) => x.id)).size === v.length;

/**
 * `current` with the edit `before` → `after` taken back: every place the edit changed
 * gets its `before` value again where `current` still holds the edit's value; a place
 * changed since keeps what it holds. Objects go key by key, id'd arrays (layers,
 * stages) id by id, so other edits made meanwhile survive; any other value is one
 * place. `undefined` = absent. (A refused wall edit, `sceneCommit.ts::wallFailed`.)
 */
export function takeBack(current: unknown, before: unknown, after: unknown): unknown {
  if (sameValue(before, after)) return current;
  if (sameValue(current, after)) return before;
  if (isObject(current) && isObject(before) && isObject(after)) {
    const out: Record<string, unknown> = { ...current };
    for (const k of new Set([...Object.keys(before), ...Object.keys(after)])) {
      const v = takeBack(current[k], before[k], after[k]);
      if (v === undefined) delete out[k];
      else out[k] = v;
    }
    return out;
  }
  if (isIdList(current) && isIdList(before) && isIdList(after)) return takeBackList(current, before, after);
  return current;
}

function takeBackList(current: { id: string }[], before: { id: string }[], after: { id: string }[]) {
  const was = new Map(before.map((x) => [x.id, x]));
  const now = new Map(after.map((x) => [x.id, x]));
  const out: { id: string }[] = [];
  for (const x of current) {
    const v = takeBack(x, was.get(x.id), now.get(x.id)) as { id: string } | undefined;
    if (v !== undefined) out.push(v);
  }
  // An item the edit removed (and nothing put back since) returns after its old neighbour.
  before.forEach((x, i) => {
    if (now.has(x.id) || current.some((c) => c.id === x.id)) return;
    let at = 0;
    for (let j = i - 1; j >= 0; j--) {
      const k = out.findIndex((o) => o.id === before[j].id);
      if (k >= 0) {
        at = k + 1;
        break;
      }
    }
    out.splice(at, 0, x);
  });
  // A reorder the edit made, still as it left it: the old order back in the same slots.
  const order = (list: { id: string }[]) => list.filter((x) => was.has(x.id) && now.has(x.id)).map((x) => x.id);
  const mine = order(out);
  if (order(before).join('\n') !== order(after).join('\n') && mine.join('\n') === order(after).join('\n')) {
    const slots = out.flatMap((x, i) => (was.has(x.id) && now.has(x.id) ? [i] : []));
    const items = order(before).map((id) => out.find((x) => x.id === id)!);
    slots.forEach((s, i) => (out[s] = items[i]));
  }
  return out;
}

/** `takeBack` on scene texts: null when one doesn't parse. */
export function takeBackScene(current: string, before: string, after: string): string | null {
  const [c, b, a] = [current, before, after].map(parseScene);
  if (!c || !b || !a) return null;
  return JSON.stringify(takeBack(c, b, a), null, 2);
}

export function effectName(e: any): string {
  if (typeof e === 'string') return e;
  if (e && typeof e === 'object' && e.inline) return e.name ? `${e.name}` : 'inline';
  return '?';
}

/** Declared inputs for a layer's effect (catalog, or the inline list). */
export function inputsFor(effect: any, catalog: Record<string, { inputs: EffectInput[] }>): EffectInput[] {
  if (effect && typeof effect === 'object' && effect.inline) {
    return Array.isArray(effect.inputs) ? effect.inputs : [];
  }
  if (typeof effect === 'string') return catalog[effect]?.inputs ?? [];
  return [];
}

/** A colour param as `#rrggbb`: from hex (3 or 6 digits) or a linear 0..1 triple. */
export function toHex(v: any): string {
  if (typeof v === 'string') {
    const raw = v.startsWith('#') ? v.slice(1) : v;
    if (raw.length === 3) return '#' + raw.split('').map((c) => c + c).join('');
    return '#' + raw.slice(0, 6).padEnd(6, '0');
  }
  if (Array.isArray(v)) {
    const c = (x: number) =>
      Math.round(Math.min(1, Math.max(0, x ?? 0)) * 255)
        .toString(16)
        .padStart(2, '0');
    return `#${c(v[0])}${c(v[1])}${c(v[2])}`;
  }
  return '#ffffff';
}

/** The built-in "no effect" every layer can fall back to: the clip as is. */
export const PLAIN_CLIP = 'videoClip';

/** One stable hue per region index — the region's colour everywhere. */
export function hueForIndex(i: number): number {
  return (i * 47 + 190) % 360;
}

export function regionName(pack: PackInfo | null, id: string): string {
  const r = pack?.regions.find((x) => x.id === id);
  return r?.label && r.label !== r.id ? r.label : prettify(id);
}

export function prettify(id: string): string {
  return id.replace(/[_-]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

export function selectorCovers(select: any, pack: PackInfo, region: Region): boolean {
  const s = select ?? {};
  if (s.all === true) return true;
  if (s.region === region.id) return true;
  return !!s.group && !!(pack.groups ?? []).find((g) => g.id === s.group)?.members.includes(region.id);
}

/** Ids of the layers in a scene that name group `id`. */
export function layersOnGroup(sceneJson: string, id: string): string[] {
  return (parseScene(sceneJson)?.layers ?? []).filter((b) => b.select?.group === id).map((b) => b.id);
}

/** One leg's scene text as the store mirrors it: the wall's for `live` (the draft's
 *  while the wall has none yet), the draft's for `design`. */
export const sceneJsonFor = (s: { sceneJson: string; liveSceneJson: string }, leg: LegName): string =>
  leg === 'live' ? s.liveSceneJson || s.sceneJson : s.sceneJson;

// ---------- targets ----------
//
// A region id, `group:<id>` or `_canvas`: the helpers are defined in deckRows.ts
// (the module node runs against the hub's vectors) and re-exported here.

export { CANVAS_TARGET, groupTarget, selectForTarget, targetGroup, targetOfSelect } from './deckRows';

/** An effect that needs a clip handed to it changes a picture; any other makes
 *  its own (a generator): that one lives in the deck, not the effect picker. */
export function needsClip(entry: { inputs: EffectInput[] } | undefined): boolean {
  return entry?.inputs.some((i) => i.type === 'image' && i.default == null) ?? false;
}

/** The deck row a selector sits on, however a group's members light: `each` and
 *  `random` are still that group's row. Null for `all`. */
export function rowOfSelect(select: any): string | null {
  if (select?.canvas === true) return CANVAS_TARGET;
  if (typeof select?.region === 'string') return select.region;
  return typeof select?.group === 'string' ? groupTarget(select.group) : null;
}

export function targetExists(pack: PackInfo | null, target: string): boolean {
  if (target === CANVAS_TARGET) return !!pack;
  const group = targetGroup(target);
  return group != null ? !!pack?.groups.some((g) => g.id === group) : !!pack?.regions.some((r) => r.id === target);
}

export function targetName(pack: PackInfo | null, target: string): string {
  if (target === CANVAS_TARGET) return 'Full frame';
  const group = targetGroup(target);
  return group != null ? prettify(group) : regionName(pack, target);
}

/** Regions a layer lights up (pick ignored — member set, like the engine). */
export function regionsOf(layer: Layer | undefined | null, pack: PackInfo | null): Region[] {
  if (!layer || !pack) return [];
  return pack.regions.filter((r) => selectorCovers(layer.select, pack, r));
}

// ---------- naming a layer ----------
//
// Where a layer lights, in words: the row headers' "lights: …", the stage's "lit by"
// and TAKE's hover all read it, so a layer never reads two ways.

/** What a layer is aimed at: "Facade", "Main", "Everything". */
export function layerTitle(layer: Layer, pack: PackInfo | null): string {
  const s = layer.select ?? {};
  if (s.all) return 'Everything';
  if (s.region != null) return regionName(pack, s.region);
  if (s.group != null) return prettify(s.group);
  return prettify(layer.id);
}

/** How a group layer lights its members; null on anything that isn't a group. */
export function layerHow(layer: Layer): string | null {
  const s = layer.select ?? {};
  if (s.group == null) return null;
  if (s.merge) return 'as one';
  if (s.pick) return s.pick.mode === 'random_each' ? 'random' : 'pick one';
  return 'each';
}

/** An `image` param with something bound: a clip, or a feed (`{ feed }`, which stands
 *  alone: the engine refuses any other key beside it). */
const imageIsBound = (image: any): boolean => !!image?.clip || !!image?.feed;

/** The feed a layer shows: its own `image`, or the one its chain starts from. */
export function layerFeed(layer: Layer): string | null {
  const feed = [layer, ...(layer.stages ?? [])].map((b) => b.params?.image?.feed).find((f) => typeof f === 'string');
  return feed ?? null;
}

/** A stage in the shape of a layer: its dials, slot link and row read the same. */
export const stageAsLayer = (layer: Layer, stage: Stage): Layer => ({ ...stage, select: layer.select });

/** Every effect these layers run, each layer's stages before it. */
export const layersAndStages = (layers: Layer[]): Layer[] =>
  layers.flatMap((b) => [...(b.stages ?? []).map((st) => stageAsLayer(b, st)), b]);

/** The scene's own object for a layer or stage id, to read or edit in place. */
export function findLayerOrStage(scene: Scene | null | undefined, id: string): Layer | Stage | null {
  for (const b of scene?.layers ?? []) {
    if (b.id === id) return b;
    const stage = b.stages?.find((st) => st.id === id);
    if (stage) return stage;
  }
  return scene?.post?.find((p) => p.id === id) ?? null;
}

/** What runs effect `name` in a scene: the layers whose own effect or one of whose
 *  chain stages is it (each layer once), and whether a master effect is it. */
export function effectUsers(scene: Scene | null | undefined, name: string): { layers: string[]; master: boolean } {
  return {
    layers: (scene?.layers ?? []).filter((b) => [b, ...(b.stages ?? [])].some((x) => x.effect === name)).map((b) => b.id),
    master: (scene?.post ?? []).some((p) => p.effect === name),
  };
}

/** Every id a scene uses (layers, stages, master effects): one space, so a new id
 *  must be free of all of them. */
export const sceneIds = (scene: Scene | null | undefined): string[] => [
  ...layersAndStages(scene?.layers ?? []).map((b) => b.id),
  ...(scene?.post ?? []).map((p) => p.id),
];

/** The deck row a layer belongs to, or null when it has none (`all`, or a target
 *  the pack no longer has). */
export function rowOfLayer(layer: Layer, pack: PackInfo | null): string | null {
  const row = rowOfSelect(layer.select);
  return row != null && targetExists(pack, row) ? row : null;
}

export function isDriver(v: any): v is { driver: string; [k: string]: any } {
  return !!v && typeof v === 'object' && typeof v.driver === 'string';
}

/** Hue for a layer: its first region's hue (falls back to index). */
export function layerHue(layer: Layer, pack: PackInfo | null, index: number): number {
  const regs = regionsOf(layer, pack);
  if (pack && regs.length === 1) {
    return hueForIndex(pack.regions.findIndex((r) => r.id === regs[0].id));
  }
  return (index * 67 + 20) % 360;
}

export { freeId as uniqueId } from './deckRows';

/** Top-level layers that differ between two scene texts (added, changed or gone). */
export function changedLayerIds(before: string, after: string): string[] {
  const byId = (json: string) => new Map((parseScene(json)?.layers ?? []).map((b) => [b.id, JSON.stringify(b)]));
  const a = byId(before);
  const b = byId(after);
  return [...new Set([...a.keys(), ...b.keys()])].filter((id) => a.get(id) !== b.get(id));
}
