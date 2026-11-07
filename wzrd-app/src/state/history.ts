// Undo history of the Design draft (⌘Z / ⇧⌘Z, the History popover).
//
// Two things are undoable: the draft scene (scene.json) and the Design leg's
// knob pins + mixer (opacity / mute / solo overrides). An entry holds either or
// both, so one click that clears a pin and edits the scene is one step.
//
// - Scene: snapshot-based. Every scene commit (`sceneCommit.ts`) reports the
//   text before and after; undo commits the old text again, no inverse per
//   action. An agent's edit (the reverse-sync in telemetry.ts) is an entry too, so
//   undo walks back in true order instead of wiping it silently.
// - Pins: `actions.ts::pin` reports each Design-leg write with its old value;
//   undo writes the old values back. Only the keys an entry touched, so a pin
//   changed outside the history (TAKE clearing solo, a PULL) isn't reverted.
// - Merging: everything recorded in one task (one click) joins one entry; a
//   drag on one dial or slider merges while it keeps moving (sliding window).
//
// Draft only: the wall changes on TAKE, never on undo. Not covered: groups +
// labels (`identity.json`), decks, alignment, the wall's own controls. Per
// project: `resetHistory` on every re-root.

import { useSyncExternalStore } from 'react';
import { effectLabel } from './effectLibrary';
import { layerTitle, parseScene, prettify, type Layer, type Scene } from './scene';
import { commitSceneNow, observeCommits } from './sceneCommit';
import { useStore } from './store';

export type Source = 'you' | 'agent' | 'disk';

type PinChange = { layer: string; param: string; before: number | null; after: number | null };

export type HistoryEntry = {
  id: number;
  label: string;
  /** Merge key: changes with the same key in quick succession are one entry. */
  key: string;
  /** Who made it: the operator, an agent over MCP, or scene.json edited on disk. */
  source: Source;
  scene?: { before: string; after: string };
  /** Design-leg pins, keyed `layer\0param`. */
  pins?: Map<string, PinChange>;
  /** Last time this entry absorbed a change (merge window). */
  at: number;
  /** A layer to select after undo/redo (the one that came back). */
  focus?: string;
  /** Layer renames in this step: undo / redo move their deck rows back / again. */
  renames?: { from: string; to: string }[];
};

const MAX_ENTRIES = 40;
const PREFIX: Record<Source, string> = { you: '', agent: 'Agent: ', disk: 'On disk: ' };
const SCENE_MERGE_MS = 1200;
const PIN_MERGE_MS = 1000;

let past: HistoryEntry[] = [];
let future: HistoryEntry[] = [];
/** The scene as of the last recorded change: what the next entry's `before` is.
 *  Not the store's `sceneJson`, which the code editor changes per keystroke
 *  before it commits. */
let baseline: string | null = null;
/** True while undo/redo is writing, so those writes aren't recorded again. */
let restoring = false;
let nextId = 1;
/** The entry this task (one click / key / event) is recording into; dropped
 *  at the end of the task, so a click's scene edit + pin clear are one step. */
let openEntry: HistoryEntry | null = null;

/** How undo writes a Design pin: `actions.ts` registers it (it owns `writePin`
 *  and imports this module, not the other way round). */
let pinWriter: ((layer: string, param: string, value: number | null) => void) | null = null;
export function setPinWriter(fn: (layer: string, param: string, value: number | null) => void) {
  pinWriter = fn;
}

/** How undo moves a renamed layer's deck rows (`decks.ts::followLayer`); `actions.ts`
 *  registers it, like the pin writer. */
let renameFollower: ((from: string, to: string) => void) | null = null;
export function setRenameFollower(fn: (from: string, to: string) => void) {
  renameFollower = fn;
}

/** A layer was renamed by the edit this task is recording (`actions.ts::renameLayer`):
 *  the scene snapshot brings the old id back on undo, this brings its deck rows. */
export function recordRename(from: string, to: string) {
  const e = open('you');
  if (e) (e.renames ??= []).push({ from, to });
}

type Snap = { past: HistoryEntry[]; future: HistoryEntry[] };
let snap: Snap = { past, future };
const listeners = new Set<() => void>();
function changed() {
  snap = { past, future };
  listeners.forEach((f) => f());
}
const subscribe = (f: () => void) => {
  listeners.add(f);
  return () => listeners.delete(f);
};
/** The undo + redo stacks, newest last, for the UI. */
export const useHistory = (): Snap => useSyncExternalStore(subscribe, () => snap);

/** A new project / engine: forget the old one's history. */
export function resetHistory(scene: string | null = null) {
  past = [];
  future = [];
  baseline = scene;
  openEntry = null;
  changed();
}

/** The scene was replaced from outside the history (boot hydration): the next
 *  entry starts from here. */
export function setHistoryBaseline(scene: string) {
  baseline = scene;
}

function push(e: Omit<HistoryEntry, 'id'>): HistoryEntry {
  const entry = { id: nextId++, ...e };
  past.push(entry);
  if (past.length > MAX_ENTRIES) past.shift();
  future = [];
  openEntry = entry;
  queueMicrotask(() => {
    if (openEntry === entry) openEntry = null;
  });
  return entry;
}

/** The entry this task already opened, if it's still the newest. */
const open = (source: Source) => (openEntry && openEntry === past.at(-1) && openEntry.source === source ? openEntry : null);

/** Called for every scene change that should be undoable. `fallbackBefore` is
 *  the store's scene, used until a baseline exists. */
export function recordSceneChange(fallbackBefore: string, after: string, source: Source = 'you', label?: string) {
  if (restoring) return;
  const before = baseline ?? fallbackBefore;
  baseline = after;
  if (before === after) return;
  const d = describe(before, after);
  const now = Date.now();
  const same = open(source);
  if (same) {
    // Same click as a pin change (or another commit): one step.
    same.scene = { before: same.scene?.before ?? before, after };
    same.label = PREFIX[source] + (label ?? d.label);
    same.focus = d.focus ?? same.focus;
    same.at = now;
    changed();
    return;
  }
  const last = past.at(-1);
  if (
    !label &&
    last?.scene &&
    !last.pins &&
    last.source === source &&
    last.key === d.key &&
    d.key !== 'other' &&
    now - last.at < SCENE_MERGE_MS &&
    future.length === 0
  ) {
    last.scene.after = after;
    last.at = now;
    last.label = PREFIX[source] + d.label;
    if (d.focus) last.focus = d.focus;
    if (last.scene.before === last.scene.after) past.pop(); // dragged back to where it was
    changed();
    return;
  }
  push({
    label: PREFIX[source] + (label ?? d.label),
    key: label ? `label:${label}` : d.key,
    source,
    scene: { before, after },
    at: now,
    focus: d.focus,
  });
  changed();
}

observeCommits((before, after) => recordSceneChange(before, after));

/** Called by `actions.ts::pin` for every Design-leg pin write (a dial, opacity,
 *  mute, solo); `null` = no pin. */
export function recordPin(layer: string, param: string, before: number | null, after: number | null) {
  if (restoring || before === after) return;
  const k = `${layer}\0${param}`;
  const now = Date.now();
  const last = past.at(-1);
  let e = open('you');
  if (!e && last?.pins && !last.scene && last.key === `pin:${k}` && now - last.at < PIN_MERGE_MS && future.length === 0) {
    e = last; // still dragging the same dial
  }
  if (!e) e = push({ label: '', key: `pin:${k}`, source: 'you', pins: new Map(), at: now, focus: layer });
  e.pins ??= new Map();
  const prev = e.pins.get(k);
  e.pins.set(k, { layer, param, before: prev ? prev.before : before, after });
  if (e.pins.get(k)!.before === after) e.pins.delete(k); // back where it started
  e.at = now;
  if (!e.pins.size && !e.scene) {
    past.splice(past.indexOf(e), 1);
    if (openEntry === e) openEntry = null;
  } else if (!e.scene) e.label = pinLabel(e.pins);
  changed();
}

/** Put a set of entries' scene + pins back: `dir` 'before' = undo them (pass
 *  newest first), 'after' = redo them (pass oldest first). The last entry's
 *  value wins per pin, the last scene snapshot is the one committed. */
async function apply(entries: HistoryEntry[], dir: 'before' | 'after') {
  const pins = new Map<string, PinChange>();
  let text: string | null = null;
  let focus: string | undefined;
  for (const e of entries) {
    for (const [k, c] of e.pins ?? []) pins.set(k, c);
    if (e.scene) text = e.scene[dir];
    focus = e.focus ?? focus;
  }
  // Not recorded again: only these writes, which stage synchronously. An edit the
  // operator makes while the engine applies them is a new entry as always.
  let applied: Promise<void> | null = null;
  restoring = true;
  try {
    for (const c of pins.values()) pinWriter?.(c.layer, c.param, c[dir]);
    if (text != null) applied = commitSceneNow(text);
  } finally {
    restoring = false;
  }
  if (text != null) baseline = text;
  for (const e of entries) {
    const renames = e.renames ?? [];
    if (dir === 'before') for (const r of [...renames].reverse()) renameFollower?.(r.to, r.from);
    else for (const r of renames) renameFollower?.(r.from, r.to);
  }
  await applied;
  const st = useStore.getState();
  const ids = new Set((parseScene(st.sceneJson)?.layers ?? []).map((b) => b.id));
  if (focus && ids.has(focus)) st.setSelectedLayerId(focus);
  else if (st.selectedLayerId && !ids.has(st.selectedLayerId)) st.setSelectedLayerId(null);
}

/** Undo the newest entry. False when there's nothing to undo. */
export function undo(): boolean {
  const e = past.pop();
  if (!e) return false;
  openEntry = null;
  future.push(e);
  changed();
  apply([e], 'before').catch((err) => {
    // The engine refused the old scene: put the entry back where it was.
    future.pop();
    past.push(e);
    changed();
    useStore.getState().toast(`Couldn’t undo “${e.label}”: ${err}`, 'warn');
  });
  return true;
}

/** Redo the newest undone entry. False when there's nothing to redo. */
export function redo(): boolean {
  const e = future.pop();
  if (!e) return false;
  openEntry = null;
  past.push(e);
  changed();
  apply([e], 'after').catch((err) => {
    past.pop();
    future.push(e);
    changed();
    useStore.getState().toast(`Couldn’t redo “${e.label}”: ${err}`, 'warn');
  });
  return true;
}

/** Undo (or redo) until `id` is the newest entry still applied; `id` 0 = undo
 *  everything. One engine push for the whole jump. */
export function jumpTo(id: number) {
  const was = { past: [...past], future: [...future] };
  openEntry = null;
  let run: Promise<void>;
  const target = id === 0 ? -1 : past.findIndex((e) => e.id === id);
  if (target >= 0 || id === 0) {
    if (target === past.length - 1) return;
    const undone = past.splice(target + 1).reverse(); // newest first
    future.push(...undone);
    changed();
    run = apply(undone, 'before');
  } else {
    const f = future.findIndex((e) => e.id === id);
    if (f < 0) return;
    const redone = future.splice(f).reverse(); // oldest first
    past.push(...redone);
    changed();
    run = apply(redone, 'after');
  }
  run.catch((err) => {
    past = was.past;
    future = was.future;
    changed();
    useStore.getState().toast(`Couldn’t jump in history: ${err}`, 'warn');
  });
}

// ---------- naming an entry ----------

function pinLabel(pins: Map<string, PinChange>): string {
  const all = [...pins.values()];
  const title = (layer: string) => {
    const l = (parseScene(useStore.getState().sceneJson)?.layers ?? []).find((b) => b.id === layer);
    return l ? layerTitle(l, useStore.getState().pack) : prettify(layer);
  };
  if (all.every((c) => c.param === '@solo')) {
    const on = all.find((c) => c.after != null);
    return on ? `Soloed ${title(on.layer)}` : `Unsoloed ${title(all[0].layer)}`;
  }
  if (all.length > 1) return `${all.length} dials`;
  const c = all[0];
  const t = title(c.layer);
  if (c.param === '@mute') return c.after != null ? `Muted ${t}` : `Unmuted ${t}`;
  if (c.param === '@opacity') return `${t}: opacity → ${Math.round((c.after ?? 1) * 100)}%`;
  if (c.param === '@wall') return c.after == null ? `${t}: wall off` : `${t}: wall → ${Math.round(c.after * 100)}%`;
  return `${t}: ${prettify(c.param)} ${c.after == null ? 'released' : `→ ${Number(c.after.toFixed(3))}`}`;
}

// ---------- naming a scene entry (a diff of the two scenes) ----------


type Described = { label: string; key: string; focus?: string };

function describe(beforeText: string, afterText: string): Described {
  const a = parseScene(beforeText) as Scene | null;
  const b = parseScene(afterText) as Scene | null;
  if (!a || !b) return { label: 'Edited scene.json', key: 'code' };
  const pack = useStore.getState().pack;
  const name = (l: Layer) => `${layerTitle(l, pack)} · ${effectLabel(l.effect)}`;
  const la = a.layers ?? [];
  const lb = b.layers ?? [];
  const ma = new Map(la.map((l) => [l.id, l]));
  const mb = new Map(lb.map((l) => [l.id, l]));
  const added = lb.filter((l) => !ma.has(l.id));
  const removed = la.filter((l) => !mb.has(l.id));
  const edited = lb.filter((l) => ma.has(l.id) && !same(ma.get(l.id), l));
  const otherKeys = [...new Set([...Object.keys(a), ...Object.keys(b)])].filter(
    (k) => k !== 'layers' && !same(a[k], b[k])
  );

  const parts = added.length + removed.length + edited.length + (otherKeys.length ? 1 : 0);
  if (parts === 0) {
    const order = (s: Layer[]) => s.map((l) => l.id).join('\n');
    if (order(la) !== order(lb)) return { label: 'Reordered layers', key: 'order' };
    return { label: 'Edited scene.json', key: 'code' };
  }
  if (added.length && !removed.length && !edited.length && !otherKeys.length)
    return added.length === 1
      ? { label: `Added ${name(added[0])}`, key: 'other', focus: added[0].id }
      : { label: `Added ${added.length} layers`, key: 'other' };
  if (removed.length && !added.length && !edited.length && !otherKeys.length)
    return removed.length === 1
      ? { label: `Deleted ${name(removed[0])}`, key: 'other', focus: removed[0].id }
      : { label: `Deleted ${removed.length} layers`, key: 'other' };
  if (edited.length === 1 && !added.length && !removed.length && !otherKeys.length)
    return describeLayerEdit(ma.get(edited[0].id)!, edited[0], name);
  if (otherKeys.length && parts === 1) {
    const k = otherKeys.length === 1 ? otherKeys[0] : otherKeys.join(', ');
    return { label: `Edited ${k}`, key: `top:${k}` };
  }
  return { label: `Edited ${parts} things in the draft`, key: 'other' };
}

function describeLayerEdit(a: Layer, b: Layer, name: (l: Layer) => string): Described {
  const keys = [...new Set([...Object.keys(a), ...Object.keys(b)])].filter((k) => !same((a as any)[k], (b as any)[k]));
  const who = name(b);
  if (keys.length === 1 && keys[0] === 'params') {
    const pa = a.params ?? {};
    const pb = b.params ?? {};
    const ps = [...new Set([...Object.keys(pa), ...Object.keys(pb)])].filter((k) => !same(pa[k], pb[k]));
    if (ps.length === 1) {
      const p = ps[0];
      return { label: `${who}: ${prettify(p)} ${value(pb[p])}`, key: `param:${b.id}:${p}`, focus: b.id };
    }
    return { label: `${who}: ${ps.length} dials`, key: `params:${b.id}`, focus: b.id };
  }
  if (keys.length === 1 && keys[0] === 'effect')
    return { label: `${layerTitle(b, useStore.getState().pack)}: effect → ${effectLabel(b.effect)}`, key: 'other', focus: b.id };
  if (keys.length === 1 && keys[0] === 'select') return { label: `${who}: retargeted`, key: 'other', focus: b.id };
  if (keys.length === 1 && keys[0] === 'stages') return { label: `${who}: stages`, key: `stages:${b.id}`, focus: b.id };
  return { label: `Edited ${who}`, key: `layer:${b.id}:${keys.join(',')}`, focus: b.id };
}

function value(v: unknown): string {
  if (v === undefined) return 'reset';
  if (typeof v === 'number') return `→ ${Number(v.toFixed(3))}`;
  if (typeof v === 'boolean' || typeof v === 'string') return `→ ${v}`;
  if (v && typeof v === 'object') {
    const o = v as Record<string, unknown>;
    if ('image' in o || 'clip' in o || 'feed' in o) return '→ new clip';
    return '→ modulated';
  }
  return 'changed';
}

function same(x: unknown, y: unknown): boolean {
  if (x === y) return true;
  return JSON.stringify(x) === JSON.stringify(y);
}

/** Id of the newest applied entry (0 = none): lets a toast's Undo check that its
 *  edit is still the one ⌘Z would take back. */
export const newestEntryId = (): number => past.at(-1)?.id ?? 0;
