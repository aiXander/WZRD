// The effect picker's library: the engine catalog plus the operator's own
// structure on top — named, foldable groups (`<effects>/library.json`, this
// module is its only writer) and per-effect thumbnails (`preview.jpg` in each
// effect's folder, rendered by the engine's `effect.thumbnail`). `<effects>` is
// one folder every show shares (`src-tauri/src/effects_home.rs`), so none of
// this is per project: a rename here reaches every show.
//
// An effect no group lists is "new": that is where every effect an
// agent authors lands until the operator files it. Built-ins nobody filed sit
// in a fixed "Built-in" section.
//
// A shader's id (its folder name) never changes once it exists: scenes and
// every show's decks link to it. Rename only sets the display name in `labels`,
// so it can't break a link, in this show or another, on the wall or not. Agents read
// `labels` too (`wzrd_mcp/engine_tools.py`), so the operator's name is the one they
// can use when asking for a change. Delete acts on the folder: it takes the effect off
// the cue, the master FX and this show's decks first, and refuses only while a wall layer runs it.

import { askConfirm } from '../ui/ConfirmDialog';
import { stripEffectFromCue } from './actions';
import { dropGeneratorSlots, layerName } from './decks';
import { useEffect, useState } from 'react';
import { create } from 'zustand';
import {
  effectAgentGroupsRead,
  effectDescribe,
  effectLibraryRead,
  effectLibraryWrite,
  effectRemove,
  effectThumbnail,
  effectThumbs,
  effectUpsert,
  listEffects,
  readEffect,
  type LegName,
} from '../api/ipc';
import { effectName, effectUsers, findLayerOrStage, isDriver, parseScene, prettify, type Layer } from './scene';
import { useStore, type Catalog, type Store } from './store';

export type EffectGroup = { id: string; name: string; collapsed?: boolean; effects: string[] };
export type LibraryDoc = {
  version: 1;
  groups: EffectGroup[];
  /** Shader id → the name the operator gave it. No entry = its id, prettified. */
  labels?: Record<string, string>;
  /** Fold state of the fixed sections, per tab. */
  newCollapsed?: boolean;
  builtinCollapsed?: boolean;
  genNewCollapsed?: boolean;
  genBuiltinCollapsed?: boolean;
};

/** An agent's own picker section (`<effects>/agent_groups.json`, written only by the
 *  hub's `file_effects`). Read-only here: dragging a card into an operator group files
 *  it there, which takes it out of the agent's section. */
type AgentGroup = { name: string; effects: string[] };

type LibState = {
  doc: LibraryDoc | null;
  agentGroups: AgentGroup[];
  /** Scene path the doc belongs to — a project switch re-reads it. */
  docFor: string | null;
  thumbs: Record<string, string>;
};

export const useEffectLibrary = create<LibState>(() => ({ doc: null, agentGroups: [], docFor: null, thumbs: {} }));

/** Re-read the agents' groups: they change while the operator plays, so the picker polls. */
async function loadAgentGroups() {
  let groups: AgentGroup[] = [];
  try {
    const raw: any = await effectAgentGroupsRead();
    if (Array.isArray(raw?.groups)) {
      groups = raw.groups
        .filter((g: any) => typeof g?.name === 'string' && Array.isArray(g.effects))
        .map((g: any) => ({ name: g.name, effects: g.effects.filter((e: unknown) => typeof e === 'string') }));
    }
  } catch (e) {
    console.warn('effect_agent_groups_read', e);
    return;
  }
  const cur = useEffectLibrary.getState().agentGroups;
  if (JSON.stringify(cur) !== JSON.stringify(groups)) useEffectLibrary.setState({ agentGroups: groups });
}

/** Mount where the picker shows: keeps the agents' sections current (every 2 s). */
export function useAgentGroupsPoll() {
  useEffect(() => {
    void loadAgentGroups();
    const timer = setInterval(() => void loadAgentGroups(), 2000);
    return () => clearInterval(timer);
  }, []);
}

const toast: Store['toast'] = (...a) => useStore.getState().toast(...a);

/** What the operator calls this shader. Never a key: that's the id. */
export function displayName(id: string): string {
  return useEffectLibrary.getState().doc?.labels?.[id] ?? (id === 'videoClip' ? 'No effect' : prettify(id));
}

/** A layer's effect (a name or an inline shader), for display. */
export const effectLabel = (effect: unknown) => displayName(effectName(effect));

/** Re-render when a display name changes: for a component that calls the two above. */
export const useEffectNames = () => useEffectLibrary((s) => s.doc?.labels);

/** Pull the catalog (`effect.describe`), then the groups + thumbnails. */
export async function loadCatalog() {
  try {
    const res: any = await effectDescribe();
    const next: Catalog = {};
    for (const e of res?.effects ?? []) next[e.name] = { kind: e.kind, brief: e.brief ?? undefined, description: e.description ?? undefined, inputs: e.inputs ?? [], costBand: e.cost_band, costMs: e.cost_ms, memory: e.memory === true || e.slots === true };
    useStore.getState().setCatalog(next);
  } catch (e) {
    console.warn('effect.describe', e);
    return;
  }
  await Promise.all([loadDoc(), refreshThumbs(), loadAgentGroups()]);
}

/** Refresh only the catalog's cost cues: effects get measured in the background. */
export async function refreshCosts() {
  const res: any = await effectDescribe();
  const cur = useStore.getState().catalog;
  const next: Catalog = { ...cur };
  let changed = false;
  for (const e of res?.effects ?? []) {
    const had = cur[e.name];
    if (had && (had.costBand !== e.cost_band || had.costMs !== e.cost_ms)) {
      next[e.name] = { ...had, costBand: e.cost_band, costMs: e.cost_ms };
      changed = true;
    }
  }
  if (changed) useStore.getState().setCatalog(next);
}

async function loadDoc() {
  const scenePath = useStore.getState().project?.scene_path ?? null;
  if (!scenePath || useEffectLibrary.getState().docFor === scenePath) return;
  let doc: LibraryDoc | null = null;
  try {
    const raw: any = await effectLibraryRead();
    if (raw && Array.isArray(raw.groups)) doc = { ...raw, version: 1 };
  } catch (e) {
    console.warn('effect_library_read', e);
  }
  if (!doc) {
    // First open: file what exists today under one group, so "New" starts
    // empty and only fills with what gets authored from here on.
    const users = Object.entries(useStore.getState().catalog)
      .filter(([, e]) => e.kind === 'user')
      .map(([n]) => n)
      .sort();
    doc = { version: 1, groups: users.length ? [{ id: newId(), name: 'Effects', effects: users }] : [] };
    useEffectLibrary.setState({ doc, docFor: scenePath });
    persist();
    return;
  }
  useEffectLibrary.setState({ doc, docFor: scenePath });
}

async function refreshThumbs() {
  try {
    useEffectLibrary.setState({ thumbs: await effectThumbs() });
  } catch (e) {
    console.warn('effect_thumbs', e);
  }
}

let writing = false;
let writeAgain = false;

/** One write at a time, always of the latest doc: two in flight can land out of
 *  order, and an older doc would then win on disk ("New group" + its first card). */
function persist() {
  const { doc, docFor } = useEffectLibrary.getState();
  if (!doc || !docFor) return;
  if (writing) {
    writeAgain = true;
    return;
  }
  writing = true;
  effectLibraryWrite(docFor, doc)
    .catch((e) => console.warn('effect_library_write', e))
    .finally(() => {
      writing = false;
      if (writeAgain) {
        writeAgain = false;
        persist();
      }
    });
}

function edit(fn: (d: LibraryDoc) => void) {
  const cur = useEffectLibrary.getState().doc;
  if (!cur) return;
  const d = structuredClone(cur);
  fn(d);
  useEffectLibrary.setState({ doc: d });
  persist();
}

function newId(): string {
  return 'g' + Math.random().toString(36).slice(2, 8);
}

// ---------- effect groups (the picker's folders; not the pack's region groups in actions.ts) ----------

export function createEffectGroup(name = 'New group'): string {
  const id = newId();
  edit((d) => {
    // On top, where its name field opens — not below a long list.
    d.groups.unshift({ id, name, effects: [] });
  });
  return id;
}

export function renameEffectGroup(id: string, name: string) {
  edit((d) => {
    const g = d.groups.find((x) => x.id === id);
    if (g) g.name = name;
  });
}

/** Drop a group; its effects go back to "New". */
export function deleteEffectGroup(id: string) {
  edit((d) => {
    d.groups = d.groups.filter((g) => g.id !== id);
  });
}

/** Fold a group, or one of the fixed sections (`new` / `builtin`, `gen-…` on the Generators tab). */
export function toggleEffectGroup(id: string) {
  edit((d) => {
    if (id === 'new') d.newCollapsed = !d.newCollapsed;
    else if (id === 'builtin') d.builtinCollapsed = !d.builtinCollapsed;
    else if (id === 'gen-new') d.genNewCollapsed = !d.genNewCollapsed;
    else if (id === 'gen-builtin') d.genBuiltinCollapsed = !d.genBuiltinCollapsed;
    else {
      const g = d.groups.find((x) => x.id === id);
      if (g) g.collapsed = !g.collapsed;
    }
  });
}

/** File `name` under group `to` (`null` = back to New / Built-in), in front of
 *  `before` (absent or null = at the end). */
export function moveEffect(name: string, to: string | null, before: string | null = null) {
  if (name === before) return;
  edit((d) => {
    for (const g of d.groups) g.effects = g.effects.filter((e) => e !== name);
    const g = to ? d.groups.find((x) => x.id === to) : null;
    if (!g) return;
    const at = before ? g.effects.indexOf(before) : -1;
    g.effects.splice(at < 0 ? g.effects.length : at, 0, name);
  });
}

/** Put group `id` in front of group `before` (null = last). */
export function moveEffectGroup(id: string, before: string | null) {
  if (id === before) return;
  edit((d) => {
    const g = d.groups.find((x) => x.id === id);
    if (!g) return;
    d.groups = d.groups.filter((x) => x.id !== id);
    const at = before ? d.groups.findIndex((x) => x.id === before) : -1;
    d.groups.splice(at < 0 ? d.groups.length : at, 0, g);
  });
}

export function groupOf(doc: LibraryDoc | null, name: string): string | null {
  return doc?.groups.find((g) => g.effects.includes(name))?.id ?? null;
}

// ---------- effects ----------

/** The layers that run `name`, as their own effect or as a chain stage (a deck
 *  generator plays as its layer's source stage). */
function layersUsing(json: string, name: string): string[] {
  return effectUsers(parseScene(json), name).layers;
}

/** Delete refuses only while a wall layer runs the effect: taking it off there would
 *  change what the audience sees. Everywhere else (the cue, the master FX, the decks)
 *  delete takes it off itself. The toast names what holds it. */
function onWall(name: string): boolean {
  const live = effectUsers(parseScene(useStore.getState().liveSceneJson), name).layers;
  if (!live.length) return false;
  toast(`${displayName(name)} is playing on LIVE on ${live.map((id) => layerName(id)).join(', ')} — delete it once it's off the wall`, 'warn');
  return true;
}

/** Give a shader a new display name. Two shaders can't share one: "change the
 *  burning flame" has to mean one shader to an agent. */
export function renameEffect(id: string, display: string) {
  const name = display.trim();
  if (!name) return;
  const taken = Object.keys(useStore.getState().catalog).find((o) => o !== id && displayName(o).toLowerCase() === name.toLowerCase());
  if (taken) {
    toast(`A shader is already called ${displayName(taken)}`, 'warn');
    return;
  }
  edit((d) => {
    if (name === prettify(id)) {
      if (d.labels) delete d.labels[id];
    } else {
      (d.labels ??= {})[id] = name;
    }
  });
}

/** Delete a shader from WZRD itself, not from a layer: its file leaves the effects
 *  library every show shares, so it goes missing in all shows. Asks first, then takes it
 *  off every cue layer, the master FX and this show's deck slots, so cycling the picker
 *  and deleting the one just tried works in one go (the picker stays open). */
export async function deleteEffect(name: string) {
  if (onWall(name)) return;
  const ok = await askConfirm({
    title: `Delete “${displayName(name)}” from WZRD?`,
    body: 'This removes the effect entirely: it comes off every cue layer, the master FX and this show’s deck slots. The effects library is shared, so it disappears from every show: other shows that use it lose it too.',
  });
  if (!ok || onWall(name)) return;
  stripEffectFromCue(name);
  const slots = await dropGeneratorSlots(name);
  let saved: { wgsl: string; descriptor: string | null } | null = null;
  try {
    saved = await readEffect(name);
  } catch {
    // Unreadable source: delete anyway, just without an undo.
  }
  const group = groupOf(useEffectLibrary.getState().doc, name);
  const label = useEffectLibrary.getState().doc?.labels?.[name];
  const shown = displayName(name);
  try {
    await effectRemove(name);
  } catch (e) {
    void slots.restore();
    toast(`Delete failed: ${e} — ⌘Z puts it back on the cue`, 'bad');
    return;
  }
  edit((d) => {
    for (const g of d.groups) g.effects = g.effects.filter((e) => e !== name);
    // A later shader with this id must not inherit the name.
    if (d.labels) delete d.labels[name];
  });
  await refreshCatalogAndFiles();
  // Only this show's decks: they live per show, and the library is shared.
  const n = slots.count;
  toast(`Deleted ${shown}${n ? ` and its ${n} deck slot${n === 1 ? '' : 's'}` : ''}`, 'info', {
    action: saved
      ? {
          label: 'Undo',
          run: () => void restoreEffect(name, saved!, group, label).then((ok) => ok && slots.restore()),
        }
      : undefined,
  });
}

/** Undo of a delete: the shader back on disk, filed and named as it was. Its layers come
 *  back with ⌘Z (the strip was one scene commit). */
async function restoreEffect(name: string, saved: { wgsl: string; descriptor: string | null }, group: string | null, label?: string): Promise<boolean> {
  try {
    await effectUpsert(name, saved.wgsl, saved.descriptor ? JSON.parse(saved.descriptor) : null);
  } catch (e) {
    toast(`Undo failed: ${e}`, 'bad');
    return false;
  }
  if (group) moveEffect(name, group);
  if (label) renameEffect(name, label);
  await refreshCatalogAndFiles();
  return true;
}

async function refreshCatalogAndFiles() {
  try {
    useStore.getState().setEffects(await listEffects());
  } catch (e) {
    console.warn('list_effects', e);
  }
  await loadCatalog();
}

/** A design layer that shows `name`: the selected one if it does, else the first. */
export function layerFor(name: string): string | null {
  const st = useStore.getState();
  const using = layersUsing(st.sceneJson, name);
  if (st.selectedLayerId && using.includes(st.selectedLayerId)) return st.selectedLayerId;
  return using[0] ?? null;
}

/** Save what the dials of the layer showing `name` read now as the effect's own
 *  defaults (`default` in its descriptor.json, for every show), so the next layer
 *  to pick it starts there. A modulated dial has no one value, so it keeps its old default.
 *  `at`: the exact layer or stage (as `stageAsLayer`) and leg whose dials to take, as
 *  the FX stack shows them; else the draft's layer that shows `name`. */
export async function makeSettingsDefault(name: string, at?: { layer: Pick<Layer, 'id' | 'params'>; leg: LegName }) {
  const st = useStore.getState();
  const host = parseScene(st.sceneJson)?.layers?.find((b) => b.id === layerFor(name));
  // The layer's own effect, or the chain stage that runs it.
  const layer = at?.layer ?? (host ? [host, ...(host.stages ?? [])].find((x) => x.effect === name) : null);
  if (!layer) {
    toast(`Put ${displayName(name)} on a layer first: the defaults are that layer's dials`, 'warn');
    return;
  }
  const pins = st.overrides[at?.leg ?? 'design'][layer.id] ?? {};
  try {
    const saved = await readEffect(name);
    const descriptor = saved.descriptor ? JSON.parse(saved.descriptor) : null;
    const modulated: string[] = [];
    let count = 0;
    for (const input of descriptor?.inputs ?? []) {
      if (input.type === 'image') continue;
      const value = pins[input.name] ?? layer.params?.[input.name];
      if (isDriver(value)) modulated.push(prettify(input.name));
      else if (value !== undefined) {
        input.default = value;
        count++;
      }
    }
    if (!count) {
      toast(`${displayName(name)} has no settings to save`, 'warn');
      return;
    }
    await effectUpsert(name, saved.wgsl, descriptor);
    await refreshCatalogAndFiles();
    const kept = modulated.length ? ` ${modulated.join(', ')} ${modulated.length === 1 ? 'is' : 'are'} modulated: old default kept.` : '';
    toast(`${displayName(name)} defaults saved.${kept}`, 'ok', {
      action: { label: 'Undo', run: () => void restoreEffect(name, saved, null) },
    });
  } catch (e) {
    toast(`Saving defaults failed: ${e}`, 'bad');
  }
}

/** Re-take `name`'s thumbnail from the layer that shows it right now. */
export async function updateThumbnail(name: string, opts: { quiet?: boolean } = {}): Promise<boolean> {
  const layer = layerFor(name);
  if (!layer) {
    if (!opts.quiet) toast(`Put ${displayName(name)} on a layer first — the thumbnail is that layer's light`, 'warn');
    return false;
  }
  try {
    await effectThumbnail(layer, name);
  } catch (e) {
    if (!opts.quiet) toast(`Thumbnail failed: ${e}`, 'bad');
    return false;
  }
  await refreshThumbs();
  return true;
}

// ---------- automatic first thumbnail ----------

const autoTried = new Set<string>();

/** Give every project effect a design layer shows, and that has no
 *  thumbnail yet, one — once it has had a moment to animate. Called on
 *  scene/catalog changes while the stage shows PREVIEW (the draft). */
function scheduleAutoThumbs() {
  const st = useStore.getState();
  const { thumbs, docFor } = useEffectLibrary.getState();
  if (!docFor) return;
  for (const b of parseScene(st.sceneJson)?.layers ?? []) {
    const name = b.effect;
    if (typeof name !== 'string' || st.catalog[name]?.kind !== 'user' || thumbs[name]) continue;
    const key = `${docFor}\u0000${name}`;
    if (autoTried.has(key)) continue;
    autoTried.add(key);
    window.setTimeout(() => {
      if (useEffectLibrary.getState().thumbs[name]) return;
      void updateThumbnail(name, { quiet: true });
    }, 1500);
  }
}

/** Mounted while the stage shows PREVIEW (`routes/Show.tsx::AutoThumbs`): runs the auto-capture. */
export function useAutoThumbs() {
  const sceneJson = useStore((s) => s.sceneJson);
  const catalog = useStore((s) => s.catalog);
  const thumbs = useEffectLibrary((s) => s.thumbs);
  const docFor = useEffectLibrary((s) => s.docFor);
  useEffect(() => scheduleAutoThumbs(), [sceneJson, catalog, thumbs, docFor]);
}

// ---------- an agent's new shaders: a NEW dot on "+ Add effect" until the picker opens ----------

const SEEN_NEW_KEY = 'wzrd.picker.seenNew';
let seenNew: Set<string> | null = null;
const readSeen = (): Set<string> => {
  if (seenNew) return seenNew;
  try {
    seenNew = new Set(JSON.parse(localStorage.getItem(SEEN_NEW_KEY) ?? '[]'));
  } catch {
    seenNew = new Set();
  }
  return seenNew;
};
const seenListeners = new Set<() => void>();

/** The picker's New section: user shaders no group lists, the operator's or an agent's. */
function newEffects(catalog: Catalog, doc: LibraryDoc | null, agentGroups: AgentGroup[]): string[] {
  const filed = new Set([...(doc?.groups ?? []).flatMap((g) => g.effects), ...agentGroups.flatMap((g) => g.effects)]);
  return Object.keys(catalog).filter((n) => catalog[n].kind === 'user' && n !== 'videoClip' && !filed.has(n));
}

/** True while New holds a shader the picker hasn't been opened on since it arrived. */
export function useUnseenNew(): boolean {
  const catalog = useStore((s) => s.catalog);
  const doc = useEffectLibrary((s) => s.doc);
  const agentGroups = useEffectLibrary((s) => s.agentGroups);
  const [, bump] = useState(0);
  useEffect(() => {
    const fn = () => bump((n) => n + 1);
    seenListeners.add(fn);
    return () => void seenListeners.delete(fn);
  }, []);
  const seen = readSeen();
  return newEffects(catalog, doc, agentGroups).some((n) => !seen.has(n));
}

/** The picker opened: everything in New now counts as seen. */
export function markNewSeen() {
  const { catalog } = useStore.getState();
  const { doc, agentGroups } = useEffectLibrary.getState();
  const seen = readSeen();
  const fresh = newEffects(catalog, doc, agentGroups).filter((n) => !seen.has(n));
  if (!fresh.length) return;
  fresh.forEach((n) => seen.add(n));
  try {
    localStorage.setItem(SEEN_NEW_KEY, JSON.stringify([...seen]));
  } catch {
    /* storage blocked: seen for this session */
  }
  seenListeners.forEach((fn) => fn());
}
