// Clip decks (studio plan D1, contract L6) — Resolume's stacks of clips,
// per show, in `<project>/decks.json` (replaces the gig's clipgrid.json).
//
// - **Rows are layers** (show-room D4, `state/deckRows.ts`): a row key is
//   `layer:<id>` (or `_unassigned`); columns = slots (a `null` is an empty slot).
//   The rows shown are the layers on the wall ∪ in the draft ∪ the **dormant** rows
//   `doc.layers` keeps (a removed layer's clips and target), then Unassigned
//   (`deckRows`). `doc.layers[id]` = what that layer lights + its row auto-pilot
//   (D9) + its display name (`layerName`), kept in step with the scenes (`tidy`); an old file's target-keyed rows map
//   onto layer rows the same way (rule 11). One deck is shown at a time; switching
//   decks never changes what plays (S19).
// - Slots reference library files in place by absolute path (+ render id
//   + fingerprint, which Relink matches on). Nothing is copied.
// - Click a slot = play it on a leg (`clips.ts::playSlot`, through
//   sceneCommit): CUE = the draft (TAKE sends it), FIRE = the wall at once.
// - A slot that changes row takes what it plays along (`followRefiled`, in
//   `editDecks`, so no edit can forget it).
// - Only the app writes it: whole-doc writes with a compare-and-swap on the
//   file's mtime — a "changed" reply means another seat (webview, browser
//   seat) wrote in between: re-read, re-apply, retry once. While a deck grid
//   is mounted the file is re-read every 2 s.
// - Implicit signals (S6) go to the hub: `deck_add` on add, `played` with
//   seconds on the wall when a clip leaves LIVE.
// - A slot may carry the clip's own `settings` (fit, speed, trim…; written
//   into the layer when it plays — `clips.ts`) and the `source` video its clip
//   is made from. Files dropped on a deck (`importFiles`) get `DROP_DEFAULTS`.
// - A slot may instead hold a generator: a shader that makes its own picture,
//   `generator` naming the effect and `params` its dials. Same click rules as a
//   clip. Its `path` is an identity, not a file
//   (`generator:<id>`), so moving and removing work as for clips; there is no
//   file to index, score or relink. While one plays, its layer's params mirror
//   back here, so the slot keeps how it was last set.
// - Agents file into any deck (the hub's `add_to_deck`, its own mtime CAS, the same
//   D4 rule): appended after a row's last filled slot, marked `new` until the
//   operator first plays the tile (`markSeen`). Row auto-pilot skips NEW tiles.
// - The operator's pick (selected tiles + the last tile clicked) is mirrored
//   into the hub's selection as `deck` (`studio_selection`), so "more like
//   this one" needs no path.

import { useEffect } from 'react';
import { create } from 'zustand';
import { call } from '../api/transport';
import { paramList, paramOverride, soundClips } from '../api/ipc';
import { hubCall, libraryItems, listFolder, putSelection, type LibraryItem } from '../api/hub';
import { outputHz, snapRate } from './cadence';
import { refreshOutput, useOutput } from './output';
import { isActiveJob } from '../api/jobStatus';
import { ensureHub, hubUp, refreshJobs, showName } from './hub';
import {
  applyClipSettings,
  generatorLayerId,
  generatorPath,
  imageParam,
  isGeneratorLayer,
  runsGenerator,
  isGeneratorPath,
  playSlot,
  playedPaths,
  refileSlot,
  stopSlot,
  swapClipInScene,
  type ClipSettings,
  type RowRef,
} from './clips';
import { UNASSIGNED, fileRow, knownRows, layerRow, normalizeRows, rowLayer, type Autopilot, type Hold, type RowInfo } from './deckRows';
import { CANVAS_TARGET, PLAIN_CLIP, findLayerOrStage, groupTarget, layersAndStages, needsClip, parseScene, prettify, sceneIds, targetOfSelect, type Layer } from './scene';
import { agentLive } from './agentLive';
import { newestEntryId } from './history';
import { reshare } from './reshare';
import { commitOnLeg, commitSceneMutation, settleCommits } from './sceneCommit';
import { legOf, useStore } from './store';

export { UNASSIGNED, layerRow, rowLayer };

export type Slot = {
  path: string;
  id: string | null;
  fp: string | null;
  settings?: ClipSettings;
  source?: string;
  /** Set on a smoothed clip: the file it was made from, which "Off" goes back to. */
  original?: string;
  /** Set on a generator slot: the effect it runs… */
  generator?: string;
  /** …and that effect's dials (a value or a driver), as last set. */
  params?: Record<string, unknown>;
  /** Filed by an agent and not played yet: a dot on the tile, a count on its deck tab. */
  new?: boolean;
  /** Row auto-play for this tile: `off` = auto-play skips it (a click still plays it);
   *  `loops` / `seconds` = its own play time over the row's (`Autopilot.hold`). */
  auto?: Hold & { off?: boolean };
  /** The tile's own picture, a file in `<show>/.wzrd/thumbs/` (`tileThumbnail.ts`);
   *  without one the tile shows its clip's library thumbnail or its shader's preview. */
  thumb?: string;
  /** The operator kept a clip made for another show's wall: no ⚠ for it (`wallBound.ts`). */
  wallOk?: boolean;
} | null;
export type Deck = {
  name: string;
  rows: Record<string, Slot[]>;
  /** ♪ on its tab: its clips play their own sound on the wall (`setDeckSound`). */
  sound?: boolean;
};
export type DecksDoc = {
  schema: 1;
  active: string;
  decks: Deck[];
  layers?: Record<string, RowInfo>;
  /** Set once the clip speeds stored in this show were snapped onto even frame rates
   *  (`snapStoredSpeeds`); a speed set after that stays as the operator left it. */
  cadence?: 1;
};

type DecksState = {
  /** scene_path the doc belongs to. */
  project: string | null;
  doc: DecksDoc | null;
  mtime: number | null;
  /** Slot paths whose file is gone (D3's Relink fixes them). */
  missing: Set<string>;
  error: string | null;
  /** Bumped when files were (re)indexed — slot thumbnails refetch. */
  indexed: number;
  /** The show's tile pictures, slot `thumb` → data URL (`tileThumbnail.ts`). */
  tileThumbs: Record<string, string>;
  /** Where a Finder drag hovers: a row (and slot), or the grid off any row. */
  fileOver: { row: string | null; at: number | null } | null;
  /** Slot paths with a bake running (Smooth, Seamless) → what it makes, e.g. "smooth 4×". */
  baking: Record<string, string>;
  /** Selected slots of the active deck (paths, in click order): ⌘/ctrl-click, ⇧-click, ⌘A. */
  selected: string[];
  /** Where ⌘V puts a one-row clipboard: the slot after the last clicked tile
   *  (or the empty slot clicked). */
  anchor: { row: string; at: number } | null;
  /** The last tile clicked: what an agent reads as "this one" (D12). */
  cursor: { path: string; row: string } | null;
};

export const useDecks = create<DecksState>(() => ({
  project: null,
  doc: null,
  mtime: null,
  missing: new Set(),
  error: null,
  indexed: 0,
  tileThumbs: {},
  fileOver: null,
  baking: {},
  selected: [],
  anchor: null,
  cursor: null,
}));

/** A fresh generator slot identity. */
const newGeneratorPath = () => generatorPath(crypto.randomUUID().slice(0, 8));

type ReadReply = { doc: DecksDoc; mtime_ms: number | null; missing: string[] };

const toast = (t: string, tone: 'info' | 'warn' | 'bad' | 'ok' = 'info') => useStore.getState().toast(t, tone);

export async function loadDecks() {
  const project = useStore.getState().project?.scene_path ?? null;
  if (!project) return;
  try {
    const r = await call<ReadReply>('decks_read');
    if (useStore.getState().project?.scene_path !== project) return;
    const cur = useDecks.getState();
    if (cur.project === project && cur.mtime === r.mtime_ms && cur.doc) {
      // Unchanged file; refresh the missing set only if it moved.
      if (!sameMissing(cur.missing, r.missing)) useDecks.setState({ missing: new Set(r.missing) });
    } else {
      const same = cur.project === project;
      useDecks.setState({
        project,
        // Another seat's write: the tiles it didn't touch keep their identity.
        doc: same && cur.doc ? reshare(cur.doc, r.doc) : r.doc,
        mtime: r.mtime_ms,
        missing: same && sameMissing(cur.missing, r.missing) ? cur.missing : new Set(r.missing),
        error: null,
      });
      scheduleTidy();
    }
    void fillLanded();
    void snapStoredSpeeds();
  } catch (e) {
    useDecks.setState({ error: String(e) });
  }
}

let snapping: string | null = null;
/** Once per show: every clip speed stored in its decks moves onto the nearest
 *  speed with an even frame rhythm on the output (`state/cadence.ts`), so a show
 *  made before the Speed fader had detents plays as smoothly as it can. A clip
 *  the library has no fps for keeps its speed. Clips playing from this deck's
 *  rows follow on the draft; the wall gets them at TAKE. */
async function snapStoredSpeeds() {
  const { doc, project } = useDecks.getState();
  if (!doc || doc.cadence || snapping === project) return;
  snapping = project;
  try {
    const paths = [...new Set(allSlots(doc).filter((s) => !s.generator && s.settings?.rate).map((s) => s.path))];
    const fps = new Map<string, number>();
    if (paths.length) {
      if (!useOutput.getState().displays.length) await refreshOutput();
      for (const i of await libraryItems(paths)) if (i.fps) fps.set(i.path, i.fps);
    }
    const hz = outputHz();
    const changed = new Set<string>();
    const ok = await editDecks((d) => {
      d.cadence = 1;
      for (const s of allSlots(d)) {
        const f = fps.get(s.path);
        const rate = s.settings?.rate;
        if (!f || !rate) continue;
        const to = snapRate(rate, f, hz);
        if (Math.abs(to / rate - 1) < 1e-6) continue;
        s.settings = { ...s.settings, rate: to };
        changed.add(s.path);
      }
    });
    if (!ok || !changed.size) return;
    const shown = useDecks.getState().doc;
    const deck = activeDeck(shown);
    for (const [row, slots] of Object.entries(deck?.rows ?? {})) {
      const layer = rowLayer(row);
      for (const s of slots) if (s?.settings && layer && changed.has(s.path)) applyClipSettings(s.path, layer, s.settings);
    }
    toast(`${changed.size} clip speed${changed.size > 1 ? 's' : ''} moved to the nearest even frame rate on ${hz} Hz`, 'info');
  } catch (e) {
    console.warn('snap clip speeds:', e);
  } finally {
    snapping = null;
  }
}

const sameMissing = (have: Set<string>, got: string[]) => got.length === have.size && got.every((p) => have.has(p));

/** Apply `op` to the doc and write it (CAS on mtime; one retry on a
 *  concurrent write). Optimistic: the grid shows the result at once. `op`
 *  edits a scratch copy in place; `reshare` then keeps every untouched part's
 *  identity (new objects only along the changed path: slot, row, deck, doc),
 *  so an edit re-renders only the rows and tiles it changed (`ClipGrid.tsx`). */
async function editDecks(op: (d: DecksDoc) => DecksDoc | void): Promise<boolean> {
  for (let attempt = 0; attempt < 2; attempt++) {
    const { doc, mtime } = useDecks.getState();
    if (!doc) return false;
    const next = structuredClone(doc);
    // Written even when nothing changed: an optimistic edit (`updateClipSettings`)
    // may already hold the state this write puts on disk.
    const out = reshare(doc, op(next) ?? next);
    useDecks.setState({ doc: out });
    try {
      const w = await call<{ mtime_ms: number; missing: string[] }>('decks_write', {
        doc: out,
        baseMtimeMs: mtime,
      });
      const { missing } = useDecks.getState();
      useDecks.setState({ mtime: w.mtime_ms, ...(sameMissing(missing, w.missing) ? {} : { missing: new Set(w.missing) }) });
      followRefiled(doc, out);
      return true;
    } catch (e) {
      if (String(e) === 'changed' && attempt === 0) {
        await loadDecks();
        continue;
      }
      toast(`Deck edit failed: ${e}`, 'bad');
      await loadDecks();
      return false;
    }
  }
  return false;
}

/** The one tie from the deck to the scene: a slot that changed row in the deck
 *  on show carries what it plays to the new row, whichever edit moved it. An
 *  edit that keeps a slot's row (or another deck: switching decks never changes
 *  what plays) has nothing to carry. Taking a slot off the deck is `removeSlot(s)`. */
function followRefiled(before: DecksDoc, after: DecksDoc) {
  const was = activeDeck(before);
  const now = was && after.decks.find((d) => d.name === was.name);
  if (!was || !now) return;
  for (const [to, slots] of Object.entries(now.rows)) {
    for (const slot of slots) {
      const from = slot && findSlot(was, slot.path)?.row;
      const layer = from && rowLayer(from);
      if (slot && layer && from !== to) refileSlot(slot, layer, rowRef(to, after));
    }
  }
}

// ---------- rows are layers (show-room D4) ----------

/** Both legs' layers, the draft's order with the wall-only ones slotted in after the
 *  layer they follow on the wall. */
function sceneLayers(designJson = useStore.getState().sceneJson, liveJson = useStore.getState().liveSceneJson): Layer[] {
  return mergeLegs(parseScene(designJson)?.layers ?? [], parseScene(liveJson)?.layers ?? []);
}

/** `sceneLayers` over two lists of layers. */
export function mergeLegs(draft: Layer[], live: Layer[]): Layer[] {
  const out = [...draft];
  const ids = new Set(draft.map((b) => b.id));
  let after = -1;
  for (const b of live) {
    if (ids.has(b.id)) {
      after = out.findIndex((x) => x.id === b.id);
      continue;
    }
    out.splice(++after, 0, b);
    ids.add(b.id);
  }
  return out;
}

/** The scenes' layers as the filing rule sees them: can each play a clip (a chain,
 *  `videoClip`, a clip effect), or does its effect make its own picture? */
function filingLayers(): { id: string; select: any; clips: boolean }[] {
  const { catalog } = useStore.getState();
  return sceneLayers().map((b) => ({ id: b.id, select: b.select, clips: !!b.stages?.length || b.effect === PLAIN_CLIP || needsClip(catalog[b.effect]) }));
}

/** The show's filing targets: Full frame, its groups, its regions. */
function showTargets(): string[] | null {
  const pack = useStore.getState().pack;
  return pack ? [CANVAS_TARGET, ...pack.groups.map((g) => groupTarget(g.id)), ...pack.regions.map((r) => r.id)] : null;
}

/** A row as the grid shows it. `layer` null = Unassigned. */
export type DeckRow = {
  key: string;
  layer: string | null;
  /** What the layer lights (its saved target when dormant). */
  select: any;
  /** Its layer is in neither scene: a removed layer's clips, dimmed. */
  dormant: boolean;
  autopilot: Autopilot | null;
};

/** The rows of `deck`, top to bottom: the scenes' layers, the dormant rows holding
 *  clips here, Unassigned while it holds tiles. */
export function deckRows(doc: DecksDoc | null, deck: Deck | null, layers: Layer[]): DeckRow[] {
  const info = doc?.layers ?? {};
  const rows: DeckRow[] = layers.map((b) => ({ key: layerRow(b.id), layer: b.id, select: b.select, dormant: false, autopilot: info[b.id]?.autopilot ?? null }));
  const shown = new Set(layers.map((b) => b.id));
  for (const [id, r] of Object.entries(info)) {
    if (!shown.has(id) && (deck?.rows[layerRow(id)] ?? []).some(Boolean)) {
      rows.push({ key: layerRow(id), layer: id, select: r.select, dormant: true, autopilot: r.autopilot ?? null });
    }
  }
  if ((deck?.rows[UNASSIGNED] ?? []).some(Boolean)) rows.push({ key: UNASSIGNED, layer: null, select: null, dormant: false, autopilot: null });
  return rows;
}

/** The shown deck's rows now. */
export const currentRows = () => {
  const { doc } = useDecks.getState();
  return deckRows(doc, activeDeck(doc), sceneLayers());
};

/** A row key → the layer it plays on and what that lights: the draft's, the wall's,
 *  else the dormant row's saved target. Null for Unassigned or a row nothing knows. */
export function rowRef(key: string, doc = useDecks.getState().doc): RowRef | null {
  const layer = rowLayer(key);
  if (!layer) return null;
  const b = sceneLayers().find((x) => x.id === layer);
  const select = b?.select ?? doc?.layers?.[layer]?.select;
  return select ? { layer, select } : null;
}

/** The row a render made for `target` goes on in `deck` of `d` (the D4 rule, `deckRows.ts`:
 *  a row this deck already fills wins), recording a new dormant row's target. */
function rowForIn(d: DecksDoc, deck: Deck, target: string | null | undefined): string {
  const used = Object.keys(deck.rows).filter((k) => deck.rows[k].some((s) => s != null));
  const r = fileRow(target, knownRows(d, filingLayers()), showTargets(), used);
  if (r.create) (d.layers ??= {})[r.create.layer] = { select: r.create.select };
  return r.row;
}

/** Keep `doc.layers` in step with the scenes and map an old file's target rows onto
 *  layer rows: each scene layer's selector recorded; a row no scene has, holding no
 *  clip in any deck, forgotten; a `layer:` row nothing knows the target of, to
 *  Unassigned. True when it changed `d`. */
function tidy(d: DecksDoc): boolean {
  const layers = sceneLayers();
  let changed = normalizeRows(d, filingLayers(), showTargets());
  const info = (d.layers ??= {});
  const inScene = new Set(layers.map((b) => b.id));
  changed = healWrappedRows(d, layers, inScene) || changed;
  for (const b of layers) {
    const cur = info[b.id];
    if (cur && JSON.stringify(cur.select) === JSON.stringify(b.select)) continue;
    info[b.id] = { ...cur, select: structuredClone(b.select) };
    changed = true;
  }
  for (const id of Object.keys(info)) {
    if (inScene.has(id) || d.decks.some((k) => (k.rows[layerRow(id)] ?? []).some(Boolean))) continue;
    delete info[id];
    for (const k of d.decks) delete k.rows[layerRow(id)];
    changed = true;
  }
  for (const k of d.decks) {
    for (const key of Object.keys(k.rows)) {
      const id = rowLayer(key);
      if (!id || info[id]) continue;
      const clips = k.rows[key].filter(Boolean);
      delete k.rows[key];
      if (clips.length) k.rows[UNASSIGNED] = [...(k.rows[UNASSIGNED] ?? []), ...clips];
      changed = true;
    }
  }
  if (!Object.keys(info).length) delete d.layers;
  return changed;
}

/** A deck generator wrapped under a new layer (an effect added on it) keeps its id as
 *  that layer's source stage. Its row was keyed by that id: when nothing in the scene
 *  is called that any more, the row (label, clips) belongs to the wrapping layer, not
 *  dormant at the bottom. Heals shows saved before `addChainEffect` followed the row. */
function healWrappedRows(d: DecksDoc, layers: Layer[], inScene: Set<string>): boolean {
  const info = (d.layers ??= {});
  let changed = false;
  for (const b of layers) {
    const src = b.stages?.[0]?.id;
    if (!src || !isGeneratorLayer(src) || inScene.has(src)) continue;
    const from = layerRow(src);
    const to = layerRow(b.id);
    if (!info[src] && !d.decks.some((k) => k.rows[from])) continue;
    for (const k of d.decks) {
      const moving = k.rows[from];
      if (!moving) continue;
      delete k.rows[from];
      const into = k.rows[to] ?? [];
      k.rows[to] = into.some(Boolean) ? [...into, ...moving.filter(Boolean)] : moving;
    }
    if (info[src]) {
      info[b.id] = { ...info[src], ...info[b.id], label: info[b.id]?.label || info[src].label };
      if (!info[b.id].label) delete info[b.id].label;
      delete info[src];
    }
    changed = true;
  }
  return changed;
}

let tidyTimer = 0;
/** Tidy the decks once the show's pack and draft are known (a scene change, a read). */
function scheduleTidy() {
  window.clearTimeout(tidyTimer);
  tidyTimer = window.setTimeout(() => {
    const st = useStore.getState();
    const { doc } = useDecks.getState();
    if (!doc || !st.pack || !st.sceneJson) return;
    if (tidy(structuredClone(doc))) void editDecks((d) => void tidy(d));
    void pruneOverrides();
  }, 400);
}

let prunedFor: string | null = null;
/** Once per opened show: clear the engine's knob overrides (`session.json`) that nothing
 *  holds any more. A removed tile, layer or deck leaves its own behind and nothing else
 *  clears them. Held: an id in either leg (layer, chain stage, master effect), a generator
 *  slot in any deck (`gen_<id>` keeps a slot's knobs between plays), a dormant row. Only
 *  at open, when no ⌘Z can still want one back. */
async function pruneOverrides() {
  const st = useStore.getState();
  const { doc, project } = useDecks.getState();
  if (!doc || !project || prunedFor === project || st.project?.scene_path !== project) return;
  const legs = [parseScene(st.sceneJson), parseScene(st.liveSceneJson)];
  if (legs.some((s) => !s)) return; // a leg not read yet: its layers would look gone
  prunedFor = project;
  const held = new Set([
    ...legs.flatMap(sceneIds),
    ...Object.keys(doc.layers ?? {}),
    ...allSlots(doc).filter((s) => s.generator).map((s) => generatorLayerId(s.path)),
  ]);
  try {
    for (const leg of ['live', 'design'] as const) {
      const { overrides } = await paramList(leg);
      const gone = Object.entries(overrides).filter(([id]) => !held.has(id));
      for (const [id, params] of gone) for (const param of Object.keys(params)) await paramOverride(id, param, null, leg);
      if (gone.length) st.setOverrides(leg, Object.fromEntries(Object.entries(overrides).filter(([id]) => held.has(id))));
    }
  } catch (e) {
    console.warn('prune overrides:', e);
  }
}

/** A layer's id changed (a rename, an old-shape generator layer rebuilt): its rows,
 *  record and the cursor follow, in every deck. */
export function followLayer(from: string, to: string) {
  if (from === to) return;
  const [a, b] = [layerRow(from), layerRow(to)];
  useDecks.setState((s) => ({
    cursor: s.cursor?.row === a ? { ...s.cursor, row: b } : s.cursor,
    anchor: s.anchor?.row === a ? { ...s.anchor, row: b } : s.anchor,
  }));
  return editDecks((d) => {
    for (const deck of d.decks) {
      const moving = deck.rows[a];
      if (!moving) continue;
      delete deck.rows[a];
      const into = deck.rows[b] ?? [];
      deck.rows[b] = into.some(Boolean) ? [...into, ...moving.filter(Boolean)] : moving;
    }
    if (d.layers?.[from]) {
      d.layers[to] = { ...d.layers[from], ...d.layers[to] };
      delete d.layers[from];
    }
  });
}

// ---------- a layer's display name ----------
//
// A layer's id never changes once made: the wall's pins, the deck rows and agents'
// edits are keyed by it, so renaming the id on the wall would jump a faded layer back
// in front of the crowd. What the operator renames is a display name, kept per show
// with the row (`doc.layers[id].label`, the same pattern as effects' `labels`): one
// name on both legs, surviving restarts. Every place the UI names a layer reads it
// through `layerName` / `useLayerName`; unset, it is the prettified id.

/** What the UI calls layer `id`. */
export function layerName(id: string, doc = useDecks.getState().doc): string {
  return doc?.layers?.[id]?.label || prettify(id);
}

/** `layerName`, re-rendering when that name changes. */
export function useLayerName(id: string): string {
  const label = useDecks((s) => s.doc?.layers?.[id]?.label);
  return label || prettify(id);
}

/** Every layer's display name, for a list (re-renders when any changes). */
export function useLayerNames(): (id: string) => string {
  const layers = useDecks((s) => s.doc?.layers);
  return (id) => layers?.[id]?.label || prettify(id);
}

/** Rename a layer (its display name; the id stays). Works on both legs, since nothing
 *  that plays is keyed by it. Empty, or the id's own name, goes back to the default. */
export function setLayerLabel(id: string, name: string) {
  const label = name.trim();
  const doc = useDecks.getState().doc;
  const select = rowRef(layerRow(id), doc)?.select;
  const next = label && label !== prettify(id) ? label : undefined;
  if (!doc || (!select && !doc.layers?.[id]) || doc.layers?.[id]?.label === next) return;
  return editDecks((d) => {
    const info = (d.layers ??= {});
    const { label: _old, ...cur } = info[id] ?? { select };
    info[id] = next ? { ...cur, label: next } : cur;
  });
}

/** Is the row's auto-play switched on? */
export const autoplayOn = (a: Autopilot | null | undefined): a is Autopilot => !!a && !a.off;

/** Row auto-play (D9): change its switch, order or play time. Switching it on plays
 *  from the deck shown now; switching it off keeps the order and time for next time. */
export function setRowAutopilot(layer: string, patch: { off?: boolean; mode?: Autopilot['mode']; hold?: Hold; deck?: string }) {
  const deck = patch.deck ?? activeDeck(useDecks.getState().doc)?.name;
  const select = rowRef(layerRow(layer))?.select;
  if (!deck || !select) return;
  return editDecks((d) => {
    const info = (d.layers ??= {});
    const cur = info[layer] ?? { select };
    const was: Autopilot = cur.autopilot ?? { mode: 'next', deck, off: true };
    const next: Autopilot = { ...was, ...patch };
    if (was.off && patch.off === false) next.deck = deck;
    if (!next.off) delete next.off;
    if (!next.hold?.loops && !next.hold?.seconds) delete next.hold;
    info[layer] = { ...cur, autopilot: next };
  });
}

/** A hand play (fire, cue, retrigger) on a row from the deck shown now: a row on
 *  auto-play carries on in that deck's row, after the tile just played, instead of
 *  jumping back into the deck it was switched on in. */
export function followDeck(layer: string) {
  const doc = useDecks.getState().doc;
  const deck = activeDeck(doc)?.name;
  const pilot = doc?.layers?.[layer]?.autopilot;
  if (!deck || !autoplayOn(pilot) || pilot.deck === deck) return;
  return editDecks((d) => {
    const a = d.layers?.[layer]?.autopilot;
    if (a) a.deck = deck;
  });
}

/** An agent played tiles from `deck`, which needn't be the one shown: like a hand play,
 *  their NEW marks go and their rows' auto-play carries on in that deck. */
export function notePlayed(plays: { layer: string; path: string }[], deck: string) {
  return editDecks((d) => {
    const from = d.decks.find((k) => k.name === deck);
    for (const { layer, path } of plays) {
      const slot = from && findSlot(from, path)?.slot;
      if (slot) delete slot.new;
      const pilot = d.layers?.[layer]?.autopilot;
      if (autoplayOn(pilot)) pilot.deck = deck;
    }
  });
}

/** A tile's own auto-play settings in the active deck (merged; a hold replaces the
 *  tile's old one, `{}` = back to the row's time). */
export function setSlotAuto(path: string, patch: { off?: boolean; hold?: Hold }) {
  return editDecks((d) => {
    const deck = activeDeck(d);
    const hit = deck && findSlot(deck, path);
    if (!hit) return;
    const cur = hit.slot.auto ?? {};
    const auto: NonNullable<NonNullable<Slot>['auto']> = patch.hold ? { off: cur.off, ...patch.hold } : { ...cur };
    if (patch.off != null) auto.off = patch.off;
    if (!auto.off) delete auto.off;
    if (!auto.loops) delete auto.loops;
    if (!auto.seconds) delete auto.seconds;
    if (Object.keys(auto).length) hit.slot.auto = auto;
    else delete hit.slot.auto;
  });
}

/** Auto-play leaves these tiles out (or takes them back) in every deck that holds them. */
export function skipTiles(paths: string[], off: boolean) {
  return editDecks((d) => {
    for (const s of allSlots(d)) {
      if (!paths.includes(s.path)) continue;
      const { off: _, ...rest } = s.auto ?? {};
      if (off) s.auto = { ...rest, off };
      else if (Object.keys(rest).length) s.auto = rest;
      else delete s.auto;
    }
  });
}

/** A tile's own picture in the active deck (`tileThumbnail.ts`); `null` = back to the shared one. */
export function setSlotThumb(path: string, thumb: string | null) {
  return editDecks((d) => {
    const deck = activeDeck(d);
    const hit = deck && findSlot(deck, path);
    if (!hit) return;
    if (thumb) hit.slot.thumb = thumb;
    else delete hit.slot.thumb;
  });
}

/** One dial of a generator tile, on its slot (`wallBound.ts::setTileMap` also writes
 *  the draft while the tile plays). */
export function setSlotParam(path: string, name: string, value: unknown) {
  return editDecks((d) => {
    for (const s of allSlots(d)) if (s.path === path) s.params = { ...(s.params ?? {}), [name]: value };
  });
}

/** Keep a clip made for another show's wall as it is (drops its ⚠). */
export function keepForeignClip(path: string) {
  return editDecks((d) => {
    for (const s of allSlots(d)) if (s.path === path) s.wallOk = true;
  });
}

export type DeckCounts = Record<string, { decks: number; clips: number; generators: number }>;
/** What each show's decks hold (show setup's "Decks from" picker). */
export const deckCounts = () => hubCall<{ shows: DeckCounts }>('GET', '/api/project/decks').then((r) => r.shows);

type DeckImport = { from: string; decks: number; clips: number; generators: number; layers: number; retargeted: string[]; maps: number; scene_layers: Layer[] };

/** Bring show `from`'s decks, tiles and layers into `project`, fitted to its wall by the
 *  hub (`deck_import.py`). The hub writes a closed show's files; for the open show it
 *  leaves the scene alone and the layers go through sceneCommit here, on both legs, dark.
 *  Resolves to the line that says what came in. */
export async function importDecksFrom(project: string, from: string): Promise<string> {
  const open = showName() === project;
  if (open) await settleCommits();
  const r = await hubCall<DeckImport>('POST', '/api/project/decks', { project, from, scene: !open });
  let layers = r.layers;
  if (open) {
    const add = (s: any) => {
      const taken = new Set(layersAndStages(s.layers ?? []).map((b) => b.id));
      const fresh = r.scene_layers.filter((b) => ![b, ...(b.stages ?? [])].some((x) => taken.has(x.id)));
      layers = Math.max(layers, fresh.length);
      s.layers = [...(s.layers ?? []), ...structuredClone(fresh)];
      return s;
    };
    commitOnLeg(add, 'design');
    commitOnLeg(add, 'live');
    await loadDecks();
  }
  const n = (k: number, word: string) => `${k} ${word}${k === 1 ? '' : 's'}`;
  return [
    `From ${r.from}: ${n(r.decks, 'new deck')}, ${n(r.clips, 'clip')}, ${n(r.generators, 'generator')}, ${n(layers, 'layer')}`,
    r.retargeted.length ? `${r.retargeted.join(', ')} now light${r.retargeted.length === 1 ? 's' : ''} the whole surface (the region isn’t in this pack)` : null,
    r.maps ? `${n(r.maps, 'growth dial')} moved to this wall’s growth` : null,
  ]
    .filter(Boolean)
    .join('. ');
}

/** Load each show's decks when it opens (App). */
export function useDecksLoader() {
  useEffect(() => {
    loadDecks();
    return useStore.subscribe((s, prev) => {
      if (s.project?.scene_path !== prev.project?.scene_path) {
        useDecks.setState({ project: null, doc: null, mtime: null, missing: new Set(), selected: [], cursor: null, anchor: null, fileOver: null });
        loadDecks();
      } else {
        if (s.sceneJson !== prev.sceneJson) mirrorGenerators(s.sceneJson);
        // After the act that aimed has finished (a rename moves its rows and the cursor right after).
        if (s.selectedLayerId !== prev.selectedLayerId) queueMicrotask(() => cursorFollowsAim(useStore.getState().selectedLayerId));
        if (s.sceneJson !== prev.sceneJson || s.liveSceneJson !== prev.liveSceneJson || s.pack !== prev.pack) scheduleTidy();
      }
    });
  }, []);
  useEffect(() => useDecks.subscribe(mirrorPick), []);
}

let pickTimer = 0;
/** The operator's deck pick → the hub's selection (`deck`), trailing clicks by 300 ms. */
function mirrorPick(s: DecksState, prev: DecksState) {
  if (s.selected === prev.selected && s.cursor === prev.cursor && s.doc?.active === prev.doc?.active) return;
  window.clearTimeout(pickTimer);
  pickTimer = window.setTimeout(() => {
    const { doc, selected, cursor } = useDecks.getState();
    const deck = activeDeck(doc);
    if (!deck || !hubUp()) return;
    const tile = (path: string, row?: string) => {
      const hit = findSlot(deck, path);
      return { path, row: row ?? hit?.row ?? null, ...(hit?.slot.generator ? { generator: hit.slot.generator } : {}) };
    };
    const pick = {
      project: showName(),
      deck: deck.name,
      tiles: selected.map((p) => tile(p)),
      cursor: cursor && findSlot(deck, cursor.path) ? tile(cursor.path, cursor.row) : null,
    };
    putSelection({ deck: pick }).catch((e) => console.warn('selection.deck:', e));
  }, 300);
}

/** How many tiles of `deck` are still NEW (an agent's, not played yet). */
export const newCount = (deck: Deck) => slotsOf(deck).filter((s) => s.new).length;

/** A tile played (cued or fired): an agent's NEW arrival has been seen. */
export function markSeen(path: string) {
  const deck = activeDeck(useDecks.getState().doc);
  if (!deck || !findSlot(deck, path)?.slot.new) return;
  void editDecks((d) => {
    const k = activeDeck(d);
    const hit = k && findSlot(k, path);
    if (hit) delete hit.slot.new;
  });
}

let mounted = 0;
let timer = 0;
/** Re-read decks.json every 2 s while a deck grid is on screen (another
 *  seat's edit shows up without a reload). */
export function useDecksLivePoll() {
  useEffect(() => {
    if (mounted++ === 0) {
      loadDecks();
      // Not while the desk is covered, unless an agent plays: auto-play has to see its new tiles.
      timer = window.setInterval(() => (!document.hidden || agentLive()) && loadDecks(), 2000);
    }
    return () => {
      if (--mounted === 0) window.clearInterval(timer);
    };
  }, []);
}

export function activeDeck(doc: DecksDoc | null): Deck | null {
  return doc?.decks.find((d) => d.name === doc.active) ?? doc?.decks[0] ?? null;
}

/** Every filled slot of one deck, row by row. */
const slotsOf = (deck: Deck) => Object.values(deck.rows).flat().filter((s): s is NonNullable<Slot> => s != null);
/** Every filled slot in every deck of the show. */
const allSlots = (doc: DecksDoc | null) => (doc?.decks ?? []).flatMap(slotsOf);

// ---------- generators ----------

let mirrorTimer = 0;
/** A playing generator's dials, or an agent's edit of them, follow into its
 *  slot; the write trails a drag. */
function mirrorGenerators(sceneJson: string) {
  const playing = layersAndStages(parseScene(sceneJson)?.layers ?? []).filter(runsGenerator);
  if (!playing.length) return;
  window.clearTimeout(mirrorTimer);
  mirrorTimer = window.setTimeout(() => {
    const behind = (slot: NonNullable<Slot>) => {
      const b = playing.find((x) => x.id === generatorLayerId(slot.path));
      if (!b) return null;
      const same = slot.generator === b.effect && JSON.stringify(slot.params ?? {}) === JSON.stringify(b.params ?? {});
      return same ? null : b;
    };
    const slots = (d: DecksDoc) => allSlots(d).filter((s) => s.generator != null);
    const doc = useDecks.getState().doc;
    if (!doc || !slots(doc).some(behind)) return;
    void editDecks((d) => {
      for (const s of slots(d)) {
        const b = behind(s);
        if (!b) continue;
        s.generator = b.effect;
        s.params = structuredClone(b.params ?? {});
      }
    });
  }, 400);
}

/** A new generator slot for `effect` on `row`, at the effect's defaults (`params`: the
 *  dials it starts from instead, e.g. an effect tile's clip). */
export async function addGenerator(effect: string, row: string, at?: number, params: Record<string, unknown> = {}) {
  const slot = { path: newGeneratorPath(), id: null, fp: null, generator: effect, params };
  const saved = await editDecks((d) => {
    const deck = activeDeck(d);
    if (deck) putSlot(deck.rows, row, slot, at);
  });
  return saved ? slot : null;
}

/** A deck tile for `effect` at slot `at` of `row`: a generator tile, or for a clip
 *  effect an effect tile over the row's nearest clip tile (the closest one left of `at`,
 *  else the first), with that clip's settings. Null when a clip effect finds no clip. */
export async function addEffectTile(effect: string, row: string, at: number) {
  if (!needsClip(useStore.getState().catalog[effect])) return addGenerator(effect, row, at);
  const clips = (activeDeck(useDecks.getState().doc)?.rows[row] ?? []).flatMap((s, i) => (s && !s.generator ? [{ s, i }] : []));
  const near = clips.filter((c) => c.i < at).at(-1) ?? clips[0];
  return near ? addGenerator(effect, row, at, { image: imageParam(near.s.path, near.s.settings) }) : null;
}

/** A Generators card clicked: play it on `row` (a row key), from the row's slot for it
 *  if it has one (with that slot's dials), else from a new one. Resolves to the slot
 *  played and whether it was made for this pick (the picker drops a made one when the
 *  next card replaces it, so cycling the library doesn't pile up slots). */
export async function playGenerator(effect: string, row: string): Promise<{ path: string; made: boolean } | undefined> {
  const ref = rowRef(row);
  if (!ref) return;
  // The leg the pick was made on. Writing a new slot takes a round trip: a fire in
  // the meantime moves the aim to the wall, and a ✦ cue must still land on the cue.
  const leg = legOf(useStore.getState());
  const held = activeDeck(useDecks.getState().doc)?.rows[row]?.find((s) => s?.generator === effect);
  const slot = held ?? (await addGenerator(effect, row));
  if (!slot) return;
  const id = playSlot(slot, ref, legOf(useStore.getState()) === leg ? undefined : leg);
  if (id && id !== ref.layer) void followLayer(ref.layer, id);
  markSeen(slot.path);
  return { path: slot.path, made: !held };
}

/** Take every slot that runs `effect` out of every deck of this show (its shader is being
 *  deleted), with no stop: the caller has already taken it off the cue. Resolves to how
 *  many went and the function that puts them back where they were. */
export async function dropGeneratorSlots(effect: string): Promise<{ count: number; restore: () => Promise<unknown> }> {
  const gone = (useDecks.getState().doc?.decks ?? []).flatMap((deck) =>
    Object.entries(deck.rows).flatMap(([row, slots]) =>
      slots.flatMap((s, at) => (s?.generator === effect ? [{ deck: deck.name, row, at, slot: structuredClone(s) }] : []))
    )
  );
  const restore = () => Promise.all([...new Set(gone.map((g) => g.deck))].map((d) => restoreSlots(d, gone.filter((g) => g.deck === d))));
  if (!gone.length) return { count: 0, restore };
  const paths = new Set(gone.map((g) => g.slot.path));
  await editDecks((d) => {
    for (const deck of d.decks) {
      for (const p of paths) takeSlot(deck, p);
      trimRows(deck);
    }
  });
  useDecks.setState((s) => ({ selected: s.selected.filter((p) => !paths.has(p)) }));
  return { count: gone.length, restore };
}

/** Another slot with the same shader and dials: two looks of one generator. */
export function duplicateGenerator(path: string) {
  return editDecks((d) => {
    const deck = activeDeck(d);
    const hit = deck && findSlot(deck, path);
    if (!deck || !hit) return;
    const { generator, params, thumb } = hit.slot;
    // Its picture comes along; a retake on either tile parts them (a new file each time).
    putSlot(deck.rows, hit.row, { path: newGeneratorPath(), id: null, fp: null, generator, params: structuredClone(params ?? {}), ...(thumb ? { thumb } : {}) });
  });
}

// ---------- deck tabs ----------

export const setActive = (name: string) => {
  useDecks.setState({ selected: [] });
  return editDecks((d) => {
    d.active = name;
  });
};

export function createDeck() {
  const doc = useDecks.getState().doc;
  if (!doc) return;
  let n = doc.decks.length + 1;
  while (doc.decks.some((d) => d.name === `Deck ${n}`)) n++;
  const name = `Deck ${n}`;
  return editDecks((d) => {
    d.decks.push({ name, rows: { [UNASSIGNED]: [] } });
    d.active = name;
  });
}

export function renameDeck(from: string, to: string) {
  const name = to.trim();
  const doc = useDecks.getState().doc;
  if (!name || name === from || !doc) return;
  if (doc.decks.some((d) => d.name === name)) {
    toast(`A deck called “${name}” exists already`, 'warn');
    return;
  }
  return editDecks((d) => {
    const deck = d.decks.find((x) => x.name === from);
    if (deck) deck.name = name;
    if (d.active === from) d.active = name;
    // A row's auto-pilot names the deck it plays from: it follows the rename.
    for (const r of Object.values(d.layers ?? {})) if (r.autopilot?.deck === from) r.autopilot = { ...r.autopilot, deck: name };
  });
}

export function deleteDeck(name: string) {
  const doc = useDecks.getState().doc;
  if (!doc || doc.decks.length <= 1) {
    toast('A show keeps at least one deck', 'warn');
    return;
  }
  return editDecks((d) => {
    d.decks = d.decks.filter((x) => x.name !== name);
    if (d.active === name) d.active = d.decks[0].name;
    // An auto-pilot playing from it has nothing left to play: off, so its header says so.
    for (const r of Object.values(d.layers ?? {})) if (r.autopilot?.deck === name) delete r.autopilot;
  });
}

/** ♪ on a deck's tab: may its clips be heard. The first deck switched on also needs the
 *  Sound master up; say so instead of staying silent. */
export function setDeckSound(name: string, on: boolean) {
  if (on && !useStore.getState().masters?.clipSound) toast('Raise the Sound fader (Masters) to hear this deck', 'info');
  return editDecks((d) => {
    const deck = d.decks.find((x) => x.name === name);
    if (deck && on) deck.sound = true;
    else if (deck) delete deck.sound;
  });
}

/** The clip files of the decks marked ♪, sorted. */
function heardClips(doc: DecksDoc | null): string[] {
  const slots = (doc?.decks ?? []).filter((d) => d.sound).flatMap((d) => Object.values(d.rows).flat());
  return [...new Set(slots.filter((s): s is NonNullable<Slot> => !!s && !s.generator).map((s) => s.path))].sort();
}

/** App-level: the engine knows which clips may be heard, after every deck change and
 *  every engine start (it keeps none of this itself). */
export function useClipSound() {
  const running = useStore((s) => s.engineRunning);
  const engine = useStore((s) => s.project); // read anew at every engine start (`App.tsx::hydrate`)
  const paths = useDecks((s) => heardClips(s.doc).join('\n'));
  useEffect(() => {
    if (running) soundClips(paths ? paths.split('\n') : []).catch((e) => console.warn('sound.clips', e));
  }, [running, engine, paths]);
}

export function moveDeck(name: string, to: number) {
  return editDecks((d) => {
    const i = d.decks.findIndex((x) => x.name === name);
    if (i < 0) return;
    const [deck] = d.decks.splice(i, 1);
    d.decks.splice(Math.max(0, Math.min(d.decks.length, to)), 0, deck);
  });
}

// ---------- slots ----------

function putSlot(rows: Record<string, Slot[]>, row: string, slot: Slot, at?: number) {
  const slots = (rows[row] ??= []);
  if (at != null && at >= 0) {
    while (slots.length < at) slots.push(null);
    if (slots[at] == null) slots[at] = slot;
    else slots.splice(at, 0, slot);
    return;
  }
  const empty = slots.indexOf(null);
  if (empty >= 0) slots[empty] = slot;
  else slots.push(slot);
}

/** How footage that wasn't rendered for its row plays: in the target's rectangle,
 *  filled the show's way (its clip fill), from its in point when triggered. */
export const DROP_DEFAULTS: ClipSettings = { fit: 'auto', placement: 'bounds', rate: 1, restart: true };

/** One entry of the hub's `/api/clips/import` reply. */
type ImportEntry = {
  source: string;
  clip: string | null;
  action: 'ready' | 'convert' | 'skip';
  reason: string | null;
  /** `clip` is a matching file that was already beside the source. */
  reused?: boolean;
  job?: string | null;
  item: Pick<LibraryItem, 'region' | 'wzrd'> | null;
};

/** A clip made for the target its row lights keeps the render's frame, which lines
 *  up with the wall; anything else fills the target. */
const defaultsFor = (madeFor: string | null | undefined, row: string, d: DecksDoc): ClipSettings | undefined => {
  return madeFor && madeFor === targetOfSelect(rowRef(row, d)?.select) ? undefined : DROP_DEFAULTS;
};

/** Where a bulk import lands (Studio's deck dialog): the deck `deck` (made, and shown,
 *  when the show has none by that name; an existing one stays where it is, since the
 *  operator may be mid-show on another), and over `rows` in equal runs, in order: the
 *  first run on the first row. No `rows`: each file's own region, as without `into`. */
export type ImportInto = { deck: string; rows?: string[] };

/** The layers a clip can be filed on, as rows, in the grid's order (the deck dialog's
 *  layer chips): a layer whose effect makes its own picture is left out. */
export const clipLayerRows = (): { row: string; name: string }[] =>
  filingLayers().filter((b) => b.clips).map((b) => ({ row: layerRow(b.id), name: layerName(b.id) }));

/** The hub's plan for `paths` (it starts the conversions) and the shell's slot for each
 *  file that can go on a deck; null + a toast when nothing can. */
async function planImport(paths: string[]): Promise<{ good: ImportEntry[]; skipped: ImportEntry[]; slots: Slot[] } | null> {
  if (!hubUp()) await ensureHub();
  if (!hubUp()) {
    toast('Importing clips needs the MCP server — it is not running', 'bad');
    return null;
  }
  toast(paths.length === 1 ? 'Importing clip…' : `Importing ${paths.length} items…`, 'info');
  let entries: ImportEntry[];
  try {
    entries = (await hubCall<{ clips: ImportEntry[] }>('POST', '/api/clips/import', { paths })).clips;
  } catch (e) {
    toast(`Import failed: ${e}`, 'bad');
    return null;
  }
  const good = entries.filter((e) => e.action !== 'skip' && e.clip);
  const skipped = entries.filter((e) => e.action === 'skip');
  if (!good.length) {
    const why = skipped[0]?.reason ?? 'nothing to import';
    toast(skipped.length === 1 ? `${name(skipped[0].source)}: ${why}` : `Nothing imported — ${why}`, 'warn');
    return null;
  }
  const slots = await slotsFor(good.map((e) => e.clip!));
  return slots && { good, skipped, slots };
}

/** Video files dropped on a deck → clips in the active deck: `row` (from slot
 *  `at` on), else each file's own region; or wherever `into` says. The hub converts
 *  what isn't playable (a clip beside the source; a batch queues) and the slot points
 *  at the file that job writes, showing "converting" until it lands. A clip already in
 *  the deck moves to its new row — a file sits in a deck once. */
export async function importFiles(paths: string[], row?: string, at?: number, into?: ImportInto): Promise<boolean> {
  const plan = await planImport(paths);
  if (!plan) return false;
  const { good, skipped, slots } = plan;
  const spread = into?.rows?.length ? into.rows : null;
  let moved = 0;
  const ok = await editDecks((d) => {
    moved = 0; // a retry after a concurrent write runs this again
    let deck = into ? d.decks.find((x) => x.name === into.deck) : activeDeck(d);
    if (!deck && into) {
      deck = { name: into.deck, rows: { [UNASSIGNED]: [] } };
      d.decks.push(deck);
      d.active = into.deck;
    }
    if (!deck) return;
    slots.forEach((s, i) => {
      if (!s) return;
      const e = good[i];
      const r = spread ? spread[Math.floor((i * spread.length) / good.length)] : row ?? rowForIn(d, deck, e.item?.region);
      const existing = takeSlot(deck, s.path);
      if (existing) moved++;
      const slot = existing ?? {
        ...s,
        ...(e.source !== e.clip ? { source: e.source } : {}),
        ...(defaultsFor(e.item?.region, r, d) ? { settings: { ...defaultsFor(e.item?.region, r, d) } } : {}),
      };
      putSlot(deck.rows, r, slot, at != null ? at + i : undefined);
    });
    trimRows(deck);
  });
  if (!ok) return false;
  refreshJobs(); // the slots read "converting" from the job feed: don't wait for its next poll
  for (const e of good) signal(e.clip!, 'deck_add');
  const converting = good.filter((e) => e.action === 'convert').length;
  const reused = good.filter((e) => e.reused);
  const parts = [
    converting
      ? `Converting ${converting}`
      : reused.length === 1 && good.length === 1
        ? `Using existing ${name(reused[0].clip!)}`
        : `Added ${good.length} clip${good.length === 1 ? '' : 's'}`,
    into ? `${good.length} in deck ${into.deck}` : null,
    reused.length && (converting || good.length > 1) ? `using ${reused.length} existing` : null,
    moved ? `${moved} already in this deck, moved` : null,
    skippedNote(skipped),
  ];
  toast(parts.filter(Boolean).join(' · '), skipped.length ? 'warn' : 'info');
  return true;
}

/** "skipped a.txt, b.gif" — the names while they fit a toast, else the count and why. */
const skippedNote = (skipped: ImportEntry[]) =>
  !skipped.length
    ? null
    : skipped.length <= 3
      ? `skipped ${skipped.map((e) => name(e.source)).join(', ')}`
      : `skipped ${skipped.length} (${skipped[0].reason ?? 'not playable'})`;

/** Library files onto the deck clipboard (Studio's ⌘C): ⌘V in any deck pastes them
 *  after the tile last clicked there. What the engine can't play starts converting
 *  now, as on an import, so the pasted tiles read "converting" until their clips land. */
export async function copyFiles(paths: string[]): Promise<boolean> {
  const plan = await planImport(paths);
  if (!plan) return false;
  const { good, skipped, slots } = plan;
  clipboard = slots.flatMap((s, i) => {
    const e = good[i];
    // A render made for a region keeps its frame (it lines up with the wall there); other footage fills.
    const fill = e.item?.region ? {} : { settings: { ...DROP_DEFAULTS } };
    return s ? [{ row: UNASSIGNED, cut: false, slot: { ...s, ...(e.source !== e.clip ? { source: e.source } : {}), ...fill } }] : [];
  });
  refreshJobs();
  const converting = good.filter((e) => e.action === 'convert').length;
  const parts = [`Copied ${clipsWord(clipboard.length)} — ⌘V pastes into any deck`, converting ? `converting ${converting}` : null, skippedNote(skipped)];
  toast(parts.filter(Boolean).join(' · '), skipped.length ? 'warn' : 'info');
  return true;
}

const name = (p: string) => p.split('/').pop() ?? p;

/** The shell's slot (render id + fingerprint) for each file; null + a toast on failure. */
async function slotsFor(paths: string[]): Promise<Slot[] | null> {
  try {
    return await call<Slot[]>('deck_slots', { paths });
  } catch (e) {
    toast(`Add to deck failed: ${e}`, 'bad');
    return null;
  }
}

/** Pull a slot out of the deck by path, leaving an empty slot behind. */
function takeSlot(deck: Deck, path: string): NonNullable<Slot> | null {
  let found: Slot = null;
  for (const ss of Object.values(deck.rows)) {
    const i = ss.findIndex((s) => s?.path === path);
    if (i >= 0) {
      found = ss[i];
      ss[i] = null;
    }
  }
  return found;
}

function trimRows(deck: Deck) {
  for (const r of Object.keys(deck.rows)) {
    while (deck.rows[r].length && deck.rows[r][deck.rows[r].length - 1] == null) deck.rows[r].pop();
  }
}

/** Add library files to the active deck — `row` (and slot `at`) or each
 *  file's own region. A video the engine can't decode can't play: it goes through the same
 *  import as a Finder drop. Resolves false when nothing was added. */
export async function addToDeck(
  items: Pick<LibraryItem, 'path' | 'region' | 'kind' | 'playable'>[],
  row?: string,
  at?: number
): Promise<boolean> {
  if (!items.length) return false;
  if (items.some((i) => i.kind === 'video' && !i.playable)) return importFiles(items.map((i) => i.path), row, at);
  const slots = await slotsFor(items.map((i) => i.path));
  if (!slots) return false;
  const ok = await editDecks((d) => {
    const deck = activeDeck(d);
    if (!deck) return;
    slots.forEach((s, i) => {
      const r = row ?? rowForIn(d, deck, items[i].region);
      const already = slotsOf(deck).some((x) => x.path === s?.path);
      if (!already) putSlot(deck.rows, r, s, at != null ? at + i : undefined);
    });
  });
  if (ok) for (const i of items) signal(i.path, 'deck_add');
  return ok;
}

let filling = false;
/** Converted files landed: a slot written before its file existed gets the id +
 *  fingerprint Relink matches on, and the grid refetches thumbnails. */
async function fillLanded() {
  const { doc, missing } = useDecks.getState();
  if (filling || !doc) return;
  const bare = new Set(allSlots(doc).filter((s) => !s.generator && !s.fp && !missing.has(s.path)).map((s) => s.path));
  if (!bare.size) return;
  filling = true;
  try {
    const fresh = await call<Slot[]>('deck_slots', { paths: [...bare] });
    const byPath = new Map(fresh.filter(Boolean).map((s) => [s!.path, s!]));
    await editDecks((d) => {
      for (const slot of allSlots(d)) {
        const f = byPath.get(slot.path);
        if (f) {
          slot.id = f.id;
          slot.fp = f.fp;
        }
      }
    });
    useDecks.setState((s) => ({ indexed: s.indexed + 1 }));
  } catch (e) {
    console.warn('deck slots:', e);
  } finally {
    filling = false;
  }
}

/**
 * Show setup's "Lock in this crop": the hub renders the projector-alignment
 * clip for the crop `image` in the background (`alignment_clip`, a DXV beside
 * it, at its own size), and its slot goes first on the Full frame row of that
 * show's "Main" deck right away, showing "converting" until the file lands. The
 * previous crop's clip leaves the row (the hub trashes its file). `showDir` may
 * be a show other than the open one. Never throws: a failure is a toast.
 */
export async function startAlignmentClip(showDir: string, image: string, maps?: string[]): Promise<void> {
  const out = image.replace(/(_lit)?\.png$/i, '') + '_alignment.mov';
  try {
    if (!hubUp()) await ensureHub();
    if (!hubUp()) throw new Error('the MCP server is not running');
    const { clip } = await hubCall<{ clip: string; job: string | null }>('POST', '/api/surface/alignment', { image, out, ...(maps ? { maps } : {}) });
    await call('deck_place', { dir: showDir, row: CANVAS_TARGET, slot: { path: clip, id: null, fp: null }, replaceSuffix: '_alignment.mov' });
    refreshJobs();
    if (useStore.getState().project?.dir === showDir) await loadDecks();
    toast('Alignment clip rendering in the background: it lands on the deck’s Full frame row', 'info');
  } catch (e) {
    toast(`Alignment clip not started: ${e}`, 'warn');
  }
}

/** A conversion failed: try the slot's source again. */
export function retryConversion(source: string) {
  return importFiles([source]);
}

// ---------- per-clip settings ----------

const settingWrites = new Map<string, { patch: ClipSettings; replace: boolean; timer: number }>();

function findSlot(deck: Deck, path: string): { row: string; slot: NonNullable<Slot> } | null {
  for (const [row, ss] of Object.entries(deck.rows)) {
    const slot = ss.find((s) => s?.path === path);
    if (slot) return { row, slot };
  }
  return null;
}

/** Change a clip's settings in the active deck. Instant on screen and on DESIGN
 *  when it plays there; the file write trails a slider drag. `replace` swaps the
 *  whole set (Reset), anything else merges. */
export function updateClipSettings(path: string, patch: ClipSettings, replace = false) {
  const merge = (cur: ClipSettings | undefined) => (replace ? { ...patch } : { ...cur, ...patch });
  const doc = useDecks.getState().doc;
  if (!doc) return;
  const next = structuredClone(doc);
  const deck = activeDeck(next);
  const hit = deck && findSlot(deck, path);
  if (!hit) return;
  hit.slot.settings = merge(hit.slot.settings);
  useDecks.setState({ doc: reshare(doc, next) }); // a drag moves one tile, not the grid
  const layer = rowLayer(hit.row);
  if (layer) applyClipSettings(path, layer, hit.slot.settings);

  const pending = settingWrites.get(path);
  if (pending) window.clearTimeout(pending.timer);
  const all = replace ? { ...patch } : { ...pending?.patch, ...patch };
  const whole = replace || !!pending?.replace;
  settingWrites.set(path, {
    patch: all,
    replace: whole,
    timer: window.setTimeout(() => {
      settingWrites.delete(path);
      void editDecks((d) => {
        const a = activeDeck(d);
        const h = a && findSlot(a, path);
        if (h) h.slot.settings = whole ? { ...all } : { ...h.slot.settings, ...all };
      });
    }, 250),
  });
}

// ---------- baked variants: Smooth (in-between frames, wzrd/interpolate.py) ----------

let smoothKnown: boolean | null = null;
/** Can this machine smooth a clip? The panel hides the action if not. Only a
 *  reply from the hub is remembered: a hub that is down says nothing. */
export async function smoothAvailable(): Promise<boolean> {
  if (smoothKnown != null) return smoothKnown;
  if (!hubUp()) return false;
  try {
    smoothKnown = (await hubCall<{ available: boolean }>('GET', '/api/clips/smooth')).available;
    return smoothKnown;
  } catch {
    return false;
  }
}

/** The factor a smoothed clip's file was made at (`..._smooth4x.mov`), else null. */
export function smoothFactor(path: string): number | null {
  const m = /_smooth(\d+)x\.mov$/.exec(path);
  return m ? Number(m[1]) : null;
}

/** Every slot playing `from` in this show becomes `to`, settings kept; a deck that
 *  already holds `to` keeps its slots as they are (a file sits in a deck once). */
async function swapSlots(from: string, to: string, original: string | null) {
  const [fresh] = await call<Slot[]>('deck_slots', { paths: [to] });
  const ok = await editDecks((d) => {
    for (const deck of d.decks) {
      const slots = slotsOf(deck);
      if (slots.some((s) => s.path === to)) continue;
      for (const s of slots) {
        if (s.path !== from) continue;
        s.path = to;
        s.id = fresh?.id ?? null;
        s.fp = fresh?.fp ?? null;
        if (original) s.original = original;
        else delete s.original;
      }
    }
  });
  if (ok) {
    swapClipInScene(from, to);
    useDecks.setState((s) => ({ indexed: s.indexed + 1 }));
  }
  return ok;
}

const JOB_POLL_MS = 2000;

/** A copy the old Seamless baked (`..._seamless.mov`, maybe smoothed after). The
 *  engine now cross-fades any clip's loop live (`loop: 'seamless'`), so nothing
 *  bakes these any more; they still play, and the first loop or smoothing change
 *  moves the slot back to its original file (`rebake`). */
export function isBakedSeamless(path: string): boolean {
  return /_seamless(_smooth\d+x)?\.mov$/.test(path);
}

/** One smoothing bake on the hub (`/api/clips/smooth`): the finished clip's path,
 *  once its job is done; null when it failed (toasted) or was cancelled. */
async function bake(body: Record<string, unknown>, what: string): Promise<string | null> {
  if (!hubUp()) await ensureHub();
  if (!hubUp()) {
    toast(`${what} needs the MCP server — it is not running`, 'bad');
    return null;
  }
  const r = await hubCall<{ clip: string; action: 'ready' | 'running'; job: string | null }>('POST', '/api/clips/smooth', body);
  if (!r.job) return r.clip;
  refreshJobs();
  toast(`${what} ${name(String(body.path))}`, 'info');
  for (;;) {
    await new Promise((done) => window.setTimeout(done, JOB_POLL_MS));
    const job = await hubCall<{ status: string; error: string | null }>('GET', `/api/jobs/item?job=${r.job}`);
    if (isActiveJob(job)) continue;
    if (job.status === 'cancelled') return null;
    if (job.status !== 'done') {
      toast(`${what} failed: ${job.error ?? job.status}`, 'bad');
      return null;
    }
    return r.clip;
  }
}

/** Swap a slot to its original file, smoothed by `factor` (null: as made), reusing a
 *  file already made. The slot keeps playing its current file until the new one
 *  lands; closing the app mid-job loses only the swap: the next click finds the
 *  finished file. A slot on an old baked seamless copy keeps looping seamlessly,
 *  now live. The new path, or null when nothing changed. */
async function rebake(slot: NonNullable<Slot>, factor: number | null, what: string, done: string) {
  const from = slot.path;
  const original = slot.original ?? slot.path;
  if (useDecks.getState().baking[from]) return null;
  const setBaking = (label: string | null) =>
    useDecks.setState((s) => {
      const baking = { ...s.baking };
      if (label) baking[from] = label;
      else delete baking[from];
      return { baking };
    });
  setBaking(factor ? `smooth ${factor}×` : 'original');
  try {
    let clip: string | null = original;
    if (factor) clip = await bake({ path: clip, factor }, `Smoothing ${factor}×`);
    if (!clip || clip === from) return null;
    if (!(await swapSlots(from, clip, clip === original ? null : original))) return null;
    if (isBakedSeamless(from)) updateClipSettings(clip, { loop: 'seamless' });
    toast(`${name(original)} ${done}`, 'ok');
    return clip;
  } catch (e) {
    toast(`${what} failed: ${e}`, 'bad');
    return null;
  } finally {
    setBaking(null);
  }
}

/** Bake in-between frames into a slot's clip. */
export function smoothClip(slot: NonNullable<Slot>, factor: number) {
  return rebake(slot, factor, 'Smoothing', `is now smoothed ${factor}×`);
}

/** Back to the clip without in-between frames. The smoothed file stays. */
export function unsmoothClip(slot: NonNullable<Slot>) {
  return rebake(slot, null, 'Unsmoothing', 'is no longer smoothed');
}

/** How a slot's clip loops (`loop`, and a seamless loop's `seam` fade). A slot on an
 *  old baked seamless copy first moves back to its original file. */
export async function setLoop(slot: NonNullable<Slot>, patch: Pick<ClipSettings, 'loop' | 'seam'>) {
  if (!isBakedSeamless(slot.path)) return updateClipSettings(slot.path, patch);
  const to = await rebake(slot, smoothFactor(slot.path), 'Back to the plain clip', 'now loops live');
  if (to) updateClipSettings(to, patch);
}

// ---------- dragging tiles (within a deck, and onto another deck's tab) ----------
//
// A tile drag that rests on another deck's tab shows that deck while the drag goes
// on (`ClipGrid.tsx::DeckTab`), so the drop lands in a deck the tiles aren't in.
// `noteTileDrag` remembers where they came from; every drop op pulls a tile out of
// the deck on show, else out of that one. A tile moved to another deck keeps playing
// where it plays (switching decks never changes what plays).

let tileDrag: { deck: string; paths: string[] } | null = null;

/** A tile drag started (its payload): which deck its tiles leave. */
export function noteTileDrag(paths: string[]) {
  const deck = activeDeck(useDecks.getState().doc);
  tileDrag = deck ? { deck: deck.name, paths } : null;
}

/** The deck the dropped `paths` came from, when it isn't the one on show. */
function dragSource(d: DecksDoc, paths: string[]): Deck | null {
  const from = tileDrag && tileDrag.deck !== activeDeck(d)?.name && paths.every((p) => tileDrag!.paths.includes(p)) ? tileDrag.deck : null;
  return (from && d.decks.find((k) => k.name === from)) || null;
}

/** Take `path` out of `deck` (else `source`): its place left empty, or (`close`) spliced out. */
function pullSlot(deck: Deck, source: Deck | null, path: string, close: boolean): NonNullable<Slot> | null {
  for (const k of [deck, source]) {
    for (const ss of Object.values(k?.rows ?? {})) {
      const i = ss.findIndex((s) => s?.path === path);
      if (i < 0) continue;
      const slot = ss[i];
      if (close) ss.splice(i, 1);
      else ss[i] = null;
      return slot;
    }
  }
  return null;
}

/** Drag slots to another row / position: in grid order, side by side from `at`
 *  (else into the row's first free slots). */
export function moveSlots(paths: string[], row: string, at?: number) {
  const order = inGridOrder(paths, true);
  return editDecks((d) => {
    const deck = activeDeck(d);
    if (!deck) return;
    const source = dragSource(d, order);
    const taken = order.map((p) => pullSlot(deck, source, p, false)).filter((s): s is NonNullable<Slot> => s != null);
    trimRows(deck);
    if (source) trimRows(source);
    taken.forEach((slot, k) => putSlot(deck.rows, row, slot, at != null ? at + k : undefined));
  });
}

/** One tile dropped on another: the two trade places (row and column). A tile from
 *  another deck inserts before it instead (trading would send this one away). */
export function tradeSlots(a: string, b: string) {
  if (a === b) return;
  const deck = activeDeck(useDecks.getState().doc);
  const there = deck && findSlot(deck, b);
  if (!deck || !there) return;
  if (!findSlot(deck, a)) return insertSlots([a], there.row, (deck.rows[there.row] ?? []).findIndex((s) => s?.path === b));
  return editDecks((d) => {
    const k = activeDeck(d);
    const at = (p: string) => {
      for (const ss of Object.values(k?.rows ?? {})) {
        const i = ss.findIndex((s) => s?.path === p);
        if (i >= 0) return { ss, i };
      }
      return null;
    };
    const pa = at(a);
    const pb = at(b);
    if (!pa || !pb) return;
    [pa.ss[pa.i], pb.ss[pb.i]] = [pb.ss[pb.i], pa.ss[pa.i]];
  });
}

/** Tiles dropped between two others: they leave their places (the gap closes, like
 *  a list) and land side by side before column `at` of `row`, in grid order. */
export function insertSlots(paths: string[], row: string, at: number) {
  const order = inGridOrder(paths, true);
  if (!order.length) return;
  return editDecks((d) => {
    const deck = activeDeck(d);
    if (!deck) return;
    const source = dragSource(d, order);
    const want = new Set(order);
    // `at` counts the moving tiles that sit before it in this row; they are about to leave.
    const leaving = (deck.rows[row] ?? []).slice(0, at).filter((s) => s && want.has(s.path)).length;
    const taken = order.map((p) => pullSlot(deck, source, p, true)).filter((s): s is NonNullable<Slot> => s != null);
    const slots = (deck.rows[row] ??= []);
    const to = at - leaving;
    while (slots.length < to) slots.push(null);
    slots.splice(to, 0, ...taken);
    trimRows(deck);
    if (source) trimRows(source);
  });
}

/** Tiles dropped on a deck's tab: into that deck, each on the row it had, in its
 *  first free slots. A tile that deck holds already stays where it is in both. */
export function moveToDeck(paths: string[], name: string) {
  const order = inGridOrder(paths, true);
  return editDecks((d) => {
    const to = d.decks.find((k) => k.name === name);
    const from = dragSource(d, order) ?? activeDeck(d);
    if (!to || !from || to === from) return;
    for (const p of order) {
      const hit = findSlot(from, p);
      if (!hit || findSlot(to, p)) continue;
      pullSlot(from, null, p, false);
      putSlot(to.rows, hit.row, hit.slot);
    }
    trimRows(from);
  });
}

/** Off the deck means off the cue too: a clip still playing here would have no
 *  tile left to stop it from. Never the wall, whatever the aim: tidying a deck mid-set
 *  must not black out what plays (it stays as an OFF DECK tile to stop from). */
export function removeSlot(path: string) {
  return removeSlots([path]);
}

type Gone = { row: string; at: number; slot: NonNullable<Slot> }[];

/** What ✕, ⌫, ⌘⌫ and ⌘X took off a deck, newest last, for ⌘Z. `entry` = the draft
 *  history's newest entry then, so ⌘Z takes tiles and draft edits back in order. */
let removed: { project: string | null; deck: string; gone: Gone; entry: number }[] = [];
const MAX_REMOVED = 40;

/** Take slots off the active deck (✕, ⌫, ⌘⌫, ⌘X). Silent (a popup per removed tile
 *  covered the grid): ⌘Z puts them back. */
async function removeSlots(paths: string[]) {
  const taken = await takeSlots(paths);
  if (!taken?.ok) return false;
  removed.push({ project: useDecks.getState().project, deck: taken.name, gone: taken.gone, entry: newestEntryId() });
  removed = removed.slice(-MAX_REMOVED);
  return true;
}

/** ⌘Z: the last removed tiles back where they were, if no draft edit still applied is
 *  newer and their deck is on show. The deck only: a cue the removal stopped is the
 *  draft's next ⌘Z. False = nothing here to undo. */
export function undoRemoveSlots(): boolean {
  const { project, doc } = useDecks.getState();
  removed = removed.filter((r) => r.project === project);
  const last = removed.at(-1);
  if (!last || newestEntryId() > last.entry || activeDeck(doc)?.name !== last.deck) return false;
  removed.pop();
  void restoreSlots(last.deck, last.gone);
  return true;
}

/** Take slots off the active deck outside ⌘Z, for a caller that offers its own
 *  undo (Delete from disk): resolves to the function that puts them back, or null. */
export async function dropSlots(paths: string[]): Promise<(() => Promise<unknown>) | null> {
  const taken = await takeSlots(paths);
  return taken?.ok ? () => restoreSlots(taken.name, taken.gone) : null;
}

/** The shared half of `removeSlots` / `dropSlots`: stop what DESIGN plays from
 *  these slots and take them off the active deck. */
async function takeSlots(paths: string[]) {
  const deck = activeDeck(useDecks.getState().doc);
  if (!deck) return null;
  const want = new Set(paths);
  const gone: Gone = [];
  for (const [row, slots] of Object.entries(deck.rows)) {
    slots.forEach((s, at) => s && want.has(s.path) && gone.push({ row, at, slot: structuredClone(s) }));
  }
  if (!gone.length) return null;
  for (const g of gone) {
    const layer = rowLayer(g.row);
    if (layer) stopSlot(layer, g.slot.path, true);
  }
  const name = deck.name;
  const ok = await editDecks((d) => {
    const k = d.decks.find((x) => x.name === name);
    if (!k) return;
    for (const g of gone) takeSlot(k, g.slot.path);
    trimRows(k);
  });
  useDecks.setState((s) => ({ selected: s.selected.filter((p) => !want.has(p)) }));
  return { ok, name, gone };
}

/** Undo of `removeSlots`: each slot back in its row and column, unless the
 *  deck holds it again by now. */
function restoreSlots(deckName: string, gone: Gone) {
  return editDecks((d) => {
    const deck = d.decks.find((x) => x.name === deckName);
    if (!deck) return;
    const held = new Set(slotsOf(deck).map((s) => s.path));
    for (const g of [...gone].sort((a, b) => a.at - b.at)) {
      if (!held.has(g.slot.path)) putSlot(deck.rows, g.row, g.slot, g.at);
    }
  });
}

// ---------- selection + clipboard (⌘/ctrl-click, ⇧-click range, ⌘A row → deck, ⌘C/⌘X/⌘V, ⌘⌫) ----------
//
// The keys act only while the deck grid has focus: the last press landed in it
// (`trackGridFocus`). The clipboard is in-app (slots, not files) and outlives a
// deck switch, so ⌘C in one deck + ⌘V in another copies clips between decks.
// Paste: a clipboard from one row lands in the anchor's row, side by side after
// the last clicked tile; one spanning rows keeps each clip on its own row. A
// file plays from one slot per deck, so a clip the deck already holds is
// skipped (cut + paste moves it). A copied generator becomes a new slot with
// the same dials; a cut one keeps its identity.

let gridFocus = false;
let clipboard: { row: string; slot: NonNullable<Slot>; cut: boolean }[] = [];

/** Follow whether the last press was on the deck grid (useShortcuts). */
export function trackGridFocus(): () => void {
  const down = (e: PointerEvent) => {
    const t = e.target as Element | null;
    gridFocus = !!t?.closest?.('[data-deck-grid]');
  };
  window.addEventListener('pointerdown', down, true);
  return () => window.removeEventListener('pointerdown', down, true);
}

/** The grid's row order: the layers, the dormant rows, Unassigned. */
const rowOrder = (): string[] => currentRows().map((r) => r.key);

/** The active deck's slots among `paths` (all when omitted), top row first, left to right. */
function deckClips(paths?: Iterable<string>): { row: string; at: number; slot: NonNullable<Slot> }[] {
  const deck = activeDeck(useDecks.getState().doc);
  if (!deck) return [];
  const want = paths ? new Set(paths) : null;
  const order = rowOrder();
  const rank = (row: string) => (order.indexOf(row) + order.length + 1) % (order.length + 1);
  return Object.entries(deck.rows)
    .sort(([a], [b]) => rank(a) - rank(b))
    .flatMap(([row, ss]) => ss.map((slot, at) => ({ row, at, slot })))
    .filter((c): c is { row: string; at: number; slot: NonNullable<Slot> } => c.slot != null && (!want || want.has(c.slot.path)));
}

/** `paths` in grid order. `dragged`: tiles from another deck (a drag that switched
 *  decks on the way) keep their order there, after the ones on show. */
export function inGridOrder(paths: string[], dragged = false): string[] {
  const here = deckClips(paths).map((c) => c.slot.path);
  if (!dragged || !tileDrag) return here;
  const away = paths.filter((p) => !here.includes(p));
  const order = tileDrag.paths;
  return [...here, ...away.sort((x, y) => order.indexOf(x) - order.indexOf(y))];
}

/** A tile clicked: `add` (⌘/ctrl) toggles it in the selection, else it becomes the selection. */
export function selectSlot(path: string, row: string, at: number, add: boolean) {
  useDecks.setState((s) => ({
    selected: !add ? [path] : s.selected.includes(path) ? s.selected.filter((p) => p !== path) : [...s.selected, path],
    anchor: { row, at: at + 1 },
    cursor: { path, row },
  }));
}

/** ⇧-click: every tile from the cursor (the last plain or ⌘ click) to this one, in grid
 *  order (left to right, row after row). The cursor stays put, so the next ⇧-click
 *  re-spans from it, as in Finder. No cursor yet: this tile alone. */
export function selectRange(path: string, row: string, at: number) {
  const from = useDecks.getState().cursor?.path;
  const all = deckClips().map((c) => c.slot.path);
  const i = from ? all.indexOf(from) : -1;
  const j = all.indexOf(path);
  if (i < 0 || j < 0) return selectSlot(path, row, at, false);
  useDecks.setState({ selected: all.slice(Math.min(i, j), Math.max(i, j) + 1), anchor: { row, at: at + 1 } });
}

/** ⌘A: the aimed layer's row; pressed again (that row already selected), the whole deck. */
function selectAll() {
  const st = useStore.getState();
  const row = st.selectedLayerId ? layerRow(st.selectedLayerId) : useDecks.getState().cursor?.row;
  const all = deckClips().map((c) => c.slot.path);
  const inRow = row ? deckClips().filter((c) => c.row === row).map((c) => c.slot.path) : [];
  const sel = new Set(useDecks.getState().selected);
  const rowDone = inRow.length > 0 && sel.size === inRow.length && inRow.every((p) => sel.has(p));
  useDecks.setState({ selected: inRow.length && !rowDone ? inRow : all });
}

/** An empty slot clicked: nothing selected, ⌘V fills that slot. */
export const anchorAt = (row: string, at: number) => useDecks.setState({ selected: [], anchor: { row, at } });

// ---------- the tile cursor (show-room D11: walk, cut, fire) ----------
//
// The cursor is the last tile clicked or arrowed onto (`cursor`), the one an agent
// reads as "this one". The arrows walk it: ←/→ along its row (filled slots only),
// ↑/↓ to the next row on screen, keeping the column. A row with no tiles holds the
// cursor's place in `anchor`, so ↑/↓ can pass through it.

/** Is the last press on the deck grid? Plain ⌫ cuts a tile only then. */
export const gridFocused = () => gridFocus;

/** Where the cursor stands: its tile's row and column, else the anchor's place. */
function cursorPlace(deck: Deck): { row: string; at: number } | null {
  const { cursor, anchor } = useDecks.getState();
  const hit = cursor && findSlot(deck, cursor.path);
  if (hit && cursor) return { row: hit.row, at: (deck.rows[hit.row] ?? []).findIndex((s) => s?.path === cursor.path) };
  return anchor ? { row: anchor.row, at: Math.max(0, anchor.at - 1) } : null;
}

export type CursorTile = { row: string; at: number; slot: NonNullable<Slot> | null };

/** The cursor's tile now (null: no cursor yet). */
export function cursorTile(): CursorTile | null {
  const deck = activeDeck(useDecks.getState().doc);
  const at = deck && cursorPlace(deck);
  return deck && at ? { ...at, slot: deck.rows[at.row]?.[at.at] ?? null } : null;
}

/** Put the cursor on a tile (or an empty row's place) and make it the selection. */
function placeCursor(row: string, at: number, slot: NonNullable<Slot> | null) {
  useDecks.setState({
    selected: slot ? [slot.path] : [],
    anchor: { row, at: at + 1 },
    cursor: slot ? { path: slot.path, row } : null,
  });
}

/** ←/→ (`step` −1/+1): the next filled tile along the cursor's row; null at its end. */
export function stepCursor(step: -1 | 1): CursorTile | null {
  const deck = activeDeck(useDecks.getState().doc);
  if (!deck) return null;
  const placed = cursorPlace(deck);
  const at = placed ?? firstTile(deck);
  if (!at) return null;
  const slots = deck.rows[at.row] ?? [];
  // No tile under the cursor yet (a fresh start, an empty row): the first one counts.
  const onTile = placed != null && slots[at.at] != null && useDecks.getState().cursor != null;
  for (let i = onTile ? at.at + step : at.at; i >= 0 && i < slots.length; i += step) {
    const slot = slots[i];
    if (slot) {
      placeCursor(at.row, i, slot);
      return { row: at.row, at: i, slot };
    }
  }
  return null;
}

/** ↑/↓ (`step` −1/+1): the row above / below, the cursor keeping its column (the
 *  nearest tile to it on that row, or the empty row itself). */
export function stepCursorRow(step: -1 | 1): CursorTile | null {
  const deck = activeDeck(useDecks.getState().doc);
  if (!deck) return null;
  const rows = rowOrder();
  const at = cursorPlace(deck);
  const i = at ? rows.indexOf(at.row) : -1;
  const row = rows[i < 0 ? (step > 0 ? 0 : rows.length - 1) : i + step];
  if (!row) return null;
  const t = nearestOnRow(deck, row, at?.at ?? 0);
  placeCursor(t.row, t.at, t.slot);
  return t;
}

/** Row `row`'s tile nearest column `col`, or the empty row itself at `col`. */
function nearestOnRow(deck: Deck, row: string, col: number): CursorTile {
  const slots = deck.rows[row] ?? [];
  let best = -1;
  slots.forEach((slot, k) => {
    if (slot && (best < 0 || Math.abs(k - col) < Math.abs(best - col))) best = k;
  });
  return best >= 0 ? { row, at: best, slot: slots[best]! } : { row, at: col, slot: null };
}

/** The aim moved to another layer (its row header, the stage, the FX stack's ⇄): the
 *  cursor goes to that layer's row, keeping its column, so ←/→, ⏎ and 1–9 act on the
 *  row the room highlights, never on one the operator has left. A multi-selection
 *  stays (it is for ⌘C/⌘X, not for playing). */
function cursorFollowsAim(layer: string | null) {
  const deck = layer && activeDeck(useDecks.getState().doc);
  if (!deck) return;
  const row = layerRow(layer);
  const at = cursorPlace(deck);
  if (!at || at.row === row || !rowOrder().includes(row)) return;
  const t = nearestOnRow(deck, row, at.at);
  useDecks.setState((s) => ({
    selected: s.selected.length > 1 ? s.selected : t.slot ? [t.slot.path] : [],
    anchor: { row, at: t.at + 1 },
    cursor: t.slot ? { path: t.slot.path, row } : null,
  }));
}

/** Slot N (1-based, filled tiles counted left to right) of a row: the 1–9 keys. */
export function nthTile(row: string, n: number): CursorTile | null {
  const deck = activeDeck(useDecks.getState().doc);
  const filled = (deck?.rows[row] ?? []).map((slot, at) => ({ row, at, slot })).filter((t) => t.slot != null);
  const t = filled[n - 1];
  if (!t) return null;
  placeCursor(row, t.at, t.slot);
  return t;
}

function firstTile(deck: Deck): { row: string; at: number } | null {
  for (const row of rowOrder()) {
    const at = (deck.rows[row] ?? []).findIndex(Boolean);
    if (at >= 0) return { row, at };
  }
  return null;
}

/** ⌫ on the grid: the cursor's tile off the deck (⌘Z restores it), the cursor moving on
 *  to the next tile of its row (or the one before, at its end). */
export async function cutCursorTile(): Promise<boolean> {
  const t = cursorTile();
  if (!t?.slot) return false;
  const deck = activeDeck(useDecks.getState().doc)!;
  const slots = deck.rows[t.row] ?? [];
  const later = slots.findIndex((s, k) => k > t.at && s != null);
  let next = later;
  for (let k = t.at - 1; next < 0 && k >= 0; k--) if (slots[k]) next = k;
  const after = next >= 0 ? slots[next]! : null;
  const ok = await removeSlot(t.slot.path);
  if (ok) placeCursor(t.row, after ? (activeDeck(useDecks.getState().doc)?.rows[t.row] ?? []).findIndex((s) => s?.path === after.path) : t.at, after);
  return ok;
}

/** Esc: true when there was a selection to drop. */
export function clearSlotSelection(): boolean {
  if (!useDecks.getState().selected.length) return false;
  useDecks.setState({ selected: [] });
  return true;
}

const clipsWord = (n: number) => (n === 1 ? '1 clip' : `${n} clips`);

function copySelected(cut: boolean) {
  const clips = deckClips(useDecks.getState().selected);
  if (!clips.length) return;
  clipboard = clips.map((c) => ({ row: c.row, slot: structuredClone(c.slot), cut }));
  if (cut) void removeSlots(clips.map((c) => c.slot.path));
  else toast(`Copied ${clipsWord(clips.length)} — ⌘V pastes into any deck`, 'info');
}

/** The clipboard as new slots for the active deck, and how many it holds already. */
function pastedSlots(rowOf: (row: string) => string) {
  const held = new Set(deckClips().map((c) => c.slot.path));
  const fresh: { row: string; slot: NonNullable<Slot> }[] = [];
  let skipped = 0;
  for (const c of clipboard) {
    const slot = structuredClone(c.slot);
    if (slot.generator != null) {
      if (!c.cut || held.has(slot.path)) slot.path = newGeneratorPath();
    } else if (held.has(slot.path)) {
      skipped++;
      continue;
    }
    held.add(slot.path);
    fresh.push({ row: rowOf(c.row), slot });
  }
  return { fresh, skipped };
}

async function paste() {
  if (!clipboard.length) return toast('Nothing copied — select clips and press ⌘C', 'info');
  const { doc, anchor } = useDecks.getState();
  const deck = activeDeck(doc);
  if (!deck) return;
  const valid = (row: string) => row === UNASSIGNED || rowRef(row) != null;
  const oneRow = new Set(clipboard.map((c) => c.row)).size === 1;
  const into = oneRow && anchor && valid(anchor.row) ? anchor : null;
  const { fresh, skipped } = pastedSlots((row) => into?.row ?? (valid(row) ? row : UNASSIGNED));
  const already = skipped
    ? ` ${skipped === 1 ? '1 clip is' : `${skipped} clips are`} in this deck already (a file plays from one slot per deck: cut with ⌘X to move it).`
    : '';
  if (!fresh.length) return toast(already.trim(), 'info');
  const ok = await editDecks((d) => {
    const k = activeDeck(d);
    if (!k) return;
    fresh.forEach((f, i) => putSlot(k.rows, f.row, f.slot, into ? into.at + i : undefined));
  });
  if (!ok) return;
  useDecks.setState({
    selected: fresh.map((f) => f.slot.path),
    anchor: into ? { row: into.row, at: into.at + fresh.length } : anchor,
  });
  toast(`Pasted ${clipsWord(fresh.length)} into ${deck.name}.${already}`, skipped ? 'warn' : 'ok');
}

/** ⌘-keys on the deck grid; true when it took the key (useShortcuts). */
export function deckShortcut(e: KeyboardEvent): boolean {
  if (!gridFocus || !useDecks.getState().doc) return false;
  const has = useDecks.getState().selected.length > 0;
  switch (e.key.toLowerCase()) {
    case 'a':
      selectAll();
      return true;
    case 'c':
      if (has) copySelected(false);
      return has;
    case 'x':
      if (has) copySelected(true);
      return has;
    case 'v':
      void paste();
      return true;
    case 'backspace':
    case 'delete':
      if (has) void removeSlots(useDecks.getState().selected);
      return has;
  }
  return false;
}

/** An OFF DECK tile the wall still plays, put back on `row`'s deck: a clip as a
 *  fresh slot, a generator under its old path (so the tile shows LIVE again)
 *  with the shader + dials the wall runs. Never touches either leg. */
export async function restoreToDeck(path: string, row: string): Promise<boolean> {
  if (!isGeneratorPath(path)) return addToDeck([{ path, region: null, kind: 'video', playable: true }], row);
  const live = findLayerOrStage(parseScene(useStore.getState().liveSceneJson), generatorLayerId(path));
  if (!live || typeof live.effect !== 'string') return false;
  const slot = { path, id: null, fp: null, generator: live.effect, params: structuredClone(live.params ?? {}) };
  return editDecks((d) => {
    const deck = activeDeck(d);
    if (deck) putSlot(deck.rows, row, slot);
  });
}

/** A group was renamed: the rows that light it (dormant ones too) follow. */
export function renameGroupRows(from: string, to: string) {
  return editDecks((d) => {
    for (const r of Object.values(d.layers ?? {})) if (r.select?.group === from) r.select = { ...r.select, group: to };
  });
}

/** A group was deleted: a dormant row on it has nothing to come back on, so its
 *  clips go to Unassigned. */
export function retireGroupRows(group: string) {
  const inScene = new Set(sceneLayers().map((b) => b.id));
  return editDecks((d) => {
    for (const [id, r] of Object.entries(d.layers ?? {})) {
      if (r.select?.group !== group || inScene.has(id)) continue;
      for (const deck of d.decks) {
        const clips = (deck.rows[layerRow(id)] ?? []).filter(Boolean);
        delete deck.rows[layerRow(id)];
        if (clips.length) deck.rows[UNASSIGNED] = [...(deck.rows[UNASSIGNED] ?? []), ...clips];
      }
      delete d.layers![id];
    }
  });
}

/** The clips on `id`'s row in every deck when it is a dormant row (in neither leg,
 *  kept by `doc.layers`), else null. */
export function dormantClips(id: string): number | null {
  const doc = useDecks.getState().doc;
  if (!doc?.layers?.[id] || sceneLayers().some((b) => b.id === id)) return null;
  return doc.decks.reduce((n, k) => n + (k.rows[layerRow(id)] ?? []).filter(Boolean).length, 0);
}

/** Delete a dormant row: the row and its clips leave every deck (the files stay in
 *  the media library). A layer still in a leg is left alone. */
export function forgetDormantRow(id: string) {
  const inScene = new Set(sceneLayers().map((b) => b.id));
  return editDecks((d) => {
    if (inScene.has(id)) return;
    for (const k of d.decks) delete k.rows[layerRow(id)];
    delete d.layers?.[id];
  });
}

// ---------- D3: Relink missing ----------

type RelinkReply = {
  missing: number;
  found: number;
  not_found: string[];
  /** Old `image.clip` string → new absolute path, for the design scene. */
  scene: Record<string, string>;
  decks: number;
  /** Folders the files were found in (indexed by the hub afterwards). */
  dirs: string[];
};

/** Find moved clips (render id → fingerprint → a size walk of the roots;
 *  `relink.rs`), rewrite decks in the shell, and the design scene
 *  here through sceneCommit. The wall's LIVE leg picks the new paths up
 *  on the next TAKE. */
export async function relinkMissing(): Promise<void> {
  await settleCommits();
  toast('Looking for missing clips…', 'info');
  let r: RelinkReply;
  try {
    r = await call<RelinkReply>('relink_missing', { scene: useStore.getState().sceneJson || null });
  } catch (e) {
    toast(`Relink failed: ${e}`, 'bad');
    return;
  }
  const remap = r.scene;
  if (Object.keys(remap).length) {
    commitSceneMutation((s) => {
      const walk = (v: any): void => {
        if (Array.isArray(v)) v.forEach(walk);
        else if (v && typeof v === 'object')
          for (const [k, x] of Object.entries(v)) {
            if (k === 'clip' && typeof x === 'string' && remap[x]) v[k] = remap[x];
            else walk(x);
          }
      };
      walk(s);
      return s;
    });
  }
  // Index where they turned up, so the slots get thumbnails + labels back.
  if (hubUp()) await Promise.all(r.dirs.map((d) => listFolder(d, true).catch(() => {})));
  await loadDecks();
  useDecks.setState((s) => ({ indexed: s.indexed + 1 }));
  if (!r.missing) toast('Nothing is missing', 'ok');
  else if (!r.not_found.length) toast(r.found === 1 ? 'Relinked the missing clip' : `Relinked all ${r.found} missing clips`, 'ok');
  else
    toast(
      `Relinked ${r.found} of ${r.missing} — not found: ${r.not_found.map((p) => p.split('/').pop()).join(', ')}`,
      r.found ? 'warn' : 'bad'
    );
}

// ---------- S6 implicit signals ----------

function signal(path: string, kind: 'deck_add' | 'played', seconds?: number) {
  if (!hubUp() || isGeneratorPath(path)) return;
  hubCall('POST', '/api/library/signal', { path, kind, ...(seconds != null ? { seconds } : {}) }).catch(() => {});
}

/** App-level: log `played` (seconds on the wall) whenever a clip leaves
 *  the LIVE leg. Reads the live scene the store already mirrors. */
export function usePlayedSignals() {
  useEffect(() => {
    const since = new Map<string, number>();
    const liveSet = playedPaths;
    let cur = liveSet(useStore.getState().liveSceneJson);
    const now = Date.now();
    cur.forEach((p) => since.set(p, now));
    return useStore.subscribe((s, prev) => {
      if (s.liveSceneJson === prev.liveSceneJson) return;
      const next = liveSet(s.liveSceneJson);
      const t = Date.now();
      // A project switch or an engine restart blanks / swaps the live scene:
      // nothing "left the wall" — restart the clocks without a signal.
      if (!s.liveSceneJson || !prev.liveSceneJson || s.project?.scene_path !== prev.project?.scene_path) {
        since.clear();
        next.forEach((p) => since.set(p, t));
        cur = next;
        return;
      }
      for (const p of cur) {
        if (!next.has(p)) {
          const start = since.get(p);
          if (start) signal(p, 'played', Math.round((t - start) / 100) / 10);
          since.delete(p);
        }
      }
      for (const p of next) if (!since.has(p)) since.set(p, t);
      cur = next;
    });
  }, []);
}

