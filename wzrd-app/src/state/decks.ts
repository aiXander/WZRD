// Clip decks (studio plan D1, contract L6) — Resolume's stacks of clips,
// per show, in `<project>/decks.json` (replaces the gig's clipgrid.json).
//
// - Rows = targets: the show's groups (`group:<id>`), its regions, then
//   `_unassigned`; columns = slots (a `null` is an empty slot). One deck is
//   shown at a time; switching decks never changes what plays (S19).
// - Slots reference library files in place by absolute path (+ render id
//   + fingerprint, which Relink matches on). Nothing is copied.
// - Click a slot = bind it on DESIGN (`clips.ts::bindClip`, through
//   sceneCommit); T takes it live as always.
// - Only the app writes it: whole-doc writes with a compare-and-swap on the
//   file's mtime — a "changed" reply means another seat (webview, browser
//   seat) wrote in between: re-read, re-apply, retry once. While a deck grid
//   is mounted the file is re-read every 2 s.
// - Implicit signals (S6) go to the hub: `deck_add` on add, `played` with
//   seconds on the wall when a clip leaves LIVE.
// - A slot may carry the clip's own `settings` (fit, speed, trim…; written
//   into the layer when it plays — `clips.ts`) and the `source` video its HAP
//   is made from. Files dropped on a deck (`importFiles`) get `DROP_DEFAULTS`.
// - A slot may instead hold a generator: a shader that makes its own picture,
//   `generator` naming the effect and `params` its dials. Same click rules as a
//   clip (`clips.ts::bindGenerator`). Its `path` is an identity, not a file
//   (`generator:<id>`), so moving and removing work as for clips; there is no
//   file to index, score or relink. While one plays, its layer's params mirror
//   back here, so the slot keeps how it was last set.

import { useEffect } from 'react';
import { create } from 'zustand';
import { call } from '../api/transport';
import { hubCall, listFolder, type LibraryItem } from '../api/hub';
import { ensureHub, hubUp, refreshJobs } from './hub';
import {
  applyClipSettings,
  clipsByTarget,
  generatorLayerId,
  generatorPath,
  isGeneratorLayer,
  isGeneratorPath,
  stopClip,
  type ClipSettings,
} from './clips';
import { parseScene, targetExists } from './scene';
import { commitSceneMutation, settleCommits } from './sceneCommit';
import { useStore } from './store';

export const UNASSIGNED = '_unassigned';

export type Slot = {
  path: string;
  id: string | null;
  fp: string | null;
  settings?: ClipSettings;
  source?: string;
  /** Set on a generator slot: the effect it runs… */
  generator?: string;
  /** …and that effect's dials (a value or a driver), as last set. */
  params?: Record<string, unknown>;
} | null;
export type Deck = { name: string; rows: Record<string, Slot[]> };
export type DecksDoc = { schema: 1; active: string; decks: Deck[] };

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
  /** Where a Finder drag hovers: a row (and slot), or the grid off any row. */
  fileOver: { row: string | null; at: number | null } | null;
};

export const useDecks = create<DecksState>(() => ({
  project: null,
  doc: null,
  mtime: null,
  missing: new Set(),
  error: null,
  indexed: 0,
  fileOver: null,
}));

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
      if (r.missing.length !== cur.missing.size || r.missing.some((p) => !cur.missing.has(p))) {
        useDecks.setState({ missing: new Set(r.missing) });
      }
    } else {
      useDecks.setState({ project, doc: r.doc, mtime: r.mtime_ms, missing: new Set(r.missing), error: null });
    }
    void fillLanded();
  } catch (e) {
    useDecks.setState({ error: String(e) });
  }
}

/** Apply `op` to the doc and write it (CAS on mtime; one retry on a
 *  concurrent write). Optimistic: the grid shows the result at once. */
async function editDecks(op: (d: DecksDoc) => DecksDoc | void): Promise<boolean> {
  for (let attempt = 0; attempt < 2; attempt++) {
    const { doc, mtime } = useDecks.getState();
    if (!doc) return false;
    const next = structuredClone(doc);
    const r = op(next);
    const out = r ?? next;
    useDecks.setState({ doc: out });
    try {
      const w = await call<{ mtime_ms: number; missing: string[] }>('decks_write', {
        doc: out,
        baseMtimeMs: mtime,
      });
      useDecks.setState({ mtime: w.mtime_ms, missing: new Set(w.missing) });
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

/** Load each show's decks when it opens (App). */
export function useDecksLoader() {
  useEffect(() => {
    loadDecks();
    return useStore.subscribe((s, prev) => {
      if (s.project?.scene_path !== prev.project?.scene_path) {
        useDecks.setState({ project: null, doc: null, mtime: null, missing: new Set() });
        loadDecks();
      } else if (s.sceneJson !== prev.sceneJson) {
        mirrorGenerators(s.sceneJson);
      }
    });
  }, []);
}

let mounted = 0;
let timer = 0;
/** Re-read decks.json every 2 s while a deck grid is on screen (another
 *  seat's edit shows up without a reload). */
export function useDecksLivePoll() {
  useEffect(() => {
    if (mounted++ === 0) {
      loadDecks();
      timer = window.setInterval(() => !document.hidden && loadDecks(), 2000);
    }
    return () => {
      if (--mounted === 0) window.clearInterval(timer);
    };
  }, []);
}

export function activeDeck(doc: DecksDoc | null): Deck | null {
  return doc?.decks.find((d) => d.name === doc.active) ?? doc?.decks[0] ?? null;
}

// ---------- generators ----------

let mirrorTimer = 0;
/** A playing generator's dials, or an agent's edit of them, follow into its
 *  slot; the write trails a drag. */
function mirrorGenerators(sceneJson: string) {
  const playing = (parseScene(sceneJson)?.layers ?? []).filter((b) => isGeneratorLayer(b.id));
  if (!playing.length) return;
  window.clearTimeout(mirrorTimer);
  mirrorTimer = window.setTimeout(() => {
    const behind = (slot: NonNullable<Slot>) => {
      const b = playing.find((x) => x.id === generatorLayerId(slot.path));
      if (!b) return null;
      const same = slot.generator === b.effect && JSON.stringify(slot.params ?? {}) === JSON.stringify(b.params ?? {});
      return same ? null : b;
    };
    const slots = (d: DecksDoc) => d.decks.flatMap((deck) => Object.values(deck.rows).flat()).filter((s) => s?.generator != null) as NonNullable<Slot>[];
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

/** A new generator slot for `effect` on `row`, at the effect's defaults. */
export function addGenerator(effect: string, row: string, at?: number) {
  return editDecks((d) => {
    const deck = activeDeck(d);
    if (deck) putSlot(deck.rows, row, { path: generatorPath(crypto.randomUUID().slice(0, 8)), id: null, fp: null, generator: effect, params: {} }, at);
  });
}

/** Another slot with the same shader and dials: two looks of one generator. */
export function duplicateGenerator(path: string) {
  return editDecks((d) => {
    const deck = activeDeck(d);
    const hit = deck && findSlot(deck, path);
    if (!deck || !hit) return;
    const { generator, params } = hit.slot;
    putSlot(deck.rows, hit.row, { path: generatorPath(crypto.randomUUID().slice(0, 8)), id: null, fp: null, generator, params: structuredClone(params ?? {}) });
  });
}

/** An effect was renamed: slots that aren't playing follow too. */
export function renameGenerators(from: string, to: string) {
  return editDecks((d) => {
    for (const deck of d.decks) for (const s of Object.values(deck.rows).flat()) if (s?.generator === from) s.generator = to;
  });
}

// ---------- deck tabs ----------

export const setActive = (name: string) =>
  editDecks((d) => {
    d.active = name;
  });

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
  });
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

/** The row a render goes in: the region or group it was made for, if this
 *  show's pack has it. */
export function rowFor(target: string | null | undefined): string {
  return target && targetExists(useStore.getState().pack, target) ? target : UNASSIGNED;
}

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

/** How footage that wasn't rendered for its row plays: filling the target's
 *  rectangle, from its in point when triggered. */
export const DROP_DEFAULTS: ClipSettings = { fit: 'fill', placement: 'bounds', rate: 1, restart: true };

/** One entry of the hub's `/api/clips/import` reply. */
type ImportEntry = {
  source: string;
  clip: string | null;
  action: 'ready' | 'convert' | 'skip';
  reason: string | null;
  job?: string | null;
  item: Pick<LibraryItem, 'region' | 'wzrd'> | null;
};

/** A clip made for this very target keeps the render's frame, which lines up
 *  with the wall; anything else fills the target. */
const defaultsFor = (madeFor: string | null | undefined, row: string): ClipSettings | undefined =>
  madeFor && madeFor === row ? undefined : DROP_DEFAULTS;

/** Video files dropped on a deck → clips in the active deck: `row` (from slot
 *  `at` on), else each file's own region. The hub converts what isn't playable
 *  (HAP beside the source; a batch queues) and the slot points at the file that
 *  job writes, showing "converting" until it lands. A clip already in this deck
 *  moves to `row` — a file sits in a deck once. */
export async function importFiles(paths: string[], row?: string, at?: number): Promise<boolean> {
  if (!hubUp()) await ensureHub();
  if (!hubUp()) {
    toast('Importing clips needs the content hub — it is not running', 'bad');
    return false;
  }
  toast(paths.length === 1 ? 'Importing clip…' : `Importing ${paths.length} items…`, 'info');
  let entries: ImportEntry[];
  try {
    entries = (await hubCall<{ clips: ImportEntry[] }>('POST', '/api/clips/import', { paths })).clips;
  } catch (e) {
    toast(`Import failed: ${e}`, 'bad');
    return false;
  }
  const good = entries.filter((e) => e.action !== 'skip' && e.clip);
  const skipped = entries.filter((e) => e.action === 'skip');
  if (!good.length) {
    const why = skipped[0]?.reason ?? 'nothing to import';
    toast(skipped.length === 1 ? `${name(skipped[0].source)}: ${why}` : `Nothing imported — ${why}`, 'warn');
    return false;
  }
  let slots: Slot[];
  try {
    slots = await call<Slot[]>('deck_slots', { paths: good.map((e) => e.clip) });
  } catch (e) {
    toast(`Add to deck failed: ${e}`, 'bad');
    return false;
  }
  let moved = 0;
  const ok = await editDecks((d) => {
    moved = 0; // a retry after a concurrent write runs this again
    const deck = activeDeck(d);
    if (!deck) return;
    slots.forEach((s, i) => {
      if (!s) return;
      const e = good[i];
      const r = row ?? rowFor(e.item?.region);
      const existing = takeSlot(deck, s.path);
      if (existing) moved++;
      const slot = existing ?? {
        ...s,
        ...(e.source !== e.clip ? { source: e.source } : {}),
        ...(defaultsFor(e.item?.region, r) ? { settings: { ...defaultsFor(e.item?.region, r) } } : {}),
      };
      putSlot(deck.rows, r, slot, at != null ? at + i : undefined);
    });
    trimRows(deck);
  });
  if (!ok) return false;
  refreshJobs(); // the slots read "converting" from the job feed: don't wait for its next poll
  for (const e of good) signal(e.clip!, 'deck_add');
  const converting = good.filter((e) => e.action === 'convert').length;
  const parts = [
    converting ? `Converting ${converting} to HAP` : `Added ${good.length} clip${good.length === 1 ? '' : 's'}`,
    moved ? `${moved} already in this deck, moved` : null,
    skipped.length ? `skipped ${skipped.map((e) => name(e.source)).join(', ')}` : null,
  ];
  toast(parts.filter(Boolean).join(' · '), skipped.length ? 'warn' : 'info');
  return true;
}

const name = (p: string) => p.split('/').pop() ?? p;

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
 *  file's own region. A non-HAP video can't play: it goes through the same
 *  import as a Finder drop. Resolves false when nothing was added. */
export async function addToDeck(
  items: Pick<LibraryItem, 'path' | 'region' | 'kind' | 'playable'>[],
  row?: string,
  at?: number
): Promise<boolean> {
  if (!items.length) return false;
  if (items.some((i) => i.kind === 'video' && !i.playable)) return importFiles(items.map((i) => i.path), row, at);
  let slots: Slot[];
  try {
    slots = await call<Slot[]>('deck_slots', { paths: items.map((i) => i.path) });
  } catch (e) {
    toast(`Add to deck failed: ${e}`, 'bad');
    return false;
  }
  const ok = await editDecks((d) => {
    const deck = activeDeck(d);
    if (!deck) return;
    slots.forEach((s, i) => {
      const r = row ?? rowFor(items[i].region);
      const already = Object.values(deck.rows).some((ss) => ss.some((x) => x?.path === s?.path));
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
  const bare = new Set<string>();
  for (const d of doc.decks) {
    for (const s of Object.values(d.rows).flat()) if (s && !s.generator && !s.fp && !missing.has(s.path)) bare.add(s.path);
  }
  if (!bare.size) return;
  filling = true;
  try {
    const fresh = await call<Slot[]>('deck_slots', { paths: [...bare] });
    const byPath = new Map(fresh.filter(Boolean).map((s) => [s!.path, s!]));
    await editDecks((d) => {
      for (const deck of d.decks) {
        for (const slot of Object.values(deck.rows).flat()) {
          const f = slot && byPath.get(slot.path);
          if (slot && f) {
            slot.id = f.id;
            slot.fp = f.fp;
          }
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
  useDecks.setState({ doc: next });
  if (hit.row !== UNASSIGNED) applyClipSettings(path, hit.row, hit.slot.settings);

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

/** Drag a slot to another row / position in the same deck. */
export function moveSlot(path: string, row: string, at?: number) {
  return editDecks((d) => {
    const deck = activeDeck(d);
    if (!deck) return;
    const slot = takeSlot(deck, path);
    if (!slot) return;
    trimRows(deck);
    putSlot(deck.rows, row, slot, at);
  });
}

/** Off the deck means off DESIGN too: a clip still playing here would have no
 *  tile left to stop it from. The wall follows at TAKE, like any stop. */
export function removeSlot(path: string) {
  const held = activeDeck(useDecks.getState().doc)?.rows ?? {};
  for (const [row, slots] of Object.entries(held)) {
    if (slots.some((s) => s?.path === path)) stopClip(row, path);
  }
  return editDecks((d) => {
    const deck = activeDeck(d);
    if (!deck) return;
    for (const r of Object.keys(deck.rows)) {
      deck.rows[r] = deck.rows[r].map((s) => (s?.path === path ? null : s));
      while (deck.rows[r].length && deck.rows[r][deck.rows[r].length - 1] == null) deck.rows[r].pop();
    }
  });
}

/** A group was renamed: its row follows, in every deck. */
export function renameDeckRow(from: string, to: string) {
  return editDecks((d) => {
    for (const deck of d.decks) {
      if (!deck.rows[from]) continue;
      deck.rows[to] = [...(deck.rows[to] ?? []), ...deck.rows[from]];
      delete deck.rows[from];
    }
  });
}

/** A group was deleted: its clips stay in the deck, under Unassigned. */
export function retireDeckRow(row: string) {
  return editDecks((d) => {
    for (const deck of d.decks) {
      const clips = (deck.rows[row] ?? []).filter(Boolean);
      delete deck.rows[row];
      if (clips.length) deck.rows[UNASSIGNED] = [...(deck.rows[UNASSIGNED] ?? []), ...clips];
    }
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
  looks: number;
  /** Folders the files were found in (indexed by the hub afterwards). */
  dirs: string[];
};

/** Find moved clips (render id → fingerprint → a size walk of the roots;
 *  `relink.rs`), rewrite decks + looks in the shell, and the design scene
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

/** Absolute form of a layer's `image.clip` (C5 paths may still be
 *  relative to the scene dir in older scenes). */
export function absClip(clip: string): string {
  if (clip.startsWith('/') || isGeneratorPath(clip)) return clip;
  const dir = useStore.getState().project?.dir ?? '';
  return `${dir.replace(/\/+$/, '')}/${clip}`;
}

/** App-level: log `played` (seconds on the wall) whenever a clip leaves
 *  the LIVE leg. Reads the live scene the store already mirrors. */
export function usePlayedSignals() {
  useEffect(() => {
    const since = new Map<string, number>();
    const liveSet = (json: string) =>
      new Set(Object.values(clipsByTarget(json)).flat().map(absClip));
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

