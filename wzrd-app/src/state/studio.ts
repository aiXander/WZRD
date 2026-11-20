// Studio room state (studio plan A2): the open folder, its listing, the
// grid selection + keyboard focus, what plays in the monitor, and the
// mirror of the hub's Studio selection (L5 — style tray, items, target).
//
// - The **target folder** (where new renders land) is a fixed folder the
//   operator picks ("Renders land in" card, `chooseTarget`); browsing other
//   folders never changes it (changed 2026-10-24 — it used to follow the open
//   folder, S1). It's the hub selection's `target`; no target = `inbox/`.
// - The listing polls every 2 s while Studio is mounted (A1), through the
//   hub (which also indexes what's new — S3) or, hub down, the read-only
//   library.db reader. Labels are optimistic: the tile changes on the key
//   press, the hub write follows, and a failure reverts with a toast.
// - The selection mirror is written on every change (debounced 300 ms) so
//   an agent's `studio_selection()` sees what Xander sees.

import { create } from 'zustand';
import {
  addRoot,
  deleteScored,
  libraryRoots,
  getSelection,
  labelRenders,
  listFolder,
  moveFiles,
  putSelection,
  type FolderListing,
  type LabelPatch,
  type LibraryItem,
  type Root,
  type Selection,
} from '../api/hub';
import { TRASH_MINUTES, softDelete, undoToast } from '../ui/media/trash';
import { hubUp, showName, useHub } from './hub';
import { useStore } from './store';

const LAST_DIR_KEY = 'wzrd.studio.dir';
const HIDDEN_KEY = 'wzrd.studio.hidden';

/** What a file is to a deck: a clip the engine plays (HAP / DXV), a raw video that
 *  needs encoding first (mp4, ProRes…), or a still. The grid's type filter hides by it. */
export type MediaType = 'clip' | 'raw' | 'image';
export const MEDIA_TYPES: MediaType[] = ['clip', 'raw', 'image'];
export const mediaType = (i: Pick<LibraryItem, 'kind' | 'playable'>): MediaType =>
  i.kind === 'image' ? 'image' : i.playable ? 'clip' : 'raw';

function storedHidden(): MediaType[] {
  try {
    const v = JSON.parse(localStorage.getItem(HIDDEN_KEY) ?? '[]');
    return Array.isArray(v) ? MEDIA_TYPES.filter((t) => v.includes(t)) : [];
  } catch {
    return [];
  }
}

export type ScoreRange = readonly [number, number];
export const FULL_SCORES: ScoreRange = [0, 9];
export const isFullRange = (r: ScoreRange) => r[0] <= FULL_SCORES[0] && r[1] >= FULL_SCORES[1];

type StudioState = {
  dir: string | null;
  listing: FolderListing | null;
  listError: string | null;
  /** Selected item paths, in click order (the last one is the anchor). */
  selected: string[];
  /** Keyboard cursor (an item path). */
  focus: string | null;
  /** Score range filter [min, max] over 0–9. The full range shows
   *  everything incl. unrated files; any narrower range shows only rated
   *  files inside it. */
  scoreRange: ScoreRange;
  /** Media types the grid hides (the header's CLIP / RAW / IMG chips; remembered per machine). */
  hidden: MediaType[];
  /** The "send to a deck" dialog is open (components/studio/DeckSend.tsx). */
  deckSend: boolean;
  /** The "Delete from disk" dialog is open on these paths (⇧⌫, or the send dialog's button). */
  diskDelete: string[] | null;
  /** What the monitor shows. */
  monitor: string | null;
  /** The hub's Studio selection (L5). */
  selection: Selection;
  /** Library roots (the home + folders indexed in place) — the tree's tops. */
  roots: Root[];
  /** Folder tree: expanded dirs → their subfolders (loaded lazily). */
  expanded: Record<string, { name: string; path: string }[]>;
  /** Multi-delete armed: how many items a second ⌫ would delete (0 = not). */
  deleteArmed: number;
  /** The full-screen viewer (ui/media/Lightbox) is open on this path. */
  lightbox: string | null;
  setFocus: (p: string | null) => void;
  setScoreRange: (r: ScoreRange) => void;
  setMonitor: (p: string | null) => void;
};

export const useStudio = create<StudioState>((set) => ({
  dir: null,
  listing: null,
  listError: null,
  selected: [],
  focus: null,
  scoreRange: FULL_SCORES,
  hidden: storedHidden(),
  deckSend: false,
  diskDelete: null,
  monitor: null,
  selection: { styles: [], items: [], target: null, project: null },
  roots: [],
  expanded: {},
  deleteArmed: 0,
  lightbox: null,
  setFocus: (focus) => set({ focus }),
  setScoreRange: (scoreRange) => set({ scoreRange }),
  setMonitor: (monitor) => set({ monitor }),
}));

const toast = (text: string, tone: 'info' | 'warn' | 'bad' | 'ok' = 'info') =>
  useStore.getState().toast(text, tone);

/** The items the grid shows, in order (the type and score range filters applied). */
export function visibleItems(s: Pick<StudioState, 'listing' | 'scoreRange' | 'hidden'> = useStudio.getState()): LibraryItem[] {
  let items = s.listing?.items ?? [];
  if (s.hidden.length) items = items.filter((i) => !s.hidden.includes(mediaType(i)));
  if (isFullRange(s.scoreRange)) return items;
  const [lo, hi] = s.scoreRange;
  return items.filter((i) => i.score != null && i.score >= lo && i.score <= hi);
}

/** Show / hide one media type. What it hides leaves the selection: keys and the deck
 *  dialog act on what is on screen. */
export function toggleType(t: MediaType) {
  const s = useStudio.getState();
  const hidden = s.hidden.includes(t) ? s.hidden.filter((x) => x !== t) : [...s.hidden, t];
  try {
    localStorage.setItem(HIDDEN_KEY, JSON.stringify(hidden));
  } catch {
    /* ignore */
  }
  const shown = new Set(visibleItems({ ...s, hidden }).map((i) => i.path));
  const selected = s.selected.filter((p) => shown.has(p));
  useStudio.setState({ hidden, selected, focus: s.focus && shown.has(s.focus) ? s.focus : null });
  if (selected.length !== s.selected.length) writeSelection({ items: selected });
}

/** "3–7", "≤ 4" (min 0), "5" (one score), "all". */
export function scoreRangeLabel(r: ScoreRange): string {
  if (isFullRange(r)) return 'all';
  if (r[0] === r[1]) return `${r[0]}`;
  return r[0] <= FULL_SCORES[0] ? `≤ ${r[1]}` : `${r[0]}–${r[1]}`;
}

export function itemByPath(path: string | null): LibraryItem | undefined {
  if (!path) return undefined;
  return useStudio.getState().listing?.items.find((i) => i.path === path);
}

// ---------- folder ----------

let listSeq = 0;
let pendingTimer: ReturnType<typeof setTimeout> | undefined;
const PENDING_RELIST_MS = 400;

export async function refreshListing() {
  const dir = useStudio.getState().dir;
  if (!dir) return;
  const seq = ++listSeq;
  try {
    const listing = await listFolder(dir, hubUp());
    if (seq !== listSeq || useStudio.getState().dir !== dir) return;
    useStudio.setState((s) => mergeListing(s, listing));
    landWanted();
    loadSelection();
    // Files still being indexed: re-list soon (one at a time), so tiles land
    // as the hub indexes them instead of on the 2 s poll.
    if (listing.pending.length && !pendingTimer) {
      pendingTimer = setTimeout(() => {
        pendingTimer = undefined;
        if (useStudio.getState().dir === dir) refreshListing();
      }, PENDING_RELIST_MS);
    }
  } catch (e) {
    if (seq === listSeq) useStudio.setState({ listError: String(e) });
  }
}

/** Keep optimistic labels the hub hasn't echoed yet (pending writes). The
 *  2 s poll mostly brings back what's already on screen: every item, array
 *  and the listing itself keep their old object when unchanged, so the
 *  memoised tiles (and everything else subscribed) skip the re-render. */
function mergeListing(s: StudioState, listing: FolderListing): Partial<StudioState> {
  const prev = s.listing && s.listing.dir === listing.dir ? s.listing : null;
  const old = new Map((prev?.items ?? []).map((i) => [i.path, i]));
  const items = listing.items.map((it) => {
    const p = pendingLabels.get(it.render_id);
    const next = p ? { ...it, ...p } : it;
    const was = old.get(next.path);
    return was && sameJson(was, next) ? was : next;
  });
  const paths = new Set(items.map((i) => i.path));
  const keptItems = prev && sameRefs(prev.items, items) ? prev.items : items;
  const same =
    prev &&
    keptItems === prev.items &&
    prev.root === listing.root &&
    sameJson(prev.dirs, listing.dirs) &&
    sameJson(prev.pending, listing.pending);
  const selected = s.selected.filter((p) => paths.has(p));
  return {
    listing: same ? prev : { ...listing, items: keptItems },
    listError: null,
    selected: selected.length === s.selected.length ? s.selected : selected,
    focus: s.focus && paths.has(s.focus) ? s.focus : items[0]?.path ?? null,
  };
}

const sameJson = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const sameRefs = <T>(a: T[], b: T[]) => a.length === b.length && a.every((x, i) => x === b[i]);

export async function openDir(dir: string) {
  const prev = useStudio.getState().dir;
  if (prev !== dir) {
    clearTimeout(pendingTimer);
    pendingTimer = undefined;
    useStudio.setState({ dir, listing: null, selected: [], focus: null, listError: null });
    try {
      localStorage.setItem(LAST_DIR_KEY, dir);
    } catch {
      /* ignore */
    }
  }
  await refreshListing();
}

/** A file the search asked to show; its listing may not carry it yet. */
let wanted: { dir: string; path: string } | null = null;

/** Open the folder a file sits in, with that file selected and on the monitor.
 *  In a folder never opened it's still being indexed: `wanted` waits for the
 *  re-list that brings its tile (browsing elsewhere drops it). */
export async function openFile(path: string) {
  const dir = path.slice(0, path.lastIndexOf('/'));
  wanted = { dir, path };
  await openDir(dir);
}

function landWanted() {
  if (!wanted) return;
  const s = useStudio.getState();
  if (s.dir !== wanted.dir) {
    wanted = null;
    return;
  }
  const { path } = wanted;
  if (!s.listing?.items.some((i) => i.path === path)) return;
  wanted = null;
  // A filter hiding the file would make the search look wrong.
  const hidden = !visibleItems(s).some((i) => i.path === path);
  useStudio.setState({ focus: path, selected: [path], ...(hidden ? { scoreRange: FULL_SCORES, hidden: [] } : {}) });
  writeSelection({ items: [path] });
  showInMonitor(path, 0);
}

export function lastDir(): string | null {
  try {
    return localStorage.getItem(LAST_DIR_KEY);
  } catch {
    return null;
  }
}

export async function loadRoots() {
  try {
    useStudio.setState({ roots: await libraryRoots() });
  } catch (e) {
    console.warn('roots', e);
  }
}

const trimSlash = (p: string) => p.replace(/\/+$/, '') || '/';

/** The library root `dir` sits in (the deepest one, roots can nest). */
export function rootOf(dir: string, roots: Root[]): Root | undefined {
  const d = trimSlash(dir);
  return roots
    .filter((r) => d === trimSlash(r.path) || d.startsWith(trimSlash(r.path) + '/'))
    .sort((a, b) => b.path.length - a.path.length)[0];
}

/** Expand the tree down to `dir` (its root and every folder above it), so
 *  the open folder is visible and highlighted; never collapses anything. */
export async function revealInTree(dir: string) {
  const root = rootOf(dir, useStudio.getState().roots);
  if (!root) return;
  const d = trimSlash(dir);
  let p = trimSlash(root.path);
  const chain: string[] = [];
  for (const seg of d.slice(p.length).split('/').filter(Boolean)) {
    chain.push(p);
    p = `${p}/${seg}`;
  }
  for (const a of chain) {
    if (useStudio.getState().expanded[a]) continue;
    try {
      const l = await listFolder(a, false); // subfolders only — no indexing
      useStudio.setState((s) => ({ expanded: { ...s.expanded, [a]: l.dirs } }));
    } catch (e) {
      console.warn('reveal', a, e);
      return;
    }
  }
}

/** Re-read the tree from disk (the Library header's ↻): the roots, every
 *  expanded folder's subfolders (a folder gone from disk collapses) and the
 *  open folder's listing. The tree is otherwise loaded once per expand. */
export async function refreshTree() {
  await loadRoots();
  const dirs = Object.keys(useStudio.getState().expanded);
  const fresh = await Promise.all(
    dirs.map((d) =>
      listFolder(d, false) // subfolders only — no indexing
        .then((l) => [d, l.dirs] as const)
        .catch(() => null),
    ),
  );
  useStudio.setState({ expanded: Object.fromEntries(fresh.filter((e) => e !== null)) });
  await refreshListing();
}

export async function toggleTree(path: string) {
  const ex = useStudio.getState().expanded;
  if (ex[path]) {
    const { [path]: _, ...rest } = ex;
    useStudio.setState({ expanded: rest });
    return;
  }
  try {
    const l = await listFolder(path, false); // subfolders only — no indexing
    useStudio.setState((s) => ({ expanded: { ...s.expanded, [path]: l.dirs } }));
  } catch (e) {
    toast(`Can't open ${path}: ${e}`, 'bad');
  }
}

// ---------- grid selection ----------

export function clickItem(path: string, mods: { shift?: boolean; meta?: boolean }) {
  const s = useStudio.getState();
  let selected: string[];
  if (mods.meta) {
    selected = s.selected.includes(path) ? s.selected.filter((p) => p !== path) : [...s.selected, path];
  } else if (mods.shift && s.focus) {
    const vis = visibleItems(s).map((i) => i.path);
    const a = vis.indexOf(s.focus);
    const b = vis.indexOf(path);
    selected = a < 0 || b < 0 ? [path] : vis.slice(Math.min(a, b), Math.max(a, b) + 1);
  } else {
    selected = [path];
  }
  useStudio.setState({ selected, focus: path });
  writeSelection({ items: selected });
  showInMonitor(path, 0);
}

/** Replace the selection (⌘A, the drag box), in grid order; the cursor goes to `focus`,
 *  else stays when still selected, else to the last one. */
export function selectPaths(paths: string[], focus?: string | null) {
  const s = useStudio.getState();
  const want = new Set(paths);
  const selected = visibleItems(s).map((i) => i.path).filter((p) => want.has(p));
  const at = focus && want.has(focus) ? focus : s.focus && want.has(s.focus) ? s.focus : selected[selected.length - 1] ?? s.focus;
  useStudio.setState({ selected, focus: at });
  writeSelection({ items: selected });
}

/** ⌘A: everything the grid shows (the filters applied). */
export const selectAllVisible = () => selectPaths(visibleItems().map((i) => i.path));

let monitorTimer: ReturnType<typeof setTimeout> | undefined;

/** Focusing a tile shows it in the monitor (images and videos). Keyboard
 *  moves settle for a beat first, so holding an arrow doesn't open a clip
 *  decode stream per tile it passes. */
function showInMonitor(path: string, delayMs: number) {
  clearTimeout(monitorTimer);
  const apply = () => {
    const it = itemByPath(path);
    if (it && (it.kind === 'image' || it.kind === 'video') && useStudio.getState().focus === path) {
      useStudio.getState().setMonitor(path);
    }
  };
  if (delayMs <= 0) apply();
  else monitorTimer = setTimeout(apply, delayMs);
}

/** Arrow keys: move the cursor by `delta` items (± columns for up/down). */
export function moveFocus(delta: number, extend = false) {
  const s = useStudio.getState();
  const vis = visibleItems(s).map((i) => i.path);
  if (!vis.length) return;
  const at = s.focus ? vis.indexOf(s.focus) : -1;
  const next = vis[Math.max(0, Math.min(vis.length - 1, (at < 0 ? 0 : at) + delta))];
  if (extend) clickItem(next, { shift: true });
  else {
    useStudio.setState({ focus: next, selected: [next] });
    writeSelection({ items: [next] });
  }
  showInMonitor(next, 120);
}

/** What a key acts on: the selection, else the focused item. */
export function targets(): LibraryItem[] {
  const s = useStudio.getState();
  const paths = s.selected.length ? s.selected : s.focus ? [s.focus] : [];
  const byPath = new Map((s.listing?.items ?? []).map((i) => [i.path, i]));
  return paths.map((p) => byPath.get(p)).filter((i): i is LibraryItem => !!i);
}

// ---------- labels (S5) ----------

/** render id → label fields written but not yet seen in a listing. */
const pendingLabels = new Map<string, Partial<LibraryItem>>();

function patchItems(ids: Set<string>, patch: Partial<LibraryItem>) {
  useStudio.setState((s) =>
    s.listing
      ? {
          listing: {
            ...s.listing,
            items: s.listing.items.map((i) => (ids.has(i.render_id) ? { ...i, ...patch } : i)),
          },
        }
      : {}
  );
}

async function label(items: LibraryItem[], patch: LabelPatch, optimistic: Partial<LibraryItem>) {
  if (!items.length) return;
  if (!hubUp()) {
    toast('Labels need the content hub — start it from the Hub lamp', 'warn');
    return;
  }
  const ids = new Set(items.map((i) => i.render_id));
  const before = new Map(items.map((i) => [i.render_id, i]));
  ids.forEach((id) => pendingLabels.set(id, { ...pendingLabels.get(id), ...optimistic }));
  patchItems(ids, optimistic);
  try {
    await labelRenders({ ids: [...ids] }, patch);
  } catch (e) {
    toast(`Label failed: ${e}`, 'bad');
    useStudio.setState((s) =>
      s.listing
        ? { listing: { ...s.listing, items: s.listing.items.map((i) => before.get(i.render_id) ?? i) } }
        : {}
    );
  } finally {
    ids.forEach((id) => pendingLabels.delete(id));
    refreshListing();
  }
}

export const setScore = (items: LibraryItem[], score: number | null) => label(items, { score }, { score });

export function addTags(items: LibraryItem[], tags: string[]) {
  const clean = [...new Set(tags.map((t) => t.trim()).filter(Boolean))];
  if (!clean.length) return;
  // Optimistic per item: union of its tags and the new ones (same for all
  // when one item; for many, the hub's add_tags is the truth).
  const merged = [...new Set([...(items[0]?.tags ?? []), ...clean])];
  return label(items, { add_tags: clean }, items.length === 1 ? { tags: merged } : {});
}

export function removeTag(item: LibraryItem, tag: string) {
  return label([item], { remove_tags: [tag] }, { tags: item.tags.filter((t) => t !== tag) });
}

export const setNotes = (items: LibraryItem[], notes: string) =>
  label(items, { notes: notes.trim() || null }, { notes: notes.trim() || null });

// ---------- move / delete (hub only; delete never refused — S7) ----------
// Deletes are soft (show-setup G6): the hub moves the files to a trash for
// 30 min; the toast carries Undo, the grid header's Trash button lists them.

export async function moveTo(items: LibraryItem[], dest: string) {
  if (!items.length) return;
  try {
    const r = await moveFiles(
      items.map((i) => i.path),
      dest
    );
    toast(`Moved ${r.moved.length} file${r.moved.length === 1 ? '' : 's'} → ${short(dest)}`, 'ok');
  } catch (e) {
    toast(`Move failed: ${e}`, 'bad');
  }
  await refreshListing();
}

/** Trash files from Studio (⌫, Delete from disk…). `siblings: false` trashes
 *  exactly `paths` (the dialog lists what it frees); by default a render's
 *  mp4 + .mov go together. Resolves true on success. */
export async function deleteMedia(items: { path: string }[], { siblings = true } = {}) {
  if (!items.length) return false;
  const paths = items.map((i) => i.path);
  if (useStudio.getState().monitor && paths.includes(useStudio.getState().monitor!)) {
    useStudio.setState({ monitor: null });
  }
  const anchor = gridAnchor(new Set(paths));
  const ok = await softDelete(paths, refreshListing, { siblings });
  await refreshListing();
  if (ok && anchor) holdAnchor(anchor);
  return ok;
}

/** The grid's scroll pane, and a tile in it (the monitor carries the same attribute). */
const gridPane = () => document.querySelector<HTMLElement>('[data-grid-scroll]');
const gridTile = (path: string) => gridPane()?.querySelector<HTMLElement>(`[data-media-path="${CSS.escape(path)}"]`) ?? null;

/** Before a delete: the visible item that takes the deleted ones' place (the first
 *  survivor after the last deleted, else the one before the first) and where its
 *  tile sits in the pane, so the view can be held on it afterwards. */
function gridAnchor(doomed: Set<string>): { path: string; top: number } | null {
  const vis = visibleItems().map((i) => i.path);
  const last = vis.reduce((at, p, i) => (doomed.has(p) ? i : at), -1);
  const first = vis.findIndex((p) => doomed.has(p));
  if (last < 0) return null;
  const path = vis.slice(last + 1).find((p) => !doomed.has(p)) ?? vis.slice(0, first).reverse().find((p) => !doomed.has(p));
  const pane = gridPane();
  const tile = path ? gridTile(path) : null;
  if (!path || !pane || !tile) return path ? { path, top: NaN } : null;
  return { path, top: tile.getBoundingClientRect().top - pane.getBoundingClientRect().top };
}

/** After a delete: select the anchor (⌫ carries on from there) and scroll so its
 *  tile sits where it was, instead of the grid jumping to wherever the reflow left it. */
function holdAnchor({ path, top }: { path: string; top: number }) {
  if (!visibleItems().some((i) => i.path === path)) return;
  useStudio.setState({ selected: [path], focus: path });
  writeSelection({ items: [path] });
  showInMonitor(path, 0);
  // After React has laid out the shorter grid (and the focus effect's nearest-scroll).
  requestAnimationFrame(() => {
    const pane = gridPane();
    const tile = gridTile(path);
    if (!pane || !tile) return;
    if (Number.isNaN(top)) return tile.scrollIntoView({ block: 'nearest' });
    pane.scrollTop += tile.getBoundingClientRect().top - pane.getBoundingClientRect().top - top;
  });
}

/** "Delete N–M": every rated file in the open folder inside the score range. */
export async function deleteScoredHere(range: ScoreRange, dryRun: boolean) {
  const dir = useStudio.getState().dir;
  if (!dir) return null;
  try {
    const r = await deleteScored(dir, range[0], range[1], dryRun);
    if (!dryRun) {
      const n = r.deleted?.length ?? r.count ?? 0;
      undoToast(
        `Moved ${n} file${n === 1 ? '' : 's'} scored ${scoreRangeLabel(range)} to the trash — restorable for ${TRASH_MINUTES} min`,
        (r as { trashed?: { id: string; path: string }[] }).trashed,
        refreshListing
      );
      await refreshListing();
    }
    return r;
  } catch (e) {
    toast(`Delete failed: ${e}`, 'bad');
    return null;
  }
}

// ---------- the hub selection (L5) ----------

let selTimer: ReturnType<typeof setTimeout> | undefined;
let selWrites = 0; // PUTs in flight — a poll mustn't read the old value back
let selPatch: Partial<Selection> = {};

function writeSelection(patch: Partial<Selection>) {
  useStudio.setState((s) => ({ selection: { ...s.selection, ...patch } }));
  selPatch = { ...selPatch, ...patch };
  clearTimeout(selTimer);
  selTimer = setTimeout(() => {
    selTimer = undefined;
    const p = selPatch;
    selPatch = {};
    if (!hubUp()) return;
    // The show renders are "made for" = the open project's folder name
    // (the one show agent tools see).
    const project = showName();
    selWrites += 1;
    putSelection({ ...p, project })
      .catch((e) => console.warn('selection write:', e))
      .finally(() => (selWrites -= 1));
  }, 300);
}

/** Pull the hub's selection (an agent may have changed it) unless a local
 *  write is still debouncing. */
export async function loadSelection() {
  if (!hubUp() || selTimer || selWrites) return;
  try {
    const sel = await getSelection();
    if (selTimer || selWrites) return;
    // Polled with the listing: keep the old object when nothing changed, so
    // the tray and the Render panel don't re-render every 2 s.
    if (!sameJson(useStudio.getState().selection, sel)) useStudio.setState({ selection: sel });
  } catch (e) {
    console.warn('selection read:', e);
  }
}

/** Where renders land from now on (the hub's selection `target`). A folder
 *  outside every library root becomes a root, so its renders are indexed. */
export async function setTarget(dir: string) {
  writeSelection({ target: dir });
  try {
    const roots = await libraryRoots();
    const inside = roots.some((r) => dir === r.path || dir.startsWith(r.path.replace(/\/+$/, '') + '/'));
    if (!inside) {
      await addRoot(dir);
      loadRoots();
      toast(`Renders land in ${short(dir)} — added it to the library so they show up`, 'ok');
      return;
    }
  } catch (e) {
    console.warn('target root check:', e);
  }
  toast(`Renders land in ${short(dir)}`, 'ok');
}

export function addStyles(paths: string[]) {
  const cur = useStudio.getState().selection.styles;
  writeSelection({ styles: [...cur, ...paths.filter((p) => !cur.includes(p))] });
}

export function removeStyle(path: string) {
  writeSelection({ styles: useStudio.getState().selection.styles.filter((p) => p !== path) });
}

export function short(p: string): string {
  const root = useHub.getState().status?.media_root;
  if (root && p.startsWith(root)) return '~media' + p.slice(root.length);
  return p.replace(/^\/Users\/[^/]+/, '~');
}
