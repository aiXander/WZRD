// Deck rows are layers (show-room D4). Pure: no store, no app imports, so node runs
// it against the vectors the hub shares (`deckRows.vectors.json`, checked by
// `wzrd-app/scripts/check_deck_rows.ts` from `test.py mcp`). The hub's twin is
// `wzrd_mcp/deck_rows.py`: change both, and the vectors, together.
//
// A row key is `layer:<layer id>` (or `_unassigned`). `decks.json` keeps, per layer,
// the selector it lights (`doc.layers[id].select`), so a row whose layer is in neither
// leg any more (removed, or dropped by an agent's edit) stays as a **dormant** row with
// its clips and comes back on that target when one of them plays.
//
// Two rules, the same in the app and the hub:
// - **Filing** (`fileRow`): a render made for a target goes to the first row whose
//   layer lights exactly that target and can play a clip (a layer in a scene first,
//   then a dormant one; among several, one the deck already fills), else a new dormant row for it (`clip_<target>`, the id a
//   played clip's layer takes), else Unassigned (no target, or one this show doesn't
//   have). "Can play a clip" (`clips`): a chain, `videoClip` or a clip effect; a layer
//   whose effect makes its own picture would lose it to the first clip fired there.
// - **Old files** (`normalizeRows`, rule 11): a row keyed by its target (`<region>`,
//   `group:<id>`, `_canvas`, the pre-D4 shape, and what an old writer still appends) is
//   filed by the same rule; its clips go after the filled slots of the row it lands on.

export const UNASSIGNED = '_unassigned';
const LAYER_ROW = 'layer:';

// ---------- targets ----------
//
// One string says what a render or a deck row is for: a region id, or
// `group:<id>` (region ids can't hold a `:`). A group as a target always means
// the group as one surface, so its selector carries `merge: true`. They live here,
// in the module node can run, and `scene.ts` re-exports them for the app.
// Mirrors: `wzrd_mcp/deck_rows.py` (covered by the vectors) and the shell's
// `src-tauri/src/decks.rs::row_for` `exact` (not covered) — keep in step.

const GROUP_PREFIX = 'group:';
/** The whole frame, no region mask (the engine's `{ canvas: true }`): the deck's
 *  "Full frame" row, for calibration content like the projector-alignment clip. */
export const CANVAS_TARGET = '_canvas';
export const groupTarget = (id: string) => GROUP_PREFIX + id;
/** The group id of a target, or null for a region. */
export const targetGroup = (target: string) => (target.startsWith(GROUP_PREFIX) ? target.slice(GROUP_PREFIX.length) : null);

/** The selector a target plays through. */
export function selectForTarget(target: string): { region: string } | { group: string; merge: true } | { canvas: true } {
  if (target === CANVAS_TARGET) return { canvas: true };
  const group = targetGroup(target);
  return group != null ? { group, merge: true } : { region: target };
}

/** The target a selector is exactly, or null (a plain group, `all`, …). */
export function targetOfSelect(select: any): string | null {
  if (select?.canvas === true) return CANVAS_TARGET;
  if (typeof select?.region === 'string') return select.region;
  return typeof select?.group === 'string' && select.merge === true ? groupTarget(select.group) : null;
}

export const layerRow = (id: string) => LAYER_ROW + id;
/** The layer id of a row key, or null (Unassigned, an old target key). */
export const rowLayer = (key: string): string | null => (key.startsWith(LAYER_ROW) ? key.slice(LAYER_ROW.length) : null);

/** How long a tile plays before auto-play moves on: N loops of a clip, or N seconds.
 *  Neither = Auto (one loop; a generator, which has no loop, 8 bars). */
export type Hold = { loops?: number; seconds?: number };
/** Row auto-play (D9): when the playing slot's time is up, the row plays the next
 *  (`next`, row order) or a shuffled (`random`: each tile once before any repeats)
 *  slot of `deck` (the one shown when it was switched on). `hold`: the row's play
 *  time, a tile's own (`Slot.auto`) wins. `off`: switched off, its settings kept. */
export type Autopilot = { mode: 'next' | 'random'; deck: string; hold?: Hold; off?: boolean };
/** What `decks.json` keeps of a layer's row: what it lights, its auto-pilot, and the
 *  operator's display name for the layer (`decks.ts::layerName`; the id never changes). */
export type RowInfo = { select: any; autopilot?: Autopilot; label?: string };

/** A row a filing can land on, in the grid's order. `clips: false`: its layer's
 *  effect makes its own picture (no chain), so clips don't file there. */
export type KnownRow = { layer: string; select: any; dormant: boolean; clips?: boolean };
/** A scene layer as the rules see it. */
export type SceneRow = { id: string; select: any; clips?: boolean };

type DocLike = { decks: { rows: Record<string, unknown[]> }[]; layers?: Record<string, RowInfo> };

/** A free id from `base` (`scene.ts` re-exports it as `uniqueId`): this module stands alone. */
export function freeId(base: string, taken: Set<string>): string {
  const clean = base.toLowerCase().replace(/[^a-z0-9_]+/g, '_').replace(/^_+|_+$/g, '') || 'layer';
  if (!taken.has(clean)) return clean;
  for (let i = 2; ; i++) if (!taken.has(`${clean}_${i}`)) return `${clean}_${i}`;
}

/** Where a render made for `target` is filed. `targets`: the show's (null = don't check).
 *  `used`: the row keys the deck being filed into already fills, preferred when several
 *  scene layers (or dormant rows) light the target: two on the full frame, the deck's
 *  earlier clips' row wins. */
export function fileRow(
  target: string | null | undefined,
  rows: KnownRow[],
  targets: string[] | null,
  used: Iterable<string> = []
): { row: string; create?: { layer: string; select: any } } {
  if (!target || target === UNASSIGNED || (targets && !targets.includes(target))) return { row: UNASSIGNED };
  const mine = new Set(used);
  const fits = rows.filter((r) => r.clips !== false && targetOfSelect(r.select) === target);
  const on = (filled: boolean, dormant: boolean) => fits.find((r) => r.dormant === dormant && mine.has(layerRow(r.layer)) === filled);
  const hit = on(true, false) ?? on(false, false) ?? on(true, true) ?? on(false, true);
  if (hit) return { row: layerRow(hit.layer) };
  const layer = freeId(`clip_${target}`, new Set(rows.map((r) => r.layer)));
  return { row: layerRow(layer), create: { layer, select: selectForTarget(target) } };
}

/** The rows a filing sees: the scenes' layers, then the dormant rows `doc.layers` keeps. */
export function knownRows(doc: Pick<DocLike, 'layers'>, layers: SceneRow[]): KnownRow[] {
  const inScene = new Set(layers.map((b) => b.id));
  return [
    ...layers.map((b) => ({ layer: b.id, select: b.select, dormant: false, clips: b.clips !== false })),
    ...Object.entries(doc.layers ?? {})
      .filter(([id]) => !inScene.has(id))
      .map(([id, r]) => ({ layer: id, select: r.select, dormant: true })),
  ];
}

/** Old target-keyed rows → layer rows, in place. True when anything moved. */
export function normalizeRows(doc: DocLike, layers: SceneRow[], targets: string[] | null): boolean {
  let changed = false;
  for (const deck of doc.decks) {
    for (const key of Object.keys(deck.rows)) {
      if (key === UNASSIGNED || key.startsWith(LAYER_ROW)) continue;
      const r = fileRow(key, knownRows(doc, layers), targets);
      if (r.create) (doc.layers ??= {})[r.create.layer] = { select: r.create.select };
      const slots = deck.rows[key];
      delete deck.rows[key];
      const into = deck.rows[r.row] ?? [];
      const last = into.reduce<number>((at, s, i) => (s != null ? i : at), -1);
      deck.rows[r.row] = last < 0 ? slots : [...into.slice(0, last + 1), ...slots.filter((s) => s != null)];
      changed = true;
    }
  }
  return changed;
}
