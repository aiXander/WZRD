// What a deck tile or a render carries over from another show's wall.
//
// A show's surface photo, conditioning maps, pack and growth masks belong to its
// wall. Three things travel between shows without them: a generator tile's map
// dials (a catalog index: the copied tile reads a map the new show may not have),
// a clip rendered for the other wall, and a render's recorded args (real paths
// into the other show). Tiles arrive by ⌘C in one show and ⌘V in the next (the
// clipboard outlives a show switch), by "Save as…", or by a hand-copied decks.json.
//
// - `slotIssues`: what a tile carries (the ⚠ on it, `ClipGrid.tsx`; the fixes,
//   `components/WallBound.tsx`).
// - `forThisWall`: a render's args for a re-run here, through the hub's
//   `/api/render/rebase` (`assets.rebase_args`), asking when this show lacks an input.

import { create } from 'zustand';
import { hubCall } from '../api/hub';
import { MAP_CATALOG, mapAt, mapLabel, useShowMaps, type MapEntry } from './conditioningMaps';
import { setSceneParam } from './actions';
import { generatorLayerId } from './clips';
import { setSlotParam, type Slot } from './decks';
import { findLayerOrStage, parseScene } from './scene';
import { useStore, type Catalog } from './store';

export type TileIssue =
  /** A map dial holds a map this show doesn't have. `stands`: what the engine reads in
   *  its place (a show's own growth order falls back to the whole-wall growth), else nothing. */
  | { kind: 'map'; dial: string; map: MapEntry; stands: MapEntry | null }
  /** The clip (a clip tile's file, or the clip an effect tile runs over) sits in another show's folder. */
  | { kind: 'clip'; path: string; from: string; ofEffect: boolean };

/** The show whose folder holds `path`, when that isn't the open one. */
function otherShow(path: string, showDir: string | null): string | null {
  if (!showDir) return null;
  const dir = showDir.replace(/\/+$/, '');
  const root = dir.slice(0, dir.lastIndexOf('/') + 1);
  if (!path.startsWith(root) || path.startsWith(dir + '/')) return null;
  const rest = path.slice(root.length);
  return rest.includes('/') ? rest.slice(0, rest.indexOf('/')) : null;
}

const GROWTH_WALL = 'growth_wall';

function slotIssues(slot: NonNullable<Slot>, catalog: Catalog, have: string[] | null, showDir: string | null): TileIssue[] {
  const out: TileIssue[] = [];
  const params = slot.params ?? {};
  if (slot.generator != null && have) {
    const inputs = catalog[slot.generator]?.inputs ?? [];
    const value = (name: string) => params[name] ?? inputs.find((i) => i.name === name)?.default;
    for (const input of inputs) {
      if (input.ui?.picks !== 'map') continue;
      // The surface-map trio's `map` does nothing while its amount is 0.
      if (input.name === 'map' && value('map_amount') === 0) continue;
      const v = value(input.name);
      const map = typeof v === 'number' ? mapAt(Math.round(v)) : null;
      if (!map || have.includes(map.id)) continue;
      const wall = map.show && have.includes(GROWTH_WALL) ? MAP_CATALOG.find((m) => m.id === GROWTH_WALL) ?? null : null;
      out.push({ kind: 'map', dial: input.name, map, stands: wall });
    }
  }
  if (!slot.wallOk) {
    const image = params.image as { clip?: unknown } | undefined;
    const clip = slot.generator == null ? slot.path : typeof image?.clip === 'string' ? image.clip : null;
    const from = clip ? otherShow(clip, showDir) : null;
    if (clip && from) out.push({ kind: 'clip', path: clip, from, ofEffect: slot.generator != null });
  }
  return out;
}

/** A tile's issues in the open show (none while its maps are unknown). */
export function useSlotIssues(slot: NonNullable<Slot>): TileIssue[] {
  const entry = useStore((s) => (slot.generator != null ? s.catalog[slot.generator] : undefined));
  const have = useShowMaps((s) => s.have);
  const dir = useStore((s) => s.project?.dir ?? null);
  return slotIssues(slot, slot.generator != null && entry ? { [slot.generator]: entry } : {}, have, dir);
}

export function issueLine(i: TileIssue, labels: Record<string, string> = {}): string {
  if (i.kind === 'clip') return `${i.ofEffect ? 'Its clip' : 'This clip'} was made for the show “${i.from}”: its shapes are that wall’s`;
  return `Its “${i.dial}” dial reads ${mapLabel(i.map, labels)}, a map this show doesn’t have` +
    (i.stands ? ` (${mapLabel(i.stands, labels)} plays in its place)` : ' (it reads as empty)');
}

/** Point a generator tile's map dial at one of this show's maps: the slot, and the
 *  draft's layer or stage while the tile plays there (which `decks.ts::mirrorGenerators`
 *  would otherwise copy back over the slot). */
export function setTileMap(path: string, dial: string, index: number) {
  const id = generatorLayerId(path);
  const draft = parseScene(useStore.getState().sceneJson);
  if (draft && findLayerOrStage(draft, id)) setSceneParam(id, dial, index);
  return setSlotParam(path, dial, index);
}

// ---------- a render's args, for a re-run in the open show ----------

export type Rebased = {
  arg: string;
  what: string;
  kind: 'map' | 'asset' | 'pack' | 'growth';
  from_show: string;
  from: string;
  to: string | null;
  /** Why this show can't have it (a growth mask grown from a map it lacks). */
  why?: string;
  /** The free call that makes it here (a growth mask). */
  fix?: { tool: string; args: Record<string, unknown> };
};
type Rebase = { args: Record<string, unknown>; swapped: Rebased[]; missing: Rebased[] };

export const rebaseArgs = (args: Record<string, unknown>, project?: string | null) =>
  hubCall<Rebase>('POST', '/api/render/rebase', { args, project });

type Ask = { rebase: Rebase; project: string | null; resolve: (args: Record<string, unknown> | null) => void };
export const useWallAsk = create<{ ask: Ask | null }>(() => ({ ask: null }));

export function answerWallAsk(args: Record<string, unknown> | null) {
  const ask = useWallAsk.getState().ask;
  if (!ask) return;
  useWallAsk.setState({ ask: null });
  ask.resolve(args);
}

/** `args` of a render made in any show, for a re-run in the open one (or `project`):
 *  another show's surface, maps, pack files and growth masks become this show's own.
 *  When this show lacks one, the operator is asked (`MissingInputsModal`): null = cancelled. */
export async function forThisWall(args: Record<string, unknown>, project?: string | null): Promise<Record<string, unknown> | null> {
  const rebase = await rebaseArgs(args, project);
  if (rebase.swapped.length) {
    const shows = [...new Set(rebase.swapped.map((s) => s.from_show))].join(', ');
    const what = [...new Set(rebase.swapped.map((s) => s.what))].join(', ');
    useStore.getState().toast(`Rendering on this show’s wall: its ${what} in place of ${shows}’s`, 'info');
  }
  if (!rebase.missing.length) return rebase.args;
  return new Promise((resolve) => {
    answerWallAsk(null);
    useWallAsk.setState({ ask: { rebase, project: project ?? null, resolve } });
  });
}
