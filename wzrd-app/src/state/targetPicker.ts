// The "+ New layer" popover's state (show-room D5), outside React so the stage can
// tick regions while it is open (a region click toggles it instead of aiming).
// The same popover edits an existing layer's target ("lights: …" in its row header).

import { create } from 'zustand';
import type { MembersMode } from './actions';
import { layerName } from './decks';
import { parseScene, regionsOf, type Layer } from './scene';
import { useStore } from './store';

export type TargetPick = {
  /** Null = a new layer; else the layer whose target this edits. */
  layer: string | null;
  anchor: HTMLElement;
  name: string;
  regions: string[];
  /** How it lights several regions: one surface (a clip spans them), each separately,
   *  or one of them at a time (`actions.ts::withMembers`). */
  members: MembersMode;
};

export const useTargetPicker = create<{ pick: TargetPick | null }>(() => ({ pick: null }));

/** "+ New layer" (⌘N): every region ticked, named "Layer N". */
export function openNewLayer(anchor: HTMLElement) {
  const { pack, sceneJson, liveSceneJson } = useStore.getState();
  const ids = new Set([sceneJson, liveSceneJson].flatMap((j) => (parseScene(j)?.layers ?? []).map((b) => b.id)));
  let n = ids.size + 1;
  while (ids.has(`layer_${n}`)) n++;
  useTargetPicker.setState({ pick: { layer: null, anchor, name: `Layer ${n}`, regions: (pack?.regions ?? []).map((r) => r.id), members: 'merge' } });
}

/** "lights: …": the layer's regions ticked. */
export function openLayerTarget(anchor: HTMLElement, layer: Layer) {
  const pack = useStore.getState().pack;
  const sel = layer.select ?? {};
  const regions = sel.canvas ? (pack?.regions ?? []).map((r) => r.id) : regionsOf(layer, pack).map((r) => r.id);
  const members: MembersMode = sel.merge || sel.region != null || sel.canvas ? 'merge' : sel.pick?.mode ?? 'each';
  // `name` only names a group the ticked set may need (`actions.ts::selectorFor`).
  useTargetPicker.setState({ pick: { layer: layer.id, anchor, name: layerName(layer.id), regions, members } });
}

export const closeTargetPicker = () => useTargetPicker.setState({ pick: null });

export function patchTargetPick(patch: Partial<TargetPick>) {
  const pick = useTargetPicker.getState().pick;
  if (pick) useTargetPicker.setState({ pick: { ...pick, ...patch } });
}

/** A stage click while the popover is open: tick or untick that region. True when it took the click. */
export function toggleTargetRegion(region: string): boolean {
  const pick = useTargetPicker.getState().pick;
  if (!pick) return false;
  patchTargetPick({ regions: pick.regions.includes(region) ? pick.regions.filter((r) => r !== region) : [...pick.regions, region] });
  return true;
}
