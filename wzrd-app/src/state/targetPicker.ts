// The "+ New layer" popover's state (show-room D5), outside React so the stage can
// tick regions while it is open (a region click toggles it instead of aiming).
// The same popover edits an existing layer's target ("lights: …" in its row header,
// the side panel's ▸ details).

import { create } from 'zustand';
import { parseScene, regionsOf, type Layer } from './scene';
import { useStore } from './store';

export type TargetPick = {
  /** Null = a new layer; else the layer whose target this edits. */
  layer: string | null;
  anchor: HTMLElement;
  name: string;
  regions: string[];
  /** One surface (a clip spans the regions) rather than each separately. */
  merge: boolean;
};

export const useTargetPicker = create<{ pick: TargetPick | null }>(() => ({ pick: null }));

/** "+ New layer" (⌘N): every region ticked, named "Layer N". */
export function openNewLayer(anchor: HTMLElement) {
  const { pack, sceneJson, liveSceneJson } = useStore.getState();
  const ids = new Set([sceneJson, liveSceneJson].flatMap((j) => (parseScene(j)?.layers ?? []).map((b) => b.id)));
  let n = ids.size + 1;
  while (ids.has(`layer_${n}`)) n++;
  useTargetPicker.setState({ pick: { layer: null, anchor, name: `Layer ${n}`, regions: (pack?.regions ?? []).map((r) => r.id), merge: true } });
}

/** "lights: …": the layer's regions ticked. */
export function openLayerTarget(anchor: HTMLElement, layer: Layer) {
  const pack = useStore.getState().pack;
  const sel = layer.select ?? {};
  const regions = sel.canvas ? (pack?.regions ?? []).map((r) => r.id) : regionsOf(layer, pack).map((r) => r.id);
  useTargetPicker.setState({ pick: { layer: layer.id, anchor, name: layer.id, regions, merge: sel.region != null || !!sel.merge } });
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
