// The rules a dial row follows, shared by the FX stack's dials (`LayerParams.tsx`)
// and a feed piece's (`FeedPieces.tsx`): its scene value, whether it shows, its range,
// and its step. Kept out of the components so Fast Refresh can hot-swap them.

import type { PackInfo } from '../api/ipc';
import type { Layer } from '../state/scene';
import type { EffectInput } from '../state/store';

/** A dial's value as the scene holds it (a driven dial reads its default). */
export function sceneNumber(layer: Pick<Layer, 'params'>, input: EffectInput): number {
  const raw = layer.params?.[input.name];
  return typeof raw === 'number' ? raw : Number(input.default ?? 0) || 0;
}

/** An input the desk can ever show as a dial: not the clip slot, not one pruned with `widget: "hidden"`. */
export const isDial = (input: EffectInput): boolean => input.type !== 'image' && input.widget !== 'hidden';

/** `ui.show_when`: a dial that means nothing under the other dials' current values. */
function shown(input: EffectInput, layer: Pick<Layer, 'params'>, all: EffectInput[], pins?: Record<string, number>): boolean {
  if (input.widget === 'hidden') return false;
  return Object.entries(input.ui?.show_when ?? {}).every(([name, values]) => {
    const other = all.find((i) => i.name === name);
    return !other || values.includes(Math.round(pins?.[name] ?? sceneNumber(layer, other)));
  });
}

/** Whether a dial shows at all, under the other dials' current values and this pack. */
export function dialVisible(
  input: EffectInput,
  layer: Pick<Layer, 'params'>,
  all: EffectInput[],
  pins: Record<string, number> | undefined,
  pack: PackInfo | null
): boolean {
  if (!shown(input, layer, all, pins)) return false;
  return input.ui?.needs !== 'both_photos' || (!!pack?.has_surface_lit && !layer.params?.image);
}

/** The fader's range: the descriptor's `min`/`max`, else one guessed around the value.
 *  A scene value outside the declared range still has to be reachable. */
export function rangeFor(input: EffectInput, v: number): [number, number] {
  let lo = input.min ?? null;
  let hi = input.max ?? null;
  if (lo == null || hi == null) {
    const mag = Math.max(Math.abs(v), Math.abs(Number(input.default) || 0));
    const m = mag <= 1 ? 1 : Math.ceil(mag * 2);
    lo = lo ?? (v < 0 ? -m : 0);
    hi = hi ?? m;
  }
  return [Math.min(lo, v), Math.max(hi, v)];
}

/** The fader's step: only a whole-number one (a count, a seed, a mode). A fine
 *  descriptor step (0.01) stays a hint, so a slow drag on a 0–1 dial isn't staircased. */
export function dialStep(input: EffectInput): number | undefined {
  const s = input.step;
  return s != null && s >= 1 && Number.isInteger(s) ? s : undefined;
}
