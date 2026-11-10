// The wall under the preview: two sliders per stage view (PREVIEW = `design`,
// WALL = `live`), each remembered per machine, so a view tuned to match
// the real wall doesn't disturb a monitor showing pure projector output. The
// engine turns them into a physical approximation of the real wall
// (`PreviewParams.surface` / `surface_lit` → `projected_on_surface` in
// final_pass.wgsl):
//   surface     0 = what the projector is sent; 1 = that light reflected off the
//               photographed wall, plus the wall under room light.
//   dark ↔ lit  how bright the room is. Only the wall's own brightness moves;
//               the projected light reflects the same at every value.

import { useState } from 'react';
import { Fader } from './Fader';

export type SurfaceView = 'design' | 'live';

// Design keeps the storage key from when that room was called Prepare.
const STORE_ID: Record<SurfaceView, string> = { design: 'prepare', live: 'live' };
const DEFAULT: Record<SurfaceView, number> = { design: 0.5, live: 0 };
// Design defaults to a wall you can see to author on, Live to a dark room.
const LIT_DEFAULT: Record<SurfaceView, number> = { design: 1, live: 0 };

/** A 0–1 value per view, remembered per machine (try/catch: storage can be blocked). */
function useStoredUnit(view: SurfaceView, suffix: string, defaults: Record<SurfaceView, number>): [number, (v: number) => void] {
  const key = `wzrd.surface.${STORE_ID[view]}${suffix}`;
  const [values, setValues] = useState<Partial<Record<SurfaceView, number>>>({});
  const value = values[view] ?? readUnit(key, defaults[view]);
  const set = (v: number) => {
    setValues((s) => ({ ...s, [view]: v }));
    try {
      localStorage.setItem(key, String(v));
    } catch {
      /* storage blocked — the slider still works this session */
    }
  };
  return [value, set];
}

function readUnit(key: string, fallback: number): number {
  try {
    const raw = localStorage.getItem(key);
    const v = Number(raw);
    return raw != null && Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : fallback;
  } catch {
    return fallback;
  }
}

/** The view's surface amount + its setter. */
export function useSurfaceAmount(view: SurfaceView): [number, (v: number) => void] {
  return useStoredUnit(view, '', DEFAULT);
}

/** The view's dark ↔ lit value + its setter: 0 = the darkened surface (what a dark
 *  room looks like), 1 = the bright crop (you can see the wall to author on it). */
export function useSurfaceLit(view: SurfaceView): [number, (v: number) => void] {
  return useStoredUnit(view, '.lit', LIT_DEFAULT);
}

/** The dark ↔ lit photo fader. The engine bakes the mix once per value into a
 *  cached texture, so a resting slider costs nothing. */
export function SurfaceLitSlider({ view, value, onChange, className = '' }: { view: SurfaceView; value: number; onChange: (v: number) => void; className?: string }) {
  return (
    <Fader
      value={value}
      min={0}
      max={1}
      step={0.01}
      defaultValue={LIT_DEFAULT[view]}
      onChange={onChange}
      label="dark ↔ lit"
      format={(v) => (v <= 0 ? 'dark' : v >= 1 ? 'lit' : `${Math.round(v * 100)}%`)}
      size="sm"
      className={className}
      title="How bright the room is: from the darkened surface to the bright crop, in even steps. The projected light reflects the same at every value. Needs surface above 0. Double-click: default. Each view keeps its own value."
    />
  );
}

export function SurfaceSlider({ view, value, onChange, className = '' }: { view: SurfaceView; value: number; onChange: (v: number) => void; className?: string }) {
  return (
    <Fader
      value={value}
      min={0}
      max={1}
      step={0.01}
      defaultValue={DEFAULT[view]}
      onChange={onChange}
      label="surface"
      format={(v) => (v > 0 ? `${Math.round(v * 100)}%` : 'off')}
      size="sm"
      className={className}
      title={
        'How much the real wall is simulated: 0 = exactly what the projector is sent; ' +
        'higher = that light reflected off the photographed surface (dark cracks swallow it, pale stone throws it back) ' +
        'plus the wall under room light. Double-click: default. Each view keeps its own value.'
      }
    />
  );
}
