// The wall under the preview: two sliders per room (Design, Live), each
// remembered per machine, so a room tuned to match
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
const KEY = (view: SurfaceView) => `wzrd.surface.${STORE_ID[view]}`;
const DEFAULT: Record<SurfaceView, number> = { design: 0.5, live: 0 };

function read(view: SurfaceView): number {
  try {
    const v = Number(localStorage.getItem(KEY(view)));
    return localStorage.getItem(KEY(view)) != null && Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : DEFAULT[view];
  } catch {
    return DEFAULT[view];
  }
}

/** The view's amount + its setter (persisted, try/catch: storage can be blocked). */
export function useSurfaceAmount(view: SurfaceView): [number, (v: number) => void] {
  const [values, setValues] = useState<Partial<Record<SurfaceView, number>>>({});
  const value = values[view] ?? read(view);
  const set = (v: number) => {
    setValues((s) => ({ ...s, [view]: v }));
    try {
      localStorage.setItem(KEY(view), String(v));
    } catch {
      /* storage blocked — the slider still works this session */
    }
  };
  return [value, set];
}

const LIT_KEY = (view: SurfaceView) => `wzrd.surface.${STORE_ID[view]}.lit`;
// Design defaults to a wall you can see to author on, Live to a dark room.
const LIT_DEFAULT: Record<SurfaceView, number> = { design: 1, live: 0 };

function readLit(view: SurfaceView): number {
  try {
    const raw = localStorage.getItem(LIT_KEY(view));
    const v = Number(raw);
    return raw != null && Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : LIT_DEFAULT[view];
  } catch {
    return LIT_DEFAULT[view];
  }
}

/** The view's dark ↔ lit value + its setter: 0 = the darkened surface (what a dark
 *  room looks like), 1 = the bright crop (you can see the wall to author on it). */
export function useSurfaceLit(view: SurfaceView): [number, (v: number) => void] {
  const [values, setValues] = useState<Partial<Record<SurfaceView, number>>>({});
  const value = values[view] ?? readLit(view);
  const set = (v: number) => {
    setValues((s) => ({ ...s, [view]: v }));
    try {
      localStorage.setItem(LIT_KEY(view), String(v));
    } catch {
      /* storage blocked — the slider still works this session */
    }
  };
  return [value, set];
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
