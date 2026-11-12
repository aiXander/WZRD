// Quad geometry for the Surface step's crop / throw editor (QuadEditor.tsx):
// keystone pinch, the default hand-drawn quad and the levelled view's maths.
// Plain functions, kept out of the component file (Fast Refresh).

import type { Corners } from '../../state/setup';

/** The largest keystone either way (a quarter of the edge pinched off). */
export const KEYSTONE_MAX = 0.25;

/** A crop rectangle pinched into a trapezoid. `v` > 0 narrows the top edge
 *  (< 0 the bottom), `h` > 0 shortens the right edge (< 0 the left), each
 *  symmetrically about its middle, so the quad never leaves the rectangle. */
export function applyKeystone(c: Corners, [v, h]: [number, number]): Corners {
  if (!v && !h) return c;
  const [[x0, y0], , [x1, y1]] = c;
  const top = (Math.max(v, 0) * (x1 - x0)) / 2;
  const bottom = (Math.max(-v, 0) * (x1 - x0)) / 2;
  const right = (Math.max(h, 0) * (y1 - y0)) / 2;
  const left = (Math.max(-h, 0) * (y1 - y0)) / 2;
  return [
    [x0 + top, y0 + left],
    [x1 - top, y0 + right],
    [x1 - bottom, y1 - right],
    [x0 + bottom, y1 - left],
  ];
}

/** A starting quad for drawing by hand: 10 % in from each edge. */
export const DEFAULT_QUAD: Corners = [
  [0.1, 0.1],
  [0.9, 0.1],
  [0.9, 0.9],
  [0.1, 0.9],
];

// ---------- levelling (crop mode) ----------
// The levelled view: the photo turned `tilt` degrees counter-clockwise about
// its centre, zoomed by 1/levelScale so the largest same-shape rectangle with
// no empty corner fills the frame. Maths in photo units where height = 1 and
// width = `aspect`; `tilt` uses the sign of `wzrd/level.py` (+ = CCW).

/** How much of the photo (per side) the levelled view shows. */
export function levelScale(tilt: number, aspect: number): number {
  const t = (Math.abs(tilt) * Math.PI) / 180;
  const c = Math.cos(t);
  const s = Math.sin(t);
  return Math.min(aspect / (aspect * c + s), 1 / (aspect * s + c));
}

/** CSS for an element showing the whole photo, to show the levelled view (CSS rotates clockwise). */
export function levelTransform(tilt: number, aspect: number): string {
  return `rotate(${-tilt}deg) scale(${1 / levelScale(tilt, aspect)})`;
}

/** Levelled-view corners → the quad on the photo (identity at tilt 0). */
export function viewToPhoto(c: Corners, tilt: number, aspect: number): Corners {
  if (!tilt) return c;
  const k = levelScale(tilt, aspect);
  const t = (tilt * Math.PI) / 180;
  const cos = Math.cos(t);
  const sin = Math.sin(t);
  return c.map(([u, v]) => {
    const dx = (u - 0.5) * k * aspect;
    const dy = (v - 0.5) * k;
    return [0.5 + (cos * dx - sin * dy) / aspect, 0.5 + (sin * dx + cos * dy)] as [number, number];
  });
}

