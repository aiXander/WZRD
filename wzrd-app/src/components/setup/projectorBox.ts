// The projector's light box in a phone photo taken from the projector's spot,
// for prepping a show before the projector is there (Surface step, crop mode).
//
// Camera and projector share a centre of projection, so the box's size in the
// photo is fixed by the two lenses alone: wall distance, tilt and shape don't
// change it. Only the projector's zoom does (and where the phone stands
// relative to the lens: ~Δdepth/distance).
//
// Calibrated 2026-11-12 for Xander's rig (`.claude/skills/show-prep/SKILL.md`
// has the derivation and how to recalibrate):
// - camera: Pixel 10 Pro main camera at 1× (24 mm-equiv., any photo aspect;
//   the 16:9 photo crops the 4:3 frame top/bottom, so the long side is the same).
// - projector: Epson G6470WU with its standard lens (throw 1.30–2.32, 1.8× zoom),
//   showing 16:9 content across the panel's full width.
// - wide = 0.53: the Fey gig's crop measured 0.519–0.524 of the photo width
//   with the projector at its widest, the video put the light's edge 1–3 %
//   outside it, and the specs predict 0.533 ± 5 %.

import type { Corners } from '../../state/setup';
import { levelScale } from './quadGeometry';

export const PROJECTOR_BOX = {
  camera: 'Pixel 10 Pro, main camera 1×',
  projector: 'Epson G6470WU, standard lens',
  /** Box width as a share of the photo's long side, zoom at its widest. */
  wide: 0.53,
  throwWide: 1.3,
  throwTele: 2.32,
};

/** Box width (share of the photo's long side) at the tightest zoom. */
export const BOX_TELE = (PROJECTOR_BOX.wide * PROJECTOR_BOX.throwWide) / PROJECTOR_BOX.throwTele;

/** The throw ratio that makes a box this wide. */
const throwFor = (frac: number) => (PROJECTOR_BOX.wide * PROJECTOR_BOX.throwWide) / frac;

/** The zoom slider's readout for a box this wide. */
export function boxLabel(frac: number): string {
  const end = frac > PROJECTOR_BOX.wide - 0.002 ? ' (widest)' : frac < BOX_TELE + 0.002 ? ' (tightest)' : '';
  return `${(frac * 100).toFixed(1)} % of the photo · throw ${throwFor(frac).toFixed(2)}${end}`;
}

/** What's off about a crop this wide, if anything: `fitted` = the box had to shrink to fit the photo. */
export function boxWarning(frac: number | null, fitted: boolean): { tone: 'warn' | 'info'; text: string } | null {
  const { wide } = PROJECTOR_BOX;
  if (fitted) return { tone: 'warn', text: 'The light box is bigger than this photo, so the rectangle was shrunk to fit.' };
  if (frac == null) return null;
  if (frac > wide * 1.02)
    return {
      tone: 'warn',
      text: `Wider than the projector's widest zoom (${(wide * 100).toFixed(0)} %): from where this photo was taken it can't light all of it. Crop less, or put the projector further back.`,
    };
  if (frac < BOX_TELE * 0.98)
    return { tone: 'info', text: 'Tighter than the tightest zoom: the light spills past the crop (Align can still map the canvas onto it, at lower resolution).' };
  return null;
}

/** Normalised view width per unit of "share of the long side" (the levelled view shows `levelScale` of the photo). */
function perFrac(photoAspect: number, tilt: number): number {
  return 1 / (levelScale(tilt, photoAspect) * Math.min(1, photoAspect));
}

/** The crop rectangle's width as a share of the photo's long side. */
export function boxFrac(c: Corners, photoAspect: number, tilt: number): number {
  return (c[1][0] - c[0][0]) / perFrac(photoAspect, tilt);
}

/** A canvas-shaped rectangle `frac` of the long side wide, centred on `centre`
 *  (view coordinates) and kept inside the photo; shrunk to fit when it can't be.
 *  `fitted` = it had to shrink. */
export function boxRect(
  frac: number,
  centre: [number, number],
  photoAspect: number,
  canvasAspect: number,
  tilt: number
): { corners: Corners; fitted: boolean } {
  let w = frac * perFrac(photoAspect, tilt);
  let h = (w * photoAspect) / canvasAspect;
  const s = Math.min(1, 1 / w, 1 / h);
  w *= s;
  h *= s;
  const x = Math.max(0, Math.min(1 - w, centre[0] - w / 2));
  const y = Math.max(0, Math.min(1 - h, centre[1] - h / 2));
  return {
    corners: [
      [x, y],
      [x + w, y],
      [x + w, y + h],
      [x, y + h],
    ],
    fitted: s < 1,
  };
}
