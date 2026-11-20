// The scales of the masters whose fader travel isn't the value: shared by the
// on-screen faders (components/MastersPanel.tsx) and a hardware fader
// (state/midiControls.ts), so both land on the same value at the same position.

import { BRIGHTNESS_MAX } from './brightness';
import { taper } from '../ui/faderScale';

/** Speed is exponential (a log feel that still reaches 0 = freeze): 0→0×, ~57% of the
 *  travel → 1×, ~68% → 1.5×, top → 5×, so most of the throw is the 0–1.5× range. */
export const SPEED_MAX = 5;
const SPEED_K = 3.5;
export const SPEED_CURVE = {
  toValue: (p: number) => (SPEED_MAX * Math.expm1(SPEED_K * p)) / Math.expm1(SPEED_K),
  toPos: (v: number) => Math.log1p((Math.max(0, v) * Math.expm1(SPEED_K)) / SPEED_MAX) / SPEED_K,
};

/** Brightness is square-law, so the dark end gets the travel: 0–1% is the bottom ~8%
 *  of the throw (a 7-bit MIDI fader's first step is ~0.01%), 10% sits at ~26%, 50% at
 *  ~58%, 100% at ~82%, the top is 150%. */
const BRIGHTNESS_TAPER = taper(0, BRIGHTNESS_MAX, 2);
export const BRIGHTNESS_CURVE = { toValue: BRIGHTNESS_TAPER.fromPos, toPos: BRIGHTNESS_TAPER.toPos };
