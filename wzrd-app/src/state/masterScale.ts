// The scales of the masters whose fader travel isn't the value: shared by the
// on-screen faders (components/MastersPanel.tsx) and a hardware fader
// (state/midiControls.ts), so both land on the same value at the same position.

/** Speed is exponential (a log feel that still reaches 0 = freeze): 0→0×, ~57% of the
 *  travel → 1×, ~68% → 1.5×, top → 5×, so most of the throw is the 0–1.5× range. */
export const SPEED_MAX = 5;
const SPEED_K = 3.5;
export const SPEED_CURVE = {
  toValue: (p: number) => (SPEED_MAX * Math.expm1(SPEED_K * p)) / Math.expm1(SPEED_K),
  toPos: (v: number) => Math.log1p((Math.max(0, v) * Math.expm1(SPEED_K)) / SPEED_MAX) / SPEED_K,
};
