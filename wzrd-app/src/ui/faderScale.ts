// The scale the value bars share (`Fader`, `RangeFader`, the mod editor's readout):
// the taper between bar position and value, and the default number format.

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Bar position (0–1) ↔ value for a range with a power `curve` (1 = linear). */
export function taper(min: number, max: number, curve = 1) {
  const span = max - min || 1;
  const k = curve > 0 ? curve : 1;
  return {
    toPos: (v: number) => Math.pow(clamp((v - min) / span, 0, 1), 1 / k),
    fromPos: (p: number) => min + span * Math.pow(clamp(p, 0, 1), k),
  };
}

/** Fewer decimals the wider the range or the bigger the value. */
export function defaultFormat(v: number, span: number): string {
  const a = Math.abs(v);
  if (span >= 50 || a >= 100) return v.toFixed(0);
  if (span >= 5 || a >= 10) return v.toFixed(1);
  return v.toFixed(2);
}
