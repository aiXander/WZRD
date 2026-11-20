// The fade-time scale (the clip-fade master, which TAKE fades over too, and its MIDI fader):
// logarithmic, 50 ms to 30 s, CUT at the far left.

const MIN_S = 0.05;
const MAX_S = 30;

export const posToSeconds = (p: number) => (p <= 0.001 ? 0 : MIN_S * Math.pow(MAX_S / MIN_S, p));

export const secondsToPos = (s: number) =>
  s <= MIN_S ? 0 : Math.min(1, Math.log(s / MIN_S) / Math.log(MAX_S / MIN_S));

export function fmtFade(s: number): string {
  if (s <= 0) return 'CUT';
  if (s < 1) return `${Math.round(s * 1000)}ms`;
  return `${s.toFixed(s < 10 ? 1 : 0)}s`;
}
