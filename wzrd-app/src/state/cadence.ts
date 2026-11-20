// Clip cadence: which playback speeds give a clip an even frame rhythm on the
// output. The engine never blends clip frames (`render-core/src/video.rs::frame_at`
// shows the last frame whose start has passed), so each clip frame holds a whole
// number of display refreshes. At a clip rate that divides the refresh evenly
// (60 Hz: 60, 30, 20, 15, 12…) or is a multiple of it, every frame holds the
// same count; anywhere else the holds mix (20.9 fps at 60 Hz: mostly 3, about
// three 2s a second, at uneven spots), which reads as a hitch on slow, smooth motion.
//
// "Healthy" here = one of those even rates, or the clip's own rate (1×, the
// speed it was made at). The Speed fader pulls onto them (`ClipSettingsPanel`),
// and each show's stored speeds were snapped onto them once (`decks.ts::snapStoredSpeeds`).

import { useOutput, type DisplayInfo } from './output';

/** The refresh assumed when the output display reports none. */
const DEFAULT_HZ = 60;
/** How close (as a fraction of the speed) a drag pulls onto a healthy speed. */
export const DETENT = 0.02;
/** Within this (a fraction) a speed counts as exactly healthy. */
const EXACT = 0.002;

/** The output's refresh rate: the projector display, else the last one used,
 *  else any display that isn't the operator's, else 60 Hz. */
export function outputHz(s = useOutput.getState()): number {
  const named = (n: string | null | undefined) => (n ? s.displays.find((d) => d.name === n) : undefined);
  const d: DisplayInfo | undefined =
    (s.state?.target === 'display' ? named(s.state.display) : undefined) ??
    named(s.state?.last_display) ??
    s.displays.find((x) => !x.operator);
  return d?.refresh_hz && d.refresh_hz > 1 ? Math.round(d.refresh_hz) : DEFAULT_HZ;
}

export const useOutputHz = () => useOutput(outputHz);

/** The healthy speeds of a `fps` clip on a `hz` output, ascending. */
function healthySpeeds(fps: number, hz: number): number[] {
  const rates = new Set<number>();
  for (let k = 1; k <= 60; k++) rates.add(hz / k);
  for (let k = 2; k <= 4; k++) rates.add(hz * k);
  return [...[...rates].map((r) => r / fps), 1].sort((a, b) => a - b);
}

/** The healthy speed nearest `speed` (≥ 0; nearest by ratio), or `speed` itself
 *  when the nearest is further than `band` (a fraction). 0 (held) stays 0. */
export function snapSpeed(speed: number, fps: number, hz: number, band = Infinity): number {
  if (!(speed > 0) || !(fps > 0)) return speed;
  let best = speed;
  let dist = Infinity;
  for (const c of healthySpeeds(fps, hz)) {
    const d = Math.abs(Math.log(speed / c));
    if (d < dist) [best, dist] = [c, d];
  }
  return dist <= Math.log1p(band) ? best : speed;
}

/** `rate` (signed: negative plays in reverse) on its nearest healthy speed. */
export const snapRate = (rate: number, fps: number, hz: number, band = Infinity) =>
  Math.sign(rate) * snapSpeed(Math.abs(rate), fps, hz, band);

/** A speed the fader rounded (to 0.001) back onto the exact healthy speed it means. */
export const exactSpeed = (speed: number, fps: number, hz: number) => snapSpeed(speed, fps, hz, EXACT);

/** How a `fps`-source clip at `speed` lands on a `hz` output: every frame held
 *  the same number of refreshes, the clip's own rate, or a mixed rhythm. */
export function cadence(speed: number, fps: number, hz: number): 'even' | 'source' | 'uneven' {
  const shown = speed * fps;
  const near = (a: number, b: number) => Math.abs(a / b - 1) <= EXACT;
  for (let k = 1; k <= 60; k++) if (near(shown, hz / k)) return 'even';
  for (let k = 2; k <= 4; k++) if (near(shown, hz * k)) return 'even';
  return near(speed, 1) ? 'source' : 'uneven';
}
