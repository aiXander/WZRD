// Frame-watch: what the webview's own frames do (render-engine.md §2.9).
// The engine's `perf` measures the output window and the native preview;
// nothing measured the React layer the operator looks at. This samples
// requestAnimationFrame intervals and main-thread stalls (a 50 ms timer's
// drift: WKWebView has no longtask API) and sends one `perf.ui_report` per
// second, which `perf.snapshot` echoes as `ui.webview` for
// `scripts/frame_watch.py`. Invisible; started once from `main.tsx`.
//
// Cost: the per-frame path is one clock read and one typed-array write (no
// allocation); sorting and the report run once a second. Paused while the
// document is hidden (rAF stops there anyway, timers get throttled).

import { perfUiReport } from './ipc';

/** Intervals held per 1 s window — room for a 120 Hz display plus slack. */
const RING = 256;
const STALL_TICK_MS = 50;
const REPORT_EVERY_MS = 1000;

const intervals = new Float32Array(RING);
const sorted = new Float32Array(RING);
let count = 0; // rAF intervals this window (may exceed RING; the ring wraps)
let lastFrame = 0;
let over25 = 0;
let over50 = 0;
let over100 = 0;
let stallMax = 0;
let stallsOver50 = 0;
let windowStart = 0;
let expectedTick = 0;
let rafId = 0;
let tickId: ReturnType<typeof setTimeout> | undefined;
let started = false;

function resetWindow(now: number) {
  count = 0;
  over25 = over50 = over100 = 0;
  stallMax = stallsOver50 = 0;
  windowStart = now;
}

function onFrame(now: number) {
  if (lastFrame > 0) {
    const dt = now - lastFrame;
    intervals[count % RING] = dt;
    count++;
    if (dt > 25) over25++;
    if (dt > 50) over50++;
    if (dt > 100) over100++;
  }
  lastFrame = now;
  rafId = requestAnimationFrame(onFrame);
}

/** Nearest rank, like `perf.rs::Pct` (the slice is sorted). */
function pick(s: Float32Array, q: number): number {
  const rank = Math.min(Math.max(Math.ceil(q * s.length), 1), s.length);
  return s[rank - 1];
}

const round2 = (v: number) => Math.round(v * 100) / 100;

function report(now: number) {
  const n = Math.min(count, RING);
  const s = sorted.subarray(0, n);
  s.set(intervals.subarray(0, n));
  s.sort();
  const elapsed = now - windowStart;
  void perfUiReport({
    fps: elapsed > 0 ? round2((count * 1000) / elapsed) : 0,
    interval:
      n > 0
        ? { p50: round2(pick(s, 0.5)), p95: round2(pick(s, 0.95)), max: round2(s[n - 1]) }
        : { p50: 0, p95: 0, max: 0 },
    over_25ms: over25,
    over_50ms: over50,
    over_100ms: over100,
    stall_max_ms: round2(stallMax),
    stalls_over_50ms: stallsOver50,
    visible: document.visibilityState,
  }).catch(() => {
    // No engine (browser mode without one, a restart): nothing to report to.
  });
  resetWindow(now);
}

function onTick() {
  const now = performance.now();
  const drift = now - expectedTick;
  if (drift > stallMax) stallMax = drift;
  if (drift > 50) stallsOver50++;
  if (now - windowStart >= REPORT_EVERY_MS) report(now);
  expectedTick = now + STALL_TICK_MS;
  tickId = setTimeout(onTick, STALL_TICK_MS);
}

function run() {
  const now = performance.now();
  lastFrame = 0; // the hidden stretch is not an interval
  resetWindow(now);
  expectedTick = now + STALL_TICK_MS;
  tickId = setTimeout(onTick, STALL_TICK_MS);
  rafId = requestAnimationFrame(onFrame);
}

function pause() {
  cancelAnimationFrame(rafId);
  clearTimeout(tickId);
  tickId = undefined;
}

export function startFrameMonitor() {
  if (started || typeof window === 'undefined') return;
  started = true;
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') pause();
    else if (tickId === undefined) run();
  });
  if (document.visibilityState !== 'hidden') run();
}
