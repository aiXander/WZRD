// Frame-watch: what the webview's own frames do (render-engine.md §2.9).
// The engine's `perf` measures the output window and the native preview;
// nothing measured the React layer the operator looks at. This samples
// requestAnimationFrame intervals and main-thread stalls (a 50 ms timer's
// drift: WKWebView has no longtask API) and sends one `perf.ui_report` per
// second, which `perf.snapshot` echoes as `ui.webview` for
// `scripts/frame_watch.py`. Invisible; started once from `main.tsx`.
//
// Stall recorder: a window whose worst stall or frame gap reaches
// `STALL_REPORT_MS` also sends one line to the app log (`ui-stall: webview …`)
// saying which it was (the page's thread blocked, or frames missing while it
// was free: a blocked app main thread stops the page's frames too) and what was
// pressed or called just before (`api/breadcrumbs.ts`).
// The shell adds the half this page cannot see: its own main thread
// (`stallwatch.rs`). `markFreeze` is the operator's own note (the top bar's Lag
// button): the last `MARK_SECONDS` of frames, presses and calls in one line.
//
// Cost: the per-frame path is one clock read and one typed-array write (no
// allocation); sorting and the report run once a second. Paused while the
// document is hidden (rAF stops there anyway, timers get throttled).

import { crumbsAround, recentCrumbs, setRecording, startBreadcrumbs } from './breadcrumbs';
import { perfUiReport, uiFreezeMark, uiStallEnabled, uiStallReport } from './ipc';

/** Intervals held per 1 s window — room for a 120 Hz display plus slack. */
const RING = 256;
const STALL_TICK_MS = 50;
const REPORT_EVERY_MS = 1000;
/** A stall or frame gap this long is logged with what led up to it. */
const STALL_REPORT_MS = 100;
/** How far back a freeze mark looks. */
const MARK_SECONDS = 15;

/** One finished 1 s window, kept for a freeze mark. */
type Second = { t: number; fps: number; gap: number; stall: number };
const history: Second[] = [];
/** False under `WZRD_STALLWATCH=0`: no stall lines, no crumbs. */
let recording = true;

const intervals = new Float32Array(RING);
const sorted = new Float32Array(RING);
let count = 0; // rAF intervals this window (may exceed RING; the ring wraps)
let lastFrame = 0;
let over25 = 0;
let over50 = 0;
let over100 = 0;
let stallMax = 0;
/** When the window's worst stall ended, and its worst frame gap (ms, when). */
let stallAt = 0;
let gapMax = 0;
let gapAt = 0;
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
  gapMax = 0;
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
    if (dt > gapMax) {
      gapMax = dt;
      gapAt = now;
    }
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
  const fps = elapsed > 0 ? round2((count * 1000) / elapsed) : 0;
  history.push({ t: now, fps, gap: gapMax, stall: stallMax });
  if (history.length > MARK_SECONDS + 5) history.shift();
  void perfUiReport({
    fps,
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
  if (recording) logStall();
  resetWindow(now);
}

/** One `ui-stall` line for this window's worst moment, if it had one. */
function logStall() {
  const blocked = stallMax >= STALL_REPORT_MS;
  if (!blocked && gapMax < STALL_REPORT_MS) return;
  const [ms, at] = blocked ? [stallMax, stallAt] : [gapMax, gapAt];
  const what = blocked
    ? `page thread blocked ${Math.round(ms)} ms (JS, layout or rendering)`
    : `frames stopped ${Math.round(ms)} ms with the page thread free (the app's main thread, compositing or the GPU)`;
  const unfocused = document.hasFocus() ? '' : ' [window not focused]';
  void uiStallReport(`${what}${unfocused}; ${crumbsAround(at - ms, at)}`, ms).catch(() => {
    // The browser seat has no shell to log to.
  });
}

/** This page's frames over the last `MARK_SECONDS`, in words (the running second included). */
function recentFrames(now: number): string {
  const seconds = history.filter((h) => h.t >= now - MARK_SECONDS * 1000);
  const ago = (t: number) => `${((now - t) / 1000).toFixed(1)} s ago`;
  // The worst gap and stall, wherever they sit: a finished second or the running one.
  let gap = { ms: gapMax, t: gapAt };
  let stall = { ms: stallMax, t: stallAt };
  for (const h of seconds) {
    if (h.gap > gap.ms) gap = { ms: h.gap, t: h.t };
    if (h.stall > stall.ms) stall = { ms: h.stall, t: h.t };
  }
  const fps = seconds.map((h) => h.fps).sort((a, b) => a - b);
  const rate = fps.length ? `page fps ${Math.round(fps[0])} min, ${Math.round(fps[fps.length >> 1])} median over ${fps.length} s` : 'no finished second of frames yet';
  return (
    `${rate}; worst frame gap ${Math.round(gap.ms)} ms${gap.ms >= 25 ? ` (${ago(gap.t)})` : ''}` +
    `; worst page-thread stall ${Math.round(stall.ms)} ms${stall.ms >= 25 ? ` (${ago(stall.t)})` : ''}`
  );
}

/** The operator saw a freeze: write what the last seconds looked like to the
 *  app log. `where` is the caller's context (room, engine frame rate). */
export function markFreeze(where: string): Promise<void> {
  const focus = document.hasFocus() ? '' : ' [window not focused]';
  return uiFreezeMark(`${where}${focus}; ${recentFrames(performance.now())}; did: ${recentCrumbs(MARK_SECONDS)}`);
}

function onTick() {
  const now = performance.now();
  const drift = now - expectedTick;
  if (drift > stallMax) {
    stallMax = drift;
    stallAt = now;
  }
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
  startBreadcrumbs();
  uiStallEnabled()
    .then((on) => {
      recording = on;
      setRecording(on);
    })
    .catch(() => {
      // The browser seat: no shell, the page's half still feeds a mark's toast.
    });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') pause();
    else if (tickId === undefined) run();
  });
  if (document.visibilityState !== 'hidden') run();
}
