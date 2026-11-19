// What the page was doing, for the stall recorder (`api/frameMonitor.ts`,
// shell `stallwatch.rs`). A small ring of recent moments: the operator's
// presses, keys and drops, shell calls that took a while or are still out, and
// slow telemetry batches. WKWebView has no longtask API and no stacks, so a
// stall is named by what came just before it.
//
// Cost: one array write per press or key, a Map write per shell call.
// `WZRD_STALLWATCH=0` (the shell's kill switch) turns it off: `setRecording`.

type Crumb = { t: number; what: string };

const RING = 32;
/** A shell call shorter than this is not worth a crumb. */
const SLOW_CALL_MS = 30;
/** A crumb older than this before a stall began is not its cause. */
const BEFORE_MS = 400;

const crumbs: Crumb[] = [];
const flying = new Map<number, { cmd: string; t: number }>();
let nextCall = 0;
let recording = true;

/** Off = no crumbs kept, calls not tracked (the recorder's kill switch). */
export function setRecording(on: boolean) {
  recording = on;
  if (!on) {
    crumbs.length = 0;
    flying.clear();
  }
}

export function crumb(what: string, t = performance.now()) {
  if (!recording) return;
  crumbs.push({ t, what });
  if (crumbs.length > RING) crumbs.shift();
}

/** Note `cmd` while it is out and, when it took a while, how long. Returns `p` itself. */
export function trackCall<T>(cmd: string, p: Promise<T>, args?: Record<string, unknown>): Promise<T> {
  if (!recording) return p;
  if (cmd === 'hub_call') {
    const path = String(args?.path ?? '');
    // A long-poll is out for seconds by design.
    if (path.includes('wait=')) return p;
    cmd = `hub ${args?.method ?? ''} ${path.split('?')[0]}`;
  }
  const id = nextCall++;
  const t = performance.now();
  flying.set(id, { cmd, t });
  const done = () => {
    flying.delete(id);
    const took = performance.now() - t;
    if (took >= SLOW_CALL_MS) crumb(`call ${cmd} ${Math.round(took)} ms`, t);
  };
  p.then(done, done);
  return p;
}

/** A short name for what was pressed: its label, title or text, else its tag. */
function nameOf(target: EventTarget | null): string {
  let el = target instanceof Element ? target : null;
  for (let hops = 0; el && hops < 6; hops++, el = el.parentElement) {
    const text =
      el.getAttribute('aria-label') ||
      (el instanceof HTMLButtonElement ? el.textContent : null) ||
      // A hovered element's title sits in `data-tip` (ui/tooltip.ts).
      (el.getAttribute('title') ?? el.getAttribute('data-tip'));
    if (text?.trim()) return text.trim().replace(/\s+/g, ' ').slice(0, 40);
  }
  return target instanceof Element ? target.tagName.toLowerCase() : '?';
}

const typing = (t: EventTarget | null) =>
  t instanceof HTMLInputElement || t instanceof HTMLTextAreaElement || (t instanceof HTMLElement && t.isContentEditable);

let listening = false;
export function startBreadcrumbs() {
  if (listening || typeof window === 'undefined') return;
  listening = true;
  const opts = { capture: true, passive: true } as const;
  window.addEventListener('pointerdown', (e) => crumb(`press "${nameOf(e.target)}"`), opts);
  window.addEventListener('drop', (e) => crumb(`drop on "${nameOf(e.target)}"`), opts);
  window.addEventListener(
    'keydown',
    (e) => {
      if (e.repeat) return;
      // What is typed into a field stays out of the log.
      if (typing(e.target)) return crumb('key in a text field');
      crumb(`key ${e.metaKey ? '⌘' : ''}${e.ctrlKey ? '⌃' : ''}${e.altKey ? '⌥' : ''}${e.shiftKey ? '⇧' : ''}${e.key === ' ' ? 'Space' : e.key}`);
    },
    opts
  );
}

const stillOut = (now: number) =>
  [...flying.values()].filter((f) => f.t <= now).map((f) => `${f.cmd} ${Math.round(now - f.t)} ms`);

/** What was pressed and called over the last `seconds`, oldest first (a freeze mark). */
export function recentCrumbs(seconds: number): string {
  const now = performance.now();
  const parts = crumbs
    .filter((c) => c.t >= now - seconds * 1000)
    .slice(-12)
    .map((c) => `${c.what} (${((now - c.t) / 1000).toFixed(1)} s ago)`);
  const out = stillOut(now);
  return (parts.length ? parts.join('; ') : 'nothing pressed or called') + (out.length ? `; calls still out: ${out.join(', ')}` : '');
}

/** What led up to a stall over `[from, to]` (performance.now ms), oldest first. */
export function crumbsAround(from: number, to: number): string {
  const parts = crumbs
    .filter((c) => c.t >= from - BEFORE_MS && c.t <= to)
    .map((c) => `${c.what} (${c.t <= from ? `${Math.round(from - c.t)} ms before` : 'during'})`);
  const out = stillOut(to);
  return (
    (parts.length ? `after: ${parts.join('; ')}` : 'nothing pressed or called just before') +
    (out.length ? `; calls still out: ${out.join(', ')}` : '')
  );
}
