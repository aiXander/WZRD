// Drag library paths between panels with pointer events (Studio grid →
// style tray, Render panel slots, …).
//
// Why not HTML5 drag-and-drop: the shell keeps Tauri's native drag-drop on
// (Finder drops into show setup need it — `useFileDrop.ts`), and on macOS
// that native handler swallows in-page HTML5 drags: `drop` never reaches the
// page. It also can't be scripted from CDP. So a drag here is plain pointer
// events: press on a source, move past a 5 px threshold, a small ghost
// (thumb + count) follows the cursor, the target under it (hit-tested via
// `[data-path-drop]`) lights up, release drops. A release elsewhere does
// nothing; the click that a drag would otherwise produce is swallowed.
//
//   source: onPointerDown={(e) => startPathDrag(e, () => ({ paths, thumb }))}
//   target: const { dropProps, hovering } = usePathDrop((paths) => …, accept?)
//           <div {...dropProps} className={hovering ? 'ring-1 ring-deck' : ''}>

import { useEffect, useRef, useState } from 'react';
import { mediaUrl } from '../../api/hub';
import { swallowNextClick } from '../trackPointer';

type Point = { x: number; y: number };

type Target = {
  accept: (paths: string[]) => string[];
  onDrop: (paths: string[], at: Point) => void;
  onMove?: (paths: string[], at: Point) => void;
  setHover: (h: boolean) => void;
};

/** Prefix of a dragged effect card's "path": `effect:<name>`. Library-path
 *  targets must not take it (`accept`). */
export const EFFECT_DRAG = 'effect:';
/** The same for a dragged effect group's header: `effect-group:<id>`. */
export const EFFECT_GROUP_DRAG = 'effect-group:';

const targets = new Map<string, Target>();
let seq = 0;
const THRESHOLD = 5;
/** A `[data-drag-scroll]` panel scrolls while the cursor is this close to its top or bottom,
 *  faster the closer it gets (up to SCROLL_SPEED px a frame at the edge). Past the edge it keeps
 *  scrolling at full speed, for up to SCROLL_OVERSHOOT px (a strip above it, the window edge). */
const SCROLL_EDGE = 40;
const SCROLL_SPEED = 16;
const SCROLL_OVERSHOOT = 120;
/** The same sideways for a `[data-drag-scroll-x]` panel (the deck grid, the deck tabs): near its left / right
 *  end it scrolls, while the cursor stays within its height. A value is a left inset in px
 *  (the grid's pinned row headers): the left zone starts there, and over the inset is past it. */

/** A drop zone for library paths. `accept` filters what it takes (nothing left = no hover, no drop).
 *  `onMove` follows the cursor while it hovers here, for a zone that drops at a position. */
export function usePathDrop(
  onDrop: (paths: string[], at: Point) => void,
  accept: (paths: string[]) => string[] = (p) => p,
  onMove?: (paths: string[], at: Point) => void
) {
  const [hovering, setHover] = useState(false);
  const id = useRef(`pd${++seq}`).current;
  const t = useRef<Target>({ accept, onDrop, onMove, setHover });
  t.current.accept = accept;
  t.current.onDrop = onDrop;
  t.current.onMove = onMove;
  useEffect(() => {
    targets.set(id, t.current);
    return () => {
      targets.delete(id);
    };
  }, [id]);
  return { dropProps: { 'data-path-drop': id }, hovering };
}

function targetAt(x: number, y: number): Target | null {
  const el = document.elementFromPoint(x, y)?.closest<HTMLElement>('[data-path-drop]');
  return (el && targets.get(el.dataset.pathDrop ?? '')) || null;
}

type Payload = {
  paths: string[];
  /** A library file to show. */
  thumb: string | null;
  /** Or an image that's already a URL, and / or a caption (an effect card's). */
  url?: string;
  label?: string;
};

function ghost({ paths, thumb, url, label }: Payload): HTMLDivElement {
  const g = document.createElement('div');
  g.style.cssText =
    'position:fixed;left:0;top:0;z-index:100;pointer-events:none;width:56px;height:56px;border-radius:6px;' +
    'background:#000 center/cover no-repeat;border:1px solid rgb(var(--deck));box-shadow:0 8px 24px rgba(0,0,0,.6);opacity:.9';
  const image = url ?? (thumb ? mediaUrl(thumb) : null);
  if (image) g.style.backgroundImage = `url("${image}")`;
  if (label) {
    const c = document.createElement('span');
    c.textContent = label;
    c.style.cssText =
      'position:absolute;left:0;right:0;bottom:0;padding:1px 3px;background:rgba(0,0,0,.7);color:#fff;' +
      'font:500 9px/12px -apple-system,sans-serif;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;border-radius:0 0 5px 5px';
    g.appendChild(c);
  }
  if (paths.length > 1) {
    const n = document.createElement('span');
    n.textContent = String(paths.length);
    n.style.cssText =
      'position:absolute;right:-6px;top:-6px;min-width:18px;height:18px;padding:0 4px;border-radius:9px;' +
      'background:rgb(var(--deck));color:#000;font:600 11px/18px -apple-system,sans-serif;text-align:center';
    g.appendChild(n);
  }
  document.body.appendChild(g);
  return g;
}

/** Start a (potential) drag from a pointerdown. `payload` is read once the
 *  threshold is crossed, so a plain click never pays for it. */
export function startPathDrag(e: React.PointerEvent, payload: () => Payload) {
  if (e.button !== 0 || e.shiftKey || e.metaKey || e.ctrlKey) return;
  const x0 = e.clientX;
  const y0 = e.clientY;
  let drag: { paths: string[]; g: HTMLDivElement } | null = null;
  let over: Target | null = null;
  let last: Point = { x: x0, y: y0 };
  let scrollFrame = 0;
  /** The scroll panel the cursor was last inside: it keeps scrolling while the cursor overshoots its edge. */
  let scrollPanel: HTMLElement | null = null;
  let scrollStrip: HTMLElement | null = null;
  const hover = (t: Target | null) => {
    if (t === over) return;
    over?.setHover(false);
    over = t;
    over?.setHover(true);
  };
  /** Which target the cursor is on, re-checked after the panel under it scrolled too. */
  const track = () => {
    if (!drag) return;
    const t = targetAt(last.x, last.y);
    const taken = t && t.accept(drag.paths).length ? t : null;
    hover(taken);
    taken?.onMove?.(drag.paths, last);
  };
  // 0 at the inner edge of the zone, 1 at the panel's edge and beyond.
  const depth = (d: number) => Math.min(1, Math.max(0, (SCROLL_EDGE - d) / SCROLL_EDGE));
  const speed = (lo: number, hi: number) => Math.round(SCROLL_SPEED * (lo > 0 ? -Math.max(0.25, lo) : hi > 0 ? Math.max(0.25, hi) : 0));
  /** Scroll the panel the cursor is in (or just overshot) one step; true when it moved. */
  const scrollY = (): boolean => {
    const under = document.elementFromPoint(last.x, last.y)?.closest<HTMLElement>('[data-drag-scroll]');
    if (under) scrollPanel = under;
    const panel = scrollPanel;
    if (!panel?.isConnected) return false;
    const box = panel.getBoundingClientRect();
    if (last.x < box.left || last.x > box.right) return false;
    if (last.y < box.top - SCROLL_OVERSHOOT || last.y > box.bottom + SCROLL_OVERSHOOT) return false;
    const dy = speed(depth(last.y - box.top), depth(box.bottom - last.y));
    const before = panel.scrollTop;
    panel.scrollTop += dy;
    return panel.scrollTop !== before;
  };
  const scrollX = (): boolean => {
    const under = document.elementFromPoint(last.x, last.y)?.closest<HTMLElement>('[data-drag-scroll-x]');
    if (under) scrollStrip = under;
    const strip = scrollStrip;
    if (!strip?.isConnected) return false;
    const box = strip.getBoundingClientRect();
    const left = box.left + (Number(strip.dataset.dragScrollX) || 0);
    if (last.y < box.top || last.y > box.bottom) return false;
    if (last.x < box.left - SCROLL_OVERSHOOT || last.x > box.right + SCROLL_OVERSHOOT) return false;
    const dx = speed(depth(last.x - left), depth(box.right - last.x));
    const before = strip.scrollLeft;
    strip.scrollLeft += dx;
    return strip.scrollLeft !== before;
  };
  const autoScroll = () => {
    scrollFrame = 0;
    if (!drag) return;
    const moved = scrollY();
    if (!(scrollX() || moved)) return;
    track();
    scrollFrame = requestAnimationFrame(autoScroll);
  };
  const move = (ev: PointerEvent) => {
    if (!drag) {
      if (Math.hypot(ev.clientX - x0, ev.clientY - y0) < THRESHOLD) return;
      const p = payload();
      if (!p.paths.length) return end();
      drag = { paths: p.paths, g: ghost(p) };
      document.body.style.cursor = 'grabbing';
    }
    // Above-right of the cursor: drop zones sit low (the tray), a ghost below would clip.
    drag.g.style.transform = `translate(${ev.clientX + 12}px, ${ev.clientY - 68}px)`;
    last = { x: ev.clientX, y: ev.clientY };
    track();
    if (!scrollFrame) scrollFrame = requestAnimationFrame(autoScroll);
  };
  const up = () => {
    const t = over;
    const d = drag;
    const at = last;
    end();
    if (!d) return;
    swallowNextClick();
    if (t) {
      const took = t.accept(d.paths);
      if (took.length) t.onDrop(took, at);
    }
  };
  function end() {
    if (scrollFrame) cancelAnimationFrame(scrollFrame);
    scrollFrame = 0;
    hover(null);
    drag?.g.remove();
    drag = null;
    document.body.style.cursor = '';
    window.removeEventListener('pointermove', move);
    window.removeEventListener('pointerup', up);
    window.removeEventListener('pointercancel', end);
  }
  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', up);
  window.addEventListener('pointercancel', end);
}
