// "A modal is open" (show-setup G11) + who gets Esc.
//
// - `modalOpen()` is a refcount: every mounted Modal / Lightbox holds it
//   (`useModalLock`). `state/shortcuts.ts` and Studio's key handler return
//   early while it's > 0, so digits in a lightbox never score or select
//   layers and T never TAKEs.
// - Esc goes to the **topmost** layer only (`useEscapeLayer`): one capture
//   listener on window calls the newest layer's handler and stops the event,
//   so a Lightbox over a Modal closes alone. An open `<Popover>` (it marks
//   itself `data-popover`) wins over every layer — its own window listener
//   closes it, the next Esc reaches the layer. A Modal shown over popovers
//   (`overPopovers`, the confirm dialog) wins over them in turn.

// - `useOffscreenInsets()`: how much of the page lies off the screen. The app
//   window opens larger than a 1440×900 laptop screen and can't shrink below
//   1100×720, so when it hangs off the screen (a projector plugged in drops the
//   display's resolution, a window dragged half off) a modal sized to the page
//   has its footer where nobody can reach it. A Modal pads itself by these.

import { useEffect, useRef, useState } from 'react';
import { IN_TAURI } from '../../api/transport';

let locks = 0;

export function modalOpen(): boolean {
  return locks > 0;
}

/** Hold the "a modal is open" flag while mounted (and `active`). */
export function useModalLock(active = true): void {
  useEffect(() => {
    if (!active) return;
    locks += 1;
    const body = document.body.style;
    const prev = body.overflow;
    body.overflow = 'hidden';
    return () => {
      locks -= 1;
      body.overflow = prev;
    };
  }, [active]);
}

type Layer = { id: number; fn: () => void };
const layers: Layer[] = [];
let layerSeq = 0;
let installed = false;

function onKeyCapture(e: KeyboardEvent) {
  if (e.key !== 'Escape' || !layers.length) return;
  // The popover closes first, unless a dialog was asked from inside it.
  if (document.querySelector('[data-popover]') && !document.querySelector('[data-over-popovers]')) return;
  e.stopPropagation();
  e.preventDefault();
  layers[layers.length - 1].fn();
}

/** Register an Esc handler on top of the layer stack while mounted. */
export function useEscapeLayer(onEscape: () => void, active = true): void {
  const fn = useRef(onEscape);
  fn.current = onEscape;
  useEffect(() => {
    if (!active) return;
    if (!installed) {
      window.addEventListener('keydown', onKeyCapture, true);
      installed = true;
    }
    const layer: Layer = { id: ++layerSeq, fn: () => fn.current() };
    layers.push(layer);
    return () => {
      const i = layers.findIndex((l) => l.id === layer.id);
      if (i >= 0) layers.splice(i, 1);
    };
  }, [active]);
}

export type Insets = { top: number; right: number; bottom: number; left: number };
const NO_INSETS: Insets = { top: 0, right: 0, bottom: 0, left: 0 };
/** What a modal needs to stay usable; with less on screen it keeps the page's size. */
const MIN_VISIBLE = { w: 480, h: 320 };

type Rect = { x: number; y: number; w: number; h: number };

/** How far each edge of `page` lies outside `area` (same units). Zeros when too little is left. */
function offscreenInsets(page: Rect, area: Rect): Insets {
  const insets = {
    left: Math.max(0, area.x - page.x),
    top: Math.max(0, area.y - page.y),
    right: Math.max(0, page.x + page.w - (area.x + area.w)),
    bottom: Math.max(0, page.y + page.h - (area.y + area.h)),
  };
  const sane = Object.values(insets).every(Number.isFinite) && area.w > 0 && area.h > 0;
  const enough = page.w - insets.left - insets.right >= MIN_VISIBLE.w && page.h - insets.top - insets.bottom >= MIN_VISIBLE.h;
  return sane && enough ? insets : NO_INSETS;
}

/** The app window's page against its monitor's work area (no menu bar or Dock), in CSS px.
 *  From Tauri: the webview's own `screenX` / `outerWidth` are not the window's. A browser
 *  seat has no insets, its window is the browser's to fit. */
async function readInsets(): Promise<Insets> {
  if (!IN_TAURI) return NO_INSETS;
  try {
    const { getCurrentWindow, currentMonitor } = await import('@tauri-apps/api/window');
    const win = getCurrentWindow();
    const [pos, size, monitor] = await Promise.all([win.outerPosition(), win.outerSize(), currentMonitor()]);
    if (!monitor) return NO_INSETS;
    const k = monitor.scaleFactor || 1;
    const { position: at, size: area } = monitor.workArea;
    // The page fills the window below its title bar (Tauri's inner size counts the title bar here).
    const h = window.innerHeight;
    return offscreenInsets(
      { x: pos.x / k, y: (pos.y + size.height) / k - h, w: window.innerWidth, h },
      { x: at.x / k, y: at.y / k, w: area.width / k, h: area.height / k }
    );
  } catch {
    return NO_INSETS;
  }
}

/** `readInsets`, kept current while mounted: on resize, and every second, since a moved
 *  window or a display change fires no event in the page. */
export function useOffscreenInsets(): Insets {
  const [insets, setInsets] = useState(NO_INSETS);
  useEffect(() => {
    let live = true;
    const check = async () => {
      const next = await readInsets();
      if (!live) return;
      setInsets((cur) => ((['top', 'right', 'bottom', 'left'] as const).every((k) => Math.abs(cur[k] - next[k]) < 1) ? cur : next));
    };
    void check();
    window.addEventListener('resize', check);
    const timer = IN_TAURI ? window.setInterval(check, 1000) : 0;
    return () => {
      live = false;
      window.removeEventListener('resize', check);
      window.clearInterval(timer);
    };
  }, []);
  return insets;
}
