// Floating panel anchored to an element, rendered in a portal so scrolling
// panels can't clip it. Flips above the anchor when there's no room below; once
// placed, its top stays fixed while content shrinks or grows within the window.
// Closes on outside press or Escape; a press in a menu or popover stacked on it
// (`data-popover`), or in a dialog over it (`data-over-popovers`: a confirm asked from
// inside it), isn't outside, and while such a dialog is open Esc is the dialog's.
// With `cover` it isn't anchored but laid exactly over those elements' joint
// rectangle (a clip's settings over the side column, so the stage stays in view).

import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

export function Popover({
  anchor,
  onClose,
  width = 260,
  keepOpenWithin,
  frame = 'border-line2',
  cover,
  children,
}: {
  anchor: HTMLElement | null;
  onClose: () => void;
  width?: number;
  /** A selector whose clicks don't close it (the stage, while "+ New layer" ticks regions). */
  keepOpenWithin?: string;
  /** The border's classes (the effect picker frames itself in the aimed leg's colour). */
  frame?: string;
  /** Elements to lie over instead of hanging off the anchor; it takes their joint
   *  rectangle and follows it as they resize. `width` is then ignored. */
  cover?: HTMLElement[];
  children: React.ReactNode;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number; width?: number; height?: number } | null>(null);
  const covering = !!cover?.length;

  useLayoutEffect(() => {
    if (!cover?.length) return;
    const place = () => {
      const rs = cover.map((c) => c.getBoundingClientRect());
      const left = Math.min(...rs.map((r) => r.left));
      const top = Math.min(...rs.map((r) => r.top));
      const width = Math.max(...rs.map((r) => r.right)) - left;
      const height = Math.max(...rs.map((r) => r.bottom)) - top;
      setPos((p) => (p && p.left === left && p.top === top && p.width === width && p.height === height ? p : { left, top, width, height }));
    };
    place();
    const ro = new ResizeObserver(place);
    cover.forEach((c) => ro.observe(c));
    window.addEventListener('resize', place);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', place);
    };
  }, [cover]);

  useLayoutEffect(() => {
    const el = ref.current;
    if (covering || !anchor || !el) return;
    // Once placed, the top edge stays put while it still fits: content that shrinks
    // (the effect picker filtering as you type) must not drag a popover that
    // flipped above its anchor down the screen.
    let placedTop: number | null = null;
    const place = () => {
      const a = anchor.getBoundingClientRect();
      const h = el.offsetHeight;
      const below = a.bottom + 6;
      const fits = (t: number) => t + h <= window.innerHeight - 8;
      const top =
        placedTop !== null && fits(placedTop)
          ? placedTop
          : !fits(below)
            ? Math.max(8, a.top - h - 6)
            : below;
      placedTop = top;
      const left = Math.min(window.innerWidth - width - 8, Math.max(8, a.right - width));
      setPos((p) => (p && p.left === left && p.top === top ? p : { left, top }));
    };
    place();
    // Content that grows while open (e.g. the ModEditor revealing shape +
    // rate after a source pick) must not run off the bottom of the window.
    const ro = new ResizeObserver(place);
    ro.observe(el);
    return () => ro.disconnect();
  }, [anchor, width, covering]);

  useEffect(() => {
    const h = (e: PointerEvent) => {
      const t = e.target as Node;
      // Laid over a column, the tile it came from is outside too.
      if (ref.current?.contains(t) || (!covering && anchor?.contains(t))) return;
      // A right-click menu (or popover) opened from inside this one is portalled to
      // <body>, so it's "outside" too. Closing here would unmount it mid-press and
      // its item's click would never fire (the effect picker's Delete / Rename / Move).
      if ((t as Element).closest?.('[data-popover], [data-over-popovers]')) return;
      if (keepOpenWithin && (t as Element).closest?.(keepOpenWithin)) return;
      onClose();
    };
    const k = (e: KeyboardEvent) => e.key === 'Escape' && !document.querySelector('[data-over-popovers]') && onClose();
    window.addEventListener('pointerdown', h, true);
    window.addEventListener('keydown', k);
    return () => {
      window.removeEventListener('pointerdown', h, true);
      window.removeEventListener('keydown', k);
    };
  }, [onClose, anchor, keepOpenWithin, covering]);

  return createPortal(
    <div
      ref={ref}
      // ui/media/modalState.ts: an open popover gets Esc before the modal under it.
      data-popover=""
      style={{ width: pos?.width ?? width, height: pos?.height, left: pos?.left ?? -9999, top: pos?.top ?? -9999 }}
      className={`fixed z-[60] rounded-lg border ${frame} bg-raised shadow-[0_16px_48px_rgba(0,0,0,.6)] p-2.5 ${covering ? 'flex flex-col [&>*]:min-h-0' : ''}`}
    >
      {children}
    </div>,
    document.body
  );
}
