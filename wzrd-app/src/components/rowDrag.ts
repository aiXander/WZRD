// Drag a row to reorder a list. Pointer events, not HTML5 drag-and-drop: the shell's
// native drag-drop swallows in-page drops (see `ui/media/pathDrag.ts`). Move past
// 5 px and the drag is on; a release drops the row, Esc cancels. Two looks:
// - the deck rows (reorder the layers): the row dims and an insertion line follows
//   the cursor between the other rows;
// - the FX chain lists (a layer's effects, the master effects; `lift`): the row lifts
//   and follows the cursor, the others slide aside to show where it lands, and a
//   release settles it into the gap. Rows of one height, in a column.
//
// Deck rows: press on a header's grip (its name and "lights" lines, `[data-row-grip]`,
// buttons excluded); a release moves the layer (`actions.ts::moveLayer`, the draft's
// order, which is the rows' order; it never arms TAKE). Dormant, wall-only and
// Unassigned rows don't move: the draft has no layer to place.

import { flushSync } from 'react-dom';
import { moveLayer } from '../state/actions';
import { rowLayer } from '../state/decks';
import { parseScene } from '../state/scene';
import { useStore } from '../state/store';
import { swallowNextClick } from '../ui/trackPointer';

const THRESHOLD = 5;
/** The list scrolls while the cursor is this close to its top or bottom. */
const SCROLL_EDGE = 32;
const SCROLL_SPEED = 12;
/** A lifted row's neighbours slide aside, and the row settles into its gap, this fast. */
const SLIDE_MS = 130;

/** Start a (potential) row drag from a pointerdown on a row header. */
export function startRowDrag(e: React.PointerEvent, layer: string) {
  const target = e.target as HTMLElement;
  if (!target.closest('[data-row-grip]') || target.closest('button, input, select, textarea')) return;
  const rowEl = (e.currentTarget as HTMLElement).closest<HTMLElement>('[data-deck-row]');
  const grid = rowEl?.closest<HTMLElement>('[data-deck-grid]');
  const draft = (parseScene(useStore.getState().sceneJson)?.layers ?? []).map((b) => b.id);
  if (!rowEl || !grid || !draft.includes(layer)) return;
  dragToReorder(e, {
    rowEl,
    // The draft's rows in grid order, without the dragged one.
    others: () =>
      [...grid.querySelectorAll<HTMLElement>('[data-deck-row]')]
        .map((el) => ({ el, id: rowLayer(el.dataset.deckRow ?? '') }))
        .filter((r): r is { el: HTMLElement; id: string } => r.id != null && r.id !== layer && draft.includes(r.id)),
    next: draft[draft.indexOf(layer) + 1] ?? null,
    onDrop: (before) => moveLayer(layer, before),
  });
}

/** Start a (potential) drag of `rowEl` from a pointerdown. `others`: the rows it can
 *  land between, in order, without itself; `next`: the id right after it now (null =
 *  it is last), so dropping where it is is no move; `onDrop(before)`: land it before
 *  that row, null = last. `lift`: the row follows the cursor and the others make room
 *  (else an insertion line). */
export function dragToReorder(
  e: React.PointerEvent,
  {
    rowEl,
    others,
    next,
    onDrop,
    lift = false,
  }: { rowEl: HTMLElement; others: () => { el: HTMLElement; id: string }[]; next: string | null; onDrop: (before: string | null) => void; lift?: boolean },
) {
  if (e.button !== 0 || e.shiftKey || e.metaKey || e.ctrlKey || e.altKey) return;
  const scroller = rowEl.closest<HTMLElement>('[data-drag-scroll]');
  const x0 = e.clientX;
  const y0 = e.clientY;
  let y = y0;
  let active = false;
  let line: HTMLDivElement | null = null;
  /** Where it would land: before that row, null = last, undefined = no move. */
  let before: string | null | undefined;
  let frame = 0;
  // Lifted: how far the row and each neighbour sit from their place in the list
  // (`getBoundingClientRect` includes it), the cursor's hold on the row, and a row's pitch.
  let dy = 0;
  const shifts = new Map<HTMLElement, number>();
  let grab = 0;
  let pitch = 0;

  const placeLine = () => {
    const rows = others();
    let at: { el: HTMLElement; edge: 'top' | 'bottom' } | null = null;
    before = null;
    for (const r of rows) {
      const box = r.el.getBoundingClientRect();
      if (y < box.top + box.height / 2) {
        before = r.id;
        at = { el: r.el, edge: 'top' };
        break;
      }
    }
    if (before === null && rows.length) at = { el: rows[rows.length - 1].el, edge: 'bottom' };
    // Dropping where it is is no move.
    if (before === next) before = undefined;
    if (!line) return;
    if (before === undefined || !at) {
      line.style.display = 'none';
      return;
    }
    const box = at.el.getBoundingClientRect();
    line.style.display = 'block';
    line.style.left = `${box.left}px`;
    line.style.width = `${box.width}px`;
    line.style.top = `${(at.edge === 'top' ? box.top : box.bottom) - 1}px`;
  };

  const slide = (el: HTMLElement, to: number) => {
    if ((shifts.get(el) ?? 0) === to) return;
    shifts.set(el, to);
    el.style.transform = to ? `translateY(${to}px)` : '';
  };

  /** The row under the cursor, the rows it passed one pitch aside (a list place each). */
  const placeLift = () => {
    const box = rowEl.getBoundingClientRect();
    const top = box.top - dy;
    const centre = y - grab + box.height / 2;
    let first = top;
    let last = top;
    before = null;
    for (const r of others()) {
      const b = r.el.getBoundingClientRect();
      const t = b.top - (shifts.get(r.el) ?? 0);
      first = Math.min(first, t);
      last = Math.max(last, t);
      const lands = centre < t + b.height / 2;
      if (lands && before === null) before = r.id;
      slide(r.el, t < top ? (lands ? pitch : 0) : lands ? 0 : -pitch);
    }
    if (before === next) before = undefined;
    dy = Math.min(last, Math.max(first, y - grab)) - top;
    rowEl.style.transform = `translateY(${dy}px)`;
  };

  const place = lift ? placeLift : placeLine;

  const start = () => {
    active = true;
    document.body.style.cursor = 'grabbing';
    if (!lift) {
      line = document.createElement('div');
      line.style.cssText = 'position:fixed;z-index:100;height:2px;border-radius:1px;pointer-events:none;background:rgb(var(--deck));display:none';
      document.body.appendChild(line);
      rowEl.style.opacity = '0.45';
      return;
    }
    const box = rowEl.getBoundingClientRect();
    grab = y0 - box.top;
    const tops = others().map((r) => r.el.getBoundingClientRect().top);
    const near = tops.find((t) => t > box.top) ?? tops.filter((t) => t < box.top).pop();
    pitch = near == null ? box.height : Math.abs(near - box.top);
    for (const r of others()) r.el.style.transition = `transform ${SLIDE_MS}ms ease`;
    rowEl.style.zIndex = '5';
    rowEl.style.boxShadow = '0 6px 18px rgb(0 0 0 / 0.55)';
  };

  const scroll = () => {
    frame = 0;
    if (!active || !scroller) return;
    const box = scroller.getBoundingClientRect();
    const d = y < box.top + SCROLL_EDGE ? -SCROLL_SPEED : y > box.bottom - SCROLL_EDGE ? SCROLL_SPEED : 0;
    if (!d) return;
    const was = scroller.scrollTop;
    scroller.scrollTop += d;
    if (scroller.scrollTop === was) return;
    place();
    frame = requestAnimationFrame(scroll);
  };

  const move = (ev: PointerEvent) => {
    y = ev.clientY;
    if (!active) {
      if (Math.hypot(ev.clientX - x0, ev.clientY - y0) < THRESHOLD) return;
      start();
    }
    place();
    if (!frame) frame = requestAnimationFrame(scroll);
  };

  const end = () => {
    window.removeEventListener('pointermove', move);
    window.removeEventListener('pointerup', up);
    window.removeEventListener('pointercancel', cancel);
    window.removeEventListener('keydown', key, true);
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    document.body.style.cursor = '';
  };

  /** The rows back as the list lays them out. */
  const clear = () => {
    line?.remove();
    for (const el of [rowEl, ...shifts.keys(), ...others().map((r) => r.el)]) {
      el.style.transition = '';
      el.style.transform = '';
    }
    rowEl.style.opacity = '';
    rowEl.style.zIndex = '';
    rowEl.style.boxShadow = '';
  };

  const up = () => {
    const was = active;
    const to = before;
    end();
    if (!was) return;
    swallowNextClick();
    if (!lift) {
      clear();
      if (to !== undefined) onDrop(to);
      return;
    }
    // Settle into the gap the others left (or back home), then hand over to the list:
    // the move renders before the offsets go, so no row jumps back for a frame.
    const passed = [...shifts.values()].filter(Boolean);
    if (to === undefined) for (const el of shifts.keys()) slide(el, 0);
    rowEl.style.transition = `transform ${SLIDE_MS}ms ease`;
    rowEl.style.transform = `translateY(${to === undefined ? 0 : -Math.sign(passed[0] ?? 0) * passed.length * pitch}px)`;
    window.setTimeout(() => {
      if (to !== undefined) flushSync(() => onDrop(to));
      clear();
    }, SLIDE_MS);
  };

  const cancel = () => {
    before = undefined;
    up();
  };

  const key = (ev: KeyboardEvent) => {
    if (ev.key !== 'Escape' || !active) return;
    ev.stopPropagation();
    ev.preventDefault();
    cancel();
  };

  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', up);
  window.addEventListener('pointercancel', cancel);
  window.addEventListener('keydown', key, true);
}
