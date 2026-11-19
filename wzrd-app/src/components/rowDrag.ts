// Drag a row to reorder a list. Pointer events, not HTML5 drag-and-drop: the shell's
// native drag-drop swallows in-page drops (see `ui/media/pathDrag.ts`). Move past
// 5 px: the row dims and an insertion line follows the cursor between the other
// rows; a release drops it there. Esc cancels. Used by the deck rows (reorder the
// layers) and the FX chain lists (a layer's effects, the master effects).
//
// Deck rows: press on a header's grip (its name and "lights" lines, `[data-row-grip]`,
// buttons excluded); a release moves the layer (`actions.ts::moveLayer`, the draft's
// order, which is the rows' order; it never arms TAKE). Dormant, wall-only and
// Unassigned rows don't move: the draft has no layer to place.

import { moveLayer } from '../state/actions';
import { rowLayer } from '../state/decks';
import { parseScene } from '../state/scene';
import { useStore } from '../state/store';
import { swallowNextClick } from '../ui/trackPointer';

const THRESHOLD = 5;
/** The list scrolls while the cursor is this close to its top or bottom. */
const SCROLL_EDGE = 32;
const SCROLL_SPEED = 12;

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
 *  that row, null = last. */
export function dragToReorder(
  e: React.PointerEvent,
  { rowEl, others, next, onDrop }: { rowEl: HTMLElement; others: () => { el: HTMLElement; id: string }[]; next: string | null; onDrop: (before: string | null) => void },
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

  const place = () => {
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

  const scroll = () => {
    frame = 0;
    if (!active || !scroller) return;
    const box = scroller.getBoundingClientRect();
    const dy = y < box.top + SCROLL_EDGE ? -SCROLL_SPEED : y > box.bottom - SCROLL_EDGE ? SCROLL_SPEED : 0;
    if (!dy) return;
    const was = scroller.scrollTop;
    scroller.scrollTop += dy;
    if (scroller.scrollTop === was) return;
    place();
    frame = requestAnimationFrame(scroll);
  };

  const move = (ev: PointerEvent) => {
    y = ev.clientY;
    if (!active) {
      if (Math.hypot(ev.clientX - x0, ev.clientY - y0) < THRESHOLD) return;
      active = true;
      line = document.createElement('div');
      line.style.cssText = 'position:fixed;z-index:100;height:2px;border-radius:1px;pointer-events:none;background:rgb(var(--deck));display:none';
      document.body.appendChild(line);
      rowEl.style.opacity = '0.45';
      document.body.style.cursor = 'grabbing';
    }
    place();
    if (!frame) frame = requestAnimationFrame(scroll);
  };

  const end = () => {
    window.removeEventListener('pointermove', move);
    window.removeEventListener('pointerup', up);
    window.removeEventListener('pointercancel', end);
    window.removeEventListener('keydown', key, true);
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    line?.remove();
    rowEl.style.opacity = '';
    document.body.style.cursor = '';
  };

  const up = () => {
    const was = active;
    const to = before;
    end();
    if (!was) return;
    swallowNextClick();
    if (to !== undefined) onDrop(to);
  };

  const key = (ev: KeyboardEvent) => {
    if (ev.key !== 'Escape' || !active) return;
    ev.stopPropagation();
    ev.preventDefault();
    before = undefined;
    up();
  };

  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', up);
  window.addEventListener('pointercancel', end);
  window.addEventListener('keydown', key, true);
}
