// One pointer gesture (a resize, a drag to reorder) followed to its end. The
// caller has already captured the pointer and set the page's cursor, if it wants
// either; the cursor goes back when the gesture ends.

/** `move` on every pointermove, then `done` once, on pointerup or pointercancel. */
export function trackPointer(move: (ev: PointerEvent) => void, done: () => void): void {
  const up = () => {
    window.removeEventListener('pointermove', move);
    window.removeEventListener('pointerup', up);
    window.removeEventListener('pointercancel', up);
    document.body.style.cursor = '';
    done();
  };
  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', up);
  window.addEventListener('pointercancel', up);
}

/** The click a drag ends with must not select / open / aim anything: swallow it. */
export function swallowNextClick(): void {
  const swallow = (ev: MouseEvent) => ev.stopPropagation();
  window.addEventListener('click', swallow, { capture: true, once: true });
  setTimeout(() => window.removeEventListener('click', swallow, { capture: true }), 0);
}
