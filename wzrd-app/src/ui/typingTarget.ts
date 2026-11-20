// "The key went to a text field": room and viewer key handlers on `window`
// stand down for these (inputs, text areas, selects, contenteditable, the
// shader editor), so typing never scores, nudges or steps anything.

const FIELDS = 'input, textarea, select, [contenteditable]:not([contenteditable="false"]), .monaco-editor';

export function isTypingTarget(t: EventTarget | null): boolean {
  return !!(t as Element | null)?.closest?.(FIELDS);
}

/** Inputs that hold no text: a ⌘ shortcut (⌘A, ⌘C) on them belongs to the room, not the field. */
const TEXTLESS = new Set(['range', 'checkbox', 'radio', 'button', 'submit', 'reset', 'color', 'file']);

/** The narrower test for ⌘A / ⌘C: only fields with text to select or copy keep them.
 *  A slider or dropdown keeps focus after use, and must not swallow the room's ⌘A. */
export function isTextTarget(t: EventTarget | null): boolean {
  if (!isTypingTarget(t)) return false;
  const el = t as Element;
  if (el instanceof HTMLSelectElement) return false;
  return !(el instanceof HTMLInputElement && TEXTLESS.has(el.type));
}
