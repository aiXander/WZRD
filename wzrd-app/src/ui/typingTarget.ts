// "The key went to a text field": room and viewer key handlers on `window`
// stand down for these (inputs, text areas, selects, contenteditable, the
// shader editor), so typing never scores, nudges or steps anything.

const FIELDS = 'input, textarea, select, [contenteditable]:not([contenteditable="false"]), .monaco-editor';

export function isTypingTarget(t: EventTarget | null): boolean {
  return !!(t as Element | null)?.closest?.(FIELDS);
}
