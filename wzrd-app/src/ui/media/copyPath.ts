// One-click "copy the full path" for library files: paste it straight into an
// agent ("turn this image into a shader"). Several paths = one per line.

import { useStore } from '../../state/store';

export async function copyText(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
    return;
  } catch {
    // Fall through: a webview that refuses the async API still allows execCommand in a click.
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.select();
  const ok = document.execCommand('copy');
  ta.remove();
  if (!ok) throw new Error('clipboard unavailable');
}

/** Copy text that is still being worked out (a file read, a hub call). WebKit only
 *  lets a click write the clipboard while the click is on the stack, so the write
 *  starts now, synchronously, with the text as a promise inside a ClipboardItem;
 *  call this before any await. Falls back to `copyText` where that is missing. */
export function copyTextLater(text: Promise<string>): Promise<void> {
  if (typeof ClipboardItem !== 'undefined' && navigator.clipboard?.write) {
    const blob = text.then((t) => new Blob([t], { type: 'text/plain' }));
    return navigator.clipboard.write([new ClipboardItem({ 'text/plain': blob })]);
  }
  return text.then(copyText);
}

export async function copyPaths(paths: string[]): Promise<void> {
  const toast = useStore.getState().toast;
  try {
    await copyText(paths.join('\n'));
    toast(paths.length === 1 ? `Copied path: ${paths[0]}` : `Copied ${paths.length} paths`, 'ok');
  } catch (e) {
    toast(`Copy failed: ${e}`, 'bad');
  }
}
