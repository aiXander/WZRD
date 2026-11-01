// The app's one right-click handler. WebKit's own menu is useless in the shell
// ("Open Image in New Window" and "Download Image" do nothing in a webview), so
// it never opens, except where it earns its place: text fields and selected text.
//
// Tag an element and it gets a menu, with no per-tile handler or state:
//   data-folder-path={absolute dir}   Open this folder · Copy full path
//   data-media-path={absolute file}   Open · Show in file browser · Copy full path
// A component with its own menu calls preventDefault in React's onContextMenu,
// which runs before this window-level listener, so it wins.

import { useCallback, useEffect, useState } from 'react';
import { openInOs } from '../api/hub';
import { useStudio } from '../state/studio';
import { useStore } from '../state/store';
import { ContextMenu, type MenuItem } from './ContextMenu';
import { copyPaths } from './media/copyPath';

const NATIVE_MENU_OK = 'input, textarea, [contenteditable=""], [contenteditable="true"], .monaco-editor';

const os = (path: string, reveal: boolean) =>
  openInOs(path, reveal).catch((e) => useStore.getState().toast(`${e}`, 'bad'));

function folderItems(path: string): MenuItem[] {
  return [
    { label: 'Open this folder', onClick: () => os(path, false) },
    { label: 'Copy full path', onClick: () => copyPaths([path]) },
  ];
}

function mediaItems(path: string): MenuItem[] {
  // Same rule as a tile's ⧉ button: a selected file copies the whole selection.
  const selected = useStudio.getState().selected;
  const paths = selected.includes(path) ? selected : [path];
  return [
    { label: 'Open', title: 'Open in its default app', onClick: () => os(path, false) },
    { label: 'Show in file browser', onClick: () => os(path, true) },
    'separator',
    { label: paths.length > 1 ? `Copy ${paths.length} full paths` : 'Copy full path', onClick: () => copyPaths(paths) },
  ];
}

export function AppContextMenu() {
  const [menu, setMenu] = useState<{ x: number; y: number; items: MenuItem[] } | null>(null);
  const close = useCallback(() => setMenu(null), []);

  useEffect(() => {
    const onContextMenu = (e: MouseEvent) => {
      if (e.defaultPrevented) return;
      const target = e.target instanceof Element ? e.target : null;
      if (target?.closest(NATIVE_MENU_OK) || window.getSelection()?.toString()) return;
      e.preventDefault();
      const tagged = target?.closest<HTMLElement>('[data-media-path], [data-folder-path]');
      const { mediaPath, folderPath } = tagged?.dataset ?? {};
      const items = mediaPath ? mediaItems(mediaPath) : folderPath ? folderItems(folderPath) : null;
      setMenu(items && { x: e.clientX, y: e.clientY, items });
    };
    window.addEventListener('contextmenu', onContextMenu);
    return () => window.removeEventListener('contextmenu', onContextMenu);
  }, []);

  return menu && <ContextMenu x={menu.x} y={menu.y} items={menu.items} onClose={close} />;
}
