// Performance keyboard. Single keys, no modifiers for the things you do
// mid-set (a laptop on a dark stand, one hand on the trackpad). Ignored while
// typing in any field or the code editor.
//
// The Show room's keys walk the deck with the eyes on the stage (show-room D8,
// D11): ←/→ step the tile cursor along its row and CUE each tile, Enter FIREs it,
// ⌫ cuts it from the deck, ↑/↓ change row (aiming its layer: rows are layers), 1–9
// fire slot N of the row, ⌥1–9 cue it. T = TAKE, ⇧T = CLEAR. P re-takes the cursor
// tile's thumbnail from its layer, U the one the aimed row plays now. M (■ stop the row) and [ ]
// (opacity) act on the aimed layer, on the aimed leg. ⌘N opens "+ New layer".

import { call, IN_TAURI } from '../api/transport';
import { useEffect } from 'react';
import {
  aimRow,
  bakeDesignPins,
  clearCues,
  clearSelection,
  cueSlot,
  deleteLayerOnHands,
  fireSlot,
  flash,
  legSceneJson,
  toggleFreeze,
  mixOf,
  resyncBeat,
  setOpacity,
  stopLayer,
  take,
  tapTempo,
  toggleBlackout,
} from './actions';
import { clipsByLayer } from './clips';
import { clearSlotSelection, cursorTile, cutCursorTile, deckShortcut, gridFocused, layerRow, nthTile, rowLayer, stepCursor, stepCursorRow, trackGridFocus, undoRemoveSlots, type CursorTile } from './decks';
import { redo, undo } from './history';
import { flushScene } from './sceneCommit';
import { useStore, type Route } from './store';
import { openNewLayer } from './targetPicker';
import { retakePlayingThumbnail, retakeTileThumbnail } from './tileThumbnail';
import { modalOpen } from '../ui/media/modalState';
import { isTypingTarget } from '../ui/typingTarget';

const typing = (e: KeyboardEvent) => isTypingTarget(e.target);

// ⌘0 Studio · ⌘1 Show = the tab bar; ⌘3/⌘4 = the ⚙ menu's rooms. (⌘2 was Live:
// it lands in Show too, so old muscle memory still gets there.)
const ROUTE_KEYS: Record<string, Route> = {
  '0': 'studio',
  '1': 'show',
  '2': 'show',
  '3': 'align',
  '4': 'debug',
};

/** The single keys that act again while held. */
const REPEATS = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '[', ']']);

/** Does `t`'s row play its tile on this leg? */
function plays(t: CursorTile, leg: 'design' | 'live'): boolean {
  const layer = rowLayer(t.row);
  return !!t.slot && !!layer && (clipsByLayer(legSceneJson(leg))[layer] ?? []).includes(t.slot.path);
}

/** CUE the tile the cursor landed on (in place of the row's last cue); one the
 *  draft plays already just takes the aim (`cueSlot`: a cue never removes). */
function cueTile(t: CursorTile | null) {
  if (!t?.slot || !rowLayer(t.row)) return;
  cueSlot(t.slot, t.row, plays(t, 'design'));
}

/** FIRE it; one on the wall already stays there (Enter never stops a tile). */
function fireTile(t: CursorTile | null) {
  if (!t?.slot || !rowLayer(t.row)) return;
  if (!plays(t, 'live')) return fireSlot(t.slot, t.row, false);
  useStore.getState().setAim('wall');
  aimRow(t.row);
}

/** The row the number keys play on: the cursor's, else the aimed layer's. */
function aimedRow(): string | null {
  const st = useStore.getState();
  return cursorTile()?.row ?? (st.selectedLayerId ? layerRow(st.selectedLayerId) : null);
}

export function useShortcuts() {
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      // ⌃⌘F: the operator window's simple fullscreen (output.rs
      // `guard_operator_window`). The View menu item owns the same shortcut;
      // whichever of the two gets the key swallows it. Before the modal gate:
      // it is the only way out with the title bar hidden.
      if (e.metaKey && e.ctrlKey && e.key.toLowerCase() === 'f') {
        e.preventDefault();
        if (IN_TAURI) void call('operator_fullscreen_toggle');
        return;
      }
      // A modal / lightbox owns the keyboard (show-setup G11): digits there
      // must not fire tiles, T must not TAKE, ⌘1 must not switch rooms
      // under a dialog.
      if (modalOpen()) return;
      const st = useStore.getState();
      const show = st.route === 'show';
      if (e.metaKey || e.ctrlKey) {
        if (ROUTE_KEYS[e.key]) {
          e.preventDefault();
          st.setRoute(ROUTE_KEYS[e.key]);
        } else if (e.key === 's' && !typing(e)) {
          e.preventDefault();
          bakeDesignPins();
          flushScene();
          st.toast('Draft saved to scene.json', 'ok');
        } else if ((e.key === 'z' || e.key === 'Z') && !typing(e) && show) {
          // ⌘Z / ⇧⌘Z = undo / redo the last draft edit (history.ts). Draft only:
          // the wall changes on TAKE or a fire, never here. Typing fields keep their own.
          e.preventDefault();
          // A tile removed from the deck since comes back first (decks.ts).
          if (!e.shiftKey && undoRemoveSlots()) return;
          const done = e.shiftKey ? redo() : undo();
          if (!done) st.toast(e.shiftKey ? 'Nothing to redo' : 'Nothing to undo in the draft', 'info', { ms: 1500 });
          else if (st.aim === 'wall') st.toast('Undo changed the draft (your cues), not the wall', 'info', { ms: 2500 });
        } else if ((e.key === 'n' || e.key === 'N') && !typing(e) && show) {
          // ⌘N: "New layer", anchored on the aimed (else the last) row header.
          e.preventDefault();
          openNewLayer();
        } else if (!typing(e) && show && deckShortcut(e)) {
          // ⌘A/⌘C/⌘X/⌘V/⌘⌫ on deck clips, while the last click was on the deck grid.
          e.preventDefault();
        }
        return;
      }
      if (typing(e)) return;
      // A held key repeats: one press is one act. Held B or Z would strobe the
      // blackout / freeze, held T re-TAKE, held Tab tap 400 bpm, held ⌫ delete row
      // after row. Only stepping keys and the opacity nudge repeat.
      if (e.repeat && !REPEATS.has(e.key)) {
        if (e.key === 'Tab' || e.key === 'Backspace' || e.key === 'Delete') e.preventDefault();
        return;
      }
      if (e.key === 'Escape') {
        // An open popover takes this Esc alone (its own listener closes it), as in
        // ui/media/modalState.ts; the next one reaches the list below.
        if (document.querySelector('[data-popover]')) return;
        // Help, then the deck selection, then the aimed layer.
        if (st.showHelp) st.setShowHelp(false);
        else if (clearSlotSelection()) return;
        else if (show) clearSelection();
        return;
      }
      if (e.key === '?') {
        st.setShowHelp(!st.showHelp);
        return;
      }
      if (e.key === 'Tab') {
        e.preventDefault();
        tapTempo();
        return;
      }
      if (e.key === '`') return resyncBeat();
      if (st.route === 'align') return; // arrows/keys belong to the warp canvas
      // Studio's single keys (score digits, T tag, M move, ⌫ delete, arrows)
      // are its own (routes/Studio.tsx) — never TAKE / mute / layer delete.
      if (st.route === 'studio') return;
      switch (e.key) {
        case 'b':
        case 'B':
          return toggleBlackout();
        case 'f':
        case 'F':
          if (!e.repeat) flash(true);
          return;
        case 'z':
        case 'Z':
          return toggleFreeze();
      }
      // The rest is the Show room's: TAKE, the aimed layer, the deck cursor.
      if (!show) return;
      const sel = st.selectedLayerId;
      const digit = /^Digit([1-9])$/.exec(e.code)?.[1];
      if (digit && !e.shiftKey) {
        const row = aimedRow();
        const t = row ? nthTile(row, Number(digit)) : null;
        return e.altKey ? cueTile(t) : fireTile(t);
      }
      switch (e.key) {
        case 't':
        case 'T':
          // By the shift key, not the letter's case: caps lock must not turn TAKE into CLEAR.
          return void (e.shiftKey ? clearCues() : take());
        case 'p':
        case 'P': {
          // The cursor's tile gets this frame of its layer as its picture.
          const t = cursorTile();
          if (t?.slot) void retakeTileThumbnail(t.slot, t.row);
          return;
        }
        case 'u':
        case 'U':
          // The tile the aimed row plays now (wall first) gets this frame as its picture.
          return retakePlayingThumbnail(aimedRow());
        case 'm':
        case 'M':
          // The row header's ■: stop what the aimed row plays, faded over the CLIP master.
          if (sel) stopLayer(sel);
          return;
        case '[':
        case ']':
          if (sel) setOpacity(sel, Math.min(1, Math.max(0, mixOf(sel).opacity + (e.key === ']' ? 0.1 : -0.1))));
          return;
        case 'Delete':
        case 'Backspace':
          e.preventDefault();
          // On the grid: cut the cursor's tile. Elsewhere: delete the aimed layer, only
          // while it's a cue (actions.ts::deleteLayerOnHands).
          if (gridFocused()) void cutCursorTile();
          else if (sel) void deleteLayerOnHands(sel);
          return;
        case 'ArrowLeft':
        case 'ArrowRight':
          e.preventDefault();
          return cueTile(stepCursor(e.key === 'ArrowRight' ? 1 : -1));
        case 'Enter':
          // A focused button elsewhere keeps its own Enter; on the deck grid Enter fires.
          if (!gridFocused() && (e.target as HTMLElement | null)?.closest?.('button, a, [role="switch"]')) return;
          e.preventDefault();
          return fireTile(cursorTile());
        case 'ArrowUp':
        case 'ArrowDown': {
          e.preventDefault();
          const t = stepCursorRow(e.key === 'ArrowDown' ? 1 : -1);
          if (t) aimRow(t.row);
          return;
        }
      }
    }
    function onKeyUp(e: KeyboardEvent) {
      // Not gated by modalOpen(): a flash held when a modal opened must still release.
      if (e.key === 'f' || e.key === 'F') flash(false);
    }
    window.addEventListener('keydown', onKey);
    window.addEventListener('keyup', onKeyUp);
    const untrack = trackGridFocus();
    return () => {
      untrack();
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, []);
}
