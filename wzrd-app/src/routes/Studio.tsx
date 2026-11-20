// Studio — where content is made, browsed and labelled (studio plan A2).
//
//   ┌ roots + folder tree │ folder grid (static thumbs, badges, job tiles) │ monitor + record ┐
//   └──────────────── style tray (the hub selection) · target folder ─────────────────────────┘
//
// Renders started from here (or by an agent reading `studio_selection()`)
// land in the target folder — a fixed folder picked on the tray's "Renders
// land in" card; browsing doesn't change it. The focused tile (click or
// arrows) shows in the monitor. Keys (only while no input has focus):
// arrows move (↑ ↓ by one grid row; ⇧ extends), 0–9 score (− clears),
// T tag, N note, M move, D send to a deck (DeckSend.tsx), ⌘A all, ⌘C copy for a deck, U upscale
// the selected TextureFlow drafts (state/drafts.ts), Space / F / Enter
// full-screen (ui/media/Lightbox over the folder; Space again or Esc
// closes, arrows step through the folder there and the monitor follows),
// ⌫ delete media (to the trash for 30 min, Undo in the toast; records are
// kept; a multi-selection needs a second ⌫ within 2 s), ⇧⌫ Delete from disk…
// (DeleteFromDiskDialog: the files with or without their .mp4 / .mov pair), Esc deselects.
// Every key is off while a modal / lightbox is open (show-setup G11) — the
// Lightbox handles its own.
// Under the grid: the render queue (Modal + Local lanes, RenderQueue.tsx),
// shown / hidden by the grid header's Queue button (remembered per machine).
// No telemetry subscriptions here — the only engine use is the monitor's
// `preview.file`.

import { useEffect, useRef, useState } from 'react';
import { Pane, Split } from '../ui/layoutSplit';
import { FolderTree } from '../components/studio/FolderTree';
import { MediaGrid } from '../components/studio/MediaGrid';
import { gridColumns } from '../components/studio/gridColumns';
import { Monitor } from '../components/studio/Monitor';
import { RecordPanel } from '../components/studio/RecordPanel';
import { RenderPanel } from '../components/studio/RenderPanel';
import { RenderQueue } from '../components/studio/RenderQueue';
import { upscaleDrafts } from '../state/drafts';
import { setQueueOpen, useQueue } from '../state/renderQueue';
import { StyleTray } from '../components/studio/StyleTray';
import { KeyPrompt, type PromptKind } from '../components/studio/KeyPrompt';
import { Lightbox } from '../ui/media/Lightbox';
import { modalOpen } from '../ui/media/modalState';
import { isTextTarget, isTypingTarget } from '../ui/typingTarget';
import { TRASH_MINUTES, softDelete } from '../ui/media/trash';
import { toMediaRef } from '../ui/media/types';
import { Btn, Seg } from '../ui/primitives';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';
import { DeckSend, openDeckSend } from '../components/studio/DeckSend';
import { DeleteFromDiskDialog } from '../components/DeleteFromDiskDialog';
import { copyFiles } from '../state/decks';
import { useHub, useJobsFeed } from '../state/hub';
import {
  clickItem,
  deleteMedia,
  lastDir,
  loadSelection,
  moveFocus,
  openDir,
  refreshListing,
  selectAllVisible,
  setScore,
  targets,
  useStudio,
  visibleItems,
} from '../state/studio';

const POLL_MS = 2000;
const TAB_KEY = 'wzrd.studio.side';

type SideTab = 'record' | 'render';

/** Under the monitor: the focused item's record + labels, or the Render
 *  panel (R1). The choice is a per-machine convenience (localStorage). */
function SideTabs({ onPrompt }: { onPrompt: (k: PromptKind) => void }) {
  const [tab, pick] = useStoredChoice<SideTab>(TAB_KEY, 'record', oneOf<SideTab>('record', 'render'));
  return (
    <div className="flex-1 min-h-0 flex flex-col gap-1.5">
      <Seg<SideTab>
        value={tab}
        onChange={pick}
        options={[
          { id: 'record', label: 'Label' },
          { id: 'render', label: 'Render' },
        ]}
      />
      {tab === 'record' ? (
        <RecordPanel onPrompt={onPrompt} />
      ) : (
        <section className="flex-1 min-h-0 border border-line rounded-lg bg-panel">
          <RenderPanel />
        </section>
      )}
    </div>
  );
}

export function Studio() {
  const hubState = useHub((s) => s.status?.state);
  const mediaRoot = useHub((s) => s.status?.media_root);
  const dir = useStudio((s) => s.dir);
  const [prompt, setPrompt] = useState<PromptKind | null>(null);
  const queueOpen = useQueue((s) => s.open);
  const deckSend = useStudio((s) => s.deckSend);
  const diskDelete = useStudio((s) => s.diskDelete);
  const armedDelete = useRef<number>(0);
  useJobsFeed();

  // First open: the last folder, else the library home.
  useEffect(() => {
    if (!dir && mediaRoot) openDir(lastDir() ?? mediaRoot);
  }, [dir, mediaRoot]);

  // A1: poll the open folder every 2 s, only while Studio is mounted.
  useEffect(() => {
    if (!dir) return;
    const t = setInterval(refreshListing, POLL_MS);
    return () => clearInterval(t);
  }, [dir]);

  useEffect(() => {
    if (hubState === 'up') {
      loadSelection();
      refreshListing();
    }
  }, [hubState]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.altKey || prompt || modalOpen()) return;
      if (e.metaKey || e.ctrlKey) {
        // ⌘A: everything the filters show. ⌘C: the selection onto the deck clipboard
        // (⌘V in a deck pastes it); selected text keeps the system's copy. ⌘⌫: Delete
        // from disk… (like ⇧⌫). Only text fields keep these keys: a slider or dropdown
        // still focused after use doesn't.
        if (isTextTarget(e.target)) return;
        const k = e.key.toLowerCase();
        if ((e.key === 'Backspace' || e.key === 'Delete') && targets().length) {
          e.preventDefault();
          useStudio.setState({ diskDelete: targets().map((i) => i.path), deleteArmed: 0 });
        } else if (k === 'a') {
          e.preventDefault();
          selectAllVisible();
        } else if (k === 'c' && targets().length && !window.getSelection()?.toString()) {
          e.preventDefault();
          void copyFiles(targets().map((t) => t.path));
        }
        return;
      }
      if (isTypingTarget(e.target)) return;
      const st = useStudio.getState();
      const cols = gridColumns();
      const digit = /^Digit([0-9])$/.exec(e.code)?.[1];
      if (digit && !e.shiftKey) {
        e.preventDefault();
        setScore(targets(), Number(digit));
        return;
      }
      switch (e.key) {
        case 'ArrowLeft':
          e.preventDefault();
          return moveFocus(-1, e.shiftKey);
        case 'ArrowRight':
          e.preventDefault();
          return moveFocus(1, e.shiftKey);
        case 'ArrowUp':
          e.preventDefault();
          return moveFocus(-cols, e.shiftKey);
        case 'ArrowDown':
          e.preventDefault();
          return moveFocus(cols, e.shiftKey);
        case ' ':
          if (!st.focus) return;
          e.preventDefault();
          // A just-clicked button would also fire on Space's keyup.
          if (document.activeElement instanceof HTMLButtonElement) document.activeElement.blur();
          useStudio.setState({ lightbox: st.focus });
          return;
        case '-':
          return void setScore(targets(), null);
        case 't':
        case 'T':
          e.preventDefault();
          return setPrompt('tag');
        case 'n':
        case 'N':
          e.preventDefault();
          return setPrompt('note');
        case 'd':
        case 'D':
          e.preventDefault();
          return openDeckSend();
        case 'm':
        case 'M':
          e.preventDefault();
          return setPrompt('move');
        case 'u':
        case 'U':
          e.preventDefault();
          return void upscaleDrafts(targets());
        case 'f':
        case 'F':
        case 'Enter':
          if (!st.focus) return;
          e.preventDefault();
          useStudio.setState({ lightbox: st.focus });
          return;
        case 'Escape':
          useStudio.setState({ selected: [] });
          return;
        case 'Delete':
        case 'Backspace': {
          e.preventDefault();
          const items = targets();
          if (!items.length) return;
          if (e.shiftKey) return useStudio.setState({ diskDelete: items.map((i) => i.path), deleteArmed: 0 });
          // One item: immediate. Several: press again within 2 s.
          if (items.length > 1 && Date.now() - armedDelete.current > 2000) {
            armedDelete.current = Date.now();
            useStudio.setState({ deleteArmed: items.length });
            return;
          }
          armedDelete.current = 0;
          useStudio.setState({ deleteArmed: 0 });
          deleteMedia(items);
          return;
        }
      }
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [prompt]);

  return (
    <div className="h-full flex flex-col p-2 gap-2 min-h-0">
      <Split id="studio.cols" dir="row" className="flex-1 min-h-0">
        <Pane id="tree" size="240px" min={180} label="Folders">
          <FolderTree />
        </Pane>
        <Pane id="grid" fill min={360} label="Folder">
          <Split id="studio.center" dir="col" className="h-full min-h-0" rearrange={false}>
            <Pane id="media" fill min={160} label="Folder">
              <MediaGrid />
            </Pane>
            {queueOpen && (
              <Pane id="queue" size="320px" min={120} label="Render queue">
                <RenderQueue onClose={() => setQueueOpen(false)} />
              </Pane>
            )}
          </Split>
        </Pane>
        <Pane id="side" size="400px" min={300} label="Monitor + record">
          <div className="h-full min-h-0 flex flex-col gap-2">
            <Monitor />
            <SideTabs onPrompt={setPrompt} />
          </div>
        </Pane>
      </Split>
      <StyleTray />
      {prompt && <KeyPrompt kind={prompt} onClose={() => setPrompt(null)} />}
      {deckSend && <DeckSend onClose={() => useStudio.setState({ deckSend: false })} />}
      {diskDelete && (
        <DeleteFromDiskDialog files={diskDelete.map((path) => ({ path }))} onClose={() => useStudio.setState({ diskDelete: null })} />
      )}
      <StudioLightbox />
    </div>
  );
}

/** Space / F / Enter / a tile's ⤢: the focused item full-screen, arrows over
 *  the folder's visible items with the grid's geometry (↑↓ = a row; the cursor
 *  and the monitor follow, so closing leaves them there). Space closes it again. */
function StudioLightbox() {
  const path = useStudio((s) => s.lightbox);
  const listing = useStudio((s) => s.listing);
  const scoreRange = useStudio((s) => s.scoreRange);
  const hidden = useStudio((s) => s.hidden);
  if (!path) return null;
  const items = visibleItems({ listing, scoreRange, hidden }).map(toMediaRef);
  const index = items.findIndex((m) => m.path === path);
  const close = () => useStudio.setState({ lightbox: null });
  return (
    <Lightbox
      items={items}
      index={Math.max(0, index)}
      onIndex={(i) => {
        const p = items[i]?.path;
        if (!p) return;
        useStudio.setState({ lightbox: p });
        clickItem(p, {});
      }}
      onClose={close}
      onSpace={close}
      rowStep={gridColumns}
      actions={(ref) => (
        <Btn
          size="sm"
          tone="danger"
          onClick={() => {
            const i = items.findIndex((m) => m.path === ref.path);
            const next = items[i + 1] ?? items[i - 1];
            useStudio.setState((s) => ({ lightbox: next?.path ?? null, monitor: s.monitor === ref.path ? null : s.monitor }));
            softDelete([ref.path], refreshListing).then(refreshListing);
          }}
          title={`Delete (to the trash — restorable for ${TRASH_MINUTES} min)`}
        >
          Delete
        </Btn>
      )}
    />
  );
}
