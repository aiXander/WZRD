// The Show room's ↶ Undo + its history list (state/history.ts): draft scene
// edits and the draft's pins / mixer moves. The list is
// newest on top: applied entries, then the undone ones (dimmed, redo-able), and
// a click on any row jumps the draft to just after it.

import { useRef, useState } from 'react';
import { jumpTo, redo, undo, useHistory, type HistoryEntry } from '../state/history';
import { Popover } from '../ui/Popover';
import { Btn } from '../ui/primitives';

export function HistoryButton() {
  const { past, future } = useHistory();
  const [open, setOpen] = useState(false);
  const anchor = useRef<HTMLSpanElement | null>(null);
  const last = past.at(-1);
  if (!past.length && !future.length) return null;

  return (
    <span ref={anchor} className="inline-flex items-center gap-0.5">
      <Btn size="xs" tone="ghost" disabled={!last} onClick={() => undo()} title={last ? `Undo “${last.label}” (⌘Z)` : 'Nothing to undo'}>
        ↶ Undo
      </Btn>
      <Btn
        size="xs"
        tone="ghost"
        active={open}
        onClick={() => setOpen((o) => !o)}
        title={`Draft history: ${past.length} step${past.length === 1 ? '' : 's'}${future.length ? `, ${future.length} undone` : ''} (⇧⌘Z redoes)`}
      >
        ▾ {past.length}
      </Btn>
      {open && (
        <Popover anchor={anchor.current} onClose={() => setOpen(false)} width={340}>
          {/* font-sans: the portal lands in <body>, which is font-mono. */}
          <div className="font-sans text-xs">
            <div className="flex items-center justify-between mb-1.5 px-1">
              <span className="text-fg3">Draft history · newest first</span>
              <span className="flex gap-1">
                <Btn size="xs" tone="ghost" disabled={!past.length} onClick={() => undo()} title="⌘Z">
                  ↶
                </Btn>
                <Btn size="xs" tone="ghost" disabled={!future.length} onClick={() => redo()} title="⇧⌘Z">
                  ↷
                </Btn>
              </span>
            </div>
            <div className="max-h-[360px] overflow-y-auto flex flex-col">
              {[...future].map((e) => (
                <Row key={e.id} e={e} undone />
              ))}
              {[...past].reverse().map((e, i) => (
                <Row key={e.id} e={e} current={i === 0} />
              ))}
              <button
                className="text-left px-2 py-1 rounded hover:bg-panel2 text-fg3"
                onClick={() => jumpTo(0)}
                title="Undo every step in this list"
              >
                ⟲ Start of history
              </button>
            </div>
            <div className="text-fg3 mt-1.5 px-1 leading-snug">
              Undo changes the draft and its dials only — the wall changes on TAKE. Groups, region names and decks aren’t in here.
            </div>
          </div>
        </Popover>
      )}
    </span>
  );
}

function Row({ e, undone, current }: { e: HistoryEntry; undone?: boolean; current?: boolean }) {
  return (
    <button
      onClick={() => jumpTo(e.id)}
      title={undone ? 'Redo up to here' : 'Go back to just after this step'}
      className={
        'text-left px-2 py-1 rounded hover:bg-panel2 flex items-baseline gap-2 ' +
        (undone ? 'text-fg3 italic' : current ? 'text-fg font-semibold' : 'text-fg2')
      }
    >
      <span className="w-3 shrink-0">{current ? '▸' : ''}</span>
      <span className="truncate flex-1">{e.label}</span>
      <span className="num text-fg3 shrink-0">{ago(e.at)}</span>
    </button>
  );
}

function ago(t: number): string {
  const s = Math.round((Date.now() - t) / 1000);
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.round(s / 60)}m`;
  return `${Math.round(s / 3600)}h`;
}
