// "Delete from disk…" on a deck clip (its right-click panel) and on Studio's
// selection (its right-click dialog). On a deck, unlike ✕ / ⌘⌫, which only take
// the tile off the deck, this trashes the file itself — the file alone, or with
// the file it pairs with (a .mov's .mp4: the slot's `source`, or a same-name .mp4
// beside it; an .mp4's same-name .mov). That pair is the first choice and the
// default when it exists. Each choice shows the MB it frees. One click on
// Delete (or Enter: Delete is the default, ringed) does it, no second confirm: the files go to the hub's 30-min trash (a
// deck tile leaves its deck too), and the toast's Undo brings them back.

import { useEffect, useMemo, useRef, useState } from 'react';
import { libraryItems } from '../api/hub';
import { dropSlots, useDecks } from '../state/decks';
import { deleteMedia } from '../state/studio';
import { Modal } from '../ui/media/Modal';
import { TRASH_MINUTES, softDelete } from '../ui/media/trash';
import { Btn } from '../ui/primitives';

type OnDisk = { path: string; size: number | null };
/** A file to delete; `source` = the video a deck slot's clip was made from. */
export type DiskFile = { path: string; source?: string };

const baseName = (p: string) => p.split('/').pop() ?? p;
const ext = (p: string) => (p.match(/\.([^./]+)$/)?.[1] ?? '').toLowerCase();
const exts = (files: OnDisk[]) => [...new Set(files.map((f) => `.${ext(f.path)}`))].join(' + ');
const SHOWN = 4;

/** The files one pairs with: its source video, else a same-stem .mp4 (a clip) or .mov (an .mp4). */
function companions(f: DiskFile): string[] {
  const out = new Set<string>();
  if (f.source && f.source !== f.path) out.add(f.source);
  const stem = f.path.replace(/\.[^./]+$/, '');
  out.add(ext(f.path) === 'mp4' ? `${stem}.mov` : `${stem}.mp4`);
  return [...out];
}

function formatMb(bytes: number): string {
  const mb = bytes / 1e6;
  if (mb >= 1000) return `${(mb / 1000).toFixed(1)} GB`;
  return `${mb < 10 ? mb.toFixed(1) : mb.toFixed(0)} MB`;
}

function total(files: OnDisk[]): string {
  if (files.some((f) => f.size == null)) {
    const known = files.reduce((a, f) => a + (f.size ?? 0), 0);
    return known ? `≥ ${formatMb(known)}` : 'size unknown';
  }
  return formatMb(files.reduce((a, f) => a + (f.size ?? 0), 0));
}

/** `fromDeck`: the files are tiles of the active deck, which leave it too. Else
 *  (Studio) they only go to the trash, and decks holding them show them missing. */
export function DeleteFromDiskDialog({ files, fromDeck = false, onClose }: { files: DiskFile[]; fromDeck?: boolean; onClose: () => void }) {
  // The files as they stood on open: the deck re-reads every 2 s (new slot objects).
  const [want] = useState(files);
  const [mains, setMains] = useState<OnDisk[] | null>(null);
  const [extra, setExtra] = useState<OnDisk[] | null>(null);
  const [both, setBoth] = useState(false);
  const [busy, setBusy] = useState(false);
  // Decks with a tile on one of these files (on a deck: the others): it shows "missing" there afterwards.
  const doc = useDecks((d) => d.doc);
  const elsewhere = useMemo(() => {
    const paths = new Set(want.map((f) => f.path));
    return (doc?.decks ?? [])
      .filter((k) => !(fromDeck && k.name === doc?.active))
      .filter((k) => Object.values(k.rows).some((row) => row.some((s) => s && paths.has(s.path))))
      .map((k) => k.name);
  }, [doc, want, fromDeck]);

  useEffect(() => {
    let live = true;
    const own = want.map((f) => f.path);
    const others = [...new Set(want.flatMap(companions))].filter((p) => !own.includes(p));
    void libraryItems([...own, ...others]).then((items) => {
      if (!live) return;
      const onDisk = (r: (typeof items)[number]) => ({ path: r.path, size: r.size ?? null });
      const found = items.slice(0, own.length).filter((r) => r.exists).map(onDisk);
      const pairs = items.slice(own.length).filter((r) => r.exists).map(onDisk);
      setMains(found);
      setExtra(pairs);
      // Default: the files and their pairs together; the files alone only when no pair is there.
      setBoth(pairs.length > 0 || !found.length);
    });
    return () => {
      live = false;
    };
  }, [want]);

  const loading = mains == null || extra == null;
  const doomed = [...(mains ?? []), ...(both && extra ? extra : [])];
  const one = want.length === 1;

  const run = async () => {
    if (!doomed.length) return;
    setBusy(true);
    // Exactly the listed files (no sibling expansion), so the MB shown is what's freed.
    const paths = doomed.map((f) => f.path);
    if (fromDeck) {
      const putBack = await dropSlots(want.map((f) => f.path));
      const ok = await softDelete(paths, () => void putBack?.(), { siblings: false });
      if (!ok) await putBack?.();
    } else {
      await deleteMedia(doomed, { siblings: false });
    }
    onClose();
  };

  // Delete is the default: Enter confirms once the files are found (the ring and ↵ show it).
  const ready = !busy && !loading && doomed.length > 0;
  const confirm = useRef<(() => Promise<void>) | null>(null);
  confirm.current = ready ? run : null;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Enter' || e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
      // A focused button (Cancel, after a Tab) keeps its own Enter.
      if (e.target instanceof HTMLButtonElement) return;
      e.preventDefault();
      e.stopPropagation();
      void confirm.current?.();
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, []);

  const option = (on: boolean, label: string, list: OnDisk[], onPick: () => void, disabled = false) => (
    <label
      className={
        'flex items-start gap-2.5 rounded-lg border px-3 py-2 cursor-pointer ' +
        (disabled ? 'opacity-40 cursor-not-allowed ' : '') +
        (on ? 'border-bad/60 bg-bad/10' : 'border-line hover:border-line2')
      }
    >
      <input type="radio" className="mt-0.5 accent-[rgb(var(--bad))]" checked={on} disabled={disabled} onChange={onPick} />
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2">
          <span className="text-[12px] text-fg">{label}</span>
          <span className="flex-1" />
          <span className="num text-[11px] text-fg2">{list.length ? total(list) : '—'}</span>
        </div>
        {list.slice(0, SHOWN).map((f) => (
          <div key={f.path} className="num text-[10px] text-fg3 truncate" title={f.path}>
            {baseName(f.path)}
            {f.size != null ? ` · ${formatMb(f.size)}` : ''}
          </div>
        ))}
        {list.length > SHOWN && <div className="num text-[10px] text-fg4">+ {list.length - SHOWN} more</div>}
      </div>
    </label>
  );

  return (
    <Modal
      title="Delete from disk"
      onClose={onClose}
      closeOnBackdrop
      width={440}
      height="auto"
      footer={
        <>
          <div className="text-[10px] text-fg4">Trash, restorable for {TRASH_MINUTES} min (Undo on the toast)</div>
          <div className="flex-1" />
          <Btn onClick={onClose} title="Esc">
            Cancel
          </Btn>
          <Btn
            tone="danger"
            disabled={!ready}
            onClick={() => void run()}
            title="Enter"
            className={ready ? 'ring-2 ring-bad/70 ring-offset-1 ring-offset-panel' : ''}
          >
            Delete {doomed.length ? total(doomed) : ''} <span className="opacity-60">↵</span>
          </Btn>
        </>
      }
    >
      <div className="px-4 py-3 flex flex-col gap-2 text-[12px] text-fg2">
        {loading ? (
          <div className="text-fg3">Looking for the files…</div>
        ) : !mains.length && !extra.length ? (
          <div className="text-fg3">Nothing of {one ? 'this clip' : 'these files'} is on disk any more.</div>
        ) : (
          <>
            {option(
              both,
              extra.length ? exts([...mains, ...extra]) : `Also the ${one && ext(want[0].path) === 'mp4' ? '.mov' : '.mp4'}`,
              [...mains, ...extra],
              () => setBoth(true),
              !extra.length
            )}
            {mains.length ? (
              option(!both, one ? `.${ext(mains[0].path)} only` : `The ${mains.length} selected only`, mains, () => setBoth(false))
            ) : (
              <div className="text-[10px] text-fg4 px-0.5">
                {one ? `The clip itself (${baseName(want[0].path)}) is` : 'The files themselves are'} already gone from disk; only the {exts(extra)} is left.
              </div>
            )}
            {!extra.length && (
              <div className="text-[10px] text-fg4 px-0.5">
                No {one && ext(want[0].path) === 'mp4' ? '.mov' : '.mp4'} found beside {one ? 'this clip' : 'these files'}.
              </div>
            )}
            <div className="text-[10px] text-fg3 px-0.5">
              {fromDeck ? 'The tile leaves this deck.' : ''}
              {elsewhere.length
                ? ` ${fromDeck ? 'Still in' : 'On the deck'} ${elsewhere.join(', ')}: ${one ? 'it shows' : 'they show'} as missing there.`
                : ''}
            </div>
          </>
        )}
      </div>
    </Modal>
  );
}
