// "Delete from disk…" on a deck clip (its right-click panel): unlike ✕ / ⌘⌫, which
// only take the tile off the deck, this trashes the file itself — the playable
// .mov alone, or with the .mp4 it was made from (the slot's `source`, or a
// same-name .mp4 beside it; that pair is the first choice and the default when
// the .mp4 exists). Each choice shows the MB it frees. One click on
// Delete does it, no second confirm: the files go to the hub's 30-min trash and
// the tile leaves this deck, and the toast's Undo brings both back.

import { useEffect, useMemo, useState } from 'react';
import { libraryItems } from '../api/hub';
import { dropSlots, useDecks, type Slot } from '../state/decks';
import { Modal } from '../ui/media/Modal';
import { TRASH_MINUTES, softDelete } from '../ui/media/trash';
import { Btn } from '../ui/primitives';

type OnDisk = { path: string; size: number | null };

const baseName = (p: string) => p.split('/').pop() ?? p;
const ext = (p: string) => (p.match(/\.([^./]+)$/)?.[1] ?? '').toLowerCase();

/** The .mp4 a clip comes from: its slot's source video, else a same-stem .mp4 beside it. */
function companions(slot: NonNullable<Slot>): string[] {
  const out = new Set<string>();
  if (slot.source && slot.source !== slot.path) out.add(slot.source);
  const stem = slot.path.replace(/\.[^./]+$/, '');
  if (ext(slot.path) !== 'mp4') out.add(`${stem}.mp4`);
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

export function DeleteFromDiskDialog({ slot, onClose }: { slot: NonNullable<Slot>; onClose: () => void }) {
  const [clip, setClip] = useState<OnDisk | null>(null);
  const [extra, setExtra] = useState<OnDisk[] | null>(null);
  const [both, setBoth] = useState(false);
  const [busy, setBusy] = useState(false);
  // Other decks with a tile on one of these files: it shows "missing" there afterwards.
  const doc = useDecks((d) => d.doc);
  const elsewhere = useMemo(
    () =>
      (doc?.decks ?? [])
        .filter((k) => k.name !== doc?.active && Object.values(k.rows).some((row) => row.some((s) => s?.path === slot.path)))
        .map((k) => k.name),
    [doc, slot.path]
  );

  useEffect(() => {
    let live = true;
    const others = companions(slot);
    void libraryItems([slot.path, ...others]).then((items) => {
      if (!live) return;
      const [mov, ...rest] = items;
      setClip(mov.exists ? { path: mov.path, size: mov.size ?? null } : null);
      const found = rest.filter((r) => r.exists).map((r) => ({ path: r.path, size: r.size ?? null }));
      setExtra(found);
      // Default: the clip and its .mp4 together; the clip alone only when no .mp4 is there.
      setBoth(found.length > 0 || !mov.exists);
    });
    return () => {
      live = false;
    };
    // The deck re-reads every 2 s (a new slot object); only the files matter.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [slot.path, slot.source]);

  const loading = extra == null;
  const doomed = [...(clip ? [clip] : []), ...(both && extra ? extra : [])];

  const run = async () => {
    if (!doomed.length) return;
    setBusy(true);
    // Exactly the listed files (no sibling expansion), so the MB shown is what's freed.
    const putBack = await dropSlots([slot.path]);
    const ok = await softDelete(
      doomed.map((f) => f.path),
      () => void putBack?.(),
      { siblings: false }
    );
    if (!ok) await putBack?.();
    onClose();
  };

  const option = (on: boolean, label: string, files: OnDisk[], onPick: () => void, disabled = false) => (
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
          <span className="num text-[11px] text-fg2">{files.length ? total(files) : '—'}</span>
        </div>
        {files.map((f) => (
          <div key={f.path} className="num text-[10px] text-fg3 truncate" title={f.path}>
            {baseName(f.path)}
            {f.size != null ? ` · ${formatMb(f.size)}` : ''}
          </div>
        ))}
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
          <Btn tone="danger" disabled={busy || loading || !doomed.length} onClick={() => void run()}>
            Delete {doomed.length ? total(doomed) : ''}
          </Btn>
        </>
      }
    >
      <div className="px-4 py-3 flex flex-col gap-2 text-[12px] text-fg2">
        {loading ? (
          <div className="text-fg3">Looking for the files…</div>
        ) : !clip && !extra.length ? (
          <div className="text-fg3">Nothing of this clip is on disk any more.</div>
        ) : (
          <>
            {option(
              both,
              extra.length ? `${clip ? `.${ext(clip.path)} + ` : ''}${[...new Set(extra.map((f) => `.${ext(f.path)}`))].join(' + ')}` : 'Also the .mp4',
              [...(clip ? [clip] : []), ...extra],
              () => setBoth(true),
              !extra.length
            )}
            {clip ? (
              option(!both, `.${ext(clip.path)} only`, [clip], () => setBoth(false))
            ) : (
              <div className="text-[10px] text-fg4 px-0.5">
                The clip itself ({baseName(slot.path)}) is already gone from disk; only its .mp4 is left.
              </div>
            )}
            {!extra.length && <div className="text-[10px] text-fg4 px-0.5">No .mp4 found beside this clip.</div>}
            <div className="text-[10px] text-fg3 px-0.5">
              The tile leaves this deck.
              {elsewhere.length ? ` Still in ${elsewhere.join(', ')}: it shows as missing there.` : ''}
            </div>
          </>
        )}
      </div>
    </Modal>
  );
}
