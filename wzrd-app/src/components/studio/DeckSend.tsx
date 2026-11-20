// Studio's "send to a deck" dialog (key D, a tile's right-click, the grid header's
// "→ Deck N", the record's "+ Deck…"): the selection goes to one deck of the open
// show, existing or new, onto the layers picked here.
//
//   no layer picked   each file on the row of the region it was rendered for, the
//                     rest in Unassigned (what D always did)
//   one layer         everything on that row
//   several / new     equal runs in grid order: the first run on the first layer
//
// A new layer is what ⌘N makes by default: a plain clip layer lighting every region
// as one surface, dark until a tile plays. Raw video (mp4, ProRes…) is encoded on the
// way by the hub, exactly as on a Finder drop (`decks.ts::importFiles`). Copy puts
// the same files on the deck clipboard instead: ⌘V in a deck pastes them after the
// tile last clicked. Enter adds, ⌘C copies, Esc closes.

import { useEffect, useMemo, useRef, useState } from 'react';
import { createLayer } from '../../state/actions';
import { activeDeck, clipLayerRows, copyFiles, importFiles, layerRow, useDecks } from '../../state/decks';
import { parseScene } from '../../state/scene';
import { useStore } from '../../state/store';
import { mediaType, targets, useStudio, visibleItems } from '../../state/studio';
import { useEscapeLayer, useModalLock } from '../../ui/media/modalState';
import { TRASH_MINUTES } from '../../ui/media/trash';
import { Btn } from '../../ui/primitives';

const NEW = '\u0000new';
const MAX_NEW_LAYERS = 8;

const chip = (on: boolean) =>
  'h-6 px-2 rounded-md border text-[11px] font-medium whitespace-nowrap max-w-[160px] truncate ' +
  (on ? 'bg-deck/20 text-deck border-deck/70' : 'bg-panel2 text-fg2 border-line hover:border-line2 hover:text-fg');

/** Open the dialog on the selection (else the cursor's file); a toast when it can't. */
export function openDeckSend() {
  const toast = useStore.getState().toast;
  if (!useDecks.getState().doc) return toast('Open a show first: decks belong to a show', 'warn');
  if (!targets().length) return toast('Select the files to send to a deck first', 'info');
  useStudio.setState({ deckSend: true });
}

/** `n` plain clip layers over the whole surface, named "Layer N" like ⌘N's; their rows. */
function makeLayers(n: number): string[] {
  const { sceneJson, liveSceneJson } = useStore.getState();
  const ids = new Set([sceneJson, liveSceneJson].flatMap((j) => (parseScene(j)?.layers ?? []).map((b) => b.id)));
  const rows: string[] = [];
  let k = ids.size + 1;
  for (let i = 0; i < n; i++) {
    while (ids.has(`layer_${k}`)) k++;
    ids.add(`layer_${k}`);
    rows.push(layerRow(createLayer({ select: { all: true, merge: true }, name: `Layer ${k}` })));
  }
  return rows;
}

export function DeckSend({ onClose }: { onClose: () => void }) {
  // The selection as it stood when the dialog opened, in grid order (the runs follow it).
  const items = useMemo(() => {
    const order = new Map(visibleItems().map((i, k) => [i.path, k]));
    return [...targets()].sort((a, b) => (order.get(a.path) ?? 0) - (order.get(b.path) ?? 0));
  }, []);
  const doc = useDecks((s) => s.doc);
  const layers = useMemo(clipLayerRows, []);
  const [deck, setDeck] = useState(() => activeDeck(doc)?.name ?? NEW);
  const [name, setName] = useState(() => {
    const taken = new Set((doc?.decks ?? []).map((d) => d.name));
    const folder = useStudio.getState().dir?.split('/').filter(Boolean).pop();
    if (folder && !taken.has(folder)) return folder;
    let n = taken.size + 1;
    while (taken.has(`Deck ${n}`)) n++;
    return `Deck ${n}`;
  });
  // Footage rendered for this show's regions files itself; anything else needs a layer:
  // the aimed one, else the first that plays clips, else a new one.
  const [picked, setPicked] = useState<string[]>(() => {
    if (items.some((i) => i.region)) return [];
    const aimed = layerRow(useStore.getState().selectedLayerId ?? '');
    const row = layers.find((l) => l.row === aimed) ?? layers[0];
    return row ? [row.row] : [];
  });
  const [fresh, setFresh] = useState(() => (layers.length || items.some((i) => i.region) ? 0 : 1));
  const [busy, setBusy] = useState(false);
  const nameRef = useRef<HTMLInputElement>(null);
  useModalLock();
  useEscapeLayer(onClose);

  const n = items.length;
  const raw = items.filter((i) => mediaType(i) === 'raw').length;
  const rowsN = picked.length + fresh;
  const deckName = deck === NEW ? name.trim() : deck;
  const ready = n > 0 && !!deckName && !busy;

  const run = async (act: () => Promise<boolean>) => {
    if (!ready) return;
    setBusy(true);
    // Closed on success only: after a failure (hub down, nothing playable) the picks are still here.
    if (await act()) onClose();
    else setBusy(false);
  };
  const add = () =>
    run(() => {
      const rows = [...layers.filter((l) => picked.includes(l.row)).map((l) => l.row), ...makeLayers(fresh)];
      return importFiles(items.map((i) => i.path), undefined, undefined, { deck: deckName, rows });
    });
  const copy = () => run(() => copyFiles(items.map((i) => i.path)));

  const keys = useRef({ add, copy });
  keys.current = { add, copy };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        e.stopPropagation();
        void keys.current.add();
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'c' && !window.getSelection()?.toString()) {
        e.preventDefault();
        void keys.current.copy();
      }
    };
    // Capture: Enter on a focused chip must add, not click the chip again.
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, []);
  useEffect(() => {
    if (deck === NEW) nameRef.current?.select();
  }, [deck]);

  const per = rowsN > 1 ? Math.ceil(n / rowsN) : n;
  const where =
    rowsN === 0
      ? 'Each on the row of the region it was rendered for; anything else in Unassigned.'
      : rowsN === 1
        ? `All ${n} on ${fresh ? 'a new layer' : layers.find((l) => l.row === picked[0])?.name}.`
        : `Spread in grid order, ${per === Math.floor(n / rowsN) ? per : `up to ${per}`} per layer.`;

  return (
    <div className="fixed inset-0 z-50 bg-black/40 flex items-start justify-center pt-[18vh]" onMouseDown={onClose}>
      <div className="w-[480px] rounded-xl border border-line2 bg-panel shadow-2xl p-3 flex flex-col gap-2.5" onMouseDown={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-2">
          <span className="flex-1 min-w-0 text-[11px] text-fg3">
            Send {n} file{n === 1 ? '' : 's'} to a deck{raw ? ` · ${raw} raw, encoded on the way` : ''}
          </span>
          <Btn
            size="xs"
            tone="danger"
            disabled={!n || busy}
            title={`Delete the file${n === 1 ? '' : 's'} itself (optionally with the .mp4 / .mov pair) to the ${TRASH_MINUTES}-min trash (⇧⌫)`}
            onClick={() => {
              onClose();
              useStudio.setState({ diskDelete: items.map((i) => i.path) });
            }}
          >
            Delete from disk…
          </Btn>
        </div>
        <div className="flex items-start gap-2">
          <span className="w-12 shrink-0 pt-1 text-[10px] uppercase tracking-wider text-fg3">Deck</span>
          <div className="flex flex-wrap gap-1 min-w-0">
            {(doc?.decks ?? []).map((d) => (
              <button key={d.name} type="button" className={chip(deck === d.name)} onClick={() => setDeck(d.name)} title={d.name}>
                {d.name}
              </button>
            ))}
            {deck === NEW ? (
              <input
                ref={nameRef}
                autoFocus
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="deck name"
                className="h-6 w-40 bg-bg border border-deck/70 rounded-md px-2 text-[11px] outline-none"
              />
            ) : (
              <button type="button" className={chip(false)} onClick={() => setDeck(NEW)} title="A new deck for these files">
                + New
              </button>
            )}
          </div>
        </div>
        <div className="flex items-start gap-2">
          <span className="w-12 shrink-0 pt-1 text-[10px] uppercase tracking-wider text-fg3">Layers</span>
          <div className="flex flex-wrap items-center gap-1 min-w-0">
            {layers.map((l) => (
              <button
                key={l.row}
                type="button"
                className={chip(picked.includes(l.row))}
                onClick={() => setPicked((p) => (p.includes(l.row) ? p.filter((x) => x !== l.row) : [...p, l.row]))}
                title={`${l.name}: click to file here; pick several to spread the files over them`}
              >
                {l.name}
              </button>
            ))}
            <span className="inline-flex items-center h-6 rounded-md border border-line bg-panel2 text-[11px] text-fg2" title="Also make this many new layers (plain clip layers over the whole surface, dark until a tile plays) and spread onto them">
              <button type="button" className="w-5 h-full hover:text-fg disabled:opacity-30" disabled={!fresh} onClick={() => setFresh((f) => Math.max(0, f - 1))} aria-label="One new layer fewer">
                −
              </button>
              <span className={'num px-0.5 ' + (fresh ? 'text-deck' : '')}>{fresh} new</span>
              <button type="button" className="w-5 h-full hover:text-fg disabled:opacity-30" disabled={fresh >= MAX_NEW_LAYERS} onClick={() => setFresh((f) => Math.min(MAX_NEW_LAYERS, f + 1))} aria-label="One more new layer">
                +
              </button>
            </span>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="flex-1 min-w-0 text-[11px] text-fg3 pl-14">{where}</span>
          <Btn size="sm" tone="ghost" disabled={!n || busy} onClick={copy} title="Put them on the deck clipboard instead: ⌘V in a deck pastes them after the tile last clicked">
            Copy <span className="text-fg3">⌘C</span>
          </Btn>
          <Btn size="sm" tone="deck" disabled={!ready} onClick={add} title={`Add to the deck “${deckName}”`}>
            Add {n} <span className="text-fg3">⏎</span>
          </Btn>
        </div>
      </div>
    </div>
  );
}
