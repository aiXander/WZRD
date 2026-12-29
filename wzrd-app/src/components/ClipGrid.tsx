// The deck grid. Resolume's clip
// stacks: deck tabs on top (one deck shown at a time — switching never
// changes what plays), then **one row per layer** (the layers on the
// wall ∪ in the draft, then dormant rows, then Unassigned; `decks.ts::deckRows`),
// whose slots are the active deck's clips, library files referenced in place. "New layer…"
// (⌘N) is on a row header's right-click and the grid's empty area (`LayerTargetPopover.tsx`).
//
// A row is a radio group: its layer plays at most one clip per leg, into its FX
// chain (`state/clips.ts`). A tile has two
// click zones (Resolume's): the top ~75 % FIRES it on the wall now
// (mirrored onto the draft), the bottom strip, or ⌥-click anywhere, CUES it in the
// draft only (TAKE sends it), and the stage shows PREVIEW. The top on a tile the
// wall plays stops it there; the strip never removes: on a tile the draft plays
// already (a cue, or the wall's clip it mirrors) it only aims the cue at that row's
// layer, to edit it in the draft and TAKE it (a cue goes with the row header's ■ while
// aimed at the cue, or CLEAR). Either click also aims the side panel at that leg
// (`actions.ts::fireSlot` / `cueSlot` → state/clips.ts::playSlot → sceneCommit).
// Rows are independent: two layers on one region are two rows, each playing its own
// clip at once, and their light adds.
// The rows form one regular grid: every row shows the same columns (the longest row
// + a spare, ≥ MIN_COLS) and they scroll sideways together, headers pinned. A clip
// dropped on an empty cell stays in that column, so pairs stack one above the other.
// A cue = cyan ring, on the wall = red top bar, the tile cursor (last clicked or
// arrowed onto) = white outline. Drag a slot onto a row /
// slot to file it there — a playing slot keeps
// playing, on its new row (state/decks.ts::followRefiled); ✕ on hover removes
// it from the deck (the file stays). A slot whose file is gone shows ⚠ —
// click it (or "Relink missing" in the project menu) to find it again.
//
// Finder files dropped on a row (or a slot of it) import there: anything not
// playable converts to a clip beside its source, a batch fills consecutive slots.
// The slot shows "converting" until its file lands. Right-click a slot for the
// clip's own settings (`ClipSettingsPanel.tsx`). A row's ✦ opens the picker popover
// (`PickerPopover.tsx`): a generator cues on the row through its slot (made if
// needed), an effect goes on the row's layer.
//
// Agents file into decks too (`add_to_deck`): their tiles arrive marked NEW
// (a dot; the deck tab counts them, "agent_moss · 4") until first played.
//
// Like files in Finder: ⌘/ctrl-click toggles a tile in the selection, ⇧-click
// spans from the cursor (neither plays it), ⌘A selects the aimed row (again: the
// deck), ⌘C/⌘X/⌘V copy, cut and paste (into any deck), ⌘⌫ removes; dragging a
// selected tile moves the whole selection. Dropped on a tile's middle a tile
// swaps with it; on its left / right quarter it inserts there (`useTileDrop`).
// Rules + keys: state/decks.ts "selection + clipboard".
//
// Renders in flight show only in Studio, never here. Show passes `header` for the
// row headers (`LayerRowHeader.tsx`: the layer's mixer strip) and both legs' layers.

import { Children, createContext, memo, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { libraryItems, mediaUrl, type Job, type LibraryItem } from '../api/hub';
import type { PackInfo } from '../api/ipc';
import { isActiveJob } from '../api/jobStatus';
import { clipsOfLayers, generatorEffect, generatorLayerId, isGeneratorPath } from '../state/clips';
import { aimLayer, aimRow, controlLeg, cueSlot, dropEffectOnRow, fireSlot, replaceLastChainEffect, setAim, stopRow } from '../state/actions';
import {
  UNASSIGNED,
  activeDeck,
  addEffectTile,
  anchorAt,
  createDeck,
  deckRows,
  mergeLegs,
  deleteDeck,
  dropSlots,
  duplicateGenerator,
  importFiles,
  inGridOrder,
  insertSlots,
  loadDecks,
  moveDeck,
  playGenerator,
  moveSlots,
  moveToDeck,
  newCount,
  setSlotAuto,
  setSlotThumb,
  noteTileDrag,
  relinkMissing,
  removeSlot,
  restoreToDeck,
  rowLayer,
  renameDeck,
  setDeckSound,
  retryConversion,
  selectRange,
  selectSlot,
  setActive,
  tradeSlots,
  useDecks,
  useDecksLivePoll,
  type Deck,
  type DeckRow,
  type Slot,
} from '../state/decks';
import { useHub, useJobsFeed } from '../state/hub';
import { useMaskVersion } from '../state/masks';
import { displayName, makeSettingsDefault, useEffectLibrary, useEffectNames } from '../state/effectLibrary';
import { needsClip, targetName, type Layer } from '../state/scene';
import { useStore } from '../state/store';
import { NEW_LAYER_TITLE, openNewLayer } from '../state/targetPicker';
import { EFFECT_DRAG, EFFECT_GROUP_DRAG, startPathDrag, usePathDrop } from '../ui/media/pathDrag';
import { useFileDrop, type DropPoint } from '../ui/media/useFileDrop';
import { AGENT_REF_LABEL, AGENT_REF_TITLE, copySlotRef } from '../ui/agentRef';
import { ContextMenu } from '../ui/ContextMenu';
import { RESET_THUMB_LABEL, RESET_THUMB_TITLE, THUMB_LABEL, THUMB_TITLE, fillMissingThumbnails, retakeTileThumbnail, useTileThumbs } from '../state/tileThumbnail';
import { RenameField } from '../ui/primitives';
import { ClipSettingsPanel } from './ClipSettingsPanel';
import { holdLabel, TileAutoPlayPopover } from './AutoPlayControls';
import { DeleteFromDiskDialog } from './DeleteFromDiskDialog';
import { revealGenerator, useDialItems } from './FxStack';
import { PickerPopover } from './PickerPopover';
import { KIND_BORDER, KIND_CHIP, KIND_CHIP_BG, KIND_GLYPH, KIND_TEXT, KIND_TITLE, fxClipOf, shortClipName, useTileKind, type TileKind } from './tileKind';
import { TileIssuesModal } from './WallBound';
import { useConditioningMaps } from '../state/conditioningMaps';
import { issueLine, useSlotIssues } from '../state/wallBound';

// Drags are pointer events (pathDrag.ts): HTML5 drops never reach the page in
// the shell. Clip paths are absolute, so this prefix can't collide with one.
const DECK_DRAG = 'deck:';
/** What an effect card dropped on a row does (Show passes `dropEffectOnRow`). */
const EffectDrop = createContext<((target: string, effect: string, at?: number) => void) | null>(null);

/** What a row or tile takes: tiles and library files, and effect cards where it can apply them. */
const rowAccepts = (paths: string[], row: string, effects: boolean) =>
  paths.filter((p) => (p.startsWith(EFFECT_DRAG) ? effects && row !== UNASSIGNED : !p.startsWith(DECK_DRAG) && !p.startsWith(EFFECT_GROUP_DRAG)));

/** A row (or one slot of it) as a drop target: `hovering` is true under a dragged
 *  tile or effect card, and under Finder files headed there. */
function useSlotDrop(row: string, at?: number) {
  const onEffect = useContext(EffectDrop);
  const fileHere = useDecks((s) => s.fileOver?.row === row && (at == null || s.fileOver?.at === at));
  const drop = usePathDrop(
    (paths) => {
      if (paths[0].startsWith(EFFECT_DRAG)) onEffect?.(row, paths[0].slice(EFFECT_DRAG.length), at);
      else moveSlots(paths, row, at);
    },
    (paths) => rowAccepts(paths, row, onEffect != null)
  );
  return { dropProps: drop.dropProps, hovering: drop.hovering || fileHere };
}

/** Where on a tile a dragged tile lands: its outer quarters insert before / after it
 *  (the gap closes where the dragged tiles left), the middle trades places with it. */
type TileZone = 'before' | 'swap' | 'after';

/** A filled slot as a drop target. One tile on the middle swaps; several there insert before it. */
function useTileDrop(row: string, at: number, path: string, el: React.RefObject<HTMLDivElement | null>) {
  const onEffect = useContext(EffectDrop);
  const fileHere = useDecks((s) => s.fileOver?.row === row && s.fileOver?.at === at);
  const [zone, setZone] = useState<TileZone | null>(null);
  const zoneAt = (x: number): TileZone => {
    const b = el.current?.getBoundingClientRect();
    const f = b ? (x - b.left) / b.width : 0.5;
    return f < 0.25 ? 'before' : f > 0.75 ? 'after' : 'swap';
  };
  const drop = usePathDrop(
    (paths, pt) => {
      if (paths[0].startsWith(EFFECT_DRAG)) return onEffect?.(row, paths[0].slice(EFFECT_DRAG.length), at);
      const z = zoneAt(pt.x);
      if (z === 'swap' && paths.length === 1) void tradeSlots(paths[0], path);
      else void insertSlots(paths, row, z === 'after' ? at + 1 : at);
    },
    (paths) => rowAccepts(paths, row, onEffect != null),
    (paths, pt) => setZone(paths[0].startsWith(EFFECT_DRAG) ? null : zoneAt(pt.x))
  );
  return { dropProps: drop.dropProps, hovering: drop.hovering || fileHere, zone: drop.hovering ? zone : null };
}

/** A row's header (the layer's mixer strip), `width` px wide. */
export type RowHeader = { width: number; render: (row: DeckRow) => React.ReactNode };
type SlotInfo = Partial<LibraryItem> & { path: string; exists?: boolean };

/** What's under a Finder drag: the deck row and slot (hit-tested, so a hidden
 *  room's grid never matches), or `row: null` for the grid off any row. */
function fileTarget(at: DropPoint | null): { row: string | null; at: number | null } | null {
  const el = at && document.elementFromPoint(at.x, at.y);
  if (!el?.closest('[data-deck-grid]')) return null;
  const slot = el.closest<HTMLElement>('[data-deck-slot]')?.dataset.deckSlot;
  return {
    row: el.closest<HTMLElement>('[data-deck-row]')?.dataset.deckRow ?? null,
    at: slot != null ? Number(slot) : null,
  };
}

/** Finder files onto the deck grid. The stack in `useFileDrop` lets a dialog's
 *  own drop zone win over the grid behind it. */
function useDeckFileDrop() {
  useFileDrop(
    (paths, at) => {
      useDecks.setState({ fileOver: null });
      const t = fileTarget(at);
      // Off the grid is no drop; on the grid off a row, each file finds its own.
      if (t) void importFiles(paths, t.row ?? undefined, t.at ?? undefined);
    },
    true,
    (at) => {
      const next = fileTarget(at);
      const cur = useDecks.getState().fileOver;
      if (next?.row !== cur?.row || next?.at !== cur?.at) useDecks.setState({ fileOver: next });
    }
  );
}

/** Every tile's box (16:9): a clip, an empty slot, an OFF DECK tile. */
const TILE_SIZE = 'w-[103px] h-[58px]';

/** The fewest columns the grid shows, so a sparse deck still reads as a grid to drop into. */
const MIN_COLS = 8;
const NO_SLOTS: Slot[] = [];
const NO_CLIPS: string[] = [];
const NO_LAYERS: Layer[] = [];

/** What each layer plays on one leg, a row's list kept (same array) while it doesn't
 *  change. Read off the layers' structure Show passes (`scene.ts::layerStructure`, which
 *  keeps the bound clips), never the scene text: a dial drag rewrites that on every
 *  move, and neither the grid nor its memoised rows should re-render for it. */
function useClipsByLayer(layers: Layer[]): Record<string, string[]> {
  const prev = useRef<Record<string, string[]>>({});
  return useMemo(() => {
    const next = clipsOfLayers(layers);
    for (const [row, clips] of Object.entries(next)) {
      const was = prev.current[row];
      if (was && was.length === clips.length && was.every((p, i) => p === clips[i])) next[row] = was;
    }
    prev.current = next;
    return next;
  }, [layers]);
}

/** The newest conversion writing each file, for its slot's "converting" state. The
 *  same object back while no conversion changed: the job feed refreshes every ~2 s
 *  while anything renders (an agent's batch mid-set), and every row is memoised on it. */
function useConversions(): Record<string, Job> {
  const jobs = useHub((s) => s.jobs);
  const prev = useRef<Record<string, Job>>({});
  return useMemo(() => {
    const out: Record<string, Job> = {};
    // Newest first: the first job seen for a file is the one that counts.
    for (const j of jobs) {
      const clip = j.tool === 'make_playable' || j.tool === 'alignment_clip' ? j.args?.out : null;
      if (typeof clip === 'string' && !out[clip]) out[clip] = j;
    }
    const was = prev.current;
    const same = (a: Job | undefined, b: Job) => a?.job === b.job && a.status === b.status && a.ended === b.ended && a.error === b.error;
    for (const [clip, j] of Object.entries(out)) if (same(was[clip], j)) out[clip] = was[clip];
    const keys = Object.keys(out);
    if (keys.length === Object.keys(was).length && keys.every((k) => out[k] === was[k])) return was;
    prev.current = out;
    return out;
  }, [jobs]);
}

export function ClipGrid({
  header,
  draftLayers,
  liveLayers,
  after,
  onEffectDrop,
}: {
  header: RowHeader;
  /** Both legs' layers (structure only): the rows. */
  draftLayers: Layer[];
  liveLayers: Layer[];
  after?: React.ReactNode;
  /** An effect card was dropped on a row (or a slot on it). */
  onEffectDrop?: (target: string, effect: string, at?: number) => void;
}) {
  const pack = useStore((s) => s.pack);
  // Show's live structure falls back to the draft while the wall has no scene; the
  // tiles must not read that as "on the wall".
  const hasWall = useStore((s) => !!s.liveSceneJson);
  const doc = useDecks((s) => s.doc);
  const missing = useDecks((s) => s.missing);
  useConditioningMaps(); // the tiles' ⚠ reads which maps this show has
  const error = useDecks((s) => s.error);
  useDecksLivePoll();
  useMaskVersion();
  useJobsFeed();
  useDeckFileDrop();
  const deck = activeDeck(doc);
  const info = useSlotInfo(doc);
  useTileThumbs();
  const conversions = useConversions();
  const fileOverGrid = useDecks((s) => s.fileOver != null);
  const fileOffRow = useDecks((s) => s.fileOver != null && s.fileOver.row == null);
  const [gridMenu, setGridMenu] = useState<{ x: number; y: number } | null>(null);

  const design = useClipsByLayer(draftLayers);
  const live = useClipsByLayer(hasWall ? liveLayers : NO_LAYERS);
  const layers = useMemo(() => mergeLegs(draftLayers, liveLayers), [draftLayers, liveLayers]);
  // A playing generator's effect by slot path (an OFF DECK tile names it), draft first.
  const generators = useMemo(() => {
    const out: Record<string, string> = {};
    for (const p of [...Object.values(design), ...Object.values(live)].flat()) {
      if (!isGeneratorPath(p) || out[p]) continue;
      const effect = generatorEffect(draftLayers, p) ?? (hasWall ? generatorEffect(liveLayers, p) : null);
      if (effect) out[p] = effect;
    }
    return out;
  }, [design, live, draftLayers, liveLayers, hasWall]);
  // A deck edit rebuilds the rows; one whose fields all held keeps its object,
  // so its `LayerRow` memo holds (the slots keep theirs: `decks.ts::reshare`).
  const lastRows = useRef(new Map<string, DeckRow>());
  const rows = useMemo(() => {
    const out = deckRows(doc, deck, layers).map((r) => {
      const p = lastRows.current.get(r.key);
      return p && p.layer === r.layer && p.select === r.select && p.dormant === r.dormant && p.autopilot === r.autopilot ? p : r;
    });
    lastRows.current = new Map(out.map((r) => [r.key, r]));
    return out;
  }, [doc, deck, layers]);

  if (!pack) return <div className="p-3 text-[11px] text-fg3">Waiting for the pack…</div>;
  if (error && !doc) return <div className="p-3 text-[11px] text-bad">{error}</div>;
  if (!doc || !deck) return <div className="p-3 text-[11px] text-fg3">Loading decks…</div>;

  const inDeck = new Set(Object.values(deck.rows).flatMap((ss) => ss.filter(Boolean).map((s) => s!.path)));
  // One regular grid: every row has as many columns as the longest, plus a spare, so
  // any clip has an empty cell above and below it to stack a partner into.
  const cols = Math.max(MIN_COLS, ...rows.map((r) => (deck.rows[r.key]?.length ?? 0) + 1));
  return (
    <EffectDrop.Provider value={onEffectDrop ?? null}>
    <div data-deck-grid="" className={'relative flex flex-col min-h-0 h-full select-none' + (fileOverGrid ? ' ring-1 ring-inset ring-deck/50' : '')}>
      {fileOffRow && (
        <div className="absolute right-2 bottom-2 z-10 px-2 py-1 rounded-md bg-raised border border-line2 text-[10px] text-fg2 pointer-events-none">
          Drop on a row to aim it. Here, each file goes to the row it was made for, else Unassigned.
        </div>
      )}
      <DeckTabs />
      {/* The rows scroll sideways together (headers pinned left), so columns stay columns.
          The x-scroll value: how far the tiles start in, the pinned header, which a drag
          near it scrolls left over. */}
      <div
        data-drag-scroll
        data-drag-scroll-x={header.width + 12}
        className="thin-x flex-1 min-h-0 overflow-auto"
        // Right-click off any row (the empty area under them): a new layer.
        onContextMenu={(e) => {
          if ((e.target as HTMLElement).closest('[data-deck-row]')) return;
          e.preventDefault();
          setGridMenu({ x: e.clientX, y: e.clientY });
        }}
      >
        {inDeck.size === 0 && (
          <div className="px-3 py-2 text-[11px] text-fg3 leading-snug">
            {rows.length ? (
              'This deck is empty. Drop video files from Finder onto a layer’s row, add renders from Studio (“+ Deck”), or add a shader with a row’s ✦.'
            ) : (
              <>
                No layers yet:{' '}
                <button onClick={(e) => openNewLayer(e.currentTarget)} className="text-design hover:underline">
                  + New layer
                </button>{' '}
                (⌘N) lights every region (on the wall, dark until you fire a clip on its row).
              </>
            )}
          </div>
        )}
        {rows.map((row) => (
          <LayerRow
            key={row.key}
            row={row}
            slots={deck.rows[row.key] ?? NO_SLOTS}
            cols={cols}
            info={info}
            missing={missing}
            conversions={conversions}
            header={header}
            designClips={(row.layer && design[row.layer]) || NO_CLIPS}
            liveClips={(row.layer && live[row.layer]) || NO_CLIPS}
            generators={generators}
          />
        ))}
        {/* Not grid columns (the crowd feed's mixer rows): held in view while the rows scroll sideways. */}
        {after && <div className="sticky left-0">{after}</div>}
      </div>
      {gridMenu && (
        <ContextMenu
          x={gridMenu.x}
          y={gridMenu.y}
          items={[{ label: 'New layer…', title: NEW_LAYER_TITLE, onClick: () => openNewLayer() }]}
          onClose={() => setGridMenu(null)}
        />
      )}
    </div>
    </EffectDrop.Provider>
  );
}

/** Thumbnails + labels for every slot of every deck, one batch per change. */
function useSlotInfo(doc: ReturnType<typeof useDecks.getState>['doc']): Record<string, SlotInfo> {
  const [info, setInfo] = useState<Record<string, SlotInfo>>({});
  const indexed = useDecks((s) => s.indexed);
  const key = useMemo(() => {
    const paths = new Set<string>();
    doc?.decks.forEach((d) =>
      Object.values(d.rows).forEach((ss) =>
        ss.forEach((s) => {
          if (!s || s.generator) return;
          paths.add(s.path);
          // The source's thumbnail stands in until its clip lands.
          if (s.source) paths.add(s.source);
        })
      )
    );
    return [...paths].sort().join('\n');
  }, [doc]);
  useEffect(() => {
    if (!key) return setInfo({});
    let live = true;
    libraryItems(key.split('\n'))
      .then((items) => {
        if (!live) return;
        setInfo(Object.fromEntries(items.map((i) => [i.path, i])));
        void fillMissingThumbnails(items);
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [key, indexed]);
  return info;
}

/** "· 4": tiles an agent filed into this deck that haven't been played yet. */
function NewCount({ deck }: { deck: Deck }) {
  const n = newCount(deck);
  return n ? (
    <span className="ml-1 num font-bold text-amber" title={`${n} new from an agent, not played yet`}>
      · {n}
    </span>
  ) : null;
}

function DeckTabs() {
  const doc = useDecks((s) => s.doc)!;
  const [editing, setEditing] = useState<string | null>(null);
  const [armed, setArmed] = useState<string | null>(null);
  useEffect(() => {
    if (!armed) return;
    const t = setTimeout(() => setArmed(null), 2500);
    return () => clearTimeout(t);
  }, [armed]);
  // shrink-0 on every child: with many decks the row scrolls instead of squeezing a tab
  // (or the rename field) to nothing. data-drag-scroll-x: a drag near either end scrolls it.
  return (
    <div data-drag-scroll-x={0} className="thin-x flex items-center gap-1 px-2 py-1 border-b border-line shrink-0 overflow-x-auto">
      {doc.decks.map((d, i) => {
        const active = d.name === doc.active;
        return editing === d.name ? (
          <RenameField
            key={d.name}
            value={d.name}
            onDone={(v) => {
              if (v) renameDeck(d.name, v);
              setEditing(null);
            }}
            className="h-6 w-32 shrink-0 px-1.5 text-[11px] bg-bg"
          />
        ) : (
          <DeckTab
            key={d.name}
            name={d.name}
            index={i}
            className={
              'group shrink-0 flex items-center h-6 rounded-md border text-[11px] ' +
              (active ? 'bg-raised border-line2 text-fg' : 'border-transparent text-fg3 hover:text-fg hover:bg-panel2')
            }
          >
            <button
              className="px-2 h-full"
              onClick={() => !active && setActive(d.name)}
              onDoubleClick={() => setEditing(d.name)}
              title={active ? 'Showing this deck — double-click to rename, drag to reorder' : 'Show this deck (what plays does not change) — drag to reorder'}
            >
              {d.name}
              <NewCount deck={d} />
            </button>
            <button
              className={'pr-1.5 h-full text-[11px] ' + (d.sound ? 'text-mod' : 'text-fg4 opacity-0 group-hover:opacity-100 hover:text-fg')}
              onClick={() => void setDeckSound(d.name, !d.sound)}
              aria-pressed={!!d.sound}
              title={d.sound ? 'Its clips play their own sound on the wall (level: the Sound master). Click: silent' : 'Let its clips play their own sound on the wall'}
            >
              ♪
            </button>
            {/* A deck tab's ✕ asks twice: no one-slip way to lose a deck mid-set. */}
            {doc.decks.length > 1 && (
              <button
                className={
                  'pr-1.5 h-full text-[10px] ' +
                  (armed === d.name ? 'text-bad font-bold' : 'text-fg4 opacity-0 group-hover:opacity-100 hover:text-bad')
                }
                onClick={() => {
                  if (armed === d.name) {
                    deleteDeck(d.name);
                    setArmed(null);
                  } else setArmed(d.name);
                }}
                title={armed === d.name ? 'Click again to delete this deck (the clips stay in the library)' : 'Delete deck'}
              >
                {armed === d.name ? 'delete?' : '✕'}
              </button>
            )}
          </DeckTab>
        );
      })}
      <button
        onClick={() => createDeck()}
        className="shrink-0 h-6 w-6 rounded-md text-[13px] text-fg3 hover:text-fg hover:bg-panel2"
        title="New deck"
      >
        +
      </button>
    </div>
  );
}

/** How long a dragged tile rests on a deck's tab before that deck shows. */
const TAB_SPRING_MS = 450;

/** A deck tab: drag it onto another to reorder (it lands before or after that tab,
 *  by which half the cursor is over; a bar marks the spot). Dragged tiles resting on
 *  it show this deck (the drag goes on: drop them anywhere in it); dropped on it, they
 *  move into it on the rows they had (`decks.ts::moveToDeck`). */
function DeckTab({ name, index, className, children }: { name: string; index: number; className: string; children: React.ReactNode }) {
  const tiles = useRef(false);
  const el = useRef<HTMLDivElement>(null);
  const [after, setAfter] = useState(false);
  const pastMiddle = (x: number) => {
    const r = el.current?.getBoundingClientRect();
    return !!r && x > r.left + r.width / 2;
  };
  const { dropProps, hovering } = usePathDrop(
    (paths, at) => {
      if (!paths[0].startsWith(DECK_DRAG)) return void moveToDeck(paths, name);
      const dragged = paths[0].slice(DECK_DRAG.length);
      const from = useDecks.getState().doc?.decks.findIndex((d) => d.name === dragged) ?? -1;
      if (from < 0) return;
      const to = index + (pastMiddle(at.x) ? 1 : 0);
      moveDeck(dragged, from < to ? to - 1 : to); // moveDeck's index counts after the removal
    },
    (paths) =>
      paths.filter((p) => (p.startsWith(DECK_DRAG) ? p !== DECK_DRAG + name : !p.startsWith(EFFECT_DRAG) && !p.startsWith(EFFECT_GROUP_DRAG))),
    (paths, at) => {
      tiles.current = !paths[0].startsWith(DECK_DRAG);
      setAfter(pastMiddle(at.x));
    }
  );
  const deckDrop = hovering && !tiles.current;
  useEffect(() => {
    if (!hovering || !tiles.current || useDecks.getState().doc?.active === name) return;
    const t = window.setTimeout(() => void setActive(name), TAB_SPRING_MS);
    return () => window.clearTimeout(t);
  }, [hovering, name]);
  return (
    <div
      {...dropProps}
      ref={el}
      onPointerDown={(e) => startPathDrag(e, () => ({ paths: [DECK_DRAG + name], thumb: null, label: name }))}
      className={className + ' relative' + (hovering && !deckDrop ? ' ring-1 ring-deck' : '')}
    >
      {deckDrop && (
        <span
          className={'absolute top-0 bottom-0 w-0.5 rounded-full bg-deck pointer-events-none ' + (after ? '-right-[3px]' : '-left-[3px]')}
        />
      )}
      {children}
    </div>
  );
}

/** One layer's row. Memoised: its props hold still while a dial drags (`header`
 *  from Show is stable, the clip lists are `useClipsByLayer`'s). */
const LayerRow = memo(function LayerRow({
  row,
  slots,
  cols,
  info,
  missing,
  conversions,
  header,
  designClips,
  liveClips,
  generators,
}: {
  row: DeckRow;
  slots: Slot[];
  /** Cells to show, the same for every row (a regular grid); past `slots` they're empty. */
  cols: number;
  info: Record<string, SlotInfo>;
  missing: Set<string>;
  conversions: Record<string, Job>;
  header: RowHeader;
  designClips: string[];
  liveClips: string[];
  /** Playing generators' effects by slot path, for the OFF DECK tiles. */
  generators: Record<string, string>;
}) {
  const playable = row.layer != null;
  const { dropProps, hovering } = useSlotDrop(row.key);
  const offDeck = [...new Set([...designClips, ...liveClips])].filter((p) => !slots.some((s) => s?.path === p));
  // A cue is what the draft plays and the wall doesn't (a fire lands on both).
  const cued = (p: string) => designClips.includes(p) && !liveClips.includes(p);
  return (
    <div
      {...dropProps}
      data-deck-row={row.key}
      className={
        'flex w-max min-w-full items-stretch px-1.5 py-[3px] border-b border-line/60 hover:bg-panel2/40 [&:has([data-row-selected])]:bg-deck/5' +
        (row.dormant ? ' bg-black/20' : '') +
        (hovering ? ' ring-1 ring-inset ring-deck bg-deck/5' : '')
      }
    >
      {/* Pinned while the grid scrolls sideways; its pr is the gap to the tiles, opaque so none shows through. */}
      <div className="sticky left-0 z-10 shrink-0 flex pr-1.5 bg-panel">{header.render(row)}</div>
      <div className="flex items-center gap-1 py-px">
        {Array.from({ length: cols }, (_, i) => slots[i] ?? null).map((s, i) =>
          s ? (
            <SlotTile
              key={s.path}
              slot={s}
              info={info[s.path]}
              sourceInfo={s.source ? info[s.source] : undefined}
              conversion={conversions[s.path]}
              row={row.key}
              at={i}
              target={playable ? row.key : null}
              missing={missing.has(s.path)}
              onDraft={designClips.includes(s.path)}
              cued={cued(s.path)}
              onLive={liveClips.includes(s.path)}
            />
          ) : (
            <EmptySlot key={`empty-${i}`} row={row.key} at={i} playable={playable} />
          )
        )}
        {playable && <AddGenerator row={row.key} />}
        {offDeck.map((path) => (
          <OffDeckTile
            key={path}
            path={path}
            generator={generators[path] ?? null}
            info={info[path]}
            target={row.key}
            onDraft={designClips.includes(path)}
            cued={cued(path)}
            onLive={liveClips.includes(path)}
          />
        ))}
      </div>
    </div>
  );
});

/** A row's ✦: the picker popover, open until closed. A generator cues on the row
 *  through its slot (one made if the deck has none for it); an effect goes on the row's
 *  layer, like dropping its card on the row. Cycling the open picker swaps: the next
 *  generator drops the slot the previous one made, the next effect replaces the last. */
function AddGenerator({ row }: { row: string }) {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const trial = useRef<string | null>(null);
  /** The layer this picker's last effect went on: the next effect swaps it there and
   *  nowhere else (not the selected layer, which the operator may have moved). */
  const fxLayer = useRef<string | null>(null);
  return (
    <>
      <button
        onClick={(e) => setAnchor(anchor ? null : e.currentTarget)}
        title="Add a generator (a shader that makes its own picture, played like a clip) or an effect to this row’s layer"
        className="shrink-0 rounded-md border border-dashed border-line text-fg4 hover:text-fg hover:border-line2 w-6 h-[58px] text-[12px]"
      >
        ✦
      </button>
      {anchor && (
        <PickerPopover
          anchor={anchor}
          initial="generators"
          hint={{ generators: 'cues it on this row', effects: 'on this row’s layer' }}
          leg={{ generators: 'design' }}
          onClose={() => {
            trial.current = null; // the last one tried stays in the deck
            fxLayer.current = null;
            setAnchor(null);
          }}
          onPick={(name, kind, again) => {
            if (kind === 'effects') {
              const swapOn = again ? fxLayer.current : null;
              fxLayer.current = swapOn ? replaceLastChainEffect(swapOn, name) : dropEffectOnRow(row, name);
              if (fxLayer.current) aimLayer(fxLayer.current);
              return;
            }
            setAim('cue');
            void playGenerator(name, row).then((played) => {
              const prev = trial.current;
              if (!played) return;
              trial.current = played.made ? played.path : null;
              if (prev && prev !== played.path) void dropSlots([prev]);
            });
          }}
        />
      )}
    </>
  );
}

/** An empty cell. Right-click: the picker popover, open until closed; a generator becomes
 *  a GEN tile here, an effect an FX tile over the row's nearest clip (`addEffectTile`),
 *  cued on a playable row so the stage previews it. Cycling the open picker swaps the
 *  tile it made; the last one tried stays. */
function EmptySlot({ row, at, playable }: { row: string; at: number; playable: boolean }) {
  const { dropProps, hovering } = useSlotDrop(row, at);
  const [picker, setPicker] = useState<HTMLElement | null>(null);
  const trial = useRef<string | null>(null);
  const pick = async (name: string, again: boolean) => {
    const prev = again ? trial.current : null;
    trial.current = null;
    if (prev) await dropSlots([prev]);
    const slot = await addEffectTile(name, row, at);
    if (!slot) return useStore.getState().toast(`${displayName(name)} runs over a clip: put a clip on this row first`, 'warn');
    trial.current = slot.path;
    if (!playable) return;
    cueSlot(slot, row, false);
    const layer = rowLayer(row);
    if (layer) revealGenerator(layer);
  };
  return (
    <>
      <div
        {...dropProps}
        onClick={() => anchorAt(row, at)}
        onContextMenu={(e) => {
          e.preventDefault();
          setPicker(e.currentTarget);
        }}
        title="⌘V pastes copied clips here · right-click: add a generator, or an effect over this row’s clip, as a tile"
        data-deck-slot={at}
        className={'shrink-0 rounded-md border border-dashed ' + (hovering || picker ? 'border-deck ' : 'border-line ') + TILE_SIZE}
      />
      {picker && (
        <PickerPopover
          anchor={picker}
          initial="generators"
          hint={{ generators: 'a GEN tile here', effects: 'an FX tile here: the effect over this row’s nearest clip' }}
          leg="design"
          onClose={() => {
            trial.current = null;
            setPicker(null);
          }}
          onPick={(name, _kind, again) => void pick(name, again)}
        />
      )}
    </>
  );
}

const SlotTile = memo(function SlotTile({
  slot,
  info,
  sourceInfo,
  conversion,
  row,
  at,
  target,
  missing,
  onDraft,
  cued,
  onLive,
}: {
  slot: NonNullable<Slot>;
  info?: SlotInfo;
  sourceInfo?: SlotInfo;
  conversion?: Job;
  row: string;
  at: number;
  target: string | null;
  missing: boolean;
  /** The draft plays it (a cue, or a fire's mirror): the strip only aims the cue at it. */
  onDraft: boolean;
  /** The draft plays it and the wall doesn't: TAKE sends it. */
  cued: boolean;
  onLive: boolean;
}) {
  const tile = useRef<HTMLDivElement | null>(null);
  const { dropProps, hovering, zone } = useTileDrop(row, at, slot.path, tile);
  /** When a ctrl-click last toggled the selection: macOS sends it as a context menu. */
  const ctrlToggled = useRef(0);
  const baking = useDecks((s) => s.baking[slot.path]);
  // One selected tile is the cursor itself: the outline says it; a multi-selection tints.
  const selected = useDecks((s) => s.selected.length > 1 && s.selected.includes(slot.path));
  const cursor = useDecks((s) => s.cursor?.path === slot.path);
  const pack = useStore((s) => s.pack);
  const toast = useStore((s) => s.toast);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [autoOpen, setAutoOpen] = useState(false);
  const issues = useSlotIssues(slot);
  const [issuesOpen, setIssuesOpen] = useState(false);
  const generator = slot.generator ?? null;
  const effectGone = useStore((s) => generator != null && !s.catalog[generator]);
  const { file, justDone } = fileState(missing, conversion, !!slot.source);
  // The job feed knows first, and keeps running while the page is hidden.
  useEffect(() => {
    if (missing && justDone) void loadDecks();
  }, [missing, justDone]);
  // Mid-conversion (or after it failed) the source's thumbnail stands in.
  const { name, thumbUrl } = useTileFace(slot.path, generator, info, file === 'ok' ? info : file === 'missing' ? undefined : sourceInfo, slot.thumb);
  const kind = useTileKind(generator);
  // The tile's dials as its shader's defaults: the FX rows' ⋮ item, here on the right-click.
  const dialItems = useDialItems(generator, () =>
    void makeSettingsDefault(generator!, { layer: { id: generatorLayerId(slot.path), params: slot.params ?? {} }, leg: controlLeg() }),
  );
  const { rate: speed, beats } = slot.settings ?? {};
  const title = (slot.new ? 'NEW: an agent filed this, not played yet\n' : '') + issues.map((i) => `⚠ ${issueLine(i)}\n`).join('') + tileTitle({ name, generator, effectGone, info, pack, file, conversion, cued, onDraft, onLive, target });
  return (
    <>
    <div
      {...dropProps}
      ref={tile}
      data-deck-slot={at}
      onPointerDown={(e) =>
        startPathDrag(e, () => {
          // A selected tile carries the whole selection along.
          const sel = useDecks.getState().selected;
          const paths = sel.length > 1 && sel.includes(slot.path) ? inGridOrder(sel) : [slot.path];
          noteTileDrag(paths);
          return { paths, thumb: info?.thumb ?? null };
        })
      }
      onClick={(e) => {
        // ⌘/ctrl-click toggles, ⇧-click spans from the cursor: building a selection never changes what plays.
        if (e.shiftKey) return selectRange(slot.path, row, at);
        if (e.metaKey || e.ctrlKey) {
          if (performance.now() - ctrlToggled.current > 500) selectSlot(slot.path, row, at, true);
          return;
        }
        selectSlot(slot.path, row, at, false);
        if (effectGone) return toast(`${displayName(generator!)} is no longer in the library`, 'warn');
        if (file === 'converting') return toast('Still converting', 'info');
        if (file === 'failed') return void retryConversion(slot.source!);
        if (file === 'missing') return void relinkMissing();
        if (!target) return toast(`Drag this ${generator ? 'generator' : 'clip'} onto a layer’s row first`, 'warn');
        // The strip never removes: on a tile the draft plays already it only aims the cue.
        if (cueZone(e)) cueSlot(slot, target, onDraft);
        else fireSlot(slot, target, onLive);
        // A generator is its layer's source: its dials come up, like the row's fx chip.
        const layer = generator ? rowLayer(target) : null;
        if (layer) revealGenerator(layer);
      }}
      onContextMenu={(e) => {
        e.preventDefault();
        // ctrl + left button is macOS's right-click; here it means "select more", like ⌘.
        if (e.ctrlKey && e.button === 0) {
          ctrlToggled.current = performance.now();
          return selectSlot(slot.path, row, at, true);
        }
        if (generator) setMenu({ x: e.clientX, y: e.clientY });
        else setSettingsOpen(true);
      }}
      title={title}
      aria-pressed={onLive || cued}
      data-tile-cursor={cursor ? '' : undefined}
      className={
        'group relative shrink-0 rounded-md overflow-hidden border-2 bg-black cursor-pointer ' + TILE_SIZE + ' ' +
        (cursor ? 'outline outline-2 outline-offset-1 outline-white ' : '') +
        (hovering && zone !== 'before' && zone !== 'after'
          ? 'border-deck'
          : file !== 'ok'
          ? FILE_BORDER[file]
          : cued
          ? 'border-design shadow-[0_0_10px_rgb(var(--design)/0.45)]'
          : KIND_BORDER[kind])
      }
    >
      {thumbUrl ? (
        <img
          src={thumbUrl}
          alt=""
          draggable={false}
          className={'absolute inset-0 w-full h-full object-cover ' + (cued || onLive ? '' : slot.auto?.off ? 'opacity-25 group-hover:opacity-50' : 'opacity-60 group-hover:opacity-90')}
        />
      ) : (
        <div className="absolute inset-0 flex items-center justify-center text-[9px] text-fg4 bg-panel2 px-1 text-center">
          {effectGone ? '⚠ shader gone' : file === 'missing' ? '⚠ missing' : file === 'ok' ? 'no preview' : ''}
        </div>
      )}
      {(file === 'converting' || file === 'failed') && (
        <div className={'absolute inset-0 flex items-center justify-center bg-black/55 text-[9px] font-medium ' + (file === 'failed' ? 'text-bad' : 'text-fg2 animate-pulse')}>
          {file === 'failed' ? '⚠ failed' : 'converting…'}
        </div>
      )}
      {(zone === 'before' || zone === 'after') && (
        <span className={'absolute z-[3] top-0 bottom-0 w-[3px] bg-deck pointer-events-none ' + (zone === 'before' ? 'left-0' : 'right-0')} />
      )}
      {zone === 'swap' && (
        <span className="absolute z-[3] inset-0 flex items-center justify-center bg-black/50 text-[10px] font-semibold text-deck pointer-events-none">⇄ swap</span>
      )}
      {selected && <span className="absolute inset-0 rounded-[4px] ring-[3px] ring-inset ring-white bg-white/20 pointer-events-none" />}
      {baking != null && (
        <span className="absolute bottom-[3px] right-[3px] num text-[8px] font-bold px-1 rounded-sm bg-black/70 text-fg2 animate-pulse">{baking}…</span>
      )}
      <LegMarks cued={cued} onLive={onLive} lead={<AutoToggle slot={slot} />}>
        {(beats || (speed != null && speed !== 1)) && (
          <span className="num px-1 rounded-sm bg-black/70 text-fg2 tracking-normal" title={beats ? `Beat sync: one loop is ${beats} beats` : undefined}>
            {(speed ?? 1) < 0 ? '◀' : ''}
            {beats ? `♩${beats}` : `×${Math.abs(speed!).toFixed(Math.abs(speed!) % 1 ? 2 : 0)}`}
          </span>
        )}
      </LegMarks>
      <Zones fireLabel={onLive ? '' : 'FIRE'} cueLabel={onDraft ? 'EDIT CUE' : 'CUE'} />
      {slot.new && <span className="absolute bottom-[19px] right-[3px] w-[7px] h-[7px] rounded-full bg-amber shadow-[0_0_4px_rgb(0_0_0/0.8)] pointer-events-none" />}
      {issues.length > 0 && file === 'ok' && (
        <button
          onClick={(e) => {
            e.stopPropagation();
            setIssuesOpen(true);
          }}
          className="absolute z-[2] bottom-[19px] left-[3px] text-[10px] leading-[12px] px-[3px] rounded-sm bg-black/75 text-amber hover:bg-amber hover:text-black"
          title={issues.map((i) => issueLine(i)).join('\n') + '\nClick for the fixes'}
        >
          ⚠
        </button>
      )}
      {info?.score != null && (
        <span className="absolute top-[3px] right-[32px] num text-[9px] font-bold px-1 rounded-sm bg-black/70 text-amber">{info.score}</span>
      )}
      <button
        onClick={(e) => {
          e.stopPropagation();
          void removeSlot(slot.path);
        }}
        className="absolute z-[2] top-0 right-0 w-4 h-4 text-[10px] leading-none bg-black/70 text-fg3 hidden group-hover:block hover:text-bad"
        title={
          (generator ? 'Remove from this deck (the shader stays under Generators; these dials go with the slot)' : 'Remove from this deck (the file stays in the library)') +
          (onLive ? '\nIt keeps playing on the wall as an OFF DECK tile until you stop it' : '')
        }
      >
        ✕
      </button>
      <KindChip kind={kind} />
      <TileCaption name={name} kind={kind} clip={kind === 'fx' ? fxClipOf(slot.params) : null} />
    </div>
    {menu && generator && (
      <ContextMenu
        x={menu.x}
        y={menu.y}
        items={[
          { label: AGENT_REF_LABEL, title: AGENT_REF_TITLE, onClick: () => void copySlotRef(slot, row, activeDeck(useDecks.getState().doc)?.name ?? null) },
          { label: 'Duplicate', title: 'Another slot with the same dials, to tune as a second look', onClick: () => void duplicateGenerator(slot.path) },
          ...dialItems,
          { label: 'Auto-play…', title: 'Skip this tile in the row’s auto-play, or give it its own play time', onClick: () => setAutoOpen(true) },
          { label: THUMB_LABEL, title: THUMB_TITLE, onClick: () => void retakeTileThumbnail(slot, row) },
          ...(slot.thumb ? [{ label: RESET_THUMB_LABEL, title: RESET_THUMB_TITLE, onClick: () => void setSlotThumb(slot.path, null) }] : []),
        ]}
        onClose={() => setMenu(null)}
      />
    )}
    {autoOpen && <TileAutoPlayPopover slot={slot} anchor={tile.current} onClose={() => setAutoOpen(false)} />}
    {settingsOpen && (
      <ClipSettingsPanel
        slot={slot}
        info={info}
        row={row}
        anchor={tile.current}
        onClose={() => setSettingsOpen(false)}
        onDeleteFromDisk={() => setDeleting(true)}
      />
    )}
    {deleting && <DeleteFromDiskDialog files={[slot]} fromDeck onClose={() => setDeleting(false)} />}
    {issuesOpen && <TileIssuesModal slot={slot} row={row} issues={issues} onClose={() => setIssuesOpen(false)} />}
    </>
  );
});


/** A slot's file: there, being converted (its job runs, or just finished and the
 *  deck poll hasn't seen the file yet), failed to convert (with a source to retry
 *  from), or missing. */
type FileState = 'ok' | 'converting' | 'failed' | 'missing';

function fileState(missing: boolean, conversion: Job | undefined, hasSource: boolean): { file: FileState; justDone: boolean } {
  // A job that just finished counts until the deck poll (2 s) sees its file.
  const justDone = conversion?.status === 'done' && Date.now() / 1000 - (conversion.ended ?? 0) < 5;
  if (!missing) return { file: 'ok', justDone };
  if ((!!conversion && isActiveJob(conversion)) || justDone) return { file: 'converting', justDone };
  if (conversion && conversion.status !== 'done' && hasSource) return { file: 'failed', justDone };
  return { file: 'missing', justDone };
}

const FILE_BORDER: Record<Exclude<FileState, 'ok'>, string> = {
  failed: 'border-bad/70 border-dashed',
  converting: 'border-deck/60 border-dashed',
  missing: 'border-amber/70 border-dashed',
};

/** A slot tile's tooltip: what it is, where it plays, what a click does. */
function tileTitle(t: {
  name: string | undefined;
  generator: string | null;
  effectGone: boolean;
  info: SlotInfo | undefined;
  pack: PackInfo | null;
  file: FileState;
  conversion: Job | undefined;
  cued: boolean;
  onDraft: boolean;
  onLive: boolean;
  target: string | null;
}): string {
  const { info } = t;
  const fileLine: Record<FileState, string | null> = {
    ok: null,
    converting: 'Converting — it lights up when the file lands',
    failed: `CONVERSION FAILED: ${t.conversion?.error ?? t.conversion?.status} — click to try again`,
    missing: 'FILE MISSING — click to Relink (searches the library for where it went)',
  };
  return [
    t.name,
    t.generator ? (t.effectGone ? 'THIS SHADER IS NO LONGER IN THE LIBRARY' : 'Generator: a live shader, so the agent can rework its code') : null,
    [info?.tool, info?.created?.replace('T', ' ').slice(0, 16), info?.score != null ? `score ${info.score}` : null]
      .filter(Boolean)
      .join(' · ') || null,
    info?.region ? `made for ${targetName(t.pack, info.region)}` : null,
    fileLine[t.file],
    t.cued ? 'CUED — TAKE sends it to the wall' : t.onLive ? 'On the wall (LIVE)' : null,
    !t.target
      ? 'drag onto a layer’s row to play it'
      : `top: ${t.onLive ? (t.generator ? 'aim at it on the wall' : 'retrigger it on the wall (from its in point)') : 'fire on this layer, on the wall now'} · bottom strip / ⌥-click: ${t.onDraft ? 'aim the cue at it (edit it on PREVIEW, TAKE sends it)' : 'cue it (the stage previews it, TAKE sends it)'} · drag: move`,
    t.target && (t.onLive || t.onDraft) ? 'stop: the row header’s ■ (M), on the leg you’re aimed at' : null,
    t.generator ? 'right-click: copy for agent, duplicate, save as default, update thumbnail' : 'right-click: clip settings, copy for agent, update thumbnail',
    '⌘/ctrl-click: select more · ⇧-click: select from the last clicked tile to here · ⌘A: the layer’s clips, again: the whole deck',
    'drag onto a tile: swap them · onto its left / right edge: insert there · ⌘C/⌘X/⌘V copy, cut, paste · ⌘⌫ remove',
  ]
    .filter(Boolean)
    .join('\n');
}

/** A tile's name and picture. The picture is the tile's own (`own`, the slot's `thumb`,
 *  `tileThumbnail.ts`) when it has one; else a generator's is its shader's and a clip's
 *  comes from its library record (`thumbFrom`: whose thumbnail stands in, e.g. the source
 *  mid-conversion). */
function useTileFace(path: string, generator: string | null, info: SlotInfo | undefined, thumbFrom: SlotInfo | undefined, own?: string) {
  useEffectNames();
  const generatorThumb = useEffectLibrary((s) => (generator ? s.thumbs[generator] : undefined));
  const ownUrl = useDecks((s) => (own ? s.tileThumbs[own] : undefined));
  const thumb = thumbFrom?.thumb;
  return {
    name: generator ? displayName(generator) : info?.name ?? path.split('/').pop(),
    thumbUrl: ownUrl ?? (generator ? generatorThumb : thumb ? mediaUrl(thumb) : null),
  };
}

/** The tile's top-left marks: `lead` (the auto-play toggle, first so it holds still),
 *  CUED / LIVE / OFF DECK, then its badges (`children`: speed) in the same row; the LIVE bar along its top. */
function LegMarks({ cued, onLive, offDeck, lead, children }: { cued: boolean; onLive: boolean; offDeck?: boolean; lead?: React.ReactNode; children?: React.ReactNode }) {
  const badges = Children.toArray(children).length > 0;
  if (!cued && !onLive && !offDeck && !badges && !lead) return null;
  return (
    <>
      {onLive && <span className="absolute inset-x-0 top-0 h-[3px] bg-live pointer-events-none" />}
      <span className="absolute top-[4px] left-[3px] flex gap-[2px] text-[8px] font-bold tracking-wider leading-[12px] whitespace-nowrap pointer-events-none">
        {lead}
        {cued && <span className="px-1 rounded-sm bg-design text-black">CUED</span>}
        {onLive && <span className="px-1 rounded-sm bg-live text-white">LIVE</span>}
        {offDeck && <span className="px-1 rounded-sm bg-black/70 text-fg2">OFF DECK</span>}
        {children}
      </span>
    </>
  );
}

/** The tile's auto-play switch (`Slot.auto.off`, kept on the slot so it moves with the
 *  tile). Skipped: a pause mark always shown (and the tile dimmed). Playing: nothing,
 *  the mark appears on hover. A click flips it; play time stays in the clip's settings. */
function AutoToggle({ slot }: { slot: NonNullable<Slot> }) {
  const skip = !!slot.auto?.off;
  const own = slot.auto?.loops || slot.auto?.seconds ? holdLabel(slot.auto) : null;
  return (
    <button
      onPointerDown={(e) => e.stopPropagation()}
      onClick={(e) => {
        e.stopPropagation();
        void setSlotAuto(slot.path, { off: !skip });
      }}
      title={
        (skip ? 'Paused in auto-play: the row’s auto-play skips it (a click on the tile still plays it).' : 'Auto-play may pick this tile' + (own ? `, for ${own}` : '') + '.') +
        `\nClick: ${skip ? 'back into' : 'pause it in'} auto-play · play time: ${slot.generator ? 'right-click → Auto-play…' : 'right-click → clip settings'}`
      }
      className={
        'relative z-[2] pointer-events-auto flex items-center justify-center w-[14px] h-[12px] rounded-sm bg-black/70 hover:bg-black ' +
        'text-fg3 hover:text-fg' + (skip ? '' : ' hidden group-hover:flex')
      }
    >
      <svg viewBox="0 0 8 8" className="w-[7px] h-[7px]" fill="currentColor" aria-hidden>
        <rect x="1" y="0.5" width="2" height="7" rx="0.4" />
        <rect x="5" y="0.5" width="2" height="7" rx="0.4" />
      </svg>
    </button>
  );
}

function KindChip({ kind }: { kind: TileKind }) {
  return (
    <span
      title={KIND_TITLE[kind]}
      className={'absolute top-[3px] right-[3px] text-[8px] font-bold tracking-wider leading-[11px] px-[3px] rounded-sm pointer-events-none ' + KIND_CHIP_BG[kind]}
    >
      {KIND_CHIP[kind]}
    </span>
  );
}

/** The tile's name, after its kind's glyph; an effect tile adds the clip it runs over. */
function TileCaption({ name, kind, clip }: { name: React.ReactNode; kind: TileKind; clip?: string | null }) {
  return (
    <span className="absolute inset-x-0 bottom-0 px-1 py-[1px] bg-black/65 text-[9px] text-fg2 truncate text-left">
      <span className={KIND_TEXT[kind]}>{KIND_GLYPH[kind]} </span>
      {name}
      {kind === 'fx' && clip && <span className="text-fg4"> over {shortClipName(clip)}</span>}
    </span>
  );
}

/** Something this row plays that no tile of this deck shows: its layer moved here
 *  with its clip, the deck tab changed under it, or its slot was removed while it was
 *  live. After the row's slots, so the slot columns hold still. The same two zones as
 *  a tile: the top stops it (on the wall, else drops its cue), the strip (or ⌥) only
 *  aims the cue at it when the draft plays it; right-click puts it back on the deck. */
function OffDeckTile({
  path,
  generator,
  info,
  target,
  onDraft,
  cued,
  onLive,
}: {
  path: string;
  /** The effect it runs, when it is a generator. */
  generator: string | null;
  info?: SlotInfo;
  target: string;
  onDraft: boolean;
  cued: boolean;
  onLive: boolean;
}) {
  const { name, thumbUrl } = useTileFace(path, generator, info, info);
  const kind = useTileKind(generator);
  return (
    <button
      data-deck-offdeck={path}
      onClick={(e) => {
        if (cueZone(e)) {
          if (onDraft) {
            setAim('cue');
            aimRow(target);
          }
          return;
        }
        if (onLive) stopRow(target, 'wall', path);
        else if (onDraft) stopRow(target, 'cue', path);
      }}
      onContextMenu={(e) => {
        e.preventDefault();
        void restoreToDeck(path, target);
      }}
      title={
        `${name}\nNot in this deck, but this layer plays it` +
        (onLive ? ' on the wall — top: stop it there' : ' as a cue — top: drop the cue') +
        (onDraft ? ' · bottom strip / ⌥: aim the cue at it (edit it on PREVIEW)' : '') +
        '\nRight-click: put it back on this deck (nothing playing changes)'
      }
      className={
        'group relative shrink-0 rounded-md overflow-hidden border-2 border-dashed bg-black cursor-pointer ' + TILE_SIZE + ' ' +
        (cued ? 'border-design shadow-[0_0_10px_rgb(var(--design)/0.45)]' : 'border-live/70 hover:border-live')
      }
    >
      {thumbUrl && <img src={thumbUrl} alt="" draggable={false} className="absolute inset-0 w-full h-full object-cover" />}
      <LegMarks cued={cued} onLive={onLive} offDeck />
      <TileCaption name={name} kind={kind} />
    </button>
  );
}

/** The CUE strip's share of a tile's height: its hit zone and its paint (`Zones`). */
const CUE_SHARE = 0.275;

/** The bottom strip of a tile (`CUE_SHARE`), or ⌥ anywhere on it: the CUE zone (show-room D2). */
function cueZone(e: React.MouseEvent): boolean {
  if (e.altKey) return true;
  const r = e.currentTarget.getBoundingClientRect();
  return e.clientY >= r.bottom - r.height * CUE_SHARE;
}

/** A tile's two zones, shown on hover: a red edge and label over the FIRE area, a
 *  cyan strip over the CUE area, each lit while the pointer is on it. Paint only: the
 *  tile's own click decides by where it landed (`cueZone`). */
function Zones({ fireLabel, cueLabel }: { fireLabel: string; cueLabel: string }) {
  return (
    <>
      <span className="group/fire absolute z-[1] inset-x-0 top-0 rounded-t-[4px] opacity-0 group-hover:opacity-100 hover:shadow-[inset_0_0_0_2px_rgb(var(--live)/0.85)]" style={{ bottom: `${CUE_SHARE * 100}%` }}>
        {fireLabel && (
          <span className="absolute top-[3px] right-[18px] px-1 rounded-sm bg-live/90 text-white text-[8px] font-bold tracking-wider leading-[12px] opacity-0 group-hover/fire:opacity-100">
            {fireLabel}
          </span>
        )}
      </span>
      {cueLabel && (
        <span className="absolute z-[1] inset-x-0 bottom-0 flex items-center justify-center bg-black/75 text-[8px] font-bold tracking-[0.14em] text-design opacity-0 group-hover:opacity-100 hover:bg-design hover:text-black" style={{ height: `${CUE_SHARE * 100}%` }}>
          {cueLabel}
        </span>
      )}
    </>
  );
}
