// The deck grid (studio plan D1; was gig A2's clip grid). Resolume's clip
// stacks: deck tabs on top (one deck shown at a time — switching never
// changes what plays), an **incoming** strip of the newest playable renders
// made for this show, then one row per target — the groups, then the regions
// (+ Unassigned) — whose slots are the active deck's clips, library files
// referenced in place.
//
// A row is a radio group: a target plays at most one clip per leg. Click
// an idle slot = play it there (state/clips.ts::playSlot → sceneCommit);
// click the playing slot again, or the row's ■ slot, = stop. In Design that is
// the draft (TAKE sends it); in Live it is the wall, at once — no TAKE there,
// and no DESIGN marks either.
// Rows are independent: a group's clip and a member's own clip add up.
// DESIGN = design-colour ring, LIVE = red top bar. Drag a slot (or an
// incoming render) onto a row / slot to file it there — a playing slot keeps
// playing, on its new row (state/decks.ts::followRefiled); ✕ on hover removes
// it from the deck (the file stays). A slot whose file is gone shows ⚠ —
// click it (or "Relink missing" in the project menu) to find it again (D3).
//
// Finder files dropped on a row (or a slot of it) import there: anything not
// playable converts to a clip beside its source, a batch fills consecutive slots.
// The slot shows "converting" until its file lands. Right-click a slot for the
// clip's own settings (`ClipSettingsPanel.tsx`). A row's ✦ tile adds a generator:
// a slot running a shader that makes its own picture, played like any clip.
//
// Like files in Finder: ⇧/⌘-click toggles a tile in the selection (without
// playing it), ⌘A selects the deck, ⌘C/⌘X/⌘V copy, cut and paste (into any
// deck), ⌘⌫ removes; dragging a selected tile moves the whole selection.
// Rules + keys: state/decks.ts "selection + clipboard".
//
// Same tiles and row width in both show rooms, so a clip doesn't move between
// them. Each room passes `header` for the row labels: Design's are its list of
// targets and layers (`TargetHeader.tsx`, plus `after`, its row for layers with
// no target); Live's name the row and aim the dials.

import { createContext, Fragment, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { libraryIncoming, libraryItems, mediaUrl, type Job, type LibraryItem } from '../api/hub';
import type { PackInfo } from '../api/ipc';
import { clipsByTarget, generatorEffect, isGeneratorPath, playSlot, stopSlot } from '../state/clips';
import {
  UNASSIGNED,
  activeDeck,
  addGenerator,
  anchorAt,
  addToDeck,
  createDeck,
  deleteDeck,
  duplicateGenerator,
  importFiles,
  inGridOrder,
  loadDecks,
  moveDeck,
  moveSlots,
  relinkMissing,
  removeSlot,
  restoreToDeck,
  renameDeck,
  retryConversion,
  rowFor,
  selectSlot,
  setActive,
  useDecks,
  useDecksLivePoll,
  type Slot,
} from '../state/decks';
import { showName, useHub, useJobsFeed } from '../state/hub';
import { getMask, useMaskVersion } from '../state/masks';
import { displayName, useEffectLibrary, useEffectNames } from '../state/effectLibrary';
import { CANVAS_TARGET, groupTarget, hueForIndex, needsClip, prettify, regionName, targetGroup, targetName } from '../state/scene';
import { useStore } from '../state/store';
import { EFFECT_DRAG, EFFECT_GROUP_DRAG, startPathDrag, usePathDrop } from '../ui/media/pathDrag';
import { useFileDrop, type DropPoint } from '../ui/media/useFileDrop';
import { ContextMenu, type MenuItem } from '../ui/ContextMenu';
import { ClipSettingsPanel } from './ClipSettingsPanel';
import { GroupChip } from './LayerStack';

// Drags are pointer events (pathDrag.ts): HTML5 drops never reach the page in
// the shell. Clip paths are absolute, so this prefix can't collide with one.
const DECK_DRAG = 'deck:';
// A path can't carry an incoming render's record; set when that drag starts.
let incomingDrag: LibraryItem | null = null;

/** Drop a dragged slot or incoming render on a row, or at a slot of it. */
/** The Design room's handler for an effect card dropped on a row. Elsewhere rows take no effects. */
const EffectDrop = createContext<((target: string, effect: string, at?: number) => void) | null>(null);

function useSlotDrop(row: string, at?: number) {
  const onEffect = useContext(EffectDrop);
  return usePathDrop(
    (paths) => {
      if (paths[0].startsWith(EFFECT_DRAG)) onEffect?.(row, paths[0].slice(EFFECT_DRAG.length), at);
      else if (incomingDrag) addToDeck([incomingDrag], row, at);
      else moveSlots(paths, row, at);
    },
    (paths) =>
      paths.filter((p) => (p.startsWith(EFFECT_DRAG) ? onEffect != null && row !== UNASSIGNED : !p.startsWith(DECK_DRAG) && !p.startsWith(EFFECT_GROUP_DRAG)))
  );
}

export type Row = { id: string; label: string; hue: number | null; members?: string[] };
/** A group row's caption: what's in it, "Facade + Tower". */
export const memberNames = (pack: PackInfo | null, members: string[]) => members.map((m) => regionName(pack, m)).join(' + ');
/** Replaces a row's label: `width` px wide, also the incoming strip's label width. */
export type RowHeader = { width: number; render: (row: Row, clips: number) => React.ReactNode };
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

/** The newest conversion writing each file, for its slot's "converting" state. */
function useConversions(): Record<string, Job> {
  const jobs = useHub((s) => s.jobs);
  return useMemo(() => {
    const out: Record<string, Job> = {};
    // Newest first: the first job seen for a file is the one that counts.
    for (const j of jobs) {
      const clip = j.tool === 'make_playable' || j.tool === 'alignment_clip' ? j.args?.out : null;
      if (typeof clip === 'string' && !out[clip]) out[clip] = j;
    }
    return out;
  }, [jobs]);
}

export function ClipGrid({
  header,
  after,
  onEffectDrop,
  canDeleteDecks = false,
}: {
  header: RowHeader;
  after?: React.ReactNode;
  /** An effect card was dropped on a row (or a slot on it). */
  onEffectDrop?: (target: string, effect: string, at?: number) => void;
  /** Show a deck tab's ✕. Off in Live: no one-slip way to lose a deck mid-set. */
  canDeleteDecks?: boolean;
}) {
  const pack = useStore((s) => s.pack);
  const designJson = useStore((s) => s.sceneJson);
  const liveJson = useStore((s) => s.liveSceneJson);
  const doc = useDecks((s) => s.doc);
  const missing = useDecks((s) => s.missing);
  const error = useDecks((s) => s.error);
  useDecksLivePoll();
  useMaskVersion();
  useJobsFeed();
  useDeckFileDrop();
  const deck = activeDeck(doc);
  const info = useSlotInfo(doc);
  const conversions = useConversions();
  const fileOverGrid = useDecks((s) => s.fileOver != null);
  const fileOffRow = useDecks((s) => s.fileOver != null && s.fileOver.row == null);

  const design = useMemo(() => clipsByTarget(designJson), [designJson]);
  const live = useMemo(() => clipsByTarget(liveJson), [liveJson]);

  const rows: Row[] = useMemo(
    () => [
      { id: CANVAS_TARGET, label: 'Full frame', hue: null },
      ...(pack?.groups ?? []).map((g) => ({ id: groupTarget(g.id), label: prettify(g.id), hue: null, members: g.members })),
      ...(pack?.regions ?? []).map((r, i) => ({ id: r.id, label: regionName(pack, r.id), hue: hueForIndex(i) })),
      { id: UNASSIGNED, label: 'Unassigned', hue: null },
    ],
    [pack]
  );

  if (!pack) return <div className="p-3 text-[11px] text-fg3">Waiting for the pack…</div>;
  if (error && !doc) return <div className="p-3 text-[11px] text-bad">{error}</div>;
  if (!doc || !deck) return <div className="p-3 text-[11px] text-fg3">Loading decks…</div>;

  const inDeck = new Set(Object.values(deck.rows).flatMap((ss) => ss.filter(Boolean).map((s) => s!.path)));
  return (
    <EffectDrop.Provider value={onEffectDrop ?? null}>
    <div data-deck-grid="" className={'relative flex flex-col min-h-0 h-full select-none' + (fileOverGrid ? ' ring-1 ring-inset ring-deck/50' : '')}>
      {fileOffRow && (
        <div className="absolute right-2 bottom-2 z-10 px-2 py-1 rounded-md bg-raised border border-line2 text-[10px] text-fg2 pointer-events-none">
          Drop on a row to aim it. Here, each file goes to the row it was made for, else Unassigned.
        </div>
      )}
      <DeckTabs canDelete={canDeleteDecks} />
      <Incoming inDeck={inDeck} labelWidth={header.width} />
      <div data-drag-scroll className="flex-1 min-h-0 overflow-auto">
        {inDeck.size === 0 && (
          <div className="px-3 py-2 text-[11px] text-fg3 leading-snug">
            This deck is empty. Drop video files from Finder onto a row, add renders from Studio (“+ Deck”), drag one in from the incoming strip, or add a shader with a row’s ✦.
          </div>
        )}
        {rows.map((row, i) => {
          const slots = deck.rows[row.id] ?? [];
          if (row.id === UNASSIGNED && !slots.some(Boolean)) return null;
          // Regions list flat under the groups, so no region looks nested in the
          // group above it. Without groups there's nothing to tell apart.
          // (Row 0 is Full frame, above both.)
          const k = i - 1;
          const heading = k < 0 || !pack.groups?.length ? null : k === 0 ? 'Groups' : k === pack.groups.length ? 'Regions' : null;
          return (
            <Fragment key={row.id}>
              {heading && (
                <div className="px-3 pt-1.5 pb-0.5 border-b border-line/60 text-[9px] font-bold uppercase tracking-[0.14em] text-fg4">{heading}</div>
              )}
              <TargetRow
                row={row}
                slots={slots}
                info={info}
                missing={missing}
                conversions={conversions}
                header={header}
                designClips={design[row.id] ?? []}
                liveClips={live[row.id] ?? []}
              />
            </Fragment>
          );
        })}
        {after}
      </div>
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
      .then((items) => live && setInfo(Object.fromEntries(items.map((i) => [i.path, i]))))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [key, indexed]);
  return info;
}

function DeckTabs({ canDelete }: { canDelete: boolean }) {
  const doc = useDecks((s) => s.doc)!;
  const [editing, setEditing] = useState<string | null>(null);
  const [armed, setArmed] = useState<string | null>(null);
  useEffect(() => {
    if (!armed) return;
    const t = setTimeout(() => setArmed(null), 2500);
    return () => clearTimeout(t);
  }, [armed]);
  return (
    <div className="flex items-center gap-1 px-2 py-1 border-b border-line shrink-0 overflow-x-auto">
      {doc.decks.map((d, i) => {
        const active = d.name === doc.active;
        return editing === d.name ? (
          <input
            key={d.name}
            autoFocus
            defaultValue={d.name}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === 'Enter') {
                renameDeck(d.name, (e.target as HTMLInputElement).value);
                setEditing(null);
              }
              if (e.key === 'Escape') setEditing(null);
            }}
            onBlur={(e) => {
              renameDeck(d.name, e.target.value);
              setEditing(null);
            }}
            className="h-6 w-24 px-1.5 text-[11px] rounded bg-bg border border-line2 outline-none"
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
              title={active ? 'Showing this deck — double-click to rename, drag to reorder' : 'Show this deck (what plays does not change)'}
            >
              {d.name}
            </button>
            {canDelete && doc.decks.length > 1 && (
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

/** A deck tab: drag it onto another to reorder. */
function DeckTab({ name, index, className, children }: { name: string; index: number; className: string; children: React.ReactNode }) {
  const { dropProps, hovering } = usePathDrop(
    (paths) => moveDeck(paths[0].slice(DECK_DRAG.length), index),
    (paths) => paths.filter((p) => p.startsWith(DECK_DRAG) && p !== DECK_DRAG + name)
  );
  return (
    <div
      {...dropProps}
      onPointerDown={(e) => startPathDrag(e, () => ({ paths: [DECK_DRAG + name], thumb: null }))}
      className={className + (hovering ? ' ring-1 ring-deck' : '')}
    >
      {children}
    </div>
  );
}

/** The newest playable renders made for this show that aren't in the
 *  active deck yet. Click = add to the deck (in its region's row) and play
 *  it there on DESIGN; drag = file it on a row of your choice. */
function Incoming({ inDeck, labelWidth }: { inDeck: Set<string>; labelWidth: number }) {
  const up = useHub((s) => s.status?.state === 'up');
  const pack = useStore((s) => s.pack);
  const project = useStore((s) => s.project?.dir);
  const [items, setItems] = useState<LibraryItem[]>([]);
  useEffect(() => {
    const show = showName();
    if (!show) return;
    let live = true;
    const load = () =>
      libraryIncoming(show, 16)
        .then((r) => live && setItems(r))
        .catch(() => {});
    load();
    const t = window.setInterval(() => !document.hidden && load(), 4000);
    return () => {
      live = false;
      window.clearInterval(t);
    };
  }, [project, up]);
  const fresh = items.filter((i) => !inDeck.has(i.path));
  if (!fresh.length) return null;
  return (
    <div className="flex items-center gap-2 px-2 py-1 border-b border-amber/40 bg-amber/5 shrink-0">
      <div className={'shrink-0 text-[9px] font-bold tracking-[0.14em] text-amber'} style={{ width: labelWidth }}>
        INCOMING · {fresh.length}
      </div>
      <div className="flex-1 min-w-0 flex gap-1.5 overflow-x-auto py-0.5">
        {fresh.map((it) => (
          <button
            key={it.path}
            onPointerDown={(e) =>
              startPathDrag(e, () => {
                incomingDrag = it;
                return { paths: [it.path], thumb: it.thumb ?? null };
              })
            }
            onClick={async () => {
              if (!(await addToDeck([it]))) return;
              const row = rowFor(it.region);
              if (row !== UNASSIGNED) playSlot({ path: it.path }, row);
              else useStore.getState().toast('Added to Unassigned — drag it onto a region to play it', 'info');
            }}
            title={`${it.name}${it.region ? ` — made for ${targetName(pack, it.region)}` : ''}\nclick: add to this deck and play it on DESIGN · drag: file it on a row`}
            className={
              'group relative shrink-0 rounded-md overflow-hidden border-2 border-amber/60 bg-black ' +
              'w-[114px] h-[64px]'
            }
          >
            {it.thumb && <img src={mediaUrl(it.thumb)} draggable={false} className="absolute inset-0 w-full h-full object-cover" />}
            <span className="absolute inset-x-0 bottom-0 px-1 py-[1px] bg-black/65 text-[9px] text-fg2 truncate">{it.name}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

function TargetRow({
  row,
  slots,
  info,
  missing,
  conversions,
  header,
  designClips,
  liveClips,
}: {
  row: Row;
  slots: Slot[];
  info: Record<string, SlotInfo>;
  missing: Set<string>;
  conversions: Record<string, Job>;
  header: RowHeader;
  designClips: string[];
  liveClips: string[];
}) {
  const playable = row.id !== UNASSIGNED;
  const { dropProps, hovering } = useSlotDrop(row.id);
  const fileHere = useDecks((s) => s.fileOver?.row === row.id);
  // Live plays the wall: the draft's clips don't show, and a click toggles the wall's.
  const wall = useStore((s) => s.route === 'live');
  const draftShown = wall ? [] : designClips;
  const mine = wall ? liveClips : designClips;
  const offDeck = [...new Set([...draftShown, ...liveClips])].filter((p) => !slots.some((s) => s?.path === p));
  return (
    <div
      {...dropProps}
      data-deck-row={row.id}
      className={
        'flex items-stretch gap-2 px-2 py-1 border-b border-line/60 hover:bg-panel2/40 [&:has([data-row-selected])]:bg-design/5' +
        (hovering || fileHere ? ' ring-1 ring-inset ring-deck bg-deck/5' : '')
      }
    >
      {header.render(row, slots.filter(Boolean).length)}
      <div className="flex-1 min-w-0 flex gap-1.5 overflow-x-auto py-0.5">
        {playable && (slots.some(Boolean) || designClips.length > 0 || liveClips.length > 0) ? (
          <StopSlot target={row.id} wall={wall} playing={mine.length > 0} liveOnly={!wall && designClips.length === 0 && liveClips.length > 0} />
        ) : (
          <div className={'shrink-0  w-[44px]'} />
        )}
        {!slots.some(Boolean) && (
          <div className={'flex items-center text-[10px] text-fg4  h-[64px]'}>no clips in this deck — drop one here</div>
        )}
        {slots.map((s, i) =>
          s ? (
            <SlotTile
              key={s.path}
              slot={s}
              info={info[s.path]}
              sourceInfo={s.source ? info[s.source] : undefined}
              conversion={conversions[s.path]}
              row={row.id}
              at={i}
              target={playable ? row.id : null}
              missing={missing.has(s.path)}
              wall={wall}
              playing={mine.includes(s.path)}
              onDesign={draftShown.includes(s.path)}
              onLive={liveClips.includes(s.path)}
            />
          ) : (
            <EmptySlot key={`empty-${i}`} row={row.id} at={i} />
          )
        )}
        <AddGenerator row={row.id} />
        {offDeck.map((path) => (
          <OffDeckTile key={path} path={path} info={info[path]} target={row.id} wall={wall} playing={mine.includes(path)} onDesign={draftShown.includes(path)} onLive={liveClips.includes(path)} />
        ))}
      </div>
    </div>
  );
}

/** A row's silhouette: a group's members stacked, or the region's mask in its colour. */
export function TargetGlyph({ row, pack, big }: { row: Row; pack: PackInfo | null; big?: boolean }) {
  useMaskVersion();
  const size = big ? 'w-8 h-[18px]' : 'w-4 h-3';
  if (row.members) return <GroupChip members={row.members} pack={pack} className={size} />;
  if (row.id === CANVAS_TARGET) return <span className={size + ' shrink-0 rounded-[2px] bg-fg2/70'} />;
  if (row.hue == null) return <span className={size + ' shrink-0 rounded-[2px] border border-dashed border-fg4'} />;
  const mask = getMask(row.id);
  return (
    <span
      className={size + ' shrink-0 rounded-[2px]'}
      style={{
        background: `hsl(${row.hue} 85% 62%)`,
        WebkitMaskImage: mask ? `url(${mask.thumb})` : undefined,
        WebkitMaskSize: '100% 100%',
      }}
    />
  );
}

/** Add a generator to a row: any shader that makes its own picture. */
function AddGenerator({ row }: { row: string }) {
  const catalog = useStore((s) => s.catalog);
  useEffectNames();
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const names = Object.keys(catalog)
    .filter((n) => !needsClip(catalog[n]))
    .sort((a, b) => (catalog[a].kind === catalog[b].kind ? displayName(a).localeCompare(displayName(b)) : catalog[a].kind === 'user' ? -1 : 1));
  const items: MenuItem[] = [
    { heading: 'Add a generator' },
    ...names.map((n) => ({ label: displayName(n), title: catalog[n].description, onClick: () => void addGenerator(n, row) })),
  ];
  return (
    <>
      <button
        onClick={(e) => setMenu({ x: e.clientX, y: e.clientY })}
        title="Add a generator: a shader that makes its own picture, played like a clip"
        className={'shrink-0 rounded-md border border-dashed border-line text-fg4 hover:text-fg hover:border-line2  w-[30px] h-[64px] text-[13px]'}
      >
        ✦
      </button>
      {menu && <ContextMenu x={menu.x} y={menu.y} items={items} onClose={() => setMenu(null)} />}
    </>
  );
}

function EmptySlot({ row, at }: { row: string; at: number }) {
  const { dropProps, hovering } = useSlotDrop(row, at);
  const fileHere = useDecks((s) => s.fileOver?.row === row && s.fileOver?.at === at);
  return (
    <div
      {...dropProps}
      onClick={() => anchorAt(row, at)}
      title="⌘V pastes copied clips here"
      data-deck-slot={at}
      className={'shrink-0 rounded-md border border-dashed ' + (hovering || fileHere ? 'border-deck ' : 'border-line ') + 'w-[114px] h-[64px]'}
    />
  );
}

function SlotTile({
  slot,
  info,
  sourceInfo,
  conversion,
  row,
  at,
  target,
  missing,
  wall,
  playing,
  onDesign,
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
  /** The Live room: clicks play on the wall. */
  wall: boolean;
  /** Plays on the room's leg: a click stops it. */
  playing: boolean;
  onDesign: boolean;
  onLive: boolean;
}) {
  const { dropProps, hovering } = useSlotDrop(row, at);
  const fileHere = useDecks((s) => s.fileOver?.row === row && s.fileOver?.at === at);
  const smoothing = useDecks((s) => s.smoothing[slot.path]);
  const selected = useDecks((s) => s.selected.includes(slot.path));
  const pack = useStore((s) => s.pack);
  const toast = useStore((s) => s.toast);
  const tile = useRef<HTMLDivElement | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const generator = slot.generator ?? null;
  useEffectNames();
  const generatorThumb = useEffectLibrary((s) => (generator ? s.thumbs[generator] : undefined));
  const effectGone = useStore((s) => generator != null && !s.catalog[generator]);
  const name = generator ? displayName(generator) : info?.name ?? slot.path.split('/').pop();
  // A job that just finished counts until the deck poll (2 s) sees its file.
  const justDone = conversion?.status === 'done' && Date.now() / 1000 - (conversion.ended ?? 0) < 5;
  const converting = missing && (conversion?.status === 'running' || conversion?.status === 'queued' || justDone);
  // The job feed knows first, and keeps running while the page is hidden.
  useEffect(() => {
    if (missing && justDone) void loadDecks();
  }, [missing, justDone]);
  const failed = missing && !converting && !!conversion && conversion.status !== 'done' && !!slot.source;
  const thumb = !missing ? info?.thumb : converting || failed ? sourceInfo?.thumb : null;
  const thumbUrl = generator ? generatorThumb : thumb ? mediaUrl(thumb) : null;
  const speed = slot.settings?.rate;
  const title = [
    name,
    generator ? (effectGone ? 'THIS SHADER IS NO LONGER IN THE LIBRARY' : 'Generator: a live shader, so the agent can rework its code') : null,
    [info?.tool, info?.created?.replace('T', ' ').slice(0, 16), info?.score != null ? `score ${info.score}` : null]
      .filter(Boolean)
      .join(' · ') || null,
    info?.region ? `made for ${targetName(pack, info.region)}` : null,
    converting
      ? 'Converting — it lights up when the file lands'
      : failed
      ? `CONVERSION FAILED: ${conversion?.error ?? conversion?.status} — click to try again`
      : missing
      ? 'FILE MISSING — click to Relink (searches the library for where it went)'
      : null,
    onDesign ? 'Playing on DESIGN — TAKE sends it to the wall' : onLive ? 'On the wall (LIVE)' : null,
    !target
      ? 'drag onto a region or group row to play it'
      : playing
      ? `click: stop ${wall ? 'on the wall' : 'on DESIGN'} · drag: move`
      : `click: play on this ${noun(target)} ${wall ? 'on the wall, now' : 'in DESIGN'} · drag: move`,
    generator ? 'right-click: duplicate' : 'right-click: clip settings',
    '⇧-click: select more · ⌘C/⌘X/⌘V copy, cut, paste · ⌘⌫ remove',
  ]
    .filter(Boolean)
    .join('\n');
  const tag = 'px-1 rounded-sm text-[8px] font-bold tracking-wider leading-[12px]';
  return (
    <>
    <div
      {...dropProps}
      ref={tile}
      data-deck-slot={at}
      onPointerDown={(e) =>
        startPathDrag(e, () => {
          incomingDrag = null;
          // A selected tile carries the whole selection along.
          const sel = useDecks.getState().selected;
          return { paths: sel.length > 1 && sel.includes(slot.path) ? inGridOrder(sel) : [slot.path], thumb: info?.thumb ?? null };
        })
      }
      onClick={(e) => {
        // ⇧/⌘-click only selects: building a selection never changes what plays.
        if (e.shiftKey || e.metaKey) return selectSlot(slot.path, row, at, true);
        selectSlot(slot.path, row, at, false);
        if (effectGone) return toast(`${displayName(generator!)} is no longer in the library`, 'warn');
        if (converting) return toast('Still converting', 'info');
        if (failed) return void retryConversion(slot.source!);
        if (missing) return void relinkMissing();
        if (!target) return toast(`Drag this ${generator ? 'generator' : 'clip'} onto a region or group row first`, 'warn');
        if (playing) stopSlot(target, slot.path);
        else playSlot(slot, target);
      }}
      onContextMenu={(e) => {
        e.preventDefault();
        if (generator) setMenu({ x: e.clientX, y: e.clientY });
        else setSettingsOpen(true);
      }}
      title={title}
      aria-pressed={playing}
      className={
        'group relative shrink-0 rounded-md overflow-hidden border-2 bg-black cursor-pointer ' +
        'w-[114px] h-[64px]' +
        ' ' +
        (hovering || fileHere
          ? 'border-deck'
          : failed
          ? 'border-bad/70 border-dashed'
          : converting
          ? 'border-deck/60 border-dashed'
          : missing
          ? 'border-amber/70 border-dashed'
          : onDesign
          ? 'border-design shadow-[0_0_10px_rgb(var(--design)/0.45)]'
          : generator
          ? 'border-accent-violet/35 hover:border-accent-violet/70'
          : 'border-line hover:border-line2')
      }
    >
      {thumbUrl ? (
        <img
          src={thumbUrl}
          alt=""
          draggable={false}
          className={'absolute inset-0 w-full h-full object-cover ' + (onDesign || onLive ? '' : 'opacity-60 group-hover:opacity-90')}
        />
      ) : (
        <div className="absolute inset-0 flex items-center justify-center text-[9px] text-fg4 bg-panel2 px-1 text-center">
          {effectGone ? '⚠ shader gone' : missing && !converting && !failed ? '⚠ missing' : converting || failed ? '' : 'no preview'}
        </div>
      )}
      {(converting || failed) && (
        <div className={'absolute inset-0 flex items-center justify-center bg-black/55 text-[9px] font-medium ' + (failed ? 'text-bad' : 'text-fg2 animate-pulse')}>
          {failed ? '⚠ failed' : 'converting…'}
        </div>
      )}
      {selected && <span className="absolute inset-0 rounded-[4px] ring-[3px] ring-inset ring-white bg-white/20 pointer-events-none" />}
      {smoothing != null && (
        <span className="absolute bottom-[3px] right-[3px] num text-[8px] font-bold px-1 rounded-sm bg-black/70 text-fg2 animate-pulse">smoothing {smoothing}×</span>
      )}
      {speed != null && speed !== 1 && (
        <span className="absolute top-[3px] left-[3px] num text-[8px] font-bold px-1 rounded-sm bg-black/70 text-fg2">
          {speed < 0 ? '◀' : ''}×{Math.abs(speed).toFixed(Math.abs(speed) % 1 ? 2 : 0)}
        </span>
      )}
      {onLive && <span className="absolute inset-x-0 top-0 h-[3px] bg-live" />}
      {(onDesign || onLive) && (
        <span className="absolute top-[4px] left-[3px] flex gap-[2px]">
          {onDesign && <span className={tag + ' bg-design text-black'}>DESIGN</span>}
          {onLive && <span className={tag + ' bg-live text-white'}>LIVE</span>}
        </span>
      )}
      {info?.score != null && (
        <span className="absolute top-[3px] right-[16px] num text-[9px] font-bold px-1 rounded-sm bg-black/70 text-amber">{info.score}</span>
      )}
      <button
        onClick={(e) => {
          e.stopPropagation();
          void removeSlot(slot.path);
        }}
        className="absolute top-0 right-0 w-4 h-4 text-[10px] leading-none bg-black/70 text-fg3 hidden group-hover:block hover:text-bad"
        title={
          (generator ? 'Remove from this deck (the shader stays under Generators; these dials go with the slot)' : 'Remove from this deck (the file stays in the library)') +
          (onLive && !wall ? '\nIt is on the wall (LIVE): it keeps playing there as an OFF DECK tile until the next TAKE' : onLive ? '\nIt keeps playing on the wall as an OFF DECK tile until you stop it' : '')
        }
      >
        ✕
      </button>
      <span className="absolute inset-x-0 bottom-0 px-1 py-[1px] bg-black/65 text-[9px] text-fg2 truncate">
        {generator && <span className="text-accent-violet">✦ </span>}
        {name}
      </span>
    </div>
    {menu && generator && (
      <ContextMenu x={menu.x} y={menu.y} items={[{ label: 'Duplicate', title: 'Another slot with the same dials, to tune as a second look', onClick: () => void duplicateGenerator(slot.path) }]} onClose={() => setMenu(null)} />
    )}
    {settingsOpen && (
      <ClipSettingsPanel slot={slot} info={info} row={row} anchor={tile.current} onClose={() => setSettingsOpen(false)} />
    )}
    </>
  );
}

const noun = (target: string) => (targetGroup(target) != null ? 'group' : 'region');

/** Something this row plays that no tile of this deck shows: its layer moved here
 *  with its clip, the deck tab changed under it, or its slot was removed while it was
 *  live. After the row's slots, so the slot columns hold still. Click stops it on the
 *  room's leg, like its tile would; in Design one only the wall plays goes back on
 *  the deck. */
function OffDeckTile({
  path,
  info,
  target,
  wall,
  playing,
  onDesign,
  onLive,
}: {
  path: string;
  info?: SlotInfo;
  target: string;
  wall: boolean;
  playing: boolean;
  onDesign: boolean;
  onLive: boolean;
}) {
  const design = useStore((s) => s.sceneJson);
  const live = useStore((s) => s.liveSceneJson);
  const generator = useMemo(() => (isGeneratorPath(path) ? generatorEffect(design, path) ?? generatorEffect(live, path) : null), [path, design, live]);
  useEffectNames();
  const generatorThumb = useEffectLibrary((s) => (generator ? s.thumbs[generator] : undefined));
  const thumbUrl = generator ? generatorThumb : info?.thumb ? mediaUrl(info.thumb) : null;
  const name = generator ? displayName(generator) : info?.name ?? path.split('/').pop();
  return (
    <button
      data-deck-offdeck={path}
      onClick={() => (playing ? stopSlot(target, path) : void restoreToDeck(path, target))}
      title={
        `${name}\nNot in this deck, but this ${noun(target)} plays it` +
        (wall
          ? ' on the wall — click to stop it'
          : onDesign
          ? ' on DESIGN — click to stop it (TAKE to stop it on the wall too)'
          : ' on the wall. It disappears at the next TAKE.\nClick to put it back on this deck (the wall is not touched)')
      }
      className={
        'relative shrink-0 rounded-md overflow-hidden border-2 border-dashed bg-black w-[114px] h-[64px] cursor-pointer ' +
        (onDesign ? 'border-design shadow-[0_0_10px_rgb(var(--design)/0.45)]' : 'border-live/70 hover:border-live')
      }
    >
      {thumbUrl && <img src={thumbUrl} alt="" draggable={false} className="absolute inset-0 w-full h-full object-cover" />}
      {onLive && <span className="absolute inset-x-0 top-0 h-[3px] bg-live" />}
      <span className="absolute top-[4px] left-[3px] flex gap-[2px] text-[8px] font-bold tracking-wider leading-[12px] whitespace-nowrap">
        {onDesign && <span className="px-1 rounded-sm bg-design text-black">DESIGN</span>}
        {onLive && <span className="px-1 rounded-sm bg-live text-white">LIVE</span>}
        <span className="px-1 rounded-sm bg-black/70 text-fg2">OFF DECK</span>
      </span>
      <span className="absolute inset-x-0 bottom-0 px-1 py-[1px] bg-black/65 text-[9px] text-fg2 truncate text-left">
        {generator && <span className="text-accent-violet">✦ </span>}
        {name}
      </span>
    </button>
  );
}

/** The row's "nothing" choice — the radio group's off position. */
function StopSlot({ target, wall, playing, liveOnly }: { target: string; wall: boolean; playing: boolean; liveOnly: boolean }) {
  return (
    <button
      onClick={() => playing && stopSlot(target)}
      aria-pressed={!playing}
      title={
        playing && wall
          ? `Stop this ${noun(target)}’s clip on the wall`
          : playing
          ? `Stop this ${noun(target)}’s clip on DESIGN (TAKE to stop it on the wall too)`
          : liveOnly
          ? 'Nothing plays here on DESIGN — the wall still shows a clip until TAKE'
          : `Nothing plays on this ${noun(target)} — click a clip to play it`
      }
      className={
        'shrink-0 flex flex-col items-center justify-center gap-0.5 rounded-md border-2 ' +
        'w-[44px] h-[64px] text-[13px]' +
        ' ' +
        (playing ? 'border-line text-fg3 hover:border-line2 hover:text-fg cursor-pointer' : 'border-line2 bg-panel2 text-fg2 cursor-default')
      }
    >
      <span>■</span>
      <span className="text-[8px] font-bold tracking-wider">{playing ? 'STOP' : 'NONE'}</span>
    </button>
  );
}
