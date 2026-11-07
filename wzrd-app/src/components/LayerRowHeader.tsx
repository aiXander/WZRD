// A deck row's header (show-room D4): the row is a layer, so this is that layer's
// mixer strip, merged in from the old Layers tab. Name + silhouette, a CUED / NEW /
// EDITED / STOPS tag when the draft's copy differs from the wall's (AGENT when an
// agent made the difference), the FX count (the chain's names on hover; click = aim
// it, the side panel is its FX stack), "lights: …" (the target popover), the row
// auto-pilot (Off / Next / Random, D9), then M / S and the opacity fader with the slim
// wall fader under it, on the aimed leg like every mixer control.
//
// A dormant row (its layer is in neither leg: removed, or dropped by an agent's edit)
// shows dimmed with its saved target; firing one of its clips brings the layer back.
// A click aims the layer; right-click: rename, duplicate, delete.

import { memo, useState } from 'react';
import { clearLayerMemory, controlLeg, deleteLayer, duplicateLayer, MIX, renameLayer, setOpacity, setWall, toggleMute, toggleSolo, aimLayer } from '../state/actions';
import { setRowAutopilot, type DeckRow } from '../state/decks';
import { effectLabel, useEffectNames } from '../state/effectLibrary';
import { readChain } from '../state/fxChain';
import { layerFeed, layerHow, layerHue, layerTitle, prettify, type Layer } from '../state/scene';
import { useControlLeg, useStore } from '../state/store';
import { openLayerTarget } from '../state/targetPicker';
import { ContextMenu } from '../ui/ContextMenu';
import { Fader } from '../ui/Fader';
import { InlineEdit } from '../ui/primitives';
import { MuteButton, RegionGlyph, WALL_TITLE, WallFader } from './Mixer';

export const ROW_HEADER_W = 236;

/** How the draft's copy of a row's layer differs from the wall's. */
export type RowTag = 'NEW' | 'CUED' | 'EDITED' | 'STOPS' | null;

const TAG_STYLE: Record<Exclude<RowTag, null>, { cls: string; title: string }> = {
  NEW: { cls: 'bg-design/20 text-design', title: 'Only in the draft: TAKE sends it to the wall' },
  CUED: { cls: 'bg-design text-black', title: 'The draft plays something else here: TAKE sends it' },
  EDITED: { cls: 'bg-amber/20 text-amber', title: 'Its effects differ from the wall’s: TAKE sends them' },
  STOPS: { cls: 'bg-live/20 text-live', title: 'Only on the wall: TAKE takes it off' },
};

const AUTOPILOT = [null, 'next', 'random'] as const;
const AUTOPILOT_TITLE = {
  off: 'Auto-pilot off. Click: Next, the row plays its next clip each time one finishes a loop (a generator every 8 bars), skipping NEW tiles',
  next: 'Auto-pilot: Next. Click: Random',
  random: 'Auto-pilot: Random. Click: off',
};

/** "Windows · as one", "all regions", "Full frame". */
export function lightsLabel(layer: Pick<Layer, 'select'>, pack: Parameters<typeof layerTitle>[1]): string {
  const s = layer.select ?? {};
  if (s.canvas) return 'Full frame';
  if (s.all) return s.merge ? 'all regions · as one' : 'all regions';
  const how = layerHow(layer as Layer);
  return layerTitle(layer as Layer, pack) + (how ? ` · ${how}` : '');
}

export const LayerRowHeader = memo(function LayerRowHeader({
  row,
  draft,
  live,
  tag,
}: {
  row: DeckRow;
  /** The row's layer in each leg's scene (structure only, `scene.ts::layerStructure`). */
  draft: Layer | null;
  live: Layer | null;
  tag: RowTag;
}) {
  useEffectNames();
  const pack = useStore((s) => s.pack);
  const catalog = useStore((s) => s.catalog);
  const leg = useControlLeg();
  const id = row.layer!;
  const selected = useStore((s) => s.selectedLayerId === id);
  const agent = useStore((s) => s.agentCues.includes(id));
  const pins = useStore((s) => s.overrides[leg][id]);
  const anySolo = useStore((s) => Object.values(s.overrides[leg]).some((r) => (r[MIX.solo] ?? 0) > 0.5));
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [renaming, setRenaming] = useState(false);

  const onLeg = leg === 'live' ? live : draft;
  const shown = onLeg ?? draft ?? live;
  const opacity = pins?.[MIX.opacity] ?? 1;
  const wall = pins?.[MIX.wall] ?? 0;
  const mute = (pins?.[MIX.mute] ?? 0) > 0.5;
  const solo = (pins?.[MIX.solo] ?? 0) > 0.5;
  const silenced = mute || (anySolo && !solo);
  const chain = shown ? readChain(shown, catalog) : null;
  const fx = chain?.fx ?? [];
  const memory = !!shown && typeof shown.effect === 'string' && catalog[shown.effect]?.memory === true;
  const feed = shown ? layerFeed(shown) : null;
  const name = prettify(id);
  const hue = layerHue(shown ?? { id, select: row.select, effect: null }, pack, 0);
  const mode = row.autopilot?.mode ?? null;
  const nextMode = AUTOPILOT[(AUTOPILOT.indexOf(mode) + 1) % AUTOPILOT.length];
  const otherLegOnly = !onLeg && !row.dormant;
  const ride = (fn: () => void) => () => {
    if (onLeg && controlLeg() === leg) fn();
  };

  return (
    <>
      <div
        data-row-selected={selected ? '' : undefined}
        onClick={() => !row.dormant && !renaming && aimLayer(id)}
        onContextMenu={(e) => {
          e.preventDefault();
          if (!row.dormant) setMenu({ x: e.clientX, y: e.clientY });
        }}
        title={
          row.dormant
            ? `${name} is in neither leg (removed, or not made yet): its clips stay on this row. Fire one to bring the layer on ${lightsLabel(row, pack)}.`
            : `${name} · lights ${lightsLabel(shown ?? row, pack)}\nclick: aim it (its FX stack opens on the right) · right-click: rename, duplicate, delete`
        }
        className={
          'shrink-0 flex flex-col justify-center gap-[3px] pl-1 pr-1.5 py-0.5 rounded-md min-w-0 ' +
          (row.dormant ? 'opacity-50 cursor-default ' : 'cursor-pointer ') +
          (selected ? 'bg-raised ring-1 ring-design/60' : row.dormant ? '' : 'hover:bg-panel2')
        }
        style={{ width: ROW_HEADER_W }}
      >
        <div className="flex items-center gap-1.5 min-w-0">
          <RegionGlyph layer={shown ?? { id, select: row.select, effect: null }} pack={pack} size={14} dim={silenced} />
          {renaming ? (
            <InlineEdit value={id} onCommit={(v) => renameLayer(id, v)} onDone={() => setRenaming(false)} editing className="text-[12px] flex-1 w-0" />
          ) : (
            <span className={'truncate text-[12px] font-medium ' + (silenced ? 'text-fg3' : 'text-fg')}>{name}</span>
          )}
          {feed != null && (
            <span className="shrink-0 text-[8px] font-bold tracking-wider px-1 rounded-sm bg-feed text-black" title={`Shows the ${feed} feed: pictures another program sends, changing on their own`}>
              FEED
            </span>
          )}
          {row.dormant && <span className="shrink-0 text-[8px] font-bold tracking-wider px-1 rounded-sm bg-panel2 text-fg3">DORMANT</span>}
          {agent && (
            <span className="shrink-0 px-1 rounded-sm bg-amber/80 text-black text-[8px] font-bold tracking-wider" title="An agent made this change: TAKE sends it with yours">
              AGENT
            </span>
          )}
          {tag && (
            <span className={'shrink-0 text-[8px] font-bold tracking-wider px-1 rounded-sm ' + TAG_STYLE[tag].cls} title={TAG_STYLE[tag].title}>
              {tag}
            </span>
          )}
          {!row.dormant && (
            <button
              onClick={(e) => {
                e.stopPropagation();
                aimLayer(id);
              }}
              title={fx.length ? `Effects, in signal order: ${fx.map((e) => effectLabel(e.effect)).join(' → ')}\nclick: its FX stack` : 'No effects: the clip as it is. Click: its FX stack (+ Add effect)'}
              className={'ml-auto shrink-0 h-4 px-1 rounded border text-[9px] num ' + (fx.length ? 'border-accent-violet/50 text-accent-violet' : 'border-line2 text-fg4')}
            >
              {fx.length} fx
            </button>
          )}
        </div>
        <div className="flex items-center gap-1 min-w-0">
          <button
            disabled={!shown}
            onClick={(e) => {
              e.stopPropagation();
              if (shown) openLayerTarget(e.currentTarget, shown);
            }}
            className="min-w-0 truncate text-left text-[10px] text-fg3 hover:text-fg disabled:hover:text-fg3"
            title={shown ? 'What this layer lights: click to change' : undefined}
          >
            lights: {lightsLabel(shown ?? row, pack)}
          </button>
          {!row.dormant && (
            <button
              onClick={(e) => {
                e.stopPropagation();
                void setRowAutopilot(id, nextMode);
              }}
              title={AUTOPILOT_TITLE[mode ?? 'off']}
              className={'ml-auto shrink-0 h-4 px-1 rounded text-[9px] ' + (mode ? 'bg-deck/20 text-deck font-semibold' : 'text-fg4 hover:text-fg')}
            >
              ⟳ {mode ?? 'off'}
            </button>
          )}
        </div>
        {!row.dormant && (
          <div
            className={'flex items-center gap-1 ' + (otherLegOnly ? 'opacity-40 pointer-events-none' : '')}
            onClick={(e) => e.stopPropagation()}
            title={otherLegOnly ? (leg === 'live' ? 'Only in the draft: TAKE sends it, or cue to ride it' : 'Only on the wall: aim at the wall to ride it') : undefined}
          >
            {memory && (
              <button
                title="Clear memory: the layer regrows from empty"
                onClick={ride(() => clearLayerMemory(id))}
                className="w-5 h-5 rounded text-[11px] leading-none border border-line2 text-fg3 hover:text-fg"
              >
                ↺
              </button>
            )}
            <MuteButton on={mute} title="Mute (M)" onClick={ride(() => toggleMute(id))} />
            <button
              title="Solo (S) — ⇧-click to add to the solo set"
              onClick={(e) => onLeg && controlLeg() === leg && toggleSolo(id, !e.shiftKey)}
              className={'w-6 h-6 rounded text-[10px] font-bold border ' + (solo ? 'bg-amber border-amber text-black' : 'border-line2 text-fg3 hover:text-fg hover:border-fg4')}
            >
              S
            </button>
            <div className="flex-1 min-w-0 flex flex-col gap-0.5">
              <Fader
                value={opacity}
                min={0}
                max={1}
                defaultValue={1}
                onChange={(v) => onLeg && controlLeg() === leg && setOpacity(id, v)}
                format={(v) => `${Math.round(v * 100)}`}
                color={`hsl(${hue} 85% 62%)`}
                size="xs"
                title="Layer opacity — double-click: 100%"
              />
              <WallFader value={wall} title={WALL_TITLE} onChange={(v) => onLeg && controlLeg() === leg && setWall(id, v)} />
            </div>
          </div>
        )}
      </div>
      {menu && (
        <span onClick={(e) => e.stopPropagation()}>
          <ContextMenu
            x={menu.x}
            y={menu.y}
            items={[
              { label: 'Rename…', title: 'Only on a cue: the wall’s faders are keyed by the name', onClick: () => setRenaming(true) },
              { label: 'Duplicate', onClick: () => duplicateLayer(id) },
              { label: 'Delete layer', danger: true, title: 'From the draft (the wall keeps it until TAKE); its clips stay on this row. ⌘Z restores it', onClick: () => void deleteLayer(id) },
            ]}
            onClose={() => setMenu(null)}
          />
        </span>
      )}
    </>
  );
});

/** Unassigned: clips filed with no layer to play on. */
export function UnassignedHeader() {
  return (
    <div className="shrink-0 flex items-center pl-1 text-[12px] text-fg3" style={{ width: ROW_HEADER_W }} title="Clips with no layer to play on: drag one onto a layer’s row">
      Unassigned
    </div>
  );
}
