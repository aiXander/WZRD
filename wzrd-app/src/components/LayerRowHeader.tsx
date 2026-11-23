// A deck row's header: the row is a layer, so this is that layer's
// mixer strip, merged in from the old Layers tab. Name + silhouette, a CUED / NEW /
// EDITED / STOPS tag when the draft's copy differs from the wall's (AGENT when an
// agent made the difference), the blend dropdown (how its light meets the rows above:
// `scene.ts::BLEND_MODES`, tinted when not `add`) and the FX count
// (the chain's names on hover; click = jump to its FX stack, `FxStack.tsx::revealFx`),
// "lights: …" (the target popover), the row auto-play (⟳ toggles it, ▾ its order and
// play time: `AutoPlayControls.tsx`), then
// ■ (stop what the row plays, faded over the CLIP master) and the opacity fader, on the
// aimed leg like every mixer control. The selected row's outline is the aim's colour.
//
// A dormant row (its layer is in neither leg: removed, or dropped by an agent's edit)
// shows dimmed with its saved target; firing one of its clips brings the layer back.
// Its right-click offers New layer… and Delete layer (the row and its clips go, after a confirm).
// Every row's right-click carries "New layer…" (⌘N): the popover opens on this header.
// A click aims the layer; double-click the name (or right-click → Rename) renames it,
// on either leg: the name is a display name (`decks.ts::layerName`), the id stays.
// "lights" is a chip that opens the target popover (`LayerTargetPopover.tsx`).
// TOO HEAVY: the engine refused the bake of the row's effect or one of its stages (the
// `bakes` channel), so the layer stays dark; hover says why, a click opens the limits.
// Drag a header by its name or lights line to reorder the rows (`rowDrag.ts`).

import { memo, useRef, useState } from 'react';
import { clearLayerMemory, controlLeg, deleteLayer, duplicateLayer, MIX, releaseMuteSolo, setLayerBlend, setOpacity, stopLayer, aimLayer } from '../state/actions';
import { clipsOfLayers } from '../state/clips';
import type { Autopilot } from '../state/deckRows';
import { autoplayOn, setLayerLabel, setRowAutopilot, useLayerName, type DeckRow } from '../state/decks';
import { holdLabel, RowAutoPlayPopover } from './AutoPlayControls';
import { effectLabel, useEffectNames } from '../state/effectLibrary';
import { readChain } from '../state/fxChain';
import { BLEND_MODES, layerFeed, layerHow, layerHue, layerTitle, type BlendMode, type Layer } from '../state/scene';
import { useControlLeg, useStore, type BakeRefusal } from '../state/store';
import { showEngineLimits } from '../routes/Debug';
import { NEW_LAYER_TITLE, openLayerTarget, openNewLayer } from '../state/targetPicker';
import { AGENT_REF_LABEL, AGENT_REF_TITLE, copyLayerRef } from '../ui/agentRef';
import { ContextMenu } from '../ui/ContextMenu';
import { Fader } from '../ui/Fader';
import { InlineEdit } from '../ui/primitives';
import { revealFx } from './FxStack';
import { RegionGlyph } from './Mixer';
import { startRowDrag } from './rowDrag';

export const ROW_HEADER_W = 184;

/** How the draft's copy of a row's layer differs from the wall's. */
export type RowTag = 'NEW' | 'CUED' | 'EDITED' | 'STOPS' | null;

const TAG_STYLE: Record<Exclude<RowTag, null>, { cls: string; title: string }> = {
  NEW: { cls: 'bg-design/20 text-design', title: 'Only in the draft: TAKE sends it to the wall' },
  CUED: { cls: 'bg-design text-black', title: 'The draft plays something else here: TAKE sends it' },
  EDITED: { cls: 'bg-amber/20 text-amber', title: 'Its effects differ from the wall’s: TAKE sends them' },
  STOPS: { cls: 'bg-live/20 text-live', title: 'Only on the wall: TAKE takes it off' },
};

function autoplayTitle(a: Autopilot | null): string {
  const how = a ? `${a.mode === 'random' ? 'shuffled' : 'in row order'}, each tile for ${holdLabel(a.hold) === 'auto' ? 'one loop (a generator 8 bars)' : holdLabel(a.hold)} unless it has its own time` : '';
  return autoplayOn(a)
    ? `Auto-play on: ${how}. Click: off · ▾: order and play time`
    : 'Auto-play off. Click: on, the row plays its next tile each time one’s time is up (skipping NEW and skipped tiles) · ▾: order and play time';
}

/** The row's refused bake, on either leg: its layer's own effect or one of its stages. */
function useBakeRefusal(draft: Layer | null, live: Layer | null): BakeRefusal | null {
  return useStore((s) => {
    const hit = (layer: Layer | null, list: BakeRefusal[]) => {
      if (!layer || !list.length) return null;
      const ids = new Set([layer.id, ...(layer.stages ?? []).map((st) => st.id)]);
      return list.find((r) => ids.has(r.layer)) ?? null;
    };
    return hit(live, s.bakes.live) ?? hit(draft, s.bakes.design);
  });
}

function tooHeavyTitle(r: BakeRefusal, lights: string): string {
  const s = (ms: number) => `${(ms / 1000).toFixed(ms < 10_000 ? 1 : 0)} s`;
  return (
    'This shader is too resource-intensive for its current settings.\n' +
    `${effectLabel(r.effect)}'s one-time setup (its bake) would take ≈ ${s(r.ms)} of GPU over this layer's area ` +
    `(lights: ${lights}), past the engine's ${s(r.limit_ms)} limit, so ` +
    (r.dark ? 'the layer stays dark.' : 'the layer keeps its look from before the edit.') +
    '\nTry a smaller area (a region instead of the full frame) or a lighter shader.' +
    '\nClick: the engine limits (Debug room)'
  );
}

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
  const [blendMenu, setBlendMenu] = useState<{ x: number; y: number } | null>(null);
  const [renaming, setRenaming] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const newLayer = { label: 'New layer…', title: NEW_LAYER_TITLE, onClick: () => openNewLayer(box.current) };

  const onLeg = leg === 'live' ? live : draft;
  const shown = onLeg ?? draft ?? live;
  const opacity = pins?.[MIX.opacity] ?? 1;
  const mute = (pins?.[MIX.mute] ?? 0) > 0.5;
  const solo = (pins?.[MIX.solo] ?? 0) > 0.5;
  const silenced = mute || (anySolo && !solo);
  // What the ■ stops: the row's layer plays a clip or a generator on the aimed leg.
  const playing = !!onLeg && (clipsOfLayers([onLeg])[id]?.length ?? 0) > 0;
  const chain = shown ? readChain(shown, catalog) : null;
  const fx = chain?.fx ?? [];
  const memory = !!shown && typeof shown.effect === 'string' && catalog[shown.effect]?.memory === true;
  const blend: BlendMode = shown?.blend ?? 'add';
  const feed = shown ? layerFeed(shown) : null;
  const name = useLayerName(id);
  // Only a layer the draft has moves: row order is the draft's (`actions.ts::moveLayer`).
  const movable = !!draft && !row.dormant;
  const hue = layerHue(shown ?? { id, select: row.select, effect: null }, pack, 0);
  const pilot = row.autopilot;
  const autoOn = autoplayOn(pilot);
  const [autoMenu, setAutoMenu] = useState<HTMLElement | null>(null);
  const otherLegOnly = !onLeg && !row.dormant;
  const refusal = useBakeRefusal(draft, live);
  const ride = (fn: () => void) => () => {
    if (onLeg && controlLeg() === leg) fn();
  };

  return (
    <>
      <div
        ref={box}
        data-row-header=""
        data-row-selected={selected ? '' : undefined}
        onClick={() => !row.dormant && !renaming && aimLayer(id)}
        onPointerDown={movable && !renaming ? (e) => startRowDrag(e, id) : undefined}
        onContextMenu={(e) => {
          e.preventDefault();
          setMenu({ x: e.clientX, y: e.clientY });
        }}
        title={
          row.dormant
            ? `${name} is in neither leg (removed, or not made yet): its clips stay on this row. Fire one to bring the layer on ${lightsLabel(row, pack)} · right-click: new layer, delete the row`
            : `${name} · lights ${lightsLabel(shown ?? row, pack)}\nclick: aim it (its FX stack opens on the right) · double-click the name: rename${movable ? ' · drag: reorder' : ''} · right-click: rename, duplicate, new layer, copy for agent, delete`
        }
        className={
          'shrink-0 flex flex-col justify-center gap-[2px] pl-1 pr-1 py-0.5 rounded-md min-w-0 ' +
          (row.dormant ? 'opacity-50 cursor-default ' : 'cursor-pointer ') +
          (selected ? 'bg-raised ring-1 ring-deck/70' : row.dormant ? '' : 'hover:bg-panel2')
        }
        style={{ width: ROW_HEADER_W }}
      >
        <div data-row-grip="" className="flex items-center gap-1.5 min-w-0">
          <RegionGlyph layer={shown ?? { id, select: row.select, effect: null }} pack={pack} size={14} dim={silenced} />
          {renaming ? (
            <InlineEdit value={name} onCommit={(v) => void setLayerLabel(id, v)} onDone={() => setRenaming(false)} editing className="text-[12px] flex-1 w-0" />
          ) : (
            <span
              className={'truncate text-[12px] font-medium ' + (silenced ? 'text-fg3' : 'text-fg')}
              onDoubleClick={(e) => {
                e.stopPropagation();
                if (!row.dormant) setRenaming(true);
              }}
            >
              {name}
            </span>
          )}
          {feed != null && (
            <span className="shrink-0 text-[8px] font-bold tracking-wider px-1 rounded-sm bg-feed text-black" title={`Shows the ${feed} feed: pictures another program sends, changing on their own`}>
              FEED
            </span>
          )}
          {row.dormant && <span className="shrink-0 text-[8px] font-bold tracking-wider px-1 rounded-sm bg-panel2 text-fg3">DORMANT</span>}
          {/* Only while the row still differs from the wall: an agent's edit can reach the
              wall without a TAKE (the draft following live), which never clears agentCues. */}
          {agent && tag && (
            <span className="shrink-0 px-1 rounded-sm bg-amber/80 text-black text-[8px] font-bold tracking-wider" title="An agent made this change: TAKE sends it with yours">
              AGENT
            </span>
          )}
          {tag && (
            <span className={'shrink-0 text-[8px] font-bold tracking-wider px-1 rounded-sm ' + TAG_STYLE[tag].cls} title={TAG_STYLE[tag].title}>
              {tag}
            </span>
          )}
          {refusal && (
            <button
              className="shrink-0 text-[8px] font-bold tracking-wider px-1 rounded-sm bg-bad text-black hover:brightness-110"
              title={tooHeavyTitle(refusal, lightsLabel(shown ?? row, pack))}
              onClick={(e) => {
                e.stopPropagation();
                showEngineLimits();
              }}
              onPointerDown={(e) => e.stopPropagation()}
            >
              TOO HEAVY
            </button>
          )}
          {!row.dormant && (
            <button
              disabled={!shown}
              onClick={(e) => {
                e.stopPropagation();
                const r = e.currentTarget.getBoundingClientRect();
                setBlendMenu({ x: r.left, y: r.bottom + 2 });
              }}
              title={`Blend: ${BLEND_MODES.find((m) => m.mode === blend)?.title}. Layers draw top row first, so a row blends over the rows above it. Click: change`}
              className={
                'ml-auto shrink-0 h-4 px-1 rounded border text-[9px] leading-none disabled:opacity-40 ' +
                (blend === 'add' ? 'border-line2 text-fg4 hover:text-fg' : 'border-accent-violet/50 text-accent-violet')
              }
            >
              {blend}
            </button>
          )}
          {!row.dormant && (
            <button
              onClick={(e) => {
                e.stopPropagation();
                revealFx(id);
              }}
              title={fx.length ? `Effects, in signal order: ${fx.map((e) => effectLabel(e.effect)).join(' → ')}\nclick: open its FX stack, the last effect's dials` : 'No effects: the clip as it is. Click: its FX stack (+ Add effect)'}
              className={'shrink-0 h-4 px-1 rounded border text-[9px] num ' + (fx.length ? 'border-accent-violet/50 text-accent-violet' : 'border-line2 text-fg4')}
            >
              {fx.length} fx
            </button>
          )}
        </div>
        <div data-row-grip="" className="flex items-center gap-1 min-w-0">
          <span className="shrink-0 text-[10px] text-fg4">lights</span>
          <button
            disabled={!shown}
            onClick={(e) => {
              e.stopPropagation();
              if (shown) openLayerTarget(e.currentTarget, shown);
            }}
            className="min-w-0 h-4 pl-1 pr-0.5 flex items-center gap-0.5 rounded border border-line2 text-[10px] text-fg2 hover:text-fg hover:border-fg4 hover:bg-panel2 disabled:border-transparent disabled:hover:bg-transparent disabled:hover:text-fg2"
            title={shown ? 'What this layer lights: tick regions or a group, and how it takes several (as one surface, each separately, one at a time). On the wall it changes at once' : undefined}
          >
            <span className="truncate">{lightsLabel(shown ?? row, pack)}</span>
            {shown && <span className="shrink-0 text-[8px] text-fg3">▾</span>}
          </button>
          {!row.dormant && (
            <span className={'ml-auto shrink-0 h-4 flex items-center rounded text-[9px] ' + (autoOn ? 'bg-deck/20 text-deck font-semibold' : 'text-fg4')}>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  void setRowAutopilot(id, { off: autoOn });
                }}
                title={autoplayTitle(pilot)}
                className="h-4 pl-1 pr-0.5 hover:text-fg"
              >
                ⟳ {autoOn ? `${pilot.mode === 'random' ? '⤨ ' : ''}${holdLabel(pilot.hold)}` : 'off'}
              </button>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  setAutoMenu(autoMenu ? null : e.currentTarget);
                }}
                title="Auto-play: order (row order or shuffle) and play time"
                className="h-4 pr-1 text-[8px] hover:text-fg"
              >
                ▾
              </button>
            </span>
          )}
        </div>
        {!row.dormant && (
          <div
            className={'flex items-center gap-1 ' + (otherLegOnly ? 'opacity-40 pointer-events-none' : '')}
            onClick={(e) => e.stopPropagation()}
            title={otherLegOnly ? (leg === 'live' ? 'Only in the draft: TAKE sends it, or cue to ride it' : 'Only on the wall: aim at the wall to ride it') : undefined}
          >
            <button
              disabled={!playing}
              title={
                !playing
                  ? `Nothing plays on this layer ${leg === 'live' ? 'on the wall' : 'in the draft'}`
                  : leg === 'live'
                  ? 'Stop (M): this layer goes dark on the wall now, fading out over the CLIP master (it stays, with its effects)'
                  : 'Stop (M): cue a stop, this layer goes dark in the draft (fading over the CLIP master); TAKE sends it'
              }
              onClick={ride(() => stopLayer(id))}
              data-midi="layer.#.stop"
              className="shrink-0 w-5 h-4 rounded text-[9px] leading-none border border-line2 text-fg2 hover:text-deck hover:border-deck disabled:opacity-35 disabled:hover:text-fg2 disabled:hover:border-line2"
            >
              ■
            </button>
            {(mute || solo) && (
              <button
                title={`${mute ? 'Muted' : 'Soloed'} by an older session (the M / S buttons are gone). Click: release it`}
                onClick={ride(() => releaseMuteSolo(id))}
                className="shrink-0 h-4 px-1 rounded-sm bg-amber/80 text-black text-[8px] font-bold tracking-wider"
              >
                {mute ? 'MUTED' : 'SOLO'}
              </button>
            )}
            <div className="flex-1 min-w-0">
              <Fader
                value={opacity}
                min={0}
                max={1}
                defaultValue={1}
                onChange={(v) => onLeg && controlLeg() === leg && setOpacity(id, v)}
                format={(v) => `${Math.round(v * 100)}`}
                color={`hsl(${hue} 85% 62%)`}
                size="xs"
                midi="layer.#.opacity"
                title="Layer opacity — double-click: 100%"
              />
            </div>
          </div>
        )}
      </div>
      {autoMenu && <RowAutoPlayPopover layer={id} autopilot={pilot} anchor={autoMenu} onClose={() => setAutoMenu(null)} />}
      {blendMenu && (
        <span onClick={(e) => e.stopPropagation()}>
          <ContextMenu
            x={blendMenu.x}
            y={blendMenu.y}
            items={BLEND_MODES.map((m) => ({
              label: m.mode,
              title: m.title,
              checked: m.mode === blend,
              onClick: () => ride(() => setLayerBlend(id, m.mode))(),
            }))}
            onClose={() => setBlendMenu(null)}
          />
        </span>
      )}
      {menu && (
        <span onClick={(e) => e.stopPropagation()}>
          <ContextMenu
            x={menu.x}
            y={menu.y}
            items={
              row.dormant
                ? [newLayer, { label: 'Delete layer', danger: true, title: 'This row and its clips leave every deck (the files stay in the media library). Asks first', onClick: () => void deleteLayer(id) }]
                : [
                    { label: 'Rename…', title: 'What the app calls this layer, on both legs (double-click the name does it too)', onClick: () => setRenaming(true) },
                    { label: 'Duplicate', onClick: () => duplicateLayer(id) },
                    ...(memory
                      ? [{ label: 'Clear memory', title: 'The layer regrows from empty, on the aimed leg', disabled: otherLegOnly, onClick: () => ride(() => clearLayerMemory(id))() }]
                      : []),
                    newLayer,
                    { label: AGENT_REF_LABEL, title: AGENT_REF_TITLE, onClick: () => void copyLayerRef(id, name, typeof shown?.effect === 'string' ? shown.effect : null) },
                    { label: 'Delete layer', danger: true, title: 'From the draft (the wall keeps it until TAKE); its clips stay on this row. Asks first; ⌘Z restores it', onClick: () => void deleteLayer(id) },
                  ]
            }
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
