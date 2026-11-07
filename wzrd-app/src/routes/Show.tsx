// The Show room: one room to run a show from (show-room D1). The room no longer
// decides which leg your hands are on; the aim does (D3, `store.aim`): a tile's
// top FIRES it on the wall and aims there, its bottom strip (or ⌥-click) CUES it
// in the draft and aims there. The side panel, the dials, the mixer keys and the
// stage follow the aim, and its leg shows in the side panel's header.
//
//   ┌ stage (PREVIEW | WALL, follows the aim) ───┬ deck: TAKE · CLEAR · FADE    ┐
//   │                                            ├ masters (fold to a title bar)       
//   ├ the deck: one row per layer ───────────────┤ the aimed layer's FX stack   │
//   │ (its mixer strip · its clips) + New layer  │ (leg badge · name · ▸)       │
//   └────────────────────────────────────────────┴──────────────────────────────┘
//
// The deck's rows are the layers (D4): a row's header is its mixer strip, its tiles
// play into its chain. "+ New layer" (⌘N) lights every region by default and lands on
// the wall, dark (D5). A click on the stage aims the layer lighting that region, a
// "lit by" menu when several do. Putting a rendered clip on a layer is one click: its
// tile. The code editor is a window, because it is rarely needed. Sizes and order are
// one layout (split ids `show.*`).

import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { ClipGrid, type RowHeader } from '../components/ClipGrid';
import { DeckPanel, useDraftDiffers } from '../components/DeckPanel';
import { GroupHeader, RegionHeader } from '../components/LayerInspector';
import { FxStack } from '../components/FxStack';
import { FeedPieces } from '../components/FeedPieces';
import { GroupButton, GroupPicksOverlay } from '../components/GroupPicks';
import { LayerRowHeader, ROW_HEADER_W, UnassignedHeader, lightsLabel, type RowTag } from '../components/LayerRowHeader';
import { LayerTargetPopover } from '../components/LayerTargetPopover';
import { MastersPanel } from '../components/MastersPanel';
import { Stage } from '../components/Stage';
import { useAutoThumbs } from '../state/effectLibrary';
import { aimLayer, clearSelection, createLayer, dropEffectOnRow, setAim, shiftPickRegion } from '../state/actions';
import { HistoryButton } from '../components/HistoryButton';
import { isGeneratorLayer } from '../state/clips';
import { groupTarget, layerStructure, prettify, regionName, rowOfLayer, selectForTarget, selectorCovers, type Layer } from '../state/scene';
import { useControlLeg, useStore } from '../state/store';
import { toggleTargetRegion, useTargetPicker } from '../state/targetPicker';
import { ContextMenu, type MenuItem } from '../ui/ContextMenu';
import { Btn, Panel } from '../ui/primitives';
import { Pane, Split } from '../ui/layoutSplit';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';
import { Modal } from '../ui/media/Modal';

const MonacoPanel = lazy(() => import('../components/MonacoPanel').then((m) => ({ default: m.MonacoPanel })));

/** Effect thumbnails are captured from the draft, so only while the stage shows it. */
function AutoThumbs() {
  useAutoThumbs();
  return null;
}

// Per-machine switches of the frame.
type StageSize = 'normal' | 'big';
const isStageSize = oneOf<StageSize>('normal', 'big');
const onOff = oneOf('0', '1');

// What each leg's layers light (ids, targets, effects, bound clips), not their
// dial values: a dial drag writes the scene on every move and must not re-render
// the room (the dials subscribe on their own, LayerParams).
const designStructure = layerStructure();
const liveStructure = layerStructure();

/** A layer's chain without what it plays (its clip, its generator source): two copies
 *  equal on this differ only in what plays, a cue. */
function withoutSource(b: Layer): string {
  const strip = (x: { params?: Record<string, any> }) => {
    const { image: _clip, ...rest } = x.params ?? {};
    return rest;
  };
  const stages = (b.stages ?? []).filter((st, i) => !(i === 0 && (isGeneratorLayer(st.id) || st.effect === 'videoClip')));
  return JSON.stringify({ ...b, params: strip(b), stages: stages.map((st) => ({ ...st, params: strip(st) })) });
}

/** How each layer's draft differs from the wall's, for its row's tag. */
function rowTags(draft: Layer[], live: Layer[]): Map<string, RowTag> {
  const out = new Map<string, RowTag>();
  const wall = new Map(live.map((b) => [b.id, b]));
  for (const b of draft) {
    const w = wall.get(b.id);
    if (!w) out.set(b.id, 'NEW');
    else if (JSON.stringify(w) !== JSON.stringify(b)) out.set(b.id, withoutSource(w) === withoutSource(b) ? 'CUED' : 'EDITED');
  }
  const inDraft = new Set(draft.map((b) => b.id));
  for (const b of live) if (!inDraft.has(b.id)) out.set(b.id, 'STOPS');
  return out;
}

/** The side panel header's lead: which leg the aim is on, in words and colour, and a
 *  flip to the same layer on the other leg when it is there too. */
function LegBadge({ other }: { other: boolean }) {
  const aim = useStore((s) => s.aim);
  const wall = aim === 'wall';
  return (
    <span className="flex items-center gap-1">
      <span
        className={
          'h-5 px-1.5 rounded-sm text-[9px] font-bold tracking-[0.12em] flex items-center whitespace-nowrap ' +
          (wall ? 'bg-live text-white' : 'bg-design text-black')
        }
        title={wall ? 'ON THE WALL: what you change here plays in front of the crowd now' : 'CUED: not on the wall. TAKE sends it'}
      >
        {wall ? 'ON THE WALL' : 'CUED'}
      </span>
      {other && (
        <button
          className="h-5 w-5 rounded-sm border border-line text-[10px] text-fg3 hover:text-fg hover:border-line2"
          onClick={() => setAim(wall ? 'cue' : 'wall')}
          title={wall ? 'Show this layer’s cue (the draft)' : 'Show this layer on the wall'}
        >
          ⇄
        </button>
      )}
    </span>
  );
}

export function Show() {
  const pack = useStore((s) => s.pack);
  const selected = useStore((s) => s.selectedLayerId);
  const selectedRegion = useStore((s) => s.selectedRegionId);
  const setRegion = useStore((s) => s.setSelectedRegionId);
  const setGroup = useStore((s) => s.setSelectedGroupId);
  const setRegionSet = useStore((s) => s.setRegionSet);
  const regionSet = useStore((s) => s.regionSet);
  // A group the agent removed under us reads as no selection.
  const selectedGroup = useStore((s) => (pack?.groups.some((g) => g.id === s.selectedGroupId) ? s.selectedGroupId : null));
  const setHovered = useStore((s) => s.setHoveredLayerId);
  const draftLayers = useStore((s) => designStructure(s.sceneJson));
  const liveLayers = useStore((s) => liveStructure(s.liveSceneJson || s.sceneJson));
  const leg = useControlLeg();
  const aim = useStore((s) => s.aim);
  const stagePin = useStore((s) => s.stagePin);
  const setStagePin = useStore((s) => s.setStagePin);
  const differs = useDraftDiffers();
  const [codeOpen, setCodeOpen] = useState(false);
  const [litBy, setLitBy] = useState<{ x: number; y: number; items: MenuItem[] } | null>(null);
  const picking = useTargetPicker((s) => s.pick != null);
  const [stageSize, setStageSize] = useStoredChoice<StageSize>('wzrd.show.stageSize', 'normal', isStageSize);
  const [mastersOpen, setMastersOpen] = useStoredChoice('wzrd.show.masters', '1', onOff);
  const big = stageSize === 'big';

  // The aimed leg's layers: what the rows' chips, the map and the side panel show.
  const layers = leg === 'live' ? liveLayers : draftLayers;
  const otherLayers = leg === 'live' ? draftLayers : liveLayers;
  // The stage follows the aim: a cue shows PREVIEW, the wall WALL. With nothing cued
  // the preview is the wall, so it shows WALL and the draft leg stays idle (no GPU).
  const view = stagePin ?? (aim === 'cue' && differs ? 'design' : 'live');

  useEffect(() => () => setHovered(null), [setHovered]);

  // Stage clicks. While "+ New layer" is open, a region click ticks it. Else: the
  // layer lighting that region (on the view shown) takes the aim; several, a "lit by"
  // menu to pick one; none, the region itself (dark: the side panel's "+ Add effect").
  // Empty map / the margin around it clears the selection; ⇧-click belongs to groups.
  function onRegionClick(regionId: string | null, shift = false, at?: { x: number; y: number }) {
    if (regionId && toggleTargetRegion(regionId)) return;
    if (shift) return regionId ? shiftPickRegion(regionId) : undefined;
    if (!regionId || !pack) return clearSelection();
    const region = pack.regions.find((r) => r.id === regionId)!;
    const covering = (view === 'live' ? liveLayers : draftLayers).filter((b) => selectorCovers(b.select, pack, region));
    if (covering.length === 1) return aimLayer(covering[0].id);
    if (covering.length > 1 && at) {
      return setLitBy({
        ...at,
        items: [
          { heading: `${regionName(pack, regionId)} is lit by` },
          ...covering.map((b) => ({ label: `${prettify(b.id)} · ${lightsLabel(b, pack)}`, checked: b.id === selected, onClick: () => aimLayer(b.id) })),
        ],
      });
    }
    clearSelection();
    setRegion(regionId);
  }

  // Stable while the layers' structure holds, so the deck rows (memo) skip a
  // re-render of the room on a dial drag.
  const header: RowHeader = useMemo(() => {
    const draft = new Map(draftLayers.map((b) => [b.id, b]));
    const live = new Map(liveLayers.map((b) => [b.id, b]));
    const tags = rowTags(draftLayers, liveLayers);
    return {
      width: ROW_HEADER_W,
      render: (row) =>
        row.layer ? (
          <LayerRowHeader row={row} draft={draft.get(row.layer) ?? null} live={live.get(row.layer) ?? null} tag={tags.get(row.layer) ?? null} />
        ) : (
          <UnassignedHeader />
        ),
    };
  }, [draftLayers, liveLayers]);

  const current = layers.find((b) => b.id === selected) ?? null;
  const onOtherLeg = !!selected && otherLayers.some((b) => b.id === selected);
  const pickedRegion = !current && pack ? pack.regions.find((r) => r.id === selectedRegion) ?? null : null;
  const pickedTarget = selectedGroup ? groupTarget(selectedGroup) : selectedRegion ?? (current ? rowOfLayer(current, pack) : null);
  const lead = <LegBadge other={!!current && onOtherLeg} />;

  return (
    <>
    {view === 'design' && <AutoThumbs />}
    <Split id="show.cols" dir="row" className="h-full p-2">
      <Pane id="main" fill min={480} label="Stage + panels">
        <Split id="show.main" dir="col">
          <Pane id="stage" fill min={200} label="Stage">
            <Stage
              room={view}
              layers={view === 'live' ? liveLayers : draftLayers}
              onRegionClick={onRegionClick}
              overlay={<GroupPicksOverlay />}
              picking={picking}
              tools={
                <>
                  <HistoryButton />
                  <Btn size="xs" tone="ghost" onClick={() => setCodeOpen(true)} title="scene.json + effect shaders">
                    {'</>'} Code
                  </Btn>
                  <Btn
                    size="xs"
                    tone="ghost"
                    active={stagePin != null}
                    onClick={() => setStagePin(stagePin ? null : view)}
                    title={
                      stagePin
                        ? `Held on ${view === 'live' ? 'WALL' : 'PREVIEW'}: click (or Esc) to follow the aim again`
                        : `Hold the stage on ${view === 'live' ? 'WALL' : 'PREVIEW'} instead of following the aim`
                    }
                  >
                    {stagePin ? '● Held' : 'Hold'}
                  </Btn>
                  {stagePin && (
                    <Btn size="xs" tone="ghost" onClick={() => setStagePin(stagePin === 'live' ? 'design' : 'live')} title="Hold the other view">
                      ⇄
                    </Btn>
                  )}
                  <Btn
                    size="xs"
                    tone="ghost"
                    active={big}
                    onClick={() => setStageSize(big ? 'normal' : 'big')}
                    title={big ? 'Bring the clips back' : 'Fold the clips away: the biggest stage'}
                  >
                    ⤢ Stage
                  </Btn>
                </>
              }
            />
          </Pane>
          {!big && (
            <Pane id="bottom" size="40%" min={160} label="Layers + clips">
              <Panel
                title={<span className="label">Layers</span>}
                right={
                  <span className="text-[10px] text-fg4 truncate">
                    tile top = fire on the wall · bottom strip or ⌥ = cue · ←→ walk · ⏎ fire · M S [ ] on the {leg === 'live' ? 'wall' : 'draft'}
                  </span>
                }
                bodyClassName="min-h-0"
              >
                <ClipGrid header={header} draftLayers={draftLayers} liveLayers={liveLayers} after={<FeedPieces />} onEffectDrop={dropEffectOnRow} canDeleteDecks />
              </Panel>
            </Pane>
          )}
        </Split>
      </Pane>

      <Pane id="side" size="340px" min={280} label="Deck + side panel">
        <Split id="show.side" dir="col">
          <Pane id="deck" size="84px" min={82} label="Deck">
            <div data-anchor="deck" className="rounded-lg border border-line bg-panel">
              <DeckPanel />
            </div>
          </Pane>
          {mastersOpen === '1' ? (
            <Pane id="masters" size="180px" min={140} label="Masters">
              <Panel
                title={<span className="label">Masters</span>}
                right={
                  <Btn size="xs" tone="ghost" square onClick={() => setMastersOpen('0')} title="Fold the masters away">
                    ▾
                  </Btn>
                }
                bodyClassName="min-h-0 overflow-hidden"
              >
                <MastersPanel />
              </Panel>
            </Pane>
          ) : (
            <Pane id="mastersFolded" size="32px" min={32} label="Masters (folded)">
              <button
                className="w-full h-full flex items-center justify-between px-3 rounded-lg border border-line bg-panel text-fg3 hover:text-fg"
                onClick={() => setMastersOpen('1')}
                title="Show the master faders"
              >
                <span className="label">Masters</span>
                <span className="text-[11px]">▸</span>
              </button>
            </Pane>
          )}
          <Pane id="middle" fill min={160} label="FX stack">
            <Panel title={current || selectedGroup || pickedRegion || selected ? undefined : lead} bodyClassName="overflow-hidden">
              {current || selectedGroup || pickedRegion ? (
                <FxStack
                  lead={lead}
                  layer={current}
                  target={pickedTarget}
                  empty={
                    selectedGroup ? (
                      <GroupHeader lead={lead} groupId={selectedGroup} />
                    ) : pickedRegion ? (
                      <RegionHeader
                        lead={lead}
                        regionId={pickedRegion.id}
                        litBy={layers.filter((b) => selectorCovers(b.select, pack!, pickedRegion)).map((b) => prettify(b.id))}
                      />
                    ) : null
                  }
                  onCreate={(effect) => createLayer({ select: selectForTarget(selectedGroup ? groupTarget(selectedGroup) : pickedRegion!.id), effect })}
                />
              ) : selected && onOtherLeg ? (
                <div className="p-4 flex flex-col gap-3 text-[12px] text-fg3 leading-relaxed">
                  <div className="flex items-center gap-2">
                    {lead}
                  </div>
                  <div>
                    <span className="text-fg2 font-medium">{prettify(selected)}</span>{' '}
                    {leg === 'live' ? 'is cued, not on the wall yet.' : 'is on the wall, and the draft no longer has it (a stop is cued).'}
                  </div>
                  <Btn size="sm" onClick={() => setAim(leg === 'live' ? 'cue' : 'wall')}>
                    {leg === 'live' ? 'Show its cue' : 'Show it on the wall'}
                  </Btn>
                </div>
              ) : (
                <div className="p-4 text-[12px] text-fg3 leading-relaxed">
                  {regionSet.length ? (
                    <div className="flex flex-col gap-3">
                      <div className="text-fg2">{regionSet.map((id) => regionName(pack, id)).join(', ')}</div>
                      <GroupButton wide />
                      <div>⇧-click regions, on the map or in the clip rows, to add or remove them. Esc clears.</div>
                    </div>
                  ) : (
                    <>
                      {layers.length === 0 && <div className="mb-2 text-fg2">{leg === 'live' ? 'The wall is dark.' : 'The draft is dark.'}</div>}
                      Fire a tile (its top) or cue one (its bottom strip, or ⌥-click): its layer’s effects show here. Or click a row’s
                      header, or a region on the stage. “+ New layer” (⌘N) under the rows lights every region. ⇧-click regions to make a group.
                    </>
                  )}
                </div>
              )}
            </Panel>
          </Pane>
        </Split>
      </Pane>
    </Split>
    <LayerTargetPopover />
    {litBy && <ContextMenu x={litBy.x} y={litBy.y} items={litBy.items} onClose={() => setLitBy(null)} />}
    {codeOpen && (
      // Unsaved edits survive closing this (MonacoPanel's module store).
      <Modal title="Code" width="min(1280px, 94vw)" height="90vh" onClose={() => setCodeOpen(false)}>
        <Suspense fallback={<div className="p-3 text-[11px] text-fg3">loading editor…</div>}>
          <MonacoPanel />
        </Suspense>
      </Modal>
    )}
    </>
  );
}
