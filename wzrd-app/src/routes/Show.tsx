// Design + Live: the two rooms you run a show from, one frame. Everything they
// have in common is the same component in the same place and stays mounted when
// you switch, so nothing moves: only what differs swaps, inside its own panel.
//
//   ┌ stage (the big image, Stage.tsx) ──────────┬ deck: TAKE, CUT, PULL, FADE ┐
//   ├ looks strip ───────────────────────────────┼ Effects | Generators |      │
//   ├ Clips | Layers ────────────────────────────┤ Masters (one switch per     │
//   │                                            │ room, both open on Effects) │
//   │                                            ├ dials of the selected layer ┤
//   └────────────────────────────────────────────┴─────────────────────────────┘
//
// The room decides what your controls touch: Design = the draft (dials change the
// scene), Live = the wall (faders pin on it, and a clip click or an inspector edit
// plays on it at once; only looks queue in the draft for TAKE). Changing rooms
// never changes the wall.
//
// Design: building a layer is two clicks: a target (row or map), then its effect
// card. Putting a rendered clip on a target is one: its slot. The code editor is
// a window, because it is rarely needed.
//
// Sizes and order are one layout for both rooms (split ids `show.*`).

import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { ClipGrid, TargetGlyph, memberNames, type RowHeader } from '../components/ClipGrid';
import { DeckPanel } from '../components/DeckPanel';
import { GroupHeader, RegionHeader } from '../components/LayerInspector';
import { FxStack } from '../components/FxStack';
import { LayerParams } from '../components/LayerParams';
import { FeedPieces } from '../components/FeedPieces';
import { LayerStack } from '../components/LayerStack';
import { LooksBank } from '../components/LooksBank';
import { GeneratorPanel } from '../components/GeneratorPanel';
import { MastersPanel } from '../components/MastersPanel';
import { Stage } from '../components/Stage';
import { GroupButton, GroupPicksOverlay, StrayLayersRow, TARGET_HEADER_W, TargetHeader } from '../components/TargetHeader';
import { useAutoThumbs } from '../state/effectLibrary';
import { clearSelection, createLayer, dropEffectOnRow, shiftPickRegion } from '../state/actions';
import { HistoryButton } from '../components/HistoryButton';
import { groupTarget, layerStructure, prettify, regionName, rowOfLayer, selectorCovers, targetGroup } from '../state/scene';
import { useStore } from '../state/store';
import { Btn, Panel, Seg } from '../ui/primitives';
import { Pane, Split } from '../ui/layoutSplit';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';
import { Modal } from '../ui/media/Modal';

const MonacoPanel = lazy(() => import('../components/MonacoPanel').then((m) => ({ default: m.MonacoPanel })));

type Room = 'design' | 'live';

/** Effect thumbnails are captured from the draft, so only while you author it. */
function AutoThumbs() {
  useAutoThumbs();
  return null;
}

// Per-machine switches of the frame, the same in both rooms.
type PanelTab = 'clips' | 'layers';
const isPanelTab = oneOf<PanelTab>('clips', 'layers');
type StageSize = 'normal' | 'big';
const isStageSize = oneOf<StageSize>('normal', 'big');
type SideTab = 'effects' | 'generators' | 'masters';
const isSideTab = oneOf<SideTab>('effects', 'generators', 'masters');

function SideTabs({ value, onChange }: { value: SideTab; onChange: (v: SideTab) => void }) {
  return (
    <Seg<SideTab>
      size="xs"
      value={value}
      onChange={onChange}
      options={[
        { id: 'effects', label: 'Effects', title: 'What the selected target lights up, and with which effect (in Live: on the wall, now)' },
        { id: 'generators', label: 'Generators', title: 'Shaders that make their own picture: curate them here, play them from the deck like clips' },
        { id: 'masters', label: 'Masters', title: 'The room: masters, blackout, freeze and the audio meters. They act on the wall too' },
      ]}
    />
  );
}

// What each leg's layers light (ids, targets, effects, bound clips), not their
// dial values: a dial drag writes the scene on every move and must not re-render
// the room (the dials subscribe on their own, LayerParams).
const designStructure = layerStructure();
const liveStructure = layerStructure();

export function Show({ room }: { room: Room }) {
  const pack = useStore((s) => s.pack);
  const selected = useStore((s) => s.selectedLayerId);
  const selectedRegion = useStore((s) => s.selectedRegionId);
  const setSelected = useStore((s) => s.setSelectedLayerId);
  const setRegion = useStore((s) => s.setSelectedRegionId);
  const setGroup = useStore((s) => s.setSelectedGroupId);
  const setRegionSet = useStore((s) => s.setRegionSet);
  const regionSet = useStore((s) => s.regionSet);
  // A group the agent removed under us reads as no selection.
  const selectedGroup = useStore((s) => (pack?.groups.some((g) => g.id === s.selectedGroupId) ? s.selectedGroupId : null));
  const setHovered = useStore((s) => s.setHoveredLayerId);
  const layers = useStore((s) => designStructure(s.sceneJson));
  const liveLayers = useStore((s) => liveStructure(s.liveSceneJson || s.sceneJson));
  const [codeOpen, setCodeOpen] = useState(false);
  const [panelTab, setPanelTab] = useStoredChoice<PanelTab>('wzrd.show.panelTab', 'clips', isPanelTab);
  // One setting for both rooms, or the image would jump when you switch.
  const [stageSize, setStageSize] = useStoredChoice<StageSize>('wzrd.show.stageSize', 'normal', isStageSize);
  const big = stageSize === 'big';
  // The middle of the side column, one remembered tab per room. Both open on the
  // effects: mid-set the question is what runs on what's playing.
  const [designSide, setDesignSide] = useStoredChoice<SideTab>('wzrd.show.designSide', 'effects', isSideTab);
  const [liveSide, setLiveSide] = useStoredChoice<SideTab>('wzrd.show.liveSide', 'effects', isSideTab);
  const side = room === 'live' ? liveSide : designSide;
  const setSide = room === 'live' ? setLiveSide : setDesignSide;

  useEffect(() => () => setHovered(null), [setHovered]);

  // Live always has a layer aimed. If that displaced one that only the draft has
  // (a new layer, just built), going back to Design picks it up again.
  const displaced = useRef<{ from: string; to: string } | null>(null);
  useEffect(() => {
    if (room !== 'live' || !liveLayers.length || liveLayers.some((b) => b.id === selected)) return;
    const to = liveLayers[0].id;
    displaced.current = selected ? { from: selected, to } : null;
    setSelected(to);
  }, [room, liveLayers, selected, setSelected]);
  useEffect(() => {
    if (room !== 'design' || !displaced.current) return;
    const { from, to } = displaced.current;
    displaced.current = null;
    const st = useStore.getState();
    if (st.selectedLayerId === to && layers.some((b) => b.id === from)) setSelected(from);
    // Only on the way back in: `layers` changing later must not re-run this.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [room]);

  // Map clicks. Empty map / the margin around it (null) clears both selections.
  // A new region selects it and the first layer lighting it (or keeps the
  // current layer if that one covers it too); re-clicking the selected region
  // steps through its layers and, past the last, deselects — the pack's
  // full-frame "background" region means almost every click hits *some* region,
  // so "click again" is the way out. ⇧-click belongs to groups
  // (actions.ts::shiftPickRegion).
  function onRegionClick(regionId: string | null, shift = false) {
    if (shift) return regionId ? shiftPickRegion(regionId) : undefined;
    if (!regionId || !pack) return clearSelection();
    setGroup(null);
    setRegionSet([]);
    const region = pack.regions.find((r) => r.id === regionId)!;
    const covering = layers.filter((b) => selectorCovers(b.select, pack, region));
    stepThrough(covering, regionId !== selectedRegion, () => setRegion(regionId));
  }

  // A new target is aimed with the selected layer kept if it's among `on`,
  // else its first; the same target again steps to its next layer and, past
  // the last, clears the selection.
  function stepThrough(on: typeof layers, isNew: boolean, aim: () => void) {
    const i = on.findIndex((b) => b.id === selected);
    if (isNew) {
      aim();
      setSelected(i >= 0 ? selected : on[0]?.id ?? null);
    } else if (i + 1 < on.length) {
      setSelected(on[i + 1].id);
    } else {
      clearSelection();
    }
  }

  // Row-label clicks work like the map, over the layers whose chips sit on
  // that row: a region's row doesn't wander off to the group it's in.
  function onRowClick(target: string, shift: boolean) {
    const group = targetGroup(target);
    if (shift && group == null) return shiftPickRegion(target);
    const on = layers.filter((b) => rowOfLayer(b, pack) === target);
    stepThrough(on, group != null ? group !== selectedGroup : target !== selectedRegion, () => {
      setGroup(group);
      setRegion(group != null ? null : target);
      setRegionSet([]);
    });
  }

  /** Live's map, with the regions on: a click aims the dials at a layer lighting
   *  that region, again for the next one. */
  function onLiveRegionClick(regionId: string | null) {
    const region = regionId ? pack?.regions.find((r) => r.id === regionId) : null;
    if (!region || !pack) return;
    const covering = liveLayers.filter((b) => selectorCovers(b.select, pack, region));
    if (!covering.length) return;
    const i = covering.findIndex((b) => b.id === selected);
    setSelected(covering[(i + 1) % covering.length].id);
  }

  // Stable while the layers' structure holds, so the deck rows (memo) skip a
  // re-render of the room; the row click reads the selection of its moment.
  const rowClick = useRef(onRowClick);
  rowClick.current = onRowClick;
  const designHeader: RowHeader = useMemo(
    () => ({
      width: TARGET_HEADER_W,
      render: (row) => <TargetHeader row={row} layers={layers} onPick={(t, shift) => rowClick.current(t, shift)} onCreate={createLayer} />,
    }),
    [layers]
  );
  // Same width and glyph as Design's labels, so the clips hold their place.
  const liveHeader: RowHeader = useMemo(() => ({
    width: TARGET_HEADER_W,
    render: (row, clips) => {
      const on = liveLayers.filter((b) => rowOfLayer(b, pack) === row.id);
      const aimed = on.some((b) => b.id === selected);
      return (
        <button
          onClick={() => on.length && setSelected(on[(on.findIndex((b) => b.id === selected) + 1) % on.length].id)}
          title={
            (row.members ? `Group: one clip across ${row.members.map((m) => regionName(pack, m)).join(', ')}\n` : '') +
            (on.length ? 'Aim the dials at what plays here' : 'Nothing plays here on the wall')
          }
          className={
            'shrink-0 flex items-center gap-1.5 pl-1 pr-1.5 rounded-md min-w-0 text-left ' +
            (aimed ? 'bg-raised ring-1 ring-live/60' : on.length ? 'hover:bg-panel2' : 'cursor-default')
          }
          style={{ width: TARGET_HEADER_W }}
        >
          <TargetGlyph row={row} pack={pack} big />
          <span className={'shrink-0 max-w-[50%] truncate text-[12px] font-medium ' + (on.length ? 'text-fg' : 'text-fg3')}>{row.label}</span>
          {row.members && <span className="min-w-0 truncate text-[10px] text-fg4">{memberNames(pack, row.members)}</span>}
          <span className="num text-[9px] text-fg4 ml-auto">{clips || ''}</span>
        </button>
      );
    },
  }), [liveLayers, selected, pack, setSelected]);

  // The room's leg: Live's inspector shows (and edits) what the wall plays.
  const roomLayers = room === 'live' ? liveLayers : layers;
  const current = roomLayers.find((b) => b.id === selected) ?? null;
  const pickedRegion = !current && pack ? pack.regions.find((r) => r.id === selectedRegion) ?? null : null;
  const sideTabs = <SideTabs value={side} onChange={setSide} />;

  return (
    <>
    {room === 'design' && <AutoThumbs />}
    <Split id="show.cols" dir="row" className="h-full p-2">
      <Pane id="main" fill min={480} label="Stage + panels">
        <Split id="show.main" dir="col">
          <Pane id="stage" fill min={200} label="Stage">
            <Stage
              room={room}
              layers={room === 'live' ? liveLayers : layers}
              onRegionClick={room === 'live' ? onLiveRegionClick : onRegionClick}
              overlay={room === 'design' ? <GroupPicksOverlay /> : undefined}
              tools={
                <>
                  {room === 'design' && <HistoryButton />}
                  {room === 'design' && (
                    <Btn size="xs" tone="ghost" onClick={() => setCodeOpen(true)} title="scene.json + effect shaders">
                      {'</>'} Code
                    </Btn>
                  )}
                  <Btn
                    size="xs"
                    tone="ghost"
                    active={big}
                    onClick={() => setStageSize(big ? 'normal' : 'big')}
                    title={big ? 'Bring the looks and clips back' : 'Fold the looks and clips away, in both rooms: the biggest stage'}
                  >
                    ⤢ Stage
                  </Btn>
                </>
              }
            />
          </Pane>
          {!big && (
            <Pane id="looks" size="62px" min={44} label="Looks">
              <div data-anchor="looks" className="flex rounded-lg border border-line bg-panel overflow-hidden">
                <LooksBank />
              </div>
            </Pane>
          )}
          {!big && (
            <Pane id="bottom" size="36%" min={160} label="Clips + layers">
              <Panel
                title={
                  <Seg<PanelTab>
                    size="xs"
                    value={panelTab}
                    onChange={setPanelTab}
                    options={[
                      { id: 'clips', label: 'Clips', title: 'Rendered clips per target' },
                      { id: 'layers', label: 'Layers', title: 'The layer mixer: opacity, mute, solo' },
                    ]}
                  />
                }
                right={
                  <span className="text-[10px] text-fg4 truncate">
                    {panelTab === 'layers'
                      ? `M mute · S solo · [ ] fade · on the ${room === 'live' ? 'wall' : 'draft'}`
                      : room === 'live'
                      ? 'click = play on the wall'
                      : 'click = play in the draft'}
                  </span>
                }
                bodyClassName={panelTab === 'layers' ? 'overflow-auto' : 'min-h-0'}
              >
                {panelTab === 'layers' ? (
                  <>
                    <LayerStack />
                    <FeedPieces />
                  </>
                ) : room === 'live' ? (
                  <ClipGrid header={liveHeader} />
                ) : (
                  <ClipGrid header={designHeader} after={<StrayLayersRow layers={layers} />} onEffectDrop={dropEffectOnRow} canDeleteDecks />
                )}
              </Panel>
            </Pane>
          )}
        </Split>
      </Pane>

      <Pane id="side" size="340px" min={280} label="Deck + dials">
        <Split id="show.side" dir="col">
          <Pane id="deck" size="84px" min={82} label="Deck">
            <div data-anchor="deck" className="rounded-lg border border-line bg-panel">
              <DeckPanel />
            </div>
          </Pane>
          <Pane id="middle" fill min={120} label="Inspector">
            {side === 'masters' ? (
              <Panel
                title={sideTabs}
                right={<span className="text-[10px] text-fg4">the room</span>}
                bodyClassName="min-h-0 flex flex-col overflow-auto"
              >
                <div className="flex-1 min-h-[190px]">
                  <MastersPanel />
                </div>
              </Panel>
            ) : side === 'generators' ? (
              <GeneratorPanel tabs={sideTabs} layers={roomLayers} target={selectedGroup ? groupTarget(selectedGroup) : selectedRegion ?? (current ? rowOfLayer(current, pack) : null)} />
            ) : (
              // With a target picked, the switch shares the inspector's one header row.
              <Panel title={current || selectedGroup || pickedRegion ? undefined : sideTabs} bodyClassName="overflow-hidden">
                {current || selectedGroup || pickedRegion ? (
                  <FxStack
                    tabs={sideTabs}
                    layer={current}
                    empty={
                      selectedGroup ? (
                        <GroupHeader tabs={sideTabs} groupId={selectedGroup} />
                      ) : pickedRegion ? (
                        <RegionHeader
                          tabs={sideTabs}
                          regionId={pickedRegion.id}
                          litBy={roomLayers.filter((b) => selectorCovers(b.select, pack!, pickedRegion)).map((b) => prettify(b.id))}
                        />
                      ) : null
                    }
                    onCreate={(effect) => createLayer(selectedGroup ? groupTarget(selectedGroup) : pickedRegion!.id, effect)}
                  />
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
                        {layers.length === 0 && <div className="mb-2 text-fg2">The surface is dark.</div>}
                        Pick a row in the clips, or click any region on the surface. Click a selected one again (or Esc) to deselect. ⇧-click
                        regions to make a group.
                      </>
                    )}
                  </div>
                )}
              </Panel>
            )}
          </Pane>
          {/* The FX stack carries each effect's dials in its cards; the other tabs keep this dock. */}
          {side !== 'effects' && (
            <Pane id="dials" size="38%" min={140} label="Dials">
              <div data-anchor="dials" className="rounded-lg border border-line bg-panel overflow-hidden">
                <LayerParams />
              </div>
            </Pane>
          )}
        </Split>
      </Pane>
    </Split>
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
