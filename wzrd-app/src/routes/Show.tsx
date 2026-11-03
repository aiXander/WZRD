// Design + Live: the two rooms you run a show from, one frame. Everything they
// have in common is the same component in the same place and stays mounted when
// you switch, so nothing moves: only what differs swaps, inside its own panel.
//
//   ┌ stage (the big image, Stage.tsx) ──────────┬ deck: TAKE, CUT, PULL, FADE ┐
//   ├ looks strip ───────────────────────────────┼ Design: target + effects    │
//   ├ Clips | Layers ────────────────────────────┤ Live:   masters + audio     │
//   │                                            │ (Design has them on a tab)  │
//   │                                            ├ dials of the selected layer ┤
//   └────────────────────────────────────────────┴─────────────────────────────┘
//
// The room decides what your controls touch: Design = the draft (dials change the
// scene), Live = the wall (faders pin on it at once, clips and looks queue in the
// draft for TAKE). Changing rooms never changes the wall.
//
// Design: building a layer is two clicks: a target (row or map), then its effect
// card. Putting a rendered clip on a target is one: its slot. The code editor is
// a window, because it is rarely needed.
//
// Sizes and order are one layout for both rooms (split ids `show.*`).

import { lazy, Suspense, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { ClipGrid, TargetGlyph, memberNames, type RowHeader } from '../components/ClipGrid';
import { DeckPanel } from '../components/DeckPanel';
import { GroupHeader, LayerInspector, RegionHeader, defaultsFor, switchLayerEffect } from '../components/LayerInspector';
import { LayerParams } from '../components/LayerParams';
import { FeedPieces } from '../components/FeedPieces';
import { LayerStack } from '../components/LayerStack';
import { LooksBank } from '../components/LooksBank';
import { GeneratorPanel } from '../components/GeneratorPanel';
import { MastersPanel } from '../components/MastersPanel';
import { Stage } from '../components/Stage';
import { GroupButton, GroupPicksOverlay, StrayLayersRow, TARGET_HEADER_W, TargetHeader } from '../components/TargetHeader';
import { useAutoThumbs } from '../state/effectLibrary';
import { clearSelection, lastDeletedLayer, shiftPickRegion, subscribeLayerUndo, undoDeleteLayer } from '../state/actions';
import { commitSceneMutation } from '../state/sceneCommit';
import { groupTarget, needsClip, parseScene, prettify, regionName, rowOfLayer, selectForTarget, selectorCovers, targetGroup, targetName, uniqueId, useScene } from '../state/scene';
import { addGenerator } from '../state/decks';
import { useStore } from '../state/store';
import { Btn, Panel, Seg } from '../ui/primitives';
import { Pane, Split } from '../ui/layoutSplit';
import { Modal } from '../ui/media/Modal';

const MonacoPanel = lazy(() => import('../components/MonacoPanel').then((m) => ({ default: m.MonacoPanel })));

type Room = 'design' | 'live';

/** Effect thumbnails are captured from the draft, so only while you author it. */
function AutoThumbs() {
  useAutoThumbs();
  return null;
}

/** A per-machine switch of the frame, the same in both rooms. */
function useStoredFlag<T extends string>(key: string, fallback: T, ok: (v: string) => v is T): [T, (v: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const v = localStorage.getItem(key);
      return v != null && ok(v) ? v : fallback;
    } catch {
      return fallback;
    }
  });
  const set = (v: T) => {
    setValue(v);
    try {
      localStorage.setItem(key, v);
    } catch {
      /* storage blocked — it still works this session */
    }
  };
  return [value, set];
}

type PanelTab = 'clips' | 'layers';
const isPanelTab = (v: string): v is PanelTab => v === 'clips' || v === 'layers';
type StageSize = 'normal' | 'big';
const isStageSize = (v: string): v is StageSize => v === 'normal' || v === 'big';
type DesignSide = 'effects' | 'generators' | 'masters';
const isDesignSide = (v: string): v is DesignSide => v === 'effects' || v === 'generators' || v === 'masters';

function DesignSideTabs({ value, onChange }: { value: DesignSide; onChange: (v: DesignSide) => void }) {
  return (
    <Seg<DesignSide>
      size="xs"
      value={value}
      onChange={onChange}
      options={[
        { id: 'effects', label: 'Effects', title: 'What the selected target lights up, and with which effect' },
        { id: 'generators', label: 'Generators', title: 'Shaders that make their own picture: curate them here, play them from the deck like clips' },
        { id: 'masters', label: 'Masters', title: 'The room: masters, blackout, freeze and the audio meters. They act on the wall too' },
      ]}
    />
  );
}

export function Show({ room }: { room: Room }) {
  const pack = useStore((s) => s.pack);
  const catalog = useStore((s) => s.catalog);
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
  const scene = useScene();
  const layers = scene?.layers ?? [];
  const liveJson = useStore((s) => s.liveSceneJson);
  const sceneJson = useStore((s) => s.sceneJson);
  const liveLayers = useMemo(() => parseScene(liveJson || sceneJson)?.layers ?? [], [liveJson, sceneJson]);
  const undoable = useSyncExternalStore(subscribeLayerUndo, lastDeletedLayer);
  const [codeOpen, setCodeOpen] = useState(false);
  const [panelTab, setPanelTab] = useStoredFlag<PanelTab>('wzrd.show.panelTab', 'clips', isPanelTab);
  // One setting for both rooms, or the image would jump when you switch.
  const [stageSize, setStageSize] = useStoredFlag<StageSize>('wzrd.show.stageSize', 'normal', isStageSize);
  const big = stageSize === 'big';
  // Tuning an audio-reactive layer on the draft needs the meters and masters in view.
  const [designSide, setDesignSide] = useStoredFlag<DesignSide>('wzrd.show.designSide', 'effects', isDesignSide);
  const showMasters = room === 'live' || designSide === 'masters';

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

  const defaultEffect = useMemo(() => {
    const users = Object.entries(catalog).filter(([, e]) => e.kind === 'user').map(([n]) => n);
    return users.sort()[0] ?? 'tint';
  }, [catalog]);

  /** A new layer on a region or a group. A group row means the group as one
   *  surface, the only way its clips can play (the inspector's Members switch
   *  lights them separately instead). */
  function createLayer(target: string, effect: string = defaultEffect) {
    const label = targetName(pack, target);
    const id = uniqueId(label, new Set(layers.map((b) => b.id)));
    commitSceneMutation((s) => {
      s.layers = [
        ...(s.layers ?? []),
        {
          id,
          select: selectForTarget(target),
          effect,
          params: defaultsFor(catalog[effect]?.inputs ?? []),
        },
      ];
      return s;
    });
    selectLayerOn(target, id);
  }

  function selectLayerOn(target: string, id: string) {
    const group = targetGroup(target);
    setSelected(id);
    setRegion(group != null ? null : target);
    setGroup(group);
    setRegionSet([]);
  }

  /** An effect card dropped on a deck row: what clicking the row, then the card,
   *  does. Except that the card already there stays on (a click would toggle it off).
   *  A generator card files a slot, like a clip dropped there: it doesn't start. */
  function dropEffect(target: string, effect: string, at?: number) {
    if (!needsClip(catalog[effect])) return void addGenerator(effect, target, at);
    const on = layers.filter((b) => rowOfLayer(b, pack) === target);
    const layer = on.find((b) => b.id === selected) ?? on[0];
    if (!layer) return createLayer(target, effect);
    selectLayerOn(target, layer.effect !== effect ? switchLayerEffect(layer.id, effect) : layer.id);
  }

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
    const i = covering.findIndex((b) => b.id === selected);
    if (regionId !== selectedRegion) {
      setRegion(regionId);
      setSelected(i >= 0 ? selected : covering[0]?.id ?? null);
    } else if (i + 1 < covering.length) {
      setSelected(covering[i + 1].id);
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
    const i = on.findIndex((b) => b.id === selected);
    if (group != null ? group !== selectedGroup : target !== selectedRegion) {
      setGroup(group);
      setRegion(group != null ? null : target);
      setRegionSet([]);
      setSelected(i >= 0 ? selected : on[0]?.id ?? null);
    } else if (i + 1 < on.length) {
      setSelected(on[i + 1].id);
    } else {
      clearSelection();
    }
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

  const designHeader: RowHeader = {
    width: TARGET_HEADER_W,
    render: (row) => <TargetHeader row={row} layers={layers} onPick={onRowClick} onCreate={createLayer} />,
  };
  // Same width and glyph as Design's labels, so the clips hold their place.
  const liveHeader: RowHeader = {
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
  };

  const current = layers.find((b) => b.id === selected) ?? null;
  const pickedRegion = !current && pack ? pack.regions.find((r) => r.id === selectedRegion) ?? null : null;
  const sideTabs = <DesignSideTabs value={designSide} onChange={setDesignSide} />;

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
                  {room === 'design' && undoable && (
                    <Btn size="xs" tone="ghost" onClick={() => undoDeleteLayer()} title={`Restore “${prettify(undoable)}” (⌘Z)`}>
                      ↶ Undo
                    </Btn>
                  )}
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
                      ? 'click = queue · T to take'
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
                  <ClipGrid header={designHeader} after={<StrayLayersRow layers={layers} />} onEffectDrop={dropEffect} canDeleteDecks />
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
          <Pane id="middle" fill min={120} label={room === 'live' ? 'Masters' : 'Inspector'}>
            {showMasters ? (
              <Panel
                title={room === 'live' ? 'Masters' : sideTabs}
                right={<span className="text-[10px] text-fg4">the room</span>}
                bodyClassName="min-h-0 flex flex-col overflow-auto"
              >
                <div className="flex-1 min-h-[190px]">
                  <MastersPanel />
                </div>
              </Panel>
            ) : designSide === 'generators' ? (
              <GeneratorPanel tabs={sideTabs} layers={layers} target={selectedGroup ? groupTarget(selectedGroup) : selectedRegion ?? (current ? rowOfLayer(current, pack) : null)} />
            ) : (
              // With a target picked, the switch shares the inspector's one header row.
              <Panel title={current || selectedGroup || pickedRegion ? undefined : sideTabs} bodyClassName="overflow-hidden">
                {current || selectedGroup || pickedRegion ? (
                  <LayerInspector
                    tabs={sideTabs}
                    layer={current}
                    layers={layers}
                    empty={
                      selectedGroup ? (
                        <GroupHeader tabs={sideTabs} groupId={selectedGroup} />
                      ) : pickedRegion ? (
                        <RegionHeader
                          tabs={sideTabs}
                          regionId={pickedRegion.id}
                          litBy={layers.filter((b) => selectorCovers(b.select, pack!, pickedRegion)).map((b) => prettify(b.id))}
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
          <Pane id="dials" size="38%" min={140} label="Dials">
            <div data-anchor="dials" className="rounded-lg border border-line bg-panel overflow-hidden">
              <LayerParams />
            </div>
          </Pane>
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
