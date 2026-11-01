// Prepare — daylight-me's workbench (spec §7: "preparation, not
// configuration"). Always the DESIGN leg: nothing here touches the wall
// until TAKE. Laid out for the hands: the surface as big as it can be, every
// target with its layers and clips in one list, every dial in view.
//
//   ┌ surface map (primary) ───────────────────┬ inspector ┐
//   │                                          │ target    │
//   │                                          │ effect    │
//   ├ deck: a row per target ──────────────────┤           │
//   │ name, layer chips │ ■ clip clip clip     │ dials     │
//   └──────────────────────────────────────────┴───────────┘
//
// Building a layer is two clicks: a target (row or map), then its effect card.
// Putting a rendered clip on a target is one: its slot. The code
// editor is a window, because it is rarely needed.

import { lazy, Suspense, useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { nativeUnderlay } from '../api/previewMode';
import { SurfaceMap } from '../components/SurfaceMap';
import { ClipGrid, type RowHeader } from '../components/ClipGrid';
import { GroupHeader, LayerInspector, RegionHeader, defaultsFor, switchLayerEffect } from '../components/LayerInspector';
import { GroupButton, GroupPicksOverlay, StrayLayersRow, TARGET_HEADER_W, TargetHeader, rowOfLayer } from '../components/TargetHeader';
import { useAutoThumbs } from '../state/effectLibrary';
import { clearSelection, lastDeletedLayer, setDeck, shiftPickRegion, subscribeLayerUndo, undoDeleteLayer } from '../state/actions';
import { commitSceneMutation } from '../state/sceneCommit';
import { groupTarget, prettify, regionName, selectorCovers, targetGroup, targetName, uniqueId, useScene } from '../state/scene';
import { useStore } from '../state/store';
import { Btn, Panel } from '../ui/primitives';
import { Pane, Split } from '../ui/layoutSplit';
import { Modal } from '../ui/media/Modal';

const MonacoPanel = lazy(() => import('../components/MonacoPanel').then((m) => ({ default: m.MonacoPanel })));

export function Prepare() {
  useAutoThumbs();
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
  const toast = useStore((s) => s.toast);
  const scene = useScene();
  const layers = scene?.layers ?? [];
  const undoable = useSyncExternalStore(subscribeLayerUndo, lastDeletedLayer);
  const [codeOpen, setCodeOpen] = useState(false);
  // The deck folds away for the biggest surface; the map still selects.
  const [deckOpen, setDeckOpenState] = useState(() => localStorage.getItem('wzrd.prepare.drawer') !== 'none');
  const toggleDeck = () => {
    localStorage.setItem('wzrd.prepare.drawer', deckOpen ? 'none' : 'clips');
    setDeckOpenState(!deckOpen);
  };

  // Authoring is a DESIGN act — put the hands there on the way in.
  useEffect(() => {
    if (useStore.getState().deck?.preview_source === 'live') {
      setDeck('design');
      toast('Hands on DESIGN for authoring — the wall is untouched until TAKE', 'info');
    }
  }, [toast]);
  useEffect(() => () => setHovered(null), [setHovered]);

  const defaultEffect = useMemo(() => {
    const users = Object.entries(catalog).filter(([, e]) => e.kind === 'user').map(([n]) => n);
    return users.sort()[0] ?? 'tint';
  }, [catalog]);

  /** A new layer on a region or a group (members lit each separately; the
   *  inspector's Members switch makes it one surface). */
  function createLayer(target: string, effect: string = defaultEffect) {
    const label = targetName(pack, target);
    const id = uniqueId(label, new Set(layers.map((b) => b.id)));
    const group = targetGroup(target);
    commitSceneMutation((s) => {
      s.layers = [
        ...(s.layers ?? []),
        {
          id,
          select: group != null ? { group } : { region: target },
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
   *  does. Except that the card already there stays on (a click would toggle it off). */
  function dropEffect(target: string, effect: string) {
    const on = layers.filter((b) => rowOfLayer(b, pack) === target);
    const layer = on.find((b) => b.id === selected) ?? on[0];
    if (!layer) return createLayer(target, effect);
    if (layer.effect !== effect) switchLayerEffect(layer.id, effect);
    selectLayerOn(target, layer.id);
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

  const header: RowHeader = {
    width: TARGET_HEADER_W,
    render: (row) => <TargetHeader row={row} layers={layers} onPick={onRowClick} onCreate={createLayer} />,
  };

  const current = layers.find((b) => b.id === selected) ?? null;
  const pickedRegion = !current && pack ? pack.regions.find((r) => r.id === selectedRegion) ?? null : null;

  return (
    // Resizable splits (ui/layoutSplit.tsx; unlock in the ⚙ menu, saved per
    // project). The inspector runs the full height; the deck sits under the map.
    <>
    <Split id="prepare.main" dir="row" className="h-full p-1.5">
      <Pane id="stage" fill min={480} label="Surface + clips">
        <Split id="prepare.stage" dir="col" rearrange={false}>
          <Pane id="surface" fill min={200} label="Surface">
            <Panel hole={nativeUnderlay()} className="overflow-hidden" bodyClassName="min-h-0 flex flex-col">
              <SurfaceMap
                layers={layers}
                onRegionClick={onRegionClick}
                overlay={<GroupPicksOverlay />}
                toolbar={
                  <>
                    {undoable && (
                      <Btn size="xs" tone="ghost" onClick={() => undoDeleteLayer()} title={`Restore “${prettify(undoable)}” (⌘Z)`}>
                        ↶ Undo
                      </Btn>
                    )}
                    <Btn size="xs" tone="ghost" active={deckOpen} onClick={toggleDeck} title={deckOpen ? 'Hide the deck: the biggest surface' : 'Show the deck'}>
                      ▦ Clips
                    </Btn>
                    <Btn size="xs" tone="ghost" onClick={() => setCodeOpen(true)} title="scene.json + effect shaders">
                      {'</>'} Code
                    </Btn>
                  </>
                }
              />
            </Panel>
          </Pane>
          {deckOpen && (
            <Pane id="clips" size="30%" min={120} label="Clips">
              <div className="rounded-lg border border-line bg-panel overflow-hidden">
                <ClipGrid header={header} after={<StrayLayersRow layers={layers} />} onEffectDrop={dropEffect} />
              </div>
            </Pane>
          )}
        </Split>
      </Pane>

      <Pane id="inspector" size="340px" min={260} label="Inspector">
        <Panel bodyClassName="overflow-hidden">
          {current || selectedGroup || pickedRegion ? (
            <LayerInspector
              layer={current}
              layers={layers}
              empty={
                selectedGroup ? (
                  <GroupHeader groupId={selectedGroup} />
                ) : pickedRegion ? (
                  <RegionHeader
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
                  <div>⇧-click regions, on the map or in the deck, to add or remove them. Esc clears.</div>
                </div>
              ) : (
                <>
                  {layers.length === 0 && <div className="mb-2 text-fg2">The surface is dark.</div>}
                  Pick a row in the deck, or click any region on the surface. Click a selected one again (or Esc) to deselect. ⇧-click
                  regions to make a group.
                </>
              )}
            </div>
          )}
        </Panel>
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
