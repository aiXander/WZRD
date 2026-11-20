// "+ New layer" and a layer's "lights: …": one popover. A name, the
// regions as a checklist (all ticked for a new layer), All / None, the show's groups
// as one-click presets, and once more than one is ticked how it lights them (as one
// surface, each separately, one at a time, and with every region ticked the whole frame
// unmasked: everything a layer's target can say). Clicking regions on the stage while it is open ticks them too
// (`state/targetPicker.ts`). Create makes the layer on the wall, dark (a plain clip
// layer: nothing changes in front of the crowd until a clip is fired on its row);
// Apply re-aims an existing one. The selector rule (all / one region / a group's
// exact members / an auto-made group named after the layer) is `actions.ts::selectorFor`.
// The show's groups and region names are managed here too (they had a row each before
// rows were layers): right-click a group to rename or delete it, double-click a region
// to rename it.

import { useState } from 'react';
import { createLayer, deleteGroup, renameGroup, renameRegion, selectorFor, setLayerSelect, withMembers, type MembersMode } from '../state/actions';
import { useLayerName } from '../state/decks';
import { getMask, useMaskVersion } from '../state/masks';
import { hueForIndex, prettify, regionName } from '../state/scene';
import { useStore } from '../state/store';
import { closeTargetPicker, patchTargetPick, useTargetPicker } from '../state/targetPicker';
import { ContextMenu } from '../ui/ContextMenu';
import { NamePrompt } from '../ui/media/NamePrompt';
import { Popover } from '../ui/Popover';
import { Btn, InlineEdit } from '../ui/primitives';
import { GroupChip } from './Mixer';

/** A region's silhouette in its colour. */
function RegionMark({ id, index }: { id: string; index: number }) {
  useMaskVersion();
  const mask = getMask(id);
  return (
    <span
      className="w-5 h-3.5 shrink-0 rounded-[2px]"
      style={{ background: `hsl(${hueForIndex(index)} 85% 62%)`, WebkitMaskImage: mask ? `url(${mask.thumb})` : undefined, WebkitMaskSize: '100% 100%' }}
    />
  );
}

const MEMBERS: { id: MembersMode; label: string; title: string }[] = [
  { id: 'merge', label: 'as one surface', title: 'One surface: a clip spans every ticked region' },
  { id: 'each', label: 'each separately', title: 'Each region gets the clip in its own box, position and seed' },
  { id: 'random_each', label: 'one, new every 4 bars', title: 'One random region at a time, a different one every 4 bars' },
  { id: 'random_static', label: 'one, fixed', title: 'One random region, fixed' },
  { id: 'canvas', label: 'Full frame', title: 'The whole frame, no region mask: light lands between and around the regions too (calibration, full-wall washes)' },
];

export function LayerTargetPopover() {
  const pick = useTargetPicker((s) => s.pick);
  const layerName = useLayerName(pick?.layer ?? '');
  const pack = useStore((s) => s.pack);
  const [busy, setBusy] = useState(false);
  const [groupMenu, setGroupMenu] = useState<{ x: number; y: number; group: string; anchor: HTMLElement } | null>(null);
  const [renamingGroup, setRenamingGroup] = useState<{ group: string; anchor: HTMLElement } | null>(null);
  const [renamingRegion, setRenamingRegion] = useState<string | null>(null);
  if (!pick || !pack) return null;
  const all = pack.regions.map((r) => r.id);
  const ticked = new Set(pick.regions);
  const many = pick.regions.length > 1;
  const allTicked = all.every((id) => ticked.has(id));
  // Full frame needs every region ticked; unticking one falls back to one surface.
  const members: MembersMode = pick.members === 'canvas' && !allTicked ? 'merge' : pick.members;
  const isNew = pick.layer == null;

  const done = async () => {
    const regions = all.filter((id) => ticked.has(id));
    // A second Enter while the group for this set is being written would make a second layer.
    if (!regions.length || busy) return;
    setBusy(true);
    const name = pick.name.trim() || 'Layer';
    const base = await selectorFor(regions, many && members === 'merge', name);
    setBusy(false);
    if (!base) return;
    const select = many ? withMembers(base, members) : base;
    if (isNew) createLayer({ select, name });
    else setLayerSelect(pick.layer!, select);
    closeTargetPicker();
  };

  return (
    <Popover anchor={pick.anchor} onClose={closeTargetPicker} width={300} keepOpenWithin='[data-anchor="stage"]'>
      <div className="flex flex-col gap-2 text-[11px]" data-target-picker="">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-fg">{isNew ? 'New layer' : `What ${layerName} lights`}</span>
          <span className="ml-auto text-[10px] text-fg4">click regions on the stage too</span>
        </div>
        {isNew && (
          <input
            autoFocus
            value={pick.name}
            onChange={(e) => patchTargetPick({ name: e.target.value })}
            onKeyDown={(e) => e.key === 'Enter' && void done()}
            className="h-7 px-2 rounded-md bg-bg border border-line2 text-[12px] text-fg"
            aria-label="Layer name"
          />
        )}
        <div className="flex flex-wrap items-center gap-1">
          <Btn size="xs" tone="ghost" onClick={() => patchTargetPick({ regions: all })}>
            All
          </Btn>
          <Btn size="xs" tone="ghost" onClick={() => patchTargetPick({ regions: [] })}>
            None
          </Btn>
          {pack.groups.map((g) => (
            <button
              key={g.id}
              onClick={() => patchTargetPick({ regions: [...g.members] })}
              onContextMenu={(e) => {
                e.preventDefault();
                setGroupMenu({ x: e.clientX, y: e.clientY, group: g.id, anchor: e.currentTarget });
              }}
              title={`Tick exactly ${prettify(g.id)}: ${g.members.map((m) => regionName(pack, m)).join(', ')}\nright-click: rename, delete`}
              className="h-6 max-w-[132px] px-1.5 rounded border border-line2 text-fg2 hover:text-fg hover:border-fg4 flex items-center gap-1 min-w-0"
            >
              <GroupChip members={g.members} pack={pack} />
              <span className="truncate">{prettify(g.id)}</span>
            </button>
          ))}
        </div>
        <div className="max-h-[220px] overflow-auto flex flex-col rounded-md border border-line">
          {pack.regions.map((r, i) => (
            <label key={r.id} className="flex items-center gap-2 h-7 px-2 hover:bg-panel2 cursor-pointer">
              <input
                type="checkbox"
                checked={ticked.has(r.id)}
                onChange={() => patchTargetPick({ regions: ticked.has(r.id) ? pick.regions.filter((x) => x !== r.id) : [...pick.regions, r.id] })}
              />
              <RegionMark id={r.id} index={i} />
              {renamingRegion === r.id ? (
                <InlineEdit value={regionName(pack, r.id)} onCommit={(v) => void renameRegion(r.id, v)} onDone={() => setRenamingRegion(null)} editing className="text-[11px] flex-1 w-0" />
              ) : (
                <span
                  className="truncate text-fg2"
                  title="double-click: rename"
                  onDoubleClick={(e) => {
                    e.preventDefault();
                    setRenamingRegion(r.id);
                  }}
                >
                  {regionName(pack, r.id)}
                </span>
              )}
            </label>
          ))}
        </div>
        {many && (
          <div className="flex flex-wrap items-center gap-1" role="radiogroup" aria-label="How it lights them">
            {MEMBERS.filter((o) => o.id !== 'canvas' || allTicked).map((o) => (
              <button
                key={o.id}
                role="radio"
                aria-checked={members === o.id}
                title={o.title}
                onClick={() => patchTargetPick({ members: o.id })}
                className={'h-6 px-2 rounded border ' + (members === o.id ? 'border-deck/70 bg-deck/15 text-fg' : 'border-line2 text-fg3 hover:text-fg')}
              >
                {o.label}
              </button>
            ))}
          </div>
        )}
        <div className="flex items-center gap-2">
          <span className="text-[10px] text-fg4 leading-snug">
            {isNew ? 'Lands on the wall, dark: fire a clip on its row to light it.' : 'On the wall it fades over the clip fade; on a cue at TAKE.'}
          </span>
          <Btn size="sm" tone="design" active disabled={!ticked.size || busy} onClick={() => void done()} className="ml-auto shrink-0">
            {isNew ? 'Create' : 'Apply'}
          </Btn>
        </div>
      </div>
      {groupMenu && (
        <ContextMenu
          x={groupMenu.x}
          y={groupMenu.y}
          items={[
            { label: 'Rename group…', onClick: () => setRenamingGroup({ group: groupMenu.group, anchor: groupMenu.anchor }) },
            { label: 'Delete group', danger: true, title: 'Its regions stay; refused while a layer on the wall lights it', onClick: () => void deleteGroup(groupMenu.group) },
          ]}
          onClose={() => setGroupMenu(null)}
        />
      )}
      {renamingGroup && (
        <NamePrompt
          anchor={renamingGroup.anchor}
          suggestions={[]}
          initial={renamingGroup.group}
          title="Rename group"
          action="Rename"
          placeholder="windows"
          onSubmit={(name) => void renameGroup(renamingGroup.group, name)}
          onClose={() => setRenamingGroup(null)}
        />
      )}
    </Popover>
  );
}
