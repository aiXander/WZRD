// Prepare's left column: the layer list (one row per design layer) and
// the region list (a Groups section, then one row per pack region). Selection
// rules shared with the surface map: clicking the selected thing again
// deselects it, Esc clears every selection (shortcuts.ts). Each layer row has a
// delete × (always shown on the selected row, on hover otherwise); deletes are
// undoable (⌘Z or the header's Undo — actions.ts::deleteLayer). Region rows have
// a rename ✎ the same way; the name saves to the pack's identity.json
// (actions.ts::renameRegion). ⇧-click on a region builds a set to group, or with
// a group row selected toggles its membership (actions.ts::shiftPickRegion).

import { useState, useSyncExternalStore } from 'react';
import {
  clearSelection,
  createGroup,
  deleteGroup,
  deleteLayer,
  lastDeletedLayer,
  renameGroup,
  renameRegion,
  subscribeLayerUndo,
  undoDeleteLayer,
} from '../state/actions';
import { getMask, useMaskVersion } from '../state/masks';
import {
  layerHue,
  effectName,
  groupTarget,
  hueForIndex,
  layerTitle,
  prettify,
  regionName,
  selectorCovers,
  targetLabel,
  type Layer,
} from '../state/scene';
import { useStore } from '../state/store';
import { ContextMenu, type MenuItem } from '../ui/ContextMenu';
import { NamePrompt } from '../ui/media/NamePrompt';
import { Btn, InlineEdit, Panel } from '../ui/primitives';
import { GroupChip, RegionGlyph } from './LayerStack';

export function LayerList({
  layers,
  armed,
  onNew,
  className = '',
}: {
  layers: Layer[];
  /** "+ New" is armed: the next region click creates a layer. */
  armed: boolean;
  onNew: () => void;
  className?: string;
}) {
  const pack = useStore((s) => s.pack);
  const selected = useStore((s) => s.selectedLayerId);
  const setSelected = useStore((s) => s.setSelectedLayerId);
  const setHovered = useStore((s) => s.setHoveredLayerId);
  const undoable = useSyncExternalStore(subscribeLayerUndo, lastDeletedLayer);

  function pick(id: string) {
    // A layer row aims the inspector; a stale region or group pick would keep
    // glowing on the map, so it goes. Clicking the selected row again deselects.
    clearSelection();
    setSelected(id === selected ? null : id);
  }

  return (
    <Panel
      title="Layers"
      right={
        <div className="flex items-center gap-1">
          {undoable && (
            <Btn size="sm" tone="ghost" onClick={() => undoDeleteLayer()} title={`Restore “${prettify(undoable)}” (⌘Z)`}>
              ↶ Undo
            </Btn>
          )}
          <Btn size="sm" tone="design" active={armed} onClick={onNew} title="New layer on the selected region or group — or click one next">
            + New
          </Btn>
        </div>
      }
      className={className}
      bodyClassName="overflow-auto"
    >
      <div className="flex flex-col p-1.5 gap-1" onMouseLeave={() => setHovered(null)}>
        {layers.length === 0 && (
          <div className="p-2 text-[11px] text-fg3 leading-snug">
            The surface is dark. Click a region on the map, then <b className="text-fg2">+ New</b>.
          </div>
        )}
        {layers.map((b, i) => {
          const sel = b.id === selected;
          return (
            <div
              key={b.id}
              role="button"
              tabIndex={-1}
              onMouseEnter={() => setHovered(b.id)}
              onClick={() => pick(b.id)}
              title={sel ? 'Click again to deselect (Esc) · Delete / ⌫ removes it' : undefined}
              className={
                'group flex items-center gap-2 h-10 pl-1.5 pr-1 rounded-md border text-left cursor-pointer ' +
                (sel ? 'bg-raised border-design/60' : 'border-transparent hover:bg-panel2')
              }
            >
              <RegionGlyph layer={b} pack={pack} hue={layerHue(b, pack, i)} size={26} />
              <div className="min-w-0 flex-1">
                <div className="text-[12px] font-medium truncate">{layerTitle(b)}</div>
                <div className="text-[10px] text-fg3 truncate">
                  {targetLabel(b, pack)} · {prettify(effectName(b.effect))}
                </div>
              </div>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  deleteLayer(b.id);
                }}
                title="Delete layer (Delete / ⌫) — ⌘Z restores it"
                aria-label={`Delete ${layerTitle(b)}`}
                className={
                  'w-6 h-6 shrink-0 rounded flex items-center justify-center text-[14px] leading-none text-fg3 ' +
                  'hover:text-bad hover:bg-bad/15 focus:opacity-100 ' +
                  (sel ? 'opacity-100' : 'opacity-0 group-hover:opacity-100')
                }
              >
                ×
              </button>
            </div>
          );
        })}
      </div>
    </Panel>
  );
}

/** The Groups section: a row per group, and the "Group N regions…" button
 *  while regions are ⇧-clicked into a set. */
function GroupRows({
  layers,
  onPick,
  onCreate,
}: {
  layers: Layer[];
  onPick: (id: string) => void;
  onCreate: (target: string) => void;
}) {
  const pack = useStore((s) => s.pack);
  const sel = useStore((s) => s.selectedGroupId);
  const regionSet = useStore((s) => s.regionSet);
  const setRegionSet = useStore((s) => s.setRegionSet);
  const [naming, setNaming] = useState<{ anchor: HTMLElement; from: string | null } | null>(null);
  const [menu, setMenu] = useState<{ x: number; y: number; items: MenuItem[] } | null>(null);
  const groups = pack?.groups ?? [];
  const n = regionSet.length;
  return (
    <>
      <div className="flex items-center gap-1 h-6 pl-1.5">
        <span className="label flex-1">Groups</span>
        {n > 0 && (
          <>
            <Btn size="xs" tone="design" onClick={(e) => setNaming({ anchor: e.currentTarget as HTMLElement, from: null })} title="Name a new group of the picked regions">
              Group {n} region{n === 1 ? '' : 's'}…
            </Btn>
            <Btn size="xs" tone="ghost" square onClick={() => setRegionSet([])} title="Clear the picked regions">
              ×
            </Btn>
          </>
        )}
      </div>
      {groups.length === 0 && !n && <div className="px-1.5 pb-1 text-[10px] text-fg4 leading-snug">⇧-click regions, on the map or below, to make a group.</div>}
      {groups.map((g) => {
        const on = layers.filter((b) => b.select?.group === g.id).length;
        return (
          <div key={g.id}>
            <div
              onClick={() => onPick(g.id)}
              onDoubleClick={() => onCreate(groupTarget(g.id))}
              onContextMenu={(e) => {
                e.preventDefault();
                const anchor = e.currentTarget as HTMLElement;
                setMenu({
                  x: e.clientX,
                  y: e.clientY,
                  items: [
                    { label: 'Rename…', onClick: () => setNaming({ anchor, from: g.id }) },
                    { label: 'Delete', danger: true, onClick: () => void deleteGroup(g.id) },
                  ],
                });
              }}
              title={`${g.members.map((m) => regionName(pack, m)).join(', ')}\nclick: select (again: next layer / deselect) · double-click: new layer here · right-click: rename, delete`}
              className={'flex items-center gap-2 h-7 px-1.5 rounded-md cursor-pointer ' + (sel === g.id ? 'bg-raised ring-1 ring-design/50' : 'hover:bg-panel2')}
            >
              <GroupChip members={g.members} pack={pack} />
              <span className="text-[11px] truncate flex-1">{prettify(g.id)}</span>
              <span className="num text-[10px] text-fg4">×{g.members.length}</span>
              <span className={'num text-[10px] w-4 text-right ' + (on ? 'text-design' : 'text-fg4')}>{on || '·'}</span>
            </div>
            {sel === g.id && <div className="px-1.5 py-0.5 text-[10px] text-fg3">⇧-click regions to add or remove them</div>}
          </div>
        );
      })}
      {naming && (
        <NamePrompt
          anchor={naming.anchor}
          suggestions={[]}
          initial={naming.from ?? ''}
          title={naming.from ? 'Rename group' : `Name this group of ${n} region${n === 1 ? '' : 's'}`}
          action={naming.from ? 'Rename' : 'Group'}
          placeholder="windows"
          onSubmit={(name) => void (naming.from ? renameGroup(naming.from, name) : createGroup(name))}
          onClose={() => setNaming(null)}
        />
      )}
      {menu && <ContextMenu x={menu.x} y={menu.y} items={menu.items} onClose={() => setMenu(null)} />}
    </>
  );
}

export function RegionList({
  layers,
  onPick,
  onPickGroup,
  onCreate,
}: {
  layers: Layer[];
  onPick: (id: string, shift: boolean) => void;
  onPickGroup: (id: string) => void;
  /** New layer on a target: a region id or `group:<id>`. */
  onCreate: (target: string) => void;
}) {
  const pack = useStore((s) => s.pack);
  const sel = useStore((s) => s.selectedRegionId);
  const regionSet = useStore((s) => s.regionSet);
  const groupMembers = useStore((s) => pack?.groups.find((g) => g.id === s.selectedGroupId)?.members);
  const [renaming, setRenaming] = useState<string | null>(null);
  useMaskVersion();
  if (!pack) return null;
  return (
    <div className="flex flex-col p-1.5 gap-0.5">
      <GroupRows layers={layers} onPick={onPickGroup} onCreate={onCreate} />
      <div className="my-1 border-t border-line" />
      {pack.regions.map((region, i) => {
        const inGroups = pack.groups.filter((g) => g.members.includes(region.id)).map((g) => prettify(g.id));
        const picked = regionSet.includes(region.id) || !!groupMembers?.includes(region.id);
        const n = layers.filter((b) => selectorCovers(b.select, pack, region)).length;
        const m = getMask(region.id);
        const hue = hueForIndex(i);
        return (
          <div
            key={region.id}
            onClick={(e) => renaming !== region.id && onPick(region.id, e.shiftKey)}
            onDoubleClick={(e) => renaming !== region.id && !e.shiftKey && onCreate(region.id)}
            title={`${region.id}${inGroups.length ? ' · in ' + inGroups.join(', ') : ''}\nclick: select (again: next layer / deselect) · ⇧-click: pick for a group · double-click: new layer here`}
            className={
              'group flex items-center gap-2 h-7 px-1.5 rounded-md cursor-pointer ' +
              (sel === region.id ? 'bg-raised ring-1 ring-design/50' : picked ? 'bg-design/10 ring-1 ring-design/30' : 'hover:bg-panel2')
            }
          >
            <span
              className="w-4 h-3 shrink-0 rounded-[2px]"
              style={{
                background: `hsl(${hue} 85% 62%)`,
                WebkitMaskImage: m ? `url(${m.thumb})` : undefined,
                WebkitMaskSize: '100% 100%',
              }}
            />
            {renaming === region.id ? (
              <InlineEdit
                value={regionName(pack, region.id)}
                onCommit={(name) => void renameRegion(region.id, name)}
                onDone={() => setRenaming(null)}
                editing
                className="text-[11px] flex-1 w-0"
              />
            ) : (
              <>
                <span className="text-[11px] truncate flex-1">{regionName(pack, region.id)}</span>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    setRenaming(region.id);
                  }}
                  onDoubleClick={(e) => e.stopPropagation()}
                  title="Rename region"
                  aria-label={`Rename ${regionName(pack, region.id)}`}
                  className={
                    'w-5 h-5 shrink-0 rounded flex items-center justify-center text-[11px] leading-none text-fg3 ' +
                    'hover:text-fg hover:bg-panel2 focus:opacity-100 ' +
                    (sel === region.id ? 'opacity-100' : 'opacity-0 group-hover:opacity-100')
                  }
                >
                  ✎
                </button>
              </>
            )}
            <span className={'num text-[10px] w-4 text-right ' + (n ? 'text-design' : 'text-fg4')}>{n || '·'}</span>
          </div>
        );
      })}
    </div>
  );
}
