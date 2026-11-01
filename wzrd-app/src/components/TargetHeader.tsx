// Prepare's half of a deck row: the row's label is the room's one list of
// targets. Click = select the target and its first layer (again: next layer,
// past the last: deselect, like the map), ⇧-click a region = pick it for a
// group, or with a group selected toggle its membership
// (actions.ts::shiftPickRegion), double-click = new layer, right-click = new layer
// / rename / delete. Each chip is one layer on the target: click aims the inspector
// at it, hover lights it on the map, right-click deletes it, "+" adds a layer.
// Delete / ⌫ removes the selected layer, ⌘Z restores it.
//
// A layer on the target goes on its row however its members light: "each
// separately" and "random" group layers sit on the group's row, tagged. They just
// can't play the row's clips (state/clips.ts::clipsByTarget), which need one
// surface. Layers with no row at all (`all`, or a target the pack no longer has)
// get `StrayLayersRow`.

import { useEffect, useRef, useState } from 'react';
import type { PackInfo } from '../api/ipc';
import { clearSelection, createGroup, deleteGroup, deleteLayer, renameGroup, renameRegion } from '../state/actions';
import { UNASSIGNED } from '../state/decks';
import { effectName, groupTarget, inputsFor, layerTitle, prettify, regionName, selectorCovers, targetGroup, targetLabel, type Layer } from '../state/scene';
import { useStore } from '../state/store';
import { ContextMenu, type MenuItem } from '../ui/ContextMenu';
import { NamePrompt } from '../ui/media/NamePrompt';
import { Btn, InlineEdit } from '../ui/primitives';
import { TargetGlyph, type Row } from './ClipGrid';

export const TARGET_HEADER_W = 188;

/** The deck row a layer's chip sits on, or null when it has none. */
export function rowOfLayer(layer: Layer, pack: PackInfo | null): string | null {
  const s = layer.select ?? {};
  if (typeof s.region === 'string' && pack?.regions.some((r) => r.id === s.region)) return s.region;
  if (typeof s.group === 'string' && pack?.groups.some((g) => g.id === s.group)) return groupTarget(s.group);
  return null;
}

/** `named`: show the layer's name, for two layers a row can't tell apart by effect. */
function LayerChip({ layer, named }: { layer: Layer; named?: boolean }) {
  const pack = useStore((s) => s.pack);
  const catalog = useStore((s) => s.catalog);
  const selected = useStore((s) => s.selectedLayerId === layer.id);
  const setSelected = useStore((s) => s.setSelectedLayerId);
  const setHovered = useStore((s) => s.setHoveredLayerId);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const name = effectName(layer.effect);
  const s = layer.select ?? {};
  const how = s.group != null && !s.merge ? (s.pick ? 'random' : 'each') : null;
  const dark = inputsFor(layer.effect, catalog).some((i) => i.type === 'image' && i.default == null && !layer.params?.[i.name]?.clip);
  return (
    <>
    <button
      onClick={(e) => {
        e.stopPropagation();
        clearSelection();
        if (!selected) setSelected(layer.id);
      }}
      onDoubleClick={(e) => e.stopPropagation()}
      onContextMenu={(e) => {
        e.preventDefault();
        e.stopPropagation();
        setMenu({ x: e.clientX, y: e.clientY });
      }}
      onMouseEnter={() => setHovered(layer.id)}
      onMouseLeave={() => setHovered(null)}
      title={
        `${layerTitle(layer)} · ${targetLabel(layer, pack)}` +
        (dark ? '\nDark: this effect needs a clip' : '') +
        `\nclick: ${selected ? 'deselect (Esc)' : 'edit it'} · right-click: delete · Delete / ⌫ removes the selected layer`
      }
      className={
        'h-5 max-w-full px-1.5 rounded border text-[10px] truncate ' +
        (selected
          ? 'border-design bg-design/20 text-fg'
          : 'border-line2 hover:border-design/60 ' + (dark ? 'text-fg4 italic' : 'text-fg2 hover:text-fg'))
      }
    >
      {named && <span className="text-fg3">{layerTitle(layer)} · </span>}
      {name === 'videoClip' ? 'Plain clip' : prettify(name)}
      {how && <span className="text-fg3"> · {how}</span>}
    </button>
    {menu && (
      // Clicks in a menu still bubble through the React tree to the row label.
      <span onClick={(e) => e.stopPropagation()} onDoubleClick={(e) => e.stopPropagation()}>
        <ContextMenu
          x={menu.x}
          y={menu.y}
          items={[{ label: 'Delete layer', danger: true, title: '⌘Z restores it', onClick: () => deleteLayer(layer.id) }]}
          onClose={() => setMenu(null)}
        />
      </span>
    )}
    </>
  );
}

export function TargetHeader({
  row,
  layers,
  onPick,
  onCreate,
}: {
  row: Row;
  layers: Layer[];
  onPick: (target: string, shift: boolean) => void;
  onCreate: (target: string) => void;
}) {
  const pack = useStore((s) => s.pack);
  const group = targetGroup(row.id);
  const selectedLayer = useStore((s) => s.selectedLayerId);
  const target = useStore((s) => (group != null ? s.selectedGroupId === group : s.selectedRegionId === row.id));
  const picked = useStore(
    (s) => s.regionSet.includes(row.id) || !!pack?.groups.find((g) => g.id === s.selectedGroupId)?.members.includes(row.id)
  );
  const [renaming, setRenaming] = useState<{ anchor: HTMLElement } | null>(null);
  const [menu, setMenu] = useState<{ x: number; y: number; items: MenuItem[] } | null>(null);
  const self = useRef<HTMLDivElement | null>(null);
  const on = layers.filter((b) => rowOfLayer(b, pack) === row.id);
  const selected = target || on.some((b) => b.id === selectedLayer);
  const region = group == null ? pack?.regions.find((r) => r.id === row.id) : undefined;
  // Lit through a group or an All layer: this row isn't dark, it just has no chip.
  const via = region
    ? [...new Set(layers.filter((b) => !on.includes(b) && selectorCovers(b.select, pack!, region)).map((b) => (b.select?.group != null ? prettify(b.select.group) : 'All')))]
    : [];
  const effects = on.map((b) => effectName(b.effect));
  const inGroups = region ? (pack?.groups ?? []).filter((g) => g.members.includes(region.id)).map((g) => prettify(g.id)) : [];

  // A pick on the map brings its row into view.
  useEffect(() => {
    if (selected) self.current?.scrollIntoView({ block: 'nearest' });
  }, [selected]);

  if (row.id === UNASSIGNED) {
    return (
      <div className="shrink-0 flex items-center gap-1.5 pl-1" style={{ width: TARGET_HEADER_W }}>
        <TargetGlyph row={row} pack={pack} big />
        <span className="truncate text-[12px] text-fg3">{row.label}</span>
      </div>
    );
  }

  const openMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    const anchor = e.currentTarget as HTMLElement;
    const items: MenuItem[] = [
      { label: 'New layer here', onClick: () => onCreate(row.id) },
      { label: 'Rename…', onClick: () => setRenaming({ anchor }) },
    ];
    if (group != null) items.push({ label: 'Delete group', danger: true, onClick: () => void deleteGroup(group) });
    setMenu({ x: e.clientX, y: e.clientY, items });
  };

  return (
    <>
    <div
      ref={self}
      data-row-selected={selected ? '' : undefined}
      onClick={(e) => !renaming && onPick(row.id, e.shiftKey)}
      onDoubleClick={(e) => !renaming && !e.shiftKey && onCreate(row.id)}
      onContextMenu={openMenu}
      title={
        (row.members ? `${row.members.map((m) => regionName(pack, m)).join(', ')}\n` : '') +
        (region ? `${region.id}${inGroups.length ? ' · in ' + inGroups.join(', ') : ''}\n` : '') +
        (group != null
          ? 'click: select (again: next layer / deselect) · then ⇧-click regions to add or remove them · double-click: new layer here · right-click: rename, delete'
          : 'click: select (again: next layer / deselect) · ⇧-click: pick for a group · double-click: new layer here · right-click: rename')
      }
      className={
        'shrink-0 flex flex-col justify-center gap-1 pl-1 pr-1.5 py-0.5 rounded-md cursor-pointer min-w-0 ' +
        (target ? 'bg-raised ring-1 ring-design/60' : picked ? 'bg-design/10 ring-1 ring-design/30' : 'hover:bg-panel2')
      }
      style={{ width: TARGET_HEADER_W }}
    >
      <div className="flex items-center gap-1.5 min-w-0">
        <TargetGlyph row={row} pack={pack} big />
        {renaming && group == null ? (
          <InlineEdit
            value={regionName(pack, row.id)}
            onCommit={(name) => void renameRegion(row.id, name)}
            onDone={() => setRenaming(null)}
            editing
            className="text-[12px] flex-1 w-0"
          />
        ) : (
          <span className="truncate text-[12px] font-medium text-fg">{row.label}</span>
        )}
        {row.members && <span className="num text-[10px] text-fg4 ml-auto shrink-0">×{row.members.length}</span>}
      </div>
      <div className="flex flex-wrap items-center gap-1 min-w-0">
        {on.map((b) => (
          <LayerChip key={b.id} layer={b} named={effects.filter((n) => n === effectName(b.effect)).length > 1} />
        ))}
        <button
          onClick={(e) => {
            e.stopPropagation();
            onCreate(row.id);
          }}
          onDoubleClick={(e) => e.stopPropagation()}
          title={on.length ? 'Add another layer here' : via.length ? 'Give it a layer of its own' : 'Give this a layer'}
          className={
            'h-5 rounded border border-dashed border-line2 text-[10px] text-fg3 hover:text-design hover:border-design/60 ' +
            (on.length || via.length ? 'w-5' : 'px-1.5')
          }
        >
          {on.length || via.length ? '+' : '+ Light up'}
        </button>
        {via.length > 0 && <span className="text-[10px] text-fg3 truncate">via {via.join(', ')}</span>}
      </div>
    </div>
      {renaming && group != null && (
        <NamePrompt
          anchor={renaming.anchor}
          suggestions={[]}
          initial={group}
          title="Rename group"
          action="Rename"
          placeholder="windows"
          onSubmit={(name) => void renameGroup(group, name)}
          onClose={() => setRenaming(null)}
        />
      )}
      {menu && <ContextMenu x={menu.x} y={menu.y} items={menu.items} onClose={() => setMenu(null)} />}
    </>
  );
}

/** Layers with no deck row: `all`, or a target the pack no longer has. Absent
 *  when there are none. */
export function StrayLayersRow({ layers }: { layers: Layer[] }) {
  const pack = useStore((s) => s.pack);
  const stray = layers.filter((b) => rowOfLayer(b, pack) == null);
  const selected = useStore((s) => stray.some((b) => b.id === s.selectedLayerId));
  const self = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (selected) self.current?.scrollIntoView({ block: 'nearest' });
  }, [selected]);
  if (!stray.length) return null;
  return (
    <div ref={self} className={'flex items-center gap-2 min-h-[44px] px-2 py-1 border-b border-line/60' + (selected ? ' bg-design/5' : '')}>
      <span className="shrink-0 pl-1 text-[12px] font-medium text-fg" style={{ width: TARGET_HEADER_W }}>
        {stray.every((b) => b.select?.all) ? 'All' : 'Other'}
      </span>
      <div className="flex flex-wrap items-center gap-1 min-w-0">
        {stray.map((b) => (
          <LayerChip key={b.id} layer={b} />
        ))}
      </div>
    </div>
  );
}

/** "Group N regions…": names the ⇧-clicked set. In the inspector (the room's "what
 *  can I do with this" panel) and floating on the map, where the picking happens. */
export function GroupButton({ wide }: { wide?: boolean }) {
  const n = useStore((s) => s.regionSet.length);
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  return (
    <>
      <Btn
        tone="design"
        active
        size={wide ? 'md' : 'xs'}
        onClick={(e) => setAnchor(e.currentTarget as HTMLElement)}
        title="Name a new group of the picked regions"
      >
        Group {n} region{n === 1 ? '' : 's'}…
      </Btn>
      {anchor && (
        <NamePrompt
          anchor={anchor}
          suggestions={[]}
          initial=""
          title={`Name this group of ${n} region${n === 1 ? '' : 's'}`}
          action="Group"
          placeholder="windows"
          onSubmit={(name) => void createGroup(name)}
          onClose={() => setAnchor(null)}
        />
      )}
    </>
  );
}

/** Floats over the map while ⇧-click means something: building a set to group,
 *  or editing the selected group's members. */
export function GroupPicksOverlay() {
  const pack = useStore((s) => s.pack);
  const n = useStore((s) => s.regionSet.length);
  const setRegionSet = useStore((s) => s.setRegionSet);
  const selectedGroup = useStore((s) => (pack?.groups.some((g) => g.id === s.selectedGroupId) ? s.selectedGroupId : null));
  if (!selectedGroup && !n) return null;
  return (
    <div className="absolute z-10 top-2 left-1/2 -translate-x-1/2 flex items-center gap-1.5 h-8 pl-3 pr-1.5 rounded-full border border-design/60 bg-raised/95 shadow-lg whitespace-nowrap text-[11px] text-fg2">
      {selectedGroup ? (
        <span className="pr-1.5">⇧-click regions to add or remove them from {prettify(selectedGroup)}</span>
      ) : (
        <>
          <GroupButton />
          <Btn size="xs" tone="ghost" square onClick={() => setRegionSet([])} title="Clear the picked regions">
            ×
          </Btn>
        </>
      )}
    </div>
  );
}
