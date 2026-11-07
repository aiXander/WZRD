// The side panel's headers for a picked target: one row with the aim's leg badge, the
// name, a ⋮ menu (duplicate, delete) and a ▸ that folds out what rarely changes: what
// the layer lights, how it takes a group's members, the edge fade. The body under a
// layer's header is the FX stack (`FxStack.tsx`), under a dark target's the same
// stack's "+ Add effect".

import { useState } from 'react';
import {
  clearSelection,
  deleteLayer,
  duplicateLayer,
  renameLayer,
  setLayerMembers,
  type MembersMode,
} from '../state/actions';
import { prettify, regionName, type Layer } from '../state/scene';
import { useStore } from '../state/store';
import { openLayerTarget } from '../state/targetPicker';
import { lightsLabel } from './LayerRowHeader';
import { Popover } from '../ui/Popover';
import { Btn, InlineEdit } from '../ui/primitives';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';
import { EdgeFade } from './EdgeFade';

const DETAILS_KEY = 'wzrd.inspector.details';

type MenuItem = { label: string; title?: string; danger?: boolean; onClick: () => void };

/** The inspector's one header row, with `details` folded under it. The fold is one
 *  per-machine setting, so it stays put from target to target. */
function HeaderBar({
  lead,
  name,
  summary,
  details,
  menu,
}: {
  lead: React.ReactNode;
  name: React.ReactNode;
  /** What the folded details hold, for the fold button's tooltip. */
  summary: string;
  details: React.ReactNode;
  menu?: MenuItem[];
}) {
  const [fold, setFold] = useStoredChoice(DETAILS_KEY, '0', oneOf('0', '1'));
  const [menuAt, setMenuAt] = useState<HTMLElement | null>(null);
  const open = fold === '1';
  const toggle = () => setFold(open ? '0' : '1');
  return (
    <div className={'shrink-0 border-b border-line ' + (open ? 'pb-2' : '')}>
      <div className="h-8 pl-3 pr-2 flex items-center gap-2">
        <div className="shrink-0">{lead}</div>
        <div className="flex-1 min-w-0 flex items-center">{name}</div>
        <Btn size="xs" tone="ghost" square active={open} onClick={toggle} className="!text-[13px]" title={(open ? 'Fold: ' : 'Show: ') + summary}>
          {open ? '▾' : '▸'}
        </Btn>
        {menu && (
          <>
            <Btn size="xs" tone="ghost" square onClick={(e) => setMenuAt(menuAt ? null : (e.currentTarget as HTMLElement))} className="!text-[13px]" title="Duplicate, delete">
              ⋮
            </Btn>
            {menuAt && (
              <Popover anchor={menuAt} onClose={() => setMenuAt(null)} width={150}>
                <div className="p-1 flex flex-col">
                  {menu.map((m) => (
                    <button
                      key={m.label}
                      title={m.title}
                      className={'w-full text-left px-2.5 h-7 text-[11px] rounded hover:bg-panel2 ' + (m.danger ? 'text-live' : '')}
                      onClick={() => {
                        setMenuAt(null);
                        m.onClick();
                      }}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
              </Popover>
            )}
          </>
        )}
        <Btn size="xs" tone="ghost" square onClick={clearSelection} title="Deselect (Esc)">
          ×
        </Btn>
      </div>
      {open && <div className="px-3 flex flex-col gap-1.5">{details}</div>}
    </div>
  );
}

const MEMBERS: { id: MembersMode; label: string; title: string }[] = [
  { id: 'each', label: 'each separately', title: 'The effect runs once per member, each with its own box, position and seed' },
  { id: 'merge', label: 'as one surface', title: 'One surface: a single clip or shader spans all the members' },
  { id: 'random_each', label: 'one, new every 4 bars', title: 'A different random member every 4 bars' },
  { id: 'random_static', label: 'one, fixed', title: 'One random member, fixed' },
];

/** Name, ⋮ (duplicate / delete) and deselect; folded under them, what the layer lights. */
export function LayerHeader({ lead, layer }: { lead: React.ReactNode; layer: Layer }) {
  const pack = useStore((s) => s.pack);
  const sel = layer.select ?? {};
  const group: string | null = sel.group ?? null;
  const kind: 'region' | 'group' | 'all' = 'region' in sel ? 'region' : group != null ? 'group' : 'all';
  const members: MembersMode = sel.merge ? 'merge' : sel.pick?.mode ?? 'each';
  const lights = lightsLabel(layer, pack);
  const select = 'flex-1 min-w-0 h-6 text-[11px]';

  return (
    <HeaderBar
      lead={lead}
      name={<InlineEdit value={layer.id} onCommit={(name) => renameLayer(layer.id, name)} className="text-[12px] font-semibold flex-1 min-w-0" />}
      summary={`what this layer lights (${lights}), edge fade`}
      menu={[
        { label: 'Duplicate', title: 'Duplicate this layer', onClick: () => duplicateLayer(layer.id) },
        { label: 'Delete', title: 'Delete layer (Delete / ⌫) — ⌘Z restores it', danger: true, onClick: () => deleteLayer(layer.id) },
      ]}
      details={
        <>
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="shrink-0 w-12 text-[11px] text-fg3">Lights</span>
            <button
              onClick={(e) => openLayerTarget(e.currentTarget, layer)}
              className="flex-1 min-w-0 h-6 px-1.5 rounded border border-line2 text-left text-[11px] text-fg2 truncate hover:text-fg hover:border-fg4"
              title="What this layer lights: tick regions (or click them on the stage)"
            >
              {lights}
            </button>
            {kind !== 'region' && !sel.canvas && (
              <select
                value={members}
                onChange={(e) => setLayerMembers(layer.id, e.target.value as MembersMode)}
                className={select}
                title={'How it takes the members:\n' + MEMBERS.map((m) => `${m.label}: ${m.title}`).join('\n')}
              >
                {MEMBERS.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            )}
          </div>
          {kind === 'region' && typeof sel.region === 'string' && <EdgeFade target={{ region: sel.region }} />}
          {kind === 'group' && group != null && <EdgeFade target={{ group }} />}
        </>
      }
    />
  );
}

/** The header for a target with no layer: its name, whether it's dark, and its
 *  edge fade (a setting of the target, not of a layer). The same single row as a
 *  layer's header, so the cards hold still when the first pick creates the layer. */
function EmptyHeader({ lead, name, status, title, children }: { lead: React.ReactNode; name: string; status: string; title?: string; children: React.ReactNode }) {
  return (
    <HeaderBar
      lead={lead}
      name={
        <div className="min-w-0 truncate text-[12px]" title={title ?? status}>
          <span className="font-semibold">{name}</span> <span className="text-[10px] text-fg3">{status}</span>
        </div>
      }
      summary="edge fade"
      details={children}
    />
  );
}

/** A selected group with no layer on it. */
export function GroupHeader({ lead, groupId }: { lead: React.ReactNode; groupId: string }) {
  const pack = useStore((s) => s.pack);
  const members = pack?.groups.find((g) => g.id === groupId)?.members ?? [];
  const names = members.map((m) => regionName(pack, m)).join(', ');
  return (
    <EmptyHeader
      lead={lead}
      name={prettify(groupId)}
      status="Dark"
      title={`${names}. Pick an effect to light them as a group.\n⇧-click regions on the map or in the deck to add or remove them. Right-click the group’s row to rename or delete it.`}
    >
      <EdgeFade target={{ group: groupId }} />
    </EmptyHeader>
  );
}

/** A selected region with no layer of its own: dark, or lit only through a
 *  group or an All layer. */
export function RegionHeader({ lead, regionId, litBy }: { lead: React.ReactNode; regionId: string; litBy: string[] }) {
  const pack = useStore((s) => s.pack);
  return (
    <EmptyHeader
      lead={lead}
      name={regionName(pack, regionId)}
      status={litBy.length ? `Lit by ${litBy.join(', ')}` : 'Dark'}
      title={litBy.length ? `Lit by ${litBy.join(', ')}. Pick an effect for its own layer.` : 'Dark. Pick an effect to light this region.'}
    >
      <EdgeFade target={{ region: regionId }} />
    </EmptyHeader>
  );
}
