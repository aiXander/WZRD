// The inspector's headers for a picked target: one row with the side switch and the
// name; what rarely changes (what the layer lights, members, edge fade, duplicate,
// delete) folds away under its ▸. The body under a layer's header is the FX stack
// (`FxStack.tsx`), under a dark target's the same stack's "+ Add effect".

import {
  clearSelection,
  deleteLayer,
  duplicateLayer,
  renameLayer,
  setLayerMembers,
  setLayerTarget,
  type MembersMode,
} from '../state/actions';
import { prettify, regionName, type Layer } from '../state/scene';
import { useStore } from '../state/store';
import { Btn, InlineEdit, Seg } from '../ui/primitives';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';
import { EdgeFade } from './EdgeFade';

const DETAILS_KEY = 'wzrd.inspector.details';

/** The inspector's one header row, with `details` folded under it. The fold is one
 *  per-machine setting, so it stays put from target to target. */
function HeaderBar({
  tabs,
  name,
  summary,
  details,
}: {
  tabs: React.ReactNode;
  name: React.ReactNode;
  /** What the folded details hold, for the fold button's tooltip. */
  summary: string;
  details: React.ReactNode;
}) {
  const [fold, setFold] = useStoredChoice(DETAILS_KEY, '0', oneOf('0', '1'));
  const open = fold === '1';
  const toggle = () => setFold(open ? '0' : '1');
  return (
    <div className={'shrink-0 border-b border-line ' + (open ? 'pb-2' : '')}>
      <div className="h-8 pl-3 pr-2 flex items-center gap-2">
        <div className="shrink-0">{tabs}</div>
        <div className="flex-1 min-w-0 flex items-center">{name}</div>
        <Btn size="xs" tone="ghost" square active={open} onClick={toggle} className="!text-[13px]" title={(open ? 'Fold: ' : 'Show: ') + summary}>
          {open ? '▾' : '▸'}
        </Btn>
        <Btn size="xs" tone="ghost" square onClick={clearSelection} title="Deselect (Esc)">
          ×
        </Btn>
      </div>
      {open && <div className="px-3 flex flex-col gap-1.5">{details}</div>}
    </div>
  );
}

/** Name and deselect; folded under them, what the layer lights up, Duplicate / Delete. */
export function LayerHeader({ tabs, layer }: { tabs: React.ReactNode; layer: Layer }) {
  const pack = useStore((s) => s.pack);
  const sel = layer.select ?? {};
  const group: string | null = sel.group ?? null;
  const kind: 'region' | 'group' | 'all' = 'region' in sel ? 'region' : group != null ? 'group' : 'all';
  const groups = pack?.groups.map((g) => g.id) ?? [];
  const ids = pack?.regions.map((r) => r.id) ?? [];
  const setSelect = (k: typeof kind, value?: string) => setLayerTarget(layer.id, k, value);

  const members: MembersMode = sel.merge ? 'merge' : sel.pick?.mode ?? 'each';

  const lights = kind === 'all' ? 'all regions' : kind === 'region' ? regionName(pack, sel.region) : prettify(group ?? '');

  return (
    <HeaderBar
      tabs={tabs}
      name={<InlineEdit value={layer.id} onCommit={(name) => renameLayer(layer.id, name)} className="text-[12px] font-semibold flex-1 min-w-0" />}
      summary={`what this layer lights (${lights}), edge fade, duplicate, delete`}
      details={
        <>
      <div className="flex items-center gap-1.5 min-w-0" title="What this layer lights up">
      <Seg
        size="xs"
        value={kind}
        onChange={(k) => setSelect(k)}
        options={[
          { id: 'region', label: 'Region' },
          // An empty selector name is an engine error, so nothing to pick = can't pick.
          { id: 'group', label: 'Group', disabled: !groups.length, title: groups.length ? undefined : 'This show has no groups — ⇧-click regions to make one' },
          { id: 'all', label: 'All' },
        ]}
      />
      {kind !== 'all' && (
        <select
          value={(kind === 'region' ? sel.region : group) ?? ''}
          onChange={(e) => setSelect(kind, e.target.value)}
          className="flex-1 min-w-0 h-6 text-[11px]"
        >
          {kind === 'region' &&
            ids.map((id) => (
              <option key={id} value={id}>
                {regionName(pack, id)}
              </option>
            ))}
          {kind === 'group' &&
            groups.map((g) => (
              <option key={g} value={g}>
                {prettify(g)}
              </option>
            ))}
        </select>
      )}
      </div>
      {kind !== 'region' && (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span className="text-[11px] text-fg3">Members</span>
          <Seg
            size="xs"
            value={members}
            onChange={(mode) => setLayerMembers(layer.id, mode)}
            options={[
              { id: 'each', label: 'Each separately', title: 'The effect runs once per member, each with its own box, position and seed' },
              { id: 'merge', label: 'As one', title: 'One surface: a single clip or shader spans all the members' },
              { id: 'random_each', label: 'One / 4 bars', title: 'A different random member every 4 bars' },
              { id: 'random_static', label: 'One', title: 'One random member, fixed' },
            ]}
          />
        </div>
      )}
      {kind === 'region' && typeof sel.region === 'string' && <EdgeFade target={{ region: sel.region }} />}
      {kind === 'group' && group != null && <EdgeFade target={{ group }} />}
      <div className="flex items-center justify-end gap-1.5">
        <Btn size="xs" onClick={() => duplicateLayer(layer.id)} title="Duplicate this layer">
          Duplicate
        </Btn>
        <Btn size="xs" tone="danger" onClick={() => deleteLayer(layer.id)} title="Delete layer (Delete / ⌫) — ⌘Z restores it">
          Delete
        </Btn>
      </div>
        </>
      }
    />
  );
}

/** The header for a target with no layer: its name, whether it's dark, and its
 *  edge fade (a setting of the target, not of a layer). The same single row as a
 *  layer's header, so the cards hold still when the first pick creates the layer. */
function EmptyHeader({ tabs, name, status, title, children }: { tabs: React.ReactNode; name: string; status: string; title?: string; children: React.ReactNode }) {
  return (
    <HeaderBar
      tabs={tabs}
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
export function GroupHeader({ tabs, groupId }: { tabs: React.ReactNode; groupId: string }) {
  const pack = useStore((s) => s.pack);
  const members = pack?.groups.find((g) => g.id === groupId)?.members ?? [];
  const names = members.map((m) => regionName(pack, m)).join(', ');
  return (
    <EmptyHeader
      tabs={tabs}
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
export function RegionHeader({ tabs, regionId, litBy }: { tabs: React.ReactNode; regionId: string; litBy: string[] }) {
  const pack = useStore((s) => s.pack);
  return (
    <EmptyHeader
      tabs={tabs}
      name={regionName(pack, regionId)}
      status={litBy.length ? `Lit by ${litBy.join(', ')}` : 'Dark'}
      title={litBy.length ? `Lit by ${litBy.join(', ')}. Pick an effect for its own layer.` : 'Dark. Pick an effect to light this region.'}
    >
      <EdgeFade target={{ region: regionId }} />
    </EmptyHeader>
  );
}
