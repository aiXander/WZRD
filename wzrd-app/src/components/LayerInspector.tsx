// The side panel's header for a picked target with no layer yet: one row with the aim's
// leg badge, the target's name and status, a ▸ that folds out its edge fade, and ×
// (deselect). A layer gets no header: its name lives in its deck row
// (`LayerRowHeader.tsx`, with duplicate / delete on right-click) and its edge fade in
// the FX stack's Source dials (`FxStack.tsx::SourceDials`).

import { clearSelection } from '../state/actions';
import { prettify, regionName } from '../state/scene';
import { useStore } from '../state/store';
import { Btn } from '../ui/primitives';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';
import { EdgeFade } from './EdgeFade';

const DETAILS_KEY = 'wzrd.inspector.details'; // the storage key keeps the panel's old name

/** The side panel's one header row, with `details` folded under it (no ▸ when there
 *  are none). The fold is one per-machine setting, so it stays put from target to target. */
function HeaderBar({
  lead,
  name,
  summary,
  details,
}: {
  lead: React.ReactNode;
  name: React.ReactNode;
  /** What the folded details hold, for the fold button's tooltip. */
  summary: string;
  details: React.ReactNode | null;
}) {
  const [fold, setFold] = useStoredChoice(DETAILS_KEY, '0', oneOf('0', '1'));
  const open = fold === '1' && details != null;
  const toggle = () => setFold(open ? '0' : '1');
  return (
    <div className={'shrink-0 border-b border-line ' + (open ? 'pb-2' : '')}>
      <div className="h-8 pl-3 pr-2 flex items-center gap-2">
        <div className="shrink-0">{lead}</div>
        <div className="flex-1 min-w-0 flex items-center">{name}</div>
        {details != null && (
          <Btn size="xs" tone="ghost" square active={open} onClick={toggle} className="!text-[13px]" title={(open ? 'Fold: ' : 'Show: ') + summary}>
            {open ? '▾' : '▸'}
          </Btn>
        )}
        <Btn size="xs" tone="ghost" square onClick={clearSelection} title="Deselect (Esc)">
          ×
        </Btn>
      </div>
      {open && <div className="px-3 flex flex-col gap-1.5">{details}</div>}
    </div>
  );
}

/** The header for a target with no layer: its name, whether it's dark, and its
 *  edge fade (a setting of the target, not of a layer). */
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
