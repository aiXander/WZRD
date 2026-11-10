// The side panel's headers for a picked target: one row with the aim's leg badge, the
// name, a ⋮ menu (duplicate, delete) and a ▸ that folds out the target's edge fade. A
// layer's name, what it lights and how live in its deck row header
// (`LayerRowHeader.tsx`: double-click the name, the "lights" chip): this header only
// shows the name, the same words as the row. The body under a layer's header is the FX
// stack (`FxStack.tsx`), under a dark target's the same stack's "+ Add effect".

import { useState } from 'react';
import { clearSelection, deleteLayer, duplicateLayer } from '../state/actions';
import { useLayerName } from '../state/decks';
import { prettify, regionName, type Layer } from '../state/scene';
import { useStore } from '../state/store';
import { Popover } from '../ui/Popover';
import { Btn } from '../ui/primitives';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';
import { EdgeFade } from './EdgeFade';

const DETAILS_KEY = 'wzrd.inspector.details'; // the storage key keeps the panel's old name

type MenuItem = { label: string; title?: string; danger?: boolean; onClick: () => void };

/** The side panel's one header row, with `details` folded under it (no ▸ when there
 *  are none). The fold is one per-machine setting, so it stays put from target to target. */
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
  details: React.ReactNode | null;
  menu?: MenuItem[];
}) {
  const [fold, setFold] = useStoredChoice(DETAILS_KEY, '0', oneOf('0', '1'));
  const [menuAt, setMenuAt] = useState<HTMLElement | null>(null);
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

/** The layer's name (the row's words, `decks.ts::layerName`), ⋮ (duplicate / delete)
 *  and deselect; folded under them, the edge fade of the region or group it lights. */
export function LayerHeader({ lead, layer }: { lead: React.ReactNode; layer: Layer }) {
  const name = useLayerName(layer.id);
  const sel = layer.select ?? {};
  const fade = typeof sel.region === 'string' ? { region: sel.region } : typeof sel.group === 'string' ? { group: sel.group } : null;

  return (
    <HeaderBar
      lead={lead}
      name={
        <span className="truncate text-[12px] font-semibold" title={`${name}: rename it and change what it lights in its deck row (double-click the name, the “lights” chip)`}>
          {name}
        </span>
      }
      summary="edge fade"
      menu={[
        { label: 'Duplicate', title: 'Duplicate this layer', onClick: () => duplicateLayer(layer.id) },
        { label: 'Delete', title: 'Delete layer (Delete / ⌫) — ⌘Z restores it', danger: true, onClick: () => void deleteLayer(layer.id) },
      ]}
      details={fade && <EdgeFade target={fade} />}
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
