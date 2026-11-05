// The Design room's inspector for a picked target: one header row on top, the
// grouped effect picker under it (scrolls on its own). What rarely changes (what
// the layer lights, members, edge fade, duplicate, delete) folds away under the
// header's ▸, so the cards get the room. The dials live in the shared dock
// below it (routes/Show.tsx), so they sit where they sit in Live and picking an
// effect never moves the cards under the cursor.
//
// A target with no layer yet shows the same picker: its first card click creates
// the layer. One component either way, so the picker stays mounted across that
// click and keeps its scroll position and search.

import {
  clearSelection,
  deleteLayer,
  duplicateLayer,
  renameLayer,
  setLayerMembers,
  setLayerTarget,
  stackLayerEffect,
  switchLayerEffect,
  type MembersMode,
} from '../state/actions';
import { displayName, useEffectNames } from '../state/effectLibrary';
import { PLAIN_CLIP, imageIsBound, prettify, regionName, type Layer } from '../state/scene';
import { useStore } from '../state/store';
import { Btn, InlineEdit, Seg } from '../ui/primitives';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';
import { EdgeFade } from './EdgeFade';
import { EffectPicker } from './EffectPicker';
import { isGeneratorLayer } from '../state/clips';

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

export function LayerInspector({
  tabs,
  layer,
  empty,
  onCreate,
}: {
  /** The room's side switch, which shares the header row. */
  tabs: React.ReactNode;
  layer: Layer | null;
  /** The header while the target has no layer. */
  empty: React.ReactNode;
  /** The target has no layer: this effect creates it. */
  onCreate: (effect: string) => void;
}) {
  const catalog = useStore((s) => s.catalog);
  useEffectNames();
  const current = layer && typeof layer.effect === 'string' ? layer.effect : null;

  /** Clicking the active card turns the effect off: the layer falls back to
   *  no effect (the built-in `videoClip`), keeping its clip and gain (or dark, with none). */
  function pick(name: string) {
    if (!layer) return onCreate(name);
    const next = name === current ? PLAIN_CLIP : name;
    if (next !== current) useStore.getState().setSelectedLayerId(switchLayerEffect(layer.id, next));
  }

  /** ⇧-click: run the effect over what the layer shows (its effect becomes a stage). */
  function stack(name: string) {
    if (!layer) return onCreate(name);
    useStore.getState().setSelectedLayerId(stackLayerEffect(layer.id, name));
  }

  // An effect with an `image` input samples transparent until a clip is bound,
  // so the layer is silently dark (C5). Say so wherever the panel is scrolled.
  const missingClip =
    !!layer &&
    !!current &&
    !layer.stages?.length &&
    (catalog[current]?.inputs ?? []).some((i) => i.type === 'image' && i.default == null && !imageIsBound(layer.params?.[i.name]));

  return (
    <div className="flex flex-col h-full min-h-0">
      {layer ? <LayerHeader tabs={tabs} layer={layer} /> : empty}

      <div data-drag-scroll className="flex-1 min-h-[96px] overflow-auto px-3 py-2">
        {layer && isGeneratorLayer(layer.id) ? (
          <>
            <div className="mb-2 text-[11px] leading-snug text-fg3">
              <span className="font-semibold text-fg2">{current ? displayName(current) : 'Generator'}</span> is playing from its deck slot. Its dials are below and stay with the slot; click the slot to stop it. Pick an effect to run it through one.
            </div>
            <EffectPicker current={null} onPick={pick} />
          </>
        ) : (
          <>
            {current === PLAIN_CLIP && (
              <div className="mb-2 text-[11px] leading-snug text-fg3">
                <span className="font-semibold text-fg2">No effect:</span> the clip plays as-is. Pick an effect to run it through one; click it again to go back.
              </div>
            )}
            <EffectPicker current={current} onPick={pick} onStack={stack} />
          </>
        )}
        {layer && !current && <div className="mt-1.5 text-[11px] text-fg3">Inline WGSL effect — edit it under Code.</div>}
      </div>

      {missingClip && (
        <div className="shrink-0 px-3 py-2 border-t border-design/40 bg-panel text-[11px] leading-snug text-fg2">
          <span className="font-semibold text-design">{current === PLAIN_CLIP ? 'No clip yet.' : `${displayName(current!)} needs a clip.`}</span> Dark until you click one in the deck. Add clips from Studio with “+ Deck”.
        </div>
      )}
    </div>
  );
}

/** Name and deselect; folded under them, what the layer lights up, Duplicate / Delete. */
function LayerHeader({ tabs, layer }: { tabs: React.ReactNode; layer: Layer }) {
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
