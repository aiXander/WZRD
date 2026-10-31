// Prepare's inspector for one design layer: name + Duplicate / Delete /
// deselect in the header (they used to sit under the dials list, out of
// sight), target ("Lights up"), the grouped effect picker, then the
// author-mode dials.

import { clearSelection, deleteLayer } from '../state/actions';
import { commitSceneMutation, commitSceneMutationNow } from '../state/sceneCommit';
import { groupTarget, prettify, regionName, uniqueId, type Layer } from '../state/scene';
import { useStore, type EffectInput } from '../state/store';
import { Btn, InlineEdit, Seg } from '../ui/primitives';
import { EffectPicker } from './EffectPicker';
import { LayerParams, toHex } from './LayerParams';

/** Scene params for an effect's inputs, keeping values `prev` already has. */
export function defaultsFor(inputs: EffectInput[], prev: Record<string, any> = {}): Record<string, any> {
  const out: Record<string, any> = {};
  for (const i of inputs) {
    if (prev[i.name] !== undefined) out[i.name] = prev[i.name];
    // An `image` input has no default: a clip arrives from the clip grid.
    else if (i.type === 'image') continue;
    else if (i.type === 'color') out[i.name] = toHex(i.default);
    else out[i.name] = Number(i.default) || 0;
  }
  return out;
}

type MembersMode = 'each' | 'merge' | 'random_each' | 'random_static';

export function LayerInspector({ layer, layers }: { layer: Layer; layers: Layer[] }) {
  const pack = useStore((s) => s.pack);
  const catalog = useStore((s) => s.catalog);
  const setSelected = useStore((s) => s.setSelectedLayerId);
  const sel = layer.select ?? {};
  const group: string | null = sel.group ?? null;
  const kind: 'region' | 'group' | 'all' = 'region' in sel ? 'region' : group != null ? 'group' : 'all';
  const groups = pack?.groups.map((g) => g.id) ?? [];
  const ids = pack?.regions.map((r) => r.id) ?? [];

  function update(fn: (b: Layer) => void) {
    commitSceneMutation((s) => {
      const i = (s.layers ?? []).findIndex((b: Layer) => b.id === layer.id);
      if (i >= 0) fn(s.layers[i]);
      return s;
    });
  }

  function setSelect(k: typeof kind, value?: string) {
    const next: any =
      k === 'all' ? { all: true } : k === 'region' ? { region: value ?? ids[0] ?? '' } : { group: value ?? group ?? groups[0] ?? '' };
    // How members light carries over, except onto a single region.
    if (k !== 'region') {
      if (sel.pick) next.pick = sel.pick;
      if (sel.merge) next.merge = true;
    }
    update((b) => {
      b.select = next;
    });
  }

  /** `merge` and `pick` exclude each other (the engine errors on both). */
  function setMembers(mode: MembersMode) {
    update((b) => {
      const { merge: _merge, pick: _pick, ...s } = b.select;
      if (mode === 'merge') s.merge = true;
      else if (mode === 'random_each') s.pick = { mode, rate: { driver: 'clock.bars', n: 4 } };
      else if (mode === 'random_static') s.pick = { mode };
      b.select = s;
    });
  }

  function switchEffect(name: string) {
    commitSceneMutationNow((s) => {
      const b = (s.layers ?? []).find((x: Layer) => x.id === layer.id);
      if (!b) return s;
      b.effect = name;
      b.params = defaultsFor(catalog[name]?.inputs ?? [], b.params ?? {});
      // Drop params the new effect doesn't declare — the engine rejects them.
      const declared = new Set((catalog[name]?.inputs ?? []).map((i) => i.name));
      for (const k of Object.keys(b.params)) if (!declared.has(k)) delete b.params[k];
      return s;
    });
  }

  function rename(next: string) {
    const id = uniqueId(next, new Set(layers.filter((b) => b.id !== layer.id).map((b) => b.id)));
    update((b) => {
      b.id = id;
    });
    setSelected(id);
  }

  function duplicate() {
    const id = uniqueId(layer.id + '_copy', new Set(layers.map((b) => b.id)));
    commitSceneMutation((s) => {
      const i = s.layers.findIndex((b: Layer) => b.id === layer.id);
      s.layers.splice(i + 1, 0, { ...structuredClone(layer), id });
      return s;
    });
    setSelected(id);
  }

  const current = typeof layer.effect === 'string' ? layer.effect : null;
  const members: MembersMode = sel.merge ? 'merge' : sel.pick?.mode ?? 'each';
  // An effect with an `image` input samples transparent until a clip is bound,
  // so the layer is silently dark (C5). Say so wherever the panel is scrolled.
  const missingClip =
    !!current &&
    (catalog[current]?.inputs ?? []).some((i) => i.type === 'image' && !layer.params?.[i.name]?.clip);

  return (
    <div className="flex flex-col">
      <div className="px-3 pt-3 pb-2 flex flex-col gap-2 border-b border-line">
        <div className="flex items-center gap-1.5">
          <InlineEdit value={layer.id} onCommit={rename} className="text-[14px] font-semibold flex-1" />
          <Btn size="xs" onClick={duplicate} title="Duplicate this layer">
            Duplicate
          </Btn>
          <Btn size="xs" tone="danger" onClick={() => deleteLayer(layer.id)} title="Delete layer (Delete / ⌫) — ⌘Z restores it">
            Delete
          </Btn>
          <Btn size="xs" tone="ghost" square onClick={clearSelection} title="Deselect (Esc)">
            ×
          </Btn>
        </div>
        <div className="label">Lights up</div>
        <Seg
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
            className="w-full h-7"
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
        {kind !== 'region' && (
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <span className="text-[11px] text-fg3">Members</span>
            <Seg
              size="xs"
              value={members}
              onChange={setMembers}
              options={[
                { id: 'each', label: 'Each separately', title: 'The effect runs once per member, each with its own box, position and seed' },
                { id: 'merge', label: 'As one', title: 'One surface: a single clip or shader spans all the members' },
                { id: 'random_each', label: 'One / 4 bars', title: 'A different random member every 4 bars' },
                { id: 'random_static', label: 'One', title: 'One random member, fixed' },
              ]}
            />
          </div>
        )}
      </div>

      <div className="px-3 pt-2.5 pb-3 border-b border-line">
        <EffectPicker current={current} onPick={switchEffect} />
        {!current && <div className="mt-1.5 text-[11px] text-fg3">Inline WGSL effect — edit it under Code.</div>}
      </div>

      <div className="min-h-[200px]">
        <LayerParams mode="author" layerId={layer.id} />
      </div>

      {missingClip && (
        <div className="sticky bottom-0 px-3 py-2 border-t border-design/40 bg-panel text-[11px] leading-snug text-fg2">
          <span className="font-semibold text-design">{prettify(current!)} needs a clip.</span> It processes video, so this
          layer stays dark until you click a clip in the deck. Add clips from Studio with “+ Deck”.
        </div>
      )}
    </div>
  );
}

/** Inspector body for a selected group with no layer on it. */
export function GroupInspector({ groupId, onCreate }: { groupId: string; onCreate: (target: string) => void }) {
  const pack = useStore((s) => s.pack);
  const members = pack?.groups.find((g) => g.id === groupId)?.members ?? [];
  return (
    <div className="p-4 flex flex-col gap-3">
      <div className="flex items-center gap-2">
        <div className="text-[13px] font-semibold flex-1 truncate">{prettify(groupId)}</div>
        <Btn size="xs" tone="ghost" square onClick={clearSelection} title="Deselect (Esc)">
          ×
        </Btn>
      </div>
      <div className="text-[12px] text-fg3 leading-snug">
        {members.map((m) => regionName(pack, m)).join(', ')}. No layer lights this group yet.
      </div>
      <Btn tone="design" active onClick={() => onCreate(groupTarget(groupId))}>
        + Light it up
      </Btn>
      <div className="text-[11px] text-fg3 leading-snug">⇧-click regions on the map or in the list to add or remove them. Right-click the group’s row to rename or delete it.</div>
    </div>
  );
}

/** Inspector body for a selected region nothing lights. */
export function DarkRegionInspector({ regionId, onCreate }: { regionId: string; onCreate: (id: string) => void }) {
  const pack = useStore((s) => s.pack);
  return (
    <div className="p-4 flex flex-col gap-3">
      <div className="flex items-center gap-2">
        <div className="text-[13px] font-semibold flex-1 truncate">{regionName(pack, regionId)}</div>
        <Btn size="xs" tone="ghost" square onClick={clearSelection} title="Deselect (Esc)">
          ×
        </Btn>
      </div>
      <div className="text-[12px] text-fg3 leading-snug">This region is dark — no layer lights it.</div>
      <Btn tone="design" active onClick={() => onCreate(regionId)}>
        + Light it up
      </Btn>
    </div>
  );
}
