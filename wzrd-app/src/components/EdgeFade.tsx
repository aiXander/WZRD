// A region or group's edge fade: a setting of the surface, on the target itself
// rather than one of its layers (state/actions.ts::setEdgeFade).

import { setEdgeFade } from '../state/actions';
import { useStore } from '../state/store';
import { Fader } from '../ui/Fader';

export function EdgeFade({ target }: { target: { region: string } | { group: string } }) {
  const pack = useStore((s) => s.pack);
  if (!pack) return null;
  const isGroup = 'group' in target;
  const owner = isGroup ? pack.groups.find((g) => g.id === target.group) : pack.regions.find((r) => r.id === target.region);
  if (!owner) return null;
  // A third of the short side: past that, the whole shape is one long gradient.
  const max = Math.round(Math.min(pack.width, pack.height) / 3);
  return (
    <Fader
      label="Edge fade"
      value={Math.min(owner.feather ?? 0, max)}
      min={0}
      max={max}
      step={1}
      defaultValue={0}
      size="sm"
      color="rgb(var(--design))"
      format={(v) => (v >= 1 ? `${Math.round(v)} px` : isGroup ? 'members’ own' : 'off')}
      onChange={(v) => setEdgeFade(target, Math.round(v))}
      title={
        (isGroup
          ? 'Fades the outline of the whole group, not the seams between its members. Off: each member uses its own fade.'
          : 'Fades this region’s edges inward, in surface pixels.') +
        '\nSaved with the show. Reaches the wall straight away, on DESIGN and LIVE alike.'
      }
    />
  );
}
