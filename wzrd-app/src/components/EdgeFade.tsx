// A region or group's edge fade: a setting of the surface, on the target itself
// rather than one of its layers (state/actions.ts::setEdgeFade).

import { setEdgeFade } from '../state/actions';
import { useStore } from '../state/store';
import { Fader } from '../ui/Fader';

/** Past this, a shape is mostly gradient. The same scale as the output's edge fade. */
export const EDGE_FADE_MAX = 0.25;
export const fmtEdgeFade = (v: number) => `${(v * 100).toFixed(1)} %`;

export function EdgeFade({ target }: { target: { region: string } | { group: string } }) {
  const pack = useStore((s) => s.pack);
  if (!pack) return null;
  const isGroup = 'group' in target;
  const owner = isGroup ? pack.groups.find((g) => g.id === target.group) : pack.regions.find((r) => r.id === target.region);
  if (!owner) return null;
  return (
    <Fader
      label="Edge fade"
      value={Math.min(owner.edge_fade ?? 0, EDGE_FADE_MAX)}
      min={0}
      max={EDGE_FADE_MAX}
      step={0.001}
      defaultValue={0}
      size="sm"
      color="rgb(var(--design))"
      format={(v) => (v > 0 ? fmtEdgeFade(v) : isGroup ? 'members’ own' : 'off')}
      onChange={(v) => setEdgeFade(target, v)}
      title={
        (isGroup
          ? 'Fades the outline of the whole group, not the seams between its members. Off: each member uses its own fade.'
          : 'Fades this region’s edges inward. A share of the canvas size, so it holds at any resolution.') +
        '\nSaved with the show. Reaches the wall straight away, on DESIGN and LIVE alike.'
      }
    />
  );
}
