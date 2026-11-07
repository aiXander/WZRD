// Mixer pieces the deck's row headers (`LayerRowHeader.tsx`), the feed pieces and the
// dials share: a layer's silhouette, a group's, the M key and the `@wall` fader. (The
// separate Layers tab they came from merged into the deck's rows, show-room D4.)

import type { PackInfo } from '../api/ipc';
import { getMask, useMaskVersion } from '../state/masks';
import { hueForIndex, regionsOf, type Layer } from '../state/scene';
import { Fader } from '../ui/Fader';

/** The layer's silhouette, each region in its own colour (as on the Clips rows). */
export function RegionGlyph({
  layer,
  pack,
  size = 34,
  dim,
}: {
  layer: Layer;
  pack: PackInfo | null;
  size?: number;
  dim?: boolean;
}) {
  useMaskVersion();
  const regs = regionsOf(layer, pack).slice(0, 6);
  const aspect = pack ? pack.width / pack.height : 4 / 3;
  return (
    <div
      className="relative shrink-0 rounded-[4px] bg-black border border-line overflow-hidden"
      style={{ width: size * aspect, height: size }}
    >
      {regs.map((r) => {
        const m = getMask(r.id);
        if (!m) return null;
        return (
          <div
            key={r.id}
            className="absolute inset-0"
            style={{
              background: `hsl(${hueForIndex(pack!.regions.indexOf(r))} 85% 62%)`,
              opacity: dim ? 0.3 : 0.95,
              WebkitMaskImage: `url(${m.thumb})`,
              maskImage: `url(${m.thumb})`,
              WebkitMaskSize: '100% 100%',
              maskSize: '100% 100%',
            }}
          />
        );
      })}
    </div>
  );
}

/** A group's small silhouette: its members' masks stacked, each in its own colour. */
export function GroupChip({ members, pack, className = 'w-4 h-3' }: { members: string[]; pack: PackInfo | null; className?: string }) {
  useMaskVersion();
  return (
    <span className={'relative shrink-0 ' + className}>
      {members.slice(0, 8).map((id) => {
        const m = getMask(id);
        const i = pack?.regions.findIndex((r) => r.id === id) ?? -1;
        return (
          m &&
          i >= 0 && (
            <span
              key={id}
              className="absolute inset-0"
              style={{
                background: `hsl(${hueForIndex(i)} 85% 62%)`,
                WebkitMaskImage: `url(${m.thumb})`,
                WebkitMaskSize: '100% 100%',
              }}
            />
          )
        );
      })}
    </span>
  );
}

export function MuteButton({ on, title, onClick }: { on: boolean; title: string; onClick: () => void }) {
  return (
    <button
      title={title}
      onClick={onClick}
      className={
        'w-6 h-6 rounded text-[10px] font-bold border ' +
        (on ? 'bg-bad/80 border-bad text-white' : 'border-line2 text-fg3 hover:text-fg hover:border-fg4')
      }
    >
      M
    </button>
  );
}

/** The `@wall` fader: 0 = light everywhere (off), 1 = light only where the wall
 *  returns it. Stone-coloured, not the layer's hue — it's about the wall, not the
 *  layer — and dimmed while off so it doesn't compete with opacity. */
export function WallFader({ value, title, onChange }: { value: number; title: string; onChange: (v: number) => void }) {
  return (
    <Fader
      value={value}
      min={0}
      max={1}
      defaultValue={0}
      onChange={onChange}
      label="wall"
      format={(v) => `${Math.round(v * 100)}%`}
      color="hsl(36 16% 70%)"
      size="xs"
      className={value > 0.001 ? '' : 'opacity-60 hover:opacity-100'}
      title={title}
    />
  );
}

export const WALL_TITLE =
  'Wall only — 0: light everywhere, 100: only where the wall returns light (no sky, glass, dark slate). Double-click: off';
