// Mixer pieces the deck's row headers (`LayerRowHeader.tsx`), the feed pieces and the
// dials share: a layer's silhouette, a group's, and the feed pieces' M key. (The
// file holds no mixer any more: the old Layers tab merged into the deck's rows.)

import type { PackInfo } from '../api/ipc';
import { getMask, useMaskVersion } from '../state/masks';
import { hueForIndex, regionsOf, type Layer } from '../state/scene';

/** The layer's silhouette, each region in its own colour (as on the deck's row headers). */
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
