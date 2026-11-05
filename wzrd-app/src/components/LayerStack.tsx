// The layer stack — one row per layer, in the Clips tab's row order (light adds
// up, so the order is only for finding things): where it lights, how, what runs
// there, and a mixer strip (mute, solo, opacity fader with the slim wall fader
// under it) that moves the leg your hands are on. A group with two layers shows two rows with its name, which is
// the honest count. Selecting a row aims the parameter panel at it (spec:
// "selecting a layer aims everything else").
//
// A layer showing a feed (`image: { feed }`, pictures another program sends) is
// named by its feed, outlined in the feed colour and pinned to the top: it's the
// one row an operator hunts for while something else drives the wall.
//
// Rows come from the room's leg: in Live you see (and ride) what's on the wall;
// in Design you see the draft, with NEW / EDITED tags against what's live.
//
// Each row has a delete × in its title line (on the selected row, on hover
// otherwise) — away from M/S and the fader so a mid-set grab can't hit it.
// Deleting is structural, so it's a Design act: there it deletes (⌘Z restores),
// in Live the × takes you to the Design room instead — the wall keeps the layer
// until TAKE either way.

import { useMemo } from 'react';
import type { PackInfo } from '../api/ipc';
import { effectLabel, useEffectNames } from '../state/effectLibrary';
import { clearLayerMemory, clearSelection, controlLeg, deleteLayerOnHands, MIX, setOpacity, setWall, toggleMute, toggleSolo } from '../state/actions';
import { getMask, useMaskVersion } from '../state/masks';
import {
  layerHue,
  canonical,
  hueForIndex,
  isDriver,
  layerClipName,
  layerFeed,
  layerHow,
  layerIsDark,
  layersInRowOrder,
  layerTitle,
  parseScene,
  regionsOf,
  type Layer,
} from '../state/scene';
import { useControlLeg, useStore } from '../state/store';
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

function useLegScene() {
  const leg = useControlLeg();
  const design = useStore((s) => s.sceneJson);
  const live = useStore((s) => s.liveSceneJson);
  return useMemo(
    () => ({ leg, scene: parseScene(leg === 'live' ? live || design : design), live: parseScene(live) }),
    [leg, design, live]
  );
}

/** "crowd" → "Crowd feed". */
const feedTitle = (feed: string) => `${feed.charAt(0).toUpperCase()}${feed.slice(1)} feed`;

export function LayerStack() {
  useEffectNames();
  const pack = useStore((s) => s.pack);
  const { leg, scene, live } = useLegScene();
  const selected = useStore((s) => s.selectedLayerId);
  const setSelected = useStore((s) => s.setSelectedLayerId);
  const table = useStore((s) => s.overrides[leg]);
  const catalog = useStore((s) => s.catalog);
  const layers = scene?.layers ?? [];
  const ordered = useMemo(() => {
    const rows = layersInRowOrder(layers, pack);
    return [...rows.filter((b) => layerFeed(b) != null), ...rows.filter((b) => layerFeed(b) == null)];
  }, [layers, pack]);

  // Design's NEW / EDITED tags against the wall. Per scene, not per render: a fader
  // drag re-renders the stack on every pin, and this canonicalises every layer.
  const tags = useMemo(() => {
    const out = new Map<string, 'NEW' | 'EDITED'>();
    if (leg !== 'design' || !live) return out;
    const liveById = new Map((live.layers ?? []).map((b) => [b.id, canonical(JSON.stringify(b))]));
    for (const b of layers) {
      const l = liveById.get(b.id);
      if (!l) out.set(b.id, 'NEW');
      else if (l !== canonical(JSON.stringify(b))) out.set(b.id, 'EDITED');
    }
    return out;
  }, [leg, live, layers]);
  const anySolo = layers.some((b) => (table[b.id]?.[MIX.solo] ?? 0) > 0.5);

  if (!scene) return <div className="p-3 text-[11px] text-fg3">scene.json doesn’t parse — fix it in Design › Code.</div>;
  if (!layers.length)
    return <div className="p-4 text-[12px] text-fg3">No layers yet. Build one in <b className="text-fg2">Design</b> (⌘1): pick a region, pick an effect.</div>;

  return (
    <div className="flex flex-col p-1.5 gap-1">
      {ordered.map((b) => {
        const row = table[b.id] ?? {};
        const opacity = row[MIX.opacity] ?? 1;
        const wall = row[MIX.wall] ?? 0;
        const mute = (row[MIX.mute] ?? 0) > 0.5;
        const solo = (row[MIX.solo] ?? 0) > 0.5;
        const silenced = mute || (anySolo && !solo);
        const hue = layerHue(b, pack, layers.indexOf(b));
        const how = layerHow(b);
        const clip = layerClipName(b);
        const sel = b.id === selected;
        const feed = layerFeed(b);
        const modded = Object.values(b.params ?? {}).some(isDriver);
        const memory = typeof b.effect === 'string' && catalog[b.effect]?.memory === true;
        const tag = tags.get(b.id) ?? null;
        return (
          <div
            key={b.id}
            onClick={() => {
              clearSelection();
              setSelected(b.id);
            }}
            className={
              'group grid grid-cols-[auto_minmax(0,1fr)_auto_minmax(90px,38%)] items-center gap-2 h-11 pl-1.5 pr-2 rounded-md border transition-colors ' +
              (feed != null
                ? 'border-2 border-feed shadow-[0_0_14px_-4px_rgb(var(--feed)/0.8)] ' + (sel ? 'bg-feed/15' : 'bg-feed/5 hover:bg-feed/10')
                : sel
                  ? 'bg-raised border-deck/60'
                  : 'bg-panel2/60 border-transparent hover:bg-panel2 hover:border-line')
            }
          >
            <RegionGlyph layer={b} pack={pack} dim={silenced} />
            <div className={'min-w-0 ' + (silenced ? 'opacity-40' : '')}>
              <div className="flex items-center gap-1.5">
                {feed != null && (
                  <span
                    className="text-[8px] font-bold tracking-wider px-1 rounded-sm bg-feed text-black"
                    title="This layer shows a feed: pictures another program sends, changing on their own"
                  >
                    FEED
                  </span>
                )}
                <span className={'text-[12px] font-medium truncate ' + (feed != null ? 'text-feed' : 'text-fg')}>
                  {feed != null ? feedTitle(feed) : layerTitle(b, pack)}
                </span>
                {modded && <span className="text-[9px] font-semibold text-mod" title="audio / clock modulated">∿</span>}
                {tag && (
                  <span
                    className={
                      'text-[8px] font-bold tracking-wider px-1 rounded-sm ' +
                      (tag === 'NEW' ? 'bg-design/20 text-design' : 'bg-amber/20 text-amber')
                    }
                    title={tag === 'NEW' ? 'Only in the draft — TAKE to send it to the wall' : 'Differs from what the wall shows'}
                  >
                    {tag}
                  </span>
                )}
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    deleteLayerOnHands(b.id);
                  }}
                  title={
                    leg === 'live'
                      ? 'Layers are deleted in Design — click to go there'
                      : 'Delete from the draft (Delete / ⌫) — ⌘Z restores it; the wall keeps it until TAKE'
                  }
                  aria-label={`Delete ${layerTitle(b, pack)} ${effectLabel(b.effect)}`}
                  className={
                    'ml-auto w-5 h-5 shrink-0 rounded flex items-center justify-center text-[13px] leading-none focus:opacity-100 ' +
                    (leg === 'live' ? 'text-fg4 hover:text-design hover:bg-design/10 ' : 'text-fg3 hover:text-bad hover:bg-bad/15 ') +
                    (sel ? 'opacity-100' : 'opacity-0 group-hover:opacity-100')
                  }
                >
                  ×
                </button>
              </div>
              <div className="text-[10px] text-fg3 truncate">
                {how && `${how} · `}
                {feed != null ? (
                  <>
                    on {layerTitle(b, pack)}
                    {b.effect !== 'videoClip' && ` · ${effectLabel(b.effect)}`}
                  </>
                ) : (
                  <>
                    {effectLabel(b.effect)}
                    {clip && ` · ${clip}`}
                  </>
                )}
                {layerIsDark(b, catalog) && (
                  <span className="text-amber" title="This effect changes a clip and has none, so it shows nothing. Click a clip on its row in the Clips tab.">
                    {' '}· no clip, dark
                  </span>
                )}
              </div>
            </div>
            <div className="flex gap-1" onClick={(e) => e.stopPropagation()}>
              {/* Left of M/S so those stay in line with the rows that have no memory. */}
              {memory && (
                <button
                  title="Clear memory: the layer regrows from empty"
                  aria-label={`Clear memory of ${layerTitle(b, pack)}`}
                  onClick={() => {
                    if (controlLeg() === leg) clearLayerMemory(b.id);
                  }}
                  className="w-6 h-6 rounded text-[12px] leading-none border border-line2 text-fg3 hover:text-fg hover:border-fg4 active:bg-fg4/30"
                >
                  ↺
                </button>
              )}
              <MuteButton on={mute} title="Mute (M)" onClick={() => toggleMute(b.id)} />
              <button
                title="Solo (S) — ⇧-click to add to the solo set"
                onClick={(e) => toggleSolo(b.id, !e.shiftKey)}
                className={
                  'w-6 h-6 rounded text-[10px] font-bold border ' +
                  (solo ? 'bg-amber border-amber text-black' : 'border-line2 text-fg3 hover:text-fg hover:border-fg4')
                }
              >
                S
              </button>
            </div>
            <div className="flex flex-col gap-0.5" onClick={(e) => e.stopPropagation()}>
              <Fader
                value={opacity}
                min={0}
                max={1}
                defaultValue={1}
                onChange={(v) => {
                  if (controlLeg() !== leg) return;
                  setOpacity(b.id, v);
                }}
                format={(v) => `${Math.round(v * 100)}`}
                color={`hsl(${hue} 85% 62%)`}
                size="sm"
                title="Layer opacity — double-click: 100%"
              />
              <WallFader
                value={wall}
                title={WALL_TITLE}
                onChange={(v) => {
                  if (controlLeg() !== leg) return;
                  setWall(b.id, v);
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
