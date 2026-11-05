// The Regions step's per-region card (shape swatch, area, id, label, ✕) and
// its fixes: Merge into ▾, Fill holes (a previewed popover), Split, + Pieces.
// Plus the region colours and the swatch + menu row the map's piece menu
// (RegionMap.tsx) shares, so a region looks the same in every list.

import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react';
import { runTool, type ExtractedRegion, type FillPreview, type FillSettings } from '../../api/project';
import { Popover } from '../../ui/Popover';
import { Btn } from '../../ui/primitives';
import { Img, Slider } from './common';

/** A region's colour when the extraction gave it none. */
const FALLBACK = ['#ff4a52', '#3cc8ff', '#3ee08f', '#ffb02e', '#b48cff', '#ff7ad9', '#7af0ff', '#d4ff4a'];
// A new region's colour: the one of these furthest from every colour in use.
const NEW_COLORS = [...FALLBACK, '#ff8a3c', '#4a7dff', '#a8ff7a', '#ff4ab4', '#ffe14a', '#4affc8', '#c84aff', '#8cf0a0'];

export const regionColors = (regions: ExtractedRegion[]) => regions.map((r, i) => r.color ?? FALLBACK[i % FALLBACK.length]);

export const hexRgb = (h: string): [number, number, number] => {
  const x = h.replace('#', '');
  return [parseInt(x.slice(0, 2), 16), parseInt(x.slice(2, 4), 16), parseInt(x.slice(4, 6), 16)];
};

export function freshColor(used: string[]): string {
  const usedRgb = used.filter((c) => /^#[0-9a-f]{6}$/i.test(c)).map(hexRgb);
  let best = NEW_COLORS[0];
  let bestD = -1;
  for (const c of NEW_COLORS) {
    const [r, g, b] = hexRgb(c);
    const d = Math.min(Infinity, ...usedRgb.map(([r2, g2, b2]) => (r - r2) ** 2 + (g - g2) ** 2 + (b - b2) ** 2));
    if (d > bestD) {
      bestD = d;
      best = c;
    }
  }
  return best;
}

export function Swatch({ color }: { color: string }) {
  return <span className="w-3 h-3 rounded-sm border border-line2 shrink-0 inline-block" style={{ background: color }} />;
}

/** One region in a "move / merge into" menu: its colour, id and label. */
export function RegionChoice({
  color,
  id,
  label,
  onClick,
  onHover,
}: {
  color: string;
  id: string;
  label?: string;
  onClick: () => void;
  onHover: (on: boolean) => void;
}) {
  return (
    <button
      onMouseEnter={() => onHover(true)}
      onMouseLeave={() => onHover(false)}
      onClick={onClick}
      className="flex items-center gap-2 px-1.5 py-1 rounded text-left text-[11px] hover:bg-panel2"
    >
      <Swatch color={color} />
      <span className="font-mono truncate">{id}</span>
      {label && <span className="text-fg3 truncate">{label}</span>}
    </button>
  );
}

type RegionCardProps = {
  index: number;
  regions: ExtractedRegion[];
  colors: string[];
  ids: string[];
  labels: string[];
  /** Why this card's id is refused, or null. */
  idProblem: string | null;
  hovered: boolean;
  picking: boolean;
  disabled: boolean;
  project: string;
  regionsDir: string;
  surface: string | null;
  /** The hovered region (singled out on the map): the parent's state setter. */
  onHover: Dispatch<SetStateAction<number | null>>;
  onId: (id: string) => void;
  onLabel: (label: string) => void;
  onRemove: () => void;
  onMerge: (target: number) => void;
  onFill: (settings: FillSettings) => void;
  onSplit: () => void;
  onPick: () => void;
};

export function RegionCard(p: RegionCardProps) {
  const { index: i, regions, colors, ids, labels, idProblem, disabled } = p;
  const r = regions[i];
  const color = colors[i];
  return (
    <div
      onMouseEnter={() => p.onHover(i)}
      onMouseLeave={() => p.onHover((h) => (h === i ? null : h))}
      className={'flex flex-col gap-1.5 p-2 rounded-md border bg-panel2/50 ' + (p.hovered ? 'border-line2' : 'border-line')}
      style={p.picking ? { borderColor: color, boxShadow: `0 0 0 1px ${color}` } : undefined}
    >
      <div className="flex gap-2">
        {/* The region's shape in its colour: colour fill × the (white-on-black) crop mask. */}
        <div
          className="relative w-[72px] h-[72px] shrink-0 rounded overflow-hidden border border-line isolate"
          style={{ background: color }}
          title={r.region_surface_image ?? r.region_mask}
        >
          <Img path={r.region_crop_mask ?? r.region_mask} className="w-full h-full object-contain bg-black mix-blend-multiply" />
        </div>
        <div className="flex flex-col gap-1 min-w-0 flex-1">
          <div className="flex items-center gap-1.5">
            <Swatch color={color} />
            <span className="num text-[10px] text-fg3">{r.area_fraction != null ? `${(r.area_fraction * 100).toFixed(1)} %` : ''}</span>
            <div className="flex-1" />
            <Btn
              size="xs"
              square
              tone="ghost"
              disabled={disabled || regions.length < 2}
              onClick={p.onRemove}
              title="Remove this region (that part of the surface stays dark)"
            >
              ✕
            </Btn>
          </div>
          <input
            value={ids[i] ?? ''}
            spellCheck={false}
            onChange={(e) => p.onId(e.target.value.toLowerCase().replace(/\s+/g, '_'))}
            title={idProblem ?? 'Region id'}
            aria-label="Region id"
            className={'h-6 px-1.5 rounded bg-bg border text-[11px] font-mono outline-none ' + (idProblem ? 'border-bad' : 'border-line focus:border-line2')}
          />
          <input
            value={labels[i] ?? ''}
            placeholder="label (optional)"
            aria-label="Region label"
            onChange={(e) => p.onLabel(e.target.value)}
            className="h-6 px-1.5 rounded bg-bg border border-line text-[11px] outline-none focus:border-line2"
          />
          {idProblem && <span className="text-[9px] text-bad">{idProblem}</span>}
        </div>
      </div>
      <RegionActions {...p} />
    </div>
  );
}

/** A region card's fixes. "Merge into" lists the other regions; hovering one
 *  singles it out on the overview, so you can see where this one is going. */
function RegionActions({ index, regions, colors, ids, labels, disabled, onHover, onMerge, project, regionsDir, surface, onFill, onSplit, picking, onPick }: RegionCardProps) {
  const [menu, setMenu] = useState(false);
  const [fillOpen, setFillOpen] = useState(false);
  const anchor = useRef<HTMLSpanElement | null>(null);
  const fillAnchor = useRef<HTMLSpanElement | null>(null);
  return (
    <div className="flex flex-wrap items-center gap-1">
      <span ref={anchor} className="inline-flex">
        <Btn size="xs" disabled={disabled || regions.length < 2} onClick={() => setMenu((m) => !m)} title="Add this region to another one: this card goes, that region grows">
          Merge into ▾
        </Btn>
      </span>
      <span ref={fillAnchor} className="inline-flex">
        <Btn size="xs" disabled={disabled} onClick={() => setFillOpen((o) => !o)} title="Fill the gaps this region surrounds, with a preview first. Never takes pixels from another region">
          Fill holes
        </Btn>
      </span>
      <Btn size="xs" disabled={disabled} onClick={onSplit} title="Make each disconnected piece of this region its own region">
        Split
      </Btn>
      <Btn size="xs" active={picking} disabled={disabled} onClick={onPick} title="Click pieces on the map to add them to this region (from any region, or grey ones in none)">
        {picking ? 'Picking…' : '+ Pieces'}
      </Btn>
      {fillOpen && (
        <FillPopover
          anchor={fillAnchor.current}
          mask={regions[index].region_mask}
          project={project}
          regionsDir={regionsDir}
          surface={surface}
          onClose={() => setFillOpen(false)}
          onFill={(settings) => {
            setFillOpen(false);
            onFill(settings);
          }}
        />
      )}
      {menu && (
        <Popover
          anchor={anchor.current}
          width={220}
          onClose={() => {
            setMenu(false);
            onHover(null);
          }}
        >
          <div className="label px-1 pb-1.5">Add {ids[index]} to</div>
          <div className="flex flex-col gap-0.5 max-h-[40vh] overflow-auto">
            {regions.map((r, j) =>
              j === index ? null : (
                <RegionChoice
                  key={r.region_mask}
                  color={colors[j]}
                  id={ids[j]}
                  label={labels[j]}
                  onHover={(on) => on && onHover(j)}
                  onClick={() => {
                    setMenu(false);
                    onMerge(j);
                  }}
                />
              )
            )}
          </div>
        </Popover>
      )}
    </div>
  );
}

// "Largest hole" slider: 0..MAX on a log scale from 0.001 % to 10 % of the canvas; MAX = no limit.
const HOLE_CAP_MAX = 100;
const holeCapFraction = (t: number) => (t >= HOLE_CAP_MAX ? null : 1e-5 * 10 ** ((t / HOLE_CAP_MAX) * 4));

/** Fill holes, previewed: two dials and what they would add, in white, before
 *  anything changes. The hole a default fill misses usually leaks out through a
 *  crack; Seal gaps closes it. Largest hole keeps a window's panes open. */
function FillPopover({
  anchor,
  mask,
  project,
  regionsDir,
  surface,
  onClose,
  onFill,
}: {
  anchor: HTMLElement | null;
  mask: string;
  project: string;
  regionsDir: string;
  surface: string | null;
  onClose: () => void;
  onFill: (settings: FillSettings) => void;
}) {
  const [sealGap, setSealGap] = useState(0);
  const [cap, setCap] = useState(HOLE_CAP_MAX);
  const [preview, setPreview] = useState<FillPreview | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const settings: FillSettings = { seal_gap: sealGap, max_hole_fraction: holeCapFraction(cap) };

  useEffect(() => {
    let dead = false;
    setLoading(true);
    const timer = window.setTimeout(async () => {
      try {
        const r = await runTool<FillPreview>('preview_fill_holes', {
          regions_dir: regionsDir,
          mask,
          ...(surface ? { surface_image: surface } : {}),
          ...settings,
          project,
        });
        if (dead) return;
        setPreview(r);
        setErr(null);
      } catch (e) {
        if (!dead) setErr(String(e));
      } finally {
        if (!dead) setLoading(false);
      }
    }, 120);
    return () => {
      dead = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [regionsDir, mask, surface, project, sealGap, cap]);

  const added = preview?.added_fraction ?? 0;
  return (
    <Popover anchor={anchor} width={340} onClose={onClose}>
      <div className="flex flex-col gap-2">
        <div className="h-[260px] rounded border border-line bg-black flex items-center justify-center overflow-hidden">
          {preview && <img src={preview.image} alt="" className={'max-w-full max-h-full object-contain ' + (loading ? 'opacity-60' : '')} />}
        </div>
        <Slider
          label="Seal gaps"
          value={sealGap}
          min={0}
          max={60}
          step={2}
          def={0}
          format={(v) => (v ? `${v} px` : 'off')}
          onChange={setSealGap}
          hint="First close cracks up to this wide. A hole joined to the outside by a crack doesn't count as a hole until it's sealed"
        />
        <Slider
          label="Largest hole"
          value={cap}
          min={0}
          max={HOLE_CAP_MAX}
          step={1}
          def={HOLE_CAP_MAX}
          format={(t) => {
            const f = holeCapFraction(t);
            return f == null ? 'no limit' : `${(f * 100).toPrecision(2)} %`;
          }}
          onChange={setCap}
          hint="Leave holes bigger than this share of the canvas open, like a window's panes when only the specks should go"
        />
        {err ? (
          <span className="text-[11px] text-bad break-words">{err}</span>
        ) : (
          <span className="text-[11px] text-fg3">
            {!preview
              ? 'Looking for holes…'
              : added > 0
              ? `Adds ${added * 100 < 0.01 ? '< 0.01' : (added * 100).toFixed(2)} % of the canvas, in white.`
              : sealGap
              ? 'Nothing to fill at these settings.'
              : 'Nothing to fill. If a hole leaks out through a crack, raise Seal gaps.'}
          </span>
        )}
        <div className="flex justify-end gap-1">
          <Btn size="xs" tone="ghost" onClick={onClose}>
            Cancel
          </Btn>
          <Btn size="xs" disabled={loading || !!err || added <= 0} onClick={() => onFill(settings)}>
            Fill
          </Btn>
        </div>
      </div>
    </Popover>
  );
}
