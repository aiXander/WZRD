// The Regions step's map: the surface under the regions' colours, with a
// Colours ↔ Photo slider to look behind them, and every *piece* clickable.
//
// A piece is one disconnected blob of a region, or colour on the map that no
// region holds (grey: dropped by the extraction's size floor, or freed by a
// remove). The hub's `region_pieces` sends the run as a label image (one id
// per piece), so hovering and picking are local and instant; small pieces near
// the cursor win over the big one under it, so specks are easy to hit.
//
// Click a piece → move it to any region, or to a new one (`edit_regions`
// `assign`). Pick mode (a card's "Add pieces", or "+ New region") collects
// several clicks into one target and applies them as one edit.

import { useEffect, useMemo, useRef, useState } from 'react';
import { mediaUrl } from '../../api/hub';
import { runTool, type RegionPiece, type RegionPieces, type RegionsResult } from '../../api/project';
import { useEscapeLayer } from '../../ui/media/modalState';
import { Popover } from '../../ui/Popover';
import { Btn } from '../../ui/primitives';

/** Where picked pieces go: a region index, or a new region. */
export type PickTarget = number | 'new';

const MAX_W = 1400; // display resolution cap (the label map stays full size for hit tests)
const OVERLAY_MAX = 0.85; // colour opacity with the slider at Colours
const UNCLAIMED: [number, number, number] = [150, 152, 165];
const MAGNET_PX = 8; // screen px around the cursor where a small piece wins
const SMALL_PIECE = 0.002; // share of the canvas below which a piece is "small"
const TINY_RING_PX = 6; // a hovered piece narrower than this on screen gets a ring

type Pieces = {
  of: RegionsResult;
  w: number;
  h: number;
  labels: Uint32Array;
  blobs: RegionPiece[];
  /** Per blob: its region's index in `of.regions`, -1 = in no region. */
  owner: Int32Array;
  /** The label map at display size (nearest), with its size and scale. */
  dw: number;
  dh: number;
  dLabels: Uint32Array;
};

async function inflate(b64: string): Promise<Uint32Array> {
  const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const stream = new Blob([bin]).stream().pipeThrough(new DecompressionStream('deflate'));
  // Little-endian on the wire, as on every machine this runs on.
  return new Uint32Array(await new Response(stream).arrayBuffer());
}

const hexRgb = (h: string): [number, number, number] => {
  const x = h.replace('#', '');
  return [parseInt(x.slice(0, 2), 16), parseInt(x.slice(2, 4), 16), parseInt(x.slice(4, 6), 16)];
};

const pct = (f: number) => (f * 100 < 0.01 ? '< 0.01 %' : `${(f * 100).toFixed(f < 0.01 ? 2 : 1)} %`);

export function RegionMap({
  result,
  colors,
  ids,
  labels,
  surface,
  lit,
  project,
  hoverRegion,
  onHoverRegion,
  pick,
  newColor,
  onPickEnd,
  onAssign,
  disabled,
}: {
  result: RegionsResult;
  /** Per region, parallel to `result.regions`. */
  colors: string[];
  ids: string[];
  labels: string[];
  /** The dark surface (fallback photo, brightened). */
  surface: string | null;
  /** The lit surface: the photo the slider fades to. */
  lit: string | null;
  project: string;
  hoverRegion: number | null;
  onHoverRegion: (i: number | null) => void;
  pick: PickTarget | null;
  newColor: string;
  onPickEnd: () => void;
  onAssign: (points: [number, number][], target: PickTarget) => void;
  disabled: boolean;
}) {
  const canvas = useRef<HTMLCanvasElement | null>(null);
  const [pieces, setPieces] = useState<Pieces | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [photo, setPhoto] = useState<{ img: HTMLImageElement; gain: number } | null>(null);
  const [mix, setMix] = useState(0); // 0 = colours, 1 = photo
  const [hoverBlob, setHoverBlob] = useState<number | null>(null);
  const [menu, setMenu] = useState<{ blob: number; x: number; y: number } | null>(null);
  const [pending, setPending] = useState<Set<number>>(() => new Set());
  const menuAnchor = useRef<HTMLSpanElement | null>(null);
  const fresh = pieces?.of === result;

  // ---- data: the piece map of the run on screen ----
  useEffect(() => {
    let dead = false;
    setErr(null);
    (async () => {
      try {
        const r = await runTool<RegionPieces>('region_pieces', { regions_dir: result.regions_dir, project });
        const lab = await inflate(r.labels);
        if (lab.length !== r.width * r.height) throw new Error(`piece map is ${lab.length} px, expected ${r.width}×${r.height}`);
        const index = new Map(result.regions.map((x, i) => [x.region_mask, i]));
        const owner = Int32Array.from(r.blobs, (b) => (b.region == null ? -1 : index.get(b.region) ?? -1));
        const s = Math.min(1, MAX_W / r.width);
        const dw = Math.round(r.width * s);
        const dh = Math.round(r.height * s);
        const dLabels = new Uint32Array(dw * dh);
        for (let y = 0; y < dh; y++) {
          const row = Math.min(r.height - 1, Math.floor(y / s)) * r.width;
          for (let x = 0; x < dw; x++) dLabels[y * dw + x] = lab[row + Math.min(r.width - 1, Math.floor(x / s))];
        }
        if (!dead) setPieces({ of: result, w: r.width, h: r.height, labels: lab, blobs: r.blobs, owner, dw, dh, dLabels });
      } catch (e) {
        if (!dead) setErr(String(e));
      }
    })();
    return () => {
      dead = true;
    };
  }, [result, project]);

  // ---- the photo under the colours: the lit surface, else the dark one brightened ----
  useEffect(() => {
    const path = lit ?? surface;
    if (!path) return setPhoto(null);
    let dead = false;
    const img = new Image();
    img.onload = () => !dead && setPhoto({ img, gain: lit ? 1 : 4 });
    img.onerror = () => !dead && setPhoto(null);
    img.src = mediaUrl(path);
    return () => {
      dead = true;
    };
  }, [lit, surface]);

  // A new pick (or none) starts empty; a new run closes the menu.
  useEffect(() => setPending(new Set()), [pick]);
  useEffect(() => {
    setMenu(null);
    setHoverBlob(null);
  }, [result]);

  const targetColor = pick == null ? null : pick === 'new' ? newColor : colors[pick];

  // ---- the colour layer: every piece in its region's colour (picked ones in the target's) ----
  const overlay = useMemo(() => {
    if (!pieces) return null;
    const { dw, dh, dLabels, owner } = pieces;
    const rgbs = colors.map(hexRgb);
    const tRgb = targetColor ? hexRgb(targetColor) : null;
    const c = document.createElement('canvas');
    c.width = dw;
    c.height = dh;
    const x = c.getContext('2d')!;
    const im = x.createImageData(dw, dh);
    const px = im.data;
    for (let i = 0; i < dLabels.length; i++) {
      const k = dLabels[i];
      if (!k) continue;
      const o = owner[k - 1];
      const rgb = tRgb && pending.has(k - 1) ? tRgb : o < 0 ? UNCLAIMED : rgbs[o] ?? UNCLAIMED;
      const j = i * 4;
      px[j] = rgb[0];
      px[j + 1] = rgb[1];
      px[j + 2] = rgb[2];
      px[j + 3] = 255;
    }
    x.putImageData(im, 0, 0);
    return c;
  }, [pieces, colors, pending, targetColor]);

  // ---- focus: the hovered piece (outlined), or the hovered card's region ----
  const focus = useMemo(() => {
    if (!pieces || !fresh) return null;
    const { dw, dh, dLabels, owner, blobs, w } = pieces;
    const s = dw / w;
    let inSet: (k: number) => boolean;
    let x0 = 0, y0 = 0, x1 = dw, y1 = dh;
    let rgb: [number, number, number];
    let kind: 'blob' | 'region';
    if (hoverBlob != null) {
      kind = 'blob';
      const [bx, by, bw, bh] = blobs[hoverBlob].box;
      x0 = Math.max(0, Math.floor(bx * s) - 1);
      y0 = Math.max(0, Math.floor(by * s) - 1);
      x1 = Math.min(dw, Math.ceil((bx + bw) * s) + 1);
      y1 = Math.min(dh, Math.ceil((by + bh) * s) + 1);
      inSet = (k) => k === hoverBlob + 1;
      const o = owner[hoverBlob];
      rgb = hexRgb(targetColor ?? (o >= 0 ? colors[o] : '#9698a5'));
    } else if (hoverRegion != null) {
      kind = 'region';
      inSet = (k) => k > 0 && owner[k - 1] === hoverRegion;
      rgb = hexRgb(colors[hoverRegion] ?? '#ffffff');
    } else return null;
    const c = document.createElement('canvas');
    c.width = Math.max(1, x1 - x0);
    c.height = Math.max(1, y1 - y0);
    const x = c.getContext('2d')!;
    const im = x.createImageData(c.width, c.height);
    const px = im.data;
    const at = (xx: number, yy: number) => xx >= 0 && yy >= 0 && xx < dw && yy < dh && inSet(dLabels[yy * dw + xx]);
    for (let yy = y0; yy < y1; yy++) {
      for (let xx = x0; xx < x1; xx++) {
        if (!inSet(dLabels[yy * dw + xx])) continue;
        const edge = kind === 'blob' && !(at(xx - 1, yy) && at(xx + 1, yy) && at(xx, yy - 1) && at(xx, yy + 1));
        const j = ((yy - y0) * c.width + (xx - x0)) * 4;
        px[j] = edge ? 255 : rgb[0];
        px[j + 1] = edge ? 255 : rgb[1];
        px[j + 2] = edge ? 255 : rgb[2];
        px[j + 3] = 255;
      }
    }
    x.putImageData(im, 0, 0);
    return { canvas: c, kind, x0, y0 };
  }, [pieces, fresh, hoverBlob, hoverRegion, colors, targetColor]);

  // ---- compose ----
  useEffect(() => {
    const c = canvas.current;
    if (!c || !pieces) return;
    const { dw, dh, w, blobs } = pieces;
    if (c.width !== dw) c.width = dw;
    if (c.height !== dh) c.height = dh;
    const x = c.getContext('2d')!;
    x.globalCompositeOperation = 'source-over';
    x.globalAlpha = 1;
    x.fillStyle = 'black';
    x.fillRect(0, 0, dw, dh);
    if (photo) {
      // The dark surface is dim by design (max ≈ 0.2): added onto itself to brighten.
      x.globalCompositeOperation = 'lighter';
      for (let n = 0; n < photo.gain; n++) x.drawImage(photo.img, 0, 0, dw, dh);
      x.globalCompositeOperation = 'source-over';
    }
    const a = OVERLAY_MAX * (1 - mix);
    if (overlay) {
      x.globalAlpha = focus?.kind === 'region' ? a * 0.3 : a;
      x.drawImage(overlay, 0, 0);
    }
    if (focus) {
      // Still visible with the slider at Photo.
      x.globalAlpha = Math.max(a, focus.kind === 'blob' ? 0.75 : 0.6);
      x.drawImage(focus.canvas, focus.x0, focus.y0);
    }
    if (hoverBlob != null && fresh) {
      const s = dw / w;
      const [bx, by, bw, bh] = blobs[hoverBlob].box;
      if (Math.max(bw, bh) * s < TINY_RING_PX) {
        x.globalAlpha = 1;
        x.strokeStyle = 'white';
        x.lineWidth = 1.5 * Math.max(1, dw / (c.getBoundingClientRect().width || dw));
        x.beginPath();
        x.arc((bx + bw / 2) * s, (by + bh / 2) * s, 9 * (dw / (c.getBoundingClientRect().width || dw)), 0, Math.PI * 2);
        x.stroke();
      }
    }
  }, [pieces, fresh, photo, overlay, focus, mix, hoverBlob]);

  // ---- hit test: the piece at a pointer, small pieces nearby first ----
  const pieceAt = (e: React.MouseEvent): number | null => {
    const c = canvas.current;
    if (!c || !pieces || !fresh) return null;
    const r = c.getBoundingClientRect();
    const { w, h, labels: lab, blobs, owner } = pieces;
    const fx = Math.floor(((e.clientX - r.left) / r.width) * w);
    const fy = Math.floor(((e.clientY - r.top) / r.height) * h);
    if (fx < 0 || fy < 0 || fx >= w || fy >= h) return null;
    const eligible = (k: number) => k > 0 && (typeof pick !== 'number' || owner[k - 1] !== pick);
    const rad = Math.ceil((MAGNET_PX * w) / r.width);
    let best = 0;
    let bestD = Infinity;
    for (let y = Math.max(0, fy - rad); y <= Math.min(h - 1, fy + rad); y++) {
      for (let x = Math.max(0, fx - rad); x <= Math.min(w - 1, fx + rad); x++) {
        const k = lab[y * w + x];
        if (!eligible(k) || blobs[k - 1].area_fraction >= SMALL_PIECE) continue;
        const d = (x - fx) ** 2 + (y - fy) ** 2;
        if (d < bestD && d <= rad * rad) {
          bestD = d;
          best = k;
        }
      }
    }
    const direct = lab[fy * w + fx];
    const k = best || (eligible(direct) ? direct : 0);
    return k ? k - 1 : null;
  };

  const onMove = (e: React.MouseEvent) => {
    if (menu) return;
    const b = pieceAt(e);
    setHoverBlob((h) => (h === b ? h : b));
  };

  const onClick = (e: React.MouseEvent) => {
    if (disabled) return;
    const b = pieceAt(e);
    if (b == null) return;
    if (pick != null) {
      setPending((p) => {
        const n = new Set(p);
        if (n.has(b)) n.delete(b);
        else n.add(b);
        return n;
      });
      return;
    }
    const box = (e.currentTarget as HTMLElement).getBoundingClientRect();
    setMenu({ blob: b, x: e.clientX - box.left, y: e.clientY - box.top });
  };

  const apply = () => {
    if (!pieces || pick == null || !pending.size) return;
    onAssign([...pending].map((b) => pieces.blobs[b].seed), pick);
  };

  useEscapeLayer(onPickEnd, pick != null);
  useEffect(() => {
    if (pick == null) return;
    const k = (e: KeyboardEvent) => {
      if (e.key === 'Enter' && !(e.target instanceof HTMLInputElement)) {
        e.preventDefault();
        apply();
      }
    };
    window.addEventListener('keydown', k);
    return () => window.removeEventListener('keydown', k);
  });

  const unclaimed = useMemo(() => (pieces ? pieces.owner.reduce((n, o) => n + (o < 0 ? 1 : 0), 0) : 0), [pieces]);
  const hovered = hoverBlob != null && pieces && fresh ? { piece: pieces.blobs[hoverBlob], owner: pieces.owner[hoverBlob] } : null;
  const menuPiece = menu && pieces ? { piece: pieces.blobs[menu.blob], owner: pieces.owner[menu.blob] } : null;
  const swatch = (c: string) => <span className="w-3 h-3 rounded-sm border border-line2 shrink-0 inline-block" style={{ background: c }} />;

  return (
    <div className="shrink-0 flex flex-col gap-1.5">
      <div className="flex items-center gap-3 min-h-[26px]">
        {pick != null ? (
          <div className="flex-1 min-w-0 flex items-center gap-2 text-[11px]">
            {swatch(targetColor!)}
            <span className="truncate">
              {pick === 'new' ? (
                <>Click pieces for a <b>new region</b></>
              ) : (
                <>
                  Click pieces to add them to <b className="font-mono">{ids[pick]}</b>
                </>
              )}
              <span className="text-fg3"> · click again to drop one · Enter adds · Esc cancels</span>
            </span>
            <div className="flex-1" />
            <Btn size="xs" tone="ghost" onClick={onPickEnd}>
              Cancel
            </Btn>
            <Btn size="xs" tone="deck" active disabled={!pending.size || disabled} onClick={apply}>
              {pending.size ? `Add ${pending.size} piece${pending.size > 1 ? 's' : ''}` : 'Add'}
            </Btn>
          </div>
        ) : (
          <span className="flex-1 min-w-0 truncate text-[11px] text-fg3">
            {hovered ? (
              <>
                <span className="font-mono text-fg2">{hovered.owner >= 0 ? ids[hovered.owner] : 'in no region'}</span> · piece of{' '}
                {pct(hovered.piece.area_fraction)} · click to move it
              </>
            ) : (
              <>
                Click any piece to move it to another region
                {unclaimed > 0 && <> · <span className="text-fg2">{unclaimed} grey</span> {unclaimed > 1 ? 'are' : 'is'} on the map but in no region</>}
              </>
            )}
          </span>
        )}
        <label className="flex items-center gap-2 text-[10px] text-fg3 shrink-0" title="Fade the region colours to look at the surface behind them (double-click: back to colours)">
          Colours
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={mix}
            onChange={(e) => setMix(Number(e.target.value))}
            onDoubleClick={() => setMix(0)}
            className="w-28 accent-[rgb(var(--deck))]"
          />
          Photo
        </label>
      </div>
      {/* shrink-0: inside the step's flex column the box would otherwise be
          squeezed below the canvas's aspect and the image cropped/squashed. */}
      <div className="rounded-md border border-line bg-black overflow-hidden flex items-center justify-center">
        <div className="relative max-w-full">
          <canvas
            ref={canvas}
            onMouseMove={onMove}
            onMouseLeave={() => !menu && setHoverBlob(null)}
            onClick={onClick}
            className={
              'block max-w-full max-h-[min(58vh,620px)] ' +
              (!fresh ? 'opacity-60 ' : '') +
              (pick != null ? 'cursor-crosshair' : hovered ? 'cursor-pointer' : '')
            }
            style={pieces ? { aspectRatio: `${pieces.dw} / ${pieces.dh}` } : { aspectRatio: '16 / 9', width: 640 }}
          />
          {menu && <span ref={menuAnchor} className="absolute w-px h-px pointer-events-none" style={{ left: menu.x, top: menu.y }} />}
        </div>
      </div>
      {err && <span className="text-[11px] text-bad break-words">Pieces: {err}</span>}
      {menu && menuPiece && (
        <Popover
          anchor={menuAnchor.current}
          width={230}
          onClose={() => {
            setMenu(null);
            setHoverBlob(null);
            onHoverRegion(null);
          }}
        >
          <div className="label px-1">Move this piece to</div>
          <div className="px-1 pb-1.5 text-[10px] text-fg3">
            {pct(menuPiece.piece.area_fraction)}, {menuPiece.owner >= 0 ? <>now in <span className="font-mono">{ids[menuPiece.owner]}</span></> : 'in no region yet'}
          </div>
          <div className="flex flex-col gap-0.5 max-h-[40vh] overflow-auto">
            {result.regions.map((r, j) =>
              j === menuPiece.owner ? null : (
                <button
                  key={r.region_mask}
                  onMouseEnter={() => onHoverRegion(j)}
                  onMouseLeave={() => onHoverRegion(null)}
                  onClick={() => {
                    setMenu(null);
                    onHoverRegion(null);
                    onAssign([menuPiece.piece.seed], j);
                  }}
                  className="flex items-center gap-2 px-1.5 py-1 rounded text-left text-[11px] hover:bg-panel2"
                >
                  {swatch(colors[j])}
                  <span className="font-mono truncate">{ids[j]}</span>
                  {labels[j] && <span className="text-fg3 truncate">{labels[j]}</span>}
                </button>
              )
            )}
            <button
              onClick={() => {
                setMenu(null);
                onAssign([menuPiece.piece.seed], 'new');
              }}
              className="flex items-center gap-2 px-1.5 py-1 mt-0.5 rounded text-left text-[11px] hover:bg-panel2 border-t border-line pt-1.5"
            >
              <span className="w-3 h-3 rounded-sm shrink-0 inline-flex items-center justify-center text-[10px] text-black font-bold" style={{ background: newColor }}>
                +
              </span>
              <span>New region</span>
            </button>
          </div>
        </Popover>
      )}
    </div>
  );
}
