// The lit photo with a draggable 4-corner quad (normalised coords, TL TR BR
// BL) — the manual rescue for a failed or sloppy projection detection.
//
// Precision: handles have a large invisible grab radius; ⇧-drag moves at ¼
// speed; a 4× loupe follows whatever is dragged (a corner, or the outline
// point nearest the grab on a moved rectangle) and draws the quad's edges
// zoomed in it; a clicked corner nudges by one photo pixel with
// the arrow keys (⇧ = 10).
//
// With `lockAspect` it's a crop rectangle instead, for a photo with no
// projector throw in it: straight sides, always that shape, so the crop maps
// onto the canvas without a stretch. Drag inside to move, a corner to resize
// (the opposite corner stays put), arrow keys move it.
//
// A crop can be levelled: `tilt` turns the photo under the rectangle (and
// zooms it so no empty corner shows), a faint grid helps judge it, and the
// rectangle's corners stay in that levelled view. `viewToPhoto` turns them
// into the (rotated) quad on the photo that `rectify_surface` warps.
//
// `keystone` pinches the crop rectangle into a trapezoid (perspective
// correction: a tall building's verticals leaning in toward the top). The
// rectangle stays the canvas shape and stays what you move and resize; the
// pinched quad (`applyKeystone`) is what's drawn and what gets warped.

import { useEffect, useRef, useState } from 'react';
import { mediaUrl } from '../../api/hub';
import { useAspectFit } from '../../ui/useAspectFit';
import type { Corners } from '../../state/setup';

const LABELS = ['TL', 'TR', 'BR', 'BL'];
const LOUPE = 150;
const ZOOM = 4;
/** `drag` value while the whole rectangle is being moved. */
const BODY = 4;
const MIN_CROP_W = 0.05;
/** Cells per side of the levelling grid. */
const GRID = 12;

export function QuadEditor({
  path,
  corners,
  onChange,
  height = 420,
  dim = false,
  lockAspect,
  tilt = 0,
  keystone,
  shadeOutside = !!lockAspect,
}: {
  path: string;
  corners: Corners | null;
  /** Every move (manual from here on). */
  onChange: (c: Corners) => void;
  height?: number | string;
  /** Grey the photo out (a run is in flight). */
  dim?: boolean;
  /** Width / height of a crop rectangle (the canvas); unset = a free quad. */
  lockAspect?: number;
  /** Crop mode: degrees the photo is turned counter-clockwise under the rectangle. */
  tilt?: number;
  /** Crop mode: pinch the rectangle into a trapezoid, [top vs bottom, right vs left] (see `applyKeystone`). */
  keystone?: [number, number];
  /** Darken the photo outside the quad (what gets cut away). Default: crop mode. */
  shadeOutside?: boolean;
}) {
  const [wrap, setWrap] = useState<HTMLDivElement | null>(null);
  const [nat, setNat] = useState<{ w: number; h: number } | null>(null);
  const box = useAspectFit(wrap, nat ? nat.w / nat.h : 4 / 3);
  const [drag, setDrag] = useState<number | null>(null);
  const [sel, setSel] = useState<number | null>(null);
  const start = useRef<{ px: number; py: number; c: [number, number]; all: Corners; grab: [number, number] } | null>(null);
  const url = mediaUrl(path);
  const levelled = lockAspect && nat && tilt ? levelTransform(tilt, nat.w / nat.h) : undefined;

  useEffect(() => {
    setNat(null);
  }, [path]);

  // A crop mode without a valid rectangle starts from the largest one that fits.
  useEffect(() => {
    if (lockAspect && nat && !isCropRect(corners, nat.w / nat.h, lockAspect)) onChange(fitCrop(nat.w / nat.h, lockAspect));
  }, [lockAspect, nat, corners]);

  // What's drawn: the rectangle pinched by the keystone (crop mode), else the corners as they are.
  const shown = corners && lockAspect && keystone ? applyKeystone(corners, keystone) : corners;
  const pts = shown?.map(([x, y]) => [x * box.w, y * box.h] as [number, number]) ?? null;

  const move = (i: number, x: number, y: number) => {
    if (!corners) return;
    const c = corners.map((p, k) => (k === i ? ([clamp01(x), clamp01(y)] as [number, number]) : p)) as Corners;
    onChange(c);
  };

  /** Move the whole rectangle so its top-left lands at (x, y), inside the photo. */
  const moveCrop = (from: Corners, x: number, y: number) => {
    const w = from[1][0] - from[0][0];
    const h = from[3][1] - from[0][1];
    onChange(rectCorners(clampTo(x, 1 - w), clampTo(y, 1 - h), w, h));
  };

  const onDown = (i: number) => (e: React.PointerEvent) => {
    if (!corners) return;
    e.preventDefault();
    e.stopPropagation();
    (e.target as Element).setPointerCapture(e.pointerId);
    const r = (e.currentTarget as Element).closest('svg')!.getBoundingClientRect();
    const grab: [number, number] = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
    start.current = { px: e.clientX, py: e.clientY, c: corners[i === BODY ? 0 : i], all: corners, grab };
    setDrag(i);
    if (i !== BODY) setSel(i);
  };
  const onMove = (e: React.PointerEvent) => {
    if (drag == null || !start.current || !box.w) return;
    const k = e.shiftKey ? 0.25 : 1;
    const dx = ((e.clientX - start.current.px) * k) / box.w;
    const dy = ((e.clientY - start.current.py) * k) / box.h;
    const x = start.current.c[0] + dx;
    const y = start.current.c[1] + dy;
    if (drag === BODY) moveCrop(start.current.all, x, y);
    else if (lockAspect && nat) onChange(resizeCrop(start.current.all, drag, x, y, nat.w / nat.h / lockAspect));
    else move(drag, x, y);
  };
  const onUp = () => {
    setDrag(null);
    start.current = null;
  };

  const onKey = (e: React.KeyboardEvent) => {
    if ((sel == null && !lockAspect) || !corners || !nat) return;
    const step = (e.shiftKey ? 10 : 1) / Math.max(nat.w, nat.h);
    const d: Record<string, [number, number]> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
    };
    const v = d[e.key];
    if (!v) return;
    e.preventDefault();
    e.stopPropagation();
    if (lockAspect) moveCrop(corners, corners[0][0] + v[0], corners[0][1] + v[1]);
    else move(sel!, corners[sel!][0] + v[0], corners[sel!][1] + v[1]);
  };

  // The loupe sits on the dragged corner, or — moving the whole rectangle — on the point of its
  // outline nearest where it was grabbed (it moves with it), so it always shows the edge itself.
  const lp: [number, number] | null =
    drag == null || !shown || !corners
      ? null
      : drag !== BODY
      ? shown[drag]
      : start.current
      ? nearestOnOutline(
          shown,
          [start.current.grab[0] + corners[0][0] - start.current.all[0][0], start.current.grab[1] + corners[0][1] - start.current.all[0][1]],
          box.w,
          box.h,
        )
      : null;
  const zpts = shown?.map(([x, y]) => [x * box.w * ZOOM, y * box.h * ZOOM] as [number, number]) ?? [];

  return (
    <div ref={setWrap} className="relative w-full flex items-center justify-center" style={{ height }}>
      <div
        tabIndex={0}
        onKeyDown={onKey}
        className="relative outline-none rounded-md ring-1 ring-line bg-black focus-visible:ring-deck"
        style={{ width: box.w, height: box.h }}
      >
        {/* The photo + grid clip to the box; the outline and handles may poke out of it, so a crop on the photo's edge stays visible. */}
        <div className="absolute inset-0 overflow-hidden rounded-md pointer-events-none">
        <img
          src={url}
          draggable={false}
          onLoad={(e) => setNat({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
          className={'absolute inset-0 w-full h-full select-none transition-opacity ' + (dim ? 'opacity-40' : '')}
          style={levelled ? { transform: levelled } : undefined}
        />
        {lockAspect && (
          <svg className="absolute inset-0 pointer-events-none" width={box.w} height={box.h}>
            {Array.from({ length: GRID - 1 }, (_, i) => {
              const f = (i + 1) / GRID;
              return (
                <g key={i} stroke="rgb(255 255 255 / 0.22)" strokeWidth={1}>
                  <line x1={0} x2={box.w} y1={f * box.h} y2={f * box.h} />
                  <line y1={0} y2={box.h} x1={f * box.w} x2={f * box.w} />
                </g>
              );
            })}
          </svg>
        )}
        {/* Overshoots the box by a few px (clipped here): a shade that stops exactly at the
            photo's edge leaves a bright half-pixel sliver where it anti-aliases. */}
        {shadeOutside && pts && (
          <svg className="absolute inset-0 pointer-events-none" width={box.w} height={box.h}>
            <path
              d={`M-4 -4H${box.w + 4}V${box.h + 4}H-4Z M${pts.map((p) => p.join(' ')).join('L')}Z`}
              fillRule="evenodd"
              fill="rgb(0 0 0 / 0.7)"
            />
          </svg>
        )}
        </div>
        {pts && (
          <svg
            className="absolute inset-0 overflow-visible"
            width={box.w}
            height={box.h}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={onUp}
          >
            {/* A dark halo under the line keeps it readable on pale stone and sky alike. */}
            <polygon
              points={pts.map((p) => p.join(',')).join(' ')}
              fill="none"
              stroke="rgb(0 0 0 / 0.7)"
              strokeWidth={5}
              strokeLinejoin="round"
              pointerEvents="none"
            />
            <polygon
              points={pts.map((p) => p.join(',')).join(' ')}
              fill={shadeOutside ? 'transparent' : 'rgb(var(--deck) / 0.12)'}
              stroke="rgb(var(--deck))"
              strokeWidth={2}
              strokeLinejoin="round"
              onPointerDown={lockAspect ? onDown(BODY) : undefined}
              style={lockAspect ? { cursor: drag === BODY ? 'grabbing' : 'move' } : undefined}
            />
            {lockAspect && <CropBrackets pts={pts} />}
            {pts.map(([x, y], i) => (
              <g key={i} onPointerDown={onDown(i)} style={{ cursor: drag === i ? 'grabbing' : 'grab' }}>
                <circle cx={x} cy={y} r={18} fill="transparent" />
                <circle
                  cx={x}
                  cy={y}
                  r={7}
                  fill={sel === i ? 'rgb(var(--deck))' : 'rgb(0 0 0 / 0.55)'}
                  stroke="rgb(var(--deck))"
                  strokeWidth={2}
                />
                <circle cx={x} cy={y} r={1.5} fill="white" />
                {!lockAspect && <text
                  x={x + (shown![i][0] < 0.5 ? 12 : -12)}
                  y={y + (shown![i][1] < 0.5 ? 20 : -12)}
                  textAnchor={shown![i][0] < 0.5 ? 'start' : 'end'}
                  className="fill-white text-[10px] font-semibold"
                  style={{ paintOrder: 'stroke', stroke: 'rgba(0,0,0,.7)', strokeWidth: 3 }}
                >
                  {LABELS[i]}
                </text>}
              </g>
            ))}
          </svg>
        )}
        {lp && (
          <div
            className="absolute pointer-events-none rounded-full border-2 border-deck shadow-[0_8px_24px_rgba(0,0,0,.6)] overflow-hidden"
            style={{
              width: LOUPE,
              height: LOUPE,
              top: lp[1] > 0.5 ? 10 : undefined,
              bottom: lp[1] > 0.5 ? undefined : 10,
              left: lp[0] > 0.5 ? 10 : undefined,
              right: lp[0] > 0.5 ? undefined : 10,
              backgroundColor: 'black',
            }}
          >
            <img
              src={url}
              draggable={false}
              className="absolute max-w-none select-none"
              style={{
                width: box.w * ZOOM,
                height: box.h * ZOOM,
                left: LOUPE / 2 - lp[0] * box.w * ZOOM,
                top: LOUPE / 2 - lp[1] * box.h * ZOOM,
                transform: levelled,
              }}
            />
            {/* The quad itself, zoomed with the photo: where the edge really lands. */}
            <svg
              className="absolute overflow-visible"
              width={box.w * ZOOM}
              height={box.h * ZOOM}
              style={{ left: LOUPE / 2 - lp[0] * box.w * ZOOM, top: LOUPE / 2 - lp[1] * box.h * ZOOM }}
            >
              {shadeOutside && (
                <path
                  d={`M-4 -4H${box.w * ZOOM + 4}V${box.h * ZOOM + 4}H-4Z M${zpts.map((p) => p.join(' ')).join('L')}Z`}
                  fillRule="evenodd"
                  fill="rgb(0 0 0 / 0.5)"
                />
              )}
              <polygon points={zpts.map((p) => p.join(',')).join(' ')} fill="none" stroke="rgb(0 0 0 / 0.7)" strokeWidth={4} strokeLinejoin="round" />
              <polygon points={zpts.map((p) => p.join(',')).join(' ')} fill="none" stroke="rgb(var(--deck))" strokeWidth={1.5} strokeLinejoin="round" />
              {zpts.map(([x, y], i) => (
                <circle key={i} cx={x} cy={y} r={3} fill="rgb(var(--deck))" stroke="rgb(0 0 0 / 0.7)" strokeWidth={1} />
              ))}
            </svg>
          </div>
        )}
      </div>
    </div>
  );
}

/** The point on quad `q`'s outline nearest `p` (normalised; distances measured in pixels of a `w`×`h` box). */
function nearestOnOutline(q: Corners, p: [number, number], w: number, h: number): [number, number] {
  let best: [number, number] = q[0];
  let bd = Infinity;
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = [q[i][0] * w, q[i][1] * h];
    const [bx, by] = [q[(i + 1) % 4][0] * w, q[(i + 1) % 4][1] * h];
    const [px, py] = [p[0] * w, p[1] * h];
    const len2 = (bx - ax) ** 2 + (by - ay) ** 2 || 1;
    const t = Math.min(1, Math.max(0, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / len2));
    const [x, y] = [ax + (bx - ax) * t, ay + (by - ay) * t];
    const d = (x - px) ** 2 + (y - py) ** 2;
    if (d < bd) [bd, best] = [d, [x / w, y / h]];
  }
  return best;
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const clampTo = (v: number, max: number) => Math.min(max, Math.max(0, v));

const rectCorners = (x: number, y: number, w: number, h: number): Corners => [
  [x, y],
  [x + w, y],
  [x + w, y + h],
  [x, y + h],
];

/** Normalised corners with straight sides (hand-dragged quads practically never are). */
function isAxisRect(c: Corners | null): c is Corners {
  if (!c || c.length !== 4) return false;
  const eq = (a: number, b: number) => Math.abs(a - b) < 1e-3;
  return eq(c[0][1], c[1][1]) && eq(c[1][0], c[2][0]) && eq(c[2][1], c[3][1]) && eq(c[3][0], c[0][0]) && c[1][0] > c[0][0] && c[3][1] > c[0][1];
}

/** A straight rectangle of pixel shape `aspect`, inside a photo of shape `photoAspect`. */
function isCropRect(c: Corners | null, photoAspect: number, aspect: number): boolean {
  if (!isAxisRect(c) || c.some(([x, y]) => x < -1e-3 || x > 1 + 1e-3 || y < -1e-3 || y > 1 + 1e-3)) return false;
  const shape = ((c[1][0] - c[0][0]) / (c[3][1] - c[0][1])) * photoAspect;
  return Math.abs(shape / aspect - 1) < 0.02;
}

/** The largest centred rectangle of pixel shape `aspect`. */
function fitCrop(photoAspect: number, aspect: number): Corners {
  const w = aspect >= photoAspect ? 1 : aspect / photoAspect;
  const h = aspect >= photoAspect ? photoAspect / aspect : 1;
  return rectCorners((1 - w) / 2, (1 - h) / 2, w, h);
}

/** Corner `i` dragged to (x, y), its opposite corner fixed. `k` = normalised
 *  height per normalised width of this rectangle's shape. */
function resizeCrop(from: Corners, i: number, x: number, y: number, k: number): Corners {
  const [ax, ay] = from[(i + 2) % 4];
  const right = i === 1 || i === 2;
  const down = i === 2 || i === 3;
  const room = Math.min(right ? 1 - ax : ax, (down ? 1 - ay : ay) / k);
  const wanted = Math.max(right ? x - ax : ax - x, (down ? y - ay : ay - y) / k);
  const w = Math.min(room, Math.max(MIN_CROP_W, wanted));
  const h = w * k;
  return rectCorners(right ? ax : ax - w, down ? ay : ay - h, w, h);
}

/** Crop-tool corner marks: a thick L at each corner of the rectangle, pointing along its sides. */
function CropBrackets({ pts }: { pts: [number, number][] }) {
  const L = 22;
  const d = pts
    .map(([x, y], i) => {
      const [ax, ay] = pts[(i + 3) % 4];
      const [bx, by] = pts[(i + 1) % 4];
      const toward = (tx: number, ty: number) => {
        const n = Math.hypot(tx - x, ty - y) || 1;
        const k = Math.min(L, n / 3) / n;
        return `${x + (tx - x) * k} ${y + (ty - y) * k}`;
      };
      return `M${toward(ax, ay)}L${x} ${y}L${toward(bx, by)}`;
    })
    .join('');
  return (
    <g pointerEvents="none" fill="none" strokeLinecap="square" strokeLinejoin="miter">
      <path d={d} stroke="rgb(0 0 0 / 0.7)" strokeWidth={7} />
      <path d={d} stroke="white" strokeWidth={4} />
    </g>
  );
}

/** The largest keystone either way (a quarter of the edge pinched off). */
export const KEYSTONE_MAX = 0.25;

/** A crop rectangle pinched into a trapezoid. `v` > 0 narrows the top edge
 *  (< 0 the bottom), `h` > 0 shortens the right edge (< 0 the left), each
 *  symmetrically about its middle, so the quad never leaves the rectangle. */
export function applyKeystone(c: Corners, [v, h]: [number, number]): Corners {
  if (!v && !h) return c;
  const [[x0, y0], , [x1, y1]] = c;
  const top = (Math.max(v, 0) * (x1 - x0)) / 2;
  const bottom = (Math.max(-v, 0) * (x1 - x0)) / 2;
  const right = (Math.max(h, 0) * (y1 - y0)) / 2;
  const left = (Math.max(-h, 0) * (y1 - y0)) / 2;
  return [
    [x0 + top, y0 + left],
    [x1 - top, y0 + right],
    [x1 - bottom, y1 - right],
    [x0 + bottom, y1 - left],
  ];
}

/** A starting quad for drawing by hand: 10 % in from each edge. */
export const DEFAULT_QUAD: Corners = [
  [0.1, 0.1],
  [0.9, 0.1],
  [0.9, 0.9],
  [0.1, 0.9],
];

// ---------- levelling (crop mode) ----------
// The levelled view: the photo turned `tilt` degrees counter-clockwise about
// its centre, zoomed by 1/levelScale so the largest same-shape rectangle with
// no empty corner fills the frame. Maths in photo units where height = 1 and
// width = `aspect`; `tilt` uses the sign of `wzrd/level.py` (+ = CCW).

/** How much of the photo (per side) the levelled view shows. */
function levelScale(tilt: number, aspect: number): number {
  const t = (Math.abs(tilt) * Math.PI) / 180;
  const c = Math.cos(t);
  const s = Math.sin(t);
  return Math.min(aspect / (aspect * c + s), 1 / (aspect * s + c));
}

/** CSS for an element showing the whole photo, to show the levelled view (CSS rotates clockwise). */
function levelTransform(tilt: number, aspect: number): string {
  return `rotate(${-tilt}deg) scale(${1 / levelScale(tilt, aspect)})`;
}

/** Levelled-view corners → the quad on the photo (identity at tilt 0). */
export function viewToPhoto(c: Corners, tilt: number, aspect: number): Corners {
  if (!tilt) return c;
  const k = levelScale(tilt, aspect);
  const t = (tilt * Math.PI) / 180;
  const cos = Math.cos(t);
  const sin = Math.sin(t);
  return c.map(([u, v]) => {
    const dx = (u - 0.5) * k * aspect;
    const dy = (v - 0.5) * k;
    return [0.5 + (cos * dx - sin * dy) / aspect, 0.5 + (sin * dx + cos * dy)] as [number, number];
  });
}

