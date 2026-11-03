// The lit photo with a draggable 4-corner quad (normalised coords, TL TR BR
// BL) — the manual rescue for a failed or sloppy projection detection.
//
// Precision: handles have a large invisible grab radius; ⇧-drag moves at ¼
// speed; a 4× loupe follows the dragged corner; a clicked corner nudges by
// one photo pixel with the arrow keys (⇧ = 10).
//
// With `lockAspect` it's a crop rectangle instead, for a photo with no
// projector throw in it: straight sides, always that shape, so the crop maps
// onto the canvas without a stretch. Drag inside to move, a corner to resize
// (the opposite corner stays put), arrow keys move it.
//
// A crop can be levelled: `tilt` turns the photo under the rectangle (and
// zooms it so no empty corner shows), a faint grid helps judge it, and the
// rectangle's corners stay in that levelled view. `viewToPhoto` turns them
// into the (rotated) quad on the photo that `rectify_surface` warps, and
// `photoToView` reads such a quad back (a trial reloaded).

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
}: {
  path: string;
  corners: Corners | null;
  /** Every move (manual from here on). */
  onChange: (c: Corners) => void;
  height?: number;
  /** Grey the photo out (a run is in flight). */
  dim?: boolean;
  /** Width / height of a crop rectangle (the canvas); unset = a free quad. */
  lockAspect?: number;
  /** Crop mode: degrees the photo is turned counter-clockwise under the rectangle. */
  tilt?: number;
}) {
  const [wrap, setWrap] = useState<HTMLDivElement | null>(null);
  const [nat, setNat] = useState<{ w: number; h: number } | null>(null);
  const box = useAspectFit(wrap, nat ? nat.w / nat.h : 4 / 3);
  const [drag, setDrag] = useState<number | null>(null);
  const [sel, setSel] = useState<number | null>(null);
  const start = useRef<{ px: number; py: number; c: [number, number]; all: Corners } | null>(null);
  const url = mediaUrl(path);
  const levelled = lockAspect && nat && tilt ? levelTransform(tilt, nat.w / nat.h) : undefined;

  useEffect(() => {
    setNat(null);
  }, [path]);

  // A crop mode without a valid rectangle starts from the largest one that fits.
  useEffect(() => {
    if (lockAspect && nat && !isCropRect(corners, nat.w / nat.h, lockAspect)) onChange(fitCrop(nat.w / nat.h, lockAspect));
  }, [lockAspect, nat, corners]);

  const pts = corners?.map(([x, y]) => [x * box.w, y * box.h] as [number, number]) ?? null;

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
    start.current = { px: e.clientX, py: e.clientY, c: corners[i === BODY ? 0 : i], all: corners };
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

  const loupeAt = drag != null && drag !== BODY ? drag : null;
  const lp = loupeAt != null && corners ? corners[loupeAt] : null;

  return (
    <div ref={setWrap} className="relative w-full flex items-center justify-center" style={{ height }}>
      <div
        tabIndex={0}
        onKeyDown={onKey}
        className="relative outline-none rounded-md overflow-hidden border border-line bg-black focus-visible:border-deck"
        style={{ width: box.w, height: box.h }}
      >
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
        {pts && (
          <svg
            className="absolute inset-0"
            width={box.w}
            height={box.h}
            onPointerMove={onMove}
            onPointerUp={onUp}
            onPointerCancel={onUp}
          >
            {lockAspect && (
              <path
                d={`M0 0H${box.w}V${box.h}H0Z M${pts.map((p) => p.join(' ')).join('L')}Z`}
                fillRule="evenodd"
                fill="rgb(0 0 0 / 0.6)"
                pointerEvents="none"
              />
            )}
            <polygon
              points={pts.map((p) => p.join(',')).join(' ')}
              fill={lockAspect ? 'transparent' : 'rgb(var(--deck) / 0.12)'}
              stroke="rgb(var(--deck))"
              strokeWidth={1.5}
              onPointerDown={lockAspect ? onDown(BODY) : undefined}
              style={lockAspect ? { cursor: drag === BODY ? 'grabbing' : 'move' } : undefined}
            />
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
                  x={x + (corners![i][0] < 0.5 ? 12 : -12)}
                  y={y + (corners![i][1] < 0.5 ? 20 : -12)}
                  textAnchor={corners![i][0] < 0.5 ? 'start' : 'end'}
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
            <div className="absolute left-1/2 top-0 bottom-0 w-px bg-deck/80" />
            <div className="absolute top-1/2 left-0 right-0 h-px bg-deck/80" />
          </div>
        )}
      </div>
    </div>
  );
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
export function isAxisRect(c: Corners | null): c is Corners {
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
export function levelScale(tilt: number, aspect: number): number {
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

/** A quad on the photo that is a levelled crop of pixel shape `cropAspect`
 *  (a turned rectangle, as `viewToPhoto` makes) → its view corners + tilt; null otherwise. */
export function photoToView(c: Corners | null, aspect: number, cropAspect: number): { corners: Corners; tilt: number } | null {
  if (!c || c.length !== 4) return null;
  const px = c.map(([x, y]) => [x * aspect, y] as [number, number]);
  const top = [px[1][0] - px[0][0], px[1][1] - px[0][1]];
  const side = [px[3][0] - px[0][0], px[3][1] - px[0][1]];
  const lt = Math.hypot(top[0], top[1]);
  const ls = Math.hypot(side[0], side[1]);
  if (!lt || !ls || Math.abs(top[0] * side[0] + top[1] * side[1]) / (lt * ls) > 2e-3) return null;
  if (Math.abs(lt / ls / cropAspect - 1) > 0.02) return null;
  const tilt = (Math.atan2(top[1], top[0]) * 180) / Math.PI;
  if (Math.abs(tilt) > 15) return null;
  const k = levelScale(tilt, aspect);
  const t = (tilt * Math.PI) / 180;
  const cos = Math.cos(t);
  const sin = Math.sin(t);
  const corners = px.map(([x, y]) => {
    const dx = x - 0.5 * aspect;
    const dy = y - 0.5;
    return [0.5 + (cos * dx + sin * dy) / (k * aspect), 0.5 + (-sin * dx + cos * dy) / k] as [number, number];
  }) as Corners;
  return { corners, tilt };
}
