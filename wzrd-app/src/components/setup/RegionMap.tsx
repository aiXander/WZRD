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
//
// Brush: paint round dabs in a region's colour (or a new one's); the strokes
// add up on a full-resolution canvas and Enter sends them as one `paint` edit
// (white-on-black PNG), which moves every painted pixel into that region.
// ⌘/ctrl-wheel or a pinch zooms around the cursor, the wheel pans once zoomed,
// space- or middle-drag pans; the hit tests read the transformed box, so
// clicking pieces works zoomed too.

import { useEffect, useMemo, useRef, useState } from 'react';
import { mediaUrl } from '../../api/hub';
import { runTool, type RegionPiece, type RegionPieces, type RegionsResult } from '../../api/project';
import { useEscapeLayer } from '../../ui/media/modalState';
import { Popover } from '../../ui/Popover';
import { Btn, Seg } from '../../ui/primitives';
import { RegionChoice, Swatch, hexRgb } from './RegionCard';

/** Where picked pieces go: a region index, or a new region. */
export type PickTarget = number | 'new';

const MAX_W = 1400; // display resolution cap (the label map stays full size for hit tests)
const OVERLAY_MAX = 0.85; // colour opacity with the slider at Colours
const UNCLAIMED: [number, number, number] = [150, 152, 165];
const MAGNET_PX = 8; // screen px around the cursor where a small piece wins
const SMALL_PIECE = 0.002; // share of the canvas below which a piece is "small"
const TINY_RING_PX = 6; // a hovered piece narrower than this on screen gets a ring
const MAX_ZOOM = 16;
const BRUSH_MIN = 0.003; // brush diameter, share of the canvas width
const BRUSH_MAX = 0.15;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const typing = (t: EventTarget | null) => !!(t as HTMLElement | null)?.closest?.('input, textarea, select, [contenteditable="true"]');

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
  onPaint,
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
  /** A brush stroke (PNG data URL at canvas size, white = painted) into a region. */
  onPaint: (stroke: string, target: PickTarget) => void;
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
  // State, not a ref: the popover must re-render once the anchor mounts, or it never places itself.
  const [menuAnchor, setMenuAnchor] = useState<HTMLSpanElement | null>(null);
  const fresh = pieces?.of === result;
  // ---- brush + view ----
  const box = useRef<HTMLDivElement | null>(null);
  const inner = useRef<HTMLDivElement | null>(null);
  const stroke = useRef<HTMLCanvasElement | null>(null); // full mask size, painted in the target's colour
  const [tool, setTool] = useState<'click' | 'brush'>('click');
  const [paintTarget, setPaintTarget] = useState<PickTarget>(0);
  const [brush, setBrush] = useState(0.025);
  const [painted, setPainted] = useState(0); // bumps per dab; 0 = nothing painted
  const [ring, setRing] = useState<[number, number] | null>(null); // brush cursor, share of the canvas
  const [view, setView] = useState({ z: 1, x: 0, y: 0 });
  const viewRef = useRef(view); // the latest view, ahead of the render while wheel events chain
  viewRef.current = view;
  const shownRef = useRef(view); // the view the DOM shows
  useEffect(() => {
    shownRef.current = view;
  }, [view]);
  const [space, setSpace] = useState(false);
  const overMap = useRef(false);
  const drag = useRef<{ kind: 'paint' | 'pan'; x: number; y: number; vx: number; vy: number; moved: boolean } | null>(null);
  const panned = useRef(false); // a pan just ended: swallow its click
  const awaitNew = useRef<number | null>(null); // painted into a new region: follow it once it lands
  const tgt: PickTarget = typeof paintTarget === 'number' && paintTarget >= colors.length ? (colors.length ? 0 : 'new') : paintTarget;
  const paintColor = tgt === 'new' ? newColor : colors[tgt];
  const brushPx = pieces ? Math.max(1, Math.round(brush * pieces.w)) : 1;
  const brushing = tool === 'brush' && pick == null;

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
    clearStroke(); // applied (or undone): the strokes are in the regions now
    if (awaitNew.current != null && colors.length > awaitNew.current) setPaintTarget(colors.length - 1);
    awaitNew.current = null;
  }, [result]);
  useEffect(() => {
    if (pick != null) setTool('click');
  }, [pick]);

  // ---- the brush stroke ----
  const strokeCanvas = () => {
    if (!pieces) return null;
    let s = stroke.current;
    if (!s || s.width !== pieces.w || s.height !== pieces.h) {
      s = document.createElement('canvas');
      s.width = pieces.w;
      s.height = pieces.h;
      stroke.current = s;
    }
    return s;
  };
  function clearStroke() {
    const s = stroke.current;
    s?.getContext('2d')!.clearRect(0, 0, s.width, s.height);
    setPainted(0);
  }
  const dab = (x0: number, y0: number, x1: number, y1: number) => {
    const s = strokeCanvas();
    if (!s) return;
    const x = s.getContext('2d')!;
    x.fillStyle = x.strokeStyle = paintColor;
    x.lineWidth = brushPx;
    x.lineCap = 'round';
    if (x0 === x1 && y0 === y1) {
      x.beginPath();
      x.arc(x0, y0, brushPx / 2, 0, Math.PI * 2);
      x.fill();
    } else {
      x.beginPath();
      x.moveTo(x0, y0);
      x.lineTo(x1, y1);
      x.stroke();
    }
    setPainted((n) => n + 1);
  };
  // A new target recolours what's painted so far.
  useEffect(() => {
    const s = stroke.current;
    if (!s || !painted) return;
    const x = s.getContext('2d')!;
    x.globalCompositeOperation = 'source-in';
    x.fillStyle = paintColor;
    x.fillRect(0, 0, s.width, s.height);
    x.globalCompositeOperation = 'source-over';
    setPainted((n) => n + 1);
  }, [paintColor]);

  const applyPaint = () => {
    const s = stroke.current;
    if (!s || !painted || disabled) return;
    const out = document.createElement('canvas');
    out.width = s.width;
    out.height = s.height;
    const x = out.getContext('2d')!;
    x.drawImage(s, 0, 0);
    x.globalCompositeOperation = 'source-in';
    x.fillStyle = 'white';
    x.fillRect(0, 0, out.width, out.height);
    x.globalCompositeOperation = 'destination-over';
    x.fillStyle = 'black';
    x.fillRect(0, 0, out.width, out.height);
    if (tgt === 'new') awaitNew.current = colors.length;
    onPaint(out.toDataURL('image/png'), tgt);
  };

  // ---- zoom (⌘/ctrl-wheel, pinch) around the cursor; the wheel pans once zoomed ----
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      const v = viewRef.current;
      const zoom = e.ctrlKey || e.metaKey;
      if (!zoom && v.z <= 1) return; // not zoomed: the page scrolls
      e.preventDefault();
      // Several wheel events can land in one frame: chain them off the ref, not the last render.
      const go = (next: typeof v) => {
        viewRef.current = next;
        setView(next);
      };
      if (!zoom) return go({ ...v, x: v.x - e.deltaX, y: v.y - e.deltaY });
      // The box's untransformed origin: its rect minus the offset it was last drawn with.
      const r = inner.current!.getBoundingClientRect();
      const ox = r.left - shownRef.current.x;
      const oy = r.top - shownRef.current.y;
      const lx = (e.clientX - ox - v.x) / v.z;
      const ly = (e.clientY - oy - v.y) / v.z;
      const z = clamp(v.z * Math.exp(-clamp(e.deltaY, -60, 60) * 0.01), 1, MAX_ZOOM);
      go(z === 1 ? { z: 1, x: 0, y: 0 } : { z, x: e.clientX - ox - z * lx, y: e.clientY - oy - z * ly });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, []);
  const resetView = () => setView({ z: 1, x: 0, y: 0 });

  // Space (over the map) = pan; in brush mode Enter applies, [ ] size the brush.
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (typing(e.target)) return;
      if (e.key === ' ' && overMap.current) {
        e.preventDefault();
        setSpace(true);
      } else if (brushing && e.key === 'Enter' && painted) {
        e.preventDefault();
        applyPaint();
      } else if (brushing && (e.key === '[' || e.key === ']')) {
        setBrush((b) => clamp(b * (e.key === ']' ? 1.25 : 0.8), BRUSH_MIN, BRUSH_MAX));
      }
    };
    const up = (e: KeyboardEvent) => e.key === ' ' && setSpace(false);
    const blur = () => setSpace(false);
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    window.addEventListener('blur', blur);
    return () => {
      window.removeEventListener('keydown', down);
      window.removeEventListener('keyup', up);
      window.removeEventListener('blur', blur);
    };
  });
  useEscapeLayer(clearStroke, brushing && painted > 0);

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
    if (painted && stroke.current) {
      x.globalAlpha = Math.max(a, 0.75);
      x.drawImage(stroke.current, 0, 0, dw, dh);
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
  }, [pieces, fresh, photo, overlay, focus, mix, hoverBlob, painted]);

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

  /** The pointer as a share of the canvas (0..1 inside it). */
  const frac = (e: React.PointerEvent): [number, number] => {
    const r = canvas.current!.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  };
  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button === 1 || (e.button === 0 && space)) {
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      drag.current = { kind: 'pan', x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, moved: false };
      return;
    }
    if (e.button !== 0 || !brushing || disabled || !pieces || !fresh) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const [u, v] = frac(e);
    const px = u * pieces.w;
    const py = v * pieces.h;
    drag.current = { kind: 'paint', x: px, y: py, vx: 0, vy: 0, moved: false };
    dab(px, py, px, py);
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (brushing) setRing(frac(e));
    if (d?.kind === 'pan') {
      d.moved = true;
      setView((v) => ({ ...v, x: d.vx + e.clientX - d.x, y: d.vy + e.clientY - d.y }));
    } else if (d?.kind === 'paint' && pieces) {
      const [u, v] = frac(e);
      const px = u * pieces.w;
      const py = v * pieces.h;
      dab(d.x, d.y, px, py);
      d.x = px;
      d.y = py;
    } else if (!brushing && !space) onMove(e);
  };
  const onPointerUp = () => {
    if (drag.current?.kind === 'pan' && drag.current.moved) panned.current = true;
    drag.current = null;
  };

  const onClick = (e: React.MouseEvent) => {
    if (panned.current) {
      panned.current = false;
      return;
    }
    if (disabled || brushing) return;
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
    // The anchor sits inside the zoomed box: unscale the offset.
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    setMenu({ blob: b, x: (e.clientX - r.left) / view.z, y: (e.clientY - r.top) / view.z });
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

  return (
    <div className="shrink-0 flex flex-col gap-1.5">
      <div className="flex items-center gap-3 min-h-[26px]">
        {pick != null ? (
          <div className="flex-1 min-w-0 flex items-center gap-2 text-[11px]">
            <Swatch color={targetColor!} />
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
        ) : brushing ? (
          <div className="flex-1 min-w-0 flex items-center gap-2 text-[11px]">
            <Swatch color={paintColor} />
            <span className="truncate">
              Paint into {tgt === 'new' ? <b>a new region</b> : <b className="font-mono">{ids[tgt]}</b>}
              <span className="text-fg3"> · drag to paint · [ ] size · Enter applies · Esc clears</span>
            </span>
            <div className="flex-1" />
            <Btn size="xs" tone="ghost" disabled={!painted} onClick={clearStroke}>
              Clear
            </Btn>
            <Btn size="xs" tone="deck" active disabled={!painted || disabled} onClick={applyPaint}>
              Apply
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
      <div className="flex items-center gap-2 min-h-[26px] text-[10px] text-fg3">
        <Seg<'click' | 'brush'>
          size="xs"
          value={brushing ? 'brush' : 'click'}
          onChange={(t) => {
            if (t === 'brush') {
              onPickEnd();
              setHoverBlob(null);
              setMenu(null);
            }
            setTool(t);
          }}
          options={[
            { id: 'click', label: 'Click pieces', title: 'Click a piece to move it to another region' },
            { id: 'brush', label: 'Brush', title: 'Paint pixels into a region' },
          ]}
        />
        {brushing && (
          <>
            <div className="flex items-center gap-1 flex-wrap min-w-0">
              {colors.map((c, j) => (
                <button
                  key={result.regions[j]?.region_mask ?? j}
                  title={ids[j]}
                  onClick={() => setPaintTarget(j)}
                  className={'w-4 h-4 rounded-sm border ' + (tgt === j ? 'border-white ring-1 ring-white' : 'border-line2')}
                  style={{ background: c }}
                />
              ))}
              <button
                title="Paint a new region"
                onClick={() => setPaintTarget('new')}
                className={
                  'w-4 h-4 rounded-sm border inline-flex items-center justify-center text-[11px] leading-none text-black font-bold ' +
                  (tgt === 'new' ? 'border-white ring-1 ring-white' : 'border-line2')
                }
                style={{ background: newColor }}
              >
                +
              </button>
            </div>
            <label className="flex items-center gap-1.5 shrink-0" title="Brush size ([ and ] keys)">
              Size
              <input
                type="range"
                min={BRUSH_MIN}
                max={BRUSH_MAX}
                step={0.001}
                value={brush}
                onChange={(e) => setBrush(Number(e.target.value))}
                className="w-24 accent-[rgb(var(--deck))]"
              />
              <span className="num w-10">{brushPx} px</span>
            </label>
          </>
        )}
        <div className="flex-1" />
        {view.z > 1 ? (
          <>
            <span className="num">{Math.round(view.z * 100)} %</span>
            <Btn size="xs" onClick={resetView} title="Back to the whole surface">
              Reset view
            </Btn>
          </>
        ) : (
          <span className="shrink-0">⌘-scroll or pinch to zoom · space-drag pans</span>
        )}
      </div>
      {/* shrink-0: inside the step's flex column the box would otherwise be
          squeezed below the canvas's aspect and the image cropped/squashed. */}
      <div
        ref={box}
        onPointerEnter={() => (overMap.current = true)}
        onPointerLeave={() => (overMap.current = false)}
        className="rounded-md border border-line bg-black overflow-hidden flex items-center justify-center"
      >
        <div
          ref={inner}
          className="relative max-w-full"
          style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.z})`, transformOrigin: '0 0' }}
        >
          <canvas
            ref={canvas}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onPointerLeave={() => {
              setRing(null);
              if (!menu) setHoverBlob(null);
            }}
            onClick={onClick}
            className={
              'block max-w-full max-h-[min(58vh,620px)] touch-none ' +
              (!fresh ? 'opacity-60 ' : '') +
              (space || drag.current?.kind === 'pan'
                ? 'cursor-grab'
                : brushing
                ? 'cursor-none'
                : pick != null
                ? 'cursor-crosshair'
                : hovered
                ? 'cursor-pointer'
                : '')
            }
            style={pieces ? { aspectRatio: `${pieces.dw} / ${pieces.dh}` } : { aspectRatio: '16 / 9', width: 640 }}
          />
          {brushing && ring && !space && pieces && (
            <span
              className="absolute pointer-events-none rounded-full border-white"
              style={{
                left: `${ring[0] * 100}%`,
                top: `${ring[1] * 100}%`,
                width: `${brush * 100}%`,
                aspectRatio: '1',
                transform: 'translate(-50%, -50%)',
                borderStyle: 'solid',
                borderWidth: 1.5 / view.z,
                boxShadow: `0 0 0 ${1 / view.z}px rgba(0,0,0,0.7)`,
              }}
            />
          )}
          {menu && <span ref={setMenuAnchor} className="absolute w-px h-px pointer-events-none" style={{ left: menu.x, top: menu.y }} />}
        </div>
      </div>
      {err && <span className="text-[11px] text-bad break-words">Pieces: {err}</span>}
      {menu && menuPiece && (
        <Popover
          anchor={menuAnchor}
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
                <RegionChoice
                  key={r.region_mask}
                  color={colors[j]}
                  id={ids[j]}
                  label={labels[j]}
                  onHover={(on) => onHoverRegion(on ? j : null)}
                  onClick={() => {
                    setMenu(null);
                    onHoverRegion(null);
                    onAssign([menuPiece.piece.seed], j);
                  }}
                />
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
