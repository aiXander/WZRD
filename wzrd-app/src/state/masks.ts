// Shared mask assets, loaded once per pack and used by every surface view:
// the tinted full-res overlay (surface map), a downsampled pick map (hover
// hit-testing), and a small silhouette thumbnail (layer rows, region chips).
// Also the pack's surface photo — "the surface map is primary" (spec §1).

import { useEffect, useState } from 'react';
import { readMaskPng, type PackInfo } from '../api/ipc';
import { hueForIndex } from './scene';

export type MaskAsset = {
  overlay: HTMLCanvasElement;
  pickData: Uint8ClampedArray;
  pickW: number;
  pickH: number;
  /** Silhouette PNG data URL (white on transparent) for small chips. */
  thumb: string;
  hue: number;
};

const PICK_W = 256;
const THUMB_W = 96;

let packKey: string | null = null;
let assets: Record<string, MaskAsset> = {};
let surface: HTMLImageElement | null = null;
let surfaceLit: HTMLImageElement | null = null;
let version = 0;
const subs = new Set<() => void>();
const bump = () => {
  version++;
  subs.forEach((f) => f());
};

/** A w×h canvas with `img` drawn to fill it. */
function drawn(img: HTMLImageElement, w: number, h: number, opts?: CanvasRenderingContext2DSettings) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', opts)!;
  ctx.drawImage(img, 0, 0, w, h);
  return { canvas, ctx };
}

function build(img: HTMLImageElement, w: number, h: number, hue: number): MaskAsset {
  const { canvas: overlay, ctx: octx } = drawn(img, w, h);
  // Masks are opaque grayscale: move luminance into alpha before tinting.
  const od = octx.getImageData(0, 0, w, h);
  const d = od.data;
  for (let i = 0; i < d.length; i += 4) d[i + 3] = d[i];
  octx.putImageData(od, 0, 0);
  octx.globalCompositeOperation = 'source-in';
  octx.fillStyle = `hsl(${hue}, 85%, 62%)`;
  octx.fillRect(0, 0, w, h);

  const pickH = Math.max(1, Math.round((h / w) * PICK_W));
  const pickData = drawn(img, PICK_W, pickH, { willReadFrequently: true }).ctx.getImageData(0, 0, PICK_W, pickH).data;

  const th = Math.max(1, Math.round((h / w) * THUMB_W));
  const { canvas: t, ctx: tctx } = drawn(img, THUMB_W, th);
  const td = tctx.getImageData(0, 0, THUMB_W, th);
  for (let i = 0; i < td.data.length; i += 4) {
    const a = td.data[i];
    td.data[i] = td.data[i + 1] = td.data[i + 2] = 255;
    td.data[i + 3] = a;
  }
  tctx.putImageData(td, 0, 0);

  return { overlay, pickData, pickW: PICK_W, pickH, thumb: t.toDataURL(), hue };
}

/** One PNG of the pack, decoded. `tolerant`: a decode failure still returns the image. */
async function loadPng(path: string, tolerant = false): Promise<HTMLImageElement> {
  const img = new Image();
  img.src = `data:image/png;base64,${await readMaskPng(path)}`;
  await (tolerant ? img.decode().catch(() => {}) : img.decode());
  return img;
}

export function ensureMasks(pack: PackInfo | null) {
  if (!pack) return;
  const key = `${pack.pack_dir}|${pack.regions.map((r) => r.mask_path).join(',')}`;
  if (key === packKey) return;
  packKey = key;
  assets = {};
  surface = null;
  surfaceLit = null;
  bump();
  pack.regions.forEach(async (region, i) => {
    try {
      const img = await loadPng(region.mask_path, true);
      if (packKey !== key) return;
      assets[region.id] = build(img, pack.width, pack.height, hueForIndex(i));
      bump();
    } catch (e) {
      console.warn('mask load', region.id, e);
    }
  });
  // The photographed surface (pack.json `surface`, conventionally surface.png), and its bright crop.
  const photo = (file: string, put: (img: HTMLImageElement) => void) =>
    loadPng(file)
      .then((img) => {
        if (packKey !== key) return;
        put(img);
        bump();
      })
      .catch(() => {});
  photo('surface.png', (img) => (surface = img));
  if (pack.has_surface_lit) photo('surface_lit.png', (img) => (surfaceLit = img));
}

export function getMask(id: string): MaskAsset | undefined {
  return assets[id];
}
export function getSurface(lit = false): HTMLImageElement | null {
  return lit ? surfaceLit ?? surface : surface;
}

/** Re-render on mask/surface arrival. */
export function useMaskVersion(): number {
  const [, set] = useState(version);
  useEffect(() => {
    const f = () => set(version);
    subs.add(f);
    return () => {
      subs.delete(f);
    };
  }, []);
  return version;
}

/** Topmost region under a uv point. */
export function pickRegion(pack: PackInfo, u: number, v: number): string | null {
  const ordered = [...pack.regions].sort((a, b) => a.z - b.z);
  for (let i = ordered.length - 1; i >= 0; i--) {
    const a = assets[ordered[i].id];
    if (!a) continue;
    const px = Math.min(a.pickW - 1, Math.max(0, Math.floor(u * a.pickW)));
    const py = Math.min(a.pickH - 1, Math.max(0, Math.floor(v * a.pickH)));
    if (a.pickData[(py * a.pickW + px) * 4] > 32) return ordered[i].id;
  }
  return null;
}
