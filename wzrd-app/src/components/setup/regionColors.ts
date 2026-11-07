// The Regions step's region colours: the fallback palette, a new region's
// colour (the one furthest from every colour in use) and hex → RGB. Shared by
// RegionCard, RegionMap and RegionsStep; kept out of the component files (Fast Refresh).

import type { ExtractedRegion } from '../../api/project';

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
