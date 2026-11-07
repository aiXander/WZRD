// Studio's folder grid id + how many columns it lays out right now (arrow ↑↓
// steps a row, in the grid and the Lightbox over it). Outside MediaGrid.tsx so
// that file exports only components (Fast Refresh).

export const GRID_ID = 'studio-grid';

/** Columns the grid lays out right now (arrow ↑↓ step). */
export function gridColumns(): number {
  const el = document.getElementById(GRID_ID);
  if (!el) return 1;
  const cols = getComputedStyle(el).gridTemplateColumns.split(' ').filter(Boolean).length;
  return Math.max(1, cols);
}
