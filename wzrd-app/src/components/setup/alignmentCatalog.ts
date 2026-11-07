// The alignment clip's map catalogue (the hub's, GET /api/surface/alignment),
// fetched once per session, and the pick lock-in sends. Kept out of
// AlignmentOptions.tsx so that file exports only components (Fast Refresh).

import { useEffect, useState } from 'react';
import { hubCall } from '../../api/hub';

export type AlignmentMap = { id: string; label: string; what: string; default: boolean };

let cached: AlignmentMap[] | null = null;
/** The catalogue once the picker has loaded it (null before). */
export const loadedCatalog = () => cached;

export function useAlignmentCatalog(): AlignmentMap[] | null {
  const [maps, setMaps] = useState(cached);
  useEffect(() => {
    if (cached) return;
    hubCall<{ maps: AlignmentMap[] }>('GET', '/api/surface/alignment')
      .then((r) => setMaps((cached = r.maps)))
      .catch((e) => console.warn('alignment maps:', e));
  }, []);
  return maps;
}

/** The maps lock-in should use: the saved pick (only ids the hub still knows), else its defaults. */
export function chosenMaps(choice: { maps: string[] | null }, catalog: AlignmentMap[] | null): string[] | undefined {
  if (!catalog) return choice.maps ?? undefined;
  const known = new Set(catalog.map((m) => m.id));
  const picked = choice.maps?.filter((m) => known.has(m));
  return picked?.length ? picked : catalog.filter((m) => m.default).map((m) => m.id);
}
