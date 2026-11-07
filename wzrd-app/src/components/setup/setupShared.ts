// Non-component pieces the show-setup steps share (kept out of common.tsx so
// it exports only components — Fast Refresh): where a step's lock-in button
// portals to, the tweak key, and the stale-segmentation check.

import { createContext, useEffect, useState } from 'react';
import { libraryRecord } from '../../api/hub';
import type { ProjectInfo } from '../../api/project';

/** Where `StepCommit` lands: the wizard's footer. */
export const CommitSlot = createContext<HTMLElement | null>(null);

/** Same string = same tweaks: compared against what made the result on screen. */
export const tweakKey = (...parts: unknown[]) => JSON.stringify(parts);

export const STALE_SEGMENTATION =
  "The pinned segmentation map was made from a different crop than the Surface step's current run, so its regions won't line up. Generate new maps from this crop and pin one.";

/** The pinned segmentation map was rendered from something other than the
 *  pinned crop (the surface was re-cropped after it). Its record says what it
 *  was made from; a map with no such record (hand-picked, foreign) never warns. */
export function useStaleSegmentation(info: ProjectInfo): boolean {
  const mapId = info.assets.segmentation?.id ?? null;
  const crop = info.assets.surface_lit?.path ?? null;
  const [madeFrom, setMadeFrom] = useState<{ id: string; path: unknown } | null>(null);
  useEffect(() => {
    if (!mapId) return;
    let live = true;
    libraryRecord(mapId)
      .then((r) => live && setMadeFrom({ id: mapId, path: (r.record as any)?.args?.image_urls?.[0] }))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [mapId]);
  return !!crop && madeFrom?.id === mapId && typeof madeFrom.path === 'string' && madeFrom.path.startsWith('/') && madeFrom.path !== crop;
}
