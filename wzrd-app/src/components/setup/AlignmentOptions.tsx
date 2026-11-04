// Show setup, Surface step: lock-in's alignment clip. A switch plus which maps it
// cycles through; the catalogue (ids, labels, what each is for, the defaults) is
// the hub's (`wzrd/align_aids.py`, GET /api/surface/alignment), so the two never
// drift. The choice is per machine (`state/setup.ts::setAlignmentChoice`).
//
// Each map has a thumbnail of how it lands on this show's facade (the wall
// model, POST /api/surface/alignment/previews, cached per crop); a click opens
// them full-screen, ← → steps through, and the top bar carries the same checkbox.

import { useEffect, useState } from 'react';
import { hubCall, mediaUrl } from '../../api/hub';
import { setAlignmentChoice, useSetup } from '../../state/setup';
import { Lightbox } from '../../ui/media/Lightbox';
import type { MediaRef } from '../../ui/media/types';

export type AlignmentMap = { id: string; label: string; what: string; default: boolean };

/** Seconds each map holds + fades (wzrd/align_aids.py HOLD_SECONDS + FADE_SECONDS). */
const SECONDS_PER_MAP = 4;

let cached: AlignmentMap[] | null = null;
/** The catalogue once the picker has loaded it (null before). */
export const loadedCatalog = () => cached;

function useAlignmentCatalog(): AlignmentMap[] | null {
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

/** Each map simulated on the wall under the crop `lit` (+ its darkened `dark`): id → image path. */
function usePreviews(lit: string | undefined, dark: string | undefined): { paths: Record<string, string> | null; error: string | null } {
  const [state, setState] = useState<{ key: string; paths: Record<string, string> | null; error: string | null } | null>(null);
  const key = `${lit}|${dark}`;
  useEffect(() => {
    if (!lit) return;
    let live = true;
    hubCall<{ maps: { id: string; path: string }[] }>('POST', '/api/surface/alignment/previews', { lit, dark })
      .then((r) => live && setState({ key, paths: Object.fromEntries(r.maps.map((m) => [m.id, m.path])), error: null }))
      .catch((e) => live && setState({ key, paths: null, error: String(e) }));
    return () => {
      live = false;
    };
  }, [key]);
  return state?.key === key ? state : { paths: null, error: null };
}

/** `lit` / `dark`: the crop on screen (its lit + darkened files), for the previews. */
export function AlignmentOptions({ lit, dark }: { lit?: string; dark?: string }) {
  const choice = useSetup((s) => s.alignment);
  const catalog = useAlignmentCatalog();
  const { paths, error } = usePreviews(lit, dark);
  const [open, setOpen] = useState<number | null>(null);
  const picked = new Set(chosenMaps(choice, catalog) ?? []);
  const toggle = (id: string) => {
    const next = catalog!.map((m) => m.id).filter((m) => (m === id ? !picked.has(m) : picked.has(m)));
    if (next.length) setAlignmentChoice({ maps: next });
  };
  const shown = catalog?.filter((m) => paths?.[m.id]) ?? [];
  const refs: MediaRef[] = shown.map((m) => ({ path: paths![m.id], name: m.label, kind: 'image' }));
  const mapOf = (ref: MediaRef) => shown.find((m) => paths![m.id] === ref.path);
  return (
    <div className="flex flex-col gap-1.5 pt-2 border-t border-line">
      <label className="flex items-start gap-2 cursor-pointer">
        <input
          type="checkbox"
          checked={choice.on}
          onChange={(e) => setAlignmentChoice({ on: e.target.checked })}
          className="mt-[2px] accent-[rgb(var(--deck))]"
        />
        <span className="text-[11px] leading-snug">
          <span className="block font-medium">Make an alignment clip</span>
          <span className="block text-fg3">
            On lock-in, render a loop of these maps of the crop in the background and put it on the deck's Full frame row: play it to line the projector up with the wall.
          </span>
        </span>
      </label>
      {choice.on && (
        <div className="flex flex-col gap-0.5 pl-5">
          {!catalog && <span className="text-[10px] text-fg4">Loading the maps…</span>}
          {catalog?.map((m) => (
            <div key={m.id} className="flex items-center gap-2 text-[11px]" title={m.what}>
              <input
                type="checkbox"
                checked={picked.has(m.id)}
                disabled={picked.has(m.id) && picked.size === 1}
                onChange={() => toggle(m.id)}
                className="accent-[rgb(var(--deck))] cursor-pointer"
              />
              <button
                className={
                  'shrink-0 w-[72px] aspect-video rounded-[3px] overflow-hidden bg-black border ' +
                  (picked.has(m.id) ? 'border-deck/70' : 'border-line opacity-70 hover:opacity-100')
                }
                onClick={() => paths?.[m.id] && setOpen(shown.indexOf(m))}
                disabled={!paths?.[m.id]}
                title={`${m.what}\n(click: full-screen, ← → to compare)`}
              >
                {paths?.[m.id] ? (
                  <img src={mediaUrl(paths[m.id])} className="w-full h-full object-cover" draggable={false} />
                ) : (
                  <span className="block w-full h-full animate-pulse bg-raised" />
                )}
              </button>
              <span
                className={'cursor-pointer ' + (picked.has(m.id) ? 'text-fg' : 'text-fg3')}
                onClick={() => !(picked.has(m.id) && picked.size === 1) && toggle(m.id)}
              >
                {m.label}
              </span>
            </div>
          ))}
          {error && <span className="text-[10px] text-amber">Previews unavailable: {error}</span>}
          {catalog && (
            <span className="text-[10px] text-fg4 pt-0.5">
              {picked.size} map{picked.size === 1 ? '' : 's'} · {picked.size * SECONDS_PER_MAP} s loop · hover a map for what it shows
            </span>
          )}
          {catalog && (
            <button
              className="self-start text-[10px] text-fg3 hover:text-fg underline"
              onClick={() => setAlignmentChoice({ maps: null })}
            >
              Default maps
            </button>
          )}
        </div>
      )}
      {open != null && refs.length > 0 && (
        <Lightbox
          items={refs}
          index={open}
          onIndex={setOpen}
          onClose={() => setOpen(null)}
          bigName
          actions={(ref) => {
            const m = mapOf(ref);
            if (!m) return null;
            const on = picked.has(m.id);
            return (
              <>
                <span className="text-[10px] text-fg3 max-w-[420px] truncate" title={m.what}>
                  {m.what} · simulated on this wall
                </span>
                <label className="flex items-center gap-1.5 h-6 px-2 rounded-md border border-line text-[11px] text-fg cursor-pointer">
                  <input
                    type="checkbox"
                    checked={on}
                    disabled={on && picked.size === 1}
                    onChange={() => toggle(m.id)}
                    className="accent-[rgb(var(--deck))]"
                  />
                  In the loop
                </label>
              </>
            );
          }}
        />
      )}
    </div>
  );
}
