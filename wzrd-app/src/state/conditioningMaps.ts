// The open show's conditioning maps, for the inspector's map picker (a dial with
// `ui.picks: "map"`, LayerParams.tsx::MapRow).
//
// A `map` dial's value is a catalog index (library/conditioning_maps.json, append-only).
// The catalog is compiled in, exactly as the engine does (render-core/src/surface.rs
// `CATALOG_JSON`), so the app and the engine agree on every index. Which maps a show
// actually has comes from `<show>/conditioning/maps.json`; each map is
// `<show>/conditioning/<id>.png` (canvas-sized). Both are read through `mediaUrl`
// (Tauri asset protocol, or the devport's `/file` in a browser seat) and the PNGs
// are shrunk once into small data-URL thumbnails, cached per show.
//
// Refresh: the list reloads when the show or the pack changes, and the picker
// re-reads maps.json each time it opens (the hub rewrites it when a depth map
// lands). PNGs remade in place with an unchanged maps.json keep their old
// thumbnails until the pack reloads; no file watcher on purpose.

import { useEffect } from 'react';
import { create } from 'zustand';
import catalogJson from '../../../library/conditioning_maps.json';
import { mediaUrl } from '../api/hub';
import { prettify } from './scene';
import { useStore } from './store';

/** `show`: a slot the show fills with its own map (`"source": "show"` in the catalog,
 *  e.g. curated growth masks); its name comes from the show's maps.json `labels`. */
export type MapEntry = { id: string; index: number; what: string; label: string; show: boolean };

/** Short names for the picker; a map missing here shows its prettified id. */
const LABELS: Record<string, string> = {
  edges_canny: 'Edges',
  edges_direction: 'Edge direction',
  lineart_xdog: 'Line art',
  surface_soft: 'Soft surface',
  surface_mask: 'Surface mask',
  surface_pale: 'Pale stone',
  regions_color: 'Region colours',
  regions_outline: 'Region outlines',
  regions_distance: 'Region distance',
  depth_normals: 'Depth normals',
  depth_contours: 'Depth contours',
  depth_relief: 'Relief',
  surface_reflectance: 'Reflectance',
  growth_regions: 'Growth: per region',
  growth_wall: 'Growth: whole wall',
  growth_rise: 'Growth: rising',
};

export const MAP_CATALOG: MapEntry[] = (catalogJson as { id: string; index: number; what: string; source?: string }[])
  .map((e) => ({
    id: e.id,
    index: e.index,
    what: e.what,
    show: e.source === 'show',
    label: LABELS[e.id] ?? (e.source === 'show' ? `Show growth ${e.id.replace(/\D+/g, '')}` : prettify(e.id)),
  }))
  .sort((a, b) => a.index - b.index);

export const mapAt = (index: number): MapEntry | null => MAP_CATALOG.find((e) => e.index === index) ?? null;

type MapsState = {
  dir: string | null;
  /** Ids the show has (maps.json); `null` = unknown (no show, or the file can't be
   *  read from here): the picker then offers the whole catalog. */
  have: string[] | null;
  /** maps.json `labels`: the show's names for its own maps (slot id → name). */
  labels: Record<string, string>;
  /** maps.json as last read: a re-read only bumps `v` when it changed. */
  text: string | null;
  /** Bumped on every reload: thumbnails are keyed by it (and cache-bust the URL). */
  v: number;
  /** id → small data URL (or the full-size URL when the canvas can't read it);
   *  `null` = failed; absent = not made yet. */
  thumbs: Record<string, string | null>;
};

export const useShowMaps = create<MapsState>(() => ({ dir: null, have: null, labels: {}, text: null, v: 0, thumbs: {} }));

/** A map's name in the open show: the show's own label for a show slot. */
export const mapLabel = (m: MapEntry, labels: Record<string, string>): string => (m.show && labels[m.id]) || m.label;

const mapPath = (dir: string, file: string) => `${dir.replace(/\/+$/, '')}/conditioning/${file}`;

let loadedFor: { dir: string | null; pack: unknown } | null = null;
const pending = new Set<string>();

/** Re-read the show's maps.json. `pack` is only an identity: a new pack object (the
 *  pack reloaded) drops the thumbnails even when maps.json reads the same. */
export async function loadShowMaps(dir: string | null, pack: unknown, force = false): Promise<void> {
  const fresh = !loadedFor || loadedFor.dir !== dir || loadedFor.pack !== pack;
  if (!fresh && !force) return;
  loadedFor = { dir, pack };
  if (!dir) {
    useShowMaps.setState((s) => ({ dir: null, have: null, labels: {}, text: null, v: s.v + 1, thumbs: {} }));
    return;
  }
  let text: string | null = null;
  let have: string[] | null = null;
  let labels: Record<string, string> = {};
  try {
    const r = await fetch(withQuery(mediaUrl(mapPath(dir, 'maps.json')), `t=${Date.now()}`));
    if (r.ok) {
      text = await r.text();
      const index = JSON.parse(text);
      const ids = index?.maps;
      have = Array.isArray(ids) ? ids.filter((x: unknown): x is string => typeof x === 'string') : [];
      const named = index?.labels;
      if (named && typeof named === 'object') {
        labels = Object.fromEntries(Object.entries(named).filter((kv): kv is [string, string] => typeof kv[1] === 'string'));
      }
    } else if (r.status === 404 || r.status === 500) {
      // Not there (Tauri's asset protocol answers a missing file with 500): no maps yet.
      text = '';
      have = [];
    }
  } catch {
    // No way to read files from here (a browser seat without the shell): unknown.
  }
  if (loadedFor?.dir !== dir) return; // the show changed while reading
  const s = useShowMaps.getState();
  if (!fresh && s.dir === dir && s.text === text) return;
  pending.clear();
  useShowMaps.setState({ dir, have, labels, text, v: s.v + 1, thumbs: {} });
}

/** A cache-busting key on a media URL (its browser form already carries a query;
 *  Tauri's asset protocol reads only the path). */
const withQuery = (url: string, kv: string) => `${url}${url.includes('?') ? '&' : '?'}${kv}`;

/** Make `id`'s thumbnail if it isn't made or being made for the current show. */
export function ensureMapThumb(id: string) {
  const { dir, v, thumbs } = useShowMaps.getState();
  if (!dir || id in thumbs || pending.has(id)) return;
  pending.add(id);
  const url = withQuery(mediaUrl(mapPath(dir, `${id}.png`)), `v=${v}`);
  void shrink(url).then((thumb) => {
    pending.delete(id);
    const s = useShowMaps.getState();
    if (s.dir === dir && s.v === v) useShowMaps.setState({ thumbs: { ...s.thumbs, [id]: thumb } });
  });
}

/** A ~128 px wide data URL of the image; the URL itself when the canvas would be
 *  tainted (the <img> then decodes it full size); null when it doesn't load. */
function shrink(url: string): Promise<string | null> {
  const load = (cors: boolean) =>
    new Promise<HTMLImageElement>((ok, err) => {
      const img = new Image();
      if (cors) img.crossOrigin = 'anonymous';
      img.onload = () => ok(img);
      img.onerror = err;
      img.src = url;
    });
  return load(true)
    .then((img) => {
      const w = 128;
      const h = Math.max(1, Math.round((w * img.naturalHeight) / Math.max(1, img.naturalWidth)));
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d')!;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, w, h);
      try {
        return c.toDataURL('image/png');
      } catch {
        return url;
      }
    })
    .catch(() => load(false).then(() => url, () => null));
}

/** The open show's maps, kept loaded for the show and pack on screen. */
export function useConditioningMaps(): MapsState {
  const dir = useStore((s) => s.project?.dir ?? null);
  const pack = useStore((s) => s.pack);
  useEffect(() => {
    void loadShowMaps(dir, pack);
  }, [dir, pack]);
  return useShowMaps();
}
