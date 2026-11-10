// The surface map: the canvas over the stage's image. Regions paint in their own
// colour, the selected layer's regions glow, the hovered region gets a floating
// label. `components/Stage.tsx` owns the frame, the header and the native slot.
//
// With the native underlay the engine composites the backdrop (full-rate,
// lossless — `PreviewParams.surface`) under the page, and this canvas only draws
// the region overlays, cleared transparent. Without it (browser,
// `WZRD_PREVIEW=window`) the stage's PREVIEW canvas paints the photo and the ~15 fps
// JPEG feed itself (`paint`).

import { useEffect, useMemo, useRef, useState } from 'react';
import { usePreviewJpegDemand } from '../ui/usePreviewJpegDemand';
import type { PackInfo } from '../api/ipc';
import { getMask, getSurface, pickRegion, useMaskVersion } from '../state/masks';
import { prettify, regionName, regionsOf, selectorCovers, type Layer } from '../state/scene';
import { useLayerNames } from '../state/decks';
import { useStore } from '../state/store';

export function SurfaceMap({
  layers,
  onRegionClick,
  overlay,
  overlays,
  paint,
  surface,
  litAmount,
  authoring,
}: {
  layers: Layer[];
  /** `at`: where the click landed (client px), for a popover there. */
  onRegionClick: (regionId: string | null, shift?: boolean, at?: { x: number; y: number }) => void;
  /** Floats over the surface (positions itself). */
  overlay?: React.ReactNode;
  /** The "Show regions" switch: tint each region. */
  overlays: boolean;
  /** No native image underneath: paint the backdrop into this canvas. */
  paint: boolean;
  /** The wall simulation, for the `paint` fallback only. */
  surface: number;
  litAmount: number;
  /** The draft (PREVIEW) view: selections show and a click on a dark region can light it. */
  authoring: boolean;
}) {
  const pack = useStore((s) => s.pack);
  // Native image underneath: ignore JPEG frames another consumer may be pulling.
  const preview = useStore((s) => (paint ? s.preview : null));
  const selectedLayer = useStore((s) => s.selectedLayerId);
  const hoveredLayer = useStore((s) => s.hoveredLayerId);
  const selectedRegion = useStore((s) => (authoring ? s.selectedRegionId : null));
  const selectedGroup = useStore((s) => (authoring ? pack?.groups.find((g) => g.id === s.selectedGroupId) ?? null : null));
  const regionSet = useStore((s) => s.regionSet);
  const nameOf = useLayerNames();
  const maskV = useMaskVersion();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hover, setHover] = useState<{ id: string; x: number; y: number } | null>(null);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  usePreviewJpegDemand(paint);

  // Decode JPEG frames off the paint path.
  useEffect(() => {
    if (!paint || !preview) return;
    let cancelled = false;
    const im = new Image();
    im.src = `data:image/jpeg;base64,${preview.data_b64}`;
    im.decode()
      .then(() => !cancelled && setImg(im))
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [paint, preview]);

  // The selected layer's regions glow, plus what a group edit is working on.
  const sel = useMemo(() => {
    const s = byLayer(layers, selectedLayer, pack);
    for (const id of [...(selectedGroup?.members ?? []), ...(authoring ? regionSet : [])]) s.add(id);
    return s;
  }, [layers, selectedLayer, pack, selectedGroup, regionSet, authoring]);
  // Keyed on the hovered *region*, not the hover object: the tooltip moves
  // with every mousemove, the pack-res canvas only redraws when the region
  // under the pointer changes.
  const hoverId = hover?.id ?? null;
  const hot = useMemo(() => {
    const s = byLayer(layers, hoveredLayer, pack);
    if (hoverId) s.add(hoverId);
    return s;
  }, [layers, hoveredLayer, hoverId, pack]);

  useEffect(() => {
    const c = canvasRef.current;
    if (!c || !pack) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    if (c.width !== pack.width || c.height !== pack.height) {
      c.width = pack.width;
      c.height = pack.height;
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    // Something else draws the backdrop beneath: keep the canvas a hole.
    const dark = paint ? getSurface() : null;
    const lit = paint ? getSurface(true) : null;
    if (!paint) {
      ctx.clearRect(0, 0, pack.width, pack.height);
    } else {
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, pack.width, pack.height);
    }
    // Browser fallback: a rough canvas stand-in for the engine's model.
    if (dark && surface > 0) {
      ctx.globalAlpha = 0.6 * surface;
      ctx.drawImage(dark, 0, 0, pack.width, pack.height);
    }
    if (lit && surface > 0 && litAmount > 0) {
      ctx.globalAlpha = 0.6 * surface * litAmount;
      ctx.drawImage(lit, 0, 0, pack.width, pack.height);
    }
    if (paint && img) {
      // Light adds onto the surface — exactly what the projector does.
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = surface > 0 ? 'lighter' : 'source-over';
      ctx.drawImage(img, 0, 0, pack.width, pack.height);
      ctx.globalCompositeOperation = 'source-over';
    }
    if (overlays) {
      const any = sel.size > 0 || hot.size > 0 || !!selectedRegion;
      const tier = (id: string) => (hot.has(id) ? 2 : sel.has(id) || id === selectedRegion ? 1 : 0);
      const alpha = [any ? 0.08 : 0.2, 0.5, 0.7];
      for (const t of [0, 1, 2]) {
        for (const r of pack.regions) {
          if (tier(r.id) !== t) continue;
          const m = getMask(r.id);
          if (!m) continue;
          ctx.globalAlpha = alpha[t];
          ctx.drawImage(m.overlay, 0, 0);
        }
      }
      ctx.globalAlpha = 1;
    }
    // The photo sliders only reach this canvas in the browser fallback: under
    // the native underlay, moving them must not redraw the overlays.
  }, [paint, pack, img, paint ? surface : 0, paint ? litAmount : 0, overlays, sel, hot, selectedRegion, maskV]);

  if (!pack) return null;

  const uvOf = (e: React.MouseEvent) => {
    const r = canvasRef.current!.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height] as const;
  };
  const coveredBy = (id: string) =>
    layers.filter((b) => {
      const r = pack.regions.find((x) => x.id === id);
      return r && selectorCovers(b.select, pack, r);
    });

  return (
    <>
          <canvas
            ref={canvasRef}
            className="absolute inset-0 w-full h-full rounded-md ring-1 ring-line cursor-pointer"
            onMouseMove={(e) => {
              const [u, v] = uvOf(e);
              const id = pickRegion(pack, u, v);
              const r = canvasRef.current!.getBoundingClientRect();
              setHover(id ? { id, x: e.clientX - r.left, y: e.clientY - r.top } : null);
            }}
            onMouseLeave={() => setHover(null)}
            onClick={(e) => {
              const [u, v] = uvOf(e);
              onRegionClick(pickRegion(pack, u, v), e.shiftKey, { x: e.clientX, y: e.clientY });
            }}
          />
          {hover && (
            <div
              className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-[calc(100%+12px)] whitespace-nowrap rounded-md border border-line2 bg-raised/95 px-2 py-1 shadow-xl"
              style={{ left: hover.x, top: hover.y }}
            >
              <div className="text-[12px] font-medium">{regionName(pack, hover.id)}</div>
              <div className="text-[10px] text-fg3">
                {(() => {
                  const c = coveredBy(hover.id);
                  return selectedGroup
                    ? `⇧-click: ${selectedGroup.members.includes(hover.id) ? 'remove from' : 'add to'} ${prettify(selectedGroup.id)}`
                    : c.length
                    ? `lit by ${c.map((b) => nameOf(b.id)).join(', ')}`
                    : authoring
                    ? 'dark — click to give it a layer'
                    : 'dark on the wall';
                })()}
              </div>
            </div>
          )}
          {overlay}
    </>
  );
}

function byLayer(layers: Layer[], id: string | null, pack: PackInfo | null): Set<string> {
  const b = layers.find((x) => x.id === id);
  return new Set(regionsOf(b, pack).map((r) => r.id));
}
