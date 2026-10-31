// The surface map — the photographed surface with its named regions, the
// primary visual of the Prepare room (spec §1: "the surface map is primary").
//
// Backdrop: the design composite on the photographed surface, with one
// "surface" slider (ui/SurfaceSlider.tsx, Prepare's own value) for how much
// the real wall shows through — 0 = pure light, higher = the engine's
// physical approximation (light reflected off the wall + the wall under room
// light). A dark ↔ lit slider picks the wall photo, anywhere between the
// darkened surface and the pack's bright crop. Regions paint in their own colour; the selected layer's
// regions glow, the hovered region gets a floating label.
//
// With the native underlay the engine composites the backdrop (full-rate,
// lossless — `PreviewParams.surface`) into a `<NativeSlot>` under the page, and
// the canvas only draws the region overlays, cleared transparent. Without it
// (browser, `WZRD_PREVIEW=window`) the canvas paints the photo and the
// ~15 fps JPEG feed itself.

import { useEffect, useMemo, useRef, useState } from 'react';
import { nativeUnderlay } from '../api/previewMode';
import { useAspectFit } from '../ui/useAspectFit';
import { usePreviewJpegDemand } from '../ui/usePreviewJpegDemand';
import type { PackInfo } from '../api/ipc';
import { getMask, getSurface, pickRegion, useMaskVersion } from '../state/masks';
import { prettify, regionName, regionsOf, selectorCovers, type Layer } from '../state/scene';
import { useStore } from '../state/store';
import { SurfaceLitSlider, SurfaceSlider, useSurfaceAmount, useSurfaceLit } from '../ui/SurfaceSlider';
import { NativeSlot } from './NativeSlot';

/** localStorage key for the "Show regions" switch (per machine). */
const REGIONS_KEY = 'wzrd.prepare.regions';

export function SurfaceMap({
  layers,
  onRegionClick,
  armed,
}: {
  layers: Layer[];
  onRegionClick: (regionId: string | null, shift?: boolean) => void;
  /** "Click a region to create a layer" mode — crosshair + hint. */
  armed?: boolean;
}) {
  const pack = useStore((s) => s.pack);
  const native = nativeUnderlay();
  // Underlay: the engine draws the light beneath — ignore JPEG frames
  // another consumer may be pulling.
  const preview = useStore((s) => (native ? null : s.preview));
  const selectedLayer = useStore((s) => s.selectedLayerId);
  const hoveredLayer = useStore((s) => s.hoveredLayerId);
  const selectedRegion = useStore((s) => s.selectedRegionId);
  const selectedGroup = useStore((s) => pack?.groups.find((g) => g.id === s.selectedGroupId) ?? null);
  const regionSet = useStore((s) => s.regionSet);
  const maskV = useMaskVersion();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [wrap, setWrap] = useState<HTMLDivElement | null>(null);
  const [hover, setHover] = useState<{ id: string; x: number; y: number } | null>(null);
  const [surface, setSurface] = useSurfaceAmount('prepare');
  const [surfaceLit, setSurfaceLit] = useSurfaceLit();
  const litAmount = pack?.has_surface_lit ? surfaceLit : 0;
  const [overlays, setOverlaysState] = useState(() => {
    try {
      return localStorage.getItem(REGIONS_KEY) !== '0';
    } catch {
      return true;
    }
  });
  const setOverlays = (on: boolean) => {
    setOverlaysState(on);
    try {
      localStorage.setItem(REGIONS_KEY, on ? '1' : '0');
    } catch {
      /* storage blocked — the toggle still works for this session */
    }
  };
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  usePreviewJpegDemand(!native);

  // Decode JPEG frames off the paint path.
  useEffect(() => {
    if (native || !preview) return;
    let cancelled = false;
    const im = new Image();
    im.src = `data:image/jpeg;base64,${preview.data_b64}`;
    im.decode()
      .then(() => !cancelled && setImg(im))
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [native, preview]);

  // Fit the canvas to the slot at pack aspect.
  const box = useAspectFit(wrap, pack ? pack.width / pack.height : 4 / 3);

  // The selected layer's regions glow, plus what a group edit is working on.
  const sel = useMemo(() => {
    const s = byLayer(layers, selectedLayer, pack);
    for (const id of [...(selectedGroup?.members ?? []), ...regionSet]) s.add(id);
    return s;
  }, [layers, selectedLayer, pack, selectedGroup, regionSet]);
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
    // Underlay: the engine draws the backdrop beneath; keep the canvas a hole.
    const dark = native ? null : getSurface();
    const lit = native ? null : getSurface(true);
    if (native) {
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
    if (!native && img) {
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
  }, [native, pack, img, native ? 0 : surface, native ? 0 : litAmount, overlays, sel, hot, selectedRegion, maskV]);

  if (!pack) return <div className="p-4 text-[12px] text-fg3">Waiting for the pack…</div>;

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
    <div className="flex flex-col h-full min-h-0">
      <div className="flex items-center gap-2 h-9 px-2 border-b border-line shrink-0">
        <SurfaceSlider view="prepare" value={surface} onChange={setSurface} className="w-40 shrink-0" />
        {pack.has_surface_lit ? (
          <SurfaceLitSlider value={surfaceLit} onChange={setSurfaceLit} className="w-40 shrink-0" />
        ) : (
          <span
            className="text-[10px] text-fg4 whitespace-nowrap"
            title="This pack was built without the bright crop. Build it again in Show setup → Regions to get the dark ↔ lit slider."
          >
            Dark only
          </span>
        )}
        <button
          role="switch"
          aria-checked={overlays}
          onClick={() => setOverlays(!overlays)}
          className={
            'h-[26px] pl-1.5 pr-2 rounded-md border flex items-center gap-1.5 text-[11px] ' +
            (overlays ? 'border-design/60 bg-design/10 text-fg' : 'border-line text-fg3 hover:text-fg hover:border-line2')
          }
          title={overlays ? 'Regions are tinted in their colours — click to hide' : 'Regions are hidden — click to tint each in its colour'}
        >
          <span
            className={
              'relative w-7 h-4 rounded-full transition-colors ' + (overlays ? 'bg-design' : 'bg-panel2 ring-1 ring-inset ring-line2')
            }
          >
            <span
              className={
                'absolute top-0.5 left-0.5 w-3 h-3 rounded-full shadow transition-transform ' +
                (overlays ? 'translate-x-3 bg-black' : 'translate-x-0 bg-fg3')
              }
            />
          </span>
          Show regions
          <span className={'num text-[9px] font-semibold w-5 ' + (overlays ? 'text-design' : 'text-fg4')}>{overlays ? 'ON' : 'OFF'}</span>
        </button>
        <div className="flex-1" />
        <span className="text-[10px] text-fg3">
          {pack.regions.length} regions · {pack.width}×{pack.height}
        </span>
      </div>
      <div
        ref={setWrap}
        className={'relative flex-1 min-h-0 flex items-center justify-center p-3 ' + (native ? '' : 'dim-grid')}
        // A click on the margin around the surface deselects (canvas clicks
        // bubble here too — only the wrapper itself counts).
        onClick={(e) => e.target === e.currentTarget && onRegionClick(null)}
      >
        <NativeSlot params={{ source: 'design', surface, surface_lit: litAmount }} className="relative" style={{ width: box.w, height: box.h }}>
          <canvas
            ref={canvasRef}
            className={'w-full h-full rounded-md ring-1 ring-line ' + (armed ? 'cursor-crosshair' : 'cursor-pointer')}
            onMouseMove={(e) => {
              const [u, v] = uvOf(e);
              const id = pickRegion(pack, u, v);
              const r = canvasRef.current!.getBoundingClientRect();
              setHover(id ? { id, x: e.clientX - r.left, y: e.clientY - r.top } : null);
            }}
            onMouseLeave={() => setHover(null)}
            onClick={(e) => {
              const [u, v] = uvOf(e);
              onRegionClick(pickRegion(pack, u, v), e.shiftKey);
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
                    : armed
                    ? 'click to create a layer here'
                    : c.length
                    ? `lit by ${c.map((b) => b.id).join(', ')}`
                    : 'dark — click to give it a layer';
                })()}
              </div>
            </div>
          )}
          {armed && (
            <div className="pointer-events-none absolute top-2 left-1/2 -translate-x-1/2 rounded-full bg-design text-black text-[11px] font-semibold px-3 py-1 shadow-lg">
              Click a region to give it a new layer
            </div>
          )}
        </NativeSlot>
      </div>
    </div>
  );
}

function byLayer(layers: Layer[], id: string | null, pack: PackInfo | null): Set<string> {
  const b = layers.find((x) => x.id === id);
  return new Set(regionsOf(b, pack).map((r) => r.id));
}
