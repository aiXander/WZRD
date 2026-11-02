// The stage: the big image at the top of both show rooms. One component that
// stays mounted across Design ⇄ Live, so the image, its frame and its header
// controls hold their exact place when you change rooms; only the picture and
// the frame's colour change. Controls common to both rooms come first, in a fixed
// order at fixed widths; what only one room has sits after them.
//
//   Design  the draft, on the photographed wall. Regions are tinted (a per-room
//           switch) and clicking one aims the inspector.
//   Live    the wall itself. Regions are off by default; on, a click aims the dials.
//
// The picture: the native preview under the page (`<NativeSlot>`, lossless, full
// rate). In a plain browser, Design's canvas paints the JPEG feed and Live shows
// it as an image (the JPEG `preview` channel is always the design composite, so
// the browser seat's Live monitor isn't the wall). In `WZRD_PREVIEW=window` the
// child window covers Live's monitor, so nothing draws over it there.

import { useState } from 'react';
import { nativeUnderlay, previewMode } from '../api/previewMode';
import type { Layer } from '../state/scene';
import { useStore } from '../state/store';
import { SurfaceLitSlider, SurfaceSlider, useSurfaceAmount, useSurfaceLit } from '../ui/SurfaceSlider';
import { useAspectFit } from '../ui/useAspectFit';
import { usePreviewJpegDemand } from '../ui/usePreviewJpegDemand';
import { NativeSlot } from './NativeSlot';
import { SurfaceMap } from './SurfaceMap';

type Room = 'design' | 'live';

// The Design room keeps the key from when it was called Prepare.
const REGIONS_KEY: Record<Room, string> = { design: 'wzrd.prepare.regions', live: 'wzrd.live.regions' };
const REGIONS_DEFAULT: Record<Room, boolean> = { design: true, live: false };

function readRegions(room: Room): boolean {
  try {
    const v = localStorage.getItem(REGIONS_KEY[room]);
    return v == null ? REGIONS_DEFAULT[room] : v !== '0';
  } catch {
    return REGIONS_DEFAULT[room];
  }
}

const COPY: Record<Room, { tag: string; line: string }> = {
  design: { tag: 'DESIGN', line: 'Draft: the crowd can’t see this' },
  live: { tag: 'LIVE', line: 'What the wall shows now' },
};

export function Stage({
  room,
  layers,
  onRegionClick,
  tools,
  overlay,
}: {
  room: Room;
  /** The room's leg's layers, for what the map highlights. */
  layers: Layer[];
  onRegionClick: (regionId: string | null, shift?: boolean) => void;
  /** Room controls, just left of the header's right end. */
  tools?: React.ReactNode;
  /** Floats over the surface (positions itself). */
  overlay?: React.ReactNode;
}) {
  const pack = useStore((s) => s.pack);
  const [wrap, setWrap] = useState<HTMLDivElement | null>(null);
  const box = useAspectFit(wrap, pack ? pack.width / pack.height : 16 / 9);
  const [surface, setSurface] = useSurfaceAmount(room);
  const [surfaceLit, setSurfaceLit] = useSurfaceLit(room);
  const litAmount = pack?.has_surface_lit ? surfaceLit : 0;
  const [regions, setRegionsState] = useState<Record<Room, boolean>>(() => ({ design: readRegions('design'), live: readRegions('live') }));
  const overlays = regions[room];
  const setOverlays = (on: boolean) => {
    setRegionsState((r) => ({ ...r, [room]: on }));
    try {
      localStorage.setItem(REGIONS_KEY[room], on ? '1' : '0');
    } catch {
      /* storage blocked — the switch still works this session */
    }
  };
  const native = room === 'live' ? previewMode() !== 'none' : nativeUnderlay();
  // A click on the surface only means something where it can aim something.
  const interactive = room === 'design' || overlays;

  return (
    <section
      data-anchor="stage"
      className={'flex flex-col min-h-0 min-w-0 rounded-lg overflow-hidden border-2 ' + (room === 'live' ? 'border-live/80' : 'border-design/60')}
    >
      <div className="flex items-center gap-2 h-9 px-2 shrink-0 bg-panel border-b border-line">
        <span
          data-anchor="stage-tag"
          className={
            'w-[58px] shrink-0 text-center text-[10px] font-bold tracking-[0.14em] rounded-sm py-[2px] ' +
            (room === 'live' ? 'bg-live text-white' : 'bg-design text-black')
          }
        >
          {COPY[room].tag}
        </span>
        <div data-anchor="stage-surface" className="w-36 shrink-0">
          <SurfaceSlider view={room} value={surface} onChange={setSurface} />
        </div>
        <div data-anchor="stage-lit" className="w-36 shrink-0">
          {pack?.has_surface_lit ? (
            <SurfaceLitSlider view={room} value={surfaceLit} onChange={setSurfaceLit} />
          ) : (
            <span
              className="text-[10px] text-fg4 whitespace-nowrap"
              title="This pack was built without the bright crop. Build it again in Show setup → Regions to get the dark ↔ lit slider."
            >
              Dark only
            </span>
          )}
        </div>
        <button
          role="switch"
          aria-checked={overlays}
          data-anchor="stage-regions"
          onClick={() => setOverlays(!overlays)}
          className={
            'h-[26px] pl-1.5 pr-2 shrink-0 rounded-md border flex items-center gap-1.5 text-[11px] ' +
            // The child window of `WZRD_PREVIEW=window` covers Live's canvas: nothing to show.
            (room === 'live' && previewMode() === 'window' ? 'invisible ' : '') +
            (overlays ? 'border-deck/60 bg-deck/10 text-fg' : 'border-line text-fg3 hover:text-fg hover:border-line2')
          }
          title={overlays ? 'Regions are tinted in their colours — click to hide' : 'Regions are hidden — click to tint each in its colour'}
        >
          <span className={'relative w-7 h-4 rounded-full transition-colors ' + (overlays ? 'bg-deck' : 'bg-panel2 ring-1 ring-inset ring-line2')}>
            <span
              className={
                'absolute top-0.5 left-0.5 w-3 h-3 rounded-full shadow transition-transform ' +
                (overlays ? 'translate-x-3 bg-black' : 'translate-x-0 bg-fg3')
              }
            />
          </span>
          Regions
        </button>
        <span className="flex-1 min-w-0 truncate pl-1 text-[11px] text-fg3">{COPY[room].line}</span>
        {tools}
        {pack && (
          <span data-anchor="stage-meta" className="shrink-0 w-[118px] text-right num text-[10px] text-fg3 whitespace-nowrap">
            {pack.regions.length} regions · {pack.width}×{pack.height}
          </span>
        )}
      </div>
      <div
        ref={setWrap}
        className={'relative flex-1 min-h-0 flex items-center justify-center p-1.5 ' + (native ? '' : 'dim-grid')}
        // A click on the margin around the surface deselects (canvas clicks
        // bubble here too — only the wrapper itself counts).
        onClick={(e) => e.target === e.currentTarget && interactive && onRegionClick(null)}
      >
        <NativeSlot
          native={native}
          params={{ source: room, surface, surface_lit: litAmount }}
          className={'relative ' + (interactive ? '' : '[&_canvas]:pointer-events-none')}
          style={{ width: box.w, height: box.h }}
        >
          <div data-anchor="stage-image" className="absolute inset-0" />
          {!pack && <div className="absolute inset-0 p-4 text-[12px] text-fg3">Waiting for the pack…</div>}
          {room === 'live' && !native && <JpegFeed />}
          <SurfaceMap
            layers={layers}
            onRegionClick={onRegionClick}
            overlay={overlay}
            overlays={overlays}
            paint={room === 'design' && !native}
            surface={surface}
            litAmount={litAmount}
            authoring={room === 'design'}
          />
        </NativeSlot>
      </div>
    </section>
  );
}

/** The ~15 fps JPEG `preview` channel (always the design composite). */
function JpegFeed() {
  const preview = useStore((s) => s.preview);
  usePreviewJpegDemand(true);
  if (!preview) return <span className="absolute inset-0 flex items-center justify-center text-2xs text-fg4">no preview frames</span>;
  return <img alt="" draggable={false} className="absolute inset-0 w-full h-full object-contain" src={`data:image/jpeg;base64,${preview.data_b64}`} />;
}
