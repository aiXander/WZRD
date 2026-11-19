// The stage: the big image at the top of the Show room. It follows the aim
// (show-room D3): a CUE shows PREVIEW, a FIRE shows WALL, and a pin in the header
// holds it on one (Show.tsx). One component, so the image, its frame and its header
// controls hold their exact place when the view flips; only the picture and the
// frame's colour change. The controls sit in a header row, or in one left column
// when the picture is height-bound in a wide stage (a 16:9 wall): `useSideControls`.
//
//   PREVIEW  the draft (the wall + your cues), on the photographed wall. Regions are
//            tinted (a per-view switch) and clicking one aims the FX stack.
//   WALL     the wall itself. Regions are off by default; on, a click aims the dials.
//
// The picture: the native preview under the page (`<NativeSlot>`, lossless, full
// rate). In a plain browser, PREVIEW's canvas paints the JPEG feed and WALL shows
// it as an image (the JPEG `preview` channel is always the design composite, so
// the browser seat's WALL monitor isn't the wall). In `WZRD_PREVIEW=window` the
// child window covers the WALL monitor, so nothing draws over it there.

import { useLayoutEffect, useState } from 'react';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';
import { nativeUnderlay, previewMode } from '../api/previewMode';
import type { Layer } from '../state/scene';
import { useStore } from '../state/store';
import { SurfaceLitSlider, SurfaceSlider, useSurfaceAmount, useSurfaceLit } from '../ui/SurfaceSlider';
import { useAspectFit } from '../ui/useAspectFit';
import { usePreviewJpegDemand } from '../ui/usePreviewJpegDemand';
import { NativeSlot } from './NativeSlot';
import { SurfaceMap } from './SurfaceMap';

/** The leg the stage shows: the draft (PREVIEW) or the wall. */
type Room = 'design' | 'live';

// The views keep the keys from when they were rooms (Design was called Prepare).
const REGIONS_KEY: Record<Room, string> = { design: 'wzrd.prepare.regions', live: 'wzrd.live.regions' };
const onOff = oneOf('0', '1');

const COPY: Record<Room, { tag: string }> = {
  design: { tag: 'PREVIEW' },
  live: { tag: 'WALL' },
};

export function Stage({
  room,
  layers,
  onRegionClick,
  tools,
  overlay,
  picking = false,
}: {
  room: Room;
  /** The shown leg's layers, for what the map highlights. */
  layers: Layer[];
  onRegionClick: (regionId: string | null, shift?: boolean, at?: { x: number; y: number }) => void;
  /** View controls, just left of the header's right end. */
  tools?: React.ReactNode;
  /** Floats over the surface (positions itself). */
  overlay?: React.ReactNode;
  /** "+ New layer" is open: a click ticks a region on any view. */
  picking?: boolean;
}) {
  const pack = useStore((s) => s.pack);
  const [wrap, setWrap] = useState<HTMLDivElement | null>(null);
  const [section, setSection] = useState<HTMLElement | null>(null);
  const aspect = pack ? pack.width / pack.height : 16 / 9;
  const box = useAspectFit(wrap, aspect);
  const side = useSideControls(section, aspect);
  const [surface, setSurface] = useSurfaceAmount(room);
  const [surfaceLit, setSurfaceLit] = useSurfaceLit(room);
  const litAmount = pack?.has_surface_lit ? surfaceLit : 0;
  // Regions tinted, per view: on by default on PREVIEW, off on WALL.
  const regions = {
    design: useStoredChoice(REGIONS_KEY.design, '1', onOff),
    live: useStoredChoice(REGIONS_KEY.live, '0', onOff),
  };
  const overlays = regions[room][0] === '1';
  const setOverlays = (on: boolean) => regions[room][1](on ? '1' : '0');
  const native = room === 'live' ? previewMode() !== 'none' : nativeUnderlay();
  // A click on the surface only means something where it can aim something.
  const interactive = room === 'design' || overlays || picking;

  const tag = (
    <span
      data-anchor="stage-tag"
      className={
        'shrink-0 text-center text-[10px] font-bold tracking-[0.14em] rounded-sm py-[2px] ' +
        (side ? 'w-full ' : 'w-[58px] ') +
        (room === 'live' ? 'bg-live text-white' : 'bg-design text-black')
      }
    >
      {COPY[room].tag}
    </span>
  );
  const sliders = (
    <>
      <div data-anchor="stage-surface" className={side ? 'w-full' : 'w-36 shrink-0'}>
        <SurfaceSlider view={room} value={surface} onChange={setSurface} />
      </div>
      <div data-anchor="stage-lit" className={side ? 'w-full' : 'w-36 shrink-0'}>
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
    </>
  );
  const regionsSwitch = (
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
  );
  const meta = pack && (
    <span data-anchor="stage-meta" className={'shrink-0 num text-[10px] text-fg3 whitespace-nowrap ' + (side ? '' : 'w-[118px] text-right')}>
      {pack.regions.length} regions · {pack.width}×{pack.height}
    </span>
  );
  const surfaceArea = (
    <div
      ref={setWrap}
      className={'relative flex-1 min-h-0 min-w-0 flex items-center justify-center p-1.5 ' + (native ? '' : 'dim-grid')}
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
  );

  return (
    <section
      ref={setSection}
      data-anchor="stage"
      className={
        'flex min-h-0 min-w-0 rounded-lg overflow-hidden border ' +
        (side ? 'flex-row ' : 'flex-col ') +
        (room === 'live' ? 'border-live/35' : 'border-design/30')
      }
    >
      {side ? (
        <>
          <div className="flex flex-col gap-2 p-2 shrink-0 bg-panel border-r border-line" style={{ width: SIDE_W }}>
            {tag}
            {sliders}
            {regionsSwitch}
            <div className="flex flex-wrap items-center gap-1">{tools}</div>
            <span className="flex-1" />
            {meta}
          </div>
          {surfaceArea}
        </>
      ) : (
        <>
          <div className="flex items-center gap-2 h-9 px-2 shrink-0 bg-panel border-b border-line">
            {tag}
            {sliders}
            {regionsSwitch}
            <span className="flex-1" />
            {tools}
            {meta}
          </div>
          {surfaceArea}
        </>
      )}
    </section>
  );
}

/** The side column's width, when the controls sit beside the picture. */
const SIDE_W = 156;
/** The header row's height, when they sit above it. */
const HEADER_H = 36;

/** True when the controls belong beside the picture: a wide stage around a
 *  height-bound picture (a 16:9 wall on a wide screen) gets more picture from a
 *  left column than from a header row. Measures the section, whose size doesn't depend
 *  on the choice, so it can't flip-flop. */
function useSideControls(el: HTMLElement | null, aspect: number) {
  const [side, setSide] = useState(false);
  useLayoutEffect(() => {
    if (!el) return;
    const decide = () => {
      const { width: w, height: h } = el.getBoundingClientRect();
      const pad = 12;
      const top = Math.min(h - HEADER_H - pad, (w - pad) / aspect);
      const beside = Math.min(h - pad, (w - SIDE_W - pad) / aspect);
      setSide(beside > top + 8);
    };
    decide();
    const ro = new ResizeObserver(decide);
    ro.observe(el);
    return () => ro.disconnect();
  }, [el, aspect]);
  return side;
}

/** The deck's floor when the stage fits its picture: tabs + about three rows. */
const DECK_MIN = 240;

/** The stage height (px) at which the picture fills the width beside the control
 *  column, for a column of `el`'s size holding the stage over the deck: no dead
 *  margin left or right of a 16:9 wall. Capped so the deck keeps `DECK_MIN`. Show
 *  uses it as the stage pane's default size (a drag overrides it). */
export function useStageFit(el: HTMLElement | null, aspect: number): number | null {
  const [fit, setFit] = useState<number | null>(null);
  useLayoutEffect(() => {
    if (!el) return;
    const measure = () => {
      const { width: w, height: h } = el.getBoundingClientRect();
      const chrome = 14; // the picture's padding (p-1.5) + the section border
      const want = Math.round((w - SIDE_W - chrome) / aspect + chrome);
      setFit(Math.max(200, Math.min(want, h - DECK_MIN - 8)));
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [el, aspect]);
  return fit;
}

/** The ~15 fps JPEG `preview` channel (always the design composite). */
function JpegFeed() {
  const preview = useStore((s) => s.preview);
  usePreviewJpegDemand(true);
  if (!preview) return <span className="absolute inset-0 flex items-center justify-center text-2xs text-fg4">no preview frames</span>;
  return <img alt="" draggable={false} className="absolute inset-0 w-full h-full object-contain" src={`data:image/jpeg;base64,${preview.data_b64}`} />;
}
