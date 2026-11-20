// Studio's preview monitor (S10, Resolume-style): the selected item plays
// in one place.
// - HAP / DXV → natively: the engine decodes it into the `studio` underlay slot
//   (`preview.file`, P1) — no leg renders for it, LIVE is untouched.
// - mp4 / webm → the webview's <video> (WebKit decodes H.264 in hardware).
// - stills → <img>.
// - HAP / DXV DXT1 (`codec` hap | dxv) → the native slot under the webview
//   (`preview.file`), or the thumbnail where there is no underlay.
// - anything else (a `dxv_other`, …) → its thumbnail + "Make playable to preview".
// Closing (unmount, or nothing selected) releases the engine's decode
// thread: `preview.file null`, and the slot leaving file mode drops it too.
// Under the picture sits a fixed timeline row (`ScrubBar`): play / pause, a track
// with a big knob on the playhead, and the time, always shown (no hover states, so
// it's a sure hit mid-show). Pressing anywhere on the track jumps there; dragging
// holds each frame under the cursor and plays on from the release point (unless it
// was paused). The row stays (empty) for stills, so the panels below never jump
// when the selection changes. A `<video>` is driven directly; the native slot through the
// engine's `preview.seek`, with the position counted here from the open reply
// (the engine's playhead is the same clock: seconds since open × rate, looping).
// A tiny rate slider in the top right (`RateSlider`, 0.5–10×, log scale, remembered
// per browser, double-click → 1×) sets how fast a natively played clip runs:
// `preview.seek`'s `rate` (sent once after each open, since the engine opens every
// file at 1×). It shows only in native mode: an mp4 / webm `<video>` always plays at
// 1× (a `playbackRate` ≠ 1 left WebKit's player bugged), so make it playable
// to preview it at speed.

import { useEffect, useMemo, useRef, useState } from 'react';
import { mediaUrl, type LibraryItem } from '../../api/hub';
import { previewFile, previewSeek } from '../../api/ipc';
import { nativeUnderlay } from '../../api/previewMode';
import { itemByPath, useStudio } from '../../state/studio';
import { NativeSlot } from '../NativeSlot';

type Mode = 'native' | 'video' | 'image' | 'thumb' | 'empty';

function modeOf(it: LibraryItem | undefined): Mode {
  if (!it) return 'empty';
  if (it.kind === 'image') return 'image';
  // The codecs the engine plays (render-core/src/video.rs `BlockFormat::from_fourcc`).
  if (it.codec === 'hap' || it.codec === 'dxv') return nativeUnderlay() ? 'native' : 'thumb';
  if (it.codec === 'h264' || it.codec === 'hevc' || /\.(mp4|m4v|webm)$/i.test(it.path)) return 'video';
  return 'thumb';
}

export function Monitor() {
  const path = useStudio((s) => s.monitor);
  // Re-read on listing refresh (labels change the object, not the file).
  const item = useStudio((s) => (s.monitor ? s.listing?.items.find((i) => i.path === s.monitor) : undefined));
  const mode = modeOf(item ?? itemByPath(path));
  const [err, setErr] = useState<string | null>(null);
  // The native clip's clock: when its second 0 played (page time), or where it is held.
  const [clip, setClip] = useState<{ path: string; duration: number } | null>(null);
  const clock = useRef({ zero: 0, held: null as number | null });
  // The <video> whose metadata loaded, and for which path: the scrub bar drives that
  // element only while it is still the monitor's (back to an earlier clip waits for
  // the new element, never the one React is about to drop).
  const [ready, setReady] = useState<{ path: string; el: HTMLVideoElement } | null>(null);
  // The play speed; the ref lets the player read it without being rebuilt.
  const [rate, setRateState] = useState(loadRate);
  const rateRef = useRef(rate);

  useEffect(() => {
    if (mode !== 'native' || !path) return;
    setErr(null);
    let live = true;
    previewFile(path)
      .then((info) => {
        if (!live) return;
        clock.current = { zero: performance.now(), held: null };
        if (rateRef.current !== 1) previewSeek(0, true, rateRef.current).catch(() => {});
        setClip(info.kind === 'clip' && info.duration_s ? { path, duration: info.duration_s } : null);
      })
      .catch((e) => live && setErr(String(e)));
    return () => {
      live = false;
      setClip(null);
      previewFile(null).catch(() => {});
    };
  }, [mode, path]);

  const player = useMemo<Player | null>(() => {
    if (mode === 'native' && clip && clip.path === path) {
      const { duration } = clip;
      return {
        duration,
        position: () => clock.current.held ?? (((performance.now() - clock.current.zero) / 1000) * rateRef.current) % duration,
        playing: () => clock.current.held == null,
        seek: (t, play) => {
          clock.current = play ? { zero: performance.now() - (t / rateRef.current) * 1000, held: null } : { zero: 0, held: t };
          previewSeek(t, play, rateRef.current).catch(() => {});
        },
      };
    }
    const v = ready?.el;
    if (mode === 'video' && v && ready.path === path && Number.isFinite(v.duration) && v.duration > 0) {
      return {
        duration: v.duration,
        position: () => v.currentTime,
        playing: () => !v.paused,
        seek: (t, play) => {
          v.currentTime = t;
          if (play) void v.play().catch(() => {});
          else v.pause();
        },
      };
    }
    return null;
  }, [mode, path, clip, ready]);

  const setRate = (r: number) => {
    // Re-base the native clock at the current position, so the picture doesn't jump.
    const t = player?.position();
    const playing = player?.playing();
    rateRef.current = r;
    setRateState(r);
    saveRate(r);
    if (mode === 'native' && player && t != null) player.seek(t, !!playing);
  };

  return (
    <section data-media-path={path ?? undefined} className="shrink-0 border border-line rounded-lg overflow-hidden">
      <div className="relative" style={{ aspectRatio: '16 / 9' }}>
        {mode === 'native' && (
          <NativeSlot id="studio" className="absolute inset-0">
            {err && <div className="absolute bottom-1 left-1 right-1 text-[10px] text-bad bg-black/70 px-1">{err}</div>}
          </NativeSlot>
        )}
        {mode !== 'native' && <div className="absolute inset-0 bg-black" />}
        {mode === 'video' && item && (
          <video
            key={item.path}
            src={mediaUrl(item.path)}
            onLoadedMetadata={(e) => setReady({ path: item.path, el: e.currentTarget })}
            autoPlay
            loop
            muted
            playsInline
            className="absolute inset-0 w-full h-full object-contain"
          />
        )}
        {mode === 'image' && item && (
          <img src={mediaUrl(item.path)} className="absolute inset-0 w-full h-full object-contain" />
        )}
        {mode === 'thumb' && item && (
          <>
            {item.thumb && <img src={mediaUrl(item.thumb)} className="absolute inset-0 w-full h-full object-contain opacity-60" />}
            <div className="absolute inset-x-0 bottom-0 p-2 text-[11px] text-fg2 bg-black/60">
              {item.playable
                ? `${(item.codec ?? 'This file').toUpperCase()} plays natively in the app window.`
                : `${(item.codec ?? 'This file').toUpperCase()} — Make playable to preview.`}
            </div>
          </>
        )}
        {mode === 'empty' && (
          <div className="absolute inset-0 flex items-center justify-center text-[11px] text-fg3">
            Click an item to show it here
          </div>
        )}
        <span className="absolute top-1 left-1 text-[9px] font-bold tracking-wider px-1 rounded bg-black/60 text-fg3">
          MONITOR
        </span>
        {mode === 'native' && <RateSlider rate={rate} onChange={setRate} />}
      </div>
      {/* Its own key space: sharing the <video>'s key (the path) left every old
          <video> behind in the DOM, all of them playing on top of each other. */}
      {player ? <ScrubBar key={`scrub:${path}`} player={player} /> : <div className={ROW} />}
    </section>
  );
}

const RATE_KEY = 'wzrd.monitorRate';
const RATE_MIN = 0.5;
const RATE_MAX = 10;
const clampRate = (r: number) => Math.min(RATE_MAX, Math.max(RATE_MIN, r));

function loadRate(): number {
  try {
    const r = Number(localStorage.getItem(RATE_KEY));
    return Number.isFinite(r) && r > 0 ? clampRate(r) : 1;
  } catch {
    return 1;
  }
}

function saveRate(r: number) {
  try {
    localStorage.setItem(RATE_KEY, String(r));
  } catch {
    /* private window: the rate just isn't remembered */
  }
}

/** The monitor's play speed, top right over the picture: a log-scale range (1× sits
 *  near a third of the way, not crammed left), snapped to 0.1×; double-click → 1×. */
function RateSlider({ rate, onChange }: { rate: number; onChange: (r: number) => void }) {
  const lo = Math.log(RATE_MIN);
  const hi = Math.log(RATE_MAX);
  return (
    <label
      className="absolute top-1 right-1 flex items-center gap-1 px-1 rounded bg-black/60 select-none"
      title="Monitor play speed (double-click: 1×)"
      onPointerDown={(e) => e.stopPropagation()}
      onClick={(e) => e.stopPropagation()}
      onDoubleClick={(e) => {
        e.stopPropagation();
        onChange(1);
      }}
    >
      <input
        type="range"
        min={0}
        max={1000}
        value={Math.round(((Math.log(rate) - lo) / (hi - lo)) * 1000)}
        onChange={(e) => onChange(clampRate(Math.round(Math.exp(lo + (Number(e.target.value) / 1000) * (hi - lo)) * 10) / 10))}
        className="w-28 h-3 accent-[rgb(var(--deck))] cursor-pointer"
      />
      <span className={'num w-8 text-right text-[9px] ' + (rate === 1 ? 'text-fg3' : 'text-fg')}>{rate.toFixed(1)}×</span>
    </label>
  );
}

/** What the scrub bar drives: a `<video>` or the engine's file preview. Seconds. */
type Player = { duration: number; position: () => number; playing: () => boolean; seek: (t: number, play: boolean) => void };

function clockText(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, '0')}`;
}

const ROW = 'h-6 flex items-center gap-2 px-2 bg-black border-t border-line select-none';

/** The monitor's timeline row (file header). The fill, the knob and the time are
 *  written per frame straight to the DOM: no React render while a clip plays. */
function ScrubBar({ player }: { player: Player }) {
  const track = useRef<HTMLDivElement | null>(null);
  const fill = useRef<HTMLDivElement | null>(null);
  const knob = useRef<HTMLDivElement | null>(null);
  const time = useRef<HTMLSpanElement | null>(null);
  const [paused, setPaused] = useState(false);
  const [dragging, setDragging] = useState(false);
  const total = clockText(player.duration);

  useEffect(() => {
    let frame = 0;
    const tick = () => {
      const t = player.position();
      const pct = `${Math.min(100, (t / player.duration) * 100)}%`;
      if (fill.current) fill.current.style.width = pct;
      if (knob.current) knob.current.style.left = pct;
      if (time.current) time.current.textContent = `${clockText(t)} / ${total}`;
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [player, total]);

  const down = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    const el = track.current!;
    el.setPointerCapture(e.pointerId);
    const resume = player.playing();
    // The last frame is just short of the end: the end itself loops to frame 0.
    const at = (x: number) => {
      const r = el.getBoundingClientRect();
      return Math.max(0, Math.min(1, (x - r.left) / r.width)) * player.duration * 0.999;
    };
    let last = at(e.clientX);
    player.seek(last, false);
    setDragging(true);
    const move = (m: PointerEvent) => {
      last = at(m.clientX);
      player.seek(last, false);
    };
    const up = () => {
      el.removeEventListener('pointermove', move);
      el.removeEventListener('pointerup', up);
      el.removeEventListener('pointercancel', up);
      setDragging(false);
      if (resume) player.seek(last, true);
    };
    el.addEventListener('pointermove', move);
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
  };

  const toggle = () => {
    const play = !player.playing();
    player.seek(player.position(), play);
    setPaused(!play);
  };

  return (
    <div
      className={ROW}
      onPointerDown={(e) => e.stopPropagation()}
      onClick={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}
    >
      <button
        type="button"
        onClick={toggle}
        title={paused ? 'Play' : 'Pause'}
        className="w-5 h-5 shrink-0 text-[10px] leading-none text-fg2 hover:text-fg"
      >
        {paused ? '▶' : '❚❚'}
      </button>
      {/* The whole row height is the hit area; the knob sits on the playhead. */}
      <div ref={track} onPointerDown={down} className="relative flex-1 h-full flex items-center cursor-ew-resize touch-none" title="Drag to look through the clip">
        <div className="w-full h-1.5 rounded-full bg-white/20 overflow-hidden">
          <div ref={fill} className="h-full bg-deck" style={{ width: 0 }} />
        </div>
        <div
          ref={knob}
          className={'absolute top-1/2 w-3.5 h-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-fg border-2 border-deck shadow pointer-events-none ' + (dragging ? 'scale-125' : '')}
          style={{ left: 0 }}
        />
      </div>
      <span ref={time} className="num shrink-0 text-[10px] text-fg2 whitespace-nowrap" />
    </div>
  );
}
