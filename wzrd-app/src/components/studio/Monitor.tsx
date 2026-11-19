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
// A video carries a scrub bar on the monitor's bottom edge (`ScrubBar`): a thin
// progress line that grows under the cursor into play / pause, a draggable
// timeline and the time. Dragging holds each frame under the cursor and plays on
// from the release point (unless it was paused). It takes no row: it draws over
// the picture. A `<video>` is driven directly; the native slot through the
// engine's `preview.seek`, with the position counted here from the open reply
// (the engine's playhead is the same clock: seconds since open, looping).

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
  const video = useRef<HTMLVideoElement | null>(null);
  const [videoReady, setVideoReady] = useState<string | null>(null);

  useEffect(() => {
    if (mode !== 'native' || !path) return;
    setErr(null);
    let live = true;
    previewFile(path)
      .then((info) => {
        if (!live) return;
        clock.current = { zero: performance.now(), held: null };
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
        position: () => clock.current.held ?? ((performance.now() - clock.current.zero) / 1000) % duration,
        playing: () => clock.current.held == null,
        seek: (t, play) => {
          clock.current = play ? { zero: performance.now() - t * 1000, held: null } : { zero: 0, held: t };
          previewSeek(t, play).catch(() => {});
        },
      };
    }
    const v = video.current;
    if (mode === 'video' && v && videoReady === path && Number.isFinite(v.duration) && v.duration > 0) {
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
  }, [mode, path, clip, videoReady]);

  return (
    <section
      data-media-path={path ?? undefined}
      className="relative shrink-0 border border-line rounded-lg overflow-hidden"
      style={{ aspectRatio: '16 / 9' }}
    >
      {mode === 'native' && (
        <NativeSlot id="studio" className="absolute inset-0">
          {err && <div className="absolute bottom-1 left-1 right-1 text-[10px] text-bad bg-black/70 px-1">{err}</div>}
        </NativeSlot>
      )}
      {mode !== 'native' && <div className="absolute inset-0 bg-black" />}
      {mode === 'video' && item && (
        <video
          key={item.path}
          ref={video}
          src={mediaUrl(item.path)}
          onLoadedMetadata={() => setVideoReady(item.path)}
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
      {player && <ScrubBar key={path} player={player} />}
    </section>
  );
}

/** What the scrub bar drives: a `<video>` or the engine's file preview. Seconds. */
type Player = { duration: number; position: () => number; playing: () => boolean; seek: (t: number, play: boolean) => void };

function clockText(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, '0')}`;
}

/** The monitor's timeline (file header). The fill and the time are written per frame
 *  straight to the DOM: no React render while a clip plays. */
function ScrubBar({ player }: { player: Player }) {
  const track = useRef<HTMLDivElement | null>(null);
  const fill = useRef<HTMLDivElement | null>(null);
  const time = useRef<HTMLSpanElement | null>(null);
  const [paused, setPaused] = useState(false);
  const [dragging, setDragging] = useState(false);
  const total = clockText(player.duration);

  useEffect(() => {
    let frame = 0;
    const tick = () => {
      const t = player.position();
      if (fill.current) fill.current.style.width = `${Math.min(100, (t / player.duration) * 100)}%`;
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
      className={'group/scrub absolute inset-x-0 bottom-0 flex items-end gap-1.5 px-1.5 pt-3 select-none ' + (dragging ? 'bg-black/60' : 'hover:bg-black/60')}
      onPointerDown={(e) => e.stopPropagation()}
      onClick={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}
    >
      <button
        type="button"
        onClick={toggle}
        title={paused ? 'Play' : 'Pause'}
        className={'w-4 h-4 mb-0.5 text-[9px] leading-none text-fg2 hover:text-fg ' + (dragging || paused ? '' : 'hidden group-hover/scrub:block')}
      >
        {paused ? '▶' : '❚❚'}
      </button>
      <div ref={track} onPointerDown={down} className="flex-1 h-5 flex items-end cursor-ew-resize touch-none" title="Drag to look through the clip">
        <div className={'w-full rounded-full bg-white/20 overflow-hidden transition-[height] ' + (dragging ? 'h-1.5 mb-1.5' : 'h-[3px] group-hover/scrub:h-1.5 group-hover/scrub:mb-1.5')}>
          <div ref={fill} className="h-full bg-deck" style={{ width: 0 }} />
        </div>
      </div>
      <span ref={time} className={'num mb-0.5 text-[10px] text-fg2 whitespace-nowrap ' + (dragging || paused ? '' : 'hidden group-hover/scrub:block')} />
    </div>
  );
}
