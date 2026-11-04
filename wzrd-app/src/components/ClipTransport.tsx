// The clip a layer plays, as a small transport: play/pause, a scrub bar over
// the whole clip (outside the trim dimmed) and the time. Acts on the leg your
// hands are on, like a pin: the Design room moves the draft, Live the wall.
//
// Runtime only: the engine holds the pause (`clip.transport`) and the scene
// never does. A pause lasts through edits and TAKE, until resumed, an engine
// restart, or another clip on the layer. Scrubbing pauses while you drag and
// picks up again from where you let go; ←/→ on the bar step one frame.

import { useEffect, useRef, useState } from 'react';
import { clipTransport, type ClipTransportState, type LegName } from '../api/ipc';

/** Position poll while the inspector shows the clip (a queued engine read, < 1 frame). */
const POLL_MS = 80;

type Op = { pause?: boolean; seek?: number };

function clock(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(1).padStart(4, '0')}`;
}

export function ClipTransport({ layerId, leg, clip }: { layerId: string; leg: LegName; clip: string }) {
  const [st, setSt] = useState<ClipTransportState | null>(null);
  const [missing, setMissing] = useState(false);
  const [drag, setDrag] = useState<number | null>(null);
  const bar = useRef<HTMLDivElement | null>(null);
  // Writes go out one at a time, in order; queued seeks collapse into the newest.
  const ops = useRef<Op[]>([]);
  const busy = useRef(false);
  const scrub = useRef<{ resume: boolean } | null>(null);
  const alive = useRef(true);
  // Bumped per layer / room: a write still in flight from the last one is ignored.
  const gen = useRef(0);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  useEffect(() => {
    // Per run, not a shared ref: a poll loop left over from the previous layer
    // or room must stop, or two loops take turns moving the cursor.
    let on = true;
    gen.current += 1;
    // Writes queued for the previous layer or room never land on this one.
    ops.current = [];
    scrub.current = null;
    setDrag(null);
    setSt(null);
    setMissing(false);
    let timer = 0;
    const poll = async () => {
      if (!document.hidden && !busy.current && !scrub.current) {
        try {
          const s = await clipTransport(layerId, leg);
          if (on && !busy.current && !scrub.current) {
            setSt(s);
            setMissing(false);
          }
        } catch {
          // Not playing on this leg (yet): the clip is still loading, or the
          // layer only exists on the other leg.
          if (on) setMissing(true);
        }
      }
      if (on) timer = window.setTimeout(poll, POLL_MS);
    };
    poll();
    return () => {
      on = false;
      window.clearTimeout(timer);
    };
  }, [layerId, leg, clip]);

  async function pump() {
    if (busy.current) return;
    busy.current = true;
    const g = gen.current;
    while (ops.current.length && g === gen.current) {
      const op = ops.current.shift()!;
      try {
        const s = await clipTransport(layerId, leg, op);
        if (alive.current && g === gen.current) setSt(s);
      } catch {
        /* the poll reports a clip that went away */
      }
    }
    busy.current = false;
  }

  function send(op: Op) {
    const last = ops.current[ops.current.length - 1];
    if (op.pause == null && op.seek != null && last && last.pause == null && last.seek != null) last.seek = op.seek;
    else ops.current.push(op);
    void pump();
  }

  const duration = st?.duration_s ?? 0;
  const pos = drag ?? st?.position_s ?? 0;
  const frac = duration > 0 ? Math.min(1, Math.max(0, pos / duration)) : 0;
  const paused = st?.paused ?? false;
  const ready = !!st && duration > 0;
  const tint = leg === 'live' ? 'bg-live' : 'bg-design';

  const timeAt = (e: { clientX: number }) => {
    const r = bar.current!.getBoundingClientRect();
    return Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * duration;
  };

  function togglePause() {
    if (!st) return;
    setSt({ ...st, paused: !paused });
    send({ pause: !paused });
  }

  function step(dir: number) {
    if (!st) return;
    const t = Math.min(duration, Math.max(0, st.position_s + dir / (st.fps || 30)));
    setSt({ ...st, paused: true, position_s: t });
    send({ pause: true, seek: t });
  }

  return (
    <div className="flex items-center gap-2 h-8 px-1.5 rounded-md bg-panel2 border border-line text-[11px]">
      <button
        className="w-6 h-6 shrink-0 grid place-items-center rounded border border-line2 text-fg2 hover:text-fg hover:border-fg3 disabled:opacity-40"
        disabled={!ready}
        title={paused ? 'Play' : `Pause: ${leg === 'live' ? 'the wall' : 'the draft'} holds this frame`}
        aria-label={paused ? 'Play clip' : 'Pause clip'}
        onClick={togglePause}
      >
        {paused ? (
          <svg width="9" height="10" viewBox="0 0 9 10" aria-hidden>
            <path d="M0 0 L9 5 L0 10 Z" fill="currentColor" />
          </svg>
        ) : (
          <svg width="9" height="10" viewBox="0 0 9 10" aria-hidden>
            <rect x="0" y="0" width="3" height="10" fill="currentColor" />
            <rect x="6" y="0" width="3" height="10" fill="currentColor" />
          </svg>
        )}
      </button>
      <div
        ref={bar}
        tabIndex={ready ? 0 : -1}
        title={missing ? 'Not playing on this leg' : 'Drag to scrub · ←/→ one frame'}
        className={
          'relative flex-1 h-5 rounded-[4px] bg-bg border border-line overflow-hidden touch-none select-none outline-none focus-visible:border-line2 ' +
          (ready ? 'cursor-ew-resize hover:border-line2' : 'opacity-40')
        }
        onPointerDown={(e) => {
          if (!ready || e.button !== 0) return;
          e.preventDefault();
          (e.target as HTMLElement).setPointerCapture(e.pointerId);
          bar.current?.focus();
          scrub.current = { resume: !paused };
          const t = timeAt(e);
          setDrag(t);
          send({ pause: true, seek: t });
        }}
        onPointerMove={(e) => {
          if (!scrub.current) return;
          const t = timeAt(e);
          setDrag(t);
          send({ seek: t });
        }}
        onPointerUp={() => {
          const s = scrub.current;
          if (!s) return;
          scrub.current = null;
          if (st && drag != null) setSt({ ...st, position_s: drag, paused: !s.resume });
          setDrag(null);
          if (s.resume) send({ pause: false });
        }}
        onPointerCancel={() => {
          const s = scrub.current;
          scrub.current = null;
          setDrag(null);
          if (s?.resume) send({ pause: false });
        }}
        onKeyDown={(e) => {
          if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
          e.preventDefault();
          e.stopPropagation();
          step(e.key === 'ArrowRight' ? 1 : -1);
        }}
      >
        {st && st.in > 0 && <div className="absolute inset-y-0 left-0 bg-black/55" style={{ width: `${st.in * 100}%` }} />}
        {st && st.out < 1 && (
          <div className="absolute inset-y-0 right-0 bg-black/55" style={{ width: `${(1 - st.out) * 100}%` }} />
        )}
        <div className={'absolute inset-y-0 left-0 opacity-25 ' + tint} style={{ width: `${frac * 100}%` }} />
        <div className={'absolute inset-y-0 w-[2px] ' + tint} style={{ left: `calc(${frac * 100}% - 1px)` }} />
      </div>
      <span className="num shrink-0 text-[10px] text-fg3 tabular-nums">
        {ready ? `${clock(pos)} / ${clock(duration)}` : missing ? 'not playing' : '…'}
      </span>
    </div>
  );
}
