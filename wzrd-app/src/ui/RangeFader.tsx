// Modulation depth: where a param rests (FROM) and where the music throws it
// (TO). The band is the sweep (brightening toward TO), the white marker
// rides it live. Press near an end to drag that end; press inside the band
// to slide the whole sweep. Double-click: `onReset`, when given. No wheel
// handling on purpose: the mouse wheel always scrolls the panel.

import { useRef, useState } from 'react';
import { SIZES, type FaderSize } from './Fader';
import { defaultFormat, taper } from './faderScale';

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function RangeFader({
  from,
  to,
  min,
  max,
  live,
  label,
  onChange,
  onReset,
  disabled,
  title,
  curve,
  size = 'md',
}: {
  from: number;
  to: number;
  min: number;
  max: number;
  live?: number | null;
  label?: React.ReactNode;
  size?: FaderSize;
  onChange: (from: number, to: number) => void;
  /** Double-click (e.g. a trim back to the whole clip). */
  onReset?: () => void;
  disabled?: boolean;
  title?: string;
  /** Same taper as the Fader's (descriptor `ui.curve`). */
  curve?: number;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [local, setLocal] = useState<[number, number] | null>(null);
  const drag = useRef<{ mode: 'from' | 'to' | 'both'; start: number; f0: number; t0: number } | null>(null);
  const span = max - min || 1;
  const [f, t] = local ?? [from, to];
  const { toPos: frac, fromPos } = taper(min, max, curve);
  const posAt = (clientX: number) => {
    const r = ref.current!.getBoundingClientRect();
    return clamp((clientX - r.left) / r.width, 0, 1);
  };

  function down(e: React.PointerEvent) {
    if (disabled || e.button !== 0) return;
    e.preventDefault();
    // The bar, not the child under the pointer (the live marker can unmount mid-drag).
    e.currentTarget.setPointerCapture(e.pointerId);
    const v = posAt(e.clientX);
    const r = ref.current!.getBoundingClientRect();
    const px = (x: number) => frac(x) * r.width;
    const p = e.clientX - r.left;
    const dF = Math.abs(p - px(f));
    const dT = Math.abs(p - px(t));
    const inside = p > Math.min(px(f), px(t)) + 8 && p < Math.max(px(f), px(t)) - 8;
    const mode = inside ? 'both' : dF <= dT ? 'from' : 'to';
    drag.current = { mode, start: v, f0: f, t0: t };
    if (mode !== 'both') move(e);
  }
  function move(e: React.PointerEvent) {
    const d = drag.current;
    if (!d) return;
    const p = posAt(e.clientX);
    let nf = d.f0;
    let nt = d.t0;
    if (d.mode === 'from') nf = fromPos(p);
    else if (d.mode === 'to') nt = fromPos(p);
    else {
      // Slide the band along the bar (position space, so a tapered band keeps its look).
      const pf = frac(d.f0);
      const pt = frac(d.t0);
      const delta = clamp(p - d.start, -Math.min(pf, pt), 1 - Math.max(pf, pt));
      nf = fromPos(pf + delta);
      nt = fromPos(pt + delta);
    }
    setLocal([nf, nt]);
    onChange(nf, nt);
  }
  function up() {
    drag.current = null;
    setLocal(null);
  }

  const lo = Math.min(frac(f), frac(t));
  const hi = Math.max(frac(f), frac(t));
  const fmt = (v: number) => defaultFormat(v, span);
  return (
    <div
      ref={ref}
      title={title}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
      onLostPointerCapture={up}
      onDoubleClick={disabled ? undefined : onReset}
      className={
        'relative rounded-[5px] bg-panel2 border border-line overflow-hidden touch-none select-none ' +
        SIZES[size][0] +
        ' ' +
        (disabled ? 'opacity-60' : 'hover:border-line2')
      }
    >
      {/* The sweep: dim at rest, bright at peak, so an inverted range
          (peak left of rest) reads at a glance. */}
      <div
        className="absolute top-0 bottom-0"
        style={{
          left: `${lo * 100}%`,
          width: `${(hi - lo) * 100}%`,
          background: `linear-gradient(to ${t >= f ? 'right' : 'left'}, rgb(var(--mod) / 0.08), rgb(var(--mod) / 0.34))`,
        }}
      />
      {/* FROM end (rest) — solid; TO end (peak) — glowing */}
      <div className="absolute top-0 bottom-0 w-[2px] bg-mod/60" style={{ left: `calc(${frac(f) * 100}% - 1px)` }} />
      <div className="absolute top-0 bottom-0 w-[2px] bg-mod" style={{ left: `calc(${frac(t) * 100}% - 1px)` }} />
      {live != null && (
        <div
          className="absolute top-[3px] bottom-[3px] w-[4px] rounded-full bg-white shadow-[0_0_10px_rgb(var(--mod))]"
          style={{ left: `calc(${frac(live) * 100}% - 2px)` }}
        />
      )}
      <div className="absolute inset-0 flex items-center justify-between px-2 pointer-events-none gap-2">
        <span className={'truncate text-fg2 ' + SIZES[size][1]}>{label}</span>
        <span className={'num shrink-0 text-fg2 ' + SIZES[size][1]}>
          {fmt(f)} <span className="text-mod">→</span> {fmt(t)}
        </span>
      </div>
    </div>
  );
}
