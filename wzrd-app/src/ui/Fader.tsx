// The app's continuous control — a Resolume-style value bar (some Studio and setup
// sliders are still native range inputs or `RangeFader`, without its keyboard nudge).
//
//   horizontal: label left, value right, both *inside* the bar (dense param
//               lists read like a mixing desk, not a form)
//   vertical:   a mixer fader with a cap, value on top, label below
//
// Interaction (identical everywhere, so muscle memory transfers):
//   press        jump to the pointer and keep dragging
//   ⇧ + drag     fine: relative, 1/10 speed (no jump on press)
//   double-click reset (`onReset`, else back to `defaultValue`)
//   ← → ↑ ↓      nudge when focused (1% of the range, ⇧ = 0.1%)
//
// No mouse wheel, on purpose (operator feedback 2026-10-14): a wheel over a
// fader must scroll the panel it sits in — a scroll through the layer mixer
// used to nudge every fader the pointer crossed. On the desk the value
// path is `onChange` → an action in state/actions.ts, never DOM-only (Studio's
// panels feed local state), so a
// hardware controller (MIDI, docs/TODO/midi-controller.md) drives the same
// actions without touching this component.
//
// "A knob never jumps under my finger": while a drag is in flight the bar
// shows its own value and ignores the prop, so a stale telemetry frame can't
// yank it. Optional overlays: `ghost` (where the scene value sits when an override
// pins the param elsewhere) and `live` (a driver's current output). A modulation
// range is a different control: `RangeFader.tsx`.
//
// `curve` (a descriptor's `ui.curve`, default 1 = linear) tapers the bar: the value
// at position p is min + span · p^curve, so 2 gives the low end twice the travel
// ("slightly logarithmic"). Everything visual and every gesture goes through
// `taper`, so drags, ⇧-fine, nudges and the overlays agree.

import { useCallback, useRef, useState } from 'react';
import { defaultFormat, taper } from './faderScale';

export type FaderProps = {
  value: number;
  min: number;
  max: number;
  onChange: (v: number) => void;
  onReset?: () => void;
  defaultValue?: number;
  label?: React.ReactNode;
  format?: (v: number) => string;
  /** CSS colour for the fill (e.g. `rgb(var(--deck))`). */
  color?: string;
  orientation?: 'h' | 'v';
  /** `xs` is the slim second bar of a mixer row (the layer stack's wall fader);
   *  `dial` an effect's dials and `strength` its strength bar (`SIZES`). */
  size?: FaderSize;
  step?: number;
  /** Detents for a pointer drag: maps the dragged value onto a nearby one it
   *  should stick to. Arrow-key nudges skip it, so a fine nudge can always leave one. */
  snap?: (v: number) => number;
  disabled?: boolean;
  /** Draw from 0 instead of `min` when the range straddles zero. */
  bipolar?: boolean;
  /** Faint tick where the un-overridden value sits. */
  ghost?: number | null;
  /** Live readout dot riding the bar (e.g. a driver's current output). */
  live?: number | null;
  /** Taper: value = min + span · position^curve (descriptor `ui.curve`; 1 = linear). */
  curve?: number;
  title?: string;
  className?: string;
  /** The MIDI control id this fader is (`state/midiControls.ts`): MIDI setup mode
   *  finds it by this. `#` stands for the deck row it sits in. */
  midi?: string;
};

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Bar height + text per size. An effect's strength bar and its dials sit one above
 *  the other, so they differ on purpose: the dials are compact (`dial`, ~20% under
 *  `md`), the strength ~20% over `sm` (operator feedback 2026-11-23). */
export const SIZES = {
  xs: ['h-[14px]', 'text-[9px]'],
  dial: ['h-[20px]', 'text-[9px]'],
  sm: ['h-[20px]', 'text-[10px]'],
  strength: ['h-[24px]', 'text-[12px]'],
  md: ['h-[26px]', 'text-[11px]'],
  lg: ['h-[34px]', 'text-[11px]'],
} as const;
export type FaderSize = keyof typeof SIZES;

export function Fader({
  value,
  min,
  max,
  onChange,
  onReset,
  defaultValue,
  label,
  format,
  color = 'rgb(var(--deck))',
  orientation = 'h',
  size = 'md',
  step,
  snap,
  disabled,
  bipolar,
  ghost,
  live,
  curve,
  title,
  className = '',
  midi,
}: FaderProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [drag, setDrag] = useState<number | null>(null);
  /** The gesture in flight; `sent` is the last value it handed to `onChange`. */
  const dragRef = useRef<{ startPos: number; startVal: number; fine: boolean; sent: number } | null>(null);
  const span = max - min || 1;
  const shown = drag ?? value;
  // A whole-number step (a count, a mode) reads as one.
  const whole = step != null && step >= 1 && Number.isInteger(step);
  const fmt = format ?? ((v: number) => (whole ? v.toFixed(0) : defaultFormat(v, span)));
  const vert = orientation === 'v';
  const { toPos, fromPos } = taper(min, max, curve);

  const quant = useCallback(
    (v: number) => {
      const c = clamp(v, min, max);
      return step ? Math.round(c / step) * step : c;
    },
    [min, max, step]
  );

  const fracAt = (e: { clientX: number; clientY: number }) => {
    const r = ref.current!.getBoundingClientRect();
    return vert ? 1 - (e.clientY - r.top) / r.height : (e.clientX - r.left) / r.width;
  };
  const posOf = (e: { clientX: number; clientY: number }) => (vert ? -e.clientY : e.clientX);
  const lengthPx = () => {
    const r = ref.current!.getBoundingClientRect();
    return vert ? r.height : r.width;
  };

  /** A move that lands on the value already sent (a stepped dial between steps, the
   *  bar's end) sends nothing: each send is a store write and an engine message. */
  function emit(raw: number) {
    const v = snap ? quant(snap(raw)) : raw;
    const d = dragRef.current;
    if (d && d.sent === v) return;
    if (d) d.sent = v;
    setDrag(v);
    onChange(v);
  }

  function onPointerDown(e: React.PointerEvent) {
    if (disabled || e.button !== 0) return;
    e.preventDefault();
    // The bar itself, never the child under the pointer (the ghost tick, the live
    // dot): one of those can unmount mid-drag, taking the capture and the
    // pointerup with it, and the bar would stay stuck in its drag.
    e.currentTarget.setPointerCapture(e.pointerId);
    ref.current?.focus();
    const fine = e.shiftKey;
    dragRef.current = { startPos: posOf(e), startVal: value, fine, sent: NaN };
    if (!fine) emit(quant(fromPos(fracAt(e))));
    else setDrag(value);
  }
  function onPointerMove(e: React.PointerEvent) {
    const d = dragRef.current;
    if (!d) return;
    if (d.fine || e.shiftKey) {
      // Re-anchor when ⇧ is pressed mid-drag so the switch never jumps.
      if (!d.fine) {
        d.fine = true;
        d.startPos = posOf(e);
        d.startVal = drag ?? value;
      }
      const delta = ((posOf(e) - d.startPos) / lengthPx()) * 0.1;
      emit(quant(fromPos(toPos(d.startVal) + delta)));
    } else {
      emit(quant(fromPos(fracAt(e))));
    }
  }
  function onPointerUp() {
    if (!dragRef.current) return;
    dragRef.current = null;
    setDrag(null);
  }
  function reset() {
    if (disabled) return;
    if (onReset) onReset();
    else if (defaultValue != null) onChange(defaultValue);
  }
  function nudge(dir: number, fine: boolean) {
    // 1% of the bar (0.1% fine), and at least one step: on a coarse dial 1% of the
    // range would snap straight back.
    const moved = fromPos(toPos(value) + dir * (fine ? 0.001 : 0.01)) - value;
    onChange(quant(value + dir * Math.max(Math.abs(moved), step ?? 0)));
  }

  const f = toPos;
  const origin = bipolar && min < 0 && max > 0 ? f(0) : 0;
  const pos = f(shown);
  const lo = Math.min(origin, pos);
  const hi = Math.max(origin, pos);
  const active = drag != null;

  const common = {
    ref,
    'data-midi': midi,
    tabIndex: disabled ? -1 : 0,
    title,
    onPointerDown,
    onPointerMove,
    onPointerUp,
    onPointerCancel: onPointerUp,
    onLostPointerCapture: onPointerUp,
    onDoubleClick: reset,
    onKeyDown: (e: React.KeyboardEvent) => {
      const k = e.key;
      if (k === 'ArrowRight' || k === 'ArrowUp') nudge(1, e.shiftKey);
      else if (k === 'ArrowLeft' || k === 'ArrowDown') nudge(-1, e.shiftKey);
      else return;
      e.preventDefault();
      e.stopPropagation();
    },
  };

  if (vert) {
    return (
      // The tip covers the readout and the label too (a label with its own, the
      // clip master's mode, keeps it).
      <div title={title} className={'flex flex-col items-center gap-1.5 select-none ' + className}>
        <div className={'num text-[11px] ' + (active ? 'text-fg' : 'text-fg2')}>{fmt(shown)}</div>
        <div
          {...common}
          title={undefined}
          className={
            'relative flex-1 w-full min-h-[60px] rounded-md bg-panel2 border border-line overflow-hidden touch-none ' +
            (disabled ? 'opacity-40' : 'hover:border-line2')
          }
        >
          {/* 25% ticks, like a printed fader scale */}
          {[0.25, 0.5, 0.75].map((t) => (
            <div key={t} className="absolute left-0 right-0 h-px bg-line" style={{ bottom: `${t * 100}%` }} />
          ))}
          <div
            className="absolute left-0 right-0"
            style={{ bottom: `${lo * 100}%`, height: `${(hi - lo) * 100}%`, background: color, opacity: 0.28 }}
          />
          {ghost != null && (
            <div className="absolute left-0 right-0 h-px bg-fg3" style={{ bottom: `${f(ghost) * 100}%` }} />
          )}
          {/* cap */}
          <div
            className="absolute left-0.5 right-0.5 h-[6px] -mb-[3px] rounded-sm"
            style={{
              bottom: `${pos * 100}%`,
              background: color,
              boxShadow: active ? `0 0 12px ${color}` : undefined,
            }}
          />
        </div>
        {label != null && <div className="label text-center leading-tight">{label}</div>}
      </div>
    );
  }

  const [h, text] = SIZES[size];
  return (
    <div
      {...common}
      className={
        'relative rounded-[5px] bg-panel2 border border-line overflow-hidden touch-none select-none ' +
        h +
        ' ' +
        (disabled ? 'opacity-40 ' : 'hover:border-line2 ') +
        className
      }
    >
      <div
        className="absolute top-0 bottom-0"
        style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%`, background: color, opacity: active ? 0.42 : 0.3 }}
      />
      {ghost != null && (
        <div className="absolute top-1 bottom-1 w-px bg-fg3/70" style={{ left: `${f(ghost) * 100}%` }} />
      )}
      <div
        className="absolute top-0 bottom-0 w-[2px]"
        style={{ left: `calc(${pos * 100}% - 1px)`, background: color, boxShadow: active ? `0 0 10px ${color}` : undefined }}
      />
      {live != null && (
        <div
          className="absolute bottom-0 h-[3px] w-[3px] rounded-full bg-fg"
          style={{ left: `calc(${f(live) * 100}% - 1px)` }}
        />
      )}
      <div className="absolute inset-0 flex items-center justify-between px-2 pointer-events-none gap-2">
        <span className={'truncate ' + text + ' text-fg2'}>{label}</span>
        <span className={'num shrink-0 ' + text + (active ? ' text-fg' : ' text-fg2')}>
          {fmt(shown)}
        </span>
      </div>
    </div>
  );
}
