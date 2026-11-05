// Small building blocks shared by the show-setup steps: a labelled field, a
// slider with its value and a double-click reset, the step's two-column body,
// a spinner, a framed note.
//
// Every step speaks the same two-part language:
// - Tweak & retry (blue, ↻): the right panel + `TweakBox` in the working area.
//   Try as often as you like; `RetryBtn` sits at the panel's bottom.
// - Lock in (green, →): one `StepCommit` per step, always bottom-right in the
//   wizard's footer, with its own name. It makes what's on screen final and
//   moves on, and says what it locks in, or what's still missing.

import { createContext, useContext, useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { libraryRecord, mediaUrl } from '../../api/hub';
import type { ProjectInfo } from '../../api/project';
import { Btn } from '../../ui/primitives';

export function Field({ label, hint, children }: { label: React.ReactNode; hint?: React.ReactNode; children: React.ReactNode }) {
  return (
    // A div, not a <label>: a label forwards clicks on its text to its first
    // button (a Seg would flip to its first option).
    <div className="flex flex-col gap-1 min-w-0">
      <span className="label">{label}</span>
      {children}
      {hint && <span className="text-[10px] text-fg3 leading-snug">{hint}</span>}
    </div>
  );
}

/** A native range with its value; double-click resets to `def`. */
export function Slider({
  label,
  value,
  onChange,
  min,
  max,
  step,
  def,
  digits = 2,
  hint,
  pct,
  format,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step: number;
  def?: number;
  digits?: number;
  hint?: string;
  /** Show the value as a percentage. */
  pct?: boolean;
  /** Show the value this way instead (a slider on a non-linear scale). */
  format?: (v: number) => string;
}) {
  const shown = format ? format(value) : pct ? `${(value * 100).toFixed(Math.max(0, digits - 2))} %` : value.toFixed(digits);
  return (
    <div className="flex flex-col gap-1 min-w-0" title={hint}>
      <div className="flex items-baseline gap-2">
        <span className="label flex-1 truncate">{label}</span>
        <span className={'num text-[11px] ' + (def !== undefined && Math.abs(value - def) > 1e-9 ? 'text-fg' : 'text-fg3')}>{shown}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        onDoubleClick={() => def !== undefined && onChange(def)}
        className="w-full accent-[rgb(var(--deck))]"
      />
    </div>
  );
}

/** A checkbox with a bold label and a line saying what it does. */
export function Check({
  label,
  hint,
  checked,
  onChange,
  disabled,
  className = '',
}: {
  label: React.ReactNode;
  hint: React.ReactNode;
  checked: boolean;
  onChange: (on: boolean) => void;
  disabled?: boolean;
  className?: string;
}) {
  return (
    <label className={'flex items-start gap-2 cursor-pointer ' + className}>
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
        className="mt-[2px] accent-[rgb(var(--deck))]"
      />
      <span className="text-[11px] leading-snug">
        <span className="block font-medium">{label}</span>
        <span className="block text-fg3">{hint}</span>
      </span>
    </label>
  );
}

/** A step's body: what you judge left, what you change right. With `retry` the
 *  right panel is the step's "Tweak & retry" panel, the button pinned at its bottom. */
export function StepBody({
  main,
  side,
  retry,
  sideWidth = 300,
}: {
  main: React.ReactNode;
  side: React.ReactNode;
  retry?: React.ReactNode;
  sideWidth?: number;
}) {
  return (
    <div className="flex h-full min-h-0">
      <div className="flex-1 min-w-0 min-h-0 overflow-y-auto p-4 flex flex-col gap-4">{main}</div>
      <aside className="shrink-0 border-l border-line flex flex-col min-h-0 text-[12px] bg-panel2/40" style={{ width: sideWidth }}>
        {retry && (
          <div className="px-4 py-2.5 border-b border-deck/30 bg-deck/10 shrink-0">
            <TweakLabel>Tweak &amp; retry</TweakLabel>
            <div className="text-[10px] text-fg3 leading-snug mt-0.5">Try as often as you like. Nothing is final until you lock it in.</div>
          </div>
        )}
        <div className="flex-1 min-h-0 overflow-y-auto p-4 flex flex-col gap-3.5">{side}</div>
        {retry && <div className="p-3 border-t border-line flex flex-col gap-2 shrink-0">{retry}</div>}
      </aside>
    </div>
  );
}

/** The ↻ heading that marks anything you can change and try again. */
function TweakLabel({ children }: { children: React.ReactNode }) {
  return (
    <span className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wider uppercase text-deck">
      <span aria-hidden>↻</span>
      {children}
    </span>
  );
}

/** A "tweak & retry" control that has to live in the working area (the crop on the photo). */
export function TweakBox({ title, right, children }: { title: React.ReactNode; right?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="shrink-0 rounded-lg border border-dashed border-deck/40 p-3 flex flex-col gap-2 min-w-0">
      <div className="flex items-center gap-2 min-w-0">
        <TweakLabel>{title}</TweakLabel>
        <div className="flex-1" />
        {right}
      </div>
      {children}
    </section>
  );
}

/** The panel's try-again button. `highlight`: it's the next thing to click
 *  (nothing to lock in yet, or tweaks not run). */
export function RetryBtn({
  label,
  busy,
  busyLabel,
  highlight,
  disabled,
  onClick,
}: {
  label: string;
  busy?: boolean;
  busyLabel?: string;
  highlight?: boolean;
  disabled?: boolean;
  onClick: () => void;
}) {
  return (
    <Btn tone="deck" active={highlight} size="lg" className="w-full" disabled={disabled || busy} onClick={onClick}>
      {busy ? (
        <>
          <Spinner /> {busyLabel ?? 'Working…'}
        </>
      ) : (
        <>
          <span aria-hidden>↻</span> {label}
        </>
      )}
    </Btn>
  );
}

/** Where `StepCommit` lands: the wizard's footer. */
export const CommitSlot = createContext<HTMLElement | null>(null);

/** A step's one lock-in button, bottom-right in the footer. `blocked` = what's
 *  still missing (button off); `locks` = what a click makes final; `warn` =
 *  the catch in that. */
export function StepCommit({
  label,
  onCommit,
  blocked,
  locks,
  warn,
  busy,
  busyLabel,
  armed,
  secondary,
}: {
  label: string;
  onCommit: () => void;
  blocked?: string | null;
  locks?: React.ReactNode;
  warn?: React.ReactNode;
  busy?: boolean;
  busyLabel?: string;
  /** Asks for a second click (amber): `label` says why. */
  armed?: boolean;
  secondary?: React.ReactNode;
}) {
  const slot = useContext(CommitSlot);
  if (!slot) return null;
  const note = blocked ? (
    <span className="text-amber">{blocked}</span>
  ) : warn ? (
    <span className="text-amber">{warn}</span>
  ) : locks ? (
    <span className="text-fg2">
      <span className="text-fg3">Locks in </span>
      {locks}
    </span>
  ) : null;
  return createPortal(
    <>
      <span className="text-[11px] truncate min-w-0 text-right" title={typeof blocked === 'string' ? blocked : undefined}>
        {note}
      </span>
      {secondary}
      <Btn tone={armed ? 'amber' : 'commit'} active={!blocked} size="lg" className="shrink-0" disabled={!!blocked || busy} onClick={onCommit}>
        {busy ? (
          <>
            <Spinner /> {busyLabel ?? 'Working…'}
          </>
        ) : (
          label
        )}
      </Btn>
    </>,
    slot
  );
}

/** Same string = same tweaks: compared against what made the result on screen. */
export const tweakKey = (...parts: unknown[]) => JSON.stringify(parts);

export function SectionTitle({ children, right }: { children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2 min-w-0">
      <span className="text-[12px] font-semibold text-fg truncate">{children}</span>
      <div className="flex-1" />
      {right}
    </div>
  );
}

export function Spinner({ className = '' }: { className?: string }) {
  return (
    <span
      className={'inline-block w-3.5 h-3.5 rounded-full border-2 border-fg3/40 border-t-fg animate-spin ' + className}
      aria-label="working"
    />
  );
}

export function Note({ tone = 'info', children }: { tone?: 'info' | 'warn' | 'bad' | 'ok'; children: React.ReactNode }) {
  const c =
    tone === 'bad'
      ? 'border-bad/60 bg-bad/10 text-fg'
      : tone === 'warn'
      ? 'border-amber/60 bg-amber/10 text-fg'
      : tone === 'ok'
      ? 'border-ok/50 bg-ok/10 text-fg'
      : 'border-line bg-panel2 text-fg2';
  return <div className={'rounded-md border px-3 py-2 text-[11px] leading-snug ' + c}>{children}</div>;
}

/** An image from disk, by absolute path. */
export function Img({ path, className = '', alt = '' }: { path: string; className?: string; alt?: string }) {
  return <img src={mediaUrl(path)} alt={alt} draggable={false} className={className} />;
}

export { baseName } from '../../ui/media/types';

export const STALE_SEGMENTATION =
  "The pinned segmentation map was made from a different crop than the Surface step's current run, so its regions won't line up. Generate new maps from this crop and pin one.";

/** The pinned segmentation map was rendered from something other than the
 *  pinned crop (the surface was re-cropped after it). Its record says what it
 *  was made from; a map with no such record (hand-picked, foreign) never warns. */
export function useStaleSegmentation(info: ProjectInfo): boolean {
  const mapId = info.assets.segmentation?.id ?? null;
  const crop = info.assets.surface_lit?.path ?? null;
  const [madeFrom, setMadeFrom] = useState<{ id: string; path: unknown } | null>(null);
  useEffect(() => {
    if (!mapId) return;
    let live = true;
    libraryRecord(mapId)
      .then((r) => live && setMadeFrom({ id: mapId, path: (r.record as any)?.args?.image_urls?.[0] }))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [mapId]);
  return !!crop && madeFrom?.id === mapId && typeof madeFrom.path === 'string' && madeFrom.path.startsWith('/') && madeFrom.path !== crop;
}
