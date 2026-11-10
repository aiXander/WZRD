// Small shared building blocks. New UI composes these plus <Fader>, so spacing,
// type and colour stay one system (some older Studio and setup controls are still
// hand-rolled: native range inputs, local buttons).

import { useEffect, useRef } from 'react';

type BtnTone = 'ghost' | 'solid' | 'deck' | 'live' | 'design' | 'danger' | 'amber' | 'commit';

const TONE: Record<BtnTone, { on: string; off: string }> = {
  // The one filled green button of a page: "this is final, move on".
  commit: {
    on: 'bg-ok text-black border-ok font-semibold hover:brightness-110',
    off: 'bg-panel2 text-fg2 border-line hover:border-ok/60 hover:text-fg',
  },
  ghost: {
    on: 'bg-raised text-fg border-line2',
    off: 'bg-transparent text-fg2 border-transparent hover:bg-raised/70 hover:text-fg',
  },
  solid: {
    on: 'bg-line2 text-fg border-line2',
    off: 'bg-panel2 text-fg2 border-line hover:bg-raised hover:text-fg hover:border-line2',
  },
  deck: {
    on: 'bg-deck/20 text-fg border-deck/70',
    off: 'bg-panel2 text-fg2 border-line hover:border-deck/50 hover:text-fg',
  },
  live: {
    on: 'bg-live text-white border-live',
    off: 'bg-panel2 text-fg2 border-line hover:border-live/60 hover:text-fg',
  },
  design: {
    on: 'bg-design text-black border-design',
    off: 'bg-panel2 text-fg2 border-line hover:border-design/60 hover:text-fg',
  },
  danger: {
    on: 'bg-bad/25 text-fg border-bad',
    off: 'bg-panel2 text-fg2 border-line hover:border-bad/70 hover:text-bad',
  },
  amber: {
    on: 'bg-amber/25 text-amber border-amber/70',
    off: 'bg-panel2 text-fg2 border-line hover:border-amber/60 hover:text-amber',
  },
};

export function Btn({
  children,
  onClick,
  active = false,
  tone = 'solid',
  size = 'md',
  title,
  disabled,
  className = '',
  square,
  ariaLabel,
}: {
  children: React.ReactNode;
  onClick?: (e: React.MouseEvent) => void;
  active?: boolean;
  tone?: BtnTone;
  size?: 'xs' | 'sm' | 'md' | 'lg';
  title?: string;
  disabled?: boolean;
  className?: string;
  square?: boolean;
  /** For a symbol button (✕ − +); defaults to `title`, which a screen reader skips. */
  ariaLabel?: string;
}) {
  const sz =
    size === 'xs'
      ? square
        ? 'h-5 w-5 text-[10px]'
        : 'h-5 px-1.5 text-[10px]'
      : size === 'sm'
      ? square
        ? 'h-6 w-6 text-[11px]'
        : 'h-6 px-2 text-[11px]'
      : size === 'lg'
      ? 'h-10 px-4 text-[13px]'
      : square
      ? 'h-7 w-7 text-xs'
      : 'h-7 px-2.5 text-xs';
  const t = TONE[tone];
  return (
    <button
      type="button"
      title={title}
      aria-label={ariaLabel ?? (square ? title : undefined)}
      disabled={disabled}
      onClick={onClick}
      className={
        'inline-flex items-center justify-center gap-1.5 rounded-md border font-medium transition-colors duration-75 whitespace-nowrap ' +
        sz +
        ' ' +
        (active ? t.on : t.off) +
        (disabled ? ' opacity-40 pointer-events-none' : '') +
        ' ' +
        className
      }
    >
      {children}
    </button>
  );
}

/** Segmented control. */
export function Seg<T extends string>({
  value,
  options,
  onChange,
  size = 'sm',
  className = '',
}: {
  value: T;
  options: { id: T; label: React.ReactNode; title?: string; disabled?: boolean }[];
  onChange: (v: T) => void;
  size?: 'xs' | 'sm';
  className?: string;
}) {
  return (
    <div className={'inline-flex rounded-md border border-line bg-panel2 p-[2px] ' + className}>
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          title={o.title}
          disabled={o.disabled}
          onClick={() => onChange(o.id)}
          className={
            'rounded-[4px] font-medium transition-colors ' +
            (size === 'xs' ? 'h-[18px] px-1.5 text-[10px]' : 'h-[22px] px-2 text-[11px]') +
            ' ' +
            (value === o.id
              ? 'bg-raised text-fg shadow-inset'
              : o.disabled
              ? 'text-fg3 opacity-40 cursor-not-allowed'
              : 'text-fg3 hover:text-fg')
          }
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Panel({
  title,
  right,
  children,
  className = '',
  bodyClassName = '',
  hole = false,
}: {
  title?: React.ReactNode;
  right?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  bodyClassName?: string;
  /** A `<NativeSlot>` lives inside: paint no background, or it would hide
   *  the native preview under the page. */
  hole?: boolean;
}) {
  return (
    <section
      className={'flex flex-col min-h-0 min-w-0 border border-line rounded-lg ' + (hole ? '' : 'bg-panel ') + className}
    >
      {(title || right) && (
        <header className="flex items-center gap-2 h-8 px-3 border-b border-line shrink-0">
          <div className="label flex items-center gap-2 min-w-0 truncate">{title}</div>
          <div className="flex-1" />
          {right}
        </header>
      )}
      <div className={'flex-1 min-h-0 ' + bodyClassName}>{children}</div>
    </section>
  );
}

export function Kbd({ children }: { children: React.ReactNode }) {
  return (
    <kbd className="inline-flex items-center justify-center min-w-[16px] h-[16px] px-1 rounded border border-line2 bg-panel2 text-[9px] text-fg3 font-mono leading-none">
      {children}
    </kbd>
  );
}

export function Dot({ tone }: { tone: 'ok' | 'warn' | 'bad' | 'off' | 'info' }) {
  const c =
    tone === 'ok'
      ? 'bg-ok shadow-[0_0_6px_rgb(var(--ok))]'
      : tone === 'warn'
      ? 'bg-amber shadow-[0_0_6px_rgb(var(--amber))]'
      : tone === 'bad'
      ? 'bg-bad shadow-[0_0_6px_rgb(var(--bad))]'
      : tone === 'info'
      ? 'bg-design'
      : 'bg-fg4';
  return <span className={'inline-block w-[7px] h-[7px] rounded-full ' + c} />;
}

/** Inline editable text (double-click to edit). */
export function InlineEdit({
  value,
  onCommit,
  className = '',
  editing = false,
  onDone,
}: {
  value: string;
  onCommit: (v: string) => void;
  className?: string;
  /** Opened by an explicit "rename" act: take focus with the text selected. */
  editing?: boolean;
  /** Focus left (committed or cancelled): the caller can swap back to its label. */
  onDone?: () => void;
}) {
  const ref = useRef<HTMLInputElement | null>(null);
  useEffect(() => {
    if (!editing) return;
    ref.current?.focus();
    ref.current?.select();
  }, [editing]);
  return (
    <input
      ref={ref}
      defaultValue={value}
      key={value}
      spellCheck={false}
      className={
        'bg-transparent border border-transparent rounded px-1 -mx-1 outline-none focus:border-line2 focus:bg-panel2 min-w-0 ' +
        className
      }
      onKeyDown={(e) => {
        e.stopPropagation();
        if (e.key === 'Enter') ref.current?.blur();
        if (e.key === 'Escape') {
          if (ref.current) ref.current.value = value;
          ref.current?.blur();
        }
      }}
      onBlur={(e) => {
        const v = e.target.value.trim();
        if (v && v !== value) onCommit(v);
        else e.target.value = value;
        onDone?.();
      }}
    />
  );
}

/** An autofocused one-shot name field, for a rename the caller swaps in and out:
 *  Enter or blur commits, Esc cancels. `onDone` runs exactly once, with the trimmed
 *  new name, or null when cancelled, emptied or unchanged (an unmount can blur it
 *  after Enter already committed). */
export function RenameField({ value, onDone, className = '' }: { value: string; onDone: (v: string | null) => void; className?: string }) {
  // A ref, not state: the blur can land before a re-render would show `done`.
  const done = useRef(false);
  const finish = (v: string | null) => {
    if (done.current) return;
    done.current = true;
    onDone(v && v.trim() && v.trim() !== value ? v.trim() : null);
  };
  return (
    <input
      autoFocus
      defaultValue={value}
      spellCheck={false}
      onFocus={(e) => e.currentTarget.select()}
      onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => {
        e.stopPropagation();
        if (e.key === 'Enter') finish(e.currentTarget.value);
        if (e.key === 'Escape') finish(null);
      }}
      onBlur={(e) => finish(e.currentTarget.value)}
      className={'min-w-0 bg-panel border border-line2 rounded px-1 outline-none ' + className}
    />
  );
}

/** One choice in a popover menu: a title, a line under it, and an optional mark
 *  before (`lead`) and after (`trail`) them. */
export function MenuRow({
  title,
  sub,
  active = false,
  disabled,
  onClick,
  lead,
  trail,
  className = '',
}: {
  title: React.ReactNode;
  sub: React.ReactNode;
  active?: boolean;
  disabled?: boolean;
  onClick: () => void;
  lead?: React.ReactNode;
  trail?: React.ReactNode;
  className?: string;
}) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={
        'flex items-center gap-2 px-2 py-1.5 rounded-md text-left border ' +
        (active ? 'bg-panel2 border-line2' : 'border-transparent hover:bg-panel2') +
        (disabled ? ' opacity-45 pointer-events-none ' : ' ') +
        className
      }
    >
      {lead}
      <div className="min-w-0 flex-1">
        <div className="text-[12px] font-medium truncate">{title}</div>
        <div className="text-[10px] text-fg3 truncate">{sub}</div>
      </div>
      {trail}
    </button>
  );
}
