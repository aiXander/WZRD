// A master slider: a vertical Fader, optionally with a mode that picks how the
// value is applied (the clip-fade master's fade mode). The mode has no row of its
// own: the fader's label is the control (a tiny ▾), a click opens a menu of the
// modes with the current one ticked, so every track in the bank lines up.

import { useRef, useState } from 'react';
import { ContextMenu } from './ContextMenu';
import { Fader, type FaderProps } from './Fader';

export type MasterFaderMode = {
  value: number;
  options: { value: number; label: string; title?: string }[];
  onChange: (value: number) => void;
  title?: string;
};

export function MasterFader({ mode, label, ...fader }: Omit<FaderProps, 'orientation'> & { mode?: MasterFaderMode }) {
  return (
    <div className="flex flex-col min-h-0 min-w-0">
      <Fader {...fader} label={mode ? <ModeLabel label={label} mode={mode} /> : label} orientation="v" className="flex-1 min-h-0" />
    </div>
  );
}

function ModeLabel({ label, mode }: { label: React.ReactNode; mode: MasterFaderMode }) {
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  // The menu closes on any outside press, this label's too: a press while it was
  // open must not open it again on the click that follows.
  const wasOpen = useRef(false);
  const current = mode.options.find((o) => o.value === mode.value);
  return (
    <>
      <button
        type="button"
        className="label leading-tight inline-flex items-center gap-0.5 rounded-sm px-0.5 hover:text-fg hover:bg-panel2"
        title={`${mode.title ?? 'Mode'}: ${current?.label ?? '?'}${current?.title ? `\n${current.title}` : ''}\nClick to change`}
        aria-haspopup="menu"
        onPointerDown={() => (wasOpen.current = menu != null)}
        onClick={(e) => {
          if (wasOpen.current) return;
          const r = e.currentTarget.getBoundingClientRect();
          setMenu({ x: r.left, y: r.bottom + 2 });
        }}
      >
        {label}
        <span className="text-[8px] opacity-70">▾</span>
      </button>
      {menu && (
        <ContextMenu
          x={menu.x}
          y={menu.y}
          items={[
            ...(mode.title ? [{ heading: mode.title }] : []),
            ...mode.options.map((o) => ({ label: o.label, title: o.title, checked: o.value === mode.value, onClick: () => mode.onChange(o.value) })),
          ]}
          onClose={() => setMenu(null)}
        />
      )}
    </>
  );
}
