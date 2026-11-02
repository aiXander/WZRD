// A master slider: a vertical Fader, optionally with a dropdown under it that
// picks how the value is applied (the clip-fade master's fade mode).
//
// In a bank where one master has a mode, pass `reserveMode` to the others: the
// dropdown's height stays empty under them, so every track lines up.

import { Fader, type FaderProps } from './Fader';

export type MasterFaderMode = {
  value: number;
  options: { value: number; label: string; title?: string }[];
  onChange: (value: number) => void;
  title?: string;
};

export function MasterFader({
  mode,
  reserveMode,
  ...fader
}: Omit<FaderProps, 'orientation'> & { mode?: MasterFaderMode; reserveMode?: boolean }) {
  return (
    <div className="flex flex-col min-h-0 min-w-0 gap-1.5">
      <Fader {...fader} orientation="v" className="flex-1 min-h-0" />
      {mode ? (
        <select
          value={mode.value}
          onChange={(e) => mode.onChange(Number(e.target.value))}
          title={mode.options.find((o) => o.value === mode.value)?.title ?? mode.title}
          className="h-6 w-full min-w-0 shrink-0 text-[11px] py-0"
        >
          {mode.options.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
      ) : (
        reserveMode && <div className="h-6 shrink-0" />
      )}
    </div>
  );
}
