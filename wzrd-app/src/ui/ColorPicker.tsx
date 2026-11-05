// A colour picker that always shows the active colour: a marker on the
// saturation/value field and the hue strip, a "was → now" swatch pair, and the
// hex. Replaces <input type="color">, whose macOS popover is a fixed swatch
// grid with no mark for the current value.

import { useEffect, useRef, useState } from 'react';
import { Popover } from './Popover';
import { trackPointer } from './trackPointer';

type Hsv = { h: number; s: number; v: number };

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));

function hexToHsv(hex: string): Hsv {
  const n = parseInt(hex.slice(1, 7), 16) || 0;
  const r = ((n >> 16) & 255) / 255, g = ((n >> 8) & 255) / 255, b = (n & 255) / 255;
  const max = Math.max(r, g, b), d = max - Math.min(r, g, b);
  let h = 0;
  if (d) h = max === r ? ((g - b) / d + 6) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return { h: h * 60, s: max ? d / max : 0, v: max };
}

function hsvToHex({ h, s, v }: Hsv): string {
  const f = (k: number) => {
    const x = (k + h / 60) % 6;
    return v - v * s * Math.max(0, Math.min(x, 4 - x, 1));
  };
  return '#' + [f(5), f(3), f(1)].map((c) => Math.round(c * 255).toString(16).padStart(2, '0')).join('');
}

const PRESETS = ['#ffffff', '#ffe9c4', '#ff9a3c', '#ff3b30', '#ff4fd8', '#9b5cff', '#3b6bff', '#38e1ff', '#4dff88', '#f5ff3b'];

export function ColorPicker({
  anchor,
  value,
  onChange,
  onClose,
}: {
  anchor: HTMLElement;
  value: string;
  onChange: (hex: string) => void;
  onClose: () => void;
}) {
  const hex = value.toLowerCase();
  const [was] = useState(hex);
  // Local HSV so hue and saturation survive passing through grey/black, where
  // the hex alone can't carry them.
  const [hsv, setHsv] = useState<Hsv>(() => hexToHsv(hex));
  const [draft, setDraft] = useState(hex);
  useEffect(() => {
    if (hsvToHex(hsv) !== hex) setHsv(hexToHsv(hex));
    setDraft(hex);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hex]);

  const set = (next: Hsv) => {
    setHsv(next);
    const out = hsvToHex(next);
    if (out !== hex) onChange(out);
  };

  const field = useRef<HTMLDivElement>(null);
  const strip = useRef<HTMLDivElement>(null);
  const drag = (ref: React.RefObject<HTMLDivElement>, apply: (x: number, y: number) => void) => (e: React.PointerEvent) => {
    const el = ref.current;
    if (!el) return;
    e.preventDefault();
    const at = (ev: { clientX: number; clientY: number }) => {
      const r = el.getBoundingClientRect();
      apply(clamp01((ev.clientX - r.left) / r.width), clamp01((ev.clientY - r.top) / r.height));
    };
    at(e);
    trackPointer(at, () => {});
  };

  const commitDraft = () => {
    const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(draft.trim());
    if (!m) return setDraft(hex);
    const full = '#' + (m[1].length === 3 ? m[1].split('').map((c) => c + c).join('') : m[1]).toLowerCase();
    setHsv(hexToHsv(full));
    if (full !== hex) onChange(full);
  };

  return (
    <Popover anchor={anchor} width={232} onClose={onClose}>
      <div className="flex flex-col gap-2">
        <div
          ref={field}
          className="relative h-36 rounded-md cursor-crosshair touch-none"
          style={{
            background: `linear-gradient(to top, #000, transparent), linear-gradient(to right, #fff, ${hsvToHex({ h: hsv.h, s: 1, v: 1 })})`,
          }}
          onPointerDown={drag(field, (x, y) => set({ ...hsv, s: x, v: 1 - y }))}
        >
          <span
            className="absolute w-3.5 h-3.5 -ml-[7px] -mt-[7px] rounded-full border-2 border-white shadow-[0_0_0_1px_rgba(0,0,0,.6)] pointer-events-none"
            style={{ left: `${hsv.s * 100}%`, top: `${(1 - hsv.v) * 100}%`, background: hex }}
          />
        </div>
        <div
          ref={strip}
          className="relative h-3 rounded-full cursor-pointer touch-none"
          style={{ background: 'linear-gradient(to right,#f00,#ff0,#0f0,#0ff,#00f,#f0f,#f00)' }}
          onPointerDown={drag(strip, (x) => set({ ...hsv, h: Math.min(x * 360, 359.9) }))}
        >
          <span
            className="absolute top-1/2 w-3.5 h-3.5 -ml-[7px] -mt-[7px] rounded-full border-2 border-white shadow-[0_0_0_1px_rgba(0,0,0,.6)] pointer-events-none"
            style={{ left: `${(hsv.h / 360) * 100}%`, background: hsvToHex({ h: hsv.h, s: 1, v: 1 }) }}
          />
        </div>
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-16 rounded-md overflow-hidden border border-line2 shrink-0">
            <button
              className="flex-1"
              style={{ background: was }}
              title={`Before: ${was} (click to go back)`}
              onClick={() => {
                setHsv(hexToHsv(was));
                if (was !== hex) onChange(was);
              }}
            />
            <span className="flex-1" style={{ background: hex }} title={`Now: ${hex}`} />
          </div>
          <input
            className="num flex-1 min-w-0 h-7 rounded-md border border-line bg-panel2 px-2 text-[11px] text-fg outline-none focus:border-line2"
            value={draft}
            spellCheck={false}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={commitDraft}
            onKeyDown={(e) => e.key === 'Enter' && commitDraft()}
          />
        </div>
        <div className="flex gap-1">
          {PRESETS.map((p) => (
            <button
              key={p}
              className={
                'flex-1 h-4 rounded-sm border ' +
                (p === hex ? 'border-white ring-1 ring-white' : 'border-line2 hover:border-fg3')
              }
              style={{ background: p }}
              title={p}
              onClick={() => {
                setHsv(hexToHsv(p));
                if (p !== hex) onChange(p);
              }}
            />
          ))}
        </div>
      </div>
    </Popover>
  );
}
