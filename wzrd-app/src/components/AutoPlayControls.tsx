// Row auto-play's controls (`state/rowAutopilot.ts`): the row header's popover (switch,
// order, the row's play time) and a tile's own section (skip it, or its own play time),
// shown in a clip's settings panel and a generator tile's right-click → Auto-play….

import { useEffect, useState } from 'react';
import type { Autopilot, Hold } from '../state/deckRows';
import { autoplayOn, setRowAutopilot, setSlotAuto, type Slot } from '../state/decks';
import { Popover } from '../ui/Popover';
import { Seg } from '../ui/primitives';

type Unit = 'auto' | 'loops' | 'seconds';
const unitOf = (h: Hold | undefined): Unit => (h?.seconds ? 'seconds' : h?.loops ? 'loops' : 'auto');
const DEFAULT: Record<Exclude<Unit, 'auto'>, number> = { loops: 2, seconds: 30 };

/** "auto", "2×", "30s": a play time in a few characters. */
export function holdLabel(h: Hold | undefined): string {
  return h?.seconds ? `${h.seconds}s` : h?.loops ? `${h.loops}×` : 'auto';
}

/** Auto / N loops / N seconds. `autoLabel` names what Auto means here. */
function HoldPicker({ value, onChange, autoLabel, autoTitle }: { value: Hold | undefined; onChange: (h: Hold) => void; autoLabel: string; autoTitle: string }) {
  const unit = unitOf(value);
  const n = unit === 'auto' ? null : value![unit]!;
  const [text, setText] = useState(n != null ? String(n) : '');
  useEffect(() => setText(n != null ? String(n) : ''), [n]);
  const commit = () => {
    const v = Number(text);
    if (unit !== 'auto' && Number.isFinite(v) && v > 0 && v !== n) onChange({ [unit]: unit === 'loops' ? Math.round(v) : v });
    else setText(n != null ? String(n) : '');
  };
  return (
    <div className="flex items-center gap-1">
      <Seg
        size="xs"
        value={unit}
        onChange={(u) => onChange(u === 'auto' ? {} : { [u]: DEFAULT[u] })}
        options={[
          { id: 'auto', label: autoLabel, title: autoTitle },
          { id: 'loops', label: 'Loops', title: 'A number of whole loops of the clip (a generator has no loop: it keeps its 8 bars)' },
          { id: 'seconds', label: 'Seconds', title: 'A number of seconds, clip or generator' },
        ]}
      />
      {unit !== 'auto' && (
        <input
          type="number"
          min={1}
          step={1}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === 'Enter') (e.target as HTMLInputElement).blur();
            e.stopPropagation(); // deck shortcuts stay out of the field
          }}
          className="num w-[46px] h-[20px] px-1 rounded border border-line2 bg-panel2 text-[10px] text-fg"
        />
      )}
    </div>
  );
}

function Line({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2 min-h-[26px]">
      <span className="w-[58px] shrink-0 text-[10px] text-fg3">{label}</span>
      <div className="flex-1 min-w-0">{children}</div>
    </div>
  );
}

/** The row header's ▾: auto-play's switch, order and the row's play time. */
export function RowAutoPlayPopover({ layer, autopilot, anchor, onClose }: { layer: string; autopilot: Autopilot | null; anchor: HTMLElement | null; onClose: () => void }) {
  const on = autoplayOn(autopilot);
  return (
    <Popover anchor={anchor} onClose={onClose} width={280}>
      <div className="flex flex-col gap-1" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between text-[11px] text-fg pb-1 border-b border-line">
          Auto-play
          <button
            role="switch"
            aria-checked={on}
            onClick={() => void setRowAutopilot(layer, { off: on })}
            className={'relative w-7 h-4 rounded-full transition-colors ' + (on ? 'bg-deck' : 'bg-panel2 ring-1 ring-inset ring-line2')}
            title={on ? 'Auto-play is on — click to turn it off' : 'Auto-play is off — click to turn it on: plays the next tile each time one’s time is up, on the leg the row plays; waits for your first click'}
          >
            <span className={'absolute top-0.5 left-0.5 w-3 h-3 rounded-full shadow transition-transform ' + (on ? 'translate-x-3 bg-black' : 'translate-x-0 bg-fg3')} />
          </button>
        </div>
        <Line label="Order">
          <Seg
            size="xs"
            value={autopilot?.mode ?? 'next'}
            onChange={(mode) => void setRowAutopilot(layer, { mode })}
            options={[
              { id: 'next', label: 'Row order', title: 'Left to right, then round again' },
              { id: 'random', label: 'Shuffle', title: 'Each tile once in a random order, then a new order; never the same tile twice in a row' },
            ]}
          />
        </Line>
        <Line label="Play time">
          <HoldPicker
            value={autopilot?.hold}
            onChange={(hold) => void setRowAutopilot(layer, { hold })}
            autoLabel="Auto"
            autoTitle="One loop of a clip, 8 bars of a generator"
          />
        </Line>
        <div className="text-[10px] text-fg4 pt-1 border-t border-line">
          A tile can have its own time or be skipped: right-click it. NEW tiles are always skipped.
        </div>
      </div>
    </Popover>
  );
}

/** A tile's own auto-play settings: in the clip settings panel and the generator popover. */
export function TileAutoPlay({ slot }: { slot: NonNullable<Slot> }) {
  const a = slot.auto;
  return (
    <>
      <Line label="Auto-play">
        <Seg
          size="xs"
          value={a?.off ? 'skip' : 'play'}
          onChange={(v) => void setSlotAuto(slot.path, { off: v === 'skip' })}
          options={[
            { id: 'play', label: 'Plays', title: 'The row’s auto-play may pick this tile' },
            { id: 'skip', label: 'Skip', title: 'Auto-play never picks it; a click still plays it' },
          ]}
        />
      </Line>
      <Line label="Play time">
        <HoldPicker value={a} onChange={(hold) => void setSlotAuto(slot.path, { hold })} autoLabel="Row’s" autoTitle="The row’s auto-play time (its ▾)" />
      </Line>
    </>
  );
}

/** A generator tile's right-click → Auto-play…: the tile section on its own. */
export function TileAutoPlayPopover({ slot, anchor, onClose }: { slot: NonNullable<Slot>; anchor: HTMLElement | null; onClose: () => void }) {
  return (
    <Popover anchor={anchor} onClose={onClose} width={280}>
      <div className="flex flex-col gap-1">
        <TileAutoPlay slot={slot} />
      </div>
    </Popover>
  );
}
