// The one effect picker popover: FX | Generators tabs over
// the curated cards (`EffectPicker`). It serves "+ Add effect" in the FX stack, the
// source card's Replace (a clip ↔ a generator), a deck row's ✦ and the master effects.
// A pick applies at once and the picker stays open, so the operator can cycle the
// library during a show: each caller swaps what the previous pick of the session put
// in (`again`) instead of stacking; deleting the last pick from WZRD (it stays open for that)
// ends the swap. ✕, Esc or a press outside closes it. Its frame
// takes the aimed leg's colour, with a LIVE chip when picks land on the wall. The tab
// and each tab's scroll are remembered across opens (the tab across restarts too).
// Opening it marks the New section seen (the NEW dot on "+ Add effect").

import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { LegName } from '../api/ipc';
import { markNewSeen } from '../state/effectLibrary';
import { useControlLeg, useStore } from '../state/store';
import { Popover } from '../ui/Popover';
import { Seg } from '../ui/primitives';
import { EffectPicker } from './EffectPicker';

export type PickKind = 'effects' | 'generators';

const KIND_KEY = 'wzrd.picker.kind';
let lastKind: PickKind | null = (() => {
  try {
    const v = localStorage.getItem(KIND_KEY);
    return v === 'effects' || v === 'generators' ? v : null;
  } catch {
    return null;
  }
})();
const scrollOf: Partial<Record<PickKind, number>> = {};

function rememberKind(k: PickKind) {
  lastKind = k;
  try {
    localStorage.setItem(KIND_KEY, k);
  } catch {
    /* private window: remembered for this session only */
  }
}

export function PickerPopover({
  anchor,
  current = null,
  kinds = ['effects', 'generators'],
  initial,
  hint,
  leg,
  onClose,
  onPick,
}: {
  anchor: HTMLElement;
  current?: string | null;
  /** The tabs shown, in order; one hides the switch. */
  kinds?: PickKind[];
  /** The tab when none is remembered (or the remembered one isn't offered here). */
  initial?: PickKind;
  /** One line under the tabs: what a pick does here. */
  hint?: Partial<Record<PickKind, string>>;
  /** The leg picks land on, for the frame colour (per tab, or one for all); default the aim's. */
  leg?: LegName | Partial<Record<PickKind, LegName>>;
  onClose: () => void;
  /** `again`: the previous pick of this open picker was the same kind, so swap what
   *  it put in rather than adding another. */
  onPick: (name: string, kind: PickKind, again: boolean) => void;
}) {
  const [kind, setKind] = useState<PickKind>(lastKind && kinds.includes(lastKind) ? lastKind : initial ?? kinds[0]);
  const [picked, setPicked] = useState<Partial<Record<PickKind, string>>>({});
  const pickedKind = useRef<PickKind | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const aimed = useControlLeg();
  const live = ((typeof leg === 'string' ? leg : leg?.[kind]) ?? aimed) === 'live';
  useEffect(() => markNewSeen(), []);
  // A pick deleted from WZRD (right-click → Delete) is already off the layer: the next
  // pick adds again, or it would swap out an effect the operator kept.
  const catalog = useStore((s) => s.catalog);
  useEffect(() => {
    const k = pickedKind.current;
    const name = k && picked[k];
    if (!k || !name || catalog[name]) return;
    pickedKind.current = null;
    setPicked((p) => ({ ...p, [k]: undefined }));
  }, [catalog, picked]);
  useLayoutEffect(() => {
    if (scroller.current) scroller.current.scrollTop = scrollOf[kind] ?? 0;
  }, [kind]);
  const switchTo = (k: PickKind) => {
    setKind(k);
    if (kinds.length > 1) rememberKind(k);
  };
  return (
    <Popover anchor={anchor} onClose={onClose} width={360} frame={live ? 'border-live ring-1 ring-live' : 'border-design/70'}>
      <div className="flex items-center gap-2 px-1 pb-2">
        {kinds.length > 1 && (
          <Seg<PickKind>
            size="xs"
            value={kind}
            onChange={switchTo}
            options={[
              { id: 'effects', label: 'FX', title: 'Shaders that change the picture they read' },
              { id: 'generators', label: 'Generators', title: 'Shaders that make their own picture' },
            ].filter((o) => kinds.includes(o.id as PickKind)) as { id: PickKind; label: string; title: string }[]}
          />
        )}
        {hint?.[kind] && <span className="min-w-0 truncate text-[10px] text-fg4">{hint[kind]}</span>}
        <div className="flex-1" />
        {live ? (
          <span className="shrink-0 px-1.5 rounded-sm bg-live text-white text-[10px] font-semibold tracking-wide" title="Picks land on the wall now">
            LIVE
          </span>
        ) : (
          <span className="shrink-0 px-1.5 rounded-sm border border-design/70 text-design text-[10px] font-semibold tracking-wide" title="Picks land on the cue: TAKE sends them">
            CUE
          </span>
        )}
        <button
          className="shrink-0 w-5 h-5 grid place-items-center rounded text-fg3 hover:text-fg hover:bg-panel2 text-[12px]"
          onClick={onClose}
          title="Close (Esc)"
          aria-label="Close the picker"
        >
          ✕
        </button>
      </div>
      <div
        ref={scroller}
        onScroll={(e) => (scrollOf[kind] = e.currentTarget.scrollTop)}
        className="max-h-[65vh] overflow-auto px-3 py-2 bg-panel rounded-lg"
      >
        <EffectPicker
          kind={kind}
          current={current ?? picked[kind] ?? null}
          onPick={(name) => {
            const again = pickedKind.current === kind;
            pickedKind.current = kind;
            setPicked((p) => ({ ...p, [kind]: name }));
            onPick(name, kind, again);
          }}
        />
      </div>
    </Popover>
  );
}
