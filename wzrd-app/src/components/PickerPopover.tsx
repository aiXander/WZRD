// The one effect picker popover (show-room decision 21): FX | Generators tabs over
// the curated cards (`EffectPicker`). It serves "+ Add effect" in the FX stack, the
// source card's Replace (a clip ↔ a generator) and a deck row's ✦. A pick closes it;
// opening it marks the New section seen (the NEW dot on "+ Add effect").

import { useEffect, useState } from 'react';
import { markNewSeen } from '../state/effectLibrary';
import { Popover } from '../ui/Popover';
import { Seg } from '../ui/primitives';
import { EffectPicker } from './EffectPicker';

export type PickKind = 'effects' | 'generators';

export function PickerPopover({
  anchor,
  current = null,
  kinds = ['effects', 'generators'],
  initial,
  hint,
  onClose,
  onPick,
}: {
  anchor: HTMLElement;
  current?: string | null;
  /** The tabs shown, in order; one hides the switch. */
  kinds?: PickKind[];
  initial?: PickKind;
  /** One line under the tabs: what a pick does here. */
  hint?: Partial<Record<PickKind, string>>;
  onClose: () => void;
  onPick: (name: string, kind: PickKind) => void;
}) {
  const [kind, setKind] = useState<PickKind>(initial ?? kinds[0]);
  useEffect(() => markNewSeen(), []);
  return (
    <Popover anchor={anchor} onClose={onClose} width={360}>
      <div className="max-h-[65vh] overflow-auto px-3 py-2 bg-panel rounded-lg">
        {kinds.length > 1 && (
          <div className="flex items-center gap-2 pb-2">
            <Seg<PickKind>
              size="xs"
              value={kind}
              onChange={setKind}
              options={[
                { id: 'effects', label: 'FX', title: 'Shaders that change the picture they read' },
                { id: 'generators', label: 'Generators', title: 'Shaders that make their own picture' },
              ].filter((o) => kinds.includes(o.id as PickKind)) as { id: PickKind; label: string; title: string }[]}
            />
            {hint?.[kind] && <span className="min-w-0 truncate text-[10px] text-fg4">{hint[kind]}</span>}
          </div>
        )}
        <EffectPicker
          kind={kind}
          current={current}
          onPick={(name) => {
            onClose();
            onPick(name, kind);
          }}
        />
      </div>
    </Popover>
  );
}
