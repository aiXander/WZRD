// ⇧-click regions to make a group: the floating "Group N regions…" on the stage and
// the side panel's button. (Groups are also made by "+ New layer" when its ticked
// set is no region, no group and not all: `actions.ts::selectorFor`.)

import { useState } from 'react';
import { createGroup } from '../state/actions';
import { prettify } from '../state/scene';
import { useStore } from '../state/store';
import { NamePrompt } from '../ui/media/NamePrompt';
import { Btn } from '../ui/primitives';

/** "Group N regions…": names the ⇧-clicked set. In the Show room's side panel when
 *  regions are picked and nothing is aimed, and floating on the map, where the picking happens. */
export function GroupButton({ wide }: { wide?: boolean }) {
  const n = useStore((s) => s.regionSet.length);
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  return (
    <>
      <Btn
        tone="design"
        active
        size={wide ? 'md' : 'xs'}
        onClick={(e) => setAnchor(e.currentTarget as HTMLElement)}
        title="Name a new group of the picked regions"
      >
        Group {n} region{n === 1 ? '' : 's'}…
      </Btn>
      {anchor && (
        <NamePrompt
          anchor={anchor}
          suggestions={[]}
          initial=""
          title={`Name this group of ${n} region${n === 1 ? '' : 's'}`}
          action="Group"
          placeholder="windows"
          onSubmit={(name) => void createGroup(name)}
          onClose={() => setAnchor(null)}
        />
      )}
    </>
  );
}

/** Floats over the map while ⇧-click means something: building a set to group,
 *  or editing the selected group's members. */
export function GroupPicksOverlay() {
  const pack = useStore((s) => s.pack);
  const n = useStore((s) => s.regionSet.length);
  const setRegionSet = useStore((s) => s.setRegionSet);
  const selectedGroup = useStore((s) => (pack?.groups.some((g) => g.id === s.selectedGroupId) ? s.selectedGroupId : null));
  if (!selectedGroup && !n) return null;
  return (
    <div className="absolute z-10 top-2 left-1/2 -translate-x-1/2 flex items-center gap-1.5 h-8 pl-3 pr-1.5 rounded-full border border-design/60 bg-raised/95 shadow-lg whitespace-nowrap text-[11px] text-fg2">
      {selectedGroup ? (
        <span className="pr-1.5">⇧-click regions to add or remove them from {prettify(selectedGroup)}</span>
      ) : (
        <>
          <GroupButton />
          <Btn size="xs" tone="ghost" square onClick={() => setRegionSet([])} title="Clear the picked regions">
            ×
          </Btn>
        </>
      )}
    </div>
  );
}
