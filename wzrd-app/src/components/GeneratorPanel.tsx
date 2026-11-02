// The Design room's Generators tab: the library's shaders that make their own
// picture, curated like effects (same picker, `kind="generators"`). The deck plays
// them; this is where they live, so taking a slot out of a deck loses nothing but
// that slot's dials. A card click plays on the picked row, through the row's slot
// for that shader if it has one, so repeated clicks don't pile up slots.

import { generatorOn, stopSlot } from '../state/clips';
import { playGenerator } from '../state/decks';
import { targetGroup, targetName, type Layer } from '../state/scene';
import { useStore } from '../state/store';
import { Panel } from '../ui/primitives';
import { EffectPicker } from './EffectPicker';

export function GeneratorPanel({ tabs, layers, target }: { tabs: React.ReactNode; layers: Layer[]; target: string | null }) {
  const pack = useStore((s) => s.pack);
  const playing = target ? generatorOn(layers, target) : null;

  function pick(name: string) {
    const st = useStore.getState();
    if (!target) return st.toast('Pick a row in the clips first, or drag this onto one', 'warn');
    if (playing?.effect !== name) return void playGenerator(name, target);
    stopSlot(target, playing.path);
    // The stopped layer took the selection with it: stay on the row, for the next card.
    const group = targetGroup(target);
    st.setSelectedRegionId(group != null ? null : target);
    st.setSelectedGroupId(group);
  }

  return (
    <Panel
      title={tabs}
      right={<span className="text-[10px] text-fg4 truncate">{target ? `on ${targetName(pack, target)}` : 'pick a row'}</span>}
      bodyClassName="overflow-hidden"
    >
      <div data-drag-scroll className="h-full overflow-auto px-3 py-2">
        <EffectPicker kind="generators" current={playing?.effect ?? null} onPick={pick} />
      </div>
    </Panel>
  );
}
