// Master effects: the scene's `post` chain, filters over the whole composite after every
// layer, cut to the regions' union so the dark between regions stays dark (render-engine.md
// §2.1). The show's look (a grade, grain, a glow) in one place. Room-wide like the masters:
// every edit reaches both legs at once (`actions.ts`, "master effects"), so they never arm
// TAKE. The Show room's Masters tab, under the master faders (`Show.tsx`); the layer's FX
// stack is the other tab. The header's ▾ folds the list to the picked effect's row, so
// a long chain leaves its dials the height.

import { useMemo, useState } from 'react';
import {
  addMasterEffect,
  duplicateMasterEffect,
  moveMasterEffect,
  removeMasterEffect,
  fxStrength,
  replaceMasterEffect,
  setMasterEffectStrength,
} from '../state/actions';
import { effectLabel, makeSettingsDefault, useEffectNames } from '../state/effectLibrary';
import { isDriver, parseScene, type Layer, type Stage } from '../state/scene';
import { useStore } from '../state/store';
import { chainGrip, useAddSpec, DIALS_PANE, EntryTools, Row, STRENGTH_TITLE, useDialItems } from './FxStack';
import { Dials } from './LayerParams';
import { oneOf, useStoredChoice } from '../ui/useStoredChoice';

/** The draft's master effects, the same array back while they hold (telemetry and
 *  other layers' edits don't re-render). The legs carry the same list. */
function postReader() {
  let json: string | null = null;
  let key = '';
  let post: Stage[] = [];
  return (next: string): Stage[] => {
    if (next === json) return post;
    json = next;
    const found = parseScene(next)?.post ?? [];
    const nextKey = JSON.stringify(found);
    if (nextKey !== key) {
      key = nextKey;
      post = found;
    }
    return post;
  };
}

function useMasterEffects(): Stage[] {
  const read = useMemo(postReader, []);
  return useStore((s) => read(s.sceneJson));
}

/** A master effect in the shape `Dials` reads: one surface, the whole canvas. */
const asLayer = (p: Stage): Layer => ({ id: p.id, select: { canvas: true }, effect: p.effect, params: p.params ?? {} });

export function MasterEffectsPanel() {
  useEffectNames();
  const post = useMasterEffects();
  const [focusId, setFocusId] = useState<string | null>(null);
  const focused = post.find((p) => p.id === focusId) ?? post.at(-1) ?? null;
  const [fold, setFold] = useStoredChoice('wzrd.show.masterFxFolded', '0', oneOf('0', '1'));
  // Folding needs something to fold: two or more effects.
  const folded = fold === '1' && post.length > 1;
  const ids = post.map((q) => q.id);
  useAddSpec({
    title: 'Add a master effect: it runs over the whole wall, after the ones above, on the cue and the wall at once',
    kinds: ['effects'],
    hint: { effects: 'runs over the whole wall, after the ones above' },
    // Masters land on both legs at once: the wall too.
    leg: 'live',
    onPick: (name, _kind, again) => (again && focused ? replaceMasterEffect(focused.id, name) : setFocusId(addMasterEffect(name))),
  });
  return (
    <section className="scope-master flex flex-col h-full min-h-0 min-w-0 border border-line rounded-lg bg-panel">
      <header className="flex items-center gap-2 h-8 px-3 border-b border-line shrink-0">
        <span className="label scope-text">Master effects</span>
        <span className="flex-1 min-w-0 truncate text-[10px] text-fg4">every layer · cue and wall</span>
        {post.length > 1 && (
          <button
            type="button"
            onClick={() => setFold(folded ? '0' : '1')}
            title={folded ? `Show all ${post.length} master effects` : 'Fold the list to the picked effect: more room for its dials'}
            className="shrink-0 flex items-center gap-1 h-5 px-1 rounded-sm text-[10px] text-fg3 hover:text-fg hover:bg-panel2"
          >
            {folded && <span className="font-mono">+{post.length - 1}</span>}
            <span className="text-[11px] leading-none">{folded ? '▸' : '▾'}</span>
          </button>
        )}
      </header>
      <div data-drag-scroll data-chain-list className="shrink-0 max-h-[50%] overflow-auto p-2 flex flex-col gap-[3px] border-b border-line">
        {post.map((p, i) => (folded && p.id !== focused?.id) ? null : (
          <MasterRow
            key={p.id}
            entry={p}
            index={i}
            ids={ids}
            active={focused?.id === p.id}
            onFocus={() => setFocusId(p.id)}
            onSelect={setFocusId}
          />
        ))}
        {post.length === 0 && (
          <div className="px-1 pt-1 text-[11px] text-fg3 leading-snug">
            Effects here run over the whole wall, on top of every layer, on the cue and the wall at once: the show's look
            (a grade, grain, a glow). Whatever they spread stays on the regions: the dark between them stays dark. Add one with + (top right).
          </div>
        )}
      </div>
      <div data-drag-scroll className={focused ? DIALS_PANE : 'flex-1 min-h-0'}>
        {focused && (
          <Dials layer={asLayer(focused)} leg="design" hideImage />
        )}
      </div>
    </section>
  );
}

function MasterRow({
  entry,
  index,
  ids,
  active,
  onFocus,
  onSelect,
}: {
  entry: Stage;
  index: number;
  /** Every master effect's id, in order. */
  ids: string[];
  active: boolean;
  onFocus: () => void;
  onSelect: (id: string) => void;
}) {
  const count = ids.length;
  const move = (to: number) => moveMasterEffect(entry.id, to);
  const strength = useStore((s) => fxStrength(s.overrides.design[entry.id]));
  const modulated = Object.values(entry.params ?? {}).some((v) => isDriver(v));
  const extra = useDialItems(entry.effect, () => void makeSettingsDefault(entry.effect as string, { layer: asLayer(entry), leg: 'design' }));
  return (
    <Row
      scope="master"
      step={`MFX ${index + 1}`}
      name={effectLabel(entry.effect)}
      active={active}
      onClick={onFocus}
      strength={strength}
      drag={{ id: entry.id, onGrip: chainGrip(ids, entry.id, move) }}
      title={`${effectLabel(entry.effect)}: master effect ${index + 1} of ${count}, top runs first. Click for its dials, drag to reorder`}
      modulated={modulated}
      tools={
        <EntryTools
          strength={strength}
          onStrength={(v) => setMasterEffectStrength(entry.id, v)}
          midi={`mfx.${index + 1}.strength`}
          title={STRENGTH_TITLE + '. Cue and wall, now'}
          index={index}
          count={count}
          effect={entry.effect}
          onMove={move}
          onReplace={(name) => replaceMasterEffect(entry.id, name)}
          onDuplicate={() => {
            const id = duplicateMasterEffect(entry.id);
            if (id) onSelect(id);
          }}
          onRemove={() => removeMasterEffect(entry.id)}
          extra={extra}
        />
      }
    />
  );
}
