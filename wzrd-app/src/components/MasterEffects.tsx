// Master effects: the scene's `post` chain, filters over the whole composite after every
// layer, cut to the regions' union so the dark between regions stays dark (render-engine.md
// §2.1). The show's look (a grade, grain, a glow) in one place. Room-wide like the masters:
// every edit reaches both legs at once (`actions.ts`, "master effects"), so they never arm
// TAKE. Opened from the Masters title bar; it takes the side column's FX stack slot, so the
// stage stays uncovered (a modal would hide the native preview under it).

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
import { Btn } from '../ui/primitives';
import { AddPicker, chainGrip, DIALS_PANE, EntryTools, Row, STRENGTH_TITLE, useDialItems } from './FxStack';
import { Dials } from './LayerParams';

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

/** How many master effects run (not bypassed), for the Masters title bar's button. */
function useRunningMasterEffects(): number {
  const post = useMasterEffects();
  return useStore((s) => post.filter((p) => fxStrength(s.overrides.design[p.id]) > 0).length);
}

/** A master effect in the shape `Dials` reads: one surface, the whole canvas. */
const asLayer = (p: Stage): Layer => ({ id: p.id, select: { canvas: true }, effect: p.effect, params: p.params ?? {} });

export function MasterEffectsPanel({ onClose }: { onClose: () => void }) {
  useEffectNames();
  const post = useMasterEffects();
  const [focusId, setFocusId] = useState<string | null>(null);
  const focused = post.find((p) => p.id === focusId) ?? post.at(-1) ?? null;
  return (
    <section className="scope-master flex flex-col h-full min-h-0 min-w-0 border border-line rounded-lg bg-panel">
      <header className="flex items-center gap-2 h-8 px-3 border-b border-line shrink-0">
        <span className="label scope-text">Master effects</span>
        <span className="min-w-0 truncate text-[10px] text-fg4">every layer · cue and wall</span>
        <div className="flex-1" />
        <Btn size="xs" tone="ghost" square onClick={onClose} title="Back to the layer's FX stack" ariaLabel="Close master effects">
          ✕
        </Btn>
      </header>
      <div data-drag-scroll data-chain-list className="shrink-0 max-h-[50%] overflow-auto p-2 flex flex-col gap-1 border-b border-line">
        {post.map((p, i) => (
          <MasterRow
            key={p.id}
            entry={p}
            index={i}
            ids={post.map((q) => q.id)}
            active={focused?.id === p.id}
            onFocus={() => setFocusId(p.id)}
            onSelect={setFocusId}
          />
        ))}
        <AddMasterEffect
          onPick={(name, again) => (again && focused ? replaceMasterEffect(focused.id, name) : setFocusId(addMasterEffect(name)))}
        />
        {post.length === 0 && (
          <div className="px-1 pt-1 text-[11px] text-fg3 leading-snug">
            Effects here run over the whole wall, on top of every layer, on the cue and the wall at once: the show's look
            (a grade, grain, a glow). Whatever they spread stays on the regions: the dark between them stays dark.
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
      tools={
        <>
          {modulated && <span className="w-1.5 h-1.5 rounded-full bg-design shrink-0" title="A dial here is modulated" />}
          <EntryTools
            strength={strength}
            onStrength={(v) => setMasterEffectStrength(entry.id, v)}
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
        </>
      }
    />
  );
}

function AddMasterEffect({ onPick }: { onPick: (name: string, again: boolean) => void }) {
  return (
    <AddPicker
      label="+ Add master effect"
      title="Run an effect over the whole wall: it goes last, reading the ones above it"
      kinds={['effects']}
      hint={{ effects: 'runs over the whole wall, after the ones above' }}
      // Masters land on both legs at once: the wall too.
      leg="live"
      onPick={(name, _kind, again) => onPick(name, again)}
    />
  );
}

/** The Masters title bar's way in: lit while any master effect runs. */
export function MasterEffectsButton({ open, onClick }: { open: boolean; onClick: () => void }) {
  const running = useRunningMasterEffects();
  return (
    <Btn
      size="xs"
      tone="ghost"
      active={open}
      onClick={onClick}
      title={
        (open ? 'Close the master effects' : 'Master effects: effects over the whole wall, on every layer, cue and wall at once') +
        (running ? `\n${running} running now` : '')
      }
    >
      Master FX
      {running > 0 && <span className="ml-1 px-1 rounded bg-design/25 text-design text-[9px] font-semibold">{running}</span>}
    </Btn>
  );
}
