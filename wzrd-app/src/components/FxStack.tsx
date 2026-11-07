// The FX stack (show-room-redesign D6): the side panel's Effects view of the picked
// layer. On top, always in view, the chain as a compact list in signal order: a source
// row (the clip, or the generator the chain starts from), then one row per effect, the
// last being the layer's own; each effect with a bypass toggle (the `@bypass` pin: zero
// rebuild, playable on the wall) and a ⋮ menu (move, replace, duplicate, remove); then
// "+ Add effect / generator", which opens the picker popover (FX | Generators,
// `PickerPopover.tsx`, open until closed): an effect appends (the next card swaps it),
// a generator becomes the chain's source on the layer's row. Under the list, the dials of the one row picked (default: the last).
//
// Works on the aim's leg, like the rest of the side panel: a cue edits the draft,
// the wall the wall (structure through `commitToWall`, bypass as a wall pin). The
// chain read/write rules live in `state/fxChain.ts`; the edits in `actions.ts`.
//
// The `layer` the room hands in is its structure (`scene.ts::layerStructure`: params
// cut to the bound clips, so a dial drag doesn't re-render the deck). The stack reads
// the same layer whole from the aim's scene (`useSceneLayer`), or every dial would
// show its default, no modulation would show, and a released dial would snap back.

import { useEffect, useMemo, useRef, useState } from 'react';
import type { LegName } from '../api/ipc';
import {
  addChainEffect,
  aimLayer,
  createLayer,
  duplicateChainEffect,
  legSceneJson,
  moveChainEffect,
  removeChainEffect,
  replaceChainEffect,
  fxStrength,
  replaceLastChainEffect,
  setChainStrength,
} from '../state/actions';
import { isGeneratorLayer } from '../state/clips';
import { layerRow, playGenerator } from '../state/decks';
import { effectLabel, makeSettingsDefault, useEffectNames, useUnseenNew } from '../state/effectLibrary';
import { readChain, type Chain, type ChainEntry } from '../state/fxChain';
import { isDriver, parseScene, selectForTarget, stageAsLayer, type Layer } from '../state/scene';
import { useControlLeg, useStore } from '../state/store';
import { AGENT_REF_LABEL, AGENT_REF_TITLE, copyFxRef } from '../ui/agentRef';
import { Fader } from '../ui/Fader';
import { Popover } from '../ui/Popover';
import { LayerHeader } from './LayerInspector';
import { PickerPopover } from './PickerPopover';
import { Dials, ImageRow } from './LayerParams';

const select = (id: string) => useStore.getState().setSelectedLayerId(id);

export function FxStack({
  lead,
  layer,
  target,
  empty,
  onCreate,
}: {
  /** The aim's leg badge, which leads the header row. */
  lead: React.ReactNode;
  layer: Layer | null;
  /** The picked row: where a generator picked from "+ Add effect" plays. */
  target: string | null;
  /** The header while the picked target has no layer. */
  empty: React.ReactNode;
  /** The target has no layer: its first effect creates it (as a cue). */
  onCreate: (effect: string) => void;
}) {
  useEffectNames();
  const leg = useControlLeg();
  const catalog = useStore((s) => s.catalog);
  const full = useSceneLayer(layer?.id ?? null, leg) ?? layer;

  if (!full) {
    return (
      <div className="flex flex-col h-full min-h-0">
        {empty}
        <div className="p-2 flex flex-col gap-1.5">
          <AddEffect
            onPick={onCreate}
            onGenerator={(name) => {
              if (!target) return;
              // A new source is built as a cue: a layer for it, then the generator on its row.
              const id = createLayer({ select: selectForTarget(target), cue: true });
              void playGenerator(name, layerRow(id));
            }}
          />
          <div className="px-1 text-[11px] text-fg3 leading-snug">Pick an effect or a generator to light it: it is cued, TAKE sends it. Clips play from the deck rows.</div>
        </div>
      </div>
    );
  }

  const chain = readChain(full, catalog);
  const onGenerator = (name: string) => void playGenerator(name, layerRow(full.id));
  return <ChainView lead={lead} layer={full} chain={chain} leg={leg} onGenerator={onGenerator} />;
}

/** One layer of a scene text, whole (dials included). The same object back while
 *  that layer's own content holds, so another layer's edit, or a store write that
 *  leaves the scene alone (telemetry), doesn't re-render the stack. */
function layerReader() {
  let json: string | null = null;
  let id: string | null = null;
  let key = '';
  let layer: Layer | null = null;
  return (nextJson: string, nextId: string | null): Layer | null => {
    if (nextJson === json && nextId === id) return layer;
    json = nextJson;
    id = nextId;
    const found = nextId ? parseScene(nextJson)?.layers?.find((b) => b.id === nextId) ?? null : null;
    const nextKey = found ? JSON.stringify(found) : '';
    if (nextKey !== key) {
      key = nextKey;
      layer = found;
    }
    return layer;
  };
}

function useSceneLayer(id: string | null, leg: LegName): Layer | null {
  const read = useMemo(layerReader, []);
  return useStore((s) => read(leg === 'live' ? s.liveSceneJson || s.sceneJson : s.sceneJson, id));
}

// ---------- which row's dials show: per layer, for the session ----------

const SOURCE = '_source';
/** A row's id, or `#<index>` right after a move: a move renames the effects that
 *  enter or leave the last place (`fxChain.ts`), so the pick follows its position
 *  until the next render turns it back into an id. */
const focusOf = new Map<string, string>();

// ---------- the row header's "N fx" chip: a jump to a layer's stack ----------

/** The layer a jump is waiting to show (its stack may not be mounted yet). */
let revealing: string | null = null;
const revealListeners = new Set<() => void>();

/** Aim `layer` and bring its FX stack into view: the chain list scrolled to the row
 *  whose dials show (the one the session remembers for the layer, else its own
 *  effect, the last row) and those dials from the top. Nothing in the stack folds,
 *  so there is nothing to unfold. */
export function revealFx(layer: string) {
  aimLayer(layer);
  revealing = layer;
  for (const l of revealListeners) l();
}

function ChainView({ lead, layer, chain, leg, onGenerator }: { lead: React.ReactNode; layer: Layer; chain: Chain; leg: LegName; onGenerator?: (name: string) => void }) {
  const [, rerender] = useState(0);
  const [reveal, setReveal] = useState(0);
  const listRef = useRef<HTMLDivElement>(null);
  const dialsRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const l = () => setReveal((n) => n + 1);
    revealListeners.add(l);
    return () => void revealListeners.delete(l);
  }, []);
  useEffect(() => {
    if (revealing !== layer.id) return;
    revealing = null;
    listRef.current?.querySelector('[data-fx-active]')?.scrollIntoView({ block: 'nearest' });
    dialsRef.current?.scrollTo({ top: 0 });
  }, [reveal, layer.id]);
  const ids = [SOURCE, ...chain.fx.map((e) => e.id)];
  let remembered = focusOf.get(layer.id);
  if (remembered?.startsWith('#')) {
    remembered = chain.fx[Number(remembered.slice(1))]?.id;
    if (remembered) focusOf.set(layer.id, remembered);
    else focusOf.delete(layer.id);
  }
  const focused = remembered && ids.includes(remembered) ? remembered : chain.fx.at(-1)?.id ?? SOURCE;
  const focus = (id: string) => {
    focusOf.set(layer.id, id);
    rerender((n) => n + 1);
  };
  // The picked row's dials stay up through a move, wherever it (or its neighbour) lands.
  const move = (i: number, dir: -1 | 1) => {
    const f = chain.fx.findIndex((e) => e.id === focused);
    const j = i + dir;
    const before = legSceneJson(leg);
    select(moveChainEffect(layer.id, chain.fx[i].id, dir));
    // A refused move (a memory effect can't go mid-chain) changes nothing.
    if (f >= 0 && legSceneJson(leg) !== before) focus(`#${f === i ? j : f === j ? i : f}`);
  };
  const entry = chain.fx.find((e) => e.id === focused);
  return (
    <div className="flex flex-col h-full min-h-0">
      <LayerHeader lead={lead} layer={layer} />
      <div ref={listRef} data-drag-scroll className="shrink-0 max-h-[50%] overflow-auto p-2 flex flex-col border-b border-line">
        {/* One stack of steps, signal flowing down: every row the same card, joined by a
            connector, so a source and its effects read as one chain. */}
        <div className="px-0.5 pb-1 text-[9px] font-semibold uppercase tracking-wider text-fg4">FX chain · runs top to bottom · click a step for its dials</div>
        <SourceRow chain={chain} active={focused === SOURCE} onFocus={() => focus(SOURCE)} onGenerator={onGenerator} />
        {chain.fx.map((e, i) => (
          <div key={e.id} className="contents">
            <FlowLink />
            <FxRow
              layer={layer}
              entry={e}
              index={i}
              count={chain.fx.length}
              leg={leg}
              active={focused === e.id}
              onFocus={() => focus(e.id)}
              onMove={(dir) => move(i, dir)}
            />
          </div>
        ))}
        <div className="mt-1.5 flex flex-col">
          <AddEffect
            onPick={(name, again) => {
              // The new effect goes last: show its dials. The next card of the same open
              // picker swaps it, so cycling the library doesn't stack a chain.
              focusOf.delete(layer.id);
              select(again ? replaceLastChainEffect(layer.id, name) : addChainEffect(layer.id, name));
            }}
            onGenerator={onGenerator}
          />
        </div>
      </div>
      <div ref={dialsRef} data-drag-scroll className="flex-1 min-h-0 overflow-auto p-2 flex flex-col gap-1.5">
        {entry ? (
          <>
            <DialsBar layer={layer} entry={entry} leg={leg} step={`FX ${chain.fx.indexOf(entry) + 1}`} />
            <Dials layer={asLayer(layer, entry)} leg={leg} structural hideImage />
          </>
        ) : (
          <>
            {chain.source && chain.source.effect !== 'videoClip' && <DialsBar layer={layer} entry={chain.source} leg={leg} step="Source" source />}
            <SourceDials layer={layer} chain={chain} leg={leg} />
          </>
        )}
      </div>
    </div>
  );
}

/** The connector between two chain steps: the signal flows down into the next one. */
const FlowLink = () => <div aria-hidden className="shrink-0 h-2 ml-[19px] w-px bg-line2" />;

/** Over the shown dials, pinned while they scroll: whose dials these are (the step tag
 *  of the picked row + its name); one click saves them as the effect's defaults (every
 *  show, every new layer), and one copies the effect's id + shader path for an agent. */
function DialsBar({ layer, entry, leg, step, source = false }: { layer: Layer; entry: ChainEntry; leg: LegName; step: string; source?: boolean }) {
  const effect = typeof entry.effect === 'string' ? entry.effect : null;
  const user = useStore((s) => effect != null && s.catalog[effect]?.kind === 'user');
  if (!effect) return null;
  const btn = 'shrink-0 h-5 px-1.5 rounded border border-line text-[10px] text-fg2 hover:text-fg disabled:opacity-40 disabled:hover:text-fg2';
  return (
    <div className="sticky -top-2 z-10 -mx-2 -mt-2 px-2 pt-2 pb-1.5 flex items-center gap-1 bg-panel border-b border-line">
      <span className="flex-1 min-w-0 truncate text-[12px] font-semibold text-fg">
        <span className="mr-1.5 text-[9px] uppercase tracking-wider text-fg3">{step} dials</span>
        {effectLabel(effect)}
      </span>
      <button
        className={btn}
        disabled={!user}
        onClick={() => void makeSettingsDefault(effect, { layer: asLayer(layer, entry), leg })}
        title={
          user
            ? `Save these dials as ${effectLabel(effect)}'s defaults: every new layer or deck slot of it starts here, in every show (Undo in the toast)`
            : 'Built-in effects have no file to save defaults into'
        }
      >
        Save as default
      </button>
      <button className={btn} onClick={() => void copyFxRef(layer.id, entry.id, effect, source)} title={AGENT_REF_TITLE}>
        {AGENT_REF_LABEL}
      </button>
    </div>
  );
}

/** A chain entry in the shape `Dials` reads: the layer itself for its own effect. */
const asLayer = (layer: Layer, e: ChainEntry): Layer => (e.id === layer.id ? layer : stageAsLayer(layer, e));

const clipFile = (image: any): string | null => {
  if (typeof image?.feed === 'string') return `feed ${image.feed}`;
  return typeof image?.clip === 'string' ? image.clip.split('/').pop()! : null;
};

/** What the chain starts from: a generator, a plain clip, or the clip the first effect reads. */
function SourceRow({ chain, active, onFocus, onGenerator }: { chain: Chain; active: boolean; onFocus: () => void; onGenerator?: (name: string) => void }) {
  const [replacing, setReplacing] = useState<HTMLElement | null>(null);
  const src = chain.source ?? chain.plain;
  const generator = !!chain.source && chain.source.effect !== 'videoClip';
  const name = generator
    ? effectLabel(chain.source!.effect)
    : (src ? clipFile(src.params.image) : clipFile(chain.clip)) ?? 'no clip';
  const kind = generator ? (isGeneratorLayer(chain.source!.id) ? 'generator · from its deck slot' : 'generator') : 'clip';
  return (
    <Row
      step="Source"
      name={name}
      sub={kind}
      active={active}
      onClick={onFocus}
      title={generator ? 'The generator this chain starts from: click for its dials' : 'What the chain plays: click a clip in its deck row to change it'}
      tools={
        onGenerator && (
          <>
            <button
              className="shrink-0 h-5 px-1.5 rounded border border-line text-[10px] text-fg2 hover:text-fg"
              onClick={(e) => setReplacing(replacing ? null : e.currentTarget)}
              title="Run a generator as this chain's source, its effects kept. Back to a clip: click one in the deck row"
            >
              Replace…
            </button>
            {replacing && (
              <PickerPopover
                anchor={replacing}
                kinds={['generators']}
                current={generator ? chain.source!.effect : null}
                onClose={() => setReplacing(null)}
                onPick={(name) => name !== chain.source?.effect && onGenerator(name)}
              />
            )}
          </>
        )
      }
    />
  );
}

function SourceDials({ layer, chain, leg }: { layer: Layer; chain: Chain; leg: LegName }) {
  const src = chain.source ?? chain.plain;
  return (
    <>
      {src ? <Dials layer={asLayer(layer, src)} leg={leg} structural /> : <ImageRow value={chain.clip} layerId={chain.fx[0]?.id} leg={leg} />}
      {!src && chain.clip === undefined && (
        <div className="text-[11px] text-fg3 leading-snug">Dark until you click a clip in the deck. Add clips from Studio with “+ Deck”.</div>
      )}
    </>
  );
}

function FxRow({
  layer,
  entry,
  index,
  count,
  leg,
  active,
  onFocus,
  onMove,
}: {
  layer: Layer;
  entry: ChainEntry;
  index: number;
  count: number;
  leg: LegName;
  active: boolean;
  onFocus: () => void;
  onMove: (dir: -1 | 1) => void;
}) {
  const strength = useStore((s) => fxStrength(s.overrides[leg][entry.id]));
  const modulated = Object.values(entry.params).some((v) => isDriver(v));
  const own = entry.id === layer.id;
  return (
    <Row
      step={`FX ${index + 1}`}
      name={effectLabel(entry.effect)}
      sub={own && count > 1 ? 'last: lights the wall' : undefined}
      active={active}
      onClick={onFocus}
      strength={strength}
      title={`${effectLabel(entry.effect)}: effect ${index + 1} of ${count}, in signal order. Click for its dials`}
      tools={
        <>
          {modulated && <span className="w-1.5 h-1.5 rounded-full bg-design shrink-0" title="A dial here is modulated" />}
          <EntryTools
            strength={strength}
            onStrength={(v) => setChainStrength(entry.id, v)}
            title={STRENGTH_TITLE + (leg === 'live' ? '. On the wall, now' : '')}
            index={index}
            count={count}
            effect={entry.effect}
            onMove={onMove}
            onReplace={(name) => select(replaceChainEffect(layer.id, entry.id, name))}
            onDuplicate={() => select(duplicateChainEffect(layer.id, entry.id))}
            onRemove={() => select(removeChainEffect(layer.id, entry.id))}
          />
        </>
      }
    />
  );
}

export const STRENGTH_TITLE =
  'Strength: 0 = off (the picture passes through untouched), 100% = the full effect; in between mixes the input back in. Nothing rebuilds. Double-click: off ↔ full';

/** A chain row's tools: its strength slider (the `@bypass` pin, 0 = off), and the ⋮
 *  menu (move, replace, duplicate, remove) with its replace picker. Also the master
 *  effects' rows. */
export function EntryTools({
  strength,
  onStrength,
  title,
  index,
  count,
  effect,
  onMove,
  onReplace,
  onDuplicate,
  onRemove,
}: {
  strength: number;
  onStrength: (v: number) => void;
  title: string;
  index: number;
  count: number;
  effect: any;
  onMove: (dir: -1 | 1) => void;
  onReplace: (name: string) => void;
  onDuplicate: () => void;
  onRemove: () => void;
}) {
  const [menu, setMenu] = useState<HTMLElement | null>(null);
  const [replacing, setReplacing] = useState<HTMLElement | null>(null);
  const item = 'w-full text-left px-2.5 h-7 text-[11px] rounded hover:bg-panel2 disabled:opacity-40 disabled:hover:bg-transparent';
  const then = (fn: () => void) => () => {
    setMenu(null);
    fn();
  };
  return (
    <>
      <Fader
        value={strength}
        min={0}
        max={1}
        onChange={onStrength}
        // Off ↔ full: the quick kill the old on/off button was.
        onReset={() => onStrength(strength < 1 ? 1 : 0)}
        format={(v) => (v <= 0 ? 'off' : `${Math.round(v * 100)}%`)}
        color={strengthColor(strength)}
        size="sm"
        title={title}
        className="shrink-0 w-[84px]"
      />
      <button
        className="shrink-0 w-5 h-5 rounded text-[13px] leading-none text-fg3 hover:text-fg hover:bg-panel2"
        onClick={(e) => setMenu(menu ? null : e.currentTarget)}
        title="Move, replace, duplicate, remove"
      >
        ⋮
      </button>
      {menu && (
        <Popover anchor={menu} onClose={() => setMenu(null)} width={170}>
          <div className="p-1 flex flex-col">
            <button className={item} disabled={index === 0} onClick={then(() => onMove(-1))}>
              Move up (earlier)
            </button>
            <button className={item} disabled={index === count - 1} onClick={then(() => onMove(1))}>
              Move down (later)
            </button>
            <button
              className={item}
              onClick={() => {
                setReplacing(menu);
                setMenu(null);
              }}
            >
              Replace…
            </button>
            <button className={item} onClick={then(onDuplicate)}>
              Duplicate
            </button>
            <button className={item + ' text-live'} onClick={then(onRemove)}>
              Remove
            </button>
          </div>
        </Popover>
      )}
      {replacing && (
        <PickerPopover
          anchor={replacing}
          kinds={['effects']}
          current={effect}
          onClose={() => setReplacing(null)}
          onPick={(name) => name !== effect && onReplace(name)}
        />
      )}
    </>
  );
}

/** One chain entry in the list: click it for its dials underneath. `step` tags its
 *  place ("Source", "FX 1"…) in a fixed column, so every row reads as a step of the
 *  same stack; the picked row is lit with a bar on its left edge. Also the master
 *  effects' row (`MasterEffects.tsx`). */
/** The strength slider's fill: grey when off, warming into the leg's colour as it rises. */
function strengthColor(strength: number): string {
  return `color-mix(in oklab, rgb(var(--deck)) ${Math.round(25 + 75 * strength)}%, rgb(var(--fg) / 0.35))`;
}

/** A row's wash: the leg's colour from the left edge, as far and as strong as the
 *  effect runs (none when off). */
function strengthWash(strength: number): React.CSSProperties | undefined {
  if (strength <= 0) return undefined;
  const reach = Math.round(strength * 100);
  return {
    backgroundImage: `linear-gradient(90deg, rgb(var(--deck) / ${(0.2 * strength).toFixed(3)}) 0%, rgb(var(--deck) / ${(0.05 * strength).toFixed(3)}) ${reach}%, transparent ${reach}%)`,
  };
}

export function Row({
  step,
  name,
  sub,
  active,
  onClick,
  strength,
  title,
  tools,
}: {
  step?: string;
  name: string;
  sub?: string;
  active: boolean;
  onClick: () => void;
  /** An effect row's strength (0 = off: dashed and struck through), shown as a wash. */
  strength?: number;
  title?: string;
  tools?: React.ReactNode;
}) {
  const dim = strength != null && strength <= 0;
  return (
    <div
      data-fx-active={active ? '' : undefined}
      style={strength != null ? strengthWash(strength) : undefined}
      className={
        'relative shrink-0 flex items-center gap-1.5 h-8 pl-2.5 pr-1 rounded-md border overflow-hidden ' +
        (active ? 'border-fg2 bg-raised' : 'bg-panel2/60 hover:bg-panel2 ' + (dim ? 'border-dashed border-line2' : 'border-line2'))
      }
    >
      {active && <span aria-hidden className="absolute left-0 inset-y-0 w-[3px] bg-fg" />}
      <button className="flex-1 min-w-0 h-full flex items-center gap-1.5 text-left" onClick={onClick} title={title}>
        {step && <span className={'shrink-0 w-[44px] text-[9px] font-semibold uppercase tracking-wider ' + (active ? 'text-fg2' : 'text-fg4')}>{step}</span>}
        <span className={'min-w-0 truncate text-[12px] font-semibold ' + (dim ? 'text-fg4 line-through decoration-fg4/60' : 'text-fg')}>{name}</span>
        {sub && <span className="min-w-0 truncate text-[10px] text-fg4">{sub}</span>}
      </button>
      {tools}
    </div>
  );
}

function AddEffect({ onPick, onGenerator }: { onPick: (name: string, again: boolean) => void; onGenerator?: (name: string) => void }) {
  return (
    <AddPicker
      label="+ Add effect / generator"
      title="Run another effect over the chain: it goes last, reading what's above it. Or a generator as its source"
      kinds={onGenerator ? ['effects', 'generators'] : ['effects']}
      hint={{ effects: 'goes last in the chain', generators: 'becomes the chain’s source' }}
      onPick={(name, kind, again) => (kind === 'generators' ? onGenerator?.(name) : onPick(name, again))}
    />
  );
}

/** The dashed "+ Add" button under a chain and the picker it opens (amber dot: an
 *  agent made a shader the operator hasn't seen). Also the master effects'. */
export function AddPicker({
  label,
  title,
  kinds,
  hint,
  leg,
  onPick,
}: {
  label: string;
  title: string;
  kinds: ('effects' | 'generators')[];
  hint: Partial<Record<'effects' | 'generators', string>>;
  /** The leg picks land on (the picker's frame colour); default the aim's. */
  leg?: LegName;
  /** `again`: swap what the open picker's previous pick of this kind put in. */
  onPick: (name: string, kind: 'effects' | 'generators', again: boolean) => void;
}) {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const unseen = useUnseenNew();
  return (
    <>
      <button
        className="relative shrink-0 h-7 rounded-md border border-dashed border-line text-[11px] text-fg2 hover:text-fg hover:border-fg3"
        onClick={(e) => setAnchor(anchor ? null : e.currentTarget)}
        title={title + (unseen ? '\nNEW: an agent made a shader you haven’t seen (the picker’s New group)' : '')}
      >
        {label}
        {unseen && <span className="absolute top-1 right-1.5 w-[7px] h-[7px] rounded-full bg-amber" />}
      </button>
      {anchor && <PickerPopover anchor={anchor} kinds={kinds} hint={hint} leg={leg} onClose={() => setAnchor(null)} onPick={onPick} />}
    </>
  );
}
