// The FX stack (show-room-redesign D6): the side panel's Effects view of the picked
// layer. On top, always in view, the chain as a compact list in signal order: a source
// row (the clip, or the generator the chain starts from), then one row per effect, the
// last being the layer's own; each effect with a bypass toggle (the `@bypass` pin: zero
// rebuild, playable on the wall) and a ⋮ menu (move, replace, duplicate, remove); then
// "+ Add effect / generator", which opens the picker popover (FX | Generators,
// `PickerPopover.tsx`): an effect appends, a generator becomes the chain's source on
// the layer's row. Under the list, the dials of the one row picked (default: the last).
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
  BYPASS,
  addChainEffect,
  aimLayer,
  createLayer,
  duplicateChainEffect,
  legSceneJson,
  moveChainEffect,
  removeChainEffect,
  replaceChainEffect,
  setChainBypass,
} from '../state/actions';
import { isGeneratorLayer } from '../state/clips';
import { layerRow, playGenerator } from '../state/decks';
import { effectLabel, makeSettingsDefault, useEffectNames, useUnseenNew } from '../state/effectLibrary';
import { readChain, type Chain, type ChainEntry } from '../state/fxChain';
import { isDriver, parseScene, selectForTarget, stageAsLayer, type Layer } from '../state/scene';
import { useControlLeg, useStore } from '../state/store';
import { AGENT_REF_LABEL, AGENT_REF_TITLE, copyFxRef } from '../ui/agentRef';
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
      <div ref={listRef} data-drag-scroll className="shrink-0 max-h-[50%] overflow-auto p-2 flex flex-col gap-1 border-b border-line">
        <SourceRow chain={chain} active={focused === SOURCE} onFocus={() => focus(SOURCE)} onGenerator={onGenerator} />
        {chain.fx.map((e, i) => (
          <FxRow
            key={e.id}
            layer={layer}
            entry={e}
            index={i}
            count={chain.fx.length}
            leg={leg}
            active={focused === e.id}
            onFocus={() => focus(e.id)}
            onMove={(dir) => move(i, dir)}
          />
        ))}
        <AddEffect
          onPick={(name) => {
            // The new effect goes last: show its dials.
            focusOf.delete(layer.id);
            select(addChainEffect(layer.id, name));
          }}
          onGenerator={onGenerator}
        />
      </div>
      <div ref={dialsRef} data-drag-scroll className="flex-1 min-h-0 overflow-auto p-2 flex flex-col gap-1.5">
        {entry ? (
          <>
            <DialsBar layer={layer} entry={entry} leg={leg} />
            <Dials layer={asLayer(layer, entry)} leg={leg} structural hideImage />
          </>
        ) : (
          <>
            {chain.source && chain.source.effect !== 'videoClip' && <DialsBar layer={layer} entry={chain.source} leg={leg} source />}
            <SourceDials layer={layer} chain={chain} leg={leg} />
          </>
        )}
      </div>
    </div>
  );
}

/** Over the shown dials: one click saves them as the effect's defaults (every show,
 *  every new layer), and one copies the effect's id + shader path for an agent. */
function DialsBar({ layer, entry, leg, source = false }: { layer: Layer; entry: ChainEntry; leg: LegName; source?: boolean }) {
  const effect = typeof entry.effect === 'string' ? entry.effect : null;
  const user = useStore((s) => effect != null && s.catalog[effect]?.kind === 'user');
  if (!effect) return null;
  const btn = 'shrink-0 h-5 px-1.5 rounded border border-line text-[10px] text-fg2 hover:text-fg disabled:opacity-40 disabled:hover:text-fg2';
  return (
    <div className="flex items-center gap-1 pb-0.5">
      <span className="flex-1 min-w-0 truncate text-[10px] uppercase tracking-wide text-fg3">{effectLabel(effect)}</span>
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
      label="Source"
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
  const bypassed = useStore((s) => (s.overrides[leg][entry.id]?.[BYPASS] ?? 0) > 0.5);
  const [menu, setMenu] = useState<HTMLElement | null>(null);
  const [replacing, setReplacing] = useState<HTMLElement | null>(null);
  const modulated = Object.values(entry.params).some((v) => isDriver(v));
  const own = entry.id === layer.id;
  const act = (fn: () => string) => {
    setMenu(null);
    select(fn());
  };
  const item = 'w-full text-left px-2.5 h-7 text-[11px] rounded hover:bg-panel2 disabled:opacity-40 disabled:hover:bg-transparent';
  return (
    <Row
      name={effectLabel(entry.effect)}
      sub={own && count > 1 ? 'last: lights the wall' : undefined}
      active={active}
      onClick={onFocus}
      dim={bypassed}
      title={`${effectLabel(entry.effect)}: effect ${index + 1} of ${count}, in signal order. Click for its dials`}
      tools={
        <>
          {modulated && <span className="w-1.5 h-1.5 rounded-full bg-design shrink-0" title="A dial here is modulated" />}
          <button
            className={
              'shrink-0 h-5 px-1.5 rounded border text-[10px] ' +
              (bypassed ? 'border-dashed border-line text-fg4 hover:text-fg2' : 'border-line text-fg2 hover:text-fg')
            }
            onClick={() => setChainBypass(entry.id, !bypassed)}
            title={
              (bypassed ? 'Bypassed: the picture passes through untouched. Click to run it again' : 'Running. Click to bypass it (the picture passes through, nothing rebuilds)') +
              (leg === 'live' ? '. On the wall, now' : '')
            }
          >
            {bypassed ? '○ off' : '◉ on'}
          </button>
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
                <button className={item} disabled={index === 0} onClick={() => (setMenu(null), onMove(-1))}>
                  Move up (earlier)
                </button>
                <button className={item} disabled={index === count - 1} onClick={() => (setMenu(null), onMove(1))}>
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
                <button className={item} onClick={() => act(() => duplicateChainEffect(layer.id, entry.id))}>
                  Duplicate
                </button>
                <button className={item + ' text-live'} onClick={() => act(() => removeChainEffect(layer.id, entry.id))}>
                  Remove
                </button>
              </div>
            </Popover>
          )}
          {replacing && (
            <PickerPopover
              anchor={replacing}
              kinds={['effects']}
              current={entry.effect}
              onClose={() => setReplacing(null)}
              onPick={(name) => name !== entry.effect && select(replaceChainEffect(layer.id, entry.id, name))}
            />
          )}
        </>
      }
    />
  );
}

/** One chain entry in the list: click it for its dials underneath. */
function Row({
  label,
  name,
  sub,
  active,
  onClick,
  dim,
  title,
  tools,
}: {
  label?: string;
  name: string;
  sub?: string;
  active: boolean;
  onClick: () => void;
  dim?: boolean;
  title?: string;
  tools?: React.ReactNode;
}) {
  return (
    <div
      data-fx-active={active ? '' : undefined}
      className={
        'shrink-0 flex items-center gap-1.5 h-7 pl-2 pr-1 rounded-md border ' +
        (active ? 'border-fg3 bg-panel2' : 'bg-panel2/30 hover:bg-panel2/70 ' + (dim ? 'border-dashed border-line/70' : 'border-line'))
      }
    >
      <button className="flex-1 min-w-0 h-full flex items-center gap-1.5 text-left" onClick={onClick} title={title}>
        {label && <span className="shrink-0 text-[9px] font-semibold uppercase tracking-wider text-fg3">{label}</span>}
        <span className={'min-w-0 truncate text-[12px] font-semibold ' + (dim ? 'text-fg4 line-through decoration-fg4/60' : 'text-fg')}>{name}</span>
        {sub && <span className="min-w-0 truncate text-[10px] text-fg4">{sub}</span>}
      </button>
      {tools}
    </div>
  );
}

function AddEffect({ onPick, onGenerator }: { onPick: (name: string) => void; onGenerator?: (name: string) => void }) {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const unseen = useUnseenNew();
  return (
    <>
      <button
        className="relative shrink-0 h-7 rounded-md border border-dashed border-line text-[11px] text-fg2 hover:text-fg hover:border-fg3"
        onClick={(e) => setAnchor(anchor ? null : e.currentTarget)}
        title={
          'Run another effect over the chain: it goes last, reading what\'s above it. Or a generator as its source' +
          (unseen ? '\nNEW: an agent made a shader you haven’t seen (the picker’s New group)' : '')
        }
      >
        + Add effect / generator
        {unseen && <span className="absolute top-1 right-1.5 w-[7px] h-[7px] rounded-full bg-amber" />}
      </button>
      {anchor && (
        <PickerPopover
          anchor={anchor}
          kinds={onGenerator ? ['effects', 'generators'] : ['effects']}
          hint={{ effects: 'goes last in the chain', generators: 'becomes the chain’s source' }}
          onClose={() => setAnchor(null)}
          onPick={(name, kind) => (kind === 'generators' ? onGenerator?.(name) : onPick(name))}
        />
      )}
    </>
  );
}
