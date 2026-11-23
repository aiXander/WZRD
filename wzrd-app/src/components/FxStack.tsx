// The FX stack: the side panel's Effects view of the picked
// layer. On top, always in view, the layer's effects as a compact list in signal order,
// one row each, the last being the layer's own: a strength slider (the `@bypass` pin: zero
// rebuild, playable on the wall), a ⋮ menu (move, replace, duplicate…) and a × to remove
// it; drag a row by its name to reorder (`rowDrag.ts`). The source the chain starts from
// (the clip, or a generator) has no row: the layer's deck row names it. The side column's
// "+" opens the picker popover (FX | Generators, `PickerPopover.tsx`, open until closed):
// an effect appends (the next card swaps it), a generator becomes the chain's source on
// the layer's row. Under the list, the dials of the one row picked (default: the last);
// with no row picked (no effects, or a click on the picked row), the source's dials.
//
// Works on the aim's leg, like the rest of the side panel: a cue edits the draft,
// the wall the wall (structure through `commitToWall`, bypass as a wall pin). The
// chain read/write rules live in `state/fxChain.ts`; the edits in `actions.ts`.
//
// The `layer` the room hands in is its structure (`scene.ts::layerStructure`: params
// cut to the bound clips, so a dial drag doesn't re-render the deck). The stack reads
// the same layer whole from the aim's scene (`useSceneLayer`), or every dial would
// show its default, no modulation would show, and a released dial would snap back.

import { useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import type { LegName } from '../api/ipc';
import {
  addChainEffect,
  aimLayer,
  createLayer,
  duplicateChainEffect,
  legSceneJson,
  moveChainEffect,
  moveTo,
  removeChainEffect,
  replaceChainEffect,
  fxStrength,
  replaceLastChainEffect,
  setChainStrength,
} from '../state/actions';
import { layerRow, playGenerator } from '../state/decks';
import { effectLabel, makeSettingsDefault, useEffectNames, useUnseenNew } from '../state/effectLibrary';
import { readChain, type Chain, type ChainEntry } from '../state/fxChain';
import { PLAIN_CLIP, isDriver, parseScene, sceneJsonFor, selectForTarget, stageAsLayer, type Layer } from '../state/scene';
import { useControlLeg, useStore } from '../state/store';
import { AGENT_REF_LABEL, AGENT_REF_TITLE, copyFxRef } from '../ui/agentRef';
import { Fader } from '../ui/Fader';
import { Popover } from '../ui/Popover';
import { EdgeFade } from './EdgeFade';
import { PickerPopover, type PickKind } from './PickerPopover';
import { ClipTransport } from './ClipTransport';
import { Dials, ImageRow } from './LayerParams';
import { dragToReorder } from './rowDrag';
import { KIND_GLYPH, KIND_TEXT, KIND_TITLE, fxClipOf, shortClipName, useTileKind } from './tileKind';

const select = (id: string) => useStore.getState().setSelectedLayerId(id);

export function FxStack({
  layer,
  target,
  empty,
  onCreate,
}: {
  layer: Layer | null;
  /** The picked row: where a generator picked from the "+" plays. */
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

  if (!full) return <NoLayer empty={empty} target={target} onCreate={onCreate} />;

  const chain = readChain(full, catalog);
  const onGenerator = (name: string) => void playGenerator(name, layerRow(full.id));
  return <ChainView layer={full} chain={chain} leg={leg} onGenerator={onGenerator} />;
}

/** A picked target with no layer yet: the "+" lights it (an effect, or a generator). */
function NoLayer({ empty, target, onCreate }: { empty: React.ReactNode; target: string | null; onCreate: (effect: string) => void }) {
  useAddSpec({
    title: 'Light this target with an effect or a generator: it is cued, TAKE sends it',
    kinds: ['effects', 'generators'],
    hint: { effects: 'lights this target', generators: 'plays on this target' },
    onPick: (name, kind) => {
      if (kind !== 'generators') return onCreate(name);
      if (!target) return;
      // A new source is built as a cue: a layer for it, then the generator on its row.
      const id = createLayer({ select: selectForTarget(target), cue: true });
      void playGenerator(name, layerRow(id));
    },
  });
  return (
    <div className="flex flex-col h-full min-h-0">
      {empty}
      <div className="p-2 px-3 text-[11px] text-fg3 leading-snug">
        + (top right) lights it with an effect or a generator: it is cued, TAKE sends it. Clips play from the deck rows.
      </div>
    </div>
  );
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
  return useStore((s) => read(sceneJsonFor(s, leg), id));
}

// ---------- which row's dials show: per layer, for the session ----------

/** No effect row picked: the dials are the source's. */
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

/** `revealFx` with no effect row picked: a generator tile's click shows the
 *  generator's own dials, since a generator is its layer's source. */
export function revealGenerator(layer: string) {
  focusOf.set(layer, SOURCE);
  revealFx(layer);
}

/** Run `l` on every `revealFx` jump (the Show room brings its Layers tab forward);
 *  returns the unsubscribe. A stack mounted by that switch still scrolls: `revealing`
 *  waits for it. */
export function onRevealFx(l: () => void): () => void {
  revealListeners.add(l);
  return () => void revealListeners.delete(l);
}

function ChainView({ layer, chain, leg, onGenerator }: { layer: Layer; chain: Chain; leg: LegName; onGenerator?: (name: string) => void }) {
  const [, rerender] = useState(0);
  const [reveal, setReveal] = useState(0);
  const listRef = useRef<HTMLDivElement>(null);
  const dialsRef = useRef<HTMLDivElement>(null);
  useEffect(() => onRevealFx(() => setReveal((n) => n + 1)), []);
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
  const fxIds = chain.fx.map((e) => e.id);
  // The picked row's dials stay up through a move, wherever it (or its neighbours) land.
  const move = (i: number, to: number) => {
    const f = fxIds.indexOf(focused);
    const before = legSceneJson(leg);
    select(moveChainEffect(layer.id, fxIds[i], to));
    // A refused move (a memory effect can't go mid-chain) changes nothing.
    if (f >= 0 && legSceneJson(leg) !== before) focus(`#${moveTo(fxIds, i, to).indexOf(fxIds[f])}`);
  };
  const entry = chain.fx.find((e) => e.id === focused);
  const playing = playingClip(chain);
  useAddSpec({
    title: "Add an effect: it runs last in the chain, reading what's above it. Or a generator as the chain's source",
    kinds: onGenerator ? ['effects', 'generators'] : ['effects'],
    hint: { effects: 'goes last in the chain', generators: 'becomes the chain’s source' },
    onPick: (name, kind, again) => {
      if (kind === 'generators') return onGenerator?.(name);
      // The new effect goes last: show its dials. The next card of the same open
      // picker swaps it, so cycling the library doesn't stack a chain.
      focusOf.delete(layer.id);
      select(again ? replaceLastChainEffect(layer.id, name) : addChainEffect(layer.id, name));
    },
  });
  return (
    <div className="flex flex-col h-full min-h-0">
      {(playing || chain.fx.length > 0) && (
        <div ref={listRef} data-drag-scroll data-chain-list className="shrink-0 max-h-[50%] overflow-auto p-2 flex flex-col gap-[3px] border-b border-line">
          {/* The clip's timeline, whichever step's dials are open below. */}
          {playing && <ClipTransport layerId={playing.id} leg={leg} clip={playing.clip} />}
          {chain.fx.map((e, i) => (
            <FxRow
              key={e.id}
              layer={layer}
              entry={e}
              index={i}
              count={chain.fx.length}
              leg={leg}
              active={focused === e.id}
              // The picked row again: back to the source's dials.
              onFocus={() => focus(focused === e.id ? SOURCE : e.id)}
              onMove={(to) => move(i, to)}
              onGrip={chainGrip(fxIds, e.id, (to) => move(i, to))}
            />
          ))}
        </div>
      )}
      {/* No title: the picked row above names them (none picked: the source's, which the
          layer's deck row names). The pane wears the scope's tint, so whose dials these
          are reads mid-scroll without looking back at the list. */}
      <div ref={dialsRef} data-drag-scroll className={DIALS_PANE + (entry ? 'scope-fx' : 'scope-source')}>
        {entry ? <Dials layer={asLayer(layer, entry)} leg={leg} hideImage /> : <SourceDials layer={layer} chain={chain} leg={leg} />}
      </div>
    </div>
  );
}

/** The video file the chain plays and the step playing it (the layer or a stage: the
 *  engine's clip transport is keyed by that id); null for a generator, a feed or a still. */
function playingClip(chain: Chain): { id: string; clip: string } | null {
  const e = chain.source ? (chain.source.effect === PLAIN_CLIP ? chain.source : null) : (chain.plain ?? chain.fx[0] ?? null);
  const clip = e?.params.image?.clip;
  return typeof clip === 'string' && clip && !/\.(png|jpe?g)$/i.test(clip) ? { id: e!.id, clip } : null;
}

/** Whose dials the panel shows, one colour each (`index.css` `--scope-*`): the
 *  source (clip or generator), one of the layer's effects, or a master effect. */
export type Scope = 'source' | 'fx' | 'master';

/** The dials pane, in the scope's tint (append the `scope-*` class; `index.css`). */
export const DIALS_PANE = 'scope-tint flex-1 min-h-0 overflow-auto p-2 flex flex-col gap-1.5 ';

/** A chain row's grip: drag it among the `[data-chain-row]` rows of its
 *  `[data-chain-list]` (they slide aside as it passes) and drop it at place `to`
 *  (`rowDrag.ts`). */
export function chainGrip(ids: string[], id: string, onMove: (to: number) => void) {
  return (e: React.PointerEvent) => {
    const rowEl = (e.currentTarget as HTMLElement).closest<HTMLElement>('[data-chain-row]');
    const list = rowEl?.closest<HTMLElement>('[data-chain-list]');
    const i = ids.indexOf(id);
    if (!rowEl || !list || i < 0 || ids.length < 2) return;
    dragToReorder(e, {
      rowEl,
      others: () =>
        [...list.querySelectorAll<HTMLElement>('[data-chain-row]')]
          .map((el) => ({ el, id: el.dataset.chainRow! }))
          .filter((r) => r.id !== id),
      next: ids[i + 1] ?? null,
      lift: true,
      onDrop: (before) => {
        const b = before == null ? ids.length : ids.indexOf(before);
        onMove(b > i ? b - 1 : b);
      },
    });
  };
}

/** A ⋮ menu entry. */
export type MenuItem = { label: string; title?: string; disabled?: boolean; danger?: boolean; onClick: () => void };

/** A row's ⋮ button and its menu. */
export function RowMenu({ items, title }: { items: MenuItem[]; title: string }) {
  const [menu, setMenu] = useState<HTMLElement | null>(null);
  if (items.length === 0) return null;
  const item = 'w-full text-left px-2.5 h-7 text-[11px] rounded hover:bg-panel2 disabled:opacity-40 disabled:hover:bg-transparent';
  return (
    <>
      <button
        className="shrink-0 w-5 h-5 rounded text-[13px] leading-none text-fg3 hover:text-fg hover:bg-panel2"
        onClick={(e) => setMenu(menu ? null : e.currentTarget)}
        title={title}
      >
        ⋮
      </button>
      {menu && (
        <Popover anchor={menu} onClose={() => setMenu(null)} width={170}>
          <div className="p-1 flex flex-col">
            {items.map((it) => (
              <button
                key={it.label}
                className={item + (it.danger ? ' text-live' : '')}
                disabled={it.disabled}
                title={it.title}
                onClick={() => {
                  setMenu(null);
                  it.onClick();
                }}
              >
                {it.label}
              </button>
            ))}
          </div>
        </Popover>
      )}
    </>
  );
}

/** An effect's dial actions for a row's ⋮: Save as default (every show, every new
 *  layer; user effects only) and, when `copy` is given, Copy for agent. */
export function useDialItems(effect: unknown, save: () => void, copy?: () => void): MenuItem[] {
  const name = typeof effect === 'string' ? effect : null;
  const user = useStore((s) => name != null && s.catalog[name]?.kind === 'user');
  if (!name) return [];
  const items: MenuItem[] = [
    {
      label: 'Save as default',
      disabled: !user,
      title: user
        ? `Save these dials as ${effectLabel(name)}'s defaults: every new layer or deck slot of it starts here, in every show (Undo in the toast)`
        : 'Built-in effects have no file to save defaults into',
      onClick: save,
    },
  ];
  if (copy) items.push({ label: AGENT_REF_LABEL, title: AGENT_REF_TITLE, onClick: copy });
  return items;
}

/** A chain entry in the shape `Dials` reads: the layer itself for its own effect. */
const asLayer = (layer: Layer, e: ChainEntry): Layer => (e.id === layer.id ? layer : stageAsLayer(layer, e));

/** The source's dials: the generator's or clip's, then the edge fade of the region or
 *  group the layer lights (a setting of that surface, not of the layer). */
function SourceDials({ layer, chain, leg }: { layer: Layer; chain: Chain; leg: LegName }) {
  const src = chain.source ?? chain.plain;
  const sel = layer.select ?? {};
  const fade = typeof sel.region === 'string' ? { region: sel.region } : typeof sel.group === 'string' ? { group: sel.group } : null;
  // A shader source (a generator, or an effect tile's effect) gets the FX rows' ⋮.
  const shader = src && typeof src.effect === 'string' && src.effect !== PLAIN_CLIP ? src : null;
  return (
    <>
      {shader && <SourceLine layer={layer} entry={shader} leg={leg} />}
      {src ? <Dials layer={asLayer(layer, src)} leg={leg} hideImage={!!shader} /> : <ImageRow value={chain.clip} />}
      {!src && chain.clip === undefined && (
        <div className="text-[11px] text-fg3 leading-snug">Dark until you click a clip in the deck. Add clips from Studio with “+ Deck”.</div>
      )}
      {fade && <EdgeFade target={fade} />}
    </>
  );
}

/** The shader source's line atop its dials, in the shape of the clip's (`ImageRow`):
 *  what it is (a generator, or an effect tile's effect and the clip it runs over) and
 *  the FX rows' ⋮ (Save as default, Copy for agent). Not a chain row: a source never moves. */
function SourceLine({ layer, entry, leg }: { layer: Layer; entry: ChainEntry; leg: LegName }) {
  const effect = entry.effect as string;
  const kind = useTileKind(effect);
  const clip = kind === 'fx' ? fxClipOf(entry.params) : null;
  const items = useDialItems(
    effect,
    () => void makeSettingsDefault(effect, { layer: asLayer(layer, entry), leg }),
    () => void copyFxRef(layer.id, entry.id, effect, true),
  );
  return (
    <div className="flex items-center gap-2 h-8 px-2 rounded-md bg-panel2 border border-line text-[11px]" title={KIND_TITLE[kind]}>
      <span className="text-fg3 shrink-0">{kind === 'fx' ? 'Effect' : 'Generator'}</span>
      <span className="truncate flex-1 text-fg">
        <span className={KIND_TEXT[kind]}>{KIND_GLYPH[kind]} </span>
        {effectLabel(effect)}
        {clip && (
          <span className="text-fg3" title={clip}>
            {' over '}
            <span className="num">{shortClipName(clip)}</span>
          </span>
        )}
      </span>
      <RowMenu items={items} title="Save dials as default, copy for agent" />
    </div>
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
  onGrip,
}: {
  layer: Layer;
  entry: ChainEntry;
  index: number;
  count: number;
  leg: LegName;
  active: boolean;
  onFocus: () => void;
  onMove: (to: number) => void;
  onGrip: (e: React.PointerEvent) => void;
}) {
  const strength = useStore((s) => fxStrength(s.overrides[leg][entry.id]));
  const modulated = Object.values(entry.params).some((v) => isDriver(v));
  const own = entry.id === layer.id;
  const extra = useDialItems(
    entry.effect,
    () => void makeSettingsDefault(entry.effect as string, { layer: asLayer(layer, entry), leg }),
    () => void copyFxRef(layer.id, entry.id, entry.effect as string, false),
  );
  return (
    <Row
      scope="fx"
      step={`FX ${index + 1}`}
      name={effectLabel(entry.effect)}
      active={active}
      onClick={onFocus}
      strength={strength}
      drag={{ id: entry.id, onGrip }}
      title={`${effectLabel(entry.effect)}: effect ${index + 1} of ${count}, in signal order${own && count > 1 ? ' (last: lights the wall)' : ''}. Click for its dials (again: the source's), drag to reorder`}
      modulated={modulated}
      tools={
        <EntryTools
          strength={strength}
          onStrength={(v) => setChainStrength(entry.id, v)}
          midi={`fx.${index + 1}.strength`}
          title={STRENGTH_TITLE + (leg === 'live' ? '. On the wall, now' : '')}
          index={index}
          count={count}
          effect={entry.effect}
          onMove={onMove}
          onReplace={(name) => select(replaceChainEffect(layer.id, entry.id, name))}
          onDuplicate={() => select(duplicateChainEffect(layer.id, entry.id))}
          onRemove={() => select(removeChainEffect(layer.id, entry.id))}
          extra={extra}
        />
      }
    />
  );
}

export const STRENGTH_TITLE =
  'Strength: 0 = off (the picture passes through untouched), 100% = the full effect; in between mixes the input back in. Nothing rebuilds. Double-click: off ↔ full';

/** A chain row's tools: its strength slider (the `@bypass` pin, 0 = off), the ⋮ menu
 *  (move, replace, duplicate) with its replace picker, and × (remove). Also the master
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
  extra = [],
  midi,
}: {
  /** The strength fader's MIDI control id. */
  midi?: string;
  strength: number;
  onStrength: (v: number) => void;
  title: string;
  index: number;
  count: number;
  effect: any;
  /** To place `to` (0 = first). */
  onMove: (to: number) => void;
  onReplace: (name: string) => void;
  onDuplicate: () => void;
  onRemove: () => void;
  /** More ⋮ entries (the dial actions, `useDialItems`). */
  extra?: MenuItem[];
}) {
  const anchor = useRef<HTMLSpanElement>(null);
  const [replacing, setReplacing] = useState<HTMLElement | null>(null);
  // The stop button brings back the strength it cut (full if it never ran).
  const lastOn = useRef(1);
  if (strength > 0) lastOn.current = strength;
  const off = strength <= 0;
  const items: MenuItem[] = [
    { label: 'Move up (earlier)', disabled: index === 0, onClick: () => onMove(index - 1) },
    { label: 'Move down (later)', disabled: index === count - 1, onClick: () => onMove(index + 1) },
    { label: 'Replace…', onClick: () => setReplacing(anchor.current) },
    { label: 'Duplicate', onClick: onDuplicate },
    ...extra,
  ];
  return (
    <>
      <button
        className={'shrink-0 w-5 h-5 rounded flex items-center justify-center hover:bg-panel2 ' + (off ? 'text-live' : 'text-fg4 hover:text-fg')}
        onClick={() => onStrength(off ? lastOn.current : 0)}
        title={off ? `${effectLabel(effect)} is off: click to bring it back (${Math.round(lastOn.current * 100)}%)` : `Stop ${effectLabel(effect)} (strength to off)`}
        aria-label={off ? 'Turn effect back on' : 'Turn effect off'}
        aria-pressed={off}
      >
        <span aria-hidden className="block w-[8px] h-[8px] rounded-[1.5px] bg-current" />
      </button>
      <Fader
        value={strength}
        min={0}
        max={1}
        onChange={onStrength}
        // Off ↔ full: the quick kill the old on/off button was.
        onReset={() => onStrength(strength < 1 ? 1 : 0)}
        format={(v) => (v <= 0 ? 'off' : `${Math.round(v * 100)}%`)}
        color={strengthColor(strength)}
        size="strength"
        title={title}
        midi={midi}
        className="flex-1 min-w-[64px]"
      />
      <span ref={anchor} className="shrink-0 flex">
        <RowMenu items={items} title={'Move, replace, duplicate' + (extra.length ? ', save dials as default, copy for agent' : '')} />
      </span>
      <button
        className="shrink-0 w-4 h-5 rounded text-[14px] leading-none text-fg4 hover:text-live hover:bg-panel2"
        onClick={onRemove}
        title={`Remove ${effectLabel(effect)}`}
        aria-label="Remove effect"
      >
        ×
      </button>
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

/** One chain entry in the list: click it for its dials underneath. `step` tags its
 *  place ("FX 1", "MFX 2"…) in a fixed column, so every row reads as a step of the
 *  same stack; its left-edge bar and step tag carry its scope's colour, and the picked
 *  row wears the dials pane's tint (`index.css` `.scope-*`). Also the master effects'
 *  row (`MasterEffects.tsx`). */
export function Row({
  scope,
  step,
  name,
  active,
  onClick,
  strength,
  drag,
  title,
  modulated,
  tools,
}: {
  scope: Scope;
  step?: string;
  name: string;
  active: boolean;
  onClick: () => void;
  /** An effect row's strength (0 = off: dashed and struck through), shown as a wash. */
  strength?: number;
  /** Draggable by its name (`chainGrip`): its id in the list, and the grip. */
  drag?: { id: string; onGrip: (e: React.PointerEvent) => void };
  title?: string;
  /** A dial here is modulated: a dot after the name. */
  modulated?: boolean;
  tools?: React.ReactNode;
}) {
  const dim = strength != null && strength <= 0;
  return (
    <div
      data-fx-active={active ? '' : undefined}
      data-chain-row={drag?.id}
      style={strength != null ? strengthWash(strength) : undefined}
      className={
        `scope-${scope} relative shrink-0 flex items-center gap-1 h-8 pl-2.5 pr-0.5 rounded-md border overflow-hidden ` +
        // The picked row wears the dials pane's tint: these are the dials below.
        (active ? 'scope-tint scope-edge' : 'bg-panel2/60 hover:bg-panel2 ' + (dim ? 'border-dashed border-line2' : 'border-line2'))
      }
    >
      <span aria-hidden className={'scope-fill absolute left-0 inset-y-0 ' + (active ? 'w-[4px]' : 'w-[2px] opacity-50')} />
      <button
        // A fixed column, so every row's stop button and strength fader line up; the fader takes the rest.
        className={'shrink-0 w-[36%] min-w-0 h-full flex items-center gap-1.5 text-left' + (drag ? ' cursor-grab' : '')}
        onClick={onClick}
        onPointerDown={drag?.onGrip}
        title={title}
      >
        {step && <span className={'scope-text shrink-0 w-[44px] text-[9px] font-semibold uppercase tracking-wider ' + (active ? '' : 'opacity-60')}>{step}</span>}
        <span className={'min-w-0 truncate text-[12px] font-semibold ' + (dim ? 'text-fg4 line-through decoration-fg4/60' : 'text-fg')}>{name}</span>
        {modulated && <span className="w-1.5 h-1.5 rounded-full bg-design shrink-0" title="A dial here is modulated" />}
      </button>
      {tools}
    </div>
  );
}

// ---------- the side column's one "+": adds to whichever panel shows ----------

/** What the "+" adds: the panel on screen offers it (`useAddSpec`): the picked layer's
 *  chain, a target with no layer yet, or the master effects. */
type AddSpec = {
  title: string;
  kinds: PickKind[];
  hint: Partial<Record<PickKind, string>>;
  /** The leg picks land on (the picker's frame colour); default the aim's. */
  leg?: LegName;
  /** `again`: swap what the open picker's previous pick of this kind put in. */
  onPick: (name: string, kind: PickKind, again: boolean) => void;
};

let addSpec: AddSpec | null = null;
/** Changes only when what the "+" offers does (not on every render's fresh `onPick`). */
let addKey = '';
const addListeners = new Set<() => void>();
function setAddSpec(spec: AddSpec | null) {
  addSpec = spec;
  const key = spec ? `${spec.title}|${spec.kinds.join()}|${spec.leg ?? ''}` : '';
  if (key === addKey) return;
  addKey = key;
  for (const l of addListeners) l();
}
const subscribeAdd = (l: () => void) => {
  addListeners.add(l);
  return () => void addListeners.delete(l);
};

/** Offer `spec` to the "+" while mounted; a pick runs the latest render's `onPick`. */
export function useAddSpec(spec: AddSpec) {
  useLayoutEffect(() => setAddSpec(spec));
  useLayoutEffect(() => () => setAddSpec(null), []);
}

/** The Masters / Layers header's "+" and the picker it opens (amber dot: an agent
 *  made a shader the operator hasn't seen). Off while no panel offers an add. */
export function AddButton() {
  const key = useSyncExternalStore(subscribeAdd, () => addKey);
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  const unseen = useUnseenNew();
  // A tab switch (or a new pick target) closes an open picker: its picks would land elsewhere.
  useEffect(() => setAnchor(null), [key]);
  const spec = key ? addSpec : null;
  return (
    <>
      <button
        type="button"
        disabled={!spec}
        aria-label="Add"
        className="relative shrink-0 w-[26px] h-[22px] grid place-items-center rounded-md text-[16px] leading-none text-fg2 hover:text-fg hover:bg-raised disabled:opacity-30 disabled:hover:bg-transparent"
        onClick={(e) => setAnchor(anchor ? null : e.currentTarget)}
        title={spec ? spec.title + (unseen ? '\nNEW: an agent made a shader you haven’t seen (the picker’s New group)' : '') : undefined}
      >
        +
        {unseen && spec && <span className="absolute top-[2px] right-[2px] w-[6px] h-[6px] rounded-full bg-amber" />}
      </button>
      {anchor && spec && (
        <PickerPopover
          anchor={anchor}
          kinds={spec.kinds}
          hint={spec.hint}
          leg={spec.leg}
          onClose={() => setAnchor(null)}
          onPick={(name, kind, again) => addSpec?.onPick(name, kind, again)}
        />
      )}
    </>
  );
}
