// The FX stack (show-room-redesign D6): the side panel's Effects view of the picked
// layer, its chain top to bottom in signal order. A source card (the clip, or the
// generator the chain starts from), then one collapsible card per effect, the last
// being the layer's own; each with a bypass toggle (the `@bypass` pin: zero rebuild,
// playable on the wall), a ⋮ menu (move, replace, duplicate, remove) and its dials.
// "+ Add effect" opens the picker as a popover and appends.
//
// Works on the room's leg, like the rest of the inspector: Design edits the draft,
// Live the wall (structure through `commitToWall`, bypass as a wall pin). The chain
// read/write rules live in `state/fxChain.ts`; the edits in `actions.ts`.

import { useEffect, useState } from 'react';
import type { LegName } from '../api/ipc';
import {
  BYPASS,
  addChainEffect,
  duplicateChainEffect,
  moveChainEffect,
  removeChainEffect,
  replaceChainEffect,
  setChainBypass,
} from '../state/actions';
import { isGeneratorLayer } from '../state/clips';
import { effectLabel, useEffectNames } from '../state/effectLibrary';
import { readChain, type Chain, type ChainEntry } from '../state/fxChain';
import { isDriver, stageAsLayer, type Layer } from '../state/scene';
import { useControlLeg, useStore } from '../state/store';
import { Popover } from '../ui/Popover';
import { EffectPicker } from './EffectPicker';
import { LayerHeader } from './LayerInspector';
import { Dials, ImageRow } from './LayerParams';

const select = (id: string) => useStore.getState().setSelectedLayerId(id);

export function FxStack({
  tabs,
  layer,
  empty,
  onCreate,
}: {
  /** The room's side switch, which shares the header row. */
  tabs: React.ReactNode;
  layer: Layer | null;
  /** The header while the picked target has no layer. */
  empty: React.ReactNode;
  /** The target has no layer: its first effect creates it. */
  onCreate: (effect: string) => void;
}) {
  useEffectNames();
  const leg = useControlLeg();
  const catalog = useStore((s) => s.catalog);

  if (!layer) {
    return (
      <div className="flex flex-col h-full min-h-0">
        {empty}
        <div className="p-2 flex flex-col gap-1.5">
          <AddEffect onPick={onCreate} />
          <div className="px-1 text-[11px] text-fg3 leading-snug">Pick an effect to light it. Clips and generators play from the deck rows.</div>
        </div>
      </div>
    );
  }

  const chain = readChain(layer, catalog);
  return (
    <div className="flex flex-col h-full min-h-0">
      <LayerHeader tabs={tabs} layer={layer} />
      <div data-drag-scroll className="flex-1 min-h-0 overflow-auto p-2 flex flex-col gap-1.5">
        <SourceCard layer={layer} chain={chain} leg={leg} />
        {chain.fx.map((e, i) => (
          <FxCard key={e.id} layer={layer} entry={e} index={i} count={chain.fx.length} leg={leg} />
        ))}
        <AddEffect onPick={(name) => select(addChainEffect(layer.id, name))} />
      </div>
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
function SourceCard({ layer, chain, leg }: { layer: Layer; chain: Chain; leg: LegName }) {
  const src = chain.source ?? chain.plain;
  const [open, toggle] = useCardOpen(layer.id, '_source');
  const generator = !!chain.source && chain.source.effect !== 'videoClip';
  const name = generator
    ? effectLabel(chain.source!.effect)
    : (src ? clipFile(src.params.image) : clipFile(chain.clip)) ?? 'no clip';
  const kind = generator ? (isGeneratorLayer(chain.source!.id) ? 'generator · from its deck slot' : 'generator') : 'clip';
  return (
    <Card
      label="Source"
      name={name}
      sub={kind}
      open={open}
      onToggle={toggle}
      title={generator ? 'The generator this chain starts from: its dials stay with it' : 'What the chain plays: click a clip in its deck row to change it'}
    >
      {src ? (
        <Dials layer={asLayer(layer, src)} leg={leg} structural={leg === 'design'} />
      ) : (
        <ImageRow value={chain.clip} layerId={chain.fx[0]?.id} leg={leg} />
      )}
      {!src && chain.clip === undefined && (
        <div className="text-[11px] text-fg3 leading-snug">Dark until you click a clip in the deck. Add clips from Studio with “+ Deck”.</div>
      )}
    </Card>
  );
}

function FxCard({ layer, entry, index, count, leg }: { layer: Layer; entry: ChainEntry; index: number; count: number; leg: LegName }) {
  const [open, toggle] = useCardOpen(layer.id, entry.id);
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
    <Card
      name={effectLabel(entry.effect)}
      sub={own && count > 1 ? 'last: lights the wall' : undefined}
      open={open}
      onToggle={toggle}
      dim={bypassed}
      title={`${effectLabel(entry.effect)}: effect ${index + 1} of ${count}, in signal order`}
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
                <button className={item} disabled={index === 0} onClick={() => act(() => moveChainEffect(layer.id, entry.id, -1))}>
                  Move up (earlier)
                </button>
                <button className={item} disabled={index === count - 1} onClick={() => act(() => moveChainEffect(layer.id, entry.id, 1))}>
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
              current={null}
              onClose={() => setReplacing(null)}
              onPick={(name) => select(replaceChainEffect(layer.id, entry.id, name))}
            />
          )}
        </>
      }
    >
      <Dials layer={asLayer(layer, entry)} leg={leg} structural={leg === 'design'} hideImage />
    </Card>
  );
}

function Card({
  label,
  name,
  sub,
  open,
  onToggle,
  dim,
  title,
  tools,
  children,
}: {
  label?: string;
  name: string;
  sub?: string;
  open: boolean;
  onToggle: () => void;
  dim?: boolean;
  title?: string;
  tools?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className={'shrink-0 rounded-md border bg-panel2/40 ' + (dim ? 'border-dashed border-line/70' : 'border-line')}>
      <div className="flex items-center gap-1.5 h-7 pl-1 pr-1">
        <button className="flex-1 min-w-0 flex items-center gap-1.5 text-left" onClick={onToggle} title={title}>
          <span className="w-4 shrink-0 text-center text-[11px] text-fg3">{open ? '▾' : '▸'}</span>
          {label && <span className="shrink-0 text-[9px] font-semibold uppercase tracking-wider text-fg3">{label}</span>}
          <span className={'min-w-0 truncate text-[12px] font-semibold ' + (dim ? 'text-fg4 line-through decoration-fg4/60' : 'text-fg')}>{name}</span>
          {sub && <span className="min-w-0 truncate text-[10px] text-fg4">{sub}</span>}
        </button>
        {tools}
      </div>
      {open && <div className={'px-2 pb-2 flex flex-col gap-1.5 ' + (dim ? 'opacity-60' : '')}>{children}</div>}
    </div>
  );
}

function AddEffect({ onPick }: { onPick: (name: string) => void }) {
  const [anchor, setAnchor] = useState<HTMLElement | null>(null);
  return (
    <>
      <button
        className="shrink-0 h-7 rounded-md border border-dashed border-line text-[11px] text-fg2 hover:text-fg hover:border-fg3"
        onClick={(e) => setAnchor(anchor ? null : e.currentTarget)}
        title="Run another effect over the chain: it goes last, reading what's above it"
      >
        + Add effect
      </button>
      {anchor && <PickerPopover anchor={anchor} current={null} onClose={() => setAnchor(null)} onPick={onPick} />}
    </>
  );
}

/** The effect picker, as a popover. A pick closes it. */
function PickerPopover({
  anchor,
  current,
  onClose,
  onPick,
}: {
  anchor: HTMLElement;
  current: string | null;
  onClose: () => void;
  onPick: (name: string) => void;
}) {
  return (
    <Popover anchor={anchor} onClose={onClose} width={360}>
      <div className="max-h-[65vh] overflow-auto px-3 py-2 bg-panel rounded-lg">
        <EffectPicker
          current={current}
          onPick={(name) => {
            onClose();
            onPick(name);
          }}
        />
      </div>
    </Popover>
  );
}

// ---------- which cards are open: per layer, per machine ----------

const CLOSED_KEY = 'wzrd.fxstack.closed';

function readClosed(): Record<string, string[]> {
  try {
    const v = JSON.parse(localStorage.getItem(CLOSED_KEY) ?? '{}');
    return v && typeof v === 'object' ? v : {};
  } catch {
    return {};
  }
}

/** Cards start open; folding one is remembered for that layer. */
function useCardOpen(layer: string, card: string): [boolean, () => void] {
  const isOpen = () => !(readClosed()[layer] ?? []).includes(card);
  const [open, setOpen] = useState(isOpen);
  useEffect(() => setOpen(isOpen()), [layer, card]); // eslint-disable-line react-hooks/exhaustive-deps
  const toggle = () => {
    const next = !open;
    setOpen(next);
    try {
      const all = readClosed();
      const closed = new Set(all[layer] ?? []);
      if (next) closed.delete(card);
      else closed.add(card);
      if (closed.size) all[layer] = [...closed];
      else delete all[layer];
      localStorage.setItem(CLOSED_KEY, JSON.stringify(all));
    } catch {
      /* storage blocked: the fold lasts this session */
    }
  };
  return [open, toggle];
}
