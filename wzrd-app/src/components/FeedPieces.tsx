// Under the deck's rows: the layers of whatever piece is playing on a feed
// (render-engine.md §2.11), one mixer row each, a click unfolds its dials. The reader
// above is the whole piece's fader; this reaches one layer inside it.
//
// Fed by the `feeds` channel, not by a scene: these layers are in neither leg, so the
// room doesn't matter and nothing here goes through `sceneCommit`. Writes last for the
// piece's turn. The section is keyed by piece, so a piece changing mid-drag ends the drag.

import { useState } from 'react';
import { pin, pinFeedLayer, MIX } from '../state/actions';
import { effectLabel, useEffectNames } from '../state/effectLibrary';
import { isDriver, layerFeed, layerHow, layerHue, layerTitle, parseScene, prettify, wallFeedLevels } from '../state/scene';
import { useStore, type EffectInput, type FeedLayer, type FeedState } from '../state/store';
import { Fader } from '../ui/Fader';
import { dialStep, dialVisible, rangeFor, sceneNumber } from './dialRules';
import { OptionPicker, PinnedTag } from './LayerParams';
import { MuteButton, RegionGlyph } from './Mixer';

export function FeedPieces() {
  const feeds = useStore((s) => s.feeds);
  const playing = Object.entries(feeds).filter(([, f]) => f.playing != null);
  if (!playing.length) return null;
  return (
    <>
      {playing.map(([name, state]) => (
        <FeedPiece key={`${name}/${state.playing}`} name={name} state={state} />
      ))}
    </>
  );
}

function FeedPiece({ name, state }: { name: string; state: FeedState }) {
  useEffectNames();
  const [open, setOpen] = useState<string | null>(null);
  return (
    <div className="flex flex-col p-1.5 gap-1 border-t border-line">
      <div className="flex items-baseline gap-2 px-1 min-w-0">
        <span className="shrink-0 text-[10px] font-semibold uppercase tracking-wider text-fg3">Feed {name}</span>
        <span className="truncate text-[11px] text-fg2" title={state.playing ?? undefined}>
          {state.playing}
        </span>
        {!state.reading && (
          <span className="shrink-0 text-[10px] text-amber" title="No reader draws this feed on the live leg, so nobody sees it on the wall">
            not on the wall
          </span>
        )}
        <CrowdFader feed={name} />
      </div>
      <div className="px-1 text-[10px] text-fg4">Layers of this piece · their faders reset when the next piece starts</div>
      {state.layers.map((layer) => (
        <FeedLayerRow
          key={layer.id}
          feed={name}
          layer={layer}
          state={state}
          open={open === layer.id}
          onToggle={() => setOpen(open === layer.id ? null : layer.id)}
        />
      ))}
    </div>
  );
}

/** The whole crowd on the wall: the fader of every wall layer reading this feed (the
 *  Crowd layer). It belongs to that layer, not to a piece, so it stays where the
 *  operator leaves it through every piece change, and a TAKE never raises it
 *  (`actions.ts::holdCrowdDown`). Down to 0 the feed isn't read and the turn clock waits. */
function CrowdFader({ feed }: { feed: string }) {
  const wallJson = useStore((s) => s.liveSceneJson);
  const live = useStore((s) => s.overrides.live);
  const readers = (parseScene(wallJson)?.layers ?? []).filter((l) => layerFeed(l) === feed).map((l) => l.id);
  if (!readers.length) return null;
  const value = wallFeedLevels(wallJson, live).get(feed) ?? 1;
  const set = (v: number) => {
    for (const id of readers) {
      if (v > 0 && (live[id]?.[MIX.mute] ?? 0) > 0.5) pin(id, MIX.mute, null, 'live');
      pin(id, MIX.opacity, v >= 0.999 ? null : v, 'live');
    }
  };
  return (
    <div className="ml-auto flex items-center gap-1.5 w-[42%] min-w-[120px] shrink-0">
      <span className={'shrink-0 text-[10px] font-semibold uppercase tracking-wider ' + (value < 0.999 ? 'text-live' : 'text-fg3')}>Crowd</span>
      <Fader
        value={value}
        min={0}
        max={1}
        defaultValue={1}
        onChange={set}
        format={(v) => `${Math.round(v * 100)}`}
        color="rgb(var(--live))"
        size="sm"
        className="flex-1"
        title="The whole crowd on the wall, every piece: stays where you leave it, only your hand raises it — double-click: 100%"
      />
    </div>
  );
}

function FeedLayerRow({
  feed,
  layer,
  state,
  open,
  onToggle,
}: {
  feed: string;
  layer: FeedLayer;
  state: FeedState;
  open: boolean;
  onToggle: () => void;
}) {
  const pack = useStore((s) => s.pack);
  const row = state.overrides[layer.id] ?? {};
  const opacity = row[MIX.opacity] ?? 1;
  const mute = (row[MIX.mute] ?? 0) > 0.5;
  const how = layerHow(layer);
  const chains = layer.stages.length > 0;
  return (
    <div className={'rounded-md border ' + (open ? 'bg-raised border-deck/60' : 'bg-panel2/60 border-transparent')}>
      <div onClick={onToggle} className="grid grid-cols-[auto_minmax(0,1fr)_auto_minmax(90px,38%)] items-center gap-2 h-11 pl-1.5 pr-2 hover:bg-panel2 rounded-md">
        <RegionGlyph layer={layer} pack={pack} dim={mute} />
        <div className={'min-w-0 ' + (mute ? 'opacity-40' : '')}>
          <div className="text-[12px] font-medium text-fg truncate" title={layer.id}>
            {open ? '▾ ' : '▸ '}
            {prettify(layer.id)}
          </div>
          <div className="text-[10px] text-fg3 truncate">
            {layerTitle(layer, pack)}
            {how && ` ${how}`} · {effectLabel(layer.effect)}
          </div>
        </div>
        <div onClick={(e) => e.stopPropagation()}>
          <MuteButton on={mute} title="Mute this layer of the piece" onClick={() => pinFeedLayer(feed, layer.id, MIX.mute, mute ? null : 1)} />
        </div>
        <div onClick={(e) => e.stopPropagation()}>
          <Fader
            value={opacity}
            min={0}
            max={1}
            defaultValue={1}
            onChange={(v) => pinFeedLayer(feed, layer.id, MIX.opacity, v >= 0.999 ? null : v)}
            format={(v) => `${Math.round(v * 100)}`}
            color={`hsl(${layerHue(layer, pack, state.layers.indexOf(layer))} 85% 62%)`}
            size="sm"
            title="This layer's opacity inside the piece — double-click: 100%"
          />
        </div>
      </div>
      {open && (
        <div className="flex flex-col gap-1.5 p-2.5 pt-1">
          {layer.stages.map((stage) => (
            <div key={stage.id} className="flex flex-col gap-1.5">
              <div className="text-[11px] font-semibold text-fg2 border-b border-line pb-0.5">{effectLabel(stage.effect)}</div>
              <FeedDials feed={feed} id={stage.id} source={{ ...stage, select: layer.select }} state={state} />
            </div>
          ))}
          {chains && <div className="text-[11px] font-semibold text-fg2 border-b border-line pb-0.5">{effectLabel(layer.effect)}</div>}
          <FeedDials feed={feed} id={layer.id} source={layer} state={state} />
        </div>
      )}
    </div>
  );
}

/** The dials of one effect in a piece. Colours and clips aren't dials: `param.set`
 *  carries numbers, as a pin on a leg does. */
function FeedDials({
  feed,
  id,
  source,
  state,
}: {
  feed: string;
  id: string;
  source: { id: string; select: any; effect: string; params: Record<string, any>; inputs: EffectInput[] };
  state: FeedState;
}) {
  const pack = useStore((s) => s.pack);
  const pins = state.overrides[id];
  const dials = source.inputs.filter((i) => i.type === 'float' && dialVisible(i, source, source.inputs, pins, pack));
  if (!dials.length) return <div className="text-[11px] text-fg3 p-1">This effect has no dials.</div>;
  return (
    <>
      {dials.map((input) => {
        const pinned = pins?.[input.name];
        const set = (v: number | null) => pinFeedLayer(feed, id, input.name, v);
        if (input.ui?.options) {
          return <OptionPicker key={input.name} input={input} value={Math.round(pinned ?? sceneNumber(source, input))} onChange={set} />;
        }
        const raw = source.params[input.name];
        const driven = isDriver(raw);
        const rest = driven && Array.isArray(raw.range) ? Number(raw.range[0]) : sceneNumber(source, input);
        const [lo, hi] = rangeFor(input, rest);
        return (
          <Fader
            key={input.name}
            label={
              <>
                {prettify(input.name) + (input.unit ? ` (${input.unit})` : '')}
                {driven && pinned == null && <span className="ml-1.5 text-mod text-[9px] font-semibold">∿</span>}
                {pinned != null && <PinnedTag />}
              </>
            }
            value={pinned ?? rest}
            min={lo}
            max={hi}
            step={dialStep(input)}
            curve={input.ui?.curve}
            color={pinned != null ? 'rgb(var(--amber))' : 'rgb(var(--deck))'}
            ghost={pinned != null && !driven ? rest : null}
            onChange={set}
            onReset={() => set(null)}
            title={
              driven
                ? 'Modulated by the piece. Dragging freezes it at your value (PINNED) for this turn. Double-click releases it.'
                : "Holds for this piece's turn. Double-click: back to the piece's value"
            }
          />
        );
      })}
    </>
  );
}
