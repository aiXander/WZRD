// The parameter panel for one layer — every dial its effect declares, with
// the effect's own ranges (descriptor min/max), never guessed ones.
//
// Each scalar is one of:
//   still      a fader. Dragging *pins* it on the leg your hands are on
//              (zero rebuild, next frame). An amber tick marks the scene value;
//              double-click releases the pin.
//   modulated  a range bar: FROM (rest) → TO (peak) with the live value
//              riding inside, plus the source chip (Kick, Bass, a clock
//              shape glyph + "4 bars"…) that opens the ModEditor popover.
//              Ranges, sources, shapes and rates are structure → DESIGN only.
// Colours are structure too (scene edits) → DESIGN only.
//
// `mode="author"` (Prepare) writes straight into scene.json instead of
// pinning — authoring is what the scene *is*; pins are how you play it.

import { Fragment, useMemo, useState } from 'react';
import { paramSet, type LegName } from '../api/ipc';
import { useTelemetryDemand } from '../api/telemetryDemand';
import { pin, setDeck, setModRange, setSceneParam } from '../state/actions';
import {
  layerHue,
  effectName,
  inputsFor,
  isDriver,
  layerTitle,
  parseScene,
  prettify,
  targetLabel,
  type Layer,
} from '../state/scene';
import { useStore, type EffectInput } from '../state/store';
import { Fader } from '../ui/Fader';
import { RangeFader } from '../ui/RangeFader';
import { Popover } from '../ui/Popover';
import { Seg } from '../ui/primitives';
import { RegionGlyph } from './LayerStack';
import { ModChip, ModEditor } from './ModEditor';

type Mode = 'perform' | 'author';

export function LayerParams({ mode = 'perform', layerId }: { mode?: Mode; layerId?: string | null }) {
  const pack = useStore((s) => s.pack);
  const catalog = useStore((s) => s.catalog);
  const selected = useStore((s) => s.selectedLayerId);
  const deckLeg = useStore((s) => s.deck?.preview_source ?? 'design');
  const leg: LegName = mode === 'author' ? 'design' : deckLeg;
  const json = useStore((s) => (leg === 'live' ? s.liveSceneJson || s.sceneJson : s.sceneJson));
  const scene = useMemo(() => parseScene(json), [json]);
  const id = layerId ?? selected;
  const pins = useStore((s) => s.overrides[leg][id ?? '']);
  const index = (scene?.layers ?? []).findIndex((b) => b.id === id);
  const layer = index >= 0 ? scene!.layers![index] : null;

  if (!layer) {
    return <div className="p-4 text-[12px] text-fg3">Select a layer to play its controls.</div>;
  }

  const inputs = inputsFor(layer.effect, catalog);
  // Params the scene sets that the descriptor doesn't declare still show.
  const declared = new Set(inputs.map((i) => i.name));
  const extras: EffectInput[] = Object.entries(layer.params ?? {})
    .filter(([k]) => !declared.has(k))
    .map(([name, v]) => ({
      name,
      type: typeof v === 'string' ? 'color' : v && typeof v === 'object' && 'clip' in v ? 'image' : 'float',
    }));
  const all = [...inputs, ...extras];
  const hue = layerHue(layer, pack, index);
  const structural = leg === 'design';

  return (
    <div className="flex flex-col min-h-0 h-full">
      {mode === 'perform' && (
      <div className="flex items-center gap-2.5 px-3 py-2 border-b border-line shrink-0">
        <RegionGlyph layer={layer} pack={pack} hue={hue} size={28} />
        <div className="min-w-0 flex-1">
          <div className="text-[13px] font-semibold truncate">{layerTitle(layer)}</div>
          <div className="text-[10px] text-fg3 truncate">
            {targetLabel(layer, pack)} · <span className="text-fg2">{prettify(effectName(layer.effect))}</span>
          </div>
        </div>
        {!structural && (
          <button
            className="text-[10px] text-design/90 hover:text-design border border-design/30 hover:border-design/60 rounded px-1.5 h-5"
            title="Effect, colours and modulation are edited on the DESIGN leg (then TAKE). Switch hands to DESIGN."
            onClick={() => setDeck('design')}
          >
            edit in DESIGN
          </button>
        )}
      </div>
      )}
      <div className="flex-1 min-h-0 overflow-auto p-2.5 flex flex-col gap-1.5">
        {all.length === 0 && <div className="text-[11px] text-fg3 p-1">This effect has no controls.</div>}
        {all.map((input) =>
          !shown(input, layer, all, pins) ? null : (
            <Fragment key={input.name}>
              {input.ui?.section && (
                <div className="mt-1.5 first:mt-0 text-[10px] font-semibold uppercase tracking-wider text-fg3">{input.ui.section}</div>
              )}
              {input.type === 'image' ? (
                input.default === 'surface' ? (
                  <SurfaceBaseRow layer={layer} pack={scene?.pack} editable={structural} />
                ) : (
                  <ImageRow value={layer.params?.[input.name]} />
                )
              ) : input.type === 'color' ? (
                <ColorRow layer={layer} input={input} editable={structural} />
              ) : input.ui?.options ? (
                <OptionRow layer={layer} input={input} leg={leg} mode={mode} />
              ) : (
                <ScalarRow layer={layer} input={input} leg={leg} mode={mode} structural={structural} />
              )}
            </Fragment>
          )
        )}
      </div>
    </div>
  );
}

/** A dial's value as the scene holds it (a driven dial reads its default). */
function sceneNumber(layer: Layer, input: EffectInput): number {
  const raw = layer.params?.[input.name];
  return typeof raw === 'number' ? raw : Number(input.default ?? 0) || 0;
}

/** `ui.show_when`: a dial that means nothing under the other dials' current values. */
function shown(input: EffectInput, layer: Layer, all: EffectInput[], pins?: Record<string, number>): boolean {
  return Object.entries(input.ui?.show_when ?? {}).every(([name, values]) => {
    const other = all.find((i) => i.name === name);
    return !other || values.includes(Math.round(pins?.[name] ?? sceneNumber(layer, other)));
  });
}

/** A mode dial (`ui.options`): named choices, not a fader. Pins while playing, like the faders. */
function OptionRow({ layer, input, leg, mode }: { layer: Layer; input: EffectInput; leg: LegName; mode: Mode }) {
  const pinned = useStore((s) => s.overrides[leg][layer.id]?.[input.name]);
  const value = Math.round(pinned ?? sceneNumber(layer, input));
  const options = input.ui!.options!;
  const set = (v: number) => {
    if (mode === 'author') {
      if (pinned != null) pin(layer.id, input.name, null, 'design');
      setSceneParam(layer.id, input.name, v);
    } else {
      pin(layer.id, input.name, v, leg);
    }
  };
  return (
    <div className="flex items-center gap-2 h-[26px] min-w-0">
      <span className="text-[11px] text-fg2 shrink-0 w-[72px] truncate">{prettify(input.name)}</span>
      {options.length <= 3 ? (
        <Seg
          size="xs"
          value={String(value)}
          onChange={(v) => set(Number(v))}
          options={options.map((label, i) => ({ id: String(i), label }))}
        />
      ) : (
        <select value={value} onChange={(e) => set(Number(e.target.value))} className="flex-1 min-w-0 h-6 text-[11px]">
          {options.map((label, i) => (
            <option key={label} value={i}>
              {label}
            </option>
          ))}
        </select>
      )}
    </div>
  );
}

/**
 * The base image of an effect that reads the surface by itself: the lit crop
 * (the default, no scene param) or the darkened surface. Only the lit crop is a
 * measurement of the wall; the dark one is histogram-processed.
 */
function SurfaceBaseRow({ layer, pack, editable }: { layer: Layer; pack?: string; editable: boolean }) {
  const value = layer.params?.image;
  const clip: string | null = value && typeof value === 'object' ? value.clip ?? null : null;
  const dark = pack ? `${pack}/surface.png` : null;
  const current = !clip ? 'lit' : clip === dark ? 'dark' : 'clip';
  const set = (v: string) =>
    setSceneParam(layer.id, 'image', v === 'dark' ? { clip: dark, placement: 'canvas', fit: 'stretch' } : undefined);
  return (
    <div className="flex items-center gap-2 h-[26px] min-w-0" title={editable ? undefined : 'The base image is edited on DESIGN'}>
      <span className="text-[11px] text-fg2 shrink-0 w-[72px]">Photo</span>
      {current === 'clip' ? (
        <>
          <span className="num truncate flex-1 text-[11px] text-fg" title={clip!}>
            {clip!.split('/').pop()}
          </span>
          {editable && (
            <button className="text-[10px] text-fg3 hover:text-fg" onClick={() => set('lit')}>
              back to photo
            </button>
          )}
        </>
      ) : (
        <Seg
          size="xs"
          value={current}
          onChange={(v) => editable && set(v)}
          options={[
            { id: 'lit', label: 'Lit' },
            { id: 'dark', label: 'Dark', disabled: !dark },
          ]}
        />
      )}
    </div>
  );
}

/** A clip input (C5): shows what plays; clips are picked in the clip grid. */
function ImageRow({ value }: { value: any }) {
  const clip: string | null = value && typeof value === 'object' ? value.clip ?? null : null;
  return (
    <div className="flex items-center gap-2 h-8 px-2 rounded-md bg-panel2 border border-line text-[11px]">
      <span className="text-fg3 shrink-0">Clip</span>
      <span className="num truncate flex-1 text-fg" title={clip ?? undefined}>
        {clip ? clip.split('/').pop() : 'none — pick one in the clip decks'}
      </span>
      {clip && value.placement === 'canvas' && <span className="text-[9px] text-fg4">canvas</span>}
      {clip && value.rate != null && value.rate !== 1 && <span className="num text-[9px] text-fg4">×{value.rate}</span>}
    </div>
  );
}

function rangeFor(input: EffectInput, v: number): [number, number] {
  let lo = input.min ?? null;
  let hi = input.max ?? null;
  if (lo == null || hi == null) {
    const mag = Math.max(Math.abs(v), Math.abs(Number(input.default) || 0));
    const m = mag <= 1 ? 1 : Math.ceil(mag * 2);
    lo = lo ?? (v < 0 ? -m : 0);
    hi = hi ?? m;
  }
  // A scene value outside the declared range still has to be reachable.
  return [Math.min(lo, v), Math.max(hi, v)];
}

function ScalarRow({
  layer,
  input,
  leg,
  mode,
  structural,
}: {
  layer: Layer;
  input: EffectInput;
  leg: LegName;
  mode: Mode;
  structural: boolean;
}) {
  const raw = layer.params?.[input.name];
  const def = Number(input.default ?? 0) || 0;
  const pinned = useStore((s) => s.overrides[leg][layer.id]?.[input.name]);
  const driver = isDriver(raw) ? raw : null;
  const slider = driver?.driver === 'ui.slider' ? driver : null;
  const modded = driver && !slider;
  // The live driver value, as a primitive: the `drivers` channel replaces
  // its rows every frame (10 Hz), so selecting the row object re-rendered
  // every scalar row each frame. Only driven rows ask for the channel.
  useTelemetryDemand('drivers', !!driver);
  const liveValue = useStore((s) =>
    driver
      ? s.drivers.find((d) => d.layer_id === layer.id && d.param_name === input.name)?.value
      : undefined
  );
  const [menu, setMenu] = useState<HTMLElement | null>(null);
  const label = prettify(input.name) + (input.unit ? ` (${input.unit})` : '');
  const range: [number, number] | null = modded
    ? Array.isArray(driver!.range)
      ? [driver!.range[0], driver!.range[1]]
      : [0, 1]
    : null;
  const sceneVal = typeof raw === 'number' ? raw : range ? range[0] : slider ? slider.default ?? def : def;
  const [lo, hi] = rangeFor(input, range ? Math.max(range[0], range[1]) : sceneVal);
  const [lo2] = rangeFor(input, range ? Math.min(range[0], range[1]) : sceneVal);
  const min = Math.min(lo, lo2);

  let control: React.ReactNode;
  if (slider) {
    control = (
      <Fader
        label={label}
        value={liveValue ?? slider.default ?? 0}
        min={min}
        max={hi}
        color="rgb(var(--deck))"
        onChange={(v) => paramSet(slider.name, v, leg).catch(() => {})}
        title={`Shared knob “${slider.name}”`}
      />
    );
  } else if (modded && pinned == null) {
    control = (
      <RangeFader
        label={label}
        from={range![0]}
        to={range![1]}
        min={min}
        max={hi}
        live={liveValue ?? null}
        disabled={!structural}
        onChange={(f, t) => setModRange(layer.id, input.name, f, t)}
        title={
          structural
            ? 'Drag an end to set rest (left mark) and peak (bright mark); drag the band to move both.'
            : 'Modulation depth is set on DESIGN.'
        }
      />
    );
  } else if (mode === 'author' && !modded) {
    control = (
      <Fader
        label={label}
        value={pinned ?? sceneVal}
        min={min}
        max={hi}
        defaultValue={def}
        color="rgb(var(--design))"
        onChange={(v) => {
          if (pinned != null) pin(layer.id, input.name, null, 'design');
          setSceneParam(layer.id, input.name, v);
        }}
        title={`Scene value. Double-click: effect default (${def}).`}
      />
    );
  } else {
    // Pin path (perform): zero-rebuild live knob on the leg your hands are on.
    const value = pinned ?? (modded ? liveValue ?? sceneVal : sceneVal);
    control = (
      <Fader
        label={
          <>
            {label}
            {pinned != null && <span className="ml-1.5 text-amber text-[9px] font-semibold tracking-wider">PINNED</span>}
          </>
        }
        value={value}
        min={min}
        max={hi}
        color={pinned != null ? 'rgb(var(--amber))' : 'rgb(var(--deck))'}
        ghost={pinned != null && !modded ? sceneVal : null}
        onChange={(v) => pin(layer.id, input.name, v, leg)}
        onReset={() => pin(layer.id, input.name, null, leg)}
        title={
          modded
            ? 'Dragging freezes the modulation at your value (PINNED). Double-click releases it.'
            : 'Double-click: back to the scene value'
        }
      />
    );
  }

  return (
    <div className="relative grid grid-cols-[minmax(0,1fr)_66px] gap-1.5 items-center">
      {control}
      <ModChip raw={raw} disabled={!structural || !!slider} onClick={(el) => setMenu((m) => (m ? null : el))} />
      {menu && (
        <Popover anchor={menu} width={288} onClose={() => setMenu(null)}>
          <ModEditor
            layerId={layer.id}
            param={input.name}
            raw={raw}
            current={typeof raw === 'number' ? raw : sceneVal}
            lo={min}
            hi={hi}
            onClose={() => setMenu(null)}
          />
        </Popover>
      )}
    </div>
  );
}

function ColorRow({ layer, input, editable }: { layer: Layer; input: EffectInput; editable: boolean }) {
  const raw = layer.params?.[input.name] ?? input.default ?? '#ffffff';
  const hex = toHex(raw);
  const dark = hex.toLowerCase() === '#000000';
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_66px] gap-1.5 items-center">
      <label
        className={
          'relative flex items-center gap-2 h-[26px] rounded-[5px] border border-line bg-panel2 px-2 ' +
          (editable ? 'hover:border-line2 cursor-pointer' : 'opacity-70')
        }
        title={editable ? 'Pick a colour' : 'Colours are edited on DESIGN'}
      >
        <span className="text-[11px] text-fg2 flex-1 truncate">{prettify(input.name)}</span>
        {dark && <span className="text-[9px] text-amber" title="Black adds no light on an additive surface">no light</span>}
        <span className="num text-[10px] text-fg3">{hex}</span>
        <span className="w-8 h-4 rounded-sm border border-line2" style={{ background: hex }} />
        {editable && (
          <input
            type="color"
            value={hex}
            className="absolute inset-0 opacity-0 cursor-pointer"
            onChange={(e) => setSceneParam(layer.id, input.name, e.target.value)}
          />
        )}
      </label>
      <div />
    </div>
  );
}

export function toHex(v: any): string {
  if (typeof v === 'string') {
    const raw = v.startsWith('#') ? v.slice(1) : v;
    if (raw.length === 3) return '#' + raw.split('').map((c) => c + c).join('');
    return '#' + raw.slice(0, 6).padEnd(6, '0');
  }
  if (Array.isArray(v)) {
    const c = (x: number) =>
      Math.round(Math.min(1, Math.max(0, x ?? 0)) * 255)
        .toString(16)
        .padStart(2, '0');
    return `#${c(v[0])}${c(v[1])}${c(v[2])}`;
  }
  return '#ffffff';
}
