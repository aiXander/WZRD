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
//              Both rooms edit these; in Live they reach the wall at once.
// Colours are structure (scene edits) → DESIGN only.
//
// The Design room writes straight into scene.json instead of pinning —
// authoring is what the scene *is*; pins are how you play it. A pin that came
// over from the wall shows amber there too; moving the dial turns it into the scene value.

import { Fragment, useMemo, useState } from 'react';
import { paramSet, type LegName, type PackInfo } from '../api/ipc';
import { useTelemetryDemand } from '../api/telemetryDemand';
import { editInDesign, pin, setModRange, setSceneParam } from '../state/actions';
import { effectLabel, useEffectNames } from '../state/effectLibrary';
import {
  inputsFor,
  isDriver,
  layerHow,
  layerTitle,
  parseScene,
  prettify,
  stageAsLayer,
  type Layer,
} from '../state/scene';
import { useControlLeg, useStore, type EffectInput } from '../state/store';
import { Fader } from '../ui/Fader';
import { RangeFader } from '../ui/RangeFader';
import { Popover } from '../ui/Popover';
import { Seg } from '../ui/primitives';
import { ClipTransport } from './ClipTransport';
import { RegionGlyph } from './LayerStack';
import { ModChip, ModEditor } from './ModEditor';

export function LayerParams() {
  useEffectNames();
  const pack = useStore((s) => s.pack);
  const selected = useStore((s) => s.selectedLayerId);
  const leg: LegName = useControlLeg();
  const json = useStore((s) => (leg === 'live' ? s.liveSceneJson || s.sceneJson : s.sceneJson));
  const scene = useMemo(() => parseScene(json), [json]);
  const id = selected;
  const index = (scene?.layers ?? []).findIndex((b) => b.id === id);
  const layer = index >= 0 ? scene!.layers![index] : null;

  if (!layer) {
    return <div className="p-4 text-[12px] text-fg3">Select a layer to see its dials.</div>;
  }

  const structural = leg === 'design';

  return (
    <div className="flex flex-col min-h-0 h-full">
      <div className="flex items-center gap-2 h-8 px-2.5 border-b border-line shrink-0">
        <RegionGlyph layer={layer} pack={pack} size={18} />
        <div className="min-w-0 flex-1 truncate text-[12px] font-semibold">
          {layerTitle(layer, pack)}
          <span className="ml-1.5 text-[10px] font-normal text-fg3">
            {layerHow(layer) && `${layerHow(layer)} · `}
            {/* A clip with no effect is named by its file: "No effect" says nothing. */}
            {plainClipName(layer) ?? effectLabel(layer.effect)}
          </span>
        </div>
        {!structural && (
          <button
            className="shrink-0 text-[10px] text-design/90 hover:text-design border border-design/30 hover:border-design/60 rounded px-1.5 h-5"
            title="Effect and colours are edited in the Design room, then TAKE. The wall keeps playing."
            onClick={() => editInDesign(layer.id)}
          >
            edit →
          </button>
        )}
      </div>
      <div className="flex-1 min-h-0 overflow-auto p-2.5 flex flex-col gap-1.5">
        {/* A card per stage, in signal order: the seed of the chains stack. */}
        {layer.stages?.map((stage) => (
          <Fragment key={stage.id}>
            <StageHeading effect={stage.effect} />
            <Dials layer={stageAsLayer(layer, stage)} leg={leg} structural={structural} />
          </Fragment>
        ))}
        {!!layer.stages?.length && <StageHeading effect={layer.effect} />}
        <Dials layer={layer} leg={leg} structural={structural} />
      </div>
    </div>
  );
}

function StageHeading({ effect }: { effect: any }) {
  return <div className="mt-1.5 first:mt-0 pb-0.5 border-b border-line text-[11px] font-semibold text-fg2">{effectLabel(effect)}</div>;
}

/** Every dial one effect declares, for the layer or stage running it. */
function Dials({ layer, leg, structural }: { layer: Layer; leg: LegName; structural: boolean }) {
  const pack = useStore((s) => s.pack);
  const catalog = useStore((s) => s.catalog);
  const pins = useStore((s) => s.overrides[leg][layer.id]);
  const inputs = inputsFor(layer.effect, catalog);
  // Params the scene sets that the descriptor doesn't declare still show.
  const declared = new Set(inputs.map((i) => i.name));
  const extras: EffectInput[] = Object.entries(layer.params ?? {})
    .filter(([k]) => !declared.has(k))
    .map(([name, v]) => ({
      name,
      type: typeof v === 'string' ? 'color' : v && typeof v === 'object' && ('clip' in v || 'feed' in v) ? 'image' : 'float',
    }));
  const all = [...inputs, ...extras];
  return (
    <>
      {all.length === 0 && <div className="text-[11px] text-fg3 p-1">This effect has no controls.</div>}
      {all.map((input) =>
        !dialVisible(input, layer, all, pins, pack) ? null : (
          <Fragment key={input.name}>
            {input.ui?.section && (
              <div className="mt-1.5 first:mt-0 text-[10px] font-semibold uppercase tracking-wider text-fg3">{input.ui.section}</div>
            )}
            {input.type === 'image' ? (
              layer.stages?.length ? (
                <ImageRow source={effectLabel(layer.stages[layer.stages.length - 1].effect)} />
              ) : input.default === 'surface' && !layer.params?.image?.feed ? (
                <SurfaceBaseRow layer={layer} editable={structural} />
              ) : (
                <ImageRow
                  value={layer.params?.[input.name]}
                  layerId={layer.id}
                  leg={leg}
                  named={input.name === 'image' && plainClipName(layer) != null}
                />
              )
            ) : input.type === 'color' ? (
              <ColorRow layer={layer} input={input} editable={structural} />
            ) : input.ui?.options ? (
              <OptionRow layer={layer} input={input} leg={leg} />
            ) : (
              <ScalarRow layer={layer} input={input} leg={leg} />
            )}
          </Fragment>
        )
      )}
    </>
  );
}

/** A dial's value as the scene holds it (a driven dial reads its default). */
export function sceneNumber(layer: Layer, input: EffectInput): number {
  const raw = layer.params?.[input.name];
  return typeof raw === 'number' ? raw : Number(input.default ?? 0) || 0;
}

/** `ui.show_when`: a dial that means nothing under the other dials' current values. */
function shown(input: EffectInput, layer: Layer, all: EffectInput[], pins?: Record<string, number>): boolean {
  if (input.widget === 'hidden') return false;
  return Object.entries(input.ui?.show_when ?? {}).every(([name, values]) => {
    const other = all.find((i) => i.name === name);
    return !other || values.includes(Math.round(pins?.[name] ?? sceneNumber(layer, other)));
  });
}

/** Whether a dial shows at all, under the other dials' current values and this pack. */
export function dialVisible(
  input: EffectInput,
  layer: Layer,
  all: EffectInput[],
  pins: Record<string, number> | undefined,
  pack: PackInfo | null
): boolean {
  if (!shown(input, layer, all, pins)) return false;
  return input.ui?.needs !== 'both_photos' || (!!pack?.has_surface_lit && !layer.params?.image);
}

/** Named choices, not a fader. An option's value is its index; a `null` entry is a
 *  retired choice whose number stays reserved (old shows keep their meaning). */
export function OptionPicker({ input, value, onChange }: { input: EffectInput; value: number; onChange: (v: number) => void }) {
  const options = input.ui!.options!.flatMap((label, i) => (label == null ? [] : [{ id: String(i), label }]));
  return (
    <div className="flex items-center gap-2 h-[26px] min-w-0">
      <span className="text-[11px] text-fg2 shrink-0 w-[72px] truncate">{prettify(input.name)}</span>
      {options.length <= 3 ? (
        <Seg size="xs" value={String(value)} onChange={(v) => onChange(Number(v))} options={options} />
      ) : (
        <select value={value} onChange={(e) => onChange(Number(e.target.value))} className="flex-1 min-w-0 h-6 text-[11px]">
          {options.map((o) => (
            <option key={o.id} value={o.id}>
              {o.label}
            </option>
          ))}
        </select>
      )}
    </div>
  );
}

/** A mode dial (`ui.options`). Pins while playing, like the faders. */
function OptionRow({ layer, input, leg }: { layer: Layer; input: EffectInput; leg: LegName }) {
  const pinned = useStore((s) => s.overrides[leg][layer.id]?.[input.name]);
  const set = (v: number) => {
    if (leg === 'design') {
      if (pinned != null) pin(layer.id, input.name, null, 'design');
      setSceneParam(layer.id, input.name, v);
    } else {
      pin(layer.id, input.name, v, leg);
    }
  };
  return <OptionPicker input={input} value={Math.round(pinned ?? sceneNumber(layer, input))} onChange={set} />;
}

/**
 * An effect that reads the surface by itself shows nothing here: its `lit_dark` dial
 * picks between the photos. Only a file set in the scene gets a row (a clip from an
 * agent, or Dark from the old Lit/Dark switch, which `lit_dark` 1 now replaces).
 */
function SurfaceBaseRow({ layer, editable }: { layer: Layer; editable: boolean }) {
  const value = layer.params?.image;
  const clip: string | null = value && typeof value === 'object' ? value.clip ?? null : null;
  if (!clip) return null;
  return (
    <div className="flex items-center gap-2 h-[26px] min-w-0" title={editable ? undefined : 'The base image is edited in the Design room'}>
      <span className="text-[11px] text-fg2 shrink-0 w-[72px]">Photo</span>
      <span className="num truncate flex-1 text-[11px] text-fg" title={clip}>
        {clip.split('/').pop()}
      </span>
      {editable && (
        <button className="text-[10px] text-fg3 hover:text-fg" onClick={() => setSceneParam(layer.id, 'image', undefined)}>
          back to photo
        </button>
      )}
    </div>
  );
}

/** A clip input (C5): shows what plays; clips are picked in the clip grid. Read-only,
 *  so it can't put a key beside a reader's `feed`, which must stand alone. */
/** The clip file of a layer that plays one as-is (`videoClip`), else null. */
function plainClipName(layer: Layer): string | null {
  const clip = layer.effect === 'videoClip' ? layer.params?.image?.clip : null;
  return typeof clip === 'string' && clip ? clip.split('/').pop()! : null;
}

function ImageRow({
  value,
  source,
  layerId,
  leg,
  named,
}: {
  value?: any;
  source?: string;
  layerId?: string;
  leg?: LegName;
  /** The panel header already names the clip. */
  named?: boolean;
}) {
  const clip: string | null = value && typeof value === 'object' ? value.clip ?? null : null;
  const reads = source ?? (typeof value?.feed === 'string' ? `Feed ${value.feed}` : null);
  if (reads) {
    return (
      <div className="flex items-center gap-2 h-8 px-2 rounded-md bg-panel2 border border-line text-[11px]">
        <span className="text-fg3 shrink-0">Reads</span>
        <span className="truncate flex-1 text-fg">
          <span className="text-accent-violet">✦ </span>
          {reads}
        </span>
      </div>
    );
  }
  const playable = !!clip && !/\.(png|jpe?g)$/i.test(clip) && layerId != null && leg != null;
  if (playable && named) return <ClipTransport layerId={layerId} leg={leg} clip={clip} />;
  const row = (
    <div className="flex items-center gap-2 h-8 px-2 rounded-md bg-panel2 border border-line text-[11px]">
      <span className="text-fg3 shrink-0">Clip</span>
      <span className="num truncate flex-1 text-fg" title={clip ?? undefined}>
        {clip ? clip.split('/').pop() : 'none — pick one in the clip decks'}
      </span>
      {clip && value.placement === 'canvas' && <span className="text-[9px] text-fg4">canvas</span>}
      {clip && value.rate != null && value.rate !== 1 && <span className="num text-[9px] text-fg4">×{value.rate}</span>}
    </div>
  );
  if (!playable) return row;
  return (
    <div className="flex flex-col gap-1">
      {row}
      <ClipTransport layerId={layerId} leg={leg} clip={clip} />
    </div>
  );
}

export function rangeFor(input: EffectInput, v: number): [number, number] {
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
}: {
  layer: Layer;
  input: EffectInput;
  leg: LegName;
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
        curve={input.ui?.curve}
        onChange={(f, t) => setModRange(layer.id, input.name, f, t)}
        title="Drag an end to set rest (left mark) and peak (bright mark); drag the band to move both."
      />
    );
  } else if (leg === 'design' && !modded) {
    control = (
      <Fader
        label={
          <>
            {label}
            {pinned != null && <span className="ml-1.5 text-amber text-[9px] font-semibold tracking-wider">PINNED</span>}
          </>
        }
        value={pinned ?? sceneVal}
        min={min}
        max={hi}
        defaultValue={def}
        curve={input.ui?.curve}
        color={pinned != null ? 'rgb(var(--amber))' : 'rgb(var(--design))'}
        ghost={pinned != null ? sceneVal : null}
        onChange={(v) => {
          if (pinned != null) pin(layer.id, input.name, null, 'design');
          setSceneParam(layer.id, input.name, v);
        }}
        onReset={pinned != null ? () => pin(layer.id, input.name, null, 'design') : undefined}
        title={
          pinned != null
            ? 'Pinned on the draft (it came from the wall). Moving it makes your value the scene value, which reaches the wall on TAKE. Double-click: release the pin.'
            : `Scene value. Double-click: effect default (${def}).`
        }
      />
    );
  } else {
    // Pin path: zero-rebuild knob on the room's leg.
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
        curve={input.ui?.curve}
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
      <ModChip raw={raw} disabled={!!slider} onClick={(el) => setMenu((m) => (m ? null : el))} />
      {menu && (
        <Popover anchor={menu} width={288} onClose={() => setMenu(null)}>
          <ModEditor
            layerId={layer.id}
            param={input.name}
            raw={raw}
            current={pinned ?? (typeof raw === 'number' ? raw : sceneVal)}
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
        title={editable ? 'Pick a colour' : 'Colours are edited in the Design room'}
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
