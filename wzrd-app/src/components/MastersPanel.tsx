// Masters — the operator's final stage, invisible to the AI. Written to both
// legs at once (actions.setMaster) so a TAKE never makes them jump, which is
// why this panel has no leg colour: it's always "the room".
//
// Next to it: what the room hears. Band meters, onset lamps (kick / snare /
// hats), and the AUDIO master that scales how hard the surface listens.

import { flash, setClipFade, setClipFadeMode, setMaster, setWallCorrection, toggleBlackout, toggleFreeze } from '../state/actions';
import { useStore, type Masters } from '../state/store';
import { fmtFade, posToSeconds, secondsToPos } from '../ui/fadeTime';
import { MasterFader } from '../ui/MasterFader';
import { Btn, Kbd } from '../ui/primitives';

type Def = {
  key: keyof Masters;
  label: string;
  max: number;
  def: number;
  color: string;
  fmt: (v: number) => string;
  title: string;
};

const pct = (v: number) => `${Math.round(v * 100)}%`;
const MASTERS: Def[] = [
  {
    key: 'brightness',
    label: 'Master',
    max: 2,
    def: 1,
    color: 'rgb(var(--fg))',
    fmt: pct,
    title: 'Overall light output (0–200%). Double-click: 100%. B = blackout.',
  },
  {
    key: 'saturation',
    label: 'Sat',
    max: 2,
    def: 1,
    color: 'rgb(var(--design))',
    fmt: pct,
    title: 'Colour saturation (0 = white light, 200% = punchy). Double-click: 100%.',
  },
  {
    key: 'speed',
    label: 'Speed',
    max: 4,
    def: 1,
    color: 'rgb(var(--amber))',
    fmt: (v) => `${v.toFixed(2)}×`,
    title: 'Time-stretch every animation (0 = freeze, 4× = rush). Double-click: 1×.',
  },
  {
    key: 'audioListen',
    label: 'Audio',
    max: 1,
    def: 1,
    color: 'rgb(var(--mod))',
    fmt: pct,
    title: 'How hard the surface listens — scales every audio-driven parameter. Double-click: 100%.',
  },
];

/** The engine's clip-fade modes, by index (`drivers::ClipFade`, persisted). */
const CLIP_FADE_MODES = [
  { value: 0, label: 'Alpha', title: 'Alpha: a plain dissolve from the old clip to the new.' },
  { value: 1, label: 'Add', title: 'Add: both clips at full light through the middle, a bloom instead of a dip.' },
  { value: 2, label: 'Luma', title: "Luma: the new clip's highlights burn in first, the old clip's shadows go first." },
  { value: 3, label: 'Black', title: 'Black: a dip through black, the old clip out over the first half, the new one in over the second.' },
];

export function MastersPanel() {
  const m = useStore((s) => s.masters?.live);
  const clipFade = useStore((s) => s.masters?.clipFade ?? 0.5);
  const clipFadeMode = useStore((s) => s.masters?.clipFadeMode ?? 0);
  const wallCorrection = useStore((s) => s.masters?.wallCorrection ?? 0);
  const dark = (m?.brightness ?? 1) < 0.001;
  const frozen = (m?.speed ?? 1) < 0.0001;
  return (
    <div className="flex flex-col h-full min-h-0 p-3 gap-2.5">
      <div className="flex-1 min-h-[120px] grid grid-cols-6 gap-2">
        {MASTERS.map((d) => (
          <MasterFader
            key={d.key}
            reserveMode
            label={d.label}
            value={m?.[d.key] ?? d.def}
            min={0}
            max={d.max}
            defaultValue={d.def}
            color={d.color}
            format={d.fmt}
            title={d.title}
            onChange={(v) => setMaster(d.key, v)}
          />
        ))}
        <MasterFader
          label="Clip"
          value={secondsToPos(clipFade)}
          min={0}
          max={1}
          defaultValue={secondsToPos(0.5)}
          color="rgb(var(--live))"
          format={(p) => fmtFade(posToSeconds(p))}
          title="Clip fade: how long a layer takes to change clips when you click another one (log scale, CUT at the bottom). Double-click: 0.5s."
          onChange={(p) => setClipFade(posToSeconds(p))}
          mode={{
            value: clipFadeMode,
            options: CLIP_FADE_MODES,
            onChange: setClipFadeMode,
            title: 'How the clip fade looks',
          }}
        />
        <MasterFader
          reserveMode
          label="Wall"
          value={wallCorrection}
          min={0}
          max={1}
          defaultValue={0}
          color="rgb(var(--ok))"
          format={pct}
          title="Wall correction: 0 = the projector's full brightness everywhere; up = the wall's own colours corrected (pale stone dimmed, dark and red patches boosted toward neutral), at the cost of brightness. Never on test patterns or the overlay. Saved with the show. Double-click: 0%."
          onChange={setWallCorrection}
        />
      </div>
      <div className="grid grid-cols-3 gap-1.5">
        <Btn
          tone="danger"
          active={dark}
          onClick={() => toggleBlackout()}
          title="Kill the light (master to 0) — press again to restore. (B)"
        >
          {dark ? 'RESTORE' : 'BLACK'} <Kbd>B</Kbd>
        </Btn>
        <button
          onPointerDown={() => flash(true)}
          onPointerUp={() => flash(false)}
          onPointerLeave={() => flash(false)}
          title="Hold for a burst — master to 200% while pressed (hold F)"
          className="h-7 rounded-md border border-line bg-panel2 text-xs font-medium text-fg2 hover:border-fg3 hover:text-fg active:bg-white active:text-black active:border-white inline-flex items-center justify-center gap-1.5"
        >
          FLASH <Kbd>F</Kbd>
        </button>
        <Btn
          tone="design"
          active={frozen}
          onClick={() => toggleFreeze()}
          title="Freeze every animation (speed 0) — press again to thaw. (Z)"
        >
          FREEZE <Kbd>Z</Kbd>
        </Btn>
      </div>
    </div>
  );
}
