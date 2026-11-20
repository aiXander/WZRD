// Masters — the operator's final stage, invisible to the AI. Written to both
// legs at once (actions.setMaster) so a TAKE never makes them jump, which is
// why this panel has no leg colour: it's always "the room". The top of the Show
// room's Masters tab, over the master effects (`Show.tsx`).
// Blackout / flash / freeze have no buttons, only their keys (B, hold F, Z).

import { setClipFade, setClipFadeMode, setMaster, setWallCorrection } from '../state/actions';
import { BRIGHTNESS_MAX } from '../state/brightness';
import { BRIGHTNESS_CURVE, SPEED_CURVE, SPEED_MAX } from '../state/masterScale';
import { useStore, type Masters } from '../state/store';
import { fmtFade, posToSeconds, secondsToPos } from '../ui/fadeTime';
import { MasterFader } from '../ui/MasterFader';

type Def = {
  key: keyof Masters;
  label: string;
  max: number;
  def: number;
  color: string;
  fmt: (v: number) => string;
  title: string;
  /** A fader whose travel isn't linear: position (0..1) ↔ value. */
  curve?: { toValue: (p: number) => number; toPos: (v: number) => number };
};

const pct = (v: number) => `${Math.round(v * 100)}%`;
/** Decimals in the dark end, where the brightness curve gives the travel. */
const finePct = (v: number) => {
  const p = v * 100;
  return `${p >= 10 ? Math.round(p) : p >= 1 ? p.toFixed(1) : p.toFixed(2)}%`;
};
/** Every master's tip ends on how it acts and how to ride it. */
const HOW = '\nHits the cue and the wall at once: no TAKE needed.\nDrag · ⇧-drag fine · arrows nudge.';
const MASTERS: Def[] = [
  {
    key: 'brightness',
    label: 'Master',
    max: BRIGHTNESS_MAX,
    def: 1,
    color: 'rgb(var(--fg))',
    fmt: finePct,
    title: 'Overall light output (0–150%, square-law: the bottom of the travel is the dark end, 1% sits ~8% up). Double-click: 100%. B = blackout, hold F = flash.',
    curve: BRIGHTNESS_CURVE,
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
    max: SPEED_MAX,
    def: 1,
    color: 'rgb(var(--amber))',
    fmt: (v) => `${v.toFixed(2)}×`,
    title: 'Time-stretch every animation (log scale: 0 = freeze, 1× past the middle, 5× = rush). Double-click: 1×.',
    curve: SPEED_CURVE,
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
  { value: 2, label: 'Luma', title: "Luma: a dissolve that crosses the bright parts first and the shadows last, without dimming the middle." },
  { value: 3, label: 'Black', title: 'Black: a dip through black, the old clip out over the first half, the new one in over the second.' },
];

export function MastersPanel() {
  const m = useStore((s) => s.masters?.live);
  const clipFade = useStore((s) => s.masters?.clipFade ?? 0.5);
  const clipFadeMode = useStore((s) => s.masters?.clipFadeMode ?? 0);
  const wallCorrection = useStore((s) => s.masters?.wallCorrection ?? 0);
  return (
    <div className="flex flex-col h-full min-h-0 p-2 gap-2">
      <div className="flex-1 min-h-[120px] grid grid-cols-6 gap-2">
        {MASTERS.map((d) => {
          // A value stored above the range (an older show's 200% master) reads as the top.
          const value = Math.min(m?.[d.key] ?? d.def, d.max);
          const c = d.curve;
          return c ? (
            <MasterFader
              key={d.key}
              midi={`master.${d.key}`}
              label={d.label}
              value={c.toPos(value)}
              min={0}
              max={1}
              defaultValue={c.toPos(d.def)}
              color={d.color}
              format={(p) => d.fmt(c.toValue(p))}
              title={d.title + HOW}
              onChange={(p) => setMaster(d.key, Math.min(c.toValue(p), d.max))}
            />
          ) : (
            <MasterFader
              key={d.key}
              midi={`master.${d.key}`}
              label={d.label}
              value={value}
              min={0}
              max={d.max}
              defaultValue={d.def}
              color={d.color}
              format={d.fmt}
              title={d.title + HOW}
              onChange={(v) => setMaster(d.key, Math.min(v, d.max))}
            />
          );
        })}
        <MasterFader
          label="Clip"
          midi="master.clipFade"
          value={secondsToPos(clipFade)}
          min={0}
          max={1}
          defaultValue={secondsToPos(0.5)}
          color="rgb(var(--live))"
          format={(p) => fmtFade(posToSeconds(p))}
          title={'Clip fade: how long a layer takes to change clips when you click another one, and how long TAKE fades the wall to the draft (log scale, CUT at the bottom). Double-click: 0.5s.\nThe ▾ under it picks how the clips blend.' + HOW}
          onChange={(p) => setClipFade(posToSeconds(p))}
          mode={{
            value: clipFadeMode,
            options: CLIP_FADE_MODES,
            onChange: setClipFadeMode,
            title: 'Clip fade look',
          }}
        />
        <MasterFader
          label="Wall"
          midi="master.wallCorrection"
          value={wallCorrection}
          min={0}
          max={1}
          defaultValue={0}
          color="rgb(var(--ok))"
          format={pct}
          title={`Wall correction: 0 = the projector's full brightness everywhere; up = the wall's own colours corrected (pale stone dimmed, dark and red patches boosted toward neutral), at the cost of brightness. Never on test patterns or the overlay. Saved with the show. Double-click: 0%.${HOW}`}
          onChange={setWallCorrection}
        />
      </div>
    </div>
  );
}
