// Masters — the operator's final stage, invisible to the AI. Written to both
// legs at once (actions.setMaster) so a TAKE never makes them jump, which is
// why this panel has no leg colour: it's always "the room". The top of the Show
// room's Masters tab, over the master effects (`Show.tsx`). The ▴ in its corner folds
// the faders into one strip of readouts (MIDI still rides them), so the master effects'
// dials get the height; a click on the strip opens them again.
// Blackout / flash / freeze have no buttons, only their keys (B, hold F, Z).

import { setClipFade, setClipFadeMode, setClipSound, setMaster, setWallCorrection } from '../state/actions';
import { BLEND_MODES, type BlendMode } from '../state/scene';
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

/** The clip-fade look: the layer blend modes, in the layer menu's order and names
 *  (`scene.ts::BLEND_MODES`). The value is the engine's persisted index
 *  (`drivers::ClipFade`: 0 alpha, 1 add, 2 luma, 3 black, 4 lighten, 5 screen,
 *  6 multiply); add, lighten, screen and multiply pass through that layer blend. */
const FADE_INDEX: Record<BlendMode, number> = { alpha: 0, add: 1, luma: 2, lighten: 4, screen: 5, multiply: 6 };
const FADE_TITLE: Record<BlendMode, string> = {
  add: 'Add: both clips at full light through the middle, a bloom instead of a dip.',
  lighten: 'Lighten: through the brighter of the two clips, pixel by pixel; no blow-out to white.',
  screen: 'Screen: through the two screened together, a softer bloom than add.',
  multiply: 'Multiply: a dip through what the two clips share (black where they share nothing).',
  alpha: 'Alpha: a plain dissolve from the old clip to the new.',
  luma: 'Luma: a dissolve that crosses the bright parts first and the shadows last, without dimming the middle.',
};
const CLIP_FADE_MODES = BLEND_MODES.map(({ mode }) => ({ value: FADE_INDEX[mode], label: mode, title: FADE_TITLE[mode] }));
/** Black isn't a layer blend: listed only while the engine holds it (an older
 *  session; `feed.go` still uses it for the crowd's turns). */
const BLACK_FADE = { value: 3, label: 'black', title: 'Black: a dip through black, the old clip out over the first 40%, black through the middle, the new one in over the last 40%.' };

/** The folded panel's height (`Show.tsx` gives the pane this while folded). */
export const MASTERS_FOLDED = '34px';

export function MastersPanel({ folded, onFold }: { folded: boolean; onFold: (folded: boolean) => void }) {
  const m = useStore((s) => s.masters?.live);
  const clipFade = useStore((s) => s.masters?.clipFade ?? 0.5);
  const clipFadeMode = useStore((s) => s.masters?.clipFadeMode ?? 0);
  const wallCorrection = useStore((s) => s.masters?.wallCorrection ?? 0);
  const sound = useStore((s) => s.masters?.clipSound ?? 0);
  const speaker = useStore((s) => s.masters?.clipSpeaker ?? null);
  const speakerOpen = useStore((s) => s.masters?.clipSpeakerOpen ?? false);
  // Up with no speaker: the readout says so instead of a level nobody hears.
  const soundLevel = (v: number) => (v > 0 && !speakerOpen ? 'no out' : v > 0 ? pct(v) : 'off');
  const soundColor = sound > 0 && !speakerOpen ? 'rgb(var(--bad))' : 'rgb(var(--mod))';
  if (folded) {
    const read = [
      ...MASTERS.map((d) => ({ label: d.label, value: d.fmt(Math.min(m?.[d.key] ?? d.def, d.max)), color: d.color })),
      { label: 'Clip', value: fmtFade(clipFade), color: 'rgb(var(--live))' },
      { label: 'Wall', value: pct(wallCorrection), color: 'rgb(var(--ok))' },
      { label: 'Sound', value: soundLevel(sound), color: soundColor },
    ];
    return (
      <button
        type="button"
        onClick={() => onFold(false)}
        title="Masters, folded (Master · Sat · Speed · Audio · Clip · Wall · Sound): MIDI and keys still ride them. Click to show the faders"
        className="w-full h-full grid grid-cols-[repeat(7,minmax(0,1fr))_14px] items-center gap-1 px-2 text-left hover:bg-panel2 rounded-lg"
      >
        {read.map((r) => (
          <span key={r.label} title={r.label} className="min-w-0 truncate text-center font-mono text-[11px]" style={{ color: r.color }}>
            {r.value}
          </span>
        ))}
        <span className="text-fg3 text-[11px]">▸</span>
      </button>
    );
  }
  return (
    <div className="relative flex flex-col h-full min-h-0 p-2 gap-2">
      <button
        type="button"
        onClick={() => onFold(true)}
        title="Fold the masters into one line: more room for the master effects' dials"
        aria-label="Fold the masters"
        className="absolute top-0.5 right-0.5 z-10 w-4 h-4 flex items-center justify-center rounded-sm text-[10px] leading-none text-fg4 hover:text-fg hover:bg-panel2"
      >
        ▴
      </button>
      <div className="flex-1 min-h-[120px] grid grid-cols-7 gap-2">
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
            options: clipFadeMode === BLACK_FADE.value ? [...CLIP_FADE_MODES, BLACK_FADE] : CLIP_FADE_MODES,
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
        <MasterFader
          label="Sound"
          midi="master.clipSound"
          value={sound}
          min={0}
          max={1}
          defaultValue={0}
          color={soundColor}
          format={soundLevel}
          title={`Sound of the clips on the wall, from the decks marked ♪ on their tab: one clip at a time, once per firing.\n${sound > 0 && speaker ? (speakerOpen ? `Playing on ${speaker}.` : `Waiting for ${speaker}.`) : 'Off.'} It plays on the Mac's sound output of the moment you raise it from 0; to change speaker, drop it to 0 and raise it again. Double-click: off.\nDrag · ⇧-drag fine · arrows nudge.`}
          onChange={setClipSound}
        />
      </div>
    </div>
  );
}
