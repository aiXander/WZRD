// The deck — the Design room's crossing from the draft to the wall, in the same
// place in both show rooms.
//
//   [ TAKE ] PULL   crossfade the wall to the draft over FADE, on the bar
//   FADE · BAR/NOW
//
// TAKE arms (pulses red) whenever design holds something the crowd hasn't
// seen yet — the one deliberately loud control (spec: "committing to the
// crowd should feel like a decision"). The Live room has no TAKE (everything
// there plays on the wall at once) and no PULL: it keeps only FADE + BAR/NOW,
// which a look recalled there crosses over. No hard CUT anywhere (Xander,
// 2026-11-03): FADE at the far left is the fastest change.

import { useMemo, useState } from 'react';
import {
  designDiffers,
  getQuantize,
  overridesDiffer,
  pullLive,
  setCrossfade,
  setQuantize,
  take,
  type Quantize,
} from '../state/actions';
import { useStore } from '../state/store';
import { Btn, Kbd, Seg } from '../ui/primitives';
import { Fader } from '../ui/Fader';
import { fmtFade, posToSeconds, secondsToPos } from '../ui/fadeTime';

/** Whether the draft holds something the wall doesn't: TAKE arms on it. It parses
 *  and canonicalises both scenes, so only TakeButton asks, and the scene half is
 *  memoised apart from the pins: riding a fader moves only the pins. */
function useDraftDiffers(): boolean {
  const designJson = useStore((s) => s.sceneJson);
  const liveJson = useStore((s) => s.liveSceneJson);
  const designOv = useStore((s) => s.overrides.design);
  const liveOv = useStore((s) => s.overrides.live);
  const groupsPending = useStore((s) => s.groupsPending);
  const scenes = useMemo(() => designDiffers(designJson, liveJson), [designJson, liveJson]);
  const pins = useMemo(() => overridesDiffer(designOv, liveOv), [designOv, liveOv]);
  // No scene on a leg yet reads as nothing to take, as in designDiffers.
  return groupsPending || scenes || (!!designJson && !!liveJson && pins);
}

function TakeButton() {
  const phase = useStore((s) => s.deck?.promote ?? 'idle');
  const mix = useStore((s) => s.deck?.mix ?? 0);
  const differs = useDraftDiffers();
  const fade = useStore((s) => s.masters?.crossfade ?? 0.5);
  const label =
    phase === 'pending' ? 'ON THE BAR…' : phase === 'ramping' ? `TAKING ${Math.round(mix * 100)}%` : 'TAKE';
  return (
    <button
      data-anchor="take"
      onClick={() => take()}
      disabled={phase === 'ramping'}
      title={`Crossfade the wall to the draft over ${fmtFade(fade)}${getQuantize() === 'bar' ? ', starting on the next bar' : ''} (T)`}
      className={
        // No overflow-hidden here: `.arm-glow`'s pulse lives outside the box.
        'relative flex-1 min-w-0 h-9 whitespace-nowrap rounded-lg border text-[14px] font-bold tracking-[0.18em] transition-colors ' +
        (phase !== 'idle'
          ? 'border-live bg-live/20 text-white'
          : differs
          ? 'border-live bg-live/15 text-white arm-glow hover:bg-live/30'
          : 'border-line2 bg-panel2 text-fg3 hover:text-fg hover:border-live/60')
      }
    >
      {phase !== 'idle' && (
        <span className="absolute inset-0 rounded-[inherit] overflow-hidden pointer-events-none">
          {phase === 'ramping' && (
            <span className="absolute inset-y-0 left-0 bg-live/60" style={{ width: `${Math.round(mix * 100)}%` }} />
          )}
          {phase === 'pending' && <span className="absolute inset-0 bg-live/20 animate-pulse" />}
        </span>
      )}
      <span className="relative flex items-center justify-center gap-2">
        {label}
        {phase === 'idle' && <span className="text-[10px] font-medium tracking-normal opacity-70">{fmtFade(fade)}</span>}
      </span>
    </button>
  );
}

export function DeckPanel() {
  const crossfade = useStore((s) => s.masters?.crossfade ?? 0.5);
  const phase = useStore((s) => s.deck?.promote ?? 'idle');
  const twoLeg = useStore((s) => s.deck?.two_leg ?? false);
  const [q, setQ] = useState<Quantize>(getQuantize());
  const wall = useStore((s) => s.route === 'live');

  if (!twoLeg) {
    return <div className="p-3 text-2xs text-fg3">Single-leg engine (no control surface) — TAKE / PULL unavailable.</div>;
  }

  return (
    <div className="flex flex-col gap-1.5 p-1.5 h-full justify-center">
      {!wall && (
      <div className="flex items-stretch gap-1.5">
        <TakeButton />
        <Btn
          className="!h-9 !px-2 w-[58px] flex-col !gap-0"
          onClick={() => pullLive()}
          disabled={phase === 'ramping'}
          title="Copy what's on the wall (scene + dials) back into the draft — start editing from the wall. Discards draft edits. (P)"
        >
          PULL <Kbd>P</Kbd>
        </Btn>
      </div>
      )}
      <div className="flex items-center gap-2">
        <Fader
          className="flex-1"
          label="FADE"
          value={secondsToPos(crossfade)}
          min={0}
          max={1}
          defaultValue={secondsToPos(0.5)}
          format={(p) => fmtFade(posToSeconds(p))}
          color="rgb(var(--live))"
          onChange={(p) => setCrossfade(posToSeconds(p))}
          title={(wall ? 'Look crossfade time' : 'TAKE crossfade time') + ' — log scale, instant at the far left. Double-click: 0.5s'}
        />
        <Seg
          value={q}
          onChange={(v) => {
            setQ(v);
            setQuantize(v);
          }}
          options={[
            { id: 'bar', label: 'BAR', title: `${wall ? 'A look' : 'TAKE'} starts on the next bar line (lands on a downbeat)` },
            { id: 'now', label: 'NOW', title: `${wall ? 'A look' : 'TAKE'} starts immediately` },
          ]}
        />
      </div>
    </div>
  );
}
