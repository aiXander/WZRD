// The deck: the crossing from your cues to the wall, at the top of the Show room's
// side column.
//
//   [ TAKE ] CLEAR   crossfade the wall to the draft over FADE, on the bar
//   FADE · BAR/NOW
//
// TAKE fires everything cued. It arms (pulses red) whenever the
// draft holds something the crowd hasn't seen yet — the one deliberately loud
// control (spec: "committing to the crowd should feel like a decision") — and its
// hover lists every row it will fire, an agent's included. CLEAR
// (was PULL) drops every cue. A fired tile needs neither: it is on the wall at
// once. No hard CUT anywhere (Xander, 2026-11-03): FADE at the far left is the
// fastest change.

import { useState } from 'react';
import {
  clearCues,
  getQuantize,
  legKey,
  pendingRows,
  setCrossfade,
  setQuantize,
  take,
  type Quantize,
} from '../state/actions';
import { useStore, type OverrideTable, type Store } from '../state/store';
import { Btn, Kbd, Seg } from '../ui/primitives';
import { Fader } from '../ui/Fader';
import { fmtFade, posToSeconds, secondsToPos } from '../ui/fadeTime';

/** One leg's `actions.ts::legKey` (its scene with its pins folded in), recomputed only
 *  when that leg's scene or pins change: riding a fader moves one leg's pins. */
function legKeyOf() {
  let json: string | null = null;
  let pins: OverrideTable | null = null;
  let key = '';
  return (j: string, p: OverrideTable) => {
    if (j !== json || p !== pins) {
      json = j;
      pins = p;
      key = legKey(j, p);
    }
    return key;
  };
}
const designKey = legKeyOf();
const liveKey = legKeyOf();

/** Whether the draft holds something the wall doesn't: TAKE arms on it. A store
 *  selector that answers a boolean, so the TAKE button re-renders only when the
 *  answer flips, never on each dial move or pin. (The stage view doesn't read it: a
 *  cue shows PREVIEW even when it equals the wall.) */
function draftDiffers(s: Store): boolean {
  if (s.groupsPending) return true;
  // No scene on a leg yet reads as nothing to take.
  if (!s.sceneJson || !s.liveSceneJson) return false;
  return designKey(s.sceneJson, s.overrides.design) !== liveKey(s.liveSceneJson, s.overrides.live);
}

const useDraftDiffers = (): boolean => useStore(draftDiffers);

/** TAKE's hover: what it will send, row by row. Read when the pointer arrives. */
function takeTitle(fade: string): string {
  const st = useStore.getState();
  const phase = st.deck?.promote ?? 'idle';
  if (phase === 'pending') return 'Waiting for the next bar line, then the wall fades to the draft.\nEdits you make now go with the next TAKE.';
  if (phase === 'ramping') return `The wall is fading to the draft over ${fade}.\nTAKE is locked until it lands.`;
  const rows = pendingRows(st.sceneJson, st.liveSceneJson, st.overrides.design, st.overrides.live, st.agentCues);
  const verb = { new: 'brings', changed: 'changes', gone: 'stops' } as const;
  const lines = rows.map((r) => `• ${r.agent ? 'AGENT · ' : ''}${verb[r.change]} ${r.row}`);
  if (st.groupsPending) lines.push('• a group’s members');
  const head = `Fade every cue onto the wall over ${fade}${getQuantize() === 'bar' ? ', starting on the next bar' : ''} (T)`;
  return lines.length
    ? `${head}\n${lines.join('\n')}\nRed pulse: the draft differs from the wall.`
    : `${head}\nNothing cued: the draft is the wall`;
}

function TakeButton() {
  const phase = useStore((s) => s.deck?.promote ?? 'idle');
  const mix = useStore((s) => s.deck?.mix ?? 0);
  const differs = useDraftDiffers();
  const fade = useStore((s) => s.masters?.crossfade ?? 0.5);
  const [title, setTitle] = useState('');
  const label =
    phase === 'pending' ? 'ON THE BAR…' : phase === 'ramping' ? `TAKING ${Math.round(mix * 100)}%` : 'TAKE';
  return (
    <button
      data-anchor="take"
      data-midi="take"
      onClick={() => take()}
      onPointerEnter={() => setTitle(takeTitle(fmtFade(fade)))}
      disabled={phase === 'ramping'}
      title={title}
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

  if (!twoLeg) {
    return <div className="p-3 text-2xs text-fg3">Single-leg engine (no control surface) — TAKE / CLEAR unavailable.</div>;
  }

  return (
    <div className="flex flex-col gap-1.5 p-1.5 h-full justify-center">
      <div className="flex items-stretch gap-1.5">
        <TakeButton />
        <Btn
          className="!h-9 !px-2 w-[58px] flex-col !gap-0"
          onClick={() => clearCues()}
          disabled={phase === 'ramping'}
          title={
            'Drop every cue: the draft becomes the wall again (scene + dials). Undo in the toast. (⇧T)\n' +
            'The wall itself doesn’t change: fired tiles stay on it.'
          }
        >
          CLEAR <Kbd>⇧T</Kbd>
        </Btn>
      </div>
      <div className="flex items-center gap-2">
        <Fader
          className="flex-1"
          label="FADE"
          midi="master.crossfade"
          value={secondsToPos(crossfade)}
          min={0}
          max={1}
          defaultValue={secondsToPos(0.5)}
          format={(p) => fmtFade(posToSeconds(p))}
          color="rgb(var(--live))"
          onChange={(p) => setCrossfade(posToSeconds(p))}
          title={
            'FADE: how long a TAKE crossfades the wall to the draft (log scale, instant at the far left). Double-click: 0.5s.\n' +
            'Fired tiles and clip changes use the Clip master instead. Drag · ⇧-drag fine · arrows nudge.'
          }
        />
        <Seg
          value={q}
          onChange={(v) => {
            setQ(v);
            setQuantize(v);
          }}
          options={[
            {
              id: 'bar',
              label: 'BAR',
              title: 'TAKE waits for the next bar line, so the fade starts on a downbeat (the button reads ON THE BAR… meanwhile).\nResets to BAR when the app restarts.',
            },
            { id: 'now', label: 'NOW', title: 'TAKE starts its fade the moment you press it, off the beat grid.' },
          ]}
        />
      </div>
    </div>
  );
}
