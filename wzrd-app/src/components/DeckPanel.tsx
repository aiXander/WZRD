// The deck: the crossing from your cues to the wall, at the top of the Show room's
// side column.
//
//   [ TAKE ] BAR/NOW CLEAR   crossfade the wall to the draft over the clip fade
//                            (the CLIP master: one fade time for the whole desk)
//
// TAKE fires everything cued. With nothing to take (the draft is the wall) it fades
// out so it doesn't invite a press. It arms (pulses red) whenever the
// draft holds something the crowd hasn't seen yet — the one deliberately loud
// control (spec: "committing to the crowd should feel like a decision") — and its
// hover lists every row it will fire, an agent's included. CLEAR
// (was PULL) drops every cue. A fired tile needs neither: it is on the wall at
// once. No hard CUT anywhere (Xander, 2026-11-03): the CLIP fade at the far left is
// the fastest change.

import { useEffect, useRef, useState } from 'react';
import {
  clearCues,
  getQuantize,
  legKey,
  pendingRows,
  setQuantize,
  take,
  type Quantize,
} from '../state/actions';
import { useStore, type OverrideTable, type Store } from '../state/store';
import { Btn, Kbd, Seg } from '../ui/primitives';
import { fmtFade } from '../ui/fadeTime';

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
  const head = `Fade every cue onto the wall over ${fade} (the CLIP fade)${getQuantize() === 'bar' ? ', starting on the next bar' : ''} (T)`;
  return lines.length
    ? `${head}\n${lines.join('\n')}\nRed pulse: the draft differs from the wall.`
    : `${head}\nNothing cued: the draft is the wall`;
}

/** After a fade lands the button holds full red this long, then settles back to TAKE over SETTLE_MS. */
const HOLD_MS = 1000;
const SETTLE_MS = 700;

/** The sweep's strip is 3× the button: red to 43.3 %, a tilted soft band (≈20 % of the
 *  button), cue blue from 50 %. Its translateX (in % of the strip) places the band:
 *  hidden left of the button (all blue) → band at the left edge (mix 0) → past the
 *  right edge, tilt included (mix 1, all red). */
const SWEEP_HIDDEN = -53.3;
const SWEEP_START = -43.3;
const SWEEP_END = -6.7;
const SWEEP_BG =
  'linear-gradient(100deg, rgb(var(--live) / 0.5) 0%, rgb(var(--live) / 0.5) 43.3%, rgb(var(--design) / 0.3) 50%, rgb(var(--design) / 0.3) 100%)';

function TakeButton() {
  const phase = useStore((s) => s.deck?.promote ?? 'idle');
  const mix = useStore((s) => s.deck?.mix ?? 0);
  const differs = useDraftDiffers();
  const fade = useStore((s) => s.masters?.clipFade ?? 0.5);
  const [title, setTitle] = useState('');
  // Waiting for the bar line reads the same as the fade itself: one state, "FADING…".
  const fading = phase !== 'idle';
  // After the fade lands: 'hold' keeps the full red, 'settle' crossfades back to TAKE.
  const [after, setAfter] = useState<'none' | 'hold' | 'settle'>('none');
  const wasFading = useRef(false);
  useEffect(() => {
    const was = wasFading.current;
    wasFading.current = fading;
    if (fading) return setAfter('none');
    if (!was) return;
    setAfter('hold');
    const toSettle = setTimeout(() => setAfter('settle'), HOLD_MS);
    const toNone = setTimeout(() => setAfter('none'), HOLD_MS + SETTLE_MS);
    return () => {
      clearTimeout(toSettle);
      clearTimeout(toNone);
    };
  }, [fading]);
  const active = fading || after === 'hold';
  const ease = `${after === 'settle' ? SETTLE_MS : 150}ms ease-out`;
  const sweep = phase === 'pending' ? SWEEP_HIDDEN : phase === 'ramping' ? SWEEP_START + (SWEEP_END - SWEEP_START) * mix : SWEEP_END;
  return (
    <button
      data-anchor="take"
      data-midi="take"
      onClick={() => take()}
      onPointerEnter={() => setTitle(takeTitle(fmtFade(fade)))}
      disabled={phase === 'ramping'}
      title={title}
      style={after === 'settle' ? { transitionDuration: `${SETTLE_MS}ms` } : undefined}
      className={
        // No overflow-hidden here: `.arm-glow`'s pulse lives outside the box.
        'relative flex-1 min-w-0 h-9 whitespace-nowrap rounded-lg border text-[14px] font-bold tracking-[0.18em] transition ' +
        (active
          ? 'border-line2 text-white'
          : differs
          ? 'border-live bg-live/15 text-white arm-glow hover:bg-live/30'
          : // Nothing to take: faded out so it doesn't ask for a press (still clickable, for a re-TAKE).
            'border-line2 bg-panel2 text-fg3 opacity-30 hover:opacity-50')
      }
    >
      <span
        className="absolute inset-0 rounded-[inherit] overflow-hidden pointer-events-none"
        style={{ opacity: active ? 1 : 0, transition: `opacity ${ease}` }}
      >
        {/* A fade, not a load: the wall's red sweeps in over the draft's blue as the mix
            rises, behind a soft tilted edge, with no percentage or time that reads as
            waiting on the tool. The mix trickles in at ~10 Hz; the transform transition
            glides between the steps (only while ramping, so a new TAKE snaps back to blue). */}
        <span
          className="absolute inset-y-0 left-0 w-[300%] will-change-transform"
          style={{
            background: SWEEP_BG,
            transform: `translateX(${sweep}%)`,
            transition: phase === 'ramping' ? 'transform 120ms linear' : 'none',
          }}
        />
      </span>
      <span className="relative grid place-items-center">
        <span className="[grid-area:1/1]" style={{ opacity: active ? 1 : 0, transition: `opacity ${ease}` }}>
          FADING…
        </span>
        <span
          className="[grid-area:1/1] flex items-center gap-2"
          style={{ opacity: active ? 0 : 1, transition: `opacity ${ease}` }}
        >
          TAKE
          <span className="text-[10px] font-medium tracking-normal opacity-70">{fmtFade(fade)}</span>
        </span>
      </span>
    </button>
  );
}

export function DeckPanel() {
  const phase = useStore((s) => s.deck?.promote ?? 'idle');
  const twoLeg = useStore((s) => s.deck?.two_leg ?? false);
  const [q, setQ] = useState<Quantize>(getQuantize());

  if (!twoLeg) {
    return <div className="p-3 text-2xs text-fg3">Single-leg engine (no control surface) — TAKE / CLEAR unavailable.</div>;
  }

  return (
    <div className="flex items-center gap-1.5 p-1.5 h-full">
      <TakeButton />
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
            title: 'TAKE waits for the next bar line, so the fade starts on a downbeat (the button reads FADING… meanwhile).\nResets to BAR when the app restarts.',
          },
          { id: 'now', label: 'NOW', title: 'TAKE starts its fade the moment you press it, off the beat grid.' },
        ]}
      />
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
  );
}
