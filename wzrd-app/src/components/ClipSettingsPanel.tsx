// A deck clip's own settings, opened by right-clicking its slot: what Resolume
// shows on a clip, in one column laid over the Show room's side column under the
// deck (the FX stack or masters), so the stage stays in view while you edit; a
// press anywhere outside it closes it. Elsewhere it hangs off the tile. Picture: how it fills its frame (the show's
// clip fill unless it picks its own), which frame, a turn, flips, zoom and pan.
// Playback: speed, direction, loop mode, trim, what a trigger does, smoothing.
// Every change lands in the slot at once and, when the clip plays on the draft, in the layer too
// (`decks.ts::updateClipSettings`); the wall follows at TAKE as usual.
// "More like this ×N" re-runs the render that made it, filed back into this
// deck and row as NEW (`state/moreLike.ts`); a paid one shows its cost first.

import { useEffect, useMemo, useState } from 'react';
import { libraryRecord, openInOs, type LibraryItem, type RenderRecord } from '../api/hub';
import { CLIP_FILLS, clipPlayerOf, type ClipSettings } from '../state/clips';
import {
  DROP_DEFAULTS,
  UNASSIGNED,
  activeDeck,
  isBakedSeamless,
  removeSlot,
  setLoop,
  setSlotThumb,
  smoothAvailable,
  smoothClip,
  smoothFactor,
  unsmoothClip,
  updateClipSettings,
  useDecks,
  type Slot,
  rowRef,
} from '../state/decks';
import { DETENT, cadence, exactSpeed, snapSpeed, useOutputHz } from '../state/cadence';
import { showName } from '../state/hub';
import { useProjectInfo } from '../state/projectAssets';
import { rowLayer } from '../state/deckRows';
import { sceneJsonFor, targetOfSelect } from '../state/scene';
import { canMoreLike, moreEstimate, moreLikeThis } from '../state/moreLike';
import { RESET_THUMB_TITLE, THUMB_LABEL, THUMB_TITLE, retakeTileThumbnail } from '../state/tileThumbnail';
import { TileAutoPlay } from './AutoPlayControls';
import { ClipTransport } from './ClipTransport';
import { useControlLeg, useStore } from '../state/store';
import { Fader } from '../ui/Fader';
import { AGENT_REF_LABEL, AGENT_REF_TITLE, copySlotRef } from '../ui/agentRef';
import { copyPaths } from '../ui/media/copyPath';
import { Popover } from '../ui/Popover';
import { Btn, Seg } from '../ui/primitives';
import { RangeFader } from '../ui/RangeFader';
import { TRASH_MINUTES } from '../ui/media/trash';

// The Speed fader is log-like so slow motion gets the travel: 0× at the left,
// 1× dead centre, 4× at the right. A true log can't reach 0 (the hold), hence
// the shifted exponential. Rounded to 0.001 so ⇧-arrow can still move it.
const posToSpeed = (p: number) => Math.round(((9 ** p - 1) / 2) * 1000) / 1000;
const speedToPos = (v: number) => Math.log(2 * v + 1) / Math.log(9);
const SMOOTH_FACTORS = [2, 4, 8];
// A seamless loop's Fade dial, seconds: the engine's default (`effects.rs::DEFAULT_SEAM_SEC`),
// the dial's range, and its taper (cubed: 1 s sits at 40 % of the bar, 2 s near half).
const SEAM_DEFAULT = 2;
const SEAM_MAX = 15;
const SEAM_CURVE = 3;
/** The shortest trim the in/out control allows. */
const MIN_TRIM = 0.005;
/** Where it docks: the Show room's side-column panes, except the deck (TAKE stays reachable). */
const DOCK = '[data-split="show.side"][data-pane]:not([data-pane="deck"])';

function Row({ label, title, children }: { label: string; title?: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2 min-h-[26px]">
      <span className="w-[58px] shrink-0 text-[10px] text-fg3" title={title}>
        {label}
      </span>
      <div className="flex-1 min-w-0 flex flex-wrap items-center gap-1.5">{children}</div>
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1 min-w-0">
      <span className="label pb-0.5">{title}</span>
      {children}
    </div>
  );
}

/** One small choice button of a row (a smoothing factor). */
function Chip({
  on = false,
  className,
  ...props
}: { on?: boolean } & React.ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      {...props}
      className={
        'h-[18px] px-1.5 rounded text-[10px] border ' +
        (className ?? (on ? 'border-line2 bg-raised text-fg' : 'border-line text-fg3 hover:text-fg'))
      }
    />
  );
}

const clock = (s: number) => {
  const m = Math.floor(s / 60);
  return `${m}:${(s - m * 60).toFixed(2).padStart(5, '0')}`;
};

/** "36.0 fps" etc: what the operator gets at this speed. */
function speedReadout(speed: number, fps: number | null | undefined): string {
  if (speed === 0) return 'held on its in point';
  if (!fps) return `${speed.toFixed(2)}× source speed`;
  return `${(fps * speed).toFixed(1)} fps from a ${fps.toFixed(fps % 1 ? 2 : 0)} fps source`;
}

const CADENCE = {
  even: { label: 'even', tone: 'text-ok', title: (hz: number) => `Every clip frame holds the same number of ${hz} Hz refreshes: the smoothest motion this speed can give.` },
  source: { label: 'source rate', tone: '', title: (hz: number) => `The speed the clip was made at. Its frames hold a regular pattern of ${hz} Hz refreshes.` },
  uneven: {
    label: 'uneven',
    tone: 'text-amber',
    title: (hz: number) =>
      `Clip frames hold a mixed number of ${hz} Hz refreshes, which can hitch on slow, smooth motion. Drag the speed near an even rate and it sticks there.`,
  },
} as const;

/** N more renders like this clip, filed into this deck and row as NEW when they land.
 *  A paid run asks first: the first click shows the estimate, the second starts it. */
function MoreLikeThisHere({ id, row }: { id: string | null; row: string }) {
  const [rec, setRec] = useState<RenderRecord | null>(null);
  const [n, setN] = useState(3);
  const [cost, setCost] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    // Another clip's record never answers for this one, however late it lands.
    let live = true;
    setRec(null);
    setCost(null);
    if (id) libraryRecord(id).then((r) => live && setRec(r), () => live && setRec(null));
    return () => {
      live = false;
    };
  }, [id]);
  if (!rec || !canMoreLike(rec)) return null;
  const toast = useStore.getState().toast;
  const run = async () => {
    setBusy(true);
    try {
      if (cost == null) {
        const { usd } = await moreEstimate(rec, n);
        if (usd > 0) return setCost(usd);
      }
      const deck = activeDeck(useDecks.getState().doc)?.name;
      const jobs = await moreLikeThis(rec, n, deck ? { deck, row } : undefined);
      if (!jobs) return;
      toast(`${jobs.length} more like this rendering: they arrive in ${deck ?? 'the deck'} marked NEW`, 'ok');
      setCost(null);
    } catch (e) {
      toast(`More like this refused: ${e}`, 'bad');
    } finally {
      setBusy(false);
    }
  };
  return (
    <span className="inline-flex items-center gap-0.5">
      <Btn
        size="xs"
        tone={cost != null ? 'deck' : undefined}
        disabled={busy}
        onClick={run}
        title={`Re-run the ${rec.tool} render that made this clip with new seeds; the results land in this row as NEW tiles`}
      >
        {cost != null ? `Spend ~$${cost.toFixed(2)}? Start` : `More like this ×${n}`}
      </Btn>
      <button
        type="button"
        className="text-[10px] text-fg3 hover:text-fg px-0.5"
        onClick={() => {
          setN((v) => (v % 8) + 1);
          setCost(null);
        }}
        title="How many (click to cycle 1–8)"
      >
        ▾
      </button>
    </span>
  );
}

export function ClipSettingsPanel({
  slot,
  info,
  row,
  anchor,
  onClose,
  onDeleteFromDisk,
}: {
  slot: NonNullable<Slot>;
  info?: Partial<LibraryItem>;
  row: string;
  anchor: HTMLElement | null;
  onClose: () => void;
  /** Opens the Delete-from-disk dialog (the tile owns it, since this panel closes first). */
  onDeleteFromDisk: () => void;
}) {
  const baking = useDecks((d) => d.baking[slot.path]);
  const [dock] = useState(() => [...document.querySelectorAll<HTMLElement>(DOCK)]);
  const docked = dock.length > 0;
  const [canSmooth, setCanSmooth] = useState(false);
  useEffect(() => {
    void smoothAvailable().then(setCanSmooth);
  }, []);
  const s: ClipSettings = slot.settings ?? {};
  const set = (patch: ClipSettings) => updateClipSettings(slot.path, patch);
  // The FX stack's timeline, while this very clip plays on the leg you aim at.
  const leg = useControlLeg();
  const legScene = useStore((st) => sceneJsonFor(st, leg));
  const layer = rowLayer(row);
  const player = useMemo(() => (layer ? clipPlayerOf(legScene, layer, slot.path) : null), [legScene, layer, slot.path]);

  const rate = s.rate ?? 1;
  const bpm = useStore((st) => st.transport?.[leg].bpm ?? 120);
  const dir: 'fwd' | 'rev' = rate < 0 ? 'rev' : 'fwd';
  const signed = (v: number) => (dir === 'rev' ? -v : v);
  const [tIn, tOut] = [s.in ?? 0, s.out ?? 1];
  const duration = info?.duration_s ?? null;
  const span = duration ? duration * (tOut - tIn) : null;
  // An old baked seamless copy shows as Seamless; any change moves it back to its file.
  const loop = isBakedSeamless(slot.path) ? 'seamless' : (s.loop ?? 'loop');
  const seam = s.seam ?? SEAM_DEFAULT;
  // The engine caps a seamless fade at half the trimmed clip.
  const seamMax = span != null ? span / 2 : Infinity;
  // One pass, in clip seconds: a seamless loop is its fade shorter; a bounce plays it twice per cycle.
  const pass = span != null ? (loop === 'seamless' ? span - Math.min(seam, seamMax) : span) : null;
  // Beat-synced, the tempo sets the speed; else the dial does.
  const speed = s.beats && pass != null ? (pass / s.beats) * (bpm / 60) : Math.abs(rate);
  const cycle = pass != null && speed > 0 ? ((loop === 'bounce' ? 2 : 1) * pass) / speed : null;
  // Speeds whose frames land evenly on the output's refreshes (`state/cadence.ts`).
  const hz = useOutputHz();
  const fps = info?.fps ?? null;
  const fit = fps ? cadence(speed, fps, hz) : null;
  // What `Auto` means here: the show's clip fill, picked in show setup.
  const { info: show } = useProjectInfo(showName());
  const showFill = CLIP_FILLS.find((f) => f.id === (show?.clip_fill ?? 'mirror')) ?? CLIP_FILLS[0];
  const showTurns = showFill.id === 'rotate_cw' || showFill.id === 'rotate_ccw';
  // The mirror's blend dial shows only while the clip mirrors (its own Mirror, or Auto on a mirroring show).
  const mirrors = s.fit === 'mirror' || (s.fit === 'auto' && showFill.id === 'mirror');

  const name = info?.name ?? slot.path.split('/').pop();
  const meta = [
    info?.w && info?.h ? `${info.w}×${info.h}` : null,
    info?.fps ? `${info.fps.toFixed(info.fps % 1 ? 2 : 0)} fps` : null,
    duration ? `${duration.toFixed(1)} s` : null,
    info?.codec ? info.codec.toUpperCase() : null,
  ].filter(Boolean);
  // What this clip is now, and what each smoothing would make of the file it came from.
  const smoothed = slot.original ? smoothFactor(slot.path) : null;
  const baseFps = info?.fps ? info.fps / (smoothed ?? 1) : null;
  const baseMb = info?.size ? info.size / 1e6 / (smoothed ?? 1) : null;
  const smoothTitle = (n: number) =>
    [
      `For clips played slowed down: bakes in-between frames into a new clip beside this one${baseFps ? `, ${(baseFps * n).toFixed(0)} fps` : ''}, same length, so speed and trim still mean the same.`,
      baseFps && speed > 0 ? `${(baseFps * n * speed).toFixed(1)} fps at this speed.` : null,
      baseMb ? `About ${(baseMb * n >= 1000 ? `${((baseMb * n) / 1000).toFixed(1)} GB` : `${(baseMb * n).toFixed(0)} MB`)} on disk; the original stays.` : null,
    ]
      .filter(Boolean)
      .join(' ');
  // A render made for this very target keeps its render frame; the rest fill.
  // A render made for the target its row lights plays at the engine's defaults.
  const defaults: ClipSettings = info?.region && info.region === targetOfSelect(rowRef(row)?.select) ? {} : DROP_DEFAULTS;

  return (
    <Popover anchor={anchor} onClose={onClose} width={340} cover={docked ? dock : undefined}>
      <div className={'flex flex-col gap-2 overflow-y-auto ' + (docked ? 'flex-1' : 'max-h-[80vh]')}>
        <div className="flex items-center gap-3 px-0.5 pb-1.5 border-b border-line">
          <div className="flex-1 min-w-0">
            <div className="text-[12px] text-fg truncate" title={slot.path}>
              {name}
            </div>
            <div className="num text-[10px] text-fg3 truncate">{meta.join(' · ') || 'not converted yet'}</div>
          </div>
          <Btn size="xs" title="Every setting below back to how this clip arrived" onClick={() => updateClipSettings(slot.path, { ...defaults }, true)}>
            Reset
          </Btn>
        </div>
        {player && <ClipTransport layerId={player} leg={leg} clip={slot.path} />}

        <div className="flex flex-col gap-3">
            <Section title="Picture">
              <Row label="Fill" title="How the clip is resized into its frame">
                <Seg<NonNullable<ClipSettings['fit']>>
                  size="xs"
                  className="flex-wrap"
                  value={s.fit ?? 'contain'}
                  onChange={(fit) => set({ fit })}
                  options={[
                    { id: 'auto', label: 'Auto', title: `The show's way, now ${showFill.label} (${showFill.title}). Pick another for every clip in show setup.` },
                    ...CLIP_FILLS.flatMap((f) => (f.id === 'rotate_cw' || f.id === 'rotate_ccw' ? [] : [{ ...f, id: f.id }])),
                    { id: 'original', label: '1:1', title: 'Unscaled: one clip pixel per canvas pixel' },
                  ]}
                />
              </Row>
              <Row label="Frame" title="The rectangle the clip is resized into">
                <Seg
                  size="xs"
                  value={s.placement ?? 'region'}
                  onChange={(placement) => set({ placement })}
                  options={[
                    { id: 'bounds', label: 'Rectangle', title: 'The tight rectangle around this region or group' },
                    {
                      id: 'region',
                      label: 'Render',
                      title: 'The padded frame clips are rendered for. Pick this for a render made for this surface: it lines up with the wall.',
                    },
                    { id: 'canvas', label: 'Canvas', title: 'The whole canvas, cut by the mask' },
                  ]}
                />
              </Row>
              <Row label="Rotate" title={s.rotate == null && s.fit === 'auto' && showTurns ? `Not set: the show (${showFill.label}) turns a clip whose orientation is the opposite of its frame's` : undefined}>
                <Seg<string>
                  size="xs"
                  value={s.rotate != null ? String(s.rotate) : s.fit === 'auto' && showTurns ? '' : '0'}
                  onChange={(v) => set({ rotate: Number(v) as 0 | 90 | -90 })}
                  options={[
                    { id: '0', label: '0°' },
                    { id: '90', label: '90°', title: 'A quarter turn clockwise, then the fill' },
                    { id: '-90', label: '−90°', title: 'A quarter turn counter-clockwise, then the fill' },
                  ]}
                />
                <Btn size="xs" active={!!s.flip_h} title="Mirror left ↔ right" onClick={() => set({ flip_h: !s.flip_h })}>
                  Flip ↔
                </Btn>
                <Btn size="xs" active={!!s.flip_v} title="Mirror top ↔ bottom" onClick={() => set({ flip_v: !s.flip_v })}>
                  Flip ↕
                </Btn>
              </Row>
              <div className={mirrors ? 'grid grid-cols-2 gap-1.5' : 'contents'}>
                <Fader label="Zoom" value={s.zoom ?? 1} min={0.25} max={4} step={0.01} defaultValue={1} size="sm" format={(v) => `${v.toFixed(2)}×`} onChange={(zoom) => set({ zoom })} />
                {mirrors && (
                  <Fader
                    label="Blend"
                    title="Instead of a hard mirror edge, the two copies overlap by this much of the clip's width and fade into each other (zooming in a little so nothing goes dark)"
                    value={s.mirror_blend ?? 0}
                    min={0}
                    max={0.4}
                    step={0.01}
                    defaultValue={0}
                    size="sm"
                    format={(v) => `${Math.round(v * 100)}%`}
                    onChange={(mirror_blend) => set({ mirror_blend })}
                  />
                )}
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                <Fader label="Pan X" value={s.pan?.[0] ?? 0} min={-1} max={1} step={0.01} defaultValue={0} size="sm" bipolar onChange={(x) => set({ pan: [x, s.pan?.[1] ?? 0] })} />
                <Fader label="Pan Y" value={s.pan?.[1] ?? 0} min={-1} max={1} step={0.01} defaultValue={0} size="sm" bipolar onChange={(y) => set({ pan: [s.pan?.[0] ?? 0, y] })} />
              </div>
            </Section>
          <Section title="Playback">
            {s.beats ? (
              <Row label="Length" title="How many beats one pass of the clip lasts. TAP sets the tempo and the beat; the clip follows both.">
                <Btn size="xs" title="Half as many beats: twice as fast" onClick={() => set({ beats: s.beats! / 2 })}>
                  ½
                </Btn>
                <input
                  key={s.beats}
                  defaultValue={s.beats}
                  aria-label="Beats in one pass"
                  className="num w-12 h-[22px] text-center bg-panel2 border border-line2 rounded text-[11px] text-fg outline-none"
                  onKeyDown={(e) => {
                    e.stopPropagation();
                    if (e.key === 'Enter') e.currentTarget.blur();
                  }}
                  onBlur={(e) => {
                    const v = parseFloat(e.target.value);
                    if (v > 0) set({ beats: v });
                    else e.target.value = String(s.beats);
                  }}
                />
                <Btn size="xs" title="Twice as many beats: half as fast" onClick={() => set({ beats: s.beats! * 2 })}>
                  2×
                </Btn>
                <span className="text-[10px] text-fg3">beats</span>
              </Row>
            ) : (
            <Fader
              label="Speed"
              value={speedToPos(speed)}
              min={0}
              max={1}
              step={0.001}
              defaultValue={speedToPos(1)}
              size="sm"
              format={(p) => `${posToSpeed(p).toFixed(2)}×`}
              snap={fps ? (p) => speedToPos(snapSpeed(posToSpeed(p), fps, hz, DETENT)) : undefined}
              onChange={(p) => set({ rate: signed(fps ? exactSpeed(posToSpeed(p), fps, hz) : posToSpeed(p)) })}
            />
            )}
            <div className="num text-[10px] text-fg3 px-0.5 truncate">
              {speedReadout(speed, fps)}
              {fit && speed > 0 && !s.beats && (
                <span className={CADENCE[fit].tone} title={CADENCE[fit].title(hz)}>
                  {` · ${CADENCE[fit].label}`}
                </span>
              )}
              {cycle != null ? ` · one loop ${cycle.toFixed(2)} s` : ''}
            </div>
            <Row label="Direction">
              <Seg
                size="xs"
                value={dir}
                onChange={(d) => set({ rate: d === 'rev' ? -Math.abs(rate) : Math.abs(rate) })}
                options={[
                  { id: 'fwd', label: '▶ Forward' },
                  { id: 'rev', label: '◀ Reverse' },
                ]}
              />
              <Btn
                size="xs"
                active={!!s.beats}
                disabled={pass == null && !s.beats}
                title="Follow the tapped tempo and stay on the beat, instead of playing at a set speed. Starts from the length the clip has at 120 BPM, the tempo beat clips are made at."
                onClick={() => set(s.beats ? { beats: undefined } : { beats: Math.max(1, Math.round(pass! * 2)), rate: rate || 1 })}
              >
                ♩ Beat sync
              </Btn>
            </Row>
            <Row label="Loop">
              <Seg<'loop' | 'bounce' | 'seamless'>
                size="xs"
                value={loop}
                onChange={(l) => void setLoop(slot, { loop: l })}
                options={[
                  { id: 'loop', label: 'Loop', title: 'Jump back to the start at the end', disabled: !!baking },
                  { id: 'bounce', label: 'Bounce', title: 'Play back and forth, with no seam', disabled: !!baking },
                  {
                    id: 'seamless',
                    label: 'Seamless',
                    title:
                      'For a clip that doesn’t loop: its end cross-fades into its start, so the loop has no jump. ' +
                      'Live, in the engine (no copy is made): the loop gets the fade shorter, and works with a trim.',
                    disabled: !!baking,
                  },
                ]}
              />
            </Row>
            {loop === 'seamless' && (
              <Fader
                label="Fade"
                title="How long the end cross-fades into the start, in seconds of clip; finer at the short end. The engine plays at most half the trimmed clip. 0 = a plain loop. Double-click: 2 s."
                value={seam}
                min={0}
                max={SEAM_MAX}
                step={0.01}
                curve={SEAM_CURVE}
                defaultValue={SEAM_DEFAULT}
                size="sm"
                format={(v) => (v > seamMax ? `${v.toFixed(1)} s → ${seamMax.toFixed(1)}` : `${v < 10 ? v.toFixed(2) : v.toFixed(1)} s`)}
                onChange={(v) => void setLoop(slot, { loop: 'seamless', seam: v })}
              />
            )}
            <RangeFader
              label="Trim"
              from={tIn}
              to={tOut}
              min={0}
              max={1}
              title="In and out points. Drag an end, or the middle to slide both. Double-click: the whole clip."
              onReset={() => set({ in: 0, out: 1 })}
              onChange={(a, b) => {
                const lo = Math.max(0, Math.min(a, b));
                const hi = Math.min(1, Math.max(a, b));
                if (hi - lo >= MIN_TRIM) set({ in: lo, out: hi });
              }}
            />
            {duration != null && (tIn > 0 || tOut < 1) && (
              <div className="num text-[10px] text-fg3 px-0.5">
                {clock(duration * tIn)} → {clock(duration * tOut)}
              </div>
            )}
            <Row label="Trigger">
              <Seg
                size="xs"
                value={s.restart !== false ? 'restart' : 'free'}
                onChange={(v) => set({ restart: v === 'restart' })}
                options={[
                  { id: 'restart', label: 'Restart', title: 'Start from the in point every time it is triggered' },
                  { id: 'free', label: 'Free-run', title: 'Join the running clock, so a clip shows the same frame whenever it is triggered' },
                ]}
              />
            </Row>
            {canSmooth && (
              <Row label="Smooth" title="For a clip played slowed down: bakes in-between frames into a new clip, so slow motion stays fluid">
                <Chip on={smoothed == null} disabled={!!baking} title="Without in-between frames" onClick={() => void unsmoothClip(slot)}>
                  Off
                </Chip>
                {SMOOTH_FACTORS.map((n) => (
                  <Chip
                    key={n}
                    on={smoothed === n}
                    disabled={!!baking}
                    title={smoothTitle(n)}
                    onClick={() => void smoothClip(slot, n)}
                    // The factor being baked right now pulses.
                    className={baking === `smooth ${n}×` ? 'border-deck text-fg animate-pulse' : undefined}
                  >
                    {n}×
                  </Chip>
                ))}
                {baking != null && <span className="text-[10px] text-fg3">working…</span>}
              </Row>
            )}
          </Section>
          <Section title="Auto-play">
            <TileAutoPlay slot={slot} />
          </Section>
        </div>

        <div className="pt-1.5 border-t border-line flex items-center gap-1 flex-wrap">
          <MoreLikeThisHere id={info?.render_id ?? slot.id} row={row} />
          <Btn size="xs" title={THUMB_TITLE} onClick={() => void retakeTileThumbnail(slot, row)}>
            {THUMB_LABEL}
          </Btn>
          {slot.thumb && (
            <Btn size="xs" title={RESET_THUMB_TITLE} onClick={() => void setSlotThumb(slot.path, null)}>
              ↺
            </Btn>
          )}
          <span className="w-px h-3 bg-line mx-1" />
          <Btn size="xs" onClick={() => copyPaths([slot.path])}>
            Copy path
          </Btn>
          <Btn size="xs" title={AGENT_REF_TITLE} onClick={() => void copySlotRef(slot, row, activeDeck(useDecks.getState().doc)?.name ?? null)}>
            {AGENT_REF_LABEL}
          </Btn>
          <Btn
            size="xs"
            onClick={() => openInOs(slot.path, true).catch((e) => useStore.getState().toast(`${e}`, 'bad'))}
          >
            Show file
          </Btn>
          <Btn
            size="xs"
            className="ml-auto"
            title="Take it off this deck (⌘⌫); the file stays on disk"
            onClick={() => {
              onClose();
              removeSlot(slot.path);
            }}
          >
            Remove
          </Btn>
          <Btn
            size="xs"
            tone="danger"
            title={`Delete the file itself (the .mov, optionally its .mp4) to the ${TRASH_MINUTES}-min trash`}
            onClick={() => {
              onClose();
              onDeleteFromDisk();
            }}
          >
            Delete from disk…
          </Btn>
        </div>
        {row === UNASSIGNED && <div className="text-[10px] text-fg4">Drag it onto a layer’s row to play it.</div>}
      </div>
    </Popover>
  );
}
