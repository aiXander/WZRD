// Show setup's Depth step: the depth model's map of the locked crop → the show's depth
// map and its relief map, dialled by eye. The model starts when a crop is locked in
// (Surface), so it is usually done by the time this step opens; the step waits for it
// otherwise, and can start it for a show that never had one. It is the last step:
// Regions' Build & open lands here with the show open, so a lock-in shows on the wall.
//
// The pictures come from the hub (`/api/surface/depth/preview`, tens of ms): it runs
// the same code that writes the maps (`wzrd/depth_tune.py`) on a small copy, so what
// is dialled here is what the lock-in writes. Nothing on disk changes until then
// (`tune_depth`); the model's own map never does, so re-tuning is always free.
//
// Four dials: the range (near / far, one double-ended slider over the histogram of
// how far things sit from the wall's plane), Flatten, Relief size, Smooth.

import { useEffect, useRef, useState } from 'react';
import { depthPreview, startDepthMap, tuneDepth, type DepthDials, type DepthPreview, type ProjectInfo } from '../../api/project';
import { refreshJobs } from '../../state/hub';
import { refreshProjectInfo } from '../../state/projectAssets';
import { closeSetup, setDepthDraft, useSetup } from '../../state/setup';
import { useStore } from '../../state/store';
import { Btn, Seg } from '../../ui/primitives';
import { trackPointer } from '../../ui/trackPointer';
import { Note, Slider, Spinner, StepBody, StepCommit } from './common';

type Ready = Extract<DepthPreview, { ready: true }>;
type ReliefView = 'light' | 'signed';

const sameDials = (a: DepthDials, b: DepthDials) =>
  (['near', 'far', 'flatten', 'detail', 'smooth'] as const).every((k) => (a[k] ?? null) === (b[k] ?? null));

/** Start the crop's depth map in the background (the show's `depth` + `relief` assets
 *  once it lands). True when it runs. A new crop's map starts from the saved dials. */
export async function startDepth(project: string, crop: string): Promise<boolean> {
  const toast = useStore.getState().toast;
  setDepthDraft(project, null);
  try {
    const r = await startDepthMap(project, crop);
    if (r.unavailable) {
      toast(`No depth map: ${r.unavailable}`, 'info');
      return false;
    }
    refreshJobs();
    return true;
  } catch (e) {
    toast(`Depth map not started: ${e}`, 'warn');
    return false;
  }
}

export function DepthStep({ info }: { info: ProjectInfo }) {
  const project = info.project;
  const draft = useSetup((s) => s.depthDraft[project]) ?? null;
  const [view, setView] = useState<Ready | null>(null);
  const [waiting, setWaiting] = useState<{ job: string | null } | null>(null);
  const [relief, setRelief] = useState<ReliefView>('light');
  const [err, setErr] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [starting, setStarting] = useState(false);
  const crop = info.assets.surface_lit?.exists ? info.assets.surface_lit.path : null;
  const canvas = info.canvas ?? [1920, 1080];

  // One preview in flight; the newest ask replaces any that is queued behind it.
  const want = useRef<{ dials: DepthDials | null; relief: ReliefView } | null>(null);
  const busy = useRef(false);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => void (alive.current = false);
  }, []);

  const pump = async () => {
    if (busy.current) return;
    busy.current = true;
    try {
      while (want.current && alive.current) {
        const ask = want.current;
        want.current = null;
        const r = await depthPreview(project, ask.dials, ask.relief);
        if (!alive.current) return;
        setErr(null);
        if (r.ready) {
          setWaiting(null);
          setView(r);
        } else {
          setView(null);
          setWaiting({ job: r.job });
        }
      }
    } catch (e) {
      if (alive.current) setErr(String(e));
    } finally {
      busy.current = false;
    }
  };
  const ask = (d: DepthDials | null, rv: ReliefView = relief) => {
    want.current = { dials: d, relief: rv };
    void pump();
  };

  useEffect(() => ask(draft), [project]);
  // Until the depth job lands: look again every 1.5 s.
  useEffect(() => {
    if (!waiting?.job) return;
    const t = setInterval(() => ask(draft), 1500);
    return () => clearInterval(t);
  }, [waiting?.job, draft]);

  const dials = view ? draft ?? view.dials : null;
  const set = (patch: Partial<DepthDials>) => {
    if (!dials) return;
    const next = { ...dials, ...patch };
    setDepthDraft(project, next);
    ask(next);
  };

  const compute = async () => {
    if (!crop || starting) return;
    setStarting(true);
    try {
      if (await startDepth(project, crop)) ask(null);
    } finally {
      setStarting(false);
    }
  };

  const changed = !!view && !!dials && (!sameDials(dials, view.saved) || !view.tuned);
  const lockIn = async () => {
    if (!changed || !dials) return closeSetup();
    setSaving(true);
    try {
      await tuneDepth(project, dials);
      setDepthDraft(project, null);
      void refreshProjectInfo(project);
      closeSetup();
    } catch (e) {
      setErr(String(e));
    } finally {
      setSaving(false);
    }
  };

  const aspect = `${canvas[0]} / ${canvas[1]}`;
  const cuts = view && (view.near_cut > 0 || view.far_cut > 0) && (
    <>
      {view.near_cut > 0 && <span className="text-amber">{(view.near_cut * 100).toFixed(1)} % foreground, flattened</span>}
      {view.near_cut > 0 && view.far_cut > 0 && ' · '}
      {view.far_cut > 0 && <span className="text-design">{(view.far_cut * 100).toFixed(1)} % background, no surface</span>}
    </>
  );

  const commit = (
    <StepCommit
      label={view ? (changed ? 'Lock in this depth' : 'Done') : waiting?.job ? 'Close, tune later' : 'Close without depth'}
      locks={view ? cuts || (changed ? 'the depth and relief maps as shown' : 'the saved depth and relief maps') : null}
      warn={
        view
          ? null
          : waiting?.job
          ? 'The depth map keeps computing and is made with the saved dials'
          : "Effects that read the wall's depth (Parallax, the walker) fall back or refuse"
      }
      busy={saving}
      busyLabel="Writing the maps…"
      onCommit={lockIn}
    />
  );

  if (!view || !dials) {
    return (
      <StepBody
        main={
          <>
            {commit}
            {err && <Note tone="bad">{err}</Note>}
            {!waiting ? (
              !err && (
                <div className="flex items-center gap-2 text-[12px] text-fg2">
                  <Spinner /> Loading…
                </div>
              )
            ) : waiting.job ? (
              <div className="flex items-center gap-2 text-[12px] text-fg2">
                <Spinner /> The depth model is reading the crop (about 10 s; a few minutes the first time on this machine)…
              </div>
            ) : (
              <div className="flex flex-col gap-3 max-w-[560px]">
                <Note tone="warn">
                  {crop ? 'This show has no depth map yet.' : 'Lock in a crop in the Surface step first: the depth map is made from it.'}
                </Note>
                {crop && (
                  <div>
                    <Btn tone="deck" active disabled={starting} onClick={compute} title="Runs the depth model on the locked crop: local and free, about 10 s">
                      {starting ? (
                        <>
                          <Spinner /> Starting…
                        </>
                      ) : (
                        'Compute the depth map'
                      )}
                    </Btn>
                  </div>
                )}
              </div>
            )}
          </>
        }
        side={<span className="text-[11px] text-fg3">The dials appear once there's a depth map.</span>}
      />
    );
  }

  return (
    <StepBody
      main={
        <>
          {commit}
          {err && <Note tone="bad">{err}</Note>}
          <div className="grid grid-cols-2 gap-3">
            <Pane src={view.depth} aspect={aspect} label="Depth" title="Near = bright. Amber: foreground cut by the range, flattened into the wall. Blue: background cut, no surface. Black: sky and voids." />
            <Pane
              src={view.relief}
              aspect={aspect}
              label="Relief"
              title={relief === 'light' ? 'The fine relief lit from the upper left, like a plaster cast' : 'Orange = proud of the wall, blue = recessed, black = flat'}
              right={
                <Seg<ReliefView>
                  size="xs"
                  value={relief}
                  onChange={(v) => {
                    setRelief(v);
                    ask(dials, v);
                  }}
                  options={[
                    { id: 'light', label: 'Lit', title: 'Lit from the upper left, like a plaster cast' },
                    { id: 'signed', label: 'In / out', title: 'Orange = proud of the wall, blue = recessed' },
                  ]}
                />
              }
            />
          </div>
          <RangeDial view={view} near={dials.near} far={dials.far} onChange={set} />
        </>
      }
      side={
        <>
          <Slider
            label="Flatten"
            value={dials.flatten}
            min={view.limits.flatten[0]}
            max={view.limits.flatten[1]}
            step={0.01}
            def={view.defaults.flatten}
            pct
            hint="How much of the wall's overall tilt is taken out of the depth map. 100 % = depth measured from the wall itself: whole volumes (a bay proud, a wing back). 0 % = true distance, tilt included. Double-click resets."
            onChange={(v) => set({ flatten: v })}
          />
          <Slider
            label="Relief size"
            value={dials.detail}
            min={view.limits.detail[0]}
            max={view.limits.detail[1]}
            step={0.0025}
            def={view.defaults.detail}
            format={(v) => `${(v * 100).toFixed(1)} % of height`}
            hint="Shapes smaller than this count as relief (cornices, sills, lettering); larger ones stay in the depth map only. Small = fine ornament, large = whole window bays. Double-click resets."
            onChange={(v) => set({ detail: v })}
          />
          <Slider
            label="Smooth"
            value={dials.smooth}
            min={view.limits.smooth[0]}
            max={view.limits.smooth[1]}
            step={0.01}
            def={view.defaults.smooth}
            pct
            hint="Smooths the depth model's noise on flat wall while keeping edges. More = calmer relief, softer fine detail. Double-click resets."
            onChange={(v) => set({ smooth: v })}
          />
          <div className="flex items-center gap-2 flex-wrap">
            <Btn size="xs" disabled={sameDials(dials, view.defaults)} onClick={() => set(view.defaults)} title="All four dials back to their defaults (no range cut)">
              Defaults
            </Btn>
            {changed && view.tuned && (
              <Btn size="xs" tone="ghost" onClick={() => set(view.saved)} title="Back to the dials this show has saved">
                Back to saved
              </Btn>
            )}
          </div>
          <p className="text-[10px] text-fg3 leading-snug">
            <b className="text-fg2">Depth</b> drives Parallax, depth bands and the walker. <b className="text-fg2">Relief</b> is the fine in-and-out of the wall, for raking light and edge glows. Both follow the dials at once; nothing is written until you lock in.
          </p>
        </>
      }
    />
  );
}

function Pane({ src, aspect, label, title, right }: { src: string; aspect: string; label: string; title: string; right?: React.ReactNode }) {
  return (
    <div className="relative rounded-md overflow-hidden border border-line bg-black min-w-0" style={{ aspectRatio: aspect }} title={title}>
      <img src={src} alt={label} draggable={false} className="absolute inset-0 w-full h-full object-fill" />
      <span className="absolute left-2 top-2 text-[11px] font-semibold uppercase tracking-wider px-1.5 py-0.5 rounded bg-black/80 text-fg border border-line2">{label}</span>
      {right && <div className="absolute right-2 top-2">{right}</div>}
    </div>
  );
}

/** The range: one track over the histogram of how far the surface sits from the wall's
 *  plane (left = behind it, right = in front). The left handle is `far`, the right one
 *  `near`; a handle parked on its end cuts nothing (null). */
function RangeDial({
  view,
  near,
  far,
  onChange,
}: {
  view: Ready;
  near: number | null;
  far: number | null;
  onChange: (patch: Partial<DepthDials>) => void;
}) {
  const track = useRef<HTMLDivElement>(null);
  const [lo, hi] = view.domain;
  const span = Math.max(hi - lo, 1e-9);
  const pos = (v: number) => Math.min(1, Math.max(0, (v - lo) / span));
  const farAt = far == null ? 0 : pos(far);
  const nearAt = near == null ? 1 : pos(near);
  const wallAt = pos(0);
  const SNAP = 0.012; // this close to its end, a handle is off
  const GAP = 0.01;

  const drag = (which: 'near' | 'far') => (e: React.PointerEvent) => {
    e.preventDefault();
    const el = track.current;
    if (!el) return;
    const move = (ev: PointerEvent) => {
      const r = el.getBoundingClientRect();
      let t = Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width));
      if (which === 'far') {
        t = Math.min(t, nearAt - GAP);
        onChange({ far: t <= SNAP ? null : lo + t * span });
      } else {
        t = Math.max(t, farAt + GAP);
        onChange({ near: t >= 1 - SNAP ? null : lo + t * span });
      }
    };
    document.body.style.cursor = 'ew-resize';
    trackPointer(move, () => {});
  };

  const handle = (which: 'near' | 'far', at: number, tone: string, title: string) => (
    <div
      onPointerDown={drag(which)}
      onDoubleClick={() => onChange({ [which]: null })}
      title={title}
      className="absolute top-0 bottom-0 -ml-[7px] w-[14px] cursor-ew-resize flex justify-center touch-none"
      style={{ left: `${at * 100}%` }}
    >
      <span className={'w-[3px] h-full rounded-full ' + tone} />
    </div>
  );

  return (
    <div className="flex flex-col gap-1 min-w-0">
      <div className="flex items-baseline gap-2">
        <span className="label">Range</span>
        <span className="text-[10px] text-fg3 flex-1 truncate">
          How far behind and in front of the wall still counts. Drag the ends in: <span className="text-design">behind the left one is background (no surface)</span>,{' '}
          <span className="text-amber">in front of the right one is foreground (flattened into the wall)</span>.
        </span>
        <span className={'num text-[11px] ' + (near != null || far != null ? 'text-fg' : 'text-fg3')}>
          {far == null ? 'far open' : `far ${Math.round(farAt * 100)}`} · {near == null ? 'near open' : `near ${Math.round(nearAt * 100)}`}
        </span>
      </div>
      <div ref={track} className="relative h-12 rounded-md border border-line bg-panel2 select-none">
        <div className="absolute inset-0 flex items-end overflow-hidden rounded-md">
          {view.histogram.map((v, i) => (
            <span key={i} className="flex-1 bg-fg3/60" style={{ height: `${Math.max(v > 0 ? 4 : 0, v * 100)}%` }} />
          ))}
        </div>
        <div className="absolute top-0 bottom-0 left-0 bg-design/25 rounded-l-md" style={{ width: `${farAt * 100}%` }} />
        <div className="absolute top-0 bottom-0 right-0 bg-amber/25 rounded-r-md" style={{ width: `${(1 - nearAt) * 100}%` }} />
        <div className="absolute top-0 bottom-0 w-px bg-fg/50" style={{ left: `${wallAt * 100}%` }} title="The wall's own plane" />
        {handle('far', farAt, 'bg-design', 'Far: everything behind this is background, no surface (like sky). Double-click: no cut.')}
        {handle('near', nearAt, 'bg-amber', 'Near: everything in front of this is foreground (a tree, a car), flattened into the wall. Double-click: no cut.')}
      </div>
      <div className="flex text-[10px] text-fg4">
        <span>← behind the wall</span>
        <span className="flex-1" />
        <span>in front of the wall →</span>
      </div>
    </div>
  );
}
