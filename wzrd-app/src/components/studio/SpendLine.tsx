// The "≈ $x · today $y of $cap" line under every render button (Studio's
// Render panel, the setup wizard's Segmentation step), the over-cap test that
// decides whether Go turns into "Past the cap — render anyway", and the hook
// both buttons run on: the debounced estimate, the cap gate and the start.

import { useEffect, useState } from 'react';
import { estimateRender, startRender, type Estimate, type RenderTool } from '../../api/hub';
import { refreshJobs } from '../../state/hub';
import { useStore } from '../../state/store';

const wouldExceedCap = (est: Estimate | null) =>
  !!est && est.spend.today_usd + est.spend.running_usd + est.usd > est.spend.cap_usd;

export function SpendLine({ missing, estErr, est }: { missing?: string | null; estErr?: string | null; est: Estimate | null }) {
  if (missing) return <span className="text-fg3">{missing}</span>;
  if (estErr) return <span className="text-bad">{estErr}</span>;
  if (!est) return <span className="text-fg3">estimating…</span>;
  return (
    <span className={wouldExceedCap(est) ? 'text-bad' : est.spend.warn ? 'text-amber' : 'text-fg2'}>
      ≈ ${est.usd.toFixed(2)} · today ${est.spend.today_usd.toFixed(2)} of ${est.spend.cap_usd.toFixed(0)}
    </span>
  );
}

type Started = Awaited<ReturnType<typeof startRender>>;

/** A paid render button's logic. The estimate follows `args` (debounced 350 ms;
 *  an answer for older args is dropped). `submit` starts the jobs, or first
 *  flips `overCap` when they'd take today past the cap; `confirm` then starts
 *  them with `allow_over_cap`. `args` null (or `enabled` false) = nothing to
 *  estimate. `started` says what the toast reports. */
export function useCappedRender(
  tool: RenderTool,
  args: Record<string, unknown> | null,
  count: number,
  { project, enabled = true, started }: { project: string | null; enabled?: boolean; started: (r: Started) => string }
) {
  const [est, setEst] = useState<Estimate | null>(null);
  const [estErr, setEstErr] = useState<string | null>(null);
  const [overCap, setOverCap] = useState(false);
  const [busy, setBusy] = useState(false);

  const key = JSON.stringify([tool, args, count, enabled]);
  useEffect(() => {
    setEst(null);
    setEstErr(null);
    setOverCap(false);
    if (!enabled || !args) return;
    let live = true;
    const t = setTimeout(() => {
      estimateRender(tool, args, count)
        .then((e) => live && setEst(e))
        .catch((e) => live && setEstErr(String(e)));
    }, 350);
    return () => {
      live = false;
      clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const go = async (allowOverCap: boolean) => {
    if (!args) return;
    setBusy(true);
    try {
      const r = await startRender(tool, allowOverCap ? { ...args, allow_over_cap: true } : args, count, project);
      useStore.getState().toast(started(r), 'ok');
      setOverCap(false);
      refreshJobs();
    } catch (e) {
      useStore.getState().toast(`Render refused: ${e}`, 'bad');
    } finally {
      setBusy(false);
    }
  };

  return {
    est,
    estErr,
    busy,
    overCap,
    submit: () => (wouldExceedCap(est) ? setOverCap(true) : void go(false)),
    confirm: () => void go(true),
  };
}
