// The hook every paid render button runs on (Studio's Render panel, the setup
// wizard's Segmentation step): the debounced estimate, the over-cap test that
// turns Go into "Past the cap — render anyway", and the start. Its line of
// text is SpendLine.tsx.

import { useEffect, useState } from 'react';
import { estimateRender, startRender, type Estimate, type RenderTool } from '../../api/hub';
import { refreshJobs } from '../../state/hub';
import { useStore } from '../../state/store';

export const wouldExceedCap = (est: Estimate | null) =>
  !!est && est.spend.today_usd + est.spend.running_usd + est.usd > est.spend.cap_usd;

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
