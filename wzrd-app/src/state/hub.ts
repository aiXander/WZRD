// Hub lamp + job feed state (studio plan A1). Its own small store, so the
// engine store stays per-project: the hub outlives every project switch.
//
// Status: pushed by the shell as `hub:status` (src-tauri/src/hub.rs — its
// monitor re-checks `/api/hello` every 3 s); the browser seat gets no Tauri
// events, so it polls `hub_status` instead.
//
// Jobs: one long-poll loop on `/api/jobs` (returns when the job set
// changes, else after 20 s), run only while something holds `useJobsFeed`
// — the Studio room and the jobs pill. Running jobs refresh their elapsed /
// ETA every poll, which `useJobsFeed` shortens to 2 s while any job runs.

import { useEffect } from 'react';
import { create } from 'zustand';
import { isActiveJob } from '../api/jobStatus';
import { IN_TAURI } from '../api/transport';
import { useStore } from './store';
import {
  getSelection,
  hubEnsure,
  hubRestart,
  hubStatus,
  jobsFeed,
  onHubStatus,
  putSelection,
  type HubStatus,
  type Job,
  type Spend,
} from '../api/hub';

type HubState = {
  status: HubStatus | null;
  jobs: Job[];
  spend: Spend | null;
  jobsVersion: number | null;
  /** Wall clock of the hub at the last feed (elapsed is relative to it). */
  jobsAt: number;
  setStatus: (s: HubStatus) => void;
  setFeed: (version: number, jobs: Job[], spend: Spend) => void;
};

export const useHub = create<HubState>((set) => ({
  status: null,
  jobs: [],
  spend: null,
  jobsVersion: null,
  jobsAt: 0,
  // A hub that went away took its jobs with it: drop them, so no tile or
  // queue card keeps "rendering" while it's down (the feed refills on up).
  setStatus: (status) =>
    set((s) =>
      s.status?.state === 'up' && (status.state === 'down' || status.state === 'foreign')
        ? { status, jobs: [], jobsVersion: null }
        : { status }
    ),
  setFeed: (jobsVersion, jobs, spend) => set({ jobsVersion, jobs, spend, jobsAt: Date.now() }),
}));

export const hubUp = () => useHub.getState().status?.state === 'up';

/** The open show's folder name — what agent tools act on (`selection.project`). */
export function showName(): string | null {
  const dir = useStore.getState().project?.dir;
  return dir ? dir.replace(/\/+$/, '').split('/').pop() ?? null : null;
}

/** App-level: keep the lamp current for the app's life, and tell the hub
 *  which show is open (L5 `selection.project`): the one show agent tools see.
 *  Written on every show switch and every time the hub comes (back) up, then
 *  re-asserted at the hub monitor's pace whenever it differs: a write that
 *  failed would otherwise leave agents on the old show. */
export function useHubWire() {
  const up = useHub((s) => s.status?.state === 'up');
  const dir = useStore((s) => s.project?.dir);
  useEffect(() => {
    if (!up || !dir) return;
    const assertShow = () =>
      getSelection()
        .then((s) => {
          const project = showName(); // now, not before the await: a switch may have landed
          return project && s.project !== project ? putSelection({ project }) : undefined;
        })
        .catch((e) => console.warn('selection.project:', e));
    assertShow();
    const timer = setInterval(assertShow, 3000);
    return () => clearInterval(timer);
  }, [up, dir]);

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let timer: ReturnType<typeof setInterval> | undefined;
    const refresh = () =>
      hubStatus()
        .then((s) => useHub.getState().setStatus(s))
        .catch(() => {});
    refresh();
    if (IN_TAURI) {
      onHubStatus((s) => useHub.getState().setStatus(s)).then((u) => (unlisten = u));
    } else {
      timer = setInterval(refresh, 3000);
    }
    return () => {
      unlisten?.();
      if (timer) clearInterval(timer);
    };
  }, []);
}

/** Start the hub if it isn't up (`hubEnsure`) or restart it; the lamp reads "starting" meanwhile. */
async function bootHub(boot: () => Promise<HubStatus>) {
  const { setStatus, status } = useHub.getState();
  setStatus({ ...(status ?? emptyStatus()), state: 'starting', error: null });
  try {
    setStatus(await boot());
  } catch (e) {
    setStatus({ ...emptyStatus(), state: 'down', error: String(e) });
  }
}

export const ensureHub = () => bootHub(hubEnsure);
export const restartHub = () => bootHub(hubRestart);

function emptyStatus(): HubStatus {
  return { state: 'down', pid: null, version: null, media_root: '', error: null };
}

// ---------- the job feed (refcounted long-poll) ----------

let holders = 0;
let loopRunning = false;
let kick: (() => void) | null = null;

async function feedLoop() {
  if (loopRunning) return;
  loopRunning = true;
  try {
    while (holders > 0) {
      if (!hubUp()) {
        await sleep(2000);
        continue;
      }
      const st = useHub.getState();
      const running = st.jobs.some(isActiveJob);
      try {
        // While something runs or waits, poll briefly so elapsed / ETA tick.
        const feed = await jobsFeed(st.jobsVersion ?? undefined, running ? 2 : 20);
        useHub.getState().setFeed(feed.version, feed.jobs, feed.spend);
      } catch {
        await sleep(2000);
      }
    }
  } finally {
    loopRunning = false;
  }
}

function sleep(ms: number) {
  return new Promise<void>((r) => {
    const t = setTimeout(r, ms);
    kick = () => {
      clearTimeout(t);
      r();
    };
  });
}

/** Refresh the job feed now (after starting / cancelling a job). */
export function refreshJobs() {
  useHub.setState({ jobsVersion: null });
  kick?.();
  if (holders > 0) feedLoop();
}

/** Hold the job feed while mounted. */
export function useJobsFeed(active = true) {
  useEffect(() => {
    if (!active) return;
    holders += 1;
    feedLoop();
    return () => {
      holders -= 1;
    };
  }, [active]);
}
