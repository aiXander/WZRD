"use client";

import { useEffect, useRef, useState } from "react";
import type { CrowdState } from "./contract";

const POLL_MS = 3000;
// A request on venue Wi-Fi can hang far longer than a poll: give up and ask again rather than go quiet.
const POLL_TIMEOUT_MS = 10_000;

/**
 * Polls the cached state, pausing while the page is hidden. `serverNow()` is the phone's clock
 * corrected against server_now plus the CDN's Age header, so countdowns land on time.
 */
export function useCrowdState(slug: string, initial: CrowdState) {
  const [state, setState] = useState(initial);
  const offset = useRef(0);

  useEffect(() => {
    offset.current = new Date(initial.server_now).getTime() - Date.now();
  }, [initial.server_now]);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let stopped = false;
    let inFlight = false; // one chain of polls: a tab shown again mid-request must not start a second

    async function poll() {
      if (document.hidden || inFlight) return;
      inFlight = true;
      const abort = new AbortController();
      const giveUp = setTimeout(() => abort.abort(), POLL_TIMEOUT_MS);
      try {
        // no-store only skips the browser cache: the CDN ignores it, and keeps serving every phone from one copy.
        const res = await fetch(`/api/g/${slug}/state`, { cache: "no-store", signal: abort.signal });
        if (res.ok) {
          const age = Number(res.headers.get("age") ?? 0);
          const next = (await res.json()) as CrowdState;
          offset.current = new Date(next.server_now).getTime() + age * 1000 - Date.now();
          if (!stopped) setState(next);
        }
      } catch {
        // No network, or it timed out: keep showing the last state; the stale-sync banner covers it.
      } finally {
        clearTimeout(giveUp);
        inFlight = false;
      }
      if (!stopped) timer = setTimeout(poll, POLL_MS);
    }

    function onVisibility() {
      clearTimeout(timer);
      if (!document.hidden) void poll();
    }

    timer = setTimeout(poll, POLL_MS);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      stopped = true;
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [slug]);

  return { state, serverNow: () => Date.now() + offset.current };
}

/** A re-render every second for the countdowns. */
export function useTick(): void {
  const [, setTick] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setTick((t) => t + 1), 1000);
    return () => clearInterval(id);
  }, []);
}

/** Keeps the screen awake while a ticket is active; a locked phone would stop polling and miss the moment. */
export function useWakeLock(active: boolean): void {
  useEffect(() => {
    if (!active || !("wakeLock" in navigator)) return;
    let lock: WakeLockSentinel | null = null;
    let done = false;

    async function acquire() {
      if (document.hidden || lock) return;
      try {
        const got = await navigator.wakeLock.request("screen");
        if (done) {
          void got.release();
          return;
        }
        lock = got;
        got.addEventListener("release", () => {
          lock = null;
        });
      } catch {
        // Refused (low battery, no gesture yet): the page still works.
      }
    }

    function onVisibility() {
      if (!document.hidden) void acquire();
    }

    void acquire();
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      done = true;
      document.removeEventListener("visibilitychange", onVisibility);
      void lock?.release();
    };
  }, [active]);
}
