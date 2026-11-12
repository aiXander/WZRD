"use client";

import { useEffect } from "react";
import { clock } from "@/lib/format";
import { useT } from "./Strings";

/** The one loud moment on the page: your piece is on the wall, so the phone turns into a lamp. */
export function LookUp({
  title,
  endsIn,
  onDismiss,
}: {
  title: string;
  endsIn: number | null;
  onDismiss: () => void;
}) {
  const t = useT();
  useEffect(() => {
    navigator.vibrate?.([120, 80, 240]);
  }, []);

  return (
    <div
      role="alert"
      className="look-up text-void fixed inset-0 z-50 flex flex-col overflow-hidden px-5 pt-[max(1.25rem,env(safe-area-inset-top))] pb-[max(1.25rem,env(safe-area-inset-bottom))]"
    >
      <p className="hud flex items-center gap-2 text-[0.6875rem] font-bold">
        <span className="bg-void blink h-2 w-2" />
        {t.onAirYours}
      </p>
      {/* Chevrons climbing toward the wall, then the words; UP is the biggest thing the phone can show. */}
      <svg aria-hidden viewBox="0 0 40 52" className="look-up-chevrons mt-[7dvh] h-14 w-11" fill="none" stroke="currentColor" strokeWidth="5" strokeLinecap="square">
        <path d="M6 20 20 6l14 14" />
        <path d="M6 34 20 20l14 14" />
        <path d="M6 48 20 34l14 14" />
      </svg>
      <h1 className="look-up-words font-display mt-5 flex flex-col items-start">
        <span className="text-[23vw] leading-[1.05]">{t.look}</span>
        <span className="text-[46vw] leading-[0.95]">{t.up}</span>
      </h1>
      <div className="mt-auto pt-6">
        <p className="line-clamp-3 text-[1.75rem] leading-[1.1] font-bold tracking-[-0.01em]">{title || t.yourPiece}</p>
        <div className="mt-1.5 flex items-baseline justify-between gap-3">
          <p className="text-lg font-medium">{t.isOnWall}</p>
          {endsIn !== null && <p className="font-display text-[1.75rem] leading-none tabular-nums">{clock(endsIn)}</p>}
        </div>
        <button type="button" onClick={onDismiss} className="hud border-void active:bg-void active:text-magenta mt-5 min-h-13 w-full border-2 px-2 font-bold">
          {t.seeQueue}
        </button>
      </div>
    </div>
  );
}
