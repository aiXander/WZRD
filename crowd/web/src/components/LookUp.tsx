"use client";

import { useEffect } from "react";
import { clock } from "@/lib/format";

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
  useEffect(() => {
    navigator.vibrate?.([120, 80, 240]);
  }, []);

  return (
    <div role="alert" className="look-up-lamp bg-beam text-night fixed inset-0 z-50 overflow-hidden">
      <h1 className="look-up-words font-display absolute bottom-[max(1.5rem,env(safe-area-inset-bottom))] left-3">
        LOOK
        <br />
        UP
      </h1>
      {/* Sits in the gap above "UP", which is shorter than "LOOK". */}
      <div className="absolute top-[max(1rem,env(safe-area-inset-top))] right-4 flex w-[42vw] flex-col items-start">
        <p className="font-display line-clamp-3 text-2xl leading-tight">{title || "Your piece"}</p>
        <p className="mt-1 text-base">is on the wall</p>
        {endsIn !== null && <p className="font-display mt-2 text-5xl">{clock(endsIn)}</p>}
        <button type="button" onClick={onDismiss} className="border-night mt-4 min-h-12 w-full rounded-sm border-2 px-2 text-base font-bold">
          See the queue
        </button>
      </div>
    </div>
  );
}
