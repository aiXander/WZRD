"use client";

import { useState } from "react";
import type { Region } from "@/lib/contract";

/** Name chips: the same names the agent has, so what a person writes is what it resolves (D6). */
export function RegionChips({ regions, onPick }: { regions: Region[]; onPick: (label: string) => void }) {
  if (regions.length === 0) return null;
  return (
    <div className="-mx-4 flex gap-2 overflow-x-auto px-4 py-1 [scrollbar-width:none]">
      {regions.map((r) => (
        <button
          key={r.id}
          type="button"
          // Keeps the keyboard up when the composer has focus.
          onPointerDown={(e) => e.preventDefault()}
          onClick={() => onPick(r.label)}
          className="border-line text-stone active:bg-beam active:text-night min-h-10 shrink-0 rounded-sm border px-3 text-base"
        >
          {r.label}
        </button>
      ))}
    </div>
  );
}

export function RegionMap({
  url,
  regions,
  onPick,
  defaultOpen = true,
}: {
  url: string | null;
  regions: Region[];
  onPick?: (label: string) => void;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  if (!url && regions.length === 0) return null;
  return (
    <section>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="text-haze flex min-h-11 w-full items-center justify-between px-4 text-left text-base"
      >
        <span>{open ? "The wall, with its parts named" : "Show the wall"}</span>
        <span aria-hidden className={`text-lg transition-transform ${open ? "rotate-180" : ""}`}>
          ▾
        </span>
      </button>
      {open && (
        <div className="px-4 pb-2">
          {url && (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={url} alt="The building, with each part outlined and named" className="w-full rounded-sm" />
          )}
          {onPick && (
            <>
              <p className="text-haze mt-3 mb-1 text-sm">Tap a name to put it in your idea.</p>
              <RegionChips regions={regions} onPick={onPick} />
            </>
          )}
        </div>
      )}
    </section>
  );
}
