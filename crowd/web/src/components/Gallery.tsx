"use client";

import type { StateIdea } from "@/lib/contract";
import { useT } from "./Strings";

/** The closed page: the night's stills. Tapping one shows what the person sent. */
export function Gallery({ ideas, mine, onOpen }: { ideas: StateIdea[]; mine: Set<string>; onOpen: (id: string) => void }) {
  const t = useT();
  const pieces = ideas.filter((i) => (i.stills?.length ?? 0) > 0);
  if (pieces.length === 0) {
    return <p className="text-dim px-4 py-6 text-lg">{t.noStills}</p>;
  }
  return (
    <ul className="grid gap-8 px-4 pb-10">
      {pieces.map((idea) => (
        <li key={idea.id}>
          <button type="button" onClick={() => onOpen(idea.id)} className="block w-full text-left">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={idea.stills![0]} alt={idea.title ?? t.pieceTonight} loading="lazy" className="border-edge w-full border" />
            <span className={`mt-3 block text-xl leading-tight font-bold ${mine.has(idea.id) ? "text-magenta-soft" : ""}`}>
              {idea.title ?? idea.preview}
            </span>
            <span className="text-dim mt-0.5 block text-base">
              {mine.has(idea.id) && <span className="hud text-magenta mr-2 text-[0.6875rem]">{t.yours}</span>}
              {idea.nickname}
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}
