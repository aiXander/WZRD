"use client";

import type { StateIdea } from "@/lib/contract";

/** The closed page: the night's stills. Tapping one shows what the person sent. */
export function Gallery({ ideas, mine, onOpen }: { ideas: StateIdea[]; mine: Set<string>; onOpen: (id: string) => void }) {
  const pieces = ideas.filter((i) => (i.stills?.length ?? 0) > 0);
  if (pieces.length === 0) {
    return <p className="text-haze px-4 py-6 text-lg">No stills were kept from this night.</p>;
  }
  return (
    <ul className="grid gap-6 px-4 pb-10">
      {pieces.map((idea) => (
        <li key={idea.id}>
          <button type="button" onClick={() => onOpen(idea.id)} className="block w-full text-left">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={idea.stills![0]} alt={idea.title ?? "A piece from tonight"} loading="lazy" className="w-full rounded-sm" />
            <span className={`font-display mt-2 block text-2xl leading-tight ${mine.has(idea.id) ? "text-beam" : ""}`}>
              {idea.title ?? idea.preview}
            </span>
            <span className="text-haze block text-base">{mine.has(idea.id) ? `Yours, as ${idea.nickname}` : idea.nickname}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}
