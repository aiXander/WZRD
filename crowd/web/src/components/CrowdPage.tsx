"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { CrowdState } from "@/lib/contract";
import { longCountdown } from "@/lib/format";
import { useCrowdState, useTick, useWakeLock } from "@/lib/hooks";
import { localIdeas, localName, saveLocalIdeas, saveLocalLastSent, saveLocalName } from "@/lib/local-store";
import { Composer, type ComposerHandle } from "./Composer";
import { Gallery } from "./Gallery";
import { IdeaSheet } from "./IdeaSheet";
import { LookUp } from "./LookUp";
import { NameGate } from "./NameGate";
import { Queue, type PendingIdea } from "./Queue";
import { Wall } from "./Wall";

const STALE_AFTER_MS = 15_000;
const ACTIVE_TICKET = new Set(["submitted", "waiting", "making", "ready", "on_wall"]);

export function CrowdPage({ slug, initial }: { slug: string; initial: CrowdState }) {
  const { state, serverNow } = useCrowdState(slug, initial);
  useTick();

  const [mineIds, setMineIds] = useState<string[]>([]);
  const [pending, setPending] = useState<PendingIdea[]>([]);
  const [withdrawn, setWithdrawn] = useState<string[]>([]);
  const [openId, setOpenId] = useState<string | null>(null);
  const [dismissed, setDismissed] = useState<string[]>([]);
  const [hydrated, setHydrated] = useState(false);
  const [name, setName] = useState<string | null>(null);
  const composer = useRef<ComposerHandle>(null);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- localStorage only exists after hydration
    setMineIds(localIdeas(slug));
    setName(localName(slug));
    setHydrated(true);
  }, [slug]);

  const mine = useMemo(() => new Set(mineIds), [mineIds]);
  const hidden = useMemo(() => new Set(withdrawn), [withdrawn]);
  const stateOf = (id: string) => state.tickets[id]?.state ?? state.ideas.find((i) => i.id === id)?.state;

  const activeTicket =
    pending.some((p) => !hidden.has(p.id)) ||
    mineIds.some((id) => !hidden.has(id) && ACTIVE_TICKET.has(stateOf(id) ?? "submitted"));
  useWakeLock(activeTicket);

  // The first render must match the server's, or every countdown is a hydration mismatch.
  const now = hydrated ? serverNow() : new Date(initial.server_now).getTime();
  const { gig } = state;
  const syncAge = state.last_sync_at ? now - new Date(state.last_sync_at).getTime() : Infinity;
  const stale = (gig.state === "open" || gig.state === "paused") && syncAge > STALE_AFTER_MS;

  const lookingUp = mineIds.find(
    (id) => !hidden.has(id) && stateOf(id) === "on_wall" && !dismissed.includes(id),
  );
  const wallNow = lookingUp && state.wall.now?.id === lookingUp ? state.wall.now : null;
  const lookUpTitle =
    wallNow?.title ?? state.ideas.find((i) => i.id === lookingUp)?.title ?? "";
  const lookUpEndsIn = wallNow?.ends_at ? new Date(wallNow.ends_at).getTime() - now : null;

  function saveName(next: string) {
    saveLocalName(slug, next);
    setName(next);
  }

  function onSent(id: string, preview: string) {
    const next = [...localIdeas(slug), id];
    saveLocalIdeas(slug, next);
    setMineIds(next);
    setPending((p) => [...p, { id, preview }]);
  }

  function onWithdrawn(id: string) {
    const next = localIdeas(slug).filter((x) => x !== id);
    saveLocalIdeas(slug, next);
    setMineIds(next);
    setWithdrawn((w) => [...w, id]);
    setPending((p) => p.filter((x) => x.id !== id));
    saveLocalLastSent(slug, 0); // Withdrawing resets the cooldown (D3).
    setOpenId(null);
    window.dispatchEvent(new Event("crowd:cooldown-reset"));
  }

  const startsIn = gig.starts_at ? new Date(gig.starts_at).getTime() - now : null;

  // After the night there's nothing left to send, so the gallery needs no name.
  if (!name && gig.state !== "closed") {
    return <NameGate title={gig.title} photo={state.map_url} ready={hydrated} onEnter={saveName} />;
  }

  return (
    <div className="mx-auto flex min-h-dvh w-full max-w-xl flex-col">
      {stale && (
        <p role="status" className="bg-rose text-night px-4 py-2 text-base font-bold">
          The wall lost its connection. Your idea is safe.
        </p>
      )}

      <header className="px-4 pt-[max(1.25rem,env(safe-area-inset-top))] pb-4">
        <h1 className="font-display text-[2.5rem] leading-[1.02] [text-wrap:balance]">{gig.title}</h1>
      </header>

      {gig.state === "before" && (
        <>
          <section className="px-4 pt-4 pb-6">
            {startsIn !== null && startsIn > 0 ? (
              <>
                <p className="text-haze text-lg">The wall opens in</p>
                <p className="font-display text-beam text-7xl leading-none tabular-nums">{longCountdown(startsIn)}</p>
              </>
            ) : (
              <p className="font-display text-beam text-5xl leading-tight">Any moment now</p>
            )}
            <p className="text-haze mt-4 text-lg leading-snug">
              Then you can send it an idea: a few words, a photo, or both. An AI agent turns it into a piece, and the pieces take turns on this building.
            </p>
          </section>
          <Wall url={state.map_url} regions={state.regions} />
        </>
      )}

      {(gig.state === "open" || gig.state === "paused") && (
        <>
          <Wall
            url={state.map_url}
            regions={state.regions}
            onPick={gig.state === "open" ? (label) => composer.current?.insert(label) : undefined}
          />
          <div className="flex-1">
            <Queue
              state={state}
              mine={mine}
              pending={pending}
              hidden={hidden}
              serverNow={now}
              onOpen={setOpenId}
            />
          </div>
          {gig.state === "open" && state.last_call && (
            <p className="text-beam px-4 pb-2 text-lg leading-snug">
              Last call. The wall plays out what&apos;s made, so new ideas may not reach it tonight.
            </p>
          )}
          {gig.state === "open" && hydrated && name && (
            <Composer
              slug={slug}
              gig={gig}
              regions={state.regions}
              name={name}
              serverNow={serverNow}
              onSent={onSent}
              handleRef={composer}
            />
          )}
          {gig.state === "paused" && (
            <p className="bg-night border-line text-haze sticky bottom-0 border-t px-4 pt-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] text-lg leading-snug">
              The wall isn&apos;t taking new ideas right now. Everything in the queue still plays.
            </p>
          )}
        </>
      )}

      {gig.state === "closed" && (
        <>
          <p className="text-haze px-4 pt-1 pb-5 text-lg leading-snug">
            That was the night. Here is what the room made. Everything is deleted after 30 days.
          </p>
          <Gallery ideas={state.ideas} mine={mine} onOpen={setOpenId} />
        </>
      )}

      {openId && (
        <IdeaSheet
          key={openId}
          slug={slug}
          id={openId}
          mine={mine.has(openId)}
          ticket={state.tickets[openId]}
          listedState={state.ideas.find((i) => i.id === openId)?.state}
          onClose={() => setOpenId(null)}
          onWithdrawn={onWithdrawn}
        />
      )}

      {lookingUp && (
        <LookUp title={lookUpTitle} endsIn={lookUpEndsIn} onDismiss={() => setDismissed((d) => [...d, lookingUp])} />
      )}
    </div>
  );
}
