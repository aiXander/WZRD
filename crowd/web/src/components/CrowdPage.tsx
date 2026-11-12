"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { CrowdState } from "@/lib/contract";
import { longCountdown } from "@/lib/format";
import { strings } from "@/lib/i18n";
import { useCrowdState, useTick, useWakeLock } from "@/lib/hooks";
import { forgetLocalName, localIdeas, localName, saveLocalIdeas, saveLocalLastSent, saveLocalName } from "@/lib/local-store";
import { Composer, type ComposerHandle } from "./Composer";
import { Gallery } from "./Gallery";
import { IdeaSheet } from "./IdeaSheet";
import { LookUp } from "./LookUp";
import { NameGate } from "./NameGate";
import { StringsProvider } from "./Strings";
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
  const [nameNotice, setNameNotice] = useState<string | null>(null);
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
  const t = useMemo(() => strings(gig.lang, gig.text), [gig.lang, gig.text]);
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
    setNameNotice(null);
  }

  function nameTaken(message: string) {
    forgetLocalName(slug);
    setName(null);
    setNameNotice(message);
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

  // The root layout can't see the gig, so its <html lang> is set here; the wrappers below carry it for the first paint.
  useEffect(() => {
    document.documentElement.lang = gig.lang;
    document.title = gig.title || t.pageTitle;
  }, [gig.lang, gig.title, t.pageTitle]);

  const startsIn = gig.starts_at ? new Date(gig.starts_at).getTime() - now : null;

  // After the night there's nothing left to send, so the gallery needs no name.
  if (!name && gig.state !== "closed") {
    return (
      <StringsProvider value={t}>
      <div lang={gig.lang}>
      <NameGate
        slug={slug}
        title={gig.title}
        photo={state.map_url}
        ready={hydrated}
        notice={nameNotice}
        onEnter={saveName}
      />
      </div>
      </StringsProvider>
    );
  }

  const onAir = gig.state === "open" || gig.state === "paused";

  return (
    <StringsProvider value={t}>
    <div lang={gig.lang} className="mx-auto flex min-h-dvh w-full max-w-xl flex-col">
      {stale && (
        <p role="status" className="bg-alert text-void flex items-baseline gap-3 px-4 py-2.5 text-base leading-snug font-bold">
          <span className="hud shrink-0 font-bold">{t.noSignal}</span>
          {t.lostConnection}
        </p>
      )}

      <header className="px-4 pt-[max(1rem,env(safe-area-inset-top))] pb-5">
        <div className="hud text-dim flex items-center justify-between gap-3 text-[0.625rem]">
          <span className="flex items-center gap-2">
            <span
              aria-hidden
              className={`h-1.5 w-1.5 ${gig.state === "open" ? "bg-magenta blink" : gig.state === "paused" ? "bg-alert" : "bg-dim"}`}
            />
            {t.gigState[gig.state]}
          </span>
          {name && <span className="text-ink/80 max-w-[50%] truncate normal-case tracking-[0.06em]">◆ {name}</span>}
        </div>
        <h1
          data-text={gig.title}
          className="tear tune-in rgb font-display mt-4 text-[clamp(1.25rem,5.8vw,1.875rem)] leading-[1.3] [text-wrap:balance]"
        >
          {gig.title}
        </h1>
        {/* How it works, until this phone's first idea; after that the queue tells the rest. */}
        {gig.state === "open" && hydrated && mineIds.length === 0 && (
          <ol className="hud text-dim mt-4 grid grid-cols-3 gap-3 text-[0.625rem] leading-snug">
            {[
              state.regions.some((r) => r.shape) ? t.stepZone : t.stepFindWall,
              t.stepWrite,
              t.stepLookUp,
            ].map((step, i) => (
              <li key={step}>
                <span className="text-cyan block">0{i + 1}</span>
                {step}
              </li>
            ))}
          </ol>
        )}
      </header>

      {gig.state === "before" && (
        <>
          <section className="px-4 pb-7">
            {startsIn !== null && startsIn > 0 ? (
              <>
                <p className="hud text-cyan">{t.opensIn}</p>
                <p className="font-display rgb mt-3 text-[clamp(2.25rem,12vw,3.5rem)] leading-none tabular-nums">
                  {longCountdown(startsIn, t)}
                </p>
              </>
            ) : (
              <>
                <p className="hud text-cyan">{t.tuningIn}</p>
                <p className="font-display rgb mt-3 text-[clamp(1.75rem,8.5vw,2.5rem)] leading-[1.2]">
                  {t.anyMomentNow}
                </p>
              </>
            )}
            <p className="text-dim mt-5 text-lg leading-snug">
              {t.beforeHow}
            </p>
          </section>
          <Wall url={state.map_url} regions={state.regions} />
        </>
      )}

      {onAir && (
        <>
          <Wall
            url={state.map_url}
            regions={state.regions}
            live={gig.state === "open"}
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
            <p className="text-ink px-4 pb-3 text-base leading-snug">
              <span className="hud text-magenta mb-1 block">{t.lastCall}</span>
              {t.lastCallText}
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
              onNameTaken={nameTaken}
              handleRef={composer}
            />
          )}
          {gig.state === "paused" && (
            <p className="seam bg-void/90 text-dim sticky bottom-0 px-4 pt-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] text-base leading-snug backdrop-blur-md">
              <span className="hud text-alert mb-1 block">{t.paused}</span>
              {t.pausedText}
            </p>
          )}
        </>
      )}

      {gig.state === "closed" && (
        <>
          <p className="text-dim px-4 pb-6 text-lg leading-snug">
            {t.closedText}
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
    </StringsProvider>
  );
}
