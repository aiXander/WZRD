"use client";

import { useEffect, useRef, useState } from "react";
import type { IdeaDetail, IdeaStateName, Ticket } from "@/lib/contract";
import { NOT_WITHDRAWABLE } from "@/lib/contract";
import { useT } from "./Strings";

/** The raw inputs behind any idea, so people learn from each other (D11). */
export function IdeaSheet({
  slug,
  id,
  mine,
  ticket,
  listedState,
  onClose,
  onWithdrawn,
}: {
  slug: string;
  id: string;
  mine: boolean;
  ticket?: Ticket;
  listedState?: IdeaStateName;
  onClose: () => void;
  onWithdrawn: (id: string) => void;
}) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  const [detail, setDetail] = useState<IdeaDetail | null>(null);
  const [failed, setFailed] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [withdrawing, setWithdrawing] = useState(false);

  useEffect(() => {
    dialog.current?.showModal();
  }, []);

  useEffect(() => {
    let live = true;
    fetch(`/api/g/${slug}/ideas/${id}`)
      .then((r) => (r.ok ? (r.json() as Promise<IdeaDetail>) : Promise.reject(new Error(String(r.status)))))
      .then((d) => live && setDetail(d))
      .catch(() => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [slug, id]);

  // The idea route is cached for a minute; the poll's ticket is fresher.
  const state = ticket?.state ?? listedState ?? detail?.state;
  const note = ticket?.note ?? detail?.note;
  const stills = ticket?.stills?.length ? ticket.stills : (detail?.stills ?? []);
  const canWithdraw = mine && state !== undefined && !NOT_WITHDRAWABLE.includes(state);

  async function withdraw() {
    setWithdrawing(true);
    setError(null);
    let res: Response;
    try {
      res = await fetch(`/api/g/${slug}/ideas/${id}`, { method: "DELETE" });
    } catch {
      // No network: without this the button stayed on "Withdrawing" for good.
      setWithdrawing(false);
      setError(t.noConnectionTryAgain);
      setConfirming(false);
      return;
    }
    setWithdrawing(false);
    if (res.ok) {
      onWithdrawn(id);
      return;
    }
    const body = (await res.json().catch(() => ({}))) as { code?: string };
    setError(body.code === "not_yours" ? t.notYours : body.code === "too_late" ? t.tooLate : t.withdrawFailed);
    setConfirming(false);
  }

  return (
    <dialog
      ref={dialog}
      onClose={onClose}
      onClick={(e) => e.target === dialog.current && dialog.current?.close()}
      className="sheet-in seam bg-panel text-ink fixed inset-x-0 top-auto bottom-0 m-0 max-h-[85dvh] w-full max-w-none overflow-y-auto p-0"
    >
      <div className="px-5 pt-5 pb-[max(1.25rem,env(safe-area-inset-bottom))]">
        <p className="hud text-dim mb-3 text-[0.625rem]">{mine ? t.yourIdea : t.anIdea}</p>
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="text-[1.625rem] leading-[1.12] font-bold tracking-[-0.01em]">{detail?.title ?? t.from(detail?.nickname ?? t.someone)}</h2>
            {detail?.title && <p className="text-dim mt-1">{t.from(detail.nickname)}</p>}
          </div>
          <button
            type="button"
            aria-label={t.close}
            onClick={() => dialog.current?.close()}
            className="text-dim active:text-ink -mt-2 -mr-2 h-11 w-11 shrink-0 text-2xl"
          >
            ×
          </button>
        </div>

        {failed && <p className="text-alert mt-4">{t.gone}</p>}
        {!detail && !failed && <p className="hud text-dim blink mt-4">{t.receiving}</p>}

        {detail && (
          <>
            <h3 className="hud text-dim mt-5">{mine ? t.yourIncantation : t.theIncantation}</h3>
            {detail.prompt && <p className="mt-2 text-lg leading-relaxed whitespace-pre-wrap">{detail.prompt}</p>}
            {!detail.prompt && <p className="text-dim mt-2">{t.photosNoWordsDot}</p>}
            {detail.images.length > 0 && (
              <ul className="mt-4 grid grid-cols-2 gap-2">
                {detail.images.map((src) => (
                  <li key={src}>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={src} alt={t.photoTheySent} className="border-edge w-full border" />
                  </li>
                ))}
              </ul>
            )}
          </>
        )}

        {/* The seam between the person's input above and the agent's output below. */}
        {(stills.length > 0 || note) && (
          <div role="separator" className="mt-8 flex items-center gap-3">
            <span className="bg-cyan/50 h-px flex-1" />
            <span className="hud text-cyan">{t.conjuring}</span>
            <span className="bg-cyan/50 h-px flex-1" />
          </div>
        )}

        {stills.length > 0 && (
          <>
            <ul className="mt-4 grid gap-2">
              {stills.map((src) => (
                <li key={src}>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={src} alt={t.stillOfPiece} className="border-edge w-full border" />
                </li>
              ))}
            </ul>
          </>
        )}

        {note && (
          <>
            <h3 className="hud text-cyan mt-5">{t.wzrdNote}</h3>
            <p className="mt-1 text-lg leading-relaxed">{note}</p>
          </>
        )}

        {error && (
          <p role="alert" className="text-alert mt-4">
            {error}
          </p>
        )}
        {canWithdraw && (
          <button
            type="button"
            disabled={withdrawing}
            onClick={() => (confirming ? void withdraw() : setConfirming(true))}
            className={`mt-7 min-h-12 w-full border text-lg ${
              confirming ? "border-alert bg-alert text-void font-bold" : "border-edge text-ink"
            }`}
          >
            {withdrawing ? t.withdrawing : confirming ? t.tapAgain : t.withdraw}
          </button>
        )}
      </div>
    </dialog>
  );
}
