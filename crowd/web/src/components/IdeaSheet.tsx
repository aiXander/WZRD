"use client";

import { useEffect, useRef, useState } from "react";
import type { IdeaDetail, IdeaStateName, Ticket } from "@/lib/contract";
import { NOT_WITHDRAWABLE } from "@/lib/contract";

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
    const res = await fetch(`/api/g/${slug}/ideas/${id}`, { method: "DELETE" });
    setWithdrawing(false);
    if (res.ok) {
      onWithdrawn(id);
      return;
    }
    const body = (await res.json().catch(() => ({}))) as { error?: string };
    setError(body.error ?? "Couldn't withdraw it. Try again.");
    setConfirming(false);
  }

  return (
    <dialog
      ref={dialog}
      onClose={onClose}
      onClick={(e) => e.target === dialog.current && dialog.current?.close()}
      className="bg-dusk text-stone fixed inset-x-0 top-auto bottom-0 m-0 max-h-[85dvh] w-full max-w-none overflow-y-auto rounded-t-lg p-0"
    >
      <div className="px-5 pt-5 pb-[max(1.25rem,env(safe-area-inset-bottom))]">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="font-display text-2xl leading-tight">{detail?.title ?? `From ${detail?.nickname ?? "someone"}`}</h2>
            {detail?.title && <p className="text-haze mt-1">From {detail.nickname}</p>}
          </div>
          <button
            type="button"
            aria-label="Close"
            onClick={() => dialog.current?.close()}
            className="text-haze -mt-2 -mr-2 h-11 w-11 shrink-0 text-2xl"
          >
            ×
          </button>
        </div>

        {failed && <p className="text-rose mt-4">This idea isn&apos;t available any more.</p>}
        {!detail && !failed && <p className="text-haze mt-4">Loading what they sent…</p>}

        {detail && (
          <>
            {detail.prompt && <p className="mt-4 text-lg leading-relaxed whitespace-pre-wrap">{detail.prompt}</p>}
            {!detail.prompt && <p className="text-haze mt-4">Photos, no words.</p>}
            {detail.images.length > 0 && (
              <ul className="mt-4 grid grid-cols-2 gap-2">
                {detail.images.map((src) => (
                  <li key={src}>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={src} alt="A photo they sent" className="w-full rounded-sm" />
                  </li>
                ))}
              </ul>
            )}
          </>
        )}

        {stills.length > 0 && (
          <>
            <h3 className="text-haze mt-6 text-base">What the agent made</h3>
            <ul className="mt-2 grid gap-2">
              {stills.map((src) => (
                <li key={src}>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={src} alt="A still of the piece" className="w-full rounded-sm" />
                </li>
              ))}
            </ul>
          </>
        )}

        {note && (
          <>
            <h3 className="text-haze mt-6 text-base">The agent&apos;s note</h3>
            <p className="mt-1 text-lg leading-relaxed">{note}</p>
          </>
        )}

        {error && (
          <p role="alert" className="text-rose mt-4">
            {error}
          </p>
        )}
        {canWithdraw && (
          <button
            type="button"
            disabled={withdrawing}
            onClick={() => (confirming ? void withdraw() : setConfirming(true))}
            className={`mt-6 min-h-12 w-full rounded-sm border text-lg ${
              confirming ? "border-rose bg-rose text-night font-bold" : "border-line text-stone"
            }`}
          >
            {withdrawing ? "Withdrawing" : confirming ? "Tap again to withdraw it" : "Withdraw this idea"}
          </button>
        )}
      </div>
    </dialog>
  );
}
