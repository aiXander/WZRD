"use client";

import { useState } from "react";
import { NICKNAME_MAX as NAME_MAX } from "@/lib/names-shared";

/** The way in. Until the browser's memory can be read (`ready`), it's the same page without the form, so nobody who's already in sees a form flash by. */
export function NameGate({
  slug,
  title,
  photo,
  ready,
  notice,
  onEnter,
}: {
  slug: string;
  title: string;
  photo: string | null;
  ready: boolean;
  /** Why the phone is back here (its name turned out to be taken). */
  notice?: string | null;
  onEnter: (name: string) => void;
}) {
  const [name, setName] = useState("");
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(notice ?? null);
  const trimmed = name.trim();

  // Names are one per phone per gig: ask the server before letting this one in.
  async function enter() {
    if (!trimmed || checking) return;
    setChecking(true);
    setError(null);
    try {
      const res = await fetch(`/api/g/${slug}/name`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: trimmed }),
      });
      const body = (await res.json().catch(() => ({}))) as { ok?: boolean; name?: string; error?: string };
      if (res.ok && body.ok) onEnter(body.name ?? trimmed);
      else setError(body.error ?? "That didn't go through. Try again.");
    } catch {
      setError("No connection. Try again.");
    } finally {
      setChecking(false);
    }
  }

  return (
    <main className="mx-auto flex min-h-dvh w-full max-w-xl flex-col">
      {photo && (
        <div className="gate-photo wall-frame relative h-[46dvh] shrink-0 overflow-hidden">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={photo} alt="" className="wall-photo h-full w-full object-cover" />
          <div aria-hidden className="wall-tint absolute inset-0" />
          <div aria-hidden className="wall-scanlines absolute inset-0" />
          <span aria-hidden className="wall-roll" />
          <div aria-hidden className="wall-corners top-only" />
          <p aria-hidden className="hud text-ink absolute top-[max(1rem,env(safe-area-inset-top))] left-5 z-10 flex items-center gap-2 text-[0.625rem]">
            <span className="bg-magenta blink h-1.5 w-1.5" />
            Incoming signal
          </p>
        </div>
      )}
      <div className={`flex flex-1 flex-col px-5 pb-[max(1.5rem,env(safe-area-inset-bottom))] ${photo ? "-mt-8" : "pt-[max(2rem,env(safe-area-inset-top))]"}`}>
        <h1
          data-text={title}
          className="tear tune-in rgb font-display relative z-10 text-[clamp(1.625rem,8vw,2.5rem)] leading-[1.25] [text-wrap:balance]"
        >
          {title}
        </h1>
        <p className="text-dim mt-4 text-lg leading-snug">
          Send this building an idea. WZRD paints it on the wall in light.
        </p>
        {ready && (
          <form
            className="mt-auto flex flex-col gap-3 pt-8"
            onSubmit={(e) => {
              e.preventDefault();
              void enter();
            }}
          >
            <label htmlFor="crowd-name" className="hud text-cyan">
              What&apos;s your name?
            </label>
            <input
              id="crowd-name"
              value={name}
              maxLength={NAME_MAX}
              autoComplete="given-name"
              autoCapitalize="words"
              enterKeyHint="go"
              aria-invalid={error ? true : undefined}
              aria-describedby={error ? "crowd-name-error" : undefined}
              onChange={(e) => {
                setName(e.target.value);
                setError(null);
              }}
              className="bg-panel border-edge focus:border-cyan text-ink min-h-14 border px-4 text-xl focus:outline-none"
            />
            {error && (
              <p id="crowd-name-error" role="alert" className="text-alert text-base leading-snug">
                {error}
              </p>
            )}
            <button
              type="submit"
              disabled={!trimmed || checking}
              className="send-button hud min-h-14 text-[0.9375rem] font-bold tracking-[0.16em]"
            >
              {checking ? "Tuning in" : "Tune in"}
            </button>
          </form>
        )}
      </div>
    </main>
  );
}
