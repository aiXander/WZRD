"use client";

import { useState } from "react";

const NAME_MAX = 40; // The ideas route keeps this many.

/** The way in. Until the browser's memory can be read (`ready`), it's the same page without the form, so nobody who's already in sees a form flash by. */
export function NameGate({
  title,
  photo,
  ready,
  onEnter,
}: {
  title: string;
  photo: string | null;
  ready: boolean;
  onEnter: (name: string) => void;
}) {
  const [name, setName] = useState("");
  const trimmed = name.trim();

  return (
    <main className="mx-auto flex min-h-dvh w-full max-w-xl flex-col">
      {photo && (
        <div className="gate-photo relative h-[44dvh] shrink-0 overflow-hidden">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={photo} alt="" className="h-full w-full object-cover" />
        </div>
      )}
      <div className={`flex flex-1 flex-col px-5 pb-[max(1.5rem,env(safe-area-inset-bottom))] ${photo ? "-mt-8" : "pt-[max(2rem,env(safe-area-inset-top))]"}`}>
        <h1 className="font-display relative text-5xl leading-[1.02] [text-wrap:balance]">{title}</h1>
        <p className="text-haze mt-3 text-lg leading-snug">
          Send this building an idea. An AI agent paints it on the wall in light.
        </p>
        {ready && (
          <form
            className="mt-auto flex flex-col gap-3 pt-8"
            onSubmit={(e) => {
              e.preventDefault();
              if (trimmed) onEnter(trimmed);
            }}
          >
            <label htmlFor="crowd-name" className="text-stone text-lg">
              What&apos;s your name?
            </label>
            <input
              id="crowd-name"
              value={name}
              maxLength={NAME_MAX}
              autoComplete="given-name"
              autoCapitalize="words"
              enterKeyHint="go"
              onChange={(e) => setName(e.target.value)}
              className="bg-dusk border-line focus:border-beam min-h-14 rounded-xl border px-4 text-xl focus:outline-none"
            />
            <button
              type="submit"
              disabled={!trimmed}
              className="send-button min-h-14 rounded-xl text-lg font-bold"
            >
              Continue
            </button>
            <p className="text-haze text-sm">It shows next to your ideas for everyone here, and stays for the night.</p>
          </form>
        )}
      </div>
    </main>
  );
}
