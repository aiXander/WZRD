"use client";

import { useEffect, useId, useRef, useState } from "react";
import type { Region } from "@/lib/contract";

// One signal hue per region, from the GLITCH palette, so what belongs together reads at a glance.
// Regions come biggest first, so neighbours rarely share a hue.
const TINTS = ["#1fe1ff", "#ff2ee6", "#a66bff", "#5cffd0", "#ff7ae8", "#6f8bff", "#c6ff5c"];

// The feed's moving parts: one refresh band and three rare tears. Static markup, hand-picked so SSR matches.
// top % · height px · cycle s · delay s
const TEARS = [
  [22, 3, 9, -2],
  [57, 10, 13, -7],
  [81, 2, 11, -4],
] as const;

/**
 * The real facade as a live signal feed, with its regions traced on it. The photo is dimmed toward the signal
 * palette; a tap lights one part in its true colours the way the projector would, names it on the wall and copies
 * the name. Region coordinates are 0-1000 on both axes, so the SVG simply stretches over whatever size the photo is.
 */
export function Wall({
  url,
  regions,
  onPick,
  live = false,
}: {
  url: string | null;
  regions: Region[];
  onPick?: (label: string) => void;
  /** The gig is taking ideas: the feed says LIVE. */
  live?: boolean;
}) {
  const [activeId, setActiveId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const photo = useRef<HTMLImageElement>(null);
  const chips = useRef<HTMLUListElement>(null);
  const clip = useId();

  // The server-rendered photo can finish before hydration, when its onLoad has no listener yet.
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- reads the DOM, which only exists after hydration
    if (photo.current?.complete) setLoaded(true);
  }, []);

  // A tap on the photo brings its chip into view, sideways only (never scrolls the page).
  useEffect(() => {
    const row = chips.current;
    const chip = activeId ? row?.querySelector<HTMLElement>(`[data-chip="${CSS.escape(activeId)}"]`) : null;
    if (!row || !chip) return;
    const start = chip.offsetLeft - 16;
    const end = chip.offsetLeft + chip.offsetWidth + 48 - row.clientWidth;
    if (start < row.scrollLeft) row.scrollTo({ left: start, behavior: "smooth" });
    else if (end > row.scrollLeft) row.scrollTo({ left: end, behavior: "smooth" });
  }, [activeId]);

  if (!url) return null;
  const tappable = regions.filter((r): r is Region & { shape: string } => Boolean(r.shape));
  const active = tappable.find((r) => r.id === activeId) ?? null;

  function pick(region: Region) {
    // A second tap on the selected zone clears it.
    if (region.id === activeId) {
      setActiveId(null);
      setCopiedId(null);
      return;
    }
    setActiveId(region.id);
    setCopiedId(null);
    // Refused in some in-app browsers: the name still shows, it just doesn't claim to be copied.
    navigator.clipboard
      ?.writeText(region.label)
      .then(() => setCopiedId(region.id))
      .catch(() => {});
  }

  return (
    <section aria-label="The wall">
      <div className={`wall-frame relative overflow-hidden ${loaded ? "wall-ready" : ""}`}>
        <div className="wall-photo-box relative">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            ref={photo}
            src={url}
            alt="The building you're sending ideas to"
            width={16}
            height={9}
            onLoad={() => setLoaded(true)}
            className="wall-photo block h-auto w-full"
          />
          <div aria-hidden className="wall-tint pointer-events-none absolute inset-0" />
        </div>

        {tappable.length > 0 && (
          <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" className="absolute inset-0 h-full w-full">
            <rect width="1000" height="1000" fill="transparent" onClick={() => setActiveId(null)} />
            {tappable.map((r, i) => (
              <g key={r.id} pointerEvents="none">
                <path
                  d={r.shape}
                  className="wall-fill"
                  style={{ "--i": i } as React.CSSProperties}
                  fill={TINTS[i % TINTS.length]}
                  fillRule="evenodd"
                />
                <path
                  d={r.shape}
                  className="wall-edge"
                  fill="none"
                  stroke={TINTS[i % TINTS.length]}
                  strokeWidth="1"
                  vectorEffect="non-scaling-stroke"
                />
              </g>
            ))}
            {active && (
              <g key={active.id} className="wall-lit" pointerEvents="none">
                <clipPath id={clip}>
                  <path d={active.shape} clipRule="evenodd" />
                </clipPath>
                <image href={url} width="1000" height="1000" preserveAspectRatio="none" clipPath={`url(#${clip})`} />
                {/* The outline split into its two signal halves, with a white core. */}
                <path d={active.shape} transform="translate(-5 0)" fill="none" stroke="var(--color-magenta)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
                <path d={active.shape} transform="translate(5 0)" fill="none" stroke="var(--color-cyan)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
                <path d={active.shape} fill="none" stroke="#fff" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
              </g>
            )}
            {/* On top of everything, in stacking order: the transparent stroke makes thin regions easy to hit. */}
            {tappable.map((r) => (
              <path
                key={r.id}
                d={r.shape}
                role="button"
                tabIndex={0}
                aria-label={r.label}
                aria-pressed={r.id === activeId}
                className="wall-hit"
                fill="transparent"
                fillRule="evenodd"
                stroke="transparent"
                strokeWidth="10"
                vectorEffect="non-scaling-stroke"
                pointerEvents="all"
                onClick={() => pick(r)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    pick(r);
                  }
                }}
              />
            ))}
          </svg>
        )}

        {/* The feed's glass: scanlines, a vignette, the rolling band, tears and the viewfinder. */}
        <div aria-hidden className="pointer-events-none absolute inset-0 overflow-hidden">
          <div className="wall-scanlines absolute inset-0" />
          <span className="wall-roll" />
          {TEARS.map(([top, h, dur, delay], i) => (
            <i
              key={i}
              className="wall-tear"
              style={{ "--top": `${top}%`, "--h": `${h}px`, "--dur": `${dur}s`, "--delay": `${delay}s` } as React.CSSProperties}
            />
          ))}
          <div className="wall-corners" />
          <p className="hud text-ink absolute top-4 left-5 flex items-center gap-2 text-[0.625rem]">
            <span className={`h-1.5 w-1.5 rounded-full ${live ? "bg-magenta blink" : "bg-dim"}`} />
            {live ? "Live" : "Standby"}
          </p>
          {tappable.length > 0 && (
            <p className="hud text-ink/80 absolute top-4 right-5 text-[0.625rem] tabular-nums">
              {String(tappable.length).padStart(2, "0")} zones
            </p>
          )}
        </div>

        {active && (
          <p
            key={active.id}
            className="wall-name hud bg-void/90 text-ink pointer-events-none absolute max-w-[64%] -translate-x-1/2 -translate-y-1/2 truncate px-2.5 py-1.5 text-[0.8125rem] font-bold tracking-[0.08em] normal-case"
            style={{
              left: `clamp(22%, ${(active.at?.[0] ?? 500) / 10}%, 78%)`,
              top: `clamp(16%, ${(active.at?.[1] ?? 500) / 10}%, 84%)`,
            }}
          >
            {active.label}
          </p>
        )}
      </div>

      {tappable.length > 0 && (
        <div className="border-edge border-b">
          <div aria-live="polite" className="flex min-h-12 items-center justify-between gap-3 px-4 pt-2">
            {active ? (
              <>
                <p className="hud text-ink flex min-w-0 items-center gap-1.5">
                  {copiedId === active.id && (
                    <svg aria-hidden viewBox="0 0 16 16" className="text-cyan h-4 w-4 shrink-0" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="square">
                      <path d="M3 8.5 6.5 12 13 4.5" />
                    </svg>
                  )}
                  <span className="truncate">{copiedId === active.id ? "Name copied" : "Selected"}</span>
                </p>
                {onPick && (
                  <button
                    type="button"
                    onClick={() => onPick(active.label)}
                    className="border-cyan/70 text-cyan active:bg-cyan active:text-void min-h-10 shrink-0 border px-3 text-sm font-bold"
                  >
                    + Insert in message
                  </button>
                )}
              </>
            ) : (
              <p className="hud text-dim">Tap a zone to copy its name</p>
            )}
          </div>
          <ul ref={chips} className="chip-row relative flex gap-2 overflow-x-auto px-4 pt-1 pb-3">
            {tappable.map((r, i) => {
              const on = r.id === activeId;
              return (
                <li key={r.id} data-chip={r.id} className="shrink-0">
                  <button
                    type="button"
                    tabIndex={-1}
                    aria-hidden
                    onClick={() => pick(r)}
                    className={`hud flex min-h-10 items-center gap-2 border px-3 text-[0.75rem] tracking-[0.06em] normal-case ${
                      on ? "border-ink bg-ink text-void" : "border-edge text-ink bg-panel/80"
                    }`}
                  >
                    <span aria-hidden className="h-2 w-2" style={{ background: TINTS[i % TINTS.length] }} />
                    {r.label}
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </section>
  );
}
