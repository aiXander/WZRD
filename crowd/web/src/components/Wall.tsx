"use client";

import { useEffect, useId, useRef, useState } from "react";
import type { Region } from "@/lib/contract";

// One soft tint per region, so what belongs together reads at a glance. No yellow: the beam colour means "lit".
// Regions come biggest first, so neighbours rarely share a tint.
const TINTS = ["#5eead4", "#a78bfa", "#fb7185", "#60a5fa", "#86efac", "#f0abfc", "#fdba74"];

/**
 * The real facade with its regions traced on it, dimmed to blue hour. A tap lights one part the way the projector
 * would, names it on the wall and copies the name. Region coordinates are 0-1000 on both axes, so the SVG simply
 * stretches over whatever size the photo comes out.
 */
export function Wall({
  url,
  regions,
  onPick,
}: {
  url: string | null;
  regions: Region[];
  onPick?: (label: string) => void;
}) {
  const [activeId, setActiveId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const photo = useRef<HTMLImageElement>(null);
  const clip = useId();

  // The server-rendered photo can finish before hydration, when its onLoad has no listener yet.
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- reads the DOM, which only exists after hydration
    if (photo.current?.complete) setLoaded(true);
  }, []);

  if (!url) return null;
  const tappable = regions.filter((r): r is Region & { shape: string } => Boolean(r.shape));
  const active = tappable.find((r) => r.id === activeId) ?? null;

  function pick(region: Region) {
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
      <div className="bg-dusk relative overflow-hidden">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          ref={photo}
          src={url}
          alt="The building you're sending ideas to"
          width={16}
          height={9}
          onLoad={() => setLoaded(true)}
          className="block h-auto w-full"
        />
        {tappable.length > 0 && (
          <>
            <svg
              viewBox="0 0 1000 1000"
              preserveAspectRatio="none"
              className={`absolute inset-0 h-full w-full ${loaded ? "wall-ready" : ""}`}
            >
              <rect width="1000" height="1000" fill="var(--color-night)" opacity="0.3" onClick={() => setActiveId(null)} />
              {tappable.map((r, i) => (
                <path
                  key={r.id}
                  d={r.shape}
                  className="wall-fill"
                  style={{ "--i": i } as React.CSSProperties}
                  fill={TINTS[i % TINTS.length]}
                  fillRule="evenodd"
                  pointerEvents="none"
                />
              ))}
              {active && (
                <g key={active.id} className="wall-lit" pointerEvents="none">
                  <clipPath id={clip}>
                    <path d={active.shape} clipRule="evenodd" />
                  </clipPath>
                  <image href={url} width="1000" height="1000" preserveAspectRatio="none" clipPath={`url(#${clip})`} />
                  <path d={active.shape} fillRule="evenodd" fill="var(--color-beam)" opacity="0.2" />
                  <path d={active.shape} fill="none" stroke="var(--color-beam)" strokeWidth="9" opacity="0.28" vectorEffect="non-scaling-stroke" />
                  <path d={active.shape} fill="none" stroke="var(--color-beam)" strokeWidth="2" vectorEffect="non-scaling-stroke" />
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
            {active && (
              <p
                key={active.id}
                className="wall-name font-display border-beam/60 bg-night/90 text-beam pointer-events-none absolute max-w-[60%] -translate-x-1/2 -translate-y-1/2 truncate rounded-md border px-3 py-1 text-xl leading-tight"
                style={{
                  left: `clamp(22%, ${(active.at?.[0] ?? 500) / 10}%, 78%)`,
                  top: `clamp(14%, ${(active.at?.[1] ?? 500) / 10}%, 86%)`,
                }}
              >
                {active.label}
              </p>
            )}
          </>
        )}
      </div>
      {tappable.length > 0 && (
        <div aria-live="polite" className="flex min-h-13 items-center justify-between gap-3 px-4 text-sm">
          {active ? (
            <>
              <p className="text-stone flex min-w-0 items-center gap-1.5">
                {copiedId === active.id && (
                  <svg aria-hidden viewBox="0 0 16 16" className="text-beam h-4 w-4 shrink-0" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M3 8.5 6.5 12 13 4.5" />
                  </svg>
                )}
                <span className="truncate">{copiedId === active.id ? "Name copied" : active.label}</span>
              </p>
              {onPick && (
                <button
                  type="button"
                  onClick={() => onPick(active.label)}
                  className="border-beam/60 text-beam active:bg-beam active:text-night min-h-10 shrink-0 rounded-md border px-3 font-bold"
                >
                  Add to my idea
                </button>
              )}
            </>
          ) : (
            <p className="text-haze">Tap any part of the wall to copy its name.</p>
          )}
        </div>
      )}
    </section>
  );
}
