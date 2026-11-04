export default function NotFound() {
  return (
    <main className="flex min-h-dvh flex-col justify-center px-6">
      <p className="hud text-magenta flex items-center gap-2">
        <span className="bg-magenta blink h-1.5 w-1.5" />
        No signal
      </p>
      <h1 data-text="Nothing on this wall." className="tear tune-in rgb font-display mt-4 text-[clamp(1.5rem,7vw,2.25rem)] leading-[1.25]">
        Nothing on this wall.
      </h1>
      <p className="text-dim mt-4 text-lg">Scan the code on the building to find tonight&apos;s show.</p>
    </main>
  );
}
