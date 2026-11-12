"use client";

import type { CrowdState, StateIdea, Ticket } from "@/lib/contract";
import { clock, etaRange } from "@/lib/format";
import type { Strings } from "@/lib/i18n";
import { useT } from "./Strings";

export interface PendingIdea {
  id: string;
  preview: string;
}

interface RowProps {
  title: string;
  who: string;
  status?: string;
  time?: string;
  mine?: boolean;
  now?: boolean;
  /** Your piece is being made right now: a bar of signal runs under it. */
  making?: boolean;
  stills?: string[];
  explain?: string;
  onOpen: () => void;
}

function Row({ title, who, status, time, mine, now, making, stills, explain, onOpen }: RowProps) {
  const t = useT();
  return (
    <li className="signal-in relative pl-9">
      <span
        aria-hidden
        className={`absolute ${
          now
            ? "now-node bg-magenta top-[2.1rem] left-[4px] h-4 w-4"
            : mine
              ? "bg-magenta top-[1.05rem] left-[7px] h-2.5 w-2.5"
              : "border-dim bg-void top-[1.05rem] left-[7px] h-2.5 w-2.5 border"
        }`}
      />
      <button type="button" onClick={onOpen} className="block min-h-14 w-full py-2.5 text-left">
        {now && <span className="hud text-magenta mb-1.5 block text-[0.6875rem]">{t.onTheWall}</span>}
        <span className="flex items-baseline justify-between gap-3">
          <span
            className={`min-w-0 [overflow-wrap:anywhere] ${now ? "text-[1.625rem] leading-[1.12] font-bold tracking-[-0.01em]" : "text-lg leading-snug font-medium"} ${
              mine ? "text-magenta-soft" : ""
            }`}
          >
            {title}
          </span>
          {time && (
            <span className={`shrink-0 tabular-nums ${now ? "font-display rgb-sm text-lg" : "hud text-cyan text-[0.8125rem]"}`}>
              {time}
            </span>
          )}
        </span>
        <span className="text-dim mt-1 block text-base leading-snug">
          {mine && who && <span className="hud text-magenta mr-2 text-[0.6875rem]">{t.yours}</span>}
          {who}
          {who && status ? " · " : ""}
          {status && status.charAt(0).toUpperCase() + status.slice(1)}
        </span>
        {making && <span aria-hidden className="making-bar mt-2.5 block w-full max-w-60" />}
        {explain && <span className="text-dim/80 mt-1.5 block text-sm leading-snug">{explain}</span>}
        {stills && stills.length > 0 && (
          <span className="mt-2.5 flex gap-2 overflow-x-auto">
            {stills.map((src) => (
              // eslint-disable-next-line @next/next/no-img-element
              <img key={src} src={src} alt={t.stillOfYours} className="border-edge h-24 shrink-0 border" />
            ))}
          </span>
        )}
      </button>
    </li>
  );
}

const describe = (idea: StateIdea, t: Strings) => idea.title || idea.preview || t.photosNoWords;
const ACTIVE = new Set(["submitted", "waiting", "making", "ready"]);

function statusOf(state: string, ticket: Ticket | undefined, mine: boolean, serverNow: number, t: Strings) {
  const note = ticket?.note ?? undefined;
  const etaMs = ticket?.eta_at ? new Date(ticket.eta_at).getTime() - serverNow : null;
  const eta = mine && etaMs !== null ? t.onWallIn(etaRange(etaMs, t)) : undefined;

  switch (state) {
    case "submitted":
      return { status: mine ? t.sentPickUp : t.justSent };
    case "waiting": {
      const place = ticket?.place ? t.inLinePlace(ticket.place) : t.inLine;
      return {
        status: mine && note ? `${place}. ${note}` : place,
        explain: mine ? t.firstGoFirst : undefined,
      };
    }
    case "making":
      return { status: mine ? (note ?? t.beingMade) : t.beingMade, explain: eta };
    case "ready": {
      // No ETA until the wall's clock runs: say where it stands instead of nothing.
      const waitingForWall = ticket?.place === 1 ? t.upFirst : ticket?.place
        ? t.inLineForWall(ticket.place) : t.waitingTurn;
      return { status: mine ? (note ?? t.ready) : t.ready, explain: mine ? (eta ?? waitingForWall) : undefined };
    }
    default:
      return { status: note };
  }
}

export function Queue({
  state,
  mine,
  pending,
  hidden,
  serverNow,
  onOpen,
}: {
  state: CrowdState;
  mine: Set<string>;
  pending: PendingIdea[];
  hidden: Set<string>;
  serverNow: number;
  onOpen: (id: string) => void;
}) {
  const t = useT();
  const { wall, tickets, ideas } = state;
  const visible = ideas.filter((i) => !hidden.has(i.id));
  const byId = new Map(visible.map((i) => [i.id, i]));
  const onWallIds = new Set([wall.now?.id, ...wall.next.map((n) => n.id)]);

  // The Conductor decides order (D1): its place wins, and ideas it hasn't seen yet sit last, oldest first.
  const place = (i: StateIdea) => tickets[i.id]?.place ?? Number.MAX_SAFE_INTEGER;
  const queued = visible
    .filter((i) => ACTIVE.has(tickets[i.id]?.state ?? i.state) && !onWallIds.has(i.id))
    .sort((a, b) => place(a) - place(b));
  const inFlight = pending.filter((p) => !byId.has(p.id) && !hidden.has(p.id));
  const endedMine = visible.filter((i) => mine.has(i.id) && ["failed", "expired"].includes(tickets[i.id]?.state ?? i.state));
  const played = visible.filter((i) => (tickets[i.id]?.state ?? i.state) === "played" && i.id !== wall.now?.id);

  // A piece past its time keeps looping when the Conductor is holding: no 0:00 sitting on the screen.
  const nowLeft = wall.now?.ends_at ? new Date(wall.now.ends_at).getTime() - serverNow : null;
  const nothing = !wall.now && wall.next.length === 0 && queued.length === 0 && inFlight.length === 0;

  return (
    <section className="px-4 pt-4 pb-8">
      <div className="relative">
        <div className="rail" aria-hidden />
        <ol className="relative">
          {wall.now && (
            <Row
              now
              title={wall.now.title || t.onTheWall}
              who={wall.now.nickname}
              mine={mine.has(wall.now.id)}
              status={wall.now.replay ? t.replay : t.onWallNow}
              time={nowLeft !== null && nowLeft > 0 ? clock(nowLeft) : undefined}
              onOpen={() => onOpen(wall.now!.id)}
            />
          )}
          {!wall.now && (
            <li className="relative py-2.5 pl-9">
              <span aria-hidden className="border-magenta bg-void absolute top-[2.05rem] left-[4px] h-4 w-4 border-[1.5px]" />
              <p className="hud text-dim mb-1.5 text-[0.6875rem]">{t.onTheWall}</p>
              <p className="text-[1.625rem] leading-[1.12] font-bold tracking-[-0.01em]">{t.wallDark}</p>
              <p className="text-dim mt-1 text-base">{nothing ? t.nothingYet : t.firstOnWay}</p>
            </li>
          )}
          {wall.next.map((n) => {
            const isMine = mine.has(n.id);
            const tk = tickets[n.id];
            const left = n.starts_at ? new Date(n.starts_at).getTime() - serverNow : null;
            return (
              <Row
                key={n.id}
                title={n.title || t.upNext}
                who={n.nickname}
                mine={isMine}
                status={isMine ? (tk?.note ?? t.upNext) : t.upNext}
                time={left !== null ? (left > 0 ? t.inClock(clock(left)) : t.anyMoment) : undefined}
                stills={isMine ? tk?.stills : undefined}
                onOpen={() => onOpen(n.id)}
              />
            );
          })}
          {queued.map((idea) => {
            const isMine = mine.has(idea.id);
            const tk = tickets[idea.id];
            const s = statusOf(tk?.state ?? idea.state, tk, isMine, serverNow, t);
            return (
              <Row
                key={idea.id}
                title={describe(idea, t)}
                who={idea.nickname}
                mine={isMine}
                status={s.status}
                explain={s.explain}
                making={isMine && (tk?.state ?? idea.state) === "making"}
                stills={isMine ? tk?.stills : undefined}
                onOpen={() => onOpen(idea.id)}
              />
            );
          })}
          {inFlight.map((p) => (
            <Row
              key={p.id}
              mine
              title={p.preview || t.photosNoWords}
              who=""
              status={t.sentPickUp}
              onOpen={() => onOpen(p.id)}
            />
          ))}
        </ol>
      </div>

      {endedMine.length > 0 && (
        <ul className="border-alert/40 mt-6 border-l pl-4">
          {endedMine.map((idea) => {
            const tk = tickets[idea.id];
            const expired = (tk?.state ?? idea.state) === "expired";
            return (
              <li key={idea.id}>
                <button type="button" onClick={() => onOpen(idea.id)} className="block min-h-12 w-full py-2 text-left">
                  <span className="text-lg leading-snug font-medium">{describe(idea, t)}</span>
                  <span className="text-alert mt-0.5 block text-base leading-snug">
                    {tk?.note ?? (expired ? t.nightEnded : t.couldntMake)}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}

      {played.length > 0 && (
        <details className="border-edge mt-6 border-t pt-2">
          <summary className="hud text-dim flex min-h-11 cursor-pointer items-center gap-2 py-2 [&::-webkit-details-marker]:hidden">
            <span aria-hidden className="text-cyan">▸</span>{t.earlier}
            <span className="text-cyan tabular-nums">{String(played.length).padStart(2, "0")}</span>
          </summary>
          <ul>
            {[...played].reverse().map((idea) => (
              <li key={idea.id}>
                <button type="button" onClick={() => onOpen(idea.id)} className="block min-h-12 w-full py-2 text-left">
                  <span className={`text-lg leading-snug font-medium ${mine.has(idea.id) ? "text-magenta-soft" : ""}`}>{describe(idea, t)}</span>
                  <span className="text-dim block text-base">{idea.nickname}</span>
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
