"use client";

import type { CrowdState, StateIdea, Ticket } from "@/lib/contract";
import { clock, etaRange, ordinal } from "@/lib/format";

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
  stills?: string[];
  explain?: string;
  onOpen: () => void;
}

function Row({ title, who, status, time, mine, now, stills, explain, onOpen }: RowProps) {
  return (
    <li className="relative pl-9">
      <span
        aria-hidden
        className={`absolute top-[0.95rem] rounded-full ${
          now
            ? "now-node bg-beam left-[3px] h-[18px] w-[18px]"
            : mine
              ? "bg-beam left-[6px] h-3 w-3"
              : "border-line bg-night left-[6px] h-3 w-3 border-2"
        }`}
      />
      <button type="button" onClick={onOpen} className="block min-h-14 w-full py-2 text-left">
        <span className="flex items-baseline justify-between gap-3">
          <span
            className={`min-w-0 leading-snug ${now ? "font-display text-[1.75rem] leading-[1.1]" : "text-lg"} ${
              mine ? "text-beam" : ""
            }`}
          >
            {title}
          </span>
          {time && <span className={`shrink-0 ${now ? "font-display text-2xl" : "text-haze text-base"}`}>{time}</span>}
        </span>
        <span className="text-haze mt-0.5 block text-base leading-snug">
          {who && (mine ? `Yours, as ${who}` : who)}
          {who && status ? ". " : ""}
          {status && status.charAt(0).toUpperCase() + status.slice(1)}
        </span>
        {explain && <span className="text-haze mt-1 block text-sm leading-snug">{explain}</span>}
        {stills && stills.length > 0 && (
          <span className="mt-2 flex gap-2 overflow-x-auto">
            {stills.map((src) => (
              // eslint-disable-next-line @next/next/no-img-element
              <img key={src} src={src} alt="A still of your piece" className="h-24 shrink-0 rounded-sm" />
            ))}
          </span>
        )}
      </button>
    </li>
  );
}

const describe = (idea: StateIdea) => idea.title || idea.preview || "Photos, no words";
const ACTIVE = new Set(["submitted", "waiting", "making", "ready"]);

function statusOf(state: string, ticket: Ticket | undefined, mine: boolean, serverNow: number) {
  const note = ticket?.note ?? undefined;
  const etaMs = ticket?.eta_at ? new Date(ticket.eta_at).getTime() - serverNow : null;
  const eta = mine && etaMs !== null ? `On the wall in ${etaRange(etaMs)}` : undefined;

  switch (state) {
    case "submitted":
      return { status: mine ? "Sent. The wall will pick it up in a moment" : "Just sent" };
    case "waiting": {
      const place = ticket?.place ? `${ordinal(ticket.place)} in line` : "In line";
      return {
        status: mine && note ? `${place}. ${note}` : place,
        explain: mine ? "First ideas go first, so someone new can still move ahead of you until yours starts." : undefined,
      };
    }
    case "making":
      return { status: mine ? (note ?? "Being made") : "Being made", explain: eta };
    case "ready":
      return { status: mine ? (note ?? "Ready") : "Ready", explain: eta };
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
    <section className="px-4 pt-2 pb-6">
      <div className="relative">
        <div className="rail" aria-hidden />
        <ol className="relative">
          {wall.now && (
            <Row
              now
              title={wall.now.title || "On the wall"}
              who={wall.now.nickname}
              mine={mine.has(wall.now.id)}
              status={wall.now.replay ? "On the wall again, as a replay" : "On the wall now"}
              time={nowLeft !== null && nowLeft > 0 ? clock(nowLeft) : undefined}
              onOpen={() => onOpen(wall.now!.id)}
            />
          )}
          {!wall.now && (
            <li className="relative py-3 pl-9">
              <span aria-hidden className="border-beam bg-night absolute top-[1.1rem] left-[6px] h-3 w-3 rounded-full border-2" />
              <p className="font-display text-[1.75rem] leading-[1.1]">The wall is dark for now</p>
              <p className="text-haze mt-1 text-base">{nothing ? "Nothing in the queue yet. Send the first idea." : "The first piece is on its way."}</p>
            </li>
          )}
          {wall.next.map((n) => {
            const isMine = mine.has(n.id);
            const t = tickets[n.id];
            const left = n.starts_at ? new Date(n.starts_at).getTime() - serverNow : null;
            return (
              <Row
                key={n.id}
                title={n.title || "Up next"}
                who={n.nickname}
                mine={isMine}
                status={isMine ? (t?.note ?? "Up next") : "Up next"}
                time={left !== null ? (left > 0 ? `in ${clock(left)}` : "any moment") : undefined}
                stills={isMine ? t?.stills : undefined}
                onOpen={() => onOpen(n.id)}
              />
            );
          })}
          {queued.map((idea) => {
            const isMine = mine.has(idea.id);
            const t = tickets[idea.id];
            const s = statusOf(t?.state ?? idea.state, t, isMine, serverNow);
            return (
              <Row
                key={idea.id}
                title={describe(idea)}
                who={idea.nickname}
                mine={isMine}
                status={s.status}
                explain={s.explain}
                stills={isMine ? t?.stills : undefined}
                onOpen={() => onOpen(idea.id)}
              />
            );
          })}
          {inFlight.map((p) => (
            <Row
              key={p.id}
              mine
              title={p.preview || "Photos, no words"}
              who=""
              status="Sent. The wall will pick it up in a moment"
              onOpen={() => onOpen(p.id)}
            />
          ))}
        </ol>
      </div>

      {endedMine.length > 0 && (
        <ul className="mt-5">
          {endedMine.map((idea) => {
            const t = tickets[idea.id];
            const expired = (t?.state ?? idea.state) === "expired";
            return (
              <li key={idea.id}>
                <button type="button" onClick={() => onOpen(idea.id)} className="block min-h-12 w-full py-2 text-left">
                  <span className="text-lg leading-snug">{describe(idea)}</span>
                  <span className="text-rose mt-0.5 block text-base leading-snug">
                    {t?.note ?? (expired ? "The night ended before this one was made." : "This one couldn't be made. Your place has been freed.")}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}

      {played.length > 0 && (
        <details className="mt-5">
          <summary className="text-haze min-h-11 cursor-pointer py-2 text-base">Earlier tonight ({played.length})</summary>
          <ul>
            {[...played].reverse().map((idea) => (
              <li key={idea.id}>
                <button type="button" onClick={() => onOpen(idea.id)} className="block min-h-12 w-full py-2 text-left">
                  <span className={`text-lg leading-snug ${mine.has(idea.id) ? "text-beam" : ""}`}>{describe(idea)}</span>
                  <span className="text-haze block text-base">{idea.nickname}</span>
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
