import { and, eq, isNull, sql } from "drizzle-orm";
import { db, gigs, ideas, ideaState } from "@/db";
import { GIG_DEFAULTS, type GigPublic } from "./contract";
import { langOf, strings, type Strings } from "./i18n";

export class GuardError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public extra: Record<string, unknown> = {},
  ) {
    super(message);
  }
}

export function guardResponse(err: GuardError): Response {
  return Response.json({ error: err.message, code: err.code, ...err.extra }, { status: err.status });
}

export interface SendLimits {
  max_images: number;
  prompt_max: number;
  /** A collect gig: one phone may send any number of drawings, for any number of children. */
  collect: boolean;
  /** The gig's words, for the caller's own refusals. */
  t: Strings;
}

/** The guard shared by the upload and ideas routes (D11): gig open, not banned, cooldown, max_waiting. */
export async function assertCanSend(slug: string, device: string): Promise<SendLimits> {
  const [gig] = await db
    .select({ state: gigs.state, public: gigs.public, banned: gigs.banned })
    .from(gigs)
    .where(eq(gigs.slug, slug));
  if (!gig) throw new GuardError(404, "no_gig", strings("en").err.noGig);
  const t = strings(langOf(gig.public));
  if (gig.state !== "open") throw new GuardError(409, "not_open", t.err.notOpen);
  if (gig.banned.includes(device)) throw new GuardError(403, "banned", t.err.banned);

  const pub: GigPublic = gig.public;
  const limits: SendLimits = {
    max_images: pub.max_images ?? GIG_DEFAULTS.max_images,
    prompt_max: pub.prompt_max ?? GIG_DEFAULTS.prompt_max,
    collect: pub.mode === "collect",
    t,
  };
  // Cooldown and max_waiting share out a live wall. Nothing plays here, so "waiting" would only ever grow.
  if (limits.collect) return limits;

  const cooldown = pub.cooldown_s ?? GIG_DEFAULTS.cooldown_s;
  const maxWaiting = pub.max_waiting ?? GIG_DEFAULTS.max_waiting;

  // Withdrawn ideas don't count for either limit: withdrawing frees the place and resets the cooldown (D3).
  const [usage] = await db
    .select({
      since_last_s: sql<number | null>`extract(epoch from now() - max(${ideas.createdAt}))::float8`,
      waiting: sql<number>`count(*) filter (where ${ideaState.id} is null or ${ideaState.state} = 'waiting')::int`,
    })
    .from(ideas)
    .leftJoin(ideaState, eq(ideaState.id, ideas.id))
    .where(and(eq(ideas.gig, slug), eq(ideas.device, device), isNull(ideas.withdrawnAt)));

  if (usage.since_last_s !== null && usage.since_last_s < cooldown) {
    const retry = Math.ceil(cooldown - usage.since_last_s);
    throw new GuardError(429, "cooldown", t.err.cooldown(retry), { retry_after_s: retry });
  }
  if (usage.waiting >= maxWaiting) {
    throw new GuardError(429, "max_waiting", t.err.maxWaiting(maxWaiting));
  }
  return limits;
}
