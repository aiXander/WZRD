import { and, asc, eq, inArray, isNotNull, isNull, notInArray, or, sql } from "drizzle-orm";
import { db, gigs, ideas, ideaState } from "@/db";
import { refuseWithoutToken } from "@/lib/conductor-auth";
import { GIG_STATES, NOT_WITHDRAWABLE, type GigState, type Snapshot } from "@/lib/contract";

interface Update {
  id: string;
  state: string;
  note?: string | null;
  title?: string | null;
  stills?: string[] | null;
}

interface SyncBody {
  gig?: string;
  updates?: Update[];
  snapshot?: Snapshot;
  gig_state?: GigState;
  banned?: string[];
}

/** Several updates for one idea in a sync would make a single upsert fail: later fields win. */
function mergeById(updates: Update[]): Update[] {
  const byId = new Map<string, Update>();
  for (const u of updates) {
    if (typeof u?.id !== "string" || typeof u?.state !== "string") continue;
    const defined = Object.fromEntries(Object.entries(u).filter(([, v]) => v !== undefined));
    byId.set(u.id, { ...byId.get(u.id), ...defined } as Update);
  }
  return [...byId.values()];
}

// One idempotent call both ways, every ~2 s, doubling as a heartbeat. No cursor: an idea with no
// idea_state row counts as new and is sent again until the Conductor returns a state for it, so a
// lost response can't lose an idea (D11).
export async function POST(req: Request) {
  const refused = refuseWithoutToken(req);
  if (refused) return refused;

  const body = (await req.json().catch(() => null)) as SyncBody | null;
  const slug = body?.gig;
  if (!body || typeof slug !== "string") return Response.json({ error: "gig is required" }, { status: 400 });
  if (body.gig_state !== undefined && !GIG_STATES.includes(body.gig_state)) {
    return Response.json({ error: `gig_state must be one of ${GIG_STATES.join(", ")}` }, { status: 400 });
  }

  const [gig] = await db.select({ slug: gigs.slug }).from(gigs).where(eq(gigs.slug, slug));
  if (!gig) return Response.json({ error: "no such gig; run gig push first" }, { status: 404 });

  // An id this gig doesn't hold (a purge, a local fixture) is dropped, so it can't fail the heartbeat.
  const updates = mergeById(body.updates ?? []);
  if (updates.length > 0) {
    const known = await db
      .select({ id: ideas.id })
      .from(ideas)
      .where(and(eq(ideas.gig, slug), inArray(ideas.id, updates.map((u) => u.id))));
    const knownIds = new Set(known.map((k) => k.id));
    const rows = updates
      .filter((u) => knownIds.has(u.id))
      .map((u) => ({
        id: u.id,
        state: u.state,
        note: u.note ?? null,
        title: u.title ?? null,
        stills: u.stills ?? null,
        updatedAt: new Date(),
      }));
    if (rows.length > 0) {
      await db
        .insert(ideaState)
        .values(rows)
        .onConflictDoUpdate({
          target: ideaState.id,
          set: {
            state: sql`excluded.state`,
            note: sql`coalesce(excluded.note, ${ideaState.note})`,
            title: sql`coalesce(excluded.title, ${ideaState.title})`,
            stills: sql`coalesce(excluded.stills, ${ideaState.stills})`,
            updatedAt: sql`excluded.updated_at`,
          },
        });
    }
  }

  const [after] = await db
    .update(gigs)
    .set({
      snapshotAt: sql`now()`,
      ...(body.snapshot !== undefined ? { snapshot: body.snapshot } : {}),
      ...(body.gig_state !== undefined ? { state: body.gig_state } : {}),
      ...(body.banned !== undefined ? { banned: body.banned } : {}),
    })
    .where(eq(gigs.slug, slug))
    .returning({ state: gigs.state });

  const fresh = await db
    .select({
      id: ideas.id,
      device: ideas.device,
      nickname: ideas.nickname,
      prompt: ideas.prompt,
      images: ideas.images,
      created_at: ideas.createdAt,
    })
    .from(ideas)
    .leftJoin(ideaState, eq(ideaState.id, ideas.id))
    .where(and(eq(ideas.gig, slug), isNull(ideaState.id), isNull(ideas.withdrawnAt)))
    .orderBy(asc(ideas.createdAt));

  // Repeated until the Conductor answers, whether or not it ever saw the idea: `withdrawn`, or a state past
  // `ready` when the withdraw came too late (the piece stays on the wall).
  const gone = await db
    .select({ id: ideas.id })
    .from(ideas)
    .leftJoin(ideaState, eq(ideaState.id, ideas.id))
    .where(
      and(
        eq(ideas.gig, slug),
        isNotNull(ideas.withdrawnAt),
        or(isNull(ideaState.id), notInArray(ideaState.state, NOT_WITHDRAWABLE)),
      ),
    );

  return Response.json({
    new_ideas: fresh.map((i) => ({ ...i, created_at: i.created_at.toISOString() })),
    withdrawn: gone.map((g) => g.id),
    gig: { state: after.state },
  });
}
