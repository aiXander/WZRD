import { eq } from "drizzle-orm";
import { db, gigs } from "@/db";
import { refuseWithoutToken } from "@/lib/conductor-auth";
import { GIG_STATES, type GigPublic, type GigState, type Region } from "@/lib/contract";

interface GigBody {
  gig?: string;
  public?: GigPublic;
  regions?: Region[];
  map_url?: string;
  state?: GigState;
}

// Two callers, both partial: `crowd gig push` sends `public` (D4), and the Conductor's surface kit sends
// `regions` + `map_url` at gig start (D6). The first creates the row; only what's sent changes. A new gig starts
// `before`, and state changes only when sent, so a re-push mid-show can't close anything.
export async function POST(req: Request) {
  const refused = refuseWithoutToken(req);
  if (refused) return refused;

  const body = (await req.json().catch(() => null)) as GigBody | null;
  if (!body || typeof body.gig !== "string" || !/^[a-z0-9-]{1,64}$/.test(body.gig)) {
    return Response.json({ error: "gig must be a lowercase slug" }, { status: 400 });
  }
  if (body.state !== undefined && !GIG_STATES.includes(body.state)) {
    return Response.json({ error: `state must be one of ${GIG_STATES.join(", ")}` }, { status: 400 });
  }
  if (body.public !== undefined && typeof body.public?.title !== "string") {
    return Response.json({ error: "public.title is required" }, { status: 400 });
  }

  const changes = {
    ...(body.public !== undefined ? { public: body.public } : {}),
    ...(body.regions !== undefined ? { regions: body.regions } : {}),
    ...(body.map_url !== undefined ? { mapUrl: body.map_url } : {}),
    ...(body.state !== undefined ? { state: body.state } : {}),
  };

  if (!body.public) {
    if (Object.keys(changes).length === 0) return Response.json({ error: "nothing to change" }, { status: 400 });
    const [row] = await db
      .update(gigs)
      .set(changes)
      .where(eq(gigs.slug, body.gig))
      .returning({ slug: gigs.slug, state: gigs.state });
    if (!row) return Response.json({ error: "no such gig; run gig push first" }, { status: 404 });
    return Response.json({ gig: row.slug, state: row.state });
  }

  const [row] = await db
    .insert(gigs)
    .values({ slug: body.gig, public: body.public, ...changes })
    .onConflictDoUpdate({ target: gigs.slug, set: changes })
    .returning({ slug: gigs.slug, state: gigs.state });
  return Response.json({ gig: row.slug, state: row.state });
}
