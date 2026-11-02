import { del, list } from "@vercel/blob";
import { eq } from "drizzle-orm";
import { db, gigs } from "@/db";
import { refuseWithoutToken } from "@/lib/conductor-auth";

// `crowd gig purge <slug>`: every blob under g/<slug>/ and every row of the gig (rows cascade).
export async function POST(req: Request) {
  const refused = refuseWithoutToken(req);
  if (refused) return refused;

  const body = (await req.json().catch(() => null)) as { gig?: unknown } | null;
  const gig = body?.gig;
  if (typeof gig !== "string" || !/^[a-z0-9-]{1,64}$/.test(gig)) {
    return Response.json({ error: "gig is required" }, { status: 400 });
  }

  let blobs = 0;
  let cursor: string | undefined;
  do {
    const page = await list({ prefix: `g/${gig}/`, cursor, limit: 500 });
    if (page.blobs.length > 0) {
      await del(page.blobs.map((b) => b.url));
      blobs += page.blobs.length;
    }
    cursor = page.cursor;
  } while (cursor);

  const removed = await db.delete(gigs).where(eq(gigs.slug, gig)).returning({ slug: gigs.slug });
  return Response.json({ ok: true, blobs, gig_removed: removed.length > 0 });
}
