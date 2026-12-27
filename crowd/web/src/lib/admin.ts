import { createHmac, timingSafeEqual } from "node:crypto";
import { list } from "@vercel/blob";
import { and, desc, eq, isNull } from "drizzle-orm";
import { db, gigs, ideas } from "@/db";

// The hidden page with everything a collect gig took in. Its address is the only lock (Xander's choice, no password), so
// it holds 144 bits derived from a server secret, and nothing in this public repo or on any page may link to it.

function adminKey(slug: string): string {
  return createHmac("sha256", process.env.CROWD_COOKIE_SECRET!).update(`admin:${slug}`).digest("base64url").slice(0, 24);
}

const LIGHT = /\/light_([0-9A-Z]{26})(?:_([a-z]+))?-[^/]*\.webp$/; // twin: push_lights in crowd/conductor/crowd_conductor/sync.py

/** What each drawing's strokes became and where its film stands, by idea id: the newest `crowd gig lights` sent. */
async function lights(slug: string): Promise<Map<string, { url: string; at: Date; status?: string }>> {
  const newest = new Map<string, { url: string; at: Date; status?: string }>();
  let cursor: string | undefined;
  do {
    const page = await list({ prefix: `g/${slug}/assets/light_`, cursor });
    for (const blob of page.blobs) {
      const [, id, status] = LIGHT.exec(blob.pathname) ?? [];
      if (id && !(newest.get(id)?.at! > blob.uploadedAt)) newest.set(id, { url: blob.url, at: blob.uploadedAt, status });
    }
    cursor = page.cursor;
  } while (cursor);
  return newest;
}

/** Null for a wrong key or a gig that doesn't collect drawings. */
export async function drawingsFor(slug: string, key: string) {
  const given = Buffer.from(key);
  const want = Buffer.from(adminKey(slug));
  if (given.length !== want.length || !timingSafeEqual(given, want)) return null;
  const [gig] = await db.select({ public: gigs.public }).from(gigs).where(eq(gigs.slug, slug));
  if (gig?.public.mode !== "collect") return null;
  const [rows, light] = await Promise.all([
    db.select().from(ideas).where(and(eq(ideas.gig, slug), isNull(ideas.withdrawnAt))).orderBy(desc(ideas.createdAt)),
    lights(slug),
  ]);
  return rows.map((r) => ({ id: r.id, name: r.nickname, words: r.prompt, at: r.createdAt, photo: r.images[0], light: light.get(r.id)?.url, status: light.get(r.id)?.status }));
}
