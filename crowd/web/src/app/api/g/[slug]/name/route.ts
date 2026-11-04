import { eq } from "drizzle-orm";
import { db, gigs } from "@/db";
import { readOrCreateDevice } from "@/lib/device";
import { GuardError, guardResponse } from "@/lib/guards";
import { assertNameFree, cleanNickname } from "@/lib/names";

/** The name screen's check: `{ name }` is free for this phone, or a 409 `name_taken`. Reserves nothing. */
export async function POST(req: Request, ctx: RouteContext<"/api/g/[slug]/name">) {
  const { slug } = await ctx.params;
  const device = await readOrCreateDevice();
  try {
    const body = (await req.json().catch(() => null)) as { name?: unknown } | null;
    if (typeof body?.name !== "string" || !body.name.trim()) throw new GuardError(400, "empty", "Type a name.");
    const name = cleanNickname(body.name);
    const [gig] = await db.select({ slug: gigs.slug }).from(gigs).where(eq(gigs.slug, slug));
    if (!gig) throw new GuardError(404, "no_gig", "This show doesn't exist.");
    await assertNameFree(slug, device, name);
    return Response.json({ ok: true, name });
  } catch (err) {
    if (err instanceof GuardError) return guardResponse(err);
    throw err;
  }
}
