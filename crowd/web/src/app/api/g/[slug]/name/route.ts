import { eq } from "drizzle-orm";
import { db, gigs } from "@/db";
import { readOrCreateDevice } from "@/lib/device";
import { GuardError, guardResponse } from "@/lib/guards";
import { langOf, strings } from "@/lib/i18n";
import { assertNameFree, cleanNickname } from "@/lib/names";

/** The name screen's check: `{ name }` is free for this phone, or a 409 `name_taken`. Reserves nothing. */
export async function POST(req: Request, ctx: RouteContext<"/api/g/[slug]/name">) {
  const { slug } = await ctx.params;
  const device = await readOrCreateDevice();
  try {
    const body = (await req.json().catch(() => null)) as { name?: unknown } | null;
    const [gig] = await db.select({ public: gigs.public }).from(gigs).where(eq(gigs.slug, slug));
    if (!gig) throw new GuardError(404, "no_gig", strings("en").err.noGig);
    const t = strings(langOf(gig.public));
    if (typeof body?.name !== "string" || !body.name.trim()) throw new GuardError(400, "empty", t.err.typeName);
    const name = cleanNickname(body.name);
    await assertNameFree(slug, device, name, t);
    return Response.json({ ok: true, name });
  } catch (err) {
    if (err instanceof GuardError) return guardResponse(err);
    throw err;
  }
}
