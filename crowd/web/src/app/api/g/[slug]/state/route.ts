import { buildState } from "@/lib/state";

// Every phone polls this. It must never set or read a cookie: a Set-Cookie stops the CDN caching it,
// and the database then takes every poll (D11). Nothing here may import from lib/device.
const CACHE = { "Cache-Control": "public, s-maxage=2, stale-while-revalidate=4" };

export async function GET(_req: Request, ctx: RouteContext<"/api/g/[slug]/state">) {
  const { slug } = await ctx.params;
  const state = await buildState(slug);
  if (!state) return Response.json({ error: "no such gig" }, { status: 404, headers: CACHE });
  return Response.json(state, { headers: CACHE });
}
