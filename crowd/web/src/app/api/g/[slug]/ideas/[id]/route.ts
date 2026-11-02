import { and, eq } from "drizzle-orm";
import { db, ideas, ideaState } from "@/db";
import { NOT_WITHDRAWABLE, type IdeaDetail, type IdeaStateName } from "@/lib/contract";
import { readDevice } from "@/lib/device";

const CACHE = { "Cache-Control": "public, s-maxage=60" };

async function load(slug: string, id: string) {
  const [row] = await db
    .select({ idea: ideas, state: ideaState })
    .from(ideas)
    .leftJoin(ideaState, eq(ideaState.id, ideas.id))
    .where(and(eq(ideas.id, id), eq(ideas.gig, slug)));
  return row ?? null;
}

// Cached and public: no cookie, and never the device id.
export async function GET(_req: Request, ctx: RouteContext<"/api/g/[slug]/ideas/[id]">) {
  const { slug, id } = await ctx.params;
  const row = await load(slug, id);
  if (!row || row.idea.withdrawnAt) return Response.json({ error: "no such idea" }, { status: 404, headers: CACHE });
  const detail: IdeaDetail = {
    id: row.idea.id,
    nickname: row.idea.nickname,
    prompt: row.idea.prompt,
    images: row.idea.images,
    created_at: row.idea.createdAt.toISOString(),
    state: (row.state?.state ?? "submitted") as IdeaStateName,
    title: row.state?.title ?? null,
    note: row.state?.note ?? null,
    stills: row.state?.stills ?? [],
  };
  return Response.json(detail, { headers: CACHE });
}

// Withdraw: own ideas only, refused once on the wall. The Conductor learns of it on the next sync.
export async function DELETE(_req: Request, ctx: RouteContext<"/api/g/[slug]/ideas/[id]">) {
  const { slug, id } = await ctx.params;
  const row = await load(slug, id);
  if (!row) return Response.json({ error: "no such idea" }, { status: 404 });

  const device = await readDevice();
  if (!device || device !== row.idea.device) {
    return Response.json({ error: "Only the phone that sent an idea can withdraw it.", code: "not_yours" }, { status: 403 });
  }
  const state = (row.state?.state ?? "submitted") as IdeaStateName;
  if (NOT_WITHDRAWABLE.includes(state)) {
    return Response.json({ error: "Too late to withdraw this one.", code: "too_late", state }, { status: 409 });
  }
  if (!row.idea.withdrawnAt) {
    await db.update(ideas).set({ withdrawnAt: new Date() }).where(eq(ideas.id, id));
  }
  return Response.json({ ok: true });
}
