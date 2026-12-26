import { asc, eq, isNull, and, sql } from "drizzle-orm";
import { db, gigs, ideas, ideaState } from "@/db";
import { langOf } from "./i18n";
import { GIG_DEFAULTS, type CrowdState, type GigState, type IdeaStateName } from "./contract";

const PREVIEW_CHARS = 140;
const MAX_LISTED_IDEAS = 500;

/** One cached row plus new submissions (D2). No per-device read anywhere in here. */
export async function buildState(slug: string): Promise<CrowdState | null> {
  const [gig] = await db.select().from(gigs).where(eq(gigs.slug, slug));
  if (!gig) return null;

  const pub = gig.public;
  const collect = pub.mode === "collect";
  const closed = gig.state === "closed";
  // A collect gig lists nothing: its names and drawings are for the maker of the show, not for whoever has the link.
  const rows = collect ? [] : await db
    .select({
      id: ideas.id,
      nickname: ideas.nickname,
      preview: sql<string>`left(${ideas.prompt}, ${PREVIEW_CHARS})`,
      state: ideaState.state,
      title: ideaState.title,
      stills: ideaState.stills,
    })
    .from(ideas)
    .leftJoin(ideaState, eq(ideaState.id, ideas.id))
    .where(and(eq(ideas.gig, slug), isNull(ideas.withdrawnAt)))
    .orderBy(asc(ideas.createdAt))
    .limit(MAX_LISTED_IDEAS);

  return {
    server_now: new Date().toISOString(),
    last_sync_at: gig.snapshotAt?.toISOString() ?? null,
    gig: {
      state: gig.state as GigState,
      title: pub.title,
      mode: collect ? "collect" : "live",
      moved_to: pub.moved_to ?? null,
      lang: langOf(pub),
      text: pub.text ?? {},
      starts_at: pub.starts_at ?? null,
      ends_at: pub.ends_at ?? null,
      cooldown_s: pub.cooldown_s ?? GIG_DEFAULTS.cooldown_s,
      max_waiting: pub.max_waiting ?? GIG_DEFAULTS.max_waiting,
      max_images: pub.max_images ?? GIG_DEFAULTS.max_images,
      prompt_max: pub.prompt_max ?? GIG_DEFAULTS.prompt_max,
    },
    regions: gig.regions,
    map_url: gig.mapUrl,
    last_call: gig.snapshot?.last_call === true,
    wall: {
      now: gig.snapshot?.wall?.now ?? null,
      next: gig.snapshot?.wall?.next ?? [],
    },
    tickets: gig.snapshot?.tickets ?? {},
    ideas: rows.map((r) => ({
      id: r.id,
      nickname: r.nickname,
      preview: r.preview,
      state: (r.state ?? "submitted") as IdeaStateName,
      title: r.title,
      ...(closed ? { stills: r.stills ?? [] } : {}),
    })),
  };
}
