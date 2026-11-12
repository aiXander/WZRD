import { and, asc, eq, sql } from "drizzle-orm";
import { db, ideas } from "@/db";
import { GuardError } from "./guards";
import type { Strings } from "./i18n";
import { NICKNAME_MAX, NO_NAME } from "./names-shared";


/**
 * A name belongs to the first phone that sent an idea under it in this gig (case and spaces ignored).
 * Throws when another phone owns it. Not reserved at the name screen: two phones that both pick
 * "Xander" before either sends find out on their first send, and the later one is asked to rename.
 */
export async function assertNameFree(slug: string, device: string, nickname: string, t: Strings): Promise<void> {
  if (nickname === NO_NAME) return;
  const [owner] = await db
    .select({ device: ideas.device })
    .from(ideas)
    .where(and(eq(ideas.gig, slug), sql`lower(trim(${ideas.nickname})) = lower(${nickname})`))
    .orderBy(asc(ideas.createdAt))
    .limit(1);
  if (owner && owner.device !== device) {
    throw new GuardError(409, "name_taken", t.err.nameTaken(nickname));
  }
}

/** A sent nickname as stored: trimmed, inner spaces collapsed, capped. */
export function cleanNickname(raw: unknown): string {
  const name = typeof raw === "string" ? raw.trim().replace(/\s+/g, " ").slice(0, NICKNAME_MAX) : "";
  return name || NO_NAME;
}
