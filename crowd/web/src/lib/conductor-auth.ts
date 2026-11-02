import { createHash, timingSafeEqual } from "node:crypto";

const digest = (s: string) => createHash("sha256").update(s).digest();

/** Null when the bearer token is right, otherwise the 401 to return. */
export function refuseWithoutToken(req: Request): Response | null {
  const given = req.headers.get("authorization")?.replace(/^Bearer\s+/i, "") ?? "";
  const want = process.env.CROWD_CONDUCTOR_TOKEN;
  if (want && timingSafeEqual(digest(given), digest(want))) return null;
  return Response.json({ error: "unauthorized" }, { status: 401 });
}
