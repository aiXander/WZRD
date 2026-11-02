import { createHmac, randomBytes, timingSafeEqual } from "node:crypto";
import { cookies } from "next/headers";

// The device id lives in a signed httpOnly cookie, used only on writes (D3). Never call this from
// the state route or the GET idea route: a Set-Cookie there stops the CDN caching them.

const COOKIE = "crowd_device";
const MAX_AGE_S = 60 * 60 * 24 * 60;

function sign(id: string): string {
  return createHmac("sha256", process.env.CROWD_COOKIE_SECRET!).update(id).digest("base64url");
}

function verify(value: string | undefined): string | null {
  if (!value) return null;
  const dot = value.lastIndexOf(".");
  if (dot < 1) return null;
  const id = value.slice(0, dot);
  const given = Buffer.from(value.slice(dot + 1));
  const want = Buffer.from(sign(id));
  return given.length === want.length && timingSafeEqual(given, want) ? id : null;
}

/** The caller's device id, if a valid cookie came with the request. */
export async function readDevice(): Promise<string | null> {
  return verify((await cookies()).get(COOKIE)?.value);
}

/** The caller's device id, creating and setting the cookie when it's missing (upload and ideas routes). */
export async function readOrCreateDevice(): Promise<string> {
  const jar = await cookies();
  const existing = verify(jar.get(COOKIE)?.value);
  if (existing) return existing;
  const id = randomBytes(16).toString("base64url");
  jar.set(COOKIE, `${id}.${sign(id)}`, {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: MAX_AGE_S,
  });
  return id;
}
