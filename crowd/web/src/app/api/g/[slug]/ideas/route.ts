import { ulid } from "ulid";
import { db, ideas } from "@/db";
import { isOurBlobUrl } from "@/lib/blob-store";
import { readOrCreateDevice } from "@/lib/device";
import { assertCanSend, GuardError, guardResponse } from "@/lib/guards";
import { assertNameFree, cleanNickname } from "@/lib/names";

export async function POST(req: Request, ctx: RouteContext<"/api/g/[slug]/ideas">) {
  const { slug } = await ctx.params;
  const device = await readOrCreateDevice();
  try {
    const limits = await assertCanSend(slug, device);

    const body = (await req.json().catch(() => null)) as {
      prompt?: unknown;
      images?: unknown;
      nickname?: unknown;
    } | null;
    if (!body) throw new GuardError(400, "bad_request", limits.t.err.unreadable);

    const prompt = typeof body.prompt === "string" ? body.prompt.trim() : "";
    const images = Array.isArray(body.images) ? body.images : [];
    if (!prompt && images.length === 0) {
      throw new GuardError(400, "empty", limits.t.err.empty);
    }
    if (prompt.length > limits.prompt_max) {
      throw new GuardError(400, "too_long", limits.t.err.tooLong(limits.prompt_max));
    }
    if (images.length > limits.max_images) {
      throw new GuardError(400, "too_many_images", limits.t.err.tooManyImages(limits.max_images));
    }
    if (!images.every((url) => isOurBlobUrl(url, slug))) {
      throw new GuardError(400, "bad_image", limits.t.err.badImage);
    }
    const nickname = cleanNickname(body.nickname);
    await assertNameFree(slug, device, nickname, limits.t);

    const id = ulid();
    await db.insert(ideas).values({ id, gig: slug, device, nickname, prompt, images: images as string[] });
    return Response.json({ id }, { status: 201 });
  } catch (err) {
    if (err instanceof GuardError) return guardResponse(err);
    throw err;
  }
}
