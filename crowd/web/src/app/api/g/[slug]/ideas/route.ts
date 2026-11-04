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
    if (!body) throw new GuardError(400, "bad_request", "That request wasn't readable.");

    const prompt = typeof body.prompt === "string" ? body.prompt.trim() : "";
    const images = Array.isArray(body.images) ? body.images : [];
    if (!prompt && images.length === 0) {
      throw new GuardError(400, "empty", "Write something or add a photo.");
    }
    if (prompt.length > limits.prompt_max) {
      throw new GuardError(400, "too_long", `Keep it under ${limits.prompt_max} characters.`);
    }
    if (images.length > limits.max_images) {
      throw new GuardError(400, "too_many_images", `Send at most ${limits.max_images} photos.`);
    }
    if (!images.every((url) => isOurBlobUrl(url, slug))) {
      throw new GuardError(400, "bad_image", "One of those photos didn't come from this page.");
    }
    const nickname = cleanNickname(body.nickname);
    await assertNameFree(slug, device, nickname);

    const id = ulid();
    await db.insert(ideas).values({ id, gig: slug, device, nickname, prompt, images: images as string[] });
    return Response.json({ id }, { status: 201 });
  } catch (err) {
    if (err instanceof GuardError) return guardResponse(err);
    throw err;
  }
}
