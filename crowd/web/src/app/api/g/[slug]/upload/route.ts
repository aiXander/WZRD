import { handleUpload, type HandleUploadBody } from "@vercel/blob/client";
import { UPLOAD_MAX_BYTES, UPLOAD_TYPES } from "@/lib/contract";
import { readOrCreateDevice } from "@/lib/device";
import { assertCanSend, GuardError, guardResponse } from "@/lib/guards";

const TOKEN_LIFETIME_MS = 10 * 60 * 1000;

export async function POST(req: Request, ctx: RouteContext<"/api/g/[slug]/upload">) {
  const { slug } = await ctx.params;
  const device = await readOrCreateDevice();
  try {
    const body = (await req.json()) as HandleUploadBody;
    // No onUploadCompleted: it doesn't run on localhost, and POST ideas does the real work (D11).
    const result = await handleUpload({
      body,
      request: req,
      onBeforeGenerateToken: async (pathname) => {
        await assertCanSend(slug, device);
        if (!pathname.startsWith(`g/${slug}/`) || pathname.includes("..")) {
          throw new GuardError(400, "bad_path", "Uploads must stay inside this show.");
        }
        return {
          allowedContentTypes: UPLOAD_TYPES,
          maximumSizeInBytes: UPLOAD_MAX_BYTES,
          addRandomSuffix: true,
          validUntil: Date.now() + TOKEN_LIFETIME_MS,
        };
      },
    });
    return Response.json(result);
  } catch (err) {
    if (err instanceof GuardError) return guardResponse(err);
    return Response.json({ error: (err as Error).message }, { status: 400 });
  }
}
