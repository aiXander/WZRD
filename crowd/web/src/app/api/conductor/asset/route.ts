import { put } from "@vercel/blob";
import { refuseWithoutToken } from "@/lib/conductor-auth";
import { UPLOAD_TYPES } from "@/lib/contract";

const MAX_BYTES = 4 * 1024 * 1024; // Under Vercel's 4.5 MB body limit.

// One image (a still, the region map). Multipart: `gig`, `file`. Returns { url }.
export async function POST(req: Request) {
  const refused = refuseWithoutToken(req);
  if (refused) return refused;

  const form = await req.formData().catch(() => null);
  const gig = form?.get("gig");
  const file = form?.get("file");
  if (typeof gig !== "string" || !/^[a-z0-9-]{1,64}$/.test(gig) || !(file instanceof File)) {
    return Response.json({ error: "multipart fields `gig` and `file` are required" }, { status: 400 });
  }
  if (!UPLOAD_TYPES.includes(file.type)) {
    return Response.json({ error: `file type must be one of ${UPLOAD_TYPES.join(", ")}` }, { status: 415 });
  }
  if (file.size > MAX_BYTES) {
    return Response.json({ error: "file is over 4 MB" }, { status: 413 });
  }
  const name = (file.name || "asset").replace(/[^A-Za-z0-9._-]/g, "_");
  const blob = await put(`g/${gig}/assets/${name}`, file, {
    access: "public",
    addRandomSuffix: true,
    contentType: file.type,
  });
  return Response.json({ url: blob.url });
}
