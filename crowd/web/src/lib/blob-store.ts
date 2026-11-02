// The public host of this project's Blob store, read from the store's token
// (vercel_blob_rw_<storeId>_<secret>). An idea's image must live there, under g/<slug>/ (D11).

function storeHost(): string {
  const storeId = process.env.BLOB_READ_WRITE_TOKEN?.split("_")[3];
  if (!storeId) throw new Error("BLOB_READ_WRITE_TOKEN is missing or not a read-write token");
  return `${storeId.toLowerCase()}.public.blob.vercel-storage.com`;
}

export function isOurBlobUrl(raw: unknown, slug: string): boolean {
  if (typeof raw !== "string") return false;
  try {
    const url = new URL(raw);
    return url.protocol === "https:" && url.host === storeHost() && url.pathname.startsWith(`/g/${slug}/`);
  } catch {
    return false;
  }
}
