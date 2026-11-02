// Runs on the phone: shrink to max side 1920 and re-encode, which also strips GPS EXIF (D11).

const MAX_SIDE = 1920;
const QUALITY = 0.85;

function toBlob(canvas: HTMLCanvasElement, type: string): Promise<Blob | null> {
  return new Promise((resolve) => canvas.toBlob(resolve, type, QUALITY));
}

async function decode(file: Blob): Promise<HTMLImageElement> {
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.src = url;
  try {
    await img.decode();
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Safari's canvas.toBlob('image/webp') can hand back a PNG with no error, which would make uploads
 * huge. So trust the result's type, not the request: anything but WebP falls back to JPEG.
 */
export async function encodeForUpload(canvas: HTMLCanvasElement): Promise<Blob> {
  const webp = await toBlob(canvas, "image/webp");
  if (webp?.type === "image/webp") return webp;
  const jpeg = await toBlob(canvas, "image/jpeg");
  if (jpeg?.type === "image/jpeg") return jpeg;
  throw new Error("This browser couldn't prepare the photo.");
}

export async function resizeForUpload(file: File): Promise<Blob> {
  let img: HTMLImageElement;
  try {
    img = await decode(file);
  } catch {
    throw new Error(`Couldn't read ${file.name || "that photo"}. Try a JPEG or a screenshot of it.`);
  }
  const scale = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("This browser couldn't prepare the photo.");
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  return encodeForUpload(canvas);
}
