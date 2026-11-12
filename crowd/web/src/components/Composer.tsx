"use client";

import { upload } from "@vercel/blob/client";
import { useEffect, useImperativeHandle, useRef, useState, type Ref } from "react";
import { ulid } from "ulid";
import type { CrowdState, Region } from "@/lib/contract";
import type { Strings } from "@/lib/i18n";
import { resizeForUpload } from "@/lib/image";
import { localDraft, localLastSent, saveLocalDraft, saveLocalLastSent } from "@/lib/local-store";
import { useT } from "./Strings";

function hintFrom(regions: Region[], t: Strings): string {
  if (regions.length >= 2) {
    const [from, to] = [regions[0].label, regions[regions.length - 1].label].map((l) => l.toLowerCase());
    return t.hint(from, to);
  }
  return t.hint(null, null);
}

export interface ComposerHandle {
  insert: (text: string) => void;
}

export function Composer({
  slug,
  gig,
  regions,
  name,
  serverNow,
  onSent,
  onNameTaken,
  handleRef,
}: {
  slug: string;
  gig: CrowdState["gig"];
  regions: Region[];
  name: string;
  serverNow: () => number;
  onSent: (id: string, preview: string) => void;
  /** Another phone sent under this name first: back to the name screen, the text kept. */
  onNameTaken: (message: string) => void;
  handleRef?: Ref<ComposerHandle>;
}) {
  const t = useT();
  const [text, setText] = useState(() => (typeof window === "undefined" ? "" : localDraft(slug)));
  const [files, setFiles] = useState<{ file: File; url: string }[]>([]);
  const [expanded, setExpanded] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastSent, setLastSent] = useState(0);
  const [sentCount, setSentCount] = useState(0);
  const area = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- localStorage only exists after hydration
    setLastSent(localLastSent(slug));
    const reset = () => setLastSent(0);
    window.addEventListener("crowd:cooldown-reset", reset);
    return () => window.removeEventListener("crowd:cooldown-reset", reset);
  }, [slug]);

  // Blur too: a textarea that keeps focus while collapsed never fires onFocus again, so the next tap wouldn't open it.
  function collapse() {
    area.current?.blur();
    setExpanded(false);
  }

  function insert(label: string) {
    setExpanded(true);
    const el = area.current;
    const start = el?.selectionStart ?? text.length;
    const end = el?.selectionEnd ?? text.length;
    const before = text.slice(0, start);
    const after = text.slice(end);
    const pad = before && !/\s$/.test(before) ? " " : "";
    const next = `${before}${pad}${label} ${after}`;
    setText(next);
    requestAnimationFrame(() => {
      const caret = before.length + pad.length + label.length + 1;
      area.current?.focus();
      area.current?.setSelectionRange(caret, caret);
    });
  }

  useImperativeHandle(handleRef, () => ({ insert }));

  function addFiles(list: FileList | null) {
    if (!list) return;
    setError(null);
    const room = gig.max_images - files.length;
    const added = Array.from(list).slice(0, Math.max(0, room));
    if (list.length > room) setError(t.maxPhotos(gig.max_images));
    setFiles((f) => [...f, ...added.map((file) => ({ file, url: URL.createObjectURL(file) }))]);
    setExpanded(true);
  }

  function removeFile(url: string) {
    URL.revokeObjectURL(url);
    setFiles((f) => f.filter((x) => x.url !== url));
  }

  const cooldownLeft = Math.max(0, Math.ceil((lastSent + gig.cooldown_s * 1000 - serverNow()) / 1000));
  const busy = progress !== null;
  const tooLong = text.length > gig.prompt_max;
  const canSend = !busy && cooldownLeft === 0 && !tooLong && (text.trim().length > 0 || files.length > 0);

  async function send() {
    if (!canSend) return;
    setError(null);
    try {
      const images: string[] = [];
      for (const [i, { file }] of files.entries()) {
        setProgress(t.shrinking(i + 1, files.length));
        const blob = await resizeForUpload(file, t);
        setProgress(t.uploading(i + 1, files.length));
        const ext = blob.type === "image/webp" ? "webp" : "jpg";
        const uploaded = await upload(`g/${slug}/ideas/${ulid()}.${ext}`, blob, {
          access: "public",
          handleUploadUrl: `/api/g/${slug}/upload`,
          contentType: blob.type,
        });
        images.push(uploaded.url);
      }
      setProgress(t.sending);
      const res = await fetch(`/api/g/${slug}/ideas`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: text, images, nickname: name }),
      });
      // A gateway error page isn't JSON: read it as no body, so the person gets the plain "send it again".
      const body = (await res.json().catch(() => ({}))) as {
        id?: string;
        error?: string;
        code?: string;
        retry_after_s?: number;
      };
      if (body.code === "name_taken") {
        saveLocalDraft(slug, text);
        onNameTaken(body.error ?? t.nameTaken);
        return;
      }
      if (!res.ok || !body.id) throw new Error(body.error ?? t.notThrough);

      const now = serverNow();
      saveLocalLastSent(slug, now);
      setLastSent(now);
      saveLocalDraft(slug, "");
      onSent(body.id, text.slice(0, 140));
      setSentCount((n) => n + 1);
      files.forEach((f) => URL.revokeObjectURL(f.url));
      setFiles([]);
      setText("");
      collapse();
    } catch (err) {
      // fetch's own network failure is a bare TypeError ("Load failed" on Safari): say what it means instead.
      setError(
        err instanceof TypeError
          ? t.noConnectionSend
          : (err as Error).message.replace(/^Vercel Blob:\s*/, ""),
      );
    } finally {
      setProgress(null);
    }
  }

  const sendLabel = progress ?? (cooldownLeft > 0 ? t.nextIn(cooldownLeft) : t.send);

  // Open and still empty, it says what it's for, so nobody misses that a photo is an idea too; otherwise just the icon.
  const photoButton = (
    <button
      type="button"
      aria-label={t.addPhotos}
      disabled={files.length >= gig.max_images}
      onClick={() => picker.current?.click()}
      className={`text-dim active:text-cyan flex h-11 shrink-0 items-center gap-2 rounded-lg disabled:opacity-40 ${
        expanded && files.length === 0 ? "px-2.5" : "w-11 justify-center"
      }`}
    >
      <svg aria-hidden viewBox="0 0 24 24" className="h-6 w-6 shrink-0" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
        <path d="M20 13v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h8" />
        <path d="m3 17 5-5 4 4 3-3 5 5" />
        <path d="M18.5 3v6M15.5 6h6" />
      </svg>
      {expanded && files.length === 0 && <span className="text-sm">{t.addPhoto}</span>}
    </button>
  );

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        void send();
      }}
      className="seam bg-void/85 sticky bottom-0 z-10 px-3 pt-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] backdrop-blur-md"
    >
      {/* Keyed by the count, so each send plays it once and nothing runs in between. */}
      {sentCount > 0 && <span key={sentCount} aria-hidden className="transmit" />}
      {error && (
        <p role="alert" className="text-alert mb-2 px-1 text-base">
          {error}
        </p>
      )}

      <input
        ref={picker}
        type="file"
        accept="image/*"
        multiple
        hidden
        data-testid="photo-input"
        onChange={(e) => {
          addFiles(e.target.files);
          e.target.value = "";
        }}
      />

      <div className="bg-panel border-edge focus-within:border-cyan/70 border transition-colors">
        {expanded && files.length > 0 && (
          <ul className="flex gap-2 overflow-x-auto px-2 pt-2">
            {files.map(({ url }) => (
              <li key={url} className="relative shrink-0">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={url} alt="" className="border-edge h-20 w-20 border object-cover" />
                <button
                  type="button"
                  aria-label={t.removePhoto}
                  onClick={() => removeFile(url)}
                  className="bg-void/90 text-ink absolute top-0 right-0 h-8 w-8 text-lg"
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
        )}

        <div className={expanded ? "" : "flex items-center pl-1"}>
          {!expanded && photoButton}
          <textarea
            ref={area}
            value={text}
            rows={expanded ? 3 : 1}
            maxLength={gig.prompt_max + 200}
            placeholder={expanded ? hintFrom(regions, t) : t.placeholder}
            aria-label={t.yourIdeaLabel}
            onFocus={() => setExpanded(true)}
            onChange={(e) => setText(e.target.value)}
            className={`placeholder:text-dim text-ink block min-w-0 resize-none bg-transparent py-3 text-base leading-snug focus:outline-none ${
              expanded ? "w-full px-3.5" : "flex-1 pr-3 pl-1"
            }`}
          />
        </div>

        {expanded && (
          <div className="flex min-h-11 items-center gap-1 px-1 pb-1">
            {photoButton}
          </div>
        )}
      </div>

      {expanded && (
        <>
          {tooLong && <p className="text-alert mt-2 px-1 text-sm">{t.keepUnder(gig.prompt_max)}</p>}
          <div className="mt-2 flex gap-2">
            <button
              type="submit"
              disabled={!canSend}
              className={`send-button hud min-h-13 min-w-0 flex-1 text-[0.875rem] font-bold tracking-[0.12em] ${busy ? "is-sending" : ""}`}
            >
              <span className="block truncate px-2">{sendLabel}</span>
            </button>
            <button
              type="button"
              aria-label={t.close}
              onClick={collapse}
              className="border-edge text-dim active:text-ink flex h-13 w-13 shrink-0 items-center justify-center border"
            >
              <svg aria-hidden viewBox="0 0 20 20" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <path d="m5 8 5 5 5-5" />
              </svg>
            </button>
          </div>
        </>
      )}
    </form>
  );
}
