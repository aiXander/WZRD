"use client";

import { upload } from "@vercel/blob/client";
import { useEffect, useImperativeHandle, useRef, useState, type Ref } from "react";
import { ulid } from "ulid";
import type { CrowdState, Region } from "@/lib/contract";
import { randomNickname } from "@/lib/format";
import { resizeForUpload } from "@/lib/image";
import { localLastSent, localNickname, saveLocalLastSent, saveLocalNickname } from "@/lib/local-store";
import { RegionChips } from "./RegionMap";

function hintFrom(regions: Region[]): string {
  if (regions.length >= 3) {
    const [a, b, c] = [regions[0].label, regions[Math.floor(regions.length / 2)].label, regions[regions.length - 1].label];
    return `The tiger starts at ${a}, walks down to ${b} and jumps to ${c}`;
  }
  return "A tiger walks across the wall and jumps through the door";
}

export interface ComposerHandle {
  insert: (text: string) => void;
}

export function Composer({
  slug,
  gig,
  regions,
  serverNow,
  onSent,
  handleRef,
}: {
  slug: string;
  gig: CrowdState["gig"];
  regions: Region[];
  serverNow: () => number;
  onSent: (id: string, preview: string) => void;
  handleRef?: Ref<ComposerHandle>;
}) {
  const [text, setText] = useState("");
  const [files, setFiles] = useState<{ file: File; url: string }[]>([]);
  const [expanded, setExpanded] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nickname, setNickname] = useState("");
  const [editingName, setEditingName] = useState(false);
  const [lastSent, setLastSent] = useState(0);
  const area = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const saved = localNickname(slug);
    const name = saved ?? randomNickname();
    if (!saved) saveLocalNickname(slug, name);
    // eslint-disable-next-line react-hooks/set-state-in-effect -- localStorage only exists after hydration
    setNickname(name);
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
    if (list.length > room) setError(`You can send ${gig.max_images} photos at most.`);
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
        const label = files.length > 1 ? `photo ${i + 1} of ${files.length}` : "your photo";
        setProgress(`Shrinking ${label}`);
        const blob = await resizeForUpload(file);
        setProgress(`Uploading ${label}`);
        const ext = blob.type === "image/webp" ? "webp" : "jpg";
        const uploaded = await upload(`g/${slug}/ideas/${ulid()}.${ext}`, blob, {
          access: "public",
          handleUploadUrl: `/api/g/${slug}/upload`,
          contentType: blob.type,
        });
        images.push(uploaded.url);
      }
      setProgress("Sending");
      const res = await fetch(`/api/g/${slug}/ideas`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: text, images, nickname }),
      });
      const body = (await res.json()) as { id?: string; error?: string; retry_after_s?: number };
      if (!res.ok || !body.id) throw new Error(body.error ?? "The idea didn't go through. Send it again.");

      const now = serverNow();
      saveLocalLastSent(slug, now);
      setLastSent(now);
      onSent(body.id, text.slice(0, 140));
      files.forEach((f) => URL.revokeObjectURL(f.url));
      setFiles([]);
      setText("");
      collapse();
    } catch (err) {
      setError((err as Error).message.replace(/^Vercel Blob:\s*/, ""));
    } finally {
      setProgress(null);
    }
  }

  const sendLabel = progress ?? (cooldownLeft > 0 ? `Next idea in ${cooldownLeft} s` : "Send to the wall");

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        void send();
      }}
      className="bg-night border-line sticky bottom-0 z-10 border-t px-4 pt-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]"
    >
      {error && (
        <p role="alert" className="text-rose mb-2 text-base">
          {error}
        </p>
      )}

      {expanded && (
        <>
          {files.length > 0 && (
            <ul className="mb-2 flex gap-2 overflow-x-auto">
              {files.map(({ url }) => (
                <li key={url} className="relative shrink-0">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={url} alt="" className="h-20 w-20 rounded-sm object-cover" />
                  <button
                    type="button"
                    aria-label="Remove this photo"
                    onClick={() => removeFile(url)}
                    className="bg-night/90 absolute top-0 right-0 h-8 w-8 rounded-sm text-lg"
                  >
                    ×
                  </button>
                </li>
              ))}
            </ul>
          )}
          <div className="mb-2">
            <RegionChips regions={regions} onPick={insert} />
          </div>
        </>
      )}

      {/* Collapsed: + beside a one-line field. Expanded: field on top, + beside Send, so all of it fits above a phone keyboard. */}
      <div className={`flex flex-wrap gap-2 ${expanded ? "" : "items-end"}`}>
        <textarea
          ref={area}
          value={text}
          rows={expanded ? 3 : 1}
          maxLength={gig.prompt_max + 200}
          placeholder={expanded ? hintFrom(regions) : "Send the wall an idea"}
          aria-label="Your idea"
          onFocus={() => setExpanded(true)}
          onChange={(e) => setText(e.target.value)}
          className={`bg-dusk placeholder:text-haze order-2 min-h-12 resize-none rounded-sm px-3 py-3 text-base leading-snug focus:outline-none ${
            expanded ? "order-1 w-full" : "min-w-0 flex-1"
          }`}
        />
        <button
          type="button"
          aria-label="Add photos"
          disabled={files.length >= gig.max_images}
          onClick={() => picker.current?.click()}
          className={`border-line text-stone h-13 w-13 shrink-0 rounded-sm border text-2xl leading-none disabled:opacity-40 ${
            expanded ? "order-2" : "order-1"
          }`}
        >
          +
        </button>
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
        {expanded && (
          <button
            type="submit"
            disabled={!canSend}
            className="bg-beam text-night disabled:bg-dusk disabled:text-haze order-3 min-h-13 min-w-0 flex-1 rounded-sm text-lg font-bold"
          >
            {sendLabel}
          </button>
        )}
      </div>

      {expanded && (
        <>
          {tooLong && <p className="text-rose mt-2 text-sm">Keep it under {gig.prompt_max} characters.</p>}
          <div className="text-haze mt-1 flex min-h-10 items-center justify-between gap-3 text-sm">
            {editingName ? (
              <input
                autoFocus
                value={nickname}
                maxLength={40}
                aria-label="Your name on the queue"
                onChange={(e) => setNickname(e.target.value)}
                onBlur={() => {
                  const name = nickname.trim() || randomNickname();
                  setNickname(name);
                  saveLocalNickname(slug, name);
                  setEditingName(false);
                }}
                className="bg-dusk text-stone min-h-10 flex-1 rounded-sm px-2 text-base focus:outline-none"
              />
            ) : (
              <button type="button" onClick={() => setEditingName(true)} className="min-h-10 text-left">
                Sending as <span className="text-stone underline underline-offset-2">{nickname}</span>
              </button>
            )}
            <button type="button" onClick={collapse} className="min-h-10 shrink-0 px-1">
              Close
            </button>
          </div>
          <p className="text-haze text-xs leading-snug">
            What you send appears on the wall and this page, goes to AI services, and is deleted after 30 days.
          </p>
        </>
      )}
    </form>
  );
}
