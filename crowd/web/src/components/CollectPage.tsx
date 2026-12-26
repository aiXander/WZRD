"use client";

import { upload } from "@vercel/blob/client";
import { Anybody, Familjen_Grotesk } from "next/font/google";
import { useEffect, useRef, useState } from "react";
import { ulid } from "ulid";
import type { CrowdState } from "@/lib/contract";
import { strings, type Strings } from "@/lib/i18n";
import { resizeForUpload } from "@/lib/image";
import styles from "./CollectPage.module.css";

// A gig in `collect` mode: a parent sends in a photo of a drawing for a show on a later day. Nothing plays, so there is
// no wall, queue or name to claim. It wears the WZRD site's look, since that is where people come from.

const display = Anybody({ subsets: ["latin"], axes: ["wdth"], variable: "--font-anybody" });
const body = Familjen_Grotesk({ subsets: ["latin"], variable: "--font-familjen" });

const TRIES = 3;
const UPLOAD_TIMEOUT_MS = 60_000;
const SEND_TIMEOUT_MS = 20_000;

/** The server said no and gave its reason, so trying again won't help. */
class Refused extends Error {}

async function retrying<T>(attempt: () => Promise<T>): Promise<T> {
  for (let i = 1; ; i++) {
    try {
      return await attempt();
    } catch (err) {
      if (err instanceof Refused || i === TRIES) throw err;
      await new Promise((r) => setTimeout(r, 1500 * i));
    }
  }
}

async function sendDrawing(
  slug: string,
  file: File,
  id: string,
  about: { nickname: string; prompt: string; consent: boolean },
  t: Strings,
): Promise<number> {
  const photo = await resizeForUpload(file, t).catch((err: Error) => {
    throw new Refused(err.message);
  });
  const ext = photo.type === "image/webp" ? "webp" : "jpg";
  const { url } = await retrying(() =>
    upload(`g/${slug}/ideas/${id}.${ext}`, photo, {
      access: "public",
      handleUploadUrl: `/api/g/${slug}/upload`,
      contentType: photo.type,
      abortSignal: AbortSignal.timeout(UPLOAD_TIMEOUT_MS),
    }),
  );
  return retrying(async () => {
    const res = await fetch(`/api/g/${slug}/ideas`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, images: [url], ...about }),
      signal: AbortSignal.timeout(SEND_TIMEOUT_MS),
    });
    const reply = (await res.json().catch(() => ({}))) as { number?: number; error?: string };
    if (res.ok && reply.number) return reply.number;
    if (res.status < 500 && reply.error) throw new Refused(reply.error);
    throw new Error(`send: ${res.status}`);
  });
}

export function CollectPage({ slug, gig }: { slug: string; gig: CrowdState["gig"] }) {
  const t = strings(gig.lang, gig.text);
  const [photo, setPhoto] = useState<{ file: File; url: string; id: string } | null>(null);
  const [name, setName] = useState("");
  const [story, setStory] = useState("");
  const [consent, setConsent] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sent, setSent] = useState<{ number: number; url: string } | null>(null);
  const alert = useRef<HTMLParagraphElement>(null);

  useEffect(() => {
    document.documentElement.lang = gig.lang;
  }, [gig.lang]);

  useEffect(() => {
    if (error) alert.current?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [error]);

  useEffect(() => {
    if (!busy) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [busy]);

  function pick(list: FileList | null) {
    const file = list?.[0];
    if (!file) return;
    if (photo) URL.revokeObjectURL(photo.url);
    setError(null);
    setPhoto({ file, url: URL.createObjectURL(file), id: ulid() });
  }

  async function send(e: React.FormEvent) {
    e.preventDefault();
    if (busy) return;
    if (!photo) return setError(t.collectNoPhoto);
    if (!consent) return setError(t.collectNoConsent);
    setError(null);
    setBusy(true);
    try {
      const number = await sendDrawing(slug, photo.file, photo.id, { nickname: name, prompt: story, consent }, t);
      setSent({ number, url: photo.url });
      window.scrollTo(0, 0);
    } catch (err) {
      setError(err instanceof Refused ? err.message : t.collectFailed);
    } finally {
      setBusy(false);
    }
  }

  // The next drawing is often another child's: only the parent's own yes carries over.
  function another() {
    if (sent) URL.revokeObjectURL(sent.url);
    setSent(null);
    setPhoto(null);
    setName("");
    setStory("");
    window.scrollTo(0, 0);
  }

  const date = t.collectWhen && (
    <p className={styles.date}>
      <span>{t.collectWhen}</span>
      <span>{t.collectWhere}</span>
    </p>
  );

  return (
    <div lang={gig.lang} className={`${display.variable} ${body.variable} ${styles.page}`}>
      <main className={styles.column}>
        {/* eslint-disable-next-line @next/next/no-img-element -- a small static SVG */}
        <img src="/wzrd.svg" alt="WZRD" width={789} height={784} className={styles.logo} />

        {sent ? (
          <section role="status">
            <h1 className={styles.thanks}>{t.collectThanks}</h1>
            {date}
            {/* eslint-disable-next-line @next/next/no-img-element -- a blob: URL from this phone */}
            <img src={sent.url} alt="" className={styles.preview} />
            <p className={styles.number}>{t.collectNumber(sent.number)}</p>
            <button type="button" onClick={another} className={styles.button}>
              {t.collectAnother}
            </button>
          </section>
        ) : (
          <>
            <h1 className={styles.title}>{gig.title}</h1>
            <p className={styles.lead}>{gig.state === "open" ? t.collectLead : gig.state === "closed" ? t.collectOver : t.collectNotYet}</p>
            {date}

            {gig.state === "open" && (
              <form onSubmit={send} className={styles.form}>
                <label className={photo ? styles.picked : styles.picker}>
                  <input
                    type="file"
                    accept="image/*"
                    className={styles.file}
                    disabled={busy}
                    onChange={(e) => {
                      pick(e.target.files);
                      e.target.value = "";
                    }}
                  />
                  {photo ? (
                    <>
                      {/* eslint-disable-next-line @next/next/no-img-element -- a blob: URL from this phone */}
                      <img src={photo.url} alt="" className={styles.preview} />
                      <span className={styles.change}>{t.collectOtherPhoto}</span>
                    </>
                  ) : (
                    <>
                      <Sheet />
                      <strong>{t.collectPhoto}</strong>
                    </>
                  )}
                  <span className={styles.hint}>{t.collectPhotoHint}</span>
                </label>

                <label className={styles.field}>
                  {t.collectName}
                  <input value={name} onChange={(e) => setName(e.target.value)} maxLength={40} autoComplete="off" disabled={busy} />
                </label>
                <label className={styles.field}>
                  {t.collectStory}
                  <textarea value={story} onChange={(e) => setStory(e.target.value)} maxLength={gig.prompt_max} rows={3} disabled={busy} />
                </label>
                <label className={styles.consent}>
                  <input type="checkbox" checked={consent} onChange={(e) => {
                      setConsent(e.target.checked);
                      setError(null);
                    }} disabled={busy} />
                  <span>{t.collectConsent}</span>
                </label>

                {error && (
                  <p ref={alert} role="alert" className={styles.error}>
                    {error}
                  </p>
                )}
                <button type="submit" className={styles.button} aria-disabled={busy}>
                  {busy ? t.collectSending : t.collectSend}
                </button>
              </form>
            )}
          </>
        )}

        <details className={styles.privacy}>
          <summary>{t.collectPrivacyTitle}</summary>
          <p>{t.collectPrivacy}</p>
        </details>
      </main>
    </div>
  );
}

/** The printed sheet as it should look in the photo: whole, its four corner squares in view. */
function Sheet() {
  return (
    <svg viewBox="0 0 120 84" aria-hidden className={styles.sheet}>
      <path d="M3 4 118 2l-1 80L2 81z" fill="#fff" />
      <path d="M16 18h88v50H16z" fill="none" stroke="#000" strokeWidth="1.6" />
      <path d="M10 12h6v6h-6zm94 0h6v6h-6zM10 68h6v6h-6zm94 0h6v6h-6z" fill="#000" />
      <path d="M42 61c-1-9 2-18 16-18 13 0 17 8 16 18M49 61v-8m17 8v-8M50 45l-5-9 9 5m11 0 8-6-2 9" fill="none" stroke="#2e3bff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M53 50v1m9-1v1" stroke="#2e3bff" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}
