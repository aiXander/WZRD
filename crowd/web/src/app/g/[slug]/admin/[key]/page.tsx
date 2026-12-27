import { cache } from "react";
import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { drawingsFor } from "@/lib/admin";
import styles from "./page.module.css";

const load = cache(drawingsFor);
const when = new Intl.DateTimeFormat("nl-BE", {
  weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "Europe/Brussels",
});
const count = (n: number) => `${n} ${n === 1 ? "tekening" : "tekeningen"}`;

// twin: PAGE_CODES in scripts/drawings.py
const STATUS: Record<string, string> = {
  square: "Foto moet nog rechtgezet",
  ask: "Nog te beslissen",
  wait: "Wacht op film",
  render: "Film wordt gemaakt",
  review: "Film klaar, nog te bekijken",
  approved: "Film goedgekeurd",
  fallback: "Eigen lijnen bewegen",
  out: "Doet niet mee",
};

export async function generateMetadata({ params }: PageProps<"/g/[slug]/admin/[key]">): Promise<Metadata> {
  const { slug, key } = await params;
  const drawings = await load(slug, key);
  return { title: drawings ? count(drawings.length) : "Niet gevonden", referrer: "no-referrer" };
}

function Picture({ src, alt }: { src: string; alt: string }) {
  return (
    <a href={src} target="_blank" rel="noreferrer">
      <img src={src} alt={alt} loading="lazy" />
    </a>
  );
}

export default async function Page({ params }: PageProps<"/g/[slug]/admin/[key]">) {
  const { slug, key } = await params;
  const drawings = await load(slug, key);
  if (!drawings) notFound();
  return (
    <main className={styles.page} lang="nl">
      <h1 className={styles.total}>
        <strong>{drawings.length}</strong> {drawings.length === 1 ? "tekening" : "tekeningen"}
      </h1>
      {drawings.map((d) => (
        <article key={d.id} className={styles.drawing}>
          <header>
            <h2>{d.name}</h2>
            <time dateTime={d.at.toISOString()}>{when.format(d.at)}</time>
            {d.status && <span className={d.status === "out" ? styles.out : styles.status}>{STATUS[d.status]}</span>}
            {d.words && <p>{d.words}</p>}
          </header>
          <Picture src={d.photo} alt={`Foto van de tekening van ${d.name}`} />
          {d.light ? <Picture src={d.light} alt={`Lichtbeeld van de tekening van ${d.name}`} /> : <p className={styles.waiting}>Lichtbeeld nog niet gemaakt</p>}
        </article>
      ))}
    </main>
  );
}
