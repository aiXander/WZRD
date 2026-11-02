import { cache } from "react";
import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { CrowdPage } from "@/components/CrowdPage";
import { buildState } from "@/lib/state";

const loadState = cache(buildState);

export async function generateMetadata({ params }: PageProps<"/g/[slug]">): Promise<Metadata> {
  const state = await loadState((await params).slug);
  return { title: state?.gig.title ?? "Paint the wall" };
}

export default async function Page({ params }: PageProps<"/g/[slug]">) {
  const { slug } = await params;
  const state = await loadState(slug);
  if (!state) notFound();
  return <CrowdPage slug={slug} initial={state} />;
}
