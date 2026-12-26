import { cache } from "react";
import type { Metadata } from "next";
import { notFound, redirect } from "next/navigation";
import { CollectPage } from "@/components/CollectPage";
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
  if (state.gig.moved_to) redirect(`/g/${state.gig.moved_to}`);
  if (state.gig.mode === "collect") return <CollectPage slug={slug} gig={state.gig} />;
  return <CrowdPage slug={slug} initial={state} />;
}
