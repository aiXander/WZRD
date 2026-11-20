// "More like this" (S16): the render that made a file, run again with new
// seeds. Studio's record footer and a deck tile's clip settings (show-room D12)
// both start it here. From a deck, the jobs are filed into that deck and row
// as they finish, marked NEW (the hub's `add_to_deck` with job ids), so the
// operator never leaves the show room for them.

import { estimateRender, hubCall, startRender, type RenderRecord, type RenderTool } from '../api/hub';
import { refreshJobs, showName } from './hub';
import { forThisWall } from './wallBound';

/** Tools "More like this" can re-run from a record's args. */
const MORE_TOOLS = new Set(['texture_flow', 'nano_banana', 'kling_v25_image_to_video']);

export const canMoreLike = (rec: RenderRecord) => MORE_TOOLS.has(rec.tool ?? '');

/** The job's own args when there is one, else the record's minus its
 *  provenance-only keys; a fresh seed either way. A TextureFlow finish's job
 *  args are only `finish_from`: its record holds the draft's settings, which a
 *  new full render needs. */
function moreArgs(rec: RenderRecord): Record<string, unknown> {
  const finish = rec.record.textureflow?.stage === 'finish';
  const src = ((finish ? rec.record.args : rec.job_args ?? rec.record.args) ?? {}) as Record<string, unknown>;
  const { seed: _seed, model: _model, finish_from: _finish, ...args } = src;
  if (rec.tool === 'nano_banana') delete args.num_images;
  if ('hap' in args) {
    // A job from before the hap= → playable= rename.
    args.playable = args.hap;
    delete args.hap;
  }
  return args;
}

/** What `n` more would cost (USD; 0 for a free backend). */
export const moreEstimate = (rec: RenderRecord, n: number) => estimateRender(rec.tool as RenderTool, moreArgs(rec), n);

/** Start `n` more of `rec`; with `into`, each is filed into that deck row as NEW
 *  when it finishes. Resolves to the job ids. A record's args are real paths, so a
 *  render made in another show is re-run on this show's surface, maps and growth
 *  masks (`wallBound.ts::forThisWall`); null = the operator cancelled when asked
 *  about an input this show lacks. */
export async function moreLikeThis(rec: RenderRecord, n: number, into?: { deck: string; row: string }): Promise<string[] | null> {
  const project = showName();
  const args = await forThisWall(moreArgs(rec), project);
  if (!args) return null;
  const r = await startRender(rec.tool as RenderTool, args, n, project);
  refreshJobs();
  const jobs = r.jobs.map((j) => j.job).filter(Boolean);
  if (into && jobs.length) {
    await hubCall('POST', '/api/tool', { tool: 'add_to_deck', args: { items: jobs, deck: into.deck, row: into.row }, project });
  }
  return jobs;
}
