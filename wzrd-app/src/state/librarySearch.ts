// Studio's library search: folders and media files below every root, ranked by
// the effect picker's forgiving matcher (`effectSearch.ts`: word starts,
// scattered letters, typos only when nothing matches without them). Every query
// word must hit the entry's own name or a folder above it, so a half-remembered
// place narrows it down: "beeple neon" finds neon_03.jpg in beeple/. Its own
// name weighs far more, so the folder called "beeple" ranks above what's in it.

import type { RootNames } from '../api/hub';
import { field, nameScore, queryTokens, textScore, type Field } from './effectSearch';

export type LibraryEntry = {
  path: string;
  name: string;
  isDir: boolean;
  /** Where it sits, for display: the root's name + the folders below it. */
  where: string;
  nameField: Field;
  /** The folders above it + a file's extension ("mp4" finds clips). */
  placeField: Field;
};

export type LibraryHit = { entry: LibraryEntry; score: number };

const stem = (name: string) => name.replace(/\.[^.]+$/, '');
const ext = (name: string) => /\.([^.]+)$/.exec(name)?.[1] ?? '';

/** Precompute the fields once per walk; each keystroke then only scores. */
export function prepareEntries(names: RootNames[], rootLabel: (root: string) => string): LibraryEntry[] {
  const out: LibraryEntry[] = [];
  for (const { root, dirs, files } of names) {
    const top = rootLabel(root);
    const entry = (rel: string, isDir: boolean) => {
      const cut = rel.lastIndexOf('/');
      const name = rel ? rel.slice(cut + 1) : top;
      const where = rel ? (cut < 0 ? top : `${top}/${rel.slice(0, cut)}`) : '';
      out.push({
        path: rel ? `${root.replace(/\/+$/, '')}/${rel}` : root,
        name,
        isDir,
        where,
        nameField: field(isDir ? name : stem(name)),
        placeField: field(isDir ? where : `${where} ${ext(name)}`),
      });
    };
    dirs.forEach((d) => entry(d, true));
    files.forEach((f) => entry(f, false));
  }
  return out;
}

function placeScore(t: string, f: Field, typos: boolean): number {
  return Math.max(textScore(t, f, typos), t.length >= 4 && f.joined.includes(t) ? 10 : 0);
}

function run(tokens: string[], entries: LibraryEntry[], typos: boolean): LibraryHit[] {
  const hits: LibraryHit[] = [];
  for (const entry of entries) {
    let score = 0;
    for (const t of tokens) {
      const best = Math.max(nameScore(t, entry.nameField, typos), placeScore(t, entry.placeField, typos));
      if (!best) {
        score = 0;
        break;
      }
      score += best;
    }
    if (score) hits.push({ entry, score });
  }
  return hits;
}

/** Best first; on a tie folders, then the shallower path, then alphabetical. */
export function searchLibrary(query: string, entries: LibraryEntry[]): LibraryHit[] {
  const tokens = queryTokens(query);
  if (!tokens.length) return [];
  const exact = run(tokens, entries, false);
  const hits = exact.length ? exact : run(tokens, entries, true);
  return hits.sort(
    (a, b) =>
      b.score - a.score ||
      Number(b.entry.isDir) - Number(a.entry.isDir) ||
      a.entry.path.length - b.entry.path.length ||
      a.entry.path.localeCompare(b.entry.path)
  );
}
