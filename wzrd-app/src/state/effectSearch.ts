// Forgiving search over the effect catalog. Every word of the query must hit
// (any order); a word hits the effect's name (exact > word start > inside >
// scattered letters), its section, its dials, or its description, in falling
// weight. Typos only count when nothing matches without them: otherwise
// "print" would find blueprintScan before halftone. So "rgb sp", "rgbsplit",
// "halftnoe", "thermal" and "clip print" all find what you meant. Fields here
// are short: no index.

export type Searchable = {
  name: string;
  /** What the operator calls it, when that isn't `name`. */
  label: string;
  section: string;
  dials: string[];
  description?: string;
  needsClip: boolean;
};

export type Field = { words: string[]; joined: string };

const clean = (s: string) =>
  s
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2') // rgbSplit → rgb Split
    .normalize('NFD')
    .replace(/\p{M}/gu, '')
    .toLowerCase();

export function field(s: string): Field {
  const words = queryTokens(s);
  return { words, joined: words.join('') };
}

export const queryTokens = (s: string) => clean(s).split(/[^\p{L}\p{N}]+/u).filter(Boolean);

/** All of `token`'s letters in order, without straying far: "hlftn" in "halftone". */
function scattered(token: string, text: string): boolean {
  if (token.length < 4) return false;
  const start = text.indexOf(token[0]);
  if (start < 0) return false;
  let at = start;
  for (const c of token.slice(1)) {
    at = text.indexOf(c, at + 1);
    if (at < 0) return false;
  }
  return at - start < token.length * 1.5;
}

/** Within one typo: a wrong, missing or extra letter, or two swapped. */
function oneTypo(a: string, b: string): boolean {
  if (Math.abs(a.length - b.length) > 1) return false;
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  const rest = (x: number, y: number) => a.slice(x) === b.slice(y);
  if (a.length === b.length) return rest(i + 1, i + 1) || (a[i] === b[i + 1] && a[i + 1] === b[i] && rest(i + 2, i + 2));
  return a.length > b.length ? rest(i + 1, i) : rest(i, i + 1);
}

export function nameScore(t: string, f: Field, typos: boolean): number {
  if (f.joined === t) return 100;
  if (f.joined.startsWith(t)) return 90;
  if (f.words.some((w) => w.startsWith(t))) return 80;
  if (f.joined.includes(t)) return 60;
  if (scattered(t, f.joined)) return 40;
  if (typos && t.length >= 4 && (oneTypo(t, f.joined) || f.words.some((w) => w.length >= 3 && oneTypo(t, w)))) return 30;
  return 0;
}

export function textScore(t: string, f: Field, typos: boolean): number {
  if (f.words.some((w) => w.startsWith(t))) return 15;
  if (t.length >= 3 && f.words.some((w) => w.includes(t))) return 10;
  if (typos && t.length >= 5 && f.words.some((w) => w.length >= 4 && oneTypo(t, w))) return 5;
  return 0;
}

/** Names matching `query`, best first (ties alphabetical). Empty query → []. */
export function searchEffects(query: string, items: Searchable[]): string[] {
  const tokens = queryTokens(query);
  if (!tokens.length) return [];
  const exact = run(tokens, items, false);
  return exact.length ? exact : run(tokens, items, true);
}

function run(tokens: string[], items: Searchable[], typos: boolean): string[] {
  const hits: { name: string; score: number }[] = [];
  for (const it of items) {
    const name = field(it.name);
    const label = field(it.label);
    const section = field(it.section);
    const dials = field(it.dials.join(' '));
    const about = field(`${it.description ?? ''}${it.needsClip ? ' needs clip' : ''}`);
    let score = 0;
    for (const t of tokens) {
      const best = Math.max(
        nameScore(t, label, typos),
        nameScore(t, name, typos),
        section.joined === t || section.words.some((w) => w.startsWith(t)) ? 20 : 0,
        textScore(t, dials, typos),
        textScore(t, about, typos),
      );
      if (!best) {
        score = 0;
        break;
      }
      score += best;
    }
    if (score) hits.push({ name: it.name, score });
  }
  return hits.sort((a, b) => b.score - a.score || a.name.localeCompare(b.name)).map((h) => h.name);
}
