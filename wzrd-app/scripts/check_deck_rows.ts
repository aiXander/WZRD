// The app's half of the deck-row vectors (show-room D4): `node scripts/check_deck_rows.ts`
// (node ≥ 22.18 strips the types). `test.py mcp` runs it beside the hub's half.
import { readFileSync } from 'node:fs';
import { fileRow, normalizeRows } from '../src/state/deckRows.ts';

const vectors = JSON.parse(readFileSync(new URL('../src/state/deckRows.vectors.json', import.meta.url), 'utf8'));
const sorted = (v: any): any =>
  Array.isArray(v) ? v.map(sorted) : v && typeof v === 'object' ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, sorted(v[k])])) : v;
const same = (a: unknown, b: unknown) => JSON.stringify(sorted(a)) === JSON.stringify(sorted(b));

let bad = 0;
for (const v of vectors.fileRow) {
  const got = fileRow(v.target, v.rows, v.targets, v.used ?? []);
  if (!same(got, v.out)) {
    bad++;
    console.error(`fileRow: ${v.why}\n  got  ${JSON.stringify(got)}\n  want ${JSON.stringify(v.out)}`);
  }
}
for (const v of vectors.normalizeRows) {
  const doc = structuredClone(v.doc);
  const changed = normalizeRows(doc, v.layers, v.targets);
  if (changed !== v.changed || !same(doc, v.out)) {
    bad++;
    console.error(`normalizeRows: ${v.why}\n  got  ${changed} ${JSON.stringify(doc)}\n  want ${v.changed} ${JSON.stringify(v.out)}`);
  }
}
if (bad) process.exit(1);
console.log(`deck rows: ${vectors.fileRow.length + vectors.normalizeRows.length} vectors ok`);
