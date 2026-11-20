// "Decks from": bring another show's decks into the one being set up. Picked when
// the show is made (ShowStep) or at Regions; it runs when the pack is built, since a
// layer's target has to be fitted to this show's regions (`decks.ts::importDecksFrom`).

import { useEffect, useState } from 'react';
import { deckCounts, type DeckCounts } from '../../state/decks';
import { Field } from './common';

export function DecksFrom({ project, value, onChange, hint }: { project: string | null; value: string | null; onChange: (from: string | null) => void; hint?: React.ReactNode }) {
  const [shows, setShows] = useState<DeckCounts | null>(null);
  useEffect(() => {
    deckCounts().then(setShows, () => setShows({}));
  }, []);
  const names = Object.keys(shows ?? {}).filter((n) => n !== project);
  const n = (k: number, word: string) => `${k} ${word}${k === 1 ? '' : 's'}`;
  return (
    <Field
      label="Decks from"
      hint={hint ?? 'Its decks, tiles and layers come in when the pack is built, fitted to this wall. The clips stay in that show’s folder.'}
    >
      <select
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value || null)}
        className="h-8 px-2 rounded-md bg-bg border border-line2 text-[12px] outline-none"
      >
        <option value="">{shows == null ? 'Loading…' : names.length ? 'None: start with empty decks' : 'No other show has decks'}</option>
        {names.map((name) => {
          const c = shows![name];
          return (
            <option key={name} value={name}>
              {name} · {n(c.decks, 'deck')} · {n(c.clips, 'clip')} · {n(c.generators, 'generator')}
            </option>
          );
        })}
      </select>
    </Field>
  );
}
