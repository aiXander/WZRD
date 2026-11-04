// Per-gig memory on the phone. `crowd:<slug>:ideas` is the only thing linking a phone to its tickets (D2).

function read<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : (JSON.parse(raw) as T);
  } catch {
    return fallback;
  }
}

function write(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Private mode with no storage: the page still works, it just forgets on reload.
  }
}

export const localIdeas = (slug: string) => read<string[]>(`crowd:${slug}:ideas`, []);
export const saveLocalIdeas = (slug: string, ids: string[]) => write(`crowd:${slug}:ideas`, ids);

// Here and not a cookie: a cookie would ride along on every state poll. A night's use, so it forgets after a day.
const NAME_KEPT_MS = 24 * 60 * 60 * 1000;
export function localName(slug: string): string | null {
  const saved = read<{ name: string; until: number } | null>(`crowd:${slug}:name`, null);
  return saved && saved.until > Date.now() ? saved.name : null;
}
export const saveLocalName = (slug: string, name: string) =>
  write(`crowd:${slug}:name`, { name, until: Date.now() + NAME_KEPT_MS });
export const forgetLocalName = (slug: string) => write(`crowd:${slug}:name`, null);

// An idea's text kept across a trip back to the name screen (its name turned out to be taken).
export const localDraft = (slug: string) => read<string>(`crowd:${slug}:draft`, "");
export const saveLocalDraft = (slug: string, text: string) => write(`crowd:${slug}:draft`, text);

export const localLastSent = (slug: string) => read<number>(`crowd:${slug}:last_sent`, 0);
export const saveLocalLastSent = (slug: string, at: number) => write(`crowd:${slug}:last_sent`, at);
