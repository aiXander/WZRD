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
export const localNickname = (slug: string) => read<string | null>(`crowd:${slug}:nickname`, null);
export const saveLocalNickname = (slug: string, name: string) => write(`crowd:${slug}:nickname`, name);
export const localLastSent = (slug: string) => read<number>(`crowd:${slug}:last_sent`, 0);
export const saveLocalLastSent = (slug: string, at: number) => write(`crowd:${slug}:last_sent`, at);
