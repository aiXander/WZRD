// A per-machine UI choice (a tab, a size, which lanes show) kept in
// localStorage. Storage that throws (blocked, private mode) just means the
// choice lasts this session.

import { useState } from 'react';

export function useStoredChoice<T extends string>(key: string, fallback: T, ok: (v: string) => v is T): [T, (v: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const v = localStorage.getItem(key);
      return v != null && ok(v) ? v : fallback;
    } catch {
      return fallback;
    }
  });
  const set = (v: T) => {
    setValue(v);
    try {
      localStorage.setItem(key, v);
    } catch {
      /* storage blocked — it still works this session */
    }
  };
  return [value, set];
}

/** The `ok` test for a fixed set of values. */
export const oneOf =
  <T extends string>(...values: T[]) =>
  (v: string): v is T =>
    (values as string[]).includes(v);
