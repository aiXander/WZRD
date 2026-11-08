/**
 * Structural sharing after the fact: every part of `next` deep-equal to `prev`'s
 * is swapped for `prev`'s own object. An edit made on a scratch copy then hands
 * React new objects only along the path it changed, so memoised children of the
 * parts it didn't touch keep their props' identity. Returns `prev` itself when
 * nothing changed, else `next`, whose unchanged parts are re-pointed in place
 * (so pass a scratch copy). Plain JSON values only.
 */
export function reshare<T>(prev: T, next: T): T {
  if (Object.is(prev, next)) return prev;
  if (typeof prev !== 'object' || typeof next !== 'object' || prev === null || next === null) return next;
  if (Array.isArray(prev) !== Array.isArray(next)) return next;
  if (Array.isArray(next)) {
    const was = prev as unknown as unknown[];
    let same = was.length === next.length;
    for (let i = 0; i < next.length; i++) {
      const r = reshare(was[i], next[i]);
      if (r !== was[i]) same = false;
      next[i] = r;
    }
    return same ? prev : next;
  }
  const was = prev as Record<string, unknown>;
  const now = next as Record<string, unknown>;
  const keys = Object.keys(now);
  let same = keys.length === Object.keys(was).length;
  for (const k of keys) {
    const r = reshare(was[k], now[k]);
    if (r !== was[k] || !(k in was)) same = false;
    now[k] = r;
  }
  return same ? prev : next;
}
