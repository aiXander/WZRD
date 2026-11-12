import type { Strings } from "./i18n";

export function clock(ms: number): string {
  const total = Math.max(0, Math.ceil(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export function longCountdown(ms: number, t: Strings): string {
  const days = Math.floor(ms / 86_400_000);
  if (days >= 2) return t.days(days);
  return clock(ms);
}

/** D10: an ETA is a rounded range, never false precision. */
export function etaRange(ms: number, t: Strings): string {
  if (ms <= 60_000) return t.aboutMinute;
  const low = Math.round(ms / 60_000);
  const high = low + Math.max(1, Math.ceil(low * 0.4));
  return t.aboutRange(low, high);
}
