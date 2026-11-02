export function clock(ms: number): string {
  const total = Math.max(0, Math.ceil(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export function longCountdown(ms: number): string {
  const days = Math.floor(ms / 86_400_000);
  if (days >= 2) return `${days} days`;
  return clock(ms);
}

/** D10: an ETA is a rounded range, never false precision. */
export function etaRange(ms: number): string {
  if (ms <= 60_000) return "about a minute";
  const low = Math.round(ms / 60_000);
  const high = low + Math.max(1, Math.ceil(low * 0.4));
  return `about ${low} to ${high} min`;
}

export function ordinal(n: number): string {
  const rem = n % 100;
  if (rem >= 11 && rem <= 13) return `${n}th`;
  return `${n}${["th", "st", "nd", "rd"][n % 10] ?? "th"}`;
}

const COLOURS = ["Violet", "Amber", "Silver", "Scarlet", "Indigo", "Ochre", "Pale", "Golden", "Ember", "Moss", "Rose", "Midnight"];
const CREATURES = ["Moth", "Owl", "Fox", "Heron", "Hare", "Bat", "Lynx", "Swift", "Stag", "Otter", "Crane", "Newt"];

export function randomNickname(): string {
  const pick = (list: string[]) => list[Math.floor(Math.random() * list.length)];
  return `${pick(COLOURS)} ${pick(CREATURES)}`;
}
