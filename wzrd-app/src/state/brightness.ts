// BLACKOUT (B, a toggle), FREEZE (Z, the same toggle on speed) and FLASH (held F) as
// pure rules, so every order of press and release is pinned (scripts/check_rules.ts).
// `actions.ts` keeps the memories and writes the masters.

/** The brightness master's top (150 %): the fader's range and FLASH's level. The UI's
 *  own limit: the engine accepts 0..2 (render-core/src/drivers.rs `Masters::cell`). */
export const BRIGHTNESS_MAX = 1.5;

/** BLACKOUT / FREEZE: a master at `now` goes to 0, remembering where it was; at 0 it
 *  comes back to what was remembered (1 when nothing was). */
export function toggledOff(remembered: number | null, now: number): { remembered: number | null; set: number } {
  return now > 0.001 ? { remembered: now, set: 0 } : { remembered: null, set: remembered ?? 1 };
}

/** What the brightness keys remember: `off`, the level BLACKOUT brings back; `flash`,
 *  the level FLASH's release brings back (null while F isn't held). */
export type BrightnessKeys = { off: number | null; flash: number | null };
export const NO_BRIGHTNESS_KEYS: BrightnessKeys = { off: null, flash: null };
export type BrightnessKey = 'blackout' | 'flash-down' | 'flash-up';

/** One key on the brightness master, which reads `now`: what the keys remember next,
 *  and the level to set (null: leave it). While FLASH is held, BLACKOUT toggles the
 *  level under the flash (the one its release brings back), so the last press shows:
 *  B goes dark at once and stays dark after the release, B again brings the flash back.
 *  Whatever the order, letting go of both lands where the master started. */
export function brightnessKey(keys: BrightnessKeys, now: number, key: BrightnessKey): { keys: BrightnessKeys; set: number | null } {
  if (key === 'flash-down') return keys.flash != null ? { keys, set: null } : { keys: { ...keys, flash: now }, set: BRIGHTNESS_MAX };
  if (key === 'flash-up') return keys.flash == null ? { keys, set: null } : { keys: { ...keys, flash: null }, set: keys.flash };
  if (keys.flash == null) {
    const t = toggledOff(keys.off, now);
    return { keys: { ...keys, off: t.remembered }, set: t.set };
  }
  const under = toggledOff(keys.off, keys.flash);
  return { keys: { off: under.remembered, flash: under.set }, set: under.set === 0 ? 0 : BRIGHTNESS_MAX };
}
