// The LED link's setting (src-tauri/src/led.rs): on/off and the `host:port`
// the engine sends the wall's colours, light level and masters to (contract
// C-LED, render-core/src/led_out.rs). Its own small store, shaped like
// `state/output.ts`: the setting is per machine and outlives every project
// switch and restart (settings.json), so nothing here is scene state.
//
// The link's *status* is not here: it rides the engine's `connectivity`
// telemetry as the `led` cell (`useStore.connectivity`).

import { create } from 'zustand';
import { call } from '../api/transport';

type LedSetting = {
  enabled: boolean;
  /** `host` or `host:port` (port 9100 when missing); '' = none yet. */
  target: string;
};

type Store = {
  setting: LedSetting | null;
  /** Why the last change was refused (a target that doesn't parse). */
  error: string | null;
};

export const useLedOut = create<Store>(() => ({ setting: null, error: null }));

async function run(p: Promise<LedSetting>) {
  try {
    useLedOut.setState({ setting: await p, error: null });
  } catch (e) {
    useLedOut.setState({ error: String(e) });
  }
}

/** Re-read the saved setting (app start; the browser seat while the popover is open). */
export const refreshLedOut = () => run(call<LedSetting>('led_get'));
export const setLedEnabled = (enabled: boolean) => run(call<LedSetting>('led_set', { enabled, target: null }));
export const setLedTarget = (target: string) => run(call<LedSetting>('led_set', { enabled: null, target }));
