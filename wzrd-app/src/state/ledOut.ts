// The LED link's setting (src-tauri/src/led.rs): on/off and the `host:port`
// the engine sends the wall's colours, light level and masters to (contract
// C-LED, render-core/src/led_out.rs). Its own small store, shaped like
// `state/output.ts`, and not scene state: the target is saved per machine
// (settings.json), on/off lasts only until the app quits, so every launch
// starts with the link off.
//
// The link's *status* is not here: it rides the engine's `connectivity`
// telemetry as the `led` cell (`useStore.connectivity`). The rig check (the
// Pi, ledctl, the Gledopto, the AKAI, audio; src-tauri/src/rig.rs) is.

import { create } from 'zustand';
import { call } from '../api/transport';

type LedSetting = {
  enabled: boolean;
  /** `host` or `host:port` (port 9100 when missing); '' = none yet. */
  target: string;
};

type RigRow = {
  id: string;
  label: string;
  status: 'ok' | 'warn' | 'bad' | 'skip';
  detail: string;
  /** The one fix that usually works, run on the Pi. */
  fix: { action: string; label: string } | null;
};

type RigReport = {
  /** The Pi's SSH login ('' = none known yet). */
  ssh: string;
  /** The Pi address this Mac reaches best: the LED link's target. */
  addr: string | null;
  /** ledctl's operator page. */
  page: string | null;
  rows: RigRow[];
};

type Store = {
  setting: LedSetting | null;
  /** Why the last change was refused (a target that doesn't parse). */
  error: string | null;
  rig: RigReport | null;
  /** 'check', or the fix action running. */
  rigBusy: string | null;
  rigError: string | null;
};

export const useLedOut = create<Store>(() => ({ setting: null, error: null, rig: null, rigBusy: null, rigError: null }));

/** True when the shell accepted the change. */
async function run(p: Promise<LedSetting>): Promise<boolean> {
  try {
    useLedOut.setState({ setting: await p, error: null });
    return true;
  } catch (e) {
    useLedOut.setState({ error: String(e) });
    return false;
  }
}

/** Re-read the setting (app start; the browser seat while the popover is open). */
export const refreshLedOut = () => run(call<LedSetting>('led_get'));
/** Turn the link on, sending to `target` (the controller's IP, `:port` optional). */
export const startLed = (target: string) => run(call<LedSetting>('led_set', { enabled: true, target }));
export const stopLed = () => run(call<LedSetting>('led_set', { enabled: false, target: null }));
export const clearLedError = () => useLedOut.setState({ error: null });

/** Check every hop of the rig over SSH (`ssh` overrides the saved login). */
export async function checkRig(ssh?: string) {
  useLedOut.setState({ rigBusy: 'check', rigError: null });
  try {
    useLedOut.setState({ rig: await call<RigReport>('rig_check', { ssh: ssh ?? null }) });
  } catch (e) {
    useLedOut.setState({ rigError: String(e) });
  } finally {
    useLedOut.setState({ rigBusy: null });
  }
}

/** Run a row's fix on the Pi, then check again. */
export async function fixRig(action: string) {
  useLedOut.setState({ rigBusy: action, rigError: null });
  try {
    await call('rig_fix', { action });
  } catch (e) {
    useLedOut.setState({ rigBusy: null, rigError: String(e) });
    return;
  }
  await checkRig();
}
