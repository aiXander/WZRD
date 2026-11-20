// The MIDI mapper: hardware messages in, operator actions out, lights back.
//
// The shell opens the ports and forwards every message (`src-tauri/src/midi.rs`,
// events `midi:message` / `midi:ports`). Here a message becomes a hardware control
// (`note:<n>` a button, `cc:<n>` a fader), the mapping finds its target id, and
// `midiControls.ts` runs it through the same actions the mouse uses.
//
// The mapping is one machine-wide document, `~/WZRD/midi.json`:
//
//   device    the port name (a substring) this mapping listens to and lights
//   modes     the controller's modes, in order: what the faders (or anything) mean
//   bindings  { hw, target, mode?, shift? }: no `mode` = every mode; a binding for
//             the active mode wins over one for every mode; `shift` = while the
//             shift button is held
//
// A controller the app ships a template for (`library/midi/`) starts from that
// template's preset, and the template says which controls have lights. Any other
// controller works too, from an empty mapping, without lights.
//
// - **Shift** is a modifier with a tap: held, it selects the `shift` bindings;
//   pressed and released alone, it runs its own binding (the preset: next mode).
// - **Pickup.** A fader moves its target only once it crosses the target's value,
//   so a mode switch (or a value changed on screen) never makes anything jump.
// - **Setup mode** (`mapping`): messages bind the picked control instead of acting.

import { create } from 'zustand';
import { call, IN_TAURI, listenEvent } from '../api/transport';
import { useDecks } from './decks';
import { describe, kindOf, resolve, type Led, type Target, type TargetKind } from './midiControls';
import { useStore } from './store';

export type ModeColor = 'green' | 'orange' | 'violet' | 'blue' | 'red' | 'yellow' | 'pink' | 'white';
export const MODE_COLORS: Record<ModeColor, string> = {
  green: '#3ee08f',
  orange: '#ff9a2e',
  violet: '#b07bff',
  blue: '#3cc8ff',
  red: '#ff4a55',
  yellow: '#ffd84a',
  pink: '#ff7ad1',
  white: '#e6e9f0',
};

export type Mode = {
  id: string;
  name: string;
  color: ModeColor;
  /** The controller is handed to the LED server (ledctl) in this mode: every control
   *  but the `keep` ones is forwarded raw by the shell (`midi_relay.rs`), does nothing
   *  here, and is lit by ledctl. */
  relay?: 'ledctl';
  keep?: string[];
};
/** Where a relay mode connects, and how that is going (`midi_relay_target`). */
export type RelayLink = { host: string; ownHost: boolean; port: number; hasPassword: boolean; state: 'off' | 'connected' | 'down'; detail: string };
export type Binding = { hw: string; target: string; mode?: string; shift?: boolean };
export type HwControl = { hw: string; label: string; kind: TargetKind; led: string | null; at: [number, number] };
export type Template = {
  id: string;
  name: string;
  /** A lowercase substring of the port name. */
  match: string;
  shift?: string;
  /** LED type → light name → the velocity that shows it. */
  leds: Record<string, Record<string, number>>;
  layout: { cols: number; rows: number };
  controls: HwControl[];
  modes: Mode[];
  bindings: Binding[];
};
type MidiConfig = {
  schema: 1;
  template: string | null;
  device: string;
  shift?: string | null;
  modes: Mode[];
  bindings: Binding[];
};
type Ports = { inputs: string[]; outputs: string[] };

type MidiState = {
  ports: Ports;
  templates: Template[];
  config: MidiConfig | null;
  /** The saved file didn't parse: nothing is written over it. */
  unsaved: string | null;
  /** The active mode's id. */
  mode: string;
  /** MIDI setup mode: a touch binds the picked control instead of acting. */
  mapping: boolean;
  /** Setup mode: the target id picked on screen. */
  picked: string | null;
  /** Setup mode: a new binding is for the active mode only, or for every mode. */
  scope: 'mode' | 'all';
  /** The hardware control touched last. */
  touched: { hw: string; at: number } | null;
  shiftHeld: boolean;
  /** Setup mode's last word (what was bound, or why not). */
  note: string | null;
  configOpen: boolean;
  relay: RelayLink | null;
};

export const useMidi = create<MidiState>(() => ({
  ports: { inputs: [], outputs: [] },
  templates: [],
  config: null,
  unsaved: null,
  mode: '',
  mapping: false,
  picked: null,
  scope: 'all',
  touched: null,
  shiftHeld: false,
  note: null,
  configOpen: false,
  relay: null,
}));

const get = useMidi.getState;
const set = useMidi.setState;

const DEFAULT_MODES: Mode[] = [
  { id: 'masters', name: 'Masters', color: 'orange' },
  { id: 'layers', name: 'Layers', color: 'green' },
];

// ---------- reading the mapping ----------

const matches = (port: string, device: string) => !!device && port.toLowerCase().includes(device.toLowerCase());

export const templateOf = (s: Pick<MidiState, 'config' | 'templates'> = get()): Template | null =>
  s.templates.find((t) => t.id === s.config?.template) ?? null;

/** The configured controller is plugged in. */
export const connected = (s: Pick<MidiState, 'config' | 'ports'> = get()): boolean =>
  !!s.config && s.ports.inputs.some((p) => matches(p, s.config!.device));

export const activeMode = (s: Pick<MidiState, 'config' | 'mode'> = get()): Mode | null =>
  s.config?.modes.find((m) => m.id === s.mode) ?? s.config?.modes[0] ?? null;

/** The active mode when it hands the controller to ledctl. Setup mode suspends that,
 *  so every touch reaches the mapper. */
export const relayMode = (s: Pick<MidiState, 'config' | 'mode' | 'mapping'> = get()): Mode | null => {
  const m = activeMode(s);
  return m?.relay && !s.mapping ? m : null;
};

/** In a relay mode: this control is ledctl's, not WZRD's. */
export const forwarded = (hw: string, mode: Mode | null): boolean => !!mode?.relay && !(mode.keep ?? []).includes(hw);

export async function setRelayTarget(patch: { host?: string; port?: number; password?: string }) {
  try {
    set({ relay: await call<RelayLink>('midi_relay_target_set', patch) });
  } catch (e) {
    useStore.getState().toast(`ledctl address not saved: ${e}`, 'warn');
  }
}

export function hwLabel(hw: string): string {
  const named = templateOf()?.controls.find((c) => c.hw === hw)?.label;
  if (named) return named;
  const [kind, n] = hw.split(':');
  return `${kind === 'cc' ? 'CC' : 'Note'} ${n}`;
}

/** The binding a control runs: the active mode's, else the every-mode one. */
export function bindingFor(hw: string, shift: boolean, s: Pick<MidiState, 'config' | 'mode'> = get()): Binding | undefined {
  const mode = activeMode(s)?.id;
  const all = (s.config?.bindings ?? []).filter((b) => b.hw === hw && !!b.shift === shift);
  return all.find((b) => b.mode === mode) ?? all.find((b) => !b.mode);
}

/** The bindings that reach a target in the active mode. */
export function bindingsTo(target: string, s: Pick<MidiState, 'config' | 'mode'> = get()): Binding[] {
  const mode = activeMode(s)?.id;
  return (s.config?.bindings ?? []).filter((b) => b.target === target && (!b.mode || b.mode === mode) && bindingFor(b.hw, !!b.shift, s) === b);
}

/** A binding as a badge: "Fader 3", "⇧ Pad 1·2". */
export const bindingLabel = (b: Binding) => (b.shift ? '⇧ ' : '') + hwLabel(b.hw);

export const targetKind = (id: string): TargetKind => (id.startsWith('mode.') ? 'button' : kindOf(id));

export function describeTarget(id: string): string {
  if (id === 'mode.next') return 'Next mode';
  if (id.startsWith('mode.')) return `Mode: ${get().config?.modes[Number(id.slice(5)) - 1]?.name ?? id.slice(5)}`;
  return describe(id);
}

function resolveTarget(id: string): Target | null {
  if (id === 'mode.next') {
    return {
      kind: 'button',
      press: (down) => {
        const modes = get().config?.modes ?? [];
        const at = modes.findIndex((m) => m.id === activeMode()?.id);
        if (down && modes.length) setMode(modes[(at + 1) % modes.length].id);
      },
    };
  }
  if (id.startsWith('mode.')) {
    const mode = () => get().config?.modes[Number(id.slice(5)) - 1];
    return {
      kind: 'button',
      press: (down) => {
        const m = mode();
        if (down && m) setMode(m.id);
      },
      led: () => (mode() && mode()!.id === activeMode()?.id ? 'green' : 'off'),
    };
  }
  return resolve(id);
}

// ---------- editing the mapping ----------

let saveTimer = 0;
function edit(fn: (c: MidiConfig) => MidiConfig) {
  const cur = get().config;
  if (!cur) return;
  set({ config: fn(cur) });
  if (get().unsaved) return;
  window.clearTimeout(saveTimer);
  saveTimer = window.setTimeout(() => {
    void call('midi_config_write', { doc: get().config }).catch((e) => useStore.getState().toast(`MIDI mapping not saved: ${e}`, 'warn'));
  }, 300);
}

const sameKey = (a: Binding, b: Binding) => a.hw === b.hw && !!a.shift === !!b.shift && (a.mode ?? '') === (b.mode ?? '');

/** Bind a control: it replaces what that control did in the same mode and shift state. */
export function bind(b: Binding) {
  edit((c) => ({ ...c, bindings: [...c.bindings.filter((x) => !sameKey(x, b)), b] }));
}

export function unbind(b: Binding) {
  edit((c) => ({ ...c, bindings: c.bindings.filter((x) => !sameKey(x, b)) }));
}

/** Every binding that reaches `target` in the active mode goes. */
export function unbindTarget(target: string) {
  const gone = bindingsTo(target);
  edit((c) => ({ ...c, bindings: c.bindings.filter((x) => !gone.includes(x)) }));
}

export function setMode(id: string) {
  if (get().mode === id) return;
  pickups.clear();
  set({ mode: id });
}

export function updateMode(id: string, patch: Partial<Pick<Mode, 'name' | 'color'>>) {
  edit((c) => ({ ...c, modes: c.modes.map((m) => (m.id === id ? { ...m, ...patch } : m)) }));
}

export function addMode() {
  const cfg = get().config;
  if (!cfg) return;
  const used = new Set(cfg.modes.map((m) => m.color));
  const color = (Object.keys(MODE_COLORS) as ModeColor[]).find((c) => !used.has(c)) ?? 'white';
  let n = cfg.modes.length + 1;
  while (cfg.modes.some((m) => m.id === `mode${n}`)) n += 1;
  edit((c) => ({ ...c, modes: [...c.modes, { id: `mode${n}`, name: `Mode ${c.modes.length + 1}`, color }] }));
  setMode(`mode${n}`);
}

/** A mode and its own bindings go; the every-mode bindings stay. */
export function removeMode(id: string) {
  const cfg = get().config;
  if (!cfg || cfg.modes.length < 2) return;
  edit((c) => ({ ...c, modes: c.modes.filter((m) => m.id !== id), bindings: c.bindings.filter((b) => b.mode !== id) }));
  setMode(get().config!.modes[0].id);
}

export function setDevice(port: string) {
  const template = get().templates.find((t) => matches(port, t.match)) ?? null;
  const cur = get().config;
  if (!cur || (template && template.id !== cur.template)) return startFrom(template, port);
  edit((c) => ({ ...c, device: port }));
  resetLeds();
}

/** Start over from a controller's preset (an unknown controller: an empty mapping). */
export function startFrom(template: Template | null, device = get().config?.device ?? '') {
  const config: MidiConfig = template
    ? { schema: 1, template: template.id, device: template.match, shift: template.shift ?? null, modes: template.modes, bindings: template.bindings }
    : { schema: 1, template: null, device, shift: null, modes: DEFAULT_MODES, bindings: [] };
  set({ config, mode: config.modes[0].id });
  edit((c) => c);
  pickups.clear();
  resetLeds();
}

export function setMapping(on: boolean) {
  set({ mapping: on, picked: null, note: null, configOpen: on ? false : get().configOpen });
}

/** Setup mode: pick the on-screen control the next touch binds. A fader usually
 *  belongs to one mode, a button to all of them. */
export function pick(target: string | null) {
  set({ picked: target, note: null, ...(target ? { scope: targetKind(target) === 'fader' ? 'mode' : 'all' } : {}) });
}

// ---------- messages ----------

type Touch = { hw: string; kind: TargetKind; down: boolean; pos: number };

function parse(bytes: number[]): Touch | null {
  const [status, n, v = 0] = bytes;
  if (n == null) return null;
  switch (status & 0xf0) {
    case 0x90:
      return { hw: `note:${n}`, kind: 'button', down: v > 0, pos: 0 };
    case 0x80:
      return { hw: `note:${n}`, kind: 'button', down: false, pos: 0 };
    case 0xb0:
      return { hw: `cc:${n}`, kind: 'fader', down: true, pos: v / 127 };
    default:
      return null;
  }
}

/** Pickup. A fader writes only once it has crossed (or landed exactly on) its
 *  target's value, and from then on while the target still holds what it wrote.
 *  `faderAt` is where each hardware fader last was: it outlives a mode switch, so
 *  the first move in a new mode already knows which side of the value it came from.
 *  `pickups` is the value each fader last wrote to a target. */
const faderAt = new Map<string, number>();
const pickups = new Map<string, number>();

function ride(hw: string, id: string, t: Extract<Target, { kind: 'fader' }>, pos: number) {
  const prev = faderAt.get(hw);
  faderAt.set(hw, pos);
  const value = t.get();
  if (value == null) return;
  // A value past the fader's travel is picked up at the end stop.
  const now = Math.min(1, Math.max(0, value));
  const key = `${hw}>${id}`;
  const wrote = pickups.get(key);
  const holds = wrote != null && Math.abs(now - wrote) < 0.02;
  const crossed = pos === now || (prev != null && (prev - now) * (pos - now) <= 0);
  if (holds || crossed) {
    t.set(pos);
    pickups.set(key, t.get() ?? pos);
  } else {
    pickups.delete(key);
  }
}

/** Buttons held down → the target their press went to, so a release reaches it even
 *  after shift or the mode changed. */
const held = new Map<string, Target>();
let shiftUsed = false;

function run(t: Touch, shift: boolean) {
  if (t.kind === 'button' && !t.down) {
    const target = held.get(t.hw);
    held.delete(t.hw);
    if (target?.kind === 'button') target.press(false);
    return;
  }
  // A fader with no shift binding keeps working while shift is held.
  const b = bindingFor(t.hw, shift) ?? (t.kind === 'fader' && shift ? bindingFor(t.hw, false) : undefined);
  const target = b && resolveTarget(b.target);
  if (!b || !target || target.kind !== t.kind) return;
  if (target.kind === 'fader') return ride(t.hw, b.target, target, t.pos);
  held.set(t.hw, target);
  target.press(true);
}

function learn(t: Touch, shift: boolean) {
  const { picked, scope, config } = get();
  if (!picked || !config || !t.down) return;
  if (targetKind(picked) !== t.kind) {
    return set({ note: `${describeTarget(picked)} needs a ${targetKind(picked)}: ${hwLabel(t.hw)} is a ${t.kind}` });
  }
  const b: Binding = { hw: t.hw, target: picked, ...(shift ? { shift: true } : {}), ...(scope === 'mode' ? { mode: activeMode()?.id } : {}) };
  if (config.bindings.some((x) => sameKey(x, b) && x.target === b.target)) return;
  bind(b);
  set({ note: `${bindingLabel(b)} → ${describeTarget(picked)}${b.mode ? ` (${activeMode()?.name} mode)` : ''}` });
}

function onMessage(port: string, bytes: number[]) {
  const s = get();
  const t = parse(bytes);
  if (!t) return;
  if (!s.config) {
    // No mapping yet and an unknown controller: setup mode adopts whatever is touched.
    if (!s.mapping) return;
    startFrom(null, port);
  } else if (!matches(port, s.config.device)) return;
  const cfg = get().config!;
  // The shell already sends these to ledctl; this only covers the moment of a mode switch.
  if (forwarded(t.hw, relayMode())) return;
  const last = s.touched;
  if (t.down && (last?.hw !== t.hw || performance.now() - last.at > 400)) set({ touched: { hw: t.hw, at: performance.now() } });

  const act = s.mapping ? learn : run;
  if (cfg.shift && t.hw === cfg.shift) {
    if (t.down) {
      shiftUsed = false;
      set({ shiftHeld: true });
    } else {
      set({ shiftHeld: false });
      // Pressed and released alone: its own binding, as a tap.
      if (!shiftUsed) {
        act({ ...t, down: true }, false);
        act({ ...t, down: false }, false);
      }
    }
    return;
  }
  if (get().shiftHeld && t.down) shiftUsed = true;
  act(t, get().shiftHeld);
}

// ---------- lights ----------

const sent = new Map<string, number>();
let ledTimer = 0;

function resetLeds() {
  sent.clear();
  scheduleLeds();
}

function scheduleLeds() {
  if (ledTimer) return;
  ledTimer = window.setTimeout(() => {
    ledTimer = 0;
    syncLeds();
  }, 60);
}

/** What a control's light shows: its unshifted binding's state; in setup mode,
 *  whether it is bound at all. */
function ledOf(c: HwControl, s: MidiState): Led {
  const b = bindingFor(c.hw, false, s);
  if (s.mapping) return b ? 'yellow' : 'off';
  const t = b && resolveTarget(b.target);
  return t?.kind === 'button' ? t.led?.() ?? 'off' : 'off';
}

function syncLeds() {
  const s = get();
  const tpl = templateOf(s);
  if (!tpl || !s.config || !s.ports.outputs.some((p) => matches(p, s.config!.device))) return;
  const messages: number[][] = [];
  const relay = relayMode(s);
  for (const c of tpl.controls) {
    // ledctl lights its own controls.
    if (forwarded(c.hw, relay)) continue;
    const palette = c.led ? tpl.leds[c.led] : null;
    const [kind, n] = c.hw.split(':');
    if (!palette || kind !== 'note') continue;
    let led: Led = 'off';
    try {
      led = ledOf(c, s);
    } catch {
      // A target that throws shows dark; its press reports the error.
    }
    // A single-colour button has on / blink / off.
    const value = palette[led] ?? (led === 'off' ? palette.off : led.endsWith('_blink') ? palette.blink : palette.on) ?? 0;
    if (sent.get(c.hw) === value) continue;
    sent.set(c.hw, value);
    messages.push([0x90, Number(n), value]);
  }
  if (messages.length) void call('midi_send', { port: s.config.device, messages }).catch(() => {});
}

// ---------- the relay (LEDs mode) ----------

let relayKey = '';
let relayQueue: Promise<unknown> = Promise.resolve();

/** One shell call after the other. Entering a relay mode is two calls (darken, then
 *  hand over); a mode left before the first one answered must not get its "off"
 *  to the shell ahead of that "on", or the shell keeps the pads for ledctl. */
function toShell(cmd: string, args: Record<string, unknown>): Promise<unknown> {
  relayQueue = relayQueue.then(() => call(cmd, args)).catch(() => {});
  return relayQueue;
}

/** Tell the shell which messages are ledctl's. Leaving a relay mode repaints every
 *  light: ledctl had them. */
function syncRelay() {
  const s = get();
  const mode = relayMode(s);
  const args = { active: !!mode, device: s.config?.device ?? '', keep: mode?.keep ?? [] };
  const key = JSON.stringify(args);
  if (key === relayKey) return;
  const was = relayKey;
  relayKey = key;
  if (!mode) {
    void toShell('midi_relay', args).then(() => {
      if (was) resetLeds();
    });
    return;
  }
  // WZRD's lights on ledctl's controls go dark first, so ledctl's can't be wiped by them.
  const tpl = templateOf(s);
  const dark = (tpl?.controls ?? []).filter((c) => c.led && c.hw.startsWith('note:') && forwarded(c.hw, mode) && sent.get(c.hw));
  for (const c of dark) sent.delete(c.hw);
  const messages = dark.map((c) => [0x90, Number(c.hw.slice(5)), 0]);
  if (messages.length) void toShell('midi_send', { port: args.device, messages });
  void toShell('midi_relay', args);
}

// ---------- boot ----------

let started = false;
let lastWarn = 0;

/** Everything `initMidi` listens to, so a hot update can stop this copy of the module. */
const stops: (() => void)[] = [];
let disposed = false;
const keep = (stop: () => void) => (disposed ? stop() : void stops.push(stop));

// Dev only. A hot update (this file or anything it imports, `actions.ts` included)
// runs a new copy of this module, and the app starts that copy's mapper. The old
// copy must stop, or two mappers, each in its own mode, both act on every touch and
// fight over the lights and the relay (two mode buttons lit, dead pads).
if (import.meta.hot) {
  import.meta.hot.dispose((data) => {
    data.mode = get().mode;
    disposed = true;
    window.clearTimeout(ledTimer);
    for (const stop of stops.splice(0)) stop();
  });
}

/** A plugged-in controller the app knows, when nothing is mapped yet: its preset. */
function adoptTemplate() {
  const s = get();
  if (s.config || s.unsaved) return;
  const tpl = s.templates.find((t) => s.ports.inputs.some((p) => matches(p, t.match)));
  if (tpl) startFrom(tpl);
}

export async function initMidi() {
  if (started || !IN_TAURI) return;
  started = true;
  const [templates, ports] = await Promise.all([call<Template[]>('midi_templates'), call<Ports>('midi_ports')]);
  set({ templates, ports });
  try {
    const config = await call<MidiConfig | null>('midi_config_read');
    const mode = import.meta.hot?.data.mode as string | undefined;
    if (config) set({ config, mode: config.modes.find((m) => m.id === mode)?.id ?? config.modes[0]?.id ?? '' });
  } catch (e) {
    set({ unsaved: String(e) });
    useStore.getState().toast(`MIDI mapping not loaded: ${e}`, 'warn');
  }
  adoptTemplate();
  keep(
    await listenEvent<Ports>('midi:ports', (p) => {
      set({ ports: p });
      adoptTemplate();
      // A controller plugged back in comes up dark: light it again.
      resetLeds();
    })
  );
  const onBytes = ({ port, bytes }: { port: string; bytes: number[] }) => {
    try {
      onMessage(port, bytes);
    } catch (e) {
      // One bad mapping must not stop the others; say so, not at fader rate.
      if (performance.now() - lastWarn > 2000) {
        lastWarn = performance.now();
        console.warn('midi:', e);
      }
    }
  };
  keep(await listenEvent<{ port: string; bytes: number[] }>('midi:message', onBytes));
  // The lights follow what plays and what is mapped, whoever changed it.
  let scenes = ['', ''];
  keep(
    useStore.subscribe((st) => {
      if (st.sceneJson === scenes[0] && st.liveSceneJson === scenes[1]) return;
      scenes = [st.sceneJson, st.liveSceneJson];
      scheduleLeds();
    })
  );
  let doc: unknown = null;
  keep(
    useDecks.subscribe((st) => {
      if (st.doc === doc) return;
      doc = st.doc;
      scheduleLeds();
    })
  );
  keep(
    useMidi.subscribe((st, prev) => {
      if (st.config !== prev.config || st.mode !== prev.mode || st.mapping !== prev.mapping) {
        syncRelay();
        scheduleLeds();
      }
    })
  );
  keep(
    await listenEvent<Pick<RelayLink, 'state' | 'detail'>>('midi:relay', (r) => {
      const cur = get().relay;
      if (cur) set({ relay: { ...cur, ...r } });
    })
  );
  set({ relay: await call<RelayLink>('midi_relay_target') });
  if (disposed) return;
  syncRelay();
  resetLeds();
}
