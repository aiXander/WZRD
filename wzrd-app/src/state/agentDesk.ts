// An agent at the desk: the hub's `vj_*` tools (wzrd_mcp/vj_tools.py) arrive here as acts
// and run as the operator's own actions (fire, stop, masters, FX stack, auto-play, TAKE),
// so the desk, undo, saving and the engine follow them like a click. No second copy of any
// of that logic exists in Python.
//
// - **One loop** (`useAgentDesk`) long-polls `/api/desk/next`, runs one act at a time and
//   answers it (`/api/desk/done`).
// - **The gate** is the AGENT switch (`agentLive.ts`): off, only `status` answers.
// - Acts play on the wall whatever room and aim the operator is in (`onWall`, or a `leg`),
//   and never move them.
// - **Answers are short and true**: what the engine did with it (`wallAnswer`), then the
//   rows it touched as they are now. `status` is the whole wall in a few hundred tokens,
//   so an agent never needs an older reply.
// - **Glides**: a value rides to its target over seconds. The operator's hand on the same
//   control ends the glide where the hand put it.

import { useEffect } from 'react';
import { hubCall } from '../api/hub';
import { IN_TAURI } from '../api/transport';
import { addChainEffect, addMasterEffect, clearCues, fxStrength, legSceneJson, mixOf, pendingRows, removeChainEffect, removeMasterEffect, setBpm, setChainStrength, setClipFade, setMaster, setMasterEffectStrength, setOpacity, setWallDial, take } from './actions';
import { agentLive } from './agentLive';
import { BRIGHTNESS_MAX } from './brightness';
import { clipsByLayer, isGeneratorPath, playSlot, stopSlot, type Playable } from './clips';
import { autoplayOn, followLayer, layerName, layerRow, notePlayed, rowRef, setRowAutopilot, skipTiles, useDecks } from './decks';
import { effectLabel } from './effectLibrary';
import { readChain, type ChainEntry } from './fxChain';
import { SPEED_MAX } from './masterScale';
import { effectName, isDriver, needsClip, parseScene, type Layer } from './scene';
import { refreshLiveScene, settleDraft, wallAnswer } from './sceneCommit';
import { useHub } from './hub';
import { resumeOutput } from './output';
import { onWall, useStore, type EffectInput, type Masters } from './store';

type Act = { id: string; verb: string; args: any };

const wall = () => parseScene(legSceneJson('live'));
const wallLayers = (): Layer[] => wall()?.layers ?? [];
const num = (v: number) => String(+v.toFixed(v < 10 ? 3 : 1));
const pct = (v: number) => `${Math.round(v * 100)}%`;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// ---------- what plays, since when ----------

const since = new Map<string, { path: string; at: number }>();
function noteWall(json: string) {
  const now = clipsByLayer(json);
  for (const id of since.keys()) if (!now[id]) since.delete(id);
  for (const [id, [path]] of Object.entries(now)) if (since.get(id)?.path !== path) since.set(id, { path, at: Date.now() });
}

// ---------- the last acts: what an agent that lost its context reads back ----------

const acts: { at: number; text: string }[] = [];
const ACTS_KEPT = 8;
export const lastAct = () => acts.at(-1)?.text ?? null;
function noteAct(text: string) {
  acts.push({ at: Date.now(), text });
  if (acts.length > ACTS_KEPT) acts.shift();
}

// ---------- the wall in words ----------

const clock = (ms: number) => new Date(ms).toTimeString().slice(0, 5);
const ago = (ms: number) => {
  const s = Math.round((Date.now() - ms) / 1000);
  return s < 90 ? `${s}s` : `${Math.round(s / 60)}m`;
};

function tileName(path: string): string {
  if (!isGeneratorPath(path)) return (path.split('/').pop() ?? path).replace(/\.[^.]+$/, '');
  const slot = (useDecks.getState().doc?.decks ?? []).flatMap((d) => Object.values(d.rows).flat()).find((s) => s?.path === path);
  return slot?.generator ? effectLabel(slot.generator) : 'a generator';
}

function dialText(v: any): string {
  if (!isDriver(v)) return typeof v === 'number' ? num(v) : typeof v === 'string' ? v : JSON.stringify(v);
  const { driver, range, ...rest } = v;
  const args = Object.entries(rest).map(([k, x]) => (k === 'band' ? String(x) : `${k} ${typeof x === 'number' ? num(x) : x}`));
  return `${driver}(${args.join(', ')})${Array.isArray(range) ? ` ${range.map(num).join('→')}` : ''}`;
}

const inputsOf = (effect: any): EffectInput[] => useStore.getState().catalog[effectName(effect)]?.inputs ?? [];

/** An effect with its strength and only the dials that aren't at their default. */
function entryText(e: ChainEntry): string {
  const pins = useStore.getState().overrides.live[e.id] ?? {};
  const inputs = inputsOf(e.effect);
  const dials = inputs
    .filter((i) => i.type !== 'image' && i.widget !== 'hidden' && (e.params[i.name] != null || pins[i.name] != null))
    .flatMap((i) => {
      const v = pins[i.name] ?? e.params[i.name];
      const same = typeof v === 'number' ? Math.abs(v - Number(i.default ?? 0)) < 1e-3 : JSON.stringify(v) === JSON.stringify(i.default);
      return same ? [] : [`${i.name}=${dialText(v)}`];
    });
  const strength = fxStrength(pins);
  return `${effectName(e.effect)}${strength < 1 || gliding.has(`strength ${e.id}`) ? ` ${pct(strength)}${riding(`strength ${e.id}`, pct)}` : ''}${dials.length ? ` {${dials.join(', ')}}` : ''}`;
}

function rowText(b: Layer): string {
  const st = useStore.getState();
  const c = readChain(b, st.catalog);
  const [path] = clipsByLayer(JSON.stringify({ layers: [b] }))[b.id] ?? [];
  const own = !path && c.source ? entryText(c.source) : null;
  const mix = mixOf(b.id, 'live');
  const pilot = useDecks.getState().doc?.layers?.[b.id]?.autopilot;
  const started = since.get(b.id);
  const parts = [
    path ? `▶ ${tileName(path)}${started ? ` ${ago(started.at)}` : ''}` : own ? `▶ ${own}` : 'dark',
    path && c.source && inputsOf(c.source.effect).length ? `source ${entryText(c.source)}` : '',
    mix.opacity < 1 || gliding.has(`opacity ${b.id}`) ? `opacity ${pct(mix.opacity)}${riding(`opacity ${b.id}`, pct)}` : '',
    mix.mute ? 'MUTED' : '',
    mix.solo ? 'SOLO' : '',
    b.blend && b.blend !== 'add' ? `blend ${b.blend}` : '',
    c.fx.length ? `fx: ${c.fx.map(entryText).join(' → ')}` : '',
    autoplayOn(pilot) ? `auto ${pilot.mode === 'random' ? 'shuffle' : 'next'} in "${pilot.deck}"${pilot.hold?.seconds ? ` ${pilot.hold.seconds}s` : pilot.hold?.loops ? ` ${pilot.hold.loops} loops` : ''}` : '',
  ];
  return `  ${layerName(b.id)}: ${parts.filter(Boolean).join(' · ')}`;
}

function masterText(): string {
  const m = useStore.getState().masters;
  const post = wall()?.post ?? [];
  const l = m?.live;
  return [
    l ? `masters: brightness ${num(l.brightness)}${riding('brightness', num)} · saturation ${num(l.saturation)}${riding('saturation', num)} · speed ${num(l.speed)}${riding('speed', num)} · audio ${num(l.audioListen)}${riding('audioListen', num)}${l.audioListen < 0.05 ? ' (OFF: nothing reacts to sound)' : ''} · clip fade ${num(m.clipFade)}s` : 'masters: unknown',
    post.length ? `master fx: ${post.map((p) => entryText({ id: p.id, effect: p.effect, params: p.params ?? {} })).join(' → ')}` : '',
  ]
    .filter(Boolean)
    .join('\n');
}

/** The rows, the dark ones with nothing else to say on one line. */
function wallText(): string {
  const rows = wallLayers().map((b) => ({ name: layerName(b.id), text: rowText(b) }));
  const dark = rows.filter((r) => r.text === `  ${r.name}: dark`);
  return [...rows.filter((r) => !dark.includes(r)).map((r) => r.text), dark.length ? `  dark: ${dark.map((r) => r.name).join(', ')}` : ''].filter(Boolean).join('\n');
}

/** Rows whose draft isn't what the wall plays. */
function cued(): string[] {
  const st = useStore.getState();
  return pendingRows(st.sceneJson, legSceneJson('live'), st.overrides.design, st.overrides.live, st.agentCues).map((c) => layerName(c.layer));
}

function problems(): string[] {
  const st = useStore.getState();
  const waiting = cued();
  return [
    st.engineRunning === false ? `ENGINE DOWN: ${st.engineError ?? 'no reason given'}` : '',
    st.fps && st.fps.presenting !== false && st.fps.fps < 50 ? `only ${Math.round(st.fps.fps)} fps: take effects or layers off` : '',
    st.fps?.presenting === false ? 'the projector window is hidden or off' : '',
    st.audioFresh && st.audioFresh.state !== 'fresh' ? `audio server ${st.audioFresh.state}: audio.* dials stand still` : '',
    ...st.bakes.live.map((b) => `${layerName(b.layer)}: ${b.effect} is too heavy, ${b.dark ? 'dark' : 'kept its last picture'}`),
    waiting.length ? `cued in the draft, not on the wall: ${waiting.join(', ')}` : '',
  ].filter(Boolean);
}

function status(): string {
  const st = useStore.getState();
  const t = st.transport?.live;
  const bad = problems();
  return [
    `AGENT switch ${agentLive() ? 'ON: the wall is yours' : 'OFF: read only (the operator turns it on: MCP lamp, top bar)'} · ${clock(Date.now())} · ${Math.round(st.fps?.fps ?? 0)} fps · ${num(t?.bpm ?? 120)} bpm set`,
    masterText(),
    'rows on the wall:',
    wallText(),
    bad.length ? `problems:\n${bad.map((b) => `  ${b}`).join('\n')}` : 'problems: none',
    acts.length ? `your last acts: ${acts.map((a) => `${clock(a.at)} ${a.text}`).join(' | ')}` : '',
  ]
    .filter(Boolean)
    .join('\n');
}

// ---------- glides ----------

const STEP_MS = 40;
const gliding = new Map<string, { id: number; to: number }>();
/** " → 40%" while that control still rides to its target. */
const riding = (key: string, fmt: (v: number) => string) => (gliding.has(key) ? ` → ${fmt(gliding.get(key)!.to)}` : '');

/** Ride a value to `to` over `seconds` (0 = now). Resolves at the end, or when another
 *  glide or the operator's hand takes the control. `even`: ride brightness evenly to the eye. */
async function glide(key: string, read: () => number, write: (v: number) => void, to: number, seconds: number, even = false): Promise<void> {
  const id = Math.random();
  gliding.set(key, { id, to });
  const from = read();
  const at = (p: number) => (even ? (Math.sqrt(from) + (Math.sqrt(to) - Math.sqrt(from)) * p) ** 2 : from + (to - from) * p);
  const start = performance.now();
  let last = from;
  while (seconds > 0) {
    const p = (performance.now() - start) / (seconds * 1000);
    if (p >= 1) break;
    if (Math.abs(read() - last) > 0.02 * Math.max(1, Math.abs(last))) return void gliding.delete(key); // the operator's hand
    last = at(p);
    write(last);
    await sleep(STEP_MS);
    if (gliding.get(key)?.id !== id) return;
  }
  write(to);
  gliding.delete(key);
}

const inS = (s: number) => (s > 0 ? ` over ${num(s)}s` : '');

// ---------- the verbs ----------

type Play = { layer: string; slot: Playable | null };

/** Until the next bar line of the wall's clock (nothing when it reports none). */
async function nextBar() {
  const t = useStore.getState().transport?.live;
  if (!t?.bpm) return;
  await sleep(((4 - (((t.beats % 4) + 4) % 4)) * 60000) / t.bpm);
}

async function play({ plays, deck, at }: { plays: Play[]; deck: string; at?: 'now' | 'bar' }): Promise<string> {
  const { catalog } = useStore.getState();
  const { missing } = useDecks.getState();
  for (const { layer, slot } of plays) {
    if (!rowRef(layerRow(layer))) throw new Error(`no row ${layer} on this show`);
    if (slot && missing.has(slot.path)) throw new Error(`${tileName(slot.path)}: its file is gone`);
    if (slot?.generator && !catalog[slot.generator]) throw new Error(`the shader ${slot.generator} is gone`);
  }
  if (at === 'bar') await nextBar();
  const ids: string[] = [];
  const refused = await wallAnswer(() => {
    for (const { layer, slot } of plays) {
      const ref = rowRef(layerRow(layer))!;
      if (!slot) {
        onWall(() => stopSlot(layer));
        ids.push(layer);
        continue;
      }
      const id = playSlot(slot, ref, 'live') || layer;
      if (id !== layer) void followLayer(layer, id);
      ids.push(id);
    }
  });
  if (refused) throw new Error(`the engine refused it, the wall is unchanged: ${refused}`);
  await notePlayed(
    plays.flatMap(({ slot }, i) => (slot ? [{ layer: ids[i], path: slot.path }] : [])),
    deck
  );
  noteAct(plays.map(({ layer, slot }) => `${layerName(layer)} ${slot ? `▶ ${tileName(slot.path)}` : '■'}`).join(', '));
  return rowsText(ids);
}

const rowsText = (ids: string[]) =>
  wallLayers()
    .filter((b) => ids.includes(b.id))
    .map(rowText)
    .join('\n');

type Mix = {
  masters?: { brightness?: number; saturation?: number; speed?: number; audio?: number; clip_fade_s?: number; bpm?: number };
  rows?: Record<string, { opacity?: number; auto?: 'off' | 'next' | 'shuffle'; deck?: string; hold_s?: number }>;
  over_s?: number;
  /** Tiles auto-play leaves out (`off`) or takes back, by path; `name` is what the agent called them. */
  skip?: { name: string; paths: string[]; off: boolean }[];
};
const MASTERS: Record<string, [keyof Masters, number]> = {
  brightness: ['brightness', BRIGHTNESS_MAX],
  saturation: ['saturation', 2],
  speed: ['speed', SPEED_MAX],
  audio: ['audioListen', 1],
};
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

async function mix({ masters = {}, rows = {}, over_s = 0, skip = [] }: Mix): Promise<string> {
  const said: string[] = [];
  for (const [name, v] of Object.entries(masters)) {
    if (v == null) continue;
    if (name === 'bpm') setBpm(v);
    else if (name === 'clip_fade_s') setClipFade(clamp(v, 0, 30));
    else {
      const [key, max] = MASTERS[name];
      const to = clamp(v, 0, max);
      void glide(key, () => useStore.getState().masters?.live[key] ?? 1, (x) => setMaster(key, x), to, over_s, key === 'brightness');
    }
    said.push(`${name} ${num(v)}`);
  }
  for (const [layer, r] of Object.entries(rows)) {
    if (r.opacity != null) {
      const to = clamp(r.opacity, 0, 1);
      void glide(`opacity ${layer}`, () => mixOf(layer, 'live').opacity, (x) => onWall(() => setOpacity(layer, x)), to, over_s);
      said.push(`${layerName(layer)} opacity ${pct(to)}`);
    }
    if (r.auto || r.hold_s != null || r.deck) {
      await setRowAutopilot(layer, {
        ...(r.auto && { off: r.auto === 'off' }),
        ...(r.auto && r.auto !== 'off' && { mode: r.auto === 'shuffle' ? 'random' : 'next' }),
        ...(r.hold_s != null && { hold: r.hold_s > 0 ? { seconds: r.hold_s } : {} }),
        ...(r.deck && { deck: r.deck }),
      });
      said.push(`${layerName(layer)} auto ${r.auto ?? 'changed'}`);
      if (r.auto && r.auto !== 'off' && !clipsByLayer(legSceneJson('live'))[layer]) said.push(`(${layerName(layer)} plays nothing: auto-play starts after you play a tile on it)`);
    }
  }
  for (const { name, paths, off } of skip) {
    await skipTiles(paths, off);
    said.push(`auto-play ${off ? 'skips' : 'plays'} ${name}${off ? '' : ' again'}`);
  }
  noteAct(said.join(', '));
  return `${said.join(', ')}${inS(over_s)}`;
}

/** The effect the agent means: an id, or the operator's name for one. */
function catalogEffect(name: string): string {
  const { catalog } = useStore.getState();
  if (catalog[name]) return name;
  const key = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '');
  const hit = Object.keys(catalog).find((id) => key(id) === key(name) || key(effectLabel(id)) === key(name));
  if (!hit) throw new Error(`no effect ${name}; search with vj_effects`);
  return hit;
}

/** Dial names checked, choices by name turned into their number, numbers into range; null = the default. */
function cleanDials(effect: string, dials: Record<string, any>): [string, any][] {
  const inputs = inputsOf(effect).filter((i) => i.type !== 'image' && i.widget !== 'hidden');
  return Object.entries(dials).map(([name, v]) => {
    const i = inputs.find((x) => x.name === name);
    if (!i) throw new Error(`${effect} has no dial ${name}; its dials: ${inputs.map((x) => x.name).join(', ')}`);
    if (v == null) return [name, i.default];
    const choice = typeof v === 'string' ? (i.ui?.options ?? []).findIndex((o) => o?.toLowerCase() === v.toLowerCase()) : -1;
    if (choice >= 0) return [name, choice];
    if (typeof v === 'number') return [name, clamp(v, i.min ?? v, i.max ?? v)];
    if (i.type === 'color' && isDriver(v)) throw new Error(`${name} is a colour, a driver can't move it: put the driver on a number dial`);
    if (i.type !== 'color' && !isDriver(v)) throw new Error(`${name} takes a number or a driver, got ${JSON.stringify(v)}`);
    return [name, v];
  });
}

/** Set dials on one effect: a plain number glides, anything else lands now. */
function ride(id: string, dials: [string, any][], seconds: number) {
  const read = (name: string) => {
    const s = wall();
    const e = [...(s?.layers ?? []).flatMap((b) => [b, ...(b.stages ?? [])]), ...(s?.post ?? [])].find((x) => x.id === id);
    return useStore.getState().overrides.live[id]?.[name] ?? e?.params?.[name];
  };
  for (const [name, v] of dials) {
    if (typeof v === 'number' && typeof read(name) === 'number') void glide(`dial ${id} ${name}`, () => Number(read(name)), (x) => setWallDial(id, name, x), v, seconds);
    else {
      gliding.delete(`dial ${id} ${name}`);
      setWallDial(id, name, v);
    }
  }
}

type Fx = { layer: string; effect: string; strength?: number; dials?: Record<string, any>; remove?: boolean; over_s?: number };

async function fx({ layer, effect: asked, strength, dials = {}, remove, over_s = 1 }: Fx): Promise<string> {
  const { catalog, overrides } = useStore.getState();
  const master = layer === 'master';
  const effect = catalogEffect(asked);
  const chainNow = () => {
    const b = wallLayers().find((x) => x.id === layer);
    return b ? readChain(b, useStore.getState().catalog) : null;
  };
  const find = (): ChainEntry | undefined => {
    if (master) return (wall()?.post ?? []).filter((p) => p.effect === effect).map((p) => ({ ...p, params: p.params ?? {} })).at(-1);
    const c = chainNow();
    return [...(c?.source ? [c.source] : []), ...(c?.fx ?? [])].filter((e) => effectName(e.effect) === effect).at(-1);
  };
  if (!master && !chainNow()) throw new Error(`${layerName(layer)} is not on the wall yet: play a tile on it first`);
  const clean = cleanDials(effect, dials);
  const setStrength = (id: string, v: number) => (master ? setMasterEffectStrength(id, v) : onWall(() => setChainStrength(id, v)));
  const strengthOf = (id: string) => fxStrength(useStore.getState().overrides.live[id]);
  const where = master ? 'master' : layerName(layer);
  let entry = find();

  if (remove) {
    if (!entry) throw new Error(`${effect} is not on ${where}`);
    const isSource = !master && chainNow()?.source?.id === entry.id;
    if (isSource) throw new Error(`${effect} is the picture ${where} plays, not an effect on it: play another tile, or stop the row`);
    const id = entry.id;
    await glide(`strength ${id}`, () => strengthOf(id), (v) => setStrength(id, v), 0, Math.min(over_s, 10));
    const refused = await wallAnswer(() => onWall(() => void (master ? removeMasterEffect(id) : removeChainEffect(layer, id))));
    if (refused) throw new Error(`the engine refused it: ${refused}`);
    noteAct(`${where} − ${effect}`);
    return master ? masterText() : rowsText([layer]);
  }

  let on = layer;
  const added = !entry;
  if (added) {
    if (!needsClip(catalog[effect])) throw new Error(`${effect} makes its own picture (a generator): file it with add_to_deck, then vj_play it`);
    const refused = await wallAnswer(() => onWall(() => void (master ? addMasterEffect(effect) : (on = addChainEffect(layer, effect)))));
    if (refused) throw new Error(`the engine refused it, the wall is unchanged: ${refused}`);
    layer = on;
    entry = find();
    if (!entry) throw new Error(`${effect} did not land on ${where}: read vj_status`);
  }
  const id = entry!.id;
  // New to the chain it waits at strength 0, so its dials are set before anyone sees it.
  ride(id, clean, added ? 0 : over_s);
  const to = clamp(strength ?? (added ? 1 : 1 - (overrides.live[id]?.['@bypass'] ?? 0)), 0, 1);
  if (added || strength != null) void glide(`strength ${id}`, () => strengthOf(id), (v) => setStrength(id, v), to, over_s);
  noteAct(`${where} ${added ? '+' : '~'} ${effect}`);
  const dialsSaid = clean.map(([k, v]) => `${k}=${dialText(v)}`).join(', ');
  return `${where}: ${effect} ${added ? 'added' : 'changed'}, strength → ${pct(to)}${inS(over_s)}${dialsSaid ? `, ${dialsSaid}` : ''}`;
}

async function draft({ action, at }: { action: 'take' | 'clear'; at?: 'now' | 'bar' }): Promise<string> {
  if (action === 'clear') {
    await clearCues();
    noteAct('cleared the draft');
    return 'the draft is the wall again';
  }
  await settleDraft();
  const refused = await take({ now: at !== 'bar' });
  if (refused) throw new Error(`TAKE refused: ${refused}`);
  // The engine reports the fade a moment after it accepts; the wall is the draft once it ended.
  const until = async (idle: boolean, ms: number) => {
    for (const end = Date.now() + ms; Date.now() < end; await sleep(50)) {
      if (((useStore.getState().deck?.promote ?? 'idle') === 'idle') === idle) return;
    }
  };
  await until(false, 1000);
  await until(true, 30_000);
  await refreshLiveScene();
  noteAct('took the draft to the wall');
  const left = cued();
  return `${left.length ? `the fade ended, but these rows still differ from the draft: ${left.join(', ')}` : 'the draft is on the wall'}\n${wallText()}`;
}

const VERBS: Record<string, (args: any) => string | Promise<string>> = { status, play, mix, fx, draft };

async function run(act: Act): Promise<{ ok: boolean; text: string }> {
  try {
    const verb = VERBS[act.verb];
    if (!verb) throw new Error(`this desk doesn't know ${act.verb}: the app is older than the hub, rebuild it`);
    if (act.verb !== 'status') {
      if (!agentLive()) throw new Error('the AGENT switch is off, so the wall is the operator’s. They turn it on in the MCP lamp’s popover (top bar)');
      if (!useStore.getState().engineRunning) throw new Error('the engine is not running');
    }
    return { ok: true, text: await verb(act.args) };
  } catch (e) {
    return { ok: false, text: e instanceof Error ? e.message : String(e) };
  }
}

/** App-level: serve the hub's acts for the app's life. The app's own window only: a
 *  browser seat beside it would take acts meant for the desk. */
export function useAgentDesk() {
  useEffect(() => {
    if (!IN_TAURI) return;
    noteWall(useStore.getState().liveSceneJson);
    const unwatch = useStore.subscribe((s, prev) => {
      if (s.liveSceneJson !== prev.liveSceneJson) noteWall(s.liveSceneJson);
    });
    let stopped = false;
    void (async () => {
      while (!stopped) {
        if (useHub.getState().status?.state !== 'up') {
          await sleep(1000);
          continue;
        }
        if (agentLive()) await resumeOutput();
        try {
          const { act } = await hubCall<{ act: Act | null }>('GET', `/api/desk/next?wait=20&live=${agentLive() ? 1 : 0}`);
          if (act) await hubCall('POST', '/api/desk/done', { id: act.id, ...(await run(act)) });
        } catch {
          await sleep(1000);
        }
      }
    })();
    return () => {
      stopped = true;
      unwatch();
    };
  }, []);
}
