// Every operator action in one place. Components call these; these call the
// engine. Three rules shape them:
//
//  1. The aim decides what your controls touch (show-room D3). A FIRE click aims
//     at the wall, a CUE click at the draft (`store.aim`); layer faders, knob
//     pins and solo/mute write that *control leg*. Rooms other than Show touch
//     the draft. Masters are the exception:
//     they are the operator's final stage, so they write BOTH legs and a
//     TAKE never makes them jump (design spec: "masters live only in live").
//  2. Everything is editable on both legs. Aimed at the cue, a scene edit lands
//     on the draft and reaches the wall via TAKE. Aimed at the wall, it plays
//     there at once and lands on the draft too (`sceneCommit.ts::commitToWall`);
//     a wall dial plays as a pin and is saved into the draft's scene (`pin`).
//  3. Live writes are throttled, not debounced: a drag streams ~40 updates/s
//     to the engine. (The old 25 ms *debounce* never fired mid-drag — pointer
//     events arrive every ~16 ms — so faders only "landed" when you paused.)

import {
  clearMemory,
  clipTransport,
  feedParamSet,
  identitySet,
  packInfo,
  masterSet,
  paramList,
  liveSetParam,
  paramOverride,
  paramSet,
  previewSetSource,
  promote,
  pull,
  sceneGetState,
  transportSet,
  autosaveRestore,
  engineRestart,
  projectOpen,
  projectDelete,
  projectSaveAs,
  sessionSave,
  type ClipTransportState,
  type LegName,
  type ProjectInfo,
  type WallPin,
} from '../api/ipc';
import { askConfirm } from '../ui/ConfirmDialog';
import { brightnessKey, NO_BRIGHTNESS_KEYS, toggledOff, type BrightnessKey, type BrightnessKeys } from './brightness';
import { addGenerator, dormantClips, followDeck, followLayer, forgetDormantRow, layerName, markSeen, renameGroupRows, retireGroupRows, rowLayer, rowRef, setLayerLabel } from './decks';
import { effectLabel } from './effectLibrary';
import { newestEntryId, recordPin, recordSceneChange, resetHistory, setPinWriter, undo } from './history';
import { commitDraftMutation, commitOnLeg, commitSceneMutation, commitSceneMutationNow, commitSceneMutationPerFrame, commitSceneNow, commitSceneText, editsTheWall, refreshLiveScene, settleCommits, settleDraft } from './sceneCommit';
import {
  PLAIN_CLIP,
  canonical,
  effectName,
  groupTarget,
  crowdCaps,
  isDriver,
  layerTitle,
  layersAndStages,
  layersOnGroup,
  findLayerOrStage,
  needsClip,
  parseScene,
  prettify,
  regionName,
  rowOfLayer,
  rowOfSelect,
  sceneIds,
  sceneJsonFor,
  selectForTarget,
  stageAsLayer,
  targetGroup,
  targetName,
  toHex,
  type BlendMode,
  type Layer,
  type Stage,
  targetOfSelect,
  uniqueId,
} from './scene';
import { clipPlayerOf, isGeneratorLayer, playSlot, stopSlot, type Playable, type RowRef } from './clips';
import { autopilotRetriggered } from './rowAutopilot';
import { readChain, writeChain, type Chain, type ChainEntry, type ChainWrite } from './fxChain';
import { legOf, useStore, type Aim, type AudioFeature, type EffectInput, type Masters, type MastersState, type OverrideTable, type TransportPayload } from './store';

// ---------- throttle ----------

const lastSent: Record<string, number> = {};
const trailing: Record<string, { timer: number; fn: () => unknown }> = {};
/** Sends still on their way to the engine (`fn`'s promise, when it returns one). */
const sending = new Set<Promise<unknown>>();

function send(key: string, fn: () => unknown) {
  lastSent[key] = performance.now();
  const p = Promise.resolve(fn());
  sending.add(p);
  void p.finally(() => sending.delete(p));
}

/** Leading + trailing throttle per key: first event goes now, the latest
 *  value always lands, never more than one send per `ms`. */
function throttled(key: string, ms: number, fn: () => unknown) {
  const wait = (lastSent[key] ?? 0) + ms - performance.now();
  if (trailing[key] != null) window.clearTimeout(trailing[key].timer);
  if (wait <= 0) {
    // The superseded write goes too, or `flushThrottled` would send it after this one.
    delete trailing[key];
    send(key, fn);
  } else {
    const timer = window.setTimeout(() => {
      delete trailing[key];
      send(key, fn);
    }, wait);
    trailing[key] = { timer, fn };
  }
}

/** Every throttled write out now, resolved once the engine has answered them all. */
async function flushThrottled() {
  flushLiveMods();
  for (const [key, { timer, fn }] of Object.entries(trailing)) {
    window.clearTimeout(timer);
    delete trailing[key];
    send(key, fn);
  }
  await Promise.allSettled([...sending]);
}

const warn = (what: string) => (e: unknown) => console.warn(what, e);

/** A re-root drops throttled writes still aimed at the previous engine and
 *  the blackout/flash/freeze memories of the previous room. */
export function resetActionState() {
  for (const k of Object.keys(trailing)) {
    window.clearTimeout(trailing[k].timer);
    delete trailing[k];
  }
  brightnessKeys = NO_BRIGHTNESS_KEYS;
  speedOff = null;
  // Clip transport writes and edge fades queued for the previous show's layers / regions.
  for (const queue of clipQueues.values()) queue.length = 0;
  fadeQueued = null;
  liveModQueue.clear();
  resetHistory();
}

// ---------- projects (A1) ----------

/** A whole-show act (open, save as, delete, restart, restore): settle in-flight
 *  scene edits into the current show first (`settle`), toast the outcome, true on success. */
async function showAct<T>(run: () => Promise<T>, ok: (r: T) => string, settle = true): Promise<boolean> {
  const st = useStore.getState();
  if (settle) await settleCommits();
  try {
    st.toast(ok(await run()), 'ok');
    return true;
  } catch (e) {
    st.toast(String(e), 'bad');
    return false;
  }
}

const took = (info: ProjectInfo) => `${info.elapsed_ms ?? '?'} ms`;

/** Switch projects: settle in-flight scene edits into the old project, then
 *  re-root the engine. Hydrate follows from the engine coming back (App). */
export const openProject = (scenePath: string) =>
  showAct(() => projectOpen(scenePath), (info) => `Opened ${info.name} · ${took(info)}`);

/** "Save as…" (studio D2): settle the scene, save the session, fork the
 *  show into a sibling folder and open the fork. True on success. */
export const saveProjectAs = (name: string) =>
  showAct(
    async () => {
      await sessionSave().catch(() => {}); // no engine → the file on disk is current
      return projectSaveAs(name);
    },
    (info) => `Saved as ${info.name} — now editing the copy · ${took(info)}`
  );

/** Move a closed show's folder to the Trash. True on success. */
export const deleteProject = (p: { name: string; scene_path: string }) =>
  showAct(() => projectDelete(p.scene_path), () => `Moved ${p.name} to the Trash`, false);

/** Re-boot the engine on the current project — the crash recovery button. */
export const restartEngine = () => showAct(engineRestart, (info) => `Engine restarted · ${took(info)}`);

/** Roll the show back to its auto-save snapshot and reboot the engine on it.
 *  In-flight edits settle first, so what gets replaced is kept whole beside it
 *  (`.wzrd/autosave.before-restore.json`). */
export const restoreAutosave = () => showAct(autosaveRestore, (info) => `Restored the auto-save · ${took(info)}`);

export function controlLeg(): LegName {
  return legOf(useStore.getState());
}

// ---------- the aim: fire and cue (show-room D2, D3) ----------

/** Put the hands on a leg: the side panel, the dials and the stage follow. */
export function setAim(aim: Aim) {
  useStore.getState().setAim(aim);
}

/** Play a slot on a row (a deck row key) on the aimed leg; its NEW mark goes. */
function playOnRow(slot: Playable, row: string) {
  const ref = rowRef(row);
  if (!ref) return useStore.getState().toast('Drag it onto a layer’s row first', 'warn');
  const id = playSlot(slot, ref);
  if (id && id !== ref.layer) void followLayer(ref.layer, id);
  if (id) markSeen(slot.path);
}

/** FIRE: play a deck slot on the wall now (the row's clip fade applies), mirrored
 *  onto the draft; the aim goes to the wall. On the wall already: RETRIGGER it there
 *  (never a stop: stopping is the row header's ■ on the aimed leg). */
export function fireSlot(slot: Playable, row: string, playing: boolean) {
  setAim('wall');
  const layer = rowLayer(row);
  if (layer) void followDeck(layer);
  if (playing && layer) return retrigger(layer, slot);
  playOnRow(slot, row);
}

/** Restart the clip a layer plays on the wall from its in point (its out point when
 *  it runs in reverse), playing; the draft's copy runs on. A generator has no
 *  playhead: the click only aims its row. Runtime, like a scrub: no scene edit. */
function retrigger(layer: string, slot: Playable) {
  aimLayer(layer);
  const player = slot.generator ? null : clipPlayerOf(useStore.getState().liveSceneJson, layer);
  if (!player) return;
  autopilotRetriggered(layer);
  // The engine clamps a seek into the trim: 0 lands on the in point, a huge one on the out.
  clipSeek(player, 'live', (slot.settings?.rate ?? 1) < 0 ? 1e9 : 0, { pause: false });
}

/** CUE: the aim (and the stage, PREVIEW) go to the cue. A slot the draft doesn't
 *  play yet plays there (in place of the row's last cue); one it plays already (a
 *  cue, or the wall's clip the draft mirrors) only aims that row's layer, so you can
 *  edit it in the draft and TAKE it. A cue never removes: the row's stop on the cue
 *  or CLEAR does. */
export function cueSlot(slot: Playable, row: string, onDraft: boolean) {
  setAim('cue');
  const layer = rowLayer(row);
  if (layer) void followDeck(layer);
  if (onDraft) return aimRow(row);
  playOnRow(slot, row);
}

/** Aim at a deck row (↑/↓, its header): its layer, on whichever leg the aim is. */
export function aimRow(row: string) {
  const layer = rowLayer(row);
  if (layer) aimLayer(layer);
}

/** Aim the side panel at a layer (a row header, the stage's "lit by"). */
export function aimLayer(id: string) {
  // One store write: every selector runs once, not four times.
  useStore.setState({ selectedLayerId: id, selectedRegionId: null, selectedGroupId: null, regionSet: [] });
}

/** Stop on one leg whatever a row's layer plays there (just `path`, given one): an
 *  OFF DECK tile. */
export function stopRow(row: string, aim: Aim, path?: string) {
  setAim(aim);
  const layer = rowLayer(row);
  if (layer) stopSlot(layer, path);
}

/** The row header's ■ and the M key: stop whatever the layer plays on the aimed leg
 *  (the wall now, or a stop cued in the draft); it stays, dark, with its effects and
 *  faders. A scene edit like any stop, so the engine fades it out over the CLIP fade
 *  master (render-engine.md "Clip fades"), never a cut. */
export function stopLayer(layer: string) {
  stopSlot(layer);
}

// ---------- deck ----------

/** Keep the engine's preview source on the show room's leg (App.tsx). It isn't an
 *  operator control any more: the monitor pins its own source, this only aims the
 *  `drivers` / `frame_stats` channels. */
export async function syncPreviewSource(leg: LegName) {
  const st = useStore.getState();
  if (st.deck?.preview_source === leg) return;
  try {
    await previewSetSource(leg);
    // Optimistic: the sticky `deck` echo confirms within a frame.
    const now = useStore.getState();
    if (now.deck) now.setDeck({ ...now.deck, preview_source: leg });
    // Pins still in their throttle window first, or the re-read drops them from the store.
    await flushThrottled();
    hydrateOverrides(leg);
  } catch (e) {
    st.toast(String(e), 'bad');
  }
}

export type Quantize = 'bar' | 'now';
let quantize: Quantize = 'bar';
export const getQuantize = () => quantize;
export function setQuantize(q: Quantize) {
  quantize = q;
}

/** TAKE — crossfade the projector to design over the clip-fade master. What it sends
 *  is the draft as the operator sees it at the press: the writes still on their
 *  way go out first, and the engine fixes what goes at the promote (render-engine
 *  §2.6): the draft stays editable, but nothing done while the TAKE waits for the
 *  bar line reaches the wall.
 *  The marks below are read at the press for the same reason: a group edited
 *  during the wait goes with the next one, not this one.
 *  Resolves to null, or why the engine refused it. */
export async function take(opts?: { now?: boolean }): Promise<string | null> {
  const st = useStore.getState();
  const fadeS = st.masters?.clipFade ?? 0.5;
  const q: Quantize = opts?.now ? 'now' : quantize;
  const groups = st.groupsPending;
  const agent = st.agentCues;
  // A group edit made during the wait sets it again: that one goes with the next TAKE.
  if (groups) st.setGroupsPending(false);
  try {
    await flushThrottled();
    await settleDraft();
    await clearDesignSolo();
    await holdCrowdDown();
    await promote(Math.round(fadeS * 1000), q);
    // What an agent cued is on the wall now; one it cues during the wait stays tagged.
    const now = useStore.getState();
    now.setAgentCues(now.agentCues.filter((id) => !agent.includes(id)));
    return null;
  } catch (e) {
    if (groups) useStore.getState().setGroupsPending(true);
    st.toast(`TAKE refused — ${e}`, 'warn');
    return String(e);
  }
}

/** Solo never crosses a TAKE: it's a way of looking at one layer, and carried
 *  over it would hide whatever else the TAKE is bringing to the wall. (The wall's
 *  own solo ends there too: live adopts design's overrides.) Awaited, unthrottled:
 *  the engine has to have it before the promote copies the table. */
async function clearDesignSolo() {
  const st = useStore.getState();
  const soloed = Object.entries(st.overrides.design)
    .filter(([, row]) => (row[MIX.solo] ?? 0) > 0.5)
    .map(([layer]) => layer);
  for (const layer of soloed) st.patchOverride('design', layer, MIX.solo, null);
  await Promise.all(soloed.map((layer) => paramOverride(layer, MIX.solo, null, 'design')));
}

/** A TAKE never brings a turned-down crowd back up. Live adopts design's overrides
 *  at the swap, so a draft reader (a layer showing a feed) brighter than the wall's
 *  would raise the crowd with an unrelated TAKE: the draft never had the wall's
 *  turn-down (it lacked the reader then, or got it back from the Console's "Add
 *  Crowd layer"), or kept an older pin. Each draft reader is capped at the wall's
 *  level for its feed (`scene.ts::crowdCaps`). Only the operator's hand on the wall
 *  fader raises the crowd; a TAKE can still lower it. Awaited, unthrottled, like
 *  `clearDesignSolo`. */
async function holdCrowdDown() {
  const st = useStore.getState();
  const held = crowdCaps(st.liveSceneJson, st.overrides.live, st.sceneJson, st.overrides.design);
  if (!held.length) return;
  for (const [id, cap] of held) st.patchOverride('design', id, MIX.opacity, cap);
  await Promise.all(held.map(([id, cap]) => paramOverride(id, MIX.opacity, cap, 'design')));
  st.toast('Crowd layer stays down on the wall — raise its fader there to bring the crowd back', 'info');
}

/** Put the draft back as it is now: CLEAR replaces it with one click, so the toast
 *  offers the way back (no confirm dialogs mid-set). */
function draftSnapshot(): () => void {
  const was = useStore.getState();
  const json = was.sceneJson;
  const pins = structuredClone(was.overrides.design);
  const agent = was.agentCues;
  return () => {
    const now = useStore.getState();
    for (const [layer, row] of Object.entries(now.overrides.design)) {
      for (const param of Object.keys(row)) if (pins[layer]?.[param] == null) writePin(layer, param, null, 'design');
    }
    for (const [layer, row] of Object.entries(pins)) {
      for (const [param, value] of Object.entries(row)) writePin(layer, param, value, 'design');
    }
    now.setAgentCues(agent);
    void commitSceneNow(json);
  };
}

const draftHasEdits = () => {
  const st = useStore.getState();
  return designDiffers(st.sceneJson, st.liveSceneJson, st.overrides.design, st.overrides.live);
};

/** CLEAR (was PULL): drop every cue. The draft becomes the wall again (scene +
 *  controls, the engine's `pull`), with an Undo toast. */
export async function clearCues() {
  // An edit still on its way (a dial's debounced push, a throttled pin) goes first:
  // landing after the pull it would put that cue back under a draft that reads clear.
  await flushThrottled();
  await settleDraft();
  const st = useStore.getState();
  const undo = draftHasEdits() ? draftSnapshot() : null;
  if (!undo) return st.toast('Nothing cued: the draft is the wall', 'info', { ms: 1500 });
  try {
    const before = st.sceneJson;
    await pull();
    st.setAgentCues([]);
    await resyncDesign();
    recordSceneChange(before, useStore.getState().sceneJson, 'you', 'Cleared the cues');
    st.toast('Cues cleared: the draft is the wall again', 'info', { action: { label: 'Undo', run: undo } });
  } catch (e) {
    st.toast(`CLEAR refused — ${e}`, 'warn');
  }
}

/** Re-read both legs' scenes + override tables (after promote/pull/boot). */
async function resyncDesign() {
  const st = useStore.getState();
  try {
    const [d, l] = await Promise.all([sceneGetState('design'), sceneGetState('live')]);
    if (d?.json) st.setSceneJson(d.json);
    if (l?.json) st.setLiveSceneJson(l.json);
  } catch (e) {
    console.warn('resync scenes', e);
  }
  hydrateOverrides('design');
  hydrateOverrides('live');
}

export function hydrateOverrides(leg: LegName) {
  paramList(leg)
    .then((r) => useStore.getState().setOverrides(leg, r?.overrides ?? {}))
    .catch(warn('param.list'));
}

/** Design holds something the crowd hasn't seen: a different scene, or
 *  different per-leg overrides (mixer `@mute`/`@opacity`/`@bypass`) —
 *  TAKE copies those too, so a design-only mute is a pending change. A dial's
 *  pin counts as its value, so a wall pin and the same value saved into the
 *  draft's scene are equal (show-room D3: wall tweaks are saved, they must not
 *  arm TAKE). Tempo is ignored: TAP moves both legs live, only scene.json's copy
 *  trails on design. (Shared `ui.slider` knob values aren't mirrored in the
 *  store, so they don't count.) Without override tables, scenes only. */
function designDiffers(
  designJson: string,
  liveJson: string,
  designOverrides?: OverrideTable,
  liveOverrides?: OverrideTable
): boolean {
  if (!designJson || !liveJson) return false;
  return legKey(designJson, designOverrides) !== legKey(liveJson, liveOverrides);
}

const NEUTRAL: Record<string, number> = { '@mute': 0, '@opacity': 1, '@bypass': 0 };

/** One leg as a comparable string: its scene with each dial pin folded in as the
 *  value it plays, plus its mixer overrides (no-op entries and solo dropped: solo
 *  never crosses, see `clearDesignSolo`). Layer order is left out: light adds up, so
 *  order is display only, and a row drag (`moveLayer`, the draft alone) must not arm
 *  TAKE. Memoise per leg: a fader drag changes one leg's pins. */
export function legKey(json: string, pins?: OverrideTable): string {
  const s = parseScene(json);
  if (!s) return json;
  delete s.transport;
  // Order is invisible while every layer adds; a layer blending another way makes
  // the row order part of the picture, so then a reorder arms TAKE.
  if (s.layers?.every((b) => (b.blend ?? 'add') === 'add')) s.layers = [...s.layers].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const mix: OverrideTable = {};
  if (pins) {
    const rows = new Map(layersAndStages(s.layers ?? []).map((b) => [b.id, b]));
    for (const [layer, row] of Object.entries(pins)) {
      for (const [p, v] of Object.entries(row)) {
        if (p.startsWith('@')) {
          if (p !== MIX.solo && NEUTRAL[p] !== v) (mix[layer] ??= {})[p] = v;
          continue;
        }
        const b = rows.get(layer);
        if (b) b.params = { ...(b.params ?? {}), [p]: v };
      }
    }
  }
  return canonical(JSON.stringify(s, roundNumbers)) + '\n' + canonical(JSON.stringify(mix, roundNumbers));
}

/** The engine echoes pins as f32 (0.42 → 0.41999998…): compare to 5 decimals, or a
 *  wall dial saved into the draft would arm TAKE. */
const roundNumbers = (_k: string, v: unknown) => (typeof v === 'number' ? Math.round(v * 1e5) / 1e5 : v);

/** Rows a TAKE will fire: the layers whose draft differs from the wall (new,
 *  changed or gone), named as their rows are (`decks.ts::layerName`). `agent` marks an agent's cue
 *  (decision 7: TAKE fires them with yours). */
export type PendingRow = { layer: string; row: string; change: 'new' | 'changed' | 'gone'; agent: boolean };
export function pendingRows(designJson: string, liveJson: string, designPins: OverrideTable, livePins: OverrideTable, agentCues: string[]): PendingRow[] {
  const legLayers = (json: string, pins: OverrideTable) => {
    const out = new Map<string, { key: string; layer: Layer }>();
    for (const b of parseScene(json)?.layers ?? []) {
      const one = JSON.stringify({ layers: [b] });
      const own = Object.fromEntries([b.id, ...(b.stages ?? []).map((st) => st.id)].filter((id) => pins[id]).map((id) => [id, pins[id]]));
      out.set(b.id, { key: legKey(one, own), layer: b });
    }
    return out;
  };
  const d = legLayers(designJson, designPins);
  const l = legLayers(liveJson, livePins);
  const out: PendingRow[] = [];
  const row = (b: Layer) => layerName(b.id);
  for (const [id, x] of d) {
    const w = l.get(id);
    if (!w || w.key !== x.key) out.push({ layer: id, row: row(x.layer), change: w ? 'changed' : 'new', agent: agentCues.includes(id) });
  }
  for (const [id, w] of l) if (!d.has(id)) out.push({ layer: id, row: row(w.layer), change: 'gone', agent: agentCues.includes(id) });
  return out;
}

// ---------- masters (both legs) ----------

/** When each master was last written from the desk. The engine echoes every
 *  `master.set` on the `masters` channel, a throttle and a telemetry batch later:
 *  mid-drag that echo is a value the fader has already left. */
const masterWroteAt: Record<string, number> = {};
const MASTER_ECHO_MS = 300;

/** A `masters` frame for the store: a master written here a moment ago keeps the
 *  desk's value (the last write always reaches the engine, so they end up equal).
 *  Without this a fast drag is pulled back to where it was two writes ago, and a
 *  hardware fader loses its pickup (`midi.ts::ride`) and stops moving its target. */
export function mergeMastersEcho(echo: MastersState): MastersState {
  const mine = useStore.getState().masters;
  if (!mine) return echo;
  const now = performance.now();
  const out = { ...echo, live: { ...echo.live }, design: { ...echo.design } };
  for (const [name, at] of Object.entries(masterWroteAt)) {
    if (now - at >= MASTER_ECHO_MS) {
      delete masterWroteAt[name];
    } else if (name in mine.live) {
      const k = name as keyof Masters;
      out.live[k] = mine.live[k];
      out.design[k] = mine.design[k];
    } else {
      Object.assign(out, { [name]: mine[name as keyof MastersState] });
    }
  }
  return out;
}

export function setMaster(name: keyof Masters, value: number) {
  masterWroteAt[name] = performance.now();
  const st = useStore.getState();
  if (st.masters) {
    st.setMasters({
      ...st.masters,
      live: { ...st.masters.live, [name]: value },
      design: { ...st.masters.design, [name]: value },
    });
  }
  throttled(`master:${name}`, 25, () =>
    Promise.all([
      masterSet(name, value, 'live').catch(warn('master.set live')),
      masterSet(name, value, 'design').catch(warn('master.set design')),
    ])
  );
}

/** An engine-wide master (not per leg): the store at once, the engine throttled. */
function setEngineMaster(name: 'clipFade' | 'clipFadeMode' | 'wallCorrection' | 'clipSound', value: number) {
  masterWroteAt[name] = performance.now();
  const st = useStore.getState();
  if (st.masters) st.setMasters({ ...st.masters, [name]: value });
  throttled(`master:${name}`, 25, () => masterSet(name, value).catch(warn(`master.set ${name}`)));
}

/** The clip-fade master: seconds a layer's clip takes to change (0 = cut), and a TAKE's fade. */
export const setClipFade = (seconds: number) => setEngineMaster('clipFade', seconds);
export const setClipFadeMode = (mode: number) => setEngineMaster('clipFadeMode', mode);
/** Wall correction, 0..1: full brightness (0) traded for the wall's true colours (1). */
export const setWallCorrection = (strength: number) => setEngineMaster('wallCorrection', strength);
/** The marked decks' clip sound, 0..1. Leaving 0 picks the Mac's sound output of that moment. */
export const setClipSound = (volume: number) => setEngineMaster('clipSound', volume);

/** BLACKOUT (brightness, B) and FLASH (held F) share one memory (`brightness.ts`, where
 *  their overlap is ruled); FREEZE (speed: stop time) toggles the same way on its own. */
let brightnessKeys: BrightnessKeys = NO_BRIGHTNESS_KEYS;
let speedOff: number | null = null;
function pressBrightness(key: BrightnessKey) {
  const m = useStore.getState().masters?.live;
  if (!m) return;
  const next = brightnessKey(brightnessKeys, m.brightness, key);
  brightnessKeys = next.keys;
  if (next.set != null) setMaster('brightness', next.set);
}
export const toggleBlackout = () => pressBrightness('blackout');
/** FLASH (momentary): master to full-blast (`BRIGHTNESS_MAX`) while held. */
export const flash = (on: boolean) => pressBrightness(on ? 'flash-down' : 'flash-up');
export function toggleFreeze() {
  const m = useStore.getState().masters?.live;
  if (!m) return;
  const next = toggledOff(speedOff, m.speed);
  speedOff = next.remembered;
  setMaster('speed', next.set);
}

// ---------- layer mixer + knob pins (control leg) ----------

/** The layer mixer's reserved override keys. `@opacity` (the row header's fader)
 *  crosses to the draft and survives a TAKE; only `@solo` stays on its leg. Mute and
 *  solo have no button any more (the header's ■ stops instead): an old session's pin
 *  still plays, and the header's MUTED / SOLO chip releases it (`releaseMuteSolo`).
 *  The engine drops an old `@wall` pin at load (retired 2026-11-07). */
export const MIX = { opacity: '@opacity', mute: '@mute', solo: '@solo' } as const;

export function pin(layer: string, param: string, value: number | null, leg = controlLeg()) {
  // Design pins are undoable (history.ts); the wall's aren't — undo never
  // touches it, and the live → design copy below is a side effect, not an edit.
  if (leg === 'design') recordPin(layer, param, useStore.getState().overrides.design[layer]?.[param] ?? null, value);
  writePin(layer, param, value, leg);
  // What you play on the wall survives a TAKE: live adopts design's overrides at
  // the swap, so a live pin also reaches the draft (when it has that layer).
  // Otherwise a TAKE of an unrelated clip would jump this layer back in front of
  // the crowd. Solo stays apart: it never crosses (`clearDesignSolo`).
  if (leg !== 'live' || param === MIX.solo || !draftHasLayer(layer)) return;
  if (param.startsWith('@') || !saveWallDial(layer, param, value)) writePin(layer, param, value, 'design');
}

/** A wall dial is a decision, not an experiment (show-room decision 10): its value is
 *  written into the draft's scene, so it reaches scene.json, and any draft pin on it
 *  goes. The wall keeps playing it as a pin (zero rebuild); TAKE then puts the value
 *  in the wall's scene and the pin clears. Released (`value` null), the draft goes
 *  back to the wall's scene value. False when it can't be saved as a value (a
 *  modulated dial: the pin freezes the modulation, so it stays a pin). */
function saveWallDial(layer: string, param: string, value: number | null): boolean {
  const st = useStore.getState();
  const draft = findLayerOrStage(parseScene(st.sceneJson), layer);
  if (!draft || isDriver(draft.params?.[param])) return false;
  const wallValue = findLayerOrStage(parseScene(legSceneJson('live')), layer)?.params?.[param];
  const next = value ?? (typeof wallValue === 'number' ? wallValue : undefined);
  if (st.overrides.design[layer]?.[param] != null) writePin(layer, param, null, 'design');
  if (next === undefined) return true;
  throttled(`wallsave:${layer}:${param}`, 60, () =>
    commitDraftMutation((s) => {
      const b = findLayerOrStage(s, layer);
      if (b && !isDriver(b.params?.[param])) b.params = { ...(b.params ?? {}), [param]: next };
      return s;
    })
  );
  return true;
}

setPinWriter((layer, param, value) => writePin(layer, param, value, 'design'));

function writePin(layer: string, param: string, value: number | null, leg: LegName) {
  useStore.getState().patchOverride(leg, layer, param, value);
  throttled(`pin:${leg}:${layer}:${param}`, 25, () =>
    paramOverride(layer, param, value, leg).catch(warn('param.set override'))
  );
}

/** A shared knob (a `ui.slider` driver: one value every layer bound to it reads)
 *  on a leg. Not scene content and not a layer pin: the engine keeps it per leg. */
export function setSharedKnob(name: string, value: number, leg = controlLeg()) {
  throttled(`knob:${leg}:${name}`, 25, () => paramSet(name, value, leg).catch(warn('param.set knob')));
}

/** A dial, fader or mute on one layer of the piece playing on a feed. Not scene
 *  content and on no leg, so neither `sceneCommit` nor the pins above: the engine holds
 *  it for that piece's turn. A write still waiting when the piece changes is dropped,
 *  or a shared layer id would catch it. */
export function pinFeedLayer(feed: string, layer: string, param: string, value: number | null) {
  const st = useStore.getState();
  const piece = st.feeds[feed]?.playing;
  st.patchFeedOverride(feed, layer, param, value);
  throttled(`feed:${feed}:${layer}:${param}`, 25, () => {
    if (useStore.getState().feeds[feed]?.playing !== piece) return;
    feedParamSet(feed, layer, param, value).catch(warn('param.set feed'));
  });
}

/** Pins arrive at pointer rate: the draft's layer (and stage) ids are parsed once per scene. */
let draftIds: { json: string; ids: Set<string> } = { json: '', ids: new Set() };
function draftHasLayer(layer: string): boolean {
  const json = useStore.getState().sceneJson;
  if (json !== draftIds.json) {
    draftIds = { json, ids: new Set(sceneIds(parseScene(json))) };
  }
  return draftIds.ids.has(layer);
}

export function mixOf(layer: string, leg = controlLeg()) {
  const row = useStore.getState().overrides[leg][layer] ?? {};
  return {
    opacity: row[MIX.opacity] ?? 1,
    mute: (row[MIX.mute] ?? 0) > 0.5,
    solo: (row[MIX.solo] ?? 0) > 0.5,
  };
}

export function setOpacity(layer: string, v: number) {
  pin(layer, MIX.opacity, v >= 0.999 ? null : v);
}
/** An old session's mute or solo pin on the aimed leg, released (the header's
 *  MUTED / SOLO chip): there is no button left to set or clear either. */
export function releaseMuteSolo(layer: string) {
  const m = mixOf(layer);
  if (m.mute) pin(layer, MIX.mute, null);
  if (m.solo) pin(layer, MIX.solo, null);
}

/** Wipe a memory layer's kept picture on the room's leg, so it regrows from empty.
 *  A runtime act like pausing a clip: no scene edit, no undo, nothing crosses to the other leg. */
export function clearLayerMemory(layer: string) {
  clearMemory(layer, controlLeg()).catch((e) => useStore.getState().toast(`Clear memory: ${e}`, 'bad'));
}

/** A layer's clip transport on one leg (`clip.transport`): runtime like the memory
 *  wipe above, the engine holds the pause and the scene never does. Writes go out
 *  one at a time, in order, per layer + leg; queued seeks collapse into the newest.
 *  `onState` gets the engine's answer to each write that went out. */
type ClipOp = { pause?: boolean; seek?: number; onState?: (s: ClipTransportState) => void };
const clipQueues = new Map<string, ClipOp[]>();

/** A transport write is still going out for this layer + leg: a position poll
 *  would show a cursor from before it. */
export const clipTransportBusy = (layer: string, leg: LegName) => clipQueues.has(`${leg}\0${layer}`);

export function clipPause(layer: string, leg: LegName, paused: boolean, onState?: ClipOp['onState']) {
  sendClipOp(layer, leg, { pause: paused, onState });
}

/** Seek to `seconds`; `pause` also pauses (or plays) in the same write. */
export function clipSeek(layer: string, leg: LegName, seconds: number, opts: { pause?: boolean; onState?: ClipOp['onState'] } = {}) {
  sendClipOp(layer, leg, { seek: seconds, ...opts });
}

function sendClipOp(layer: string, leg: LegName, op: ClipOp) {
  const key = `${leg}\0${layer}`;
  const queued = clipQueues.get(key);
  if (queued) {
    const last = queued.at(-1);
    if (op.pause == null && op.seek != null && last && last.pause == null && last.seek != null) Object.assign(last, op);
    else queued.push(op);
    return;
  }
  const queue = [op];
  clipQueues.set(key, queue);
  void (async () => {
    while (queue.length) {
      const { onState, ...write } = queue.shift()!;
      try {
        // Not `onState?.(await …)`: a missing onState would skip the write itself.
        const state = await clipTransport(layer, leg, write);
        onState?.(state);
      } catch {
        /* the poll reports a clip that went away */
      }
    }
    clipQueues.delete(key);
  })();
}

// ---------- structure (design scene edits) ----------

/** One layer's dial edit; `draftOnly` when its wall half went another way. A
 *  drag moves these on every pointer event: at most one write per frame. */
function mutateLayer(id: string, fn: (b: Layer) => Layer | void, draftOnly = false) {
  (draftOnly ? commitDraftMutation : commitSceneMutationPerFrame)((scene) => {
    const i = (scene.layers ?? []).findIndex((b: Layer) => b.id === id);
    if (i >= 0) {
      scene.layers[i] = fn(scene.layers[i]) ?? scene.layers[i];
    } else {
      // A stage's dials: edited in place (`findLayerOrStage`), never replaced.
      const stage = findLayerOrStage(scene, id);
      if (stage) fn(stage as Layer);
    }
    return scene;
  });
}

export function setSceneParam(layer: string, param: string, value: any) {
  if (isMasterEffect(layer)) return setMasterEffectParam(layer, param, value);
  mutateLayer(layer, (b) => {
    b.params = { ...(b.params ?? {}), [param]: value };
  });
}

// ---------- layer edits (Design: a row's +, an effect card, the inspector header) ----------

const draftLayers = (): Layer[] => parseScene(useStore.getState().sceneJson)?.layers ?? [];

/** Scene params for an effect's inputs, keeping values `prev` already has. */
function defaultsFor(inputs: EffectInput[], prev: Record<string, any> = {}): Record<string, any> {
  const out: Record<string, any> = {};
  for (const i of inputs) {
    if (prev[i.name] !== undefined) out[i.name] = prev[i.name];
    // An `image` input has no default: a clip arrives from the clip grid.
    else if (i.type === 'image') continue;
    else if (i.type === 'color') out[i.name] = toHex(i.default);
    else out[i.name] = Number(i.default) || 0;
  }
  return out;
}

/** `params` minus the dials still at `inputs`' defaults: only what the operator
 *  moved carries over an effect switch; the rest starts at the new effect's defaults. */
function movedDials(params: Record<string, any>, inputs: EffectInput[]): Record<string, any> {
  const out = { ...params };
  for (const i of inputs) {
    const v = params[i.name];
    const untouched =
      i.type === 'color'
        ? (typeof v === 'string' || Array.isArray(v)) && toHex(v) === toHex(i.default)
        // Tolerance: the engine reports defaults as f32 (0.82 → 0.81999…).
        : typeof v === 'number' && Math.abs(v - (Number(i.default) || 0)) < 1e-4;
    if (untouched) delete out[i.name];
  }
  return out;
}

/**
 * A new layer (show-room D5), selected, its row at the end of the deck. With no
 * effect (the "+ New layer" popover) it is a plain clip layer that lands **on the
 * wall, dark** (nothing changes in front of the crowd; the first clip fired on its
 * row lights it, no TAKE). With an effect (a dark region's "+ Add effect") it shows
 * light, so it is built as a cue, as before. `name` → its id, and its display name
 * when the id can't spell it ("Front windows" → `front_windows`).
 */
export function createLayer({ select, name, effect, cue }: { select: any; name?: string; effect?: string; cue?: boolean }): string {
  setAim(effect || cue ? 'cue' : 'wall');
  const { pack, catalog } = useStore.getState();
  const taken = new Set([useStore.getState().sceneJson, useStore.getState().liveSceneJson].flatMap((j) => layersAndStages(parseScene(j)?.layers ?? []).map((b) => b.id)));
  const id = uniqueId(name ?? layerTitle({ id: 'layer', select, effect: PLAIN_CLIP }, pack), taken);
  const fx = effect ?? PLAIN_CLIP;
  commitSceneMutation((s) => {
    s.layers = [...(s.layers ?? []), { id, select: structuredClone(select), effect: fx, params: defaultsFor(catalog[fx]?.inputs ?? []) }];
    return s;
  });
  if (name) void setLayerLabel(id, name);
  aimLayer(id);
  return id;
}

/** What a set of regions becomes as a selector (D5): every region → `all` (regions
 *  added later join it); one → that region; exactly a group's members → that group;
 *  any other set → a new group named after the layer, written to `identity.json`
 *  first. `merge`: one surface (a clip spans them) rather than each separately. */
export async function selectorFor(regions: string[], merge: boolean, name: string): Promise<any | null> {
  const st = useStore.getState();
  const pack = st.pack;
  if (!pack || !regions.length) return null;
  if (regions.length === pack.regions.length) return merge ? { all: true, merge: true } : { all: true };
  if (regions.length === 1) return { region: regions[0] };
  const same = pack.groups.find((g) => g.members.length === regions.length && regions.every((r) => g.members.includes(r)));
  let group = same?.id;
  if (!group) {
    group = uniqueId(name, new Set(pack.groups.map((g) => g.id)));
    if (!(await writeGroups({ [group]: regions }, 'Couldn’t make the group for this layer'))) return null;
  }
  return merge ? { group, merge: true } : { group };
}

/** A layer lights something else (its header's "lights: …", the same popover as
 *  "+ New layer"). On the wall it plays there at once, like every wall edit. */
export function setLayerSelect(id: string, select: any) {
  editLayer(id, (b) => {
    b.select = structuredClone(select);
  });
  const st = useStore.getState();
  st.setSelectedRegionId(null);
  st.setSelectedGroupId(null);
}

/** How a layer's light meets the layers above it in the deck (its header's blend
 *  dropdown). On the wall it changes at once, like the target. */
export function setLayerBlend(id: string, mode: BlendMode) {
  editLayer(id, (b) => {
    if (mode === 'add') delete b.blend;
    else b.blend = mode;
  });
}

/** An effect card dropped on a deck row: it goes on the end of that layer's chain,
 *  as "+ Add effect" would. A generator card files a slot, like a clip dropped
 *  there: it doesn't start. Returns the layer the effect went on, null when none. */
export function dropEffectOnRow(row: string, effect: string, at?: number): string | null {
  const st = useStore.getState();
  if (!needsClip(st.catalog[effect])) {
    void addGenerator(effect, row, at);
    return null;
  }
  const layer = rowLayer(row);
  if (!layer) return null;
  const onLeg = parseScene(legSceneJson(controlLeg()))?.layers?.some((b) => b.id === layer);
  if (!onLeg) {
    st.toast(`That layer isn’t ${controlLeg() === 'live' ? 'on the wall' : 'in the draft'}: play one of its clips first`, 'info');
    return null;
  }
  const shown = addChainEffect(layer, effect);
  aimLayer(shown);
  return shown;
}

/** Put another effect on a layer: what the operator moved carries over, the rest
 *  starts at the new effect's defaults. Returns the layer now showing it: a playing
 *  generator takes a clip effect as a new layer that reads it, and turning that effect
 *  off gives the generator back its own. */
function switchLayerEffect(id: string, name: string): string {
  const { catalog } = useStore.getState();
  let shown = id;
  commitSceneMutationNow((s) => {
    const i = (s.layers ?? []).findIndex((x: Layer) => x.id === id);
    const b: Layer | undefined = s.layers?.[i];
    if (!b) return s;
    // `?? []`: a catalog entry without `inputs` reads no clip here (the bare rule throws on one).
    const reads = needsClip({ inputs: catalog[name]?.inputs ?? [] });
    if (isGeneratorLayer(b.id) && reads && name !== PLAIN_CLIP) {
      const { select, ...stage } = b;
      const taken = new Set<string>(layersAndStages(s.layers).map((x) => x.id));
      shown = uniqueId(`fx_${rowOfSelect(select) ?? b.id}`, taken);
      s.layers[i] = { id: shown, select, stages: [stage], effect: name, params: defaultsFor(catalog[name]?.inputs ?? [], {}) };
      return s;
    }
    if (b.stages?.length && (!reads || name === PLAIN_CLIP)) {
      const freed: Layer[] = b.stages.map((st) => stageAsLayer(b, st));
      delete b.stages;
      if (name === PLAIN_CLIP) {
        s.layers.splice(i, 1, ...freed);
        shown = freed[freed.length - 1].id;
        return s;
      }
      s.layers.splice(i, 0, ...freed);
    }
    const was = b.params ?? {};
    const kept = name === PLAIN_CLIP ? was : movedDials(was, catalog[b.effect]?.inputs ?? []);
    const inputs = catalog[name]?.inputs ?? [];
    // An effect that reads the surface by itself isn't a clip player: a clip kept
    // from the old effect would replace its photo.
    if (inputs.some((i) => i.type === 'image' && i.default != null)) delete kept.image;
    b.effect = name;
    b.params = defaultsFor(inputs, kept);
    // Drop params the new effect doesn't declare — the engine rejects them.
    const declared = new Set(inputs.map((i) => i.name));
    for (const k of Object.keys(b.params)) if (!declared.has(k)) delete b.params[k];
    return s;
  });
  return shown;
}

// ---------- the FX stack (show-room-redesign D6): edits anywhere in a chain ----------

/** Take one effect out of a chain without a rebuild: a pin on the stage's id (or the
 *  layer's, for its own effect). The engine hands the pass's input on. */
const BYPASS = '@bypass';

/** The mixer's keys stay with the layer; every other pin on an id is its effect's. */
const MIXER_KEYS = new Set<string>([MIX.opacity, MIX.mute, MIX.solo]);

/** The pin writes that carry effect pins along a chain rewrite on one leg: an effect
 *  that came off loses its pins, one whose id changed takes its own along. One write
 *  per pin, its end value, and none where the pin already holds it: two effects trading
 *  ids (the layer's top and a stage) never leave either unpinned in between, which
 *  would run an effect at strength 0 at full until the second write lands. An id new to
 *  the chain starts clean: a pin left on an id used before would land on the new effect.
 *  `enterOff`: each effect new to the chain starts at strength 0. */
function chainPins(leg: LegName, w: ChainWrite, enterOff: boolean): WallPin[] {
  const table = useStore.getState().overrides[leg];
  const own = (id: string) => Object.entries(table[id] ?? {}).filter(([k]) => !MIXER_KEYS.has(k));
  const end = new Map<string, WallPin>();
  const put = (id: string, k: string, v: number | null) => end.set(`${id}\0${k}`, [id, k, v]);
  for (const id of new Set([...w.removed, ...w.moves.keys(), ...w.moves.values(), ...w.added])) for (const [k] of own(id)) put(id, k, null);
  for (const [from, to] of w.moves) for (const [k, v] of own(from)) put(to, k, v);
  if (enterOff) for (const id of w.added) put(id, BYPASS, 1);
  return [...end.values()].filter(([id, k, v]) => (table[id]?.[k] ?? null) !== v);
}

/** A draft pin of a chain rewrite on an id the draft's plan already runs: the store
 *  (and undo) take it now, the engine once the rewritten scene has landed. Sent with
 *  the scene it would land first (a pin is a sync call, a scene load is not) and the
 *  old chain would play a frame or more with the new chain's pins: an effect that was
 *  off, at full. The draft has no load that carries its pins as the wall's does. */
function pinAfterPush(layer: string, param: string, value: number | null) {
  const st = useStore.getState();
  recordPin(layer, param, st.overrides.design[layer]?.[param] ?? null, value);
  st.patchOverride('design', layer, param, value);
  // Whatever the pin holds by then: a later move of the slider wins.
  void settleDraft().then(() => writePin(layer, param, useStore.getState().overrides.design[layer]?.[param] ?? null, 'design'));
}

/**
 * Rewrite layer `id`'s chain on the room's leg (Live: the wall, mirrored onto the
 * draft, like every Live inspector edit). `edit` maps the chain it reads to the new
 * one, or returns why it can't. Returns the layer to keep selected.
 *
 * On the wall, an effect new to the chain arrives at strength 0 (the operator rides
 * it in; on a cue it is at full, there is nobody watching the draft). The wall's pin
 * writes travel with its scene (`commitSceneMutationNow`'s `wallPins`): sent apart,
 * the new effect would show at full, or a moved pin on the wrong effect, for a frame.
 */
function editChain(id: string, edit: (c: Chain) => Chain | string): string {
  const st = useStore.getState();
  const wall = editsTheWall();
  const room = parseScene(sceneJsonFor(st, wall ? 'live' : 'design'));
  const layer = room?.layers?.find((b) => b.id === id);
  if (!layer) return id;
  const planned = edit(readChain(layer, st.catalog));
  if (typeof planned === 'string') {
    st.toast(planned, 'info');
    return id;
  }
  // Every id on either leg, so a new stage id is free on both. Each leg's run starts
  // from the same set, so the same chain gets the same ids on the wall and the draft.
  const taken = [st.sceneJson, st.liveSceneJson].flatMap((j) => sceneIds(parseScene(j)));
  const plain = defaultsFor(st.catalog[PLAIN_CLIP]?.inputs ?? []);
  const writes: (ChainWrite | null)[] = [];
  let wallPins: WallPin[] = [];
  commitSceneMutationNow(
    (s) => {
      const i = (s.layers ?? []).findIndex((b: Layer) => b.id === id);
      const before = i >= 0 ? readChain(s.layers[i], st.catalog) : null;
      const next = before && edit(before);
      if (!before || !next || typeof next === 'string') {
        writes.push(null);
        return s;
      }
      writes.push(writeChain(s.layers, i, before, next, new Set(taken), plain));
      return s;
    },
    // The mutator ran on the draft, then (Live) on the wall.
    () => (wallPins = writes[1] ? chainPins('live', writes[1], true) : [])
  );
  const draft = writes[0];
  // Design pins are undoable. An id new to the scene is pinned at once (no plan runs it
  // yet); the rest wait for the scene (`pinAfterPush`).
  if (draft) for (const [layer, k, v] of chainPins('design', draft, false)) (taken.includes(layer) ? pinAfterPush(layer, k, v) : pin(layer, k, v, 'design'));
  for (const [layer, k, v] of wallPins) st.patchOverride('live', layer, k, v);
  // A TAKE hands the wall the draft's pins: the new effect stays off there too.
  if (wall && draft) for (const added of draft.added) writePin(added, BYPASS, 1, 'design');
  return id;
}

const fxAt = (c: Chain, entry: string) => c.fx.findIndex((e) => e.id === entry);

/** Append an effect to the end of layer `id`'s chain (the FX stack's "+ Add effect").
 *  A deck generator keeps its id (it links the slot): it becomes the source stage of a
 *  new layer, as `switchLayerEffect` does. Returns the layer to select. */
export function addChainEffect(id: string, name: string): string {
  if (isGeneratorLayer(id)) {
    // Wrapped under a new layer id: its deck row (label, clips) follows, or it would
    // go dormant and the next play on it would clash with the stage keeping `id`.
    const shown = switchLayerEffect(id, name);
    if (shown !== id) void followLayer(id, shown);
    return shown;
  }
  const inputs = useStore.getState().catalog[name]?.inputs ?? [];
  return editChain(id, (c) => ({ ...c, plain: null, fx: [...c.fx, { id: '', effect: name, params: defaultsFor(inputs) }] }));
}

/** Take one effect off the chain, wherever it sits. The last one off leaves the
 *  clip playing as-is, or gives a deck generator back its own layer. */
export function removeChainEffect(layer: string, entry: string): string {
  return editChain(layer, (c) => (fxAt(c, entry) < 0 ? 'That effect is no longer in this chain' : { ...c, fx: c.fx.filter((e) => e.id !== entry) }));
}

/** Take effect `name` off the cue everywhere it runs, for deleting the shader from WZRD:
 *  out of every draft layer's chain in one commit (one ⌘Z step), and off the master FX
 *  (both legs, as every master edit). A layer whose picture is that effect (its generator
 *  source) leaves the draft; one that filters through it keeps the rest of its chain. Wall
 *  layers are the caller's to refuse: this never touches one. */
export function stripEffectFromCue(name: string) {
  const st = useStore.getState();
  const taken = [st.sceneJson, st.liveSceneJson].flatMap((j) => sceneIds(parseScene(j)));
  const plain = defaultsFor(st.catalog[PLAIN_CLIP]?.inputs ?? []);
  const writes: ChainWrite[] = [];
  const gone = new Set<string>();
  const runs = (e: ChainEntry | null) => e?.effect === name;
  const layers = parseScene(st.sceneJson)?.layers ?? [];
  if (layers.some((b) => [b, ...(b.stages ?? [])].some((x) => x.effect === name))) {
    commitDraftMutation((s) => {
      (s.layers ?? []).forEach((b: Layer, i: number) => {
        const before = readChain(b, st.catalog);
        if (runs(before.source) || runs(before.plain)) gone.add(b.id);
        else if (before.fx.some(runs)) writes.push(writeChain(s.layers, i, before, { ...before, fx: before.fx.filter((e) => !runs(e)) }, new Set(taken), plain));
      });
      s.layers = (s.layers ?? []).filter((b: Layer) => !gone.has(b.id));
      return s;
    });
    for (const w of writes) for (const [layer, k, v] of chainPins('design', w, false)) pinAfterPush(layer, k, v);
    if (st.selectedLayerId && gone.has(st.selectedLayerId)) st.setSelectedLayerId(null);
    if (st.hoveredLayerId && gone.has(st.hoveredLayerId)) st.setHoveredLayerId(null);
  }
  for (const p of draftPost()) if (p.effect === name) removeMasterEffect(p.id);
}

/** To place `to` in signal order (0 = first), the others closing up around it. */
export function moveChainEffect(layer: string, entry: string, to: number): string {
  return editChain(layer, (c) => {
    const i = fxAt(c, entry);
    if (i < 0 || to < 0 || to >= c.fx.length) return 'It is already at that end of the chain';
    return { ...c, fx: moveTo(c.fx, i, to) };
  });
}

/** `list` with its item at `from` moved to `to`. */
export function moveTo<T>(list: T[], from: number, to: number): T[] {
  const out = [...list];
  out.splice(to, 0, ...out.splice(from, 1));
  return out;
}

/** A copy right after it, same dials, its own pins (none yet). */
export function duplicateChainEffect(layer: string, entry: string): string {
  return editChain(layer, (c) => {
    const i = fxAt(c, entry);
    if (i < 0) return 'That effect is no longer in this chain';
    const { image: _clip, ...params } = c.fx[i].params;
    const fx: ChainEntry[] = [...c.fx];
    fx.splice(i + 1, 0, { id: '', effect: c.fx[i].effect, params: structuredClone(params) });
    return { ...c, fx };
  });
}

/** Another effect in the same place: what the operator moved carries over (as an
 *  effect switch), the rest starts at the new effect's defaults. */
export function replaceChainEffect(layer: string, entry: string, name: string): string {
  const { catalog } = useStore.getState();
  const inputs = catalog[name]?.inputs ?? [];
  const declared = new Set(inputs.map((i) => i.name));
  return editChain(layer, (c) => {
    const i = fxAt(c, entry);
    if (i < 0) return 'That effect is no longer in this chain';
    const old = c.fx[i];
    const params = defaultsFor(inputs, movedDials(old.params, catalog[effectName(old.effect)]?.inputs ?? []));
    for (const k of Object.keys(params)) if (!declared.has(k)) delete params[k];
    const fx = [...c.fx];
    fx[i] = { id: old.id, effect: name, params };
    return { ...c, fx };
  });
}

/** The picker's next card after an append (it stays open to cycle the library):
 *  swap the effect that went last instead of stacking another. Returns the layer. */
export function replaceLastChainEffect(layer: string, name: string): string {
  const st = useStore.getState();
  const room = parseScene(sceneJsonFor(st, editsTheWall() ? 'live' : 'design'));
  const b = room?.layers?.find((x) => x.id === layer);
  const last = b ? readChain(b, st.catalog).fx.at(-1) : undefined;
  if (!last) return addChainEffect(layer, name);
  return last.effect === name ? layer : replaceChainEffect(layer, last.id, name);
}

/** An effect's strength (0 = off, 1 = full) as its `@bypass` pin, which is the dry
 *  amount: 1 − strength, cleared at full. */
const dryPin = (strength: number): number | null => (strength >= 1 ? null : 1 - Math.max(0, strength));

/** An effect's strength from its leg's `@bypass` pin: 1 − dry, 1 with no pin. */
export const fxStrength = (pins: Record<string, number> | undefined): number => 1 - Math.min(1, Math.max(0, pins?.[BYPASS] ?? 0));

/** One effect of a chain at a strength on the room's leg, 0 = bypassed (a pin: zero
 *  rebuild, playable on the wall, and like any wall pin it lands on the draft too). */
export function setChainStrength(entry: string, strength: number) {
  pin(entry, BYPASS, dryPin(strength));
}

// ---------- master effects (the scene's `post`: room-wide, like the masters) ----------
//
// Filters over the whole composite, cut to the regions' union (render-engine.md §2.1).
// They are the room's look, not a cue: every edit lands on both legs at once, so they
// never arm TAKE and a TAKE never drops them.

let postIds: { json: string; ids: Set<string> } = { json: '', ids: new Set() };
/** `id` is one of the draft's master effects (dial writes arrive at pointer rate). */
function isMasterEffect(id: string): boolean {
  const json = useStore.getState().sceneJson;
  if (json !== postIds.json) postIds = { json, ids: new Set((parseScene(json)?.post ?? []).map((p) => p.id)) };
  return postIds.ids.has(id);
}

const draftPost = (): Stage[] => parseScene(useStore.getState().sceneJson)?.post ?? [];

/** The whole chain onto both legs: the draft's list, so a leg that drifted (an undo
 *  only rewinds the draft) is brought back in line by the next edit. */
function setMasterEffects(next: Stage[]) {
  commitOnLeg((s) => {
    if (next.length) s.post = structuredClone(next);
    else delete s.post;
    return s;
  }, 'live');
}

function masterEffectId(name: string): string {
  const st = useStore.getState();
  const taken = new Set([st.sceneJson, st.liveSceneJson].flatMap((j) => sceneIds(parseScene(j))));
  return uniqueId(`master_${name}`, taken);
}

/** In Live a new master effect starts at strength 0, like a layer's (`editChain`). Its
 *  id is new to both legs, so the pin can simply go out ahead of the scene. */
function enterMasterEffect(id: string) {
  if (editsTheWall()) setMasterEffectStrength(id, 0);
}

/** Append a master effect at its defaults. Returns its id. */
export function addMasterEffect(name: string): string {
  const id = masterEffectId(name);
  enterMasterEffect(id);
  const inputs = useStore.getState().catalog[name]?.inputs ?? [];
  setMasterEffects([...draftPost(), { id, effect: name, params: defaultsFor(inputs) }]);
  return id;
}

export function removeMasterEffect(id: string) {
  setMasterEffects(draftPost().filter((p) => p.id !== id));
  setMasterEffectStrength(id, 1);
}

/** To place `to` (0 = first; earlier ones run first). */
export function moveMasterEffect(id: string, to: number) {
  const post = draftPost();
  const i = post.findIndex((p) => p.id === id);
  if (i < 0 || i === to || to < 0 || to >= post.length) return;
  setMasterEffects(moveTo(post, i, to));
}

/** A copy right after it, same dials. Returns the copy's id. */
export function duplicateMasterEffect(id: string): string | null {
  const post = draftPost();
  const i = post.findIndex((p) => p.id === id);
  if (i < 0) return null;
  const copy = { ...structuredClone(post[i]), id: masterEffectId(effectName(post[i].effect)) };
  post.splice(i + 1, 0, copy);
  enterMasterEffect(copy.id);
  setMasterEffects(post);
  return copy.id;
}

/** Another effect in its place; the dials it shares with the old one carry over. */
export function replaceMasterEffect(id: string, name: string) {
  const { catalog } = useStore.getState();
  const post = draftPost();
  const i = post.findIndex((p) => p.id === id);
  if (i < 0) return;
  const inputs = catalog[name]?.inputs ?? [];
  const declared = new Set(inputs.map((x) => x.name));
  const params = defaultsFor(inputs, movedDials(post[i].params ?? {}, catalog[effectName(post[i].effect)]?.inputs ?? []));
  for (const k of Object.keys(params)) if (!declared.has(k)) delete params[k];
  post[i] = { id, effect: name, params };
  setMasterEffects(post);
}

/** Strength without a rebuild (0 = off): a `@bypass` pin on both legs. */
export function setMasterEffectStrength(id: string, strength: number) {
  const st = useStore.getState();
  const legs: LegName[] = st.deck?.two_leg ? ['design', 'live'] : ['design'];
  const dry = dryPin(strength);
  for (const leg of legs) {
    if (dry != null || st.overrides[leg][id]?.[BYPASS] != null) writePin(id, BYPASS, dry, leg);
  }
}

/** A master effect's dial. A number (or a modulation) reaches the wall with no
 *  rebuild (`live.setParam`, mirrored onto the draft); a colour or a map pick is one
 *  scene edit on both legs. */
function setMasterEffectParam(id: string, param: string, value: any) {
  if (useStore.getState().deck?.two_leg && (typeof value === 'number' || isDriver(value))) {
    writeModParam(id, param, () => value);
    return;
  }
  commitOnLeg((s) => {
    const e = (s.post ?? []).find((p: Stage) => p.id === id);
    if (!e) return s;
    const params = { ...(e.params ?? {}), [param]: value };
    if (value === undefined) delete params[param];
    e.params = params;
    return s;
  }, 'live');
}

/** One layer's scene edit (the layer itself, not a stage). */
function editLayer(id: string, fn: (b: Layer) => void) {
  commitSceneMutation((s) => {
    const i = (s.layers ?? []).findIndex((b: Layer) => b.id === id);
    if (i >= 0) fn(s.layers[i]);
    return s;
  });
}

/** `canvas` is the whole frame, unmasked: only offered once every region is ticked. */
export type MembersMode = 'each' | 'merge' | 'random_each' | 'random_static' | 'canvas';

/** `select` lighting its members the `mode` way. `merge` and `pick` exclude each
 *  other (the engine errors on both); `canvas` stands alone. */
export function withMembers(select: any, mode: MembersMode): any {
  if (mode === 'canvas') return { canvas: true };
  const { merge: _merge, pick: _pick, ...s } = select ?? {};
  if (mode === 'merge') s.merge = true;
  else if (mode === 'random_each') s.pick = { mode, rate: { driver: 'clock.bars', n: 4 } };
  else if (mode === 'random_static') s.pick = { mode };
  return s;
}

/** A copy of the layer right after it, selected; its stages get fresh ids. */
export function duplicateLayer(id: string) {
  const layers = draftLayers();
  const layer = layers.find((b) => b.id === id);
  if (!layer) return;
  // Free on both legs: aimed at the wall the copy lands there too.
  const st = useStore.getState();
  const copyId = uniqueId(id + '_copy', new Set([st.sceneJson, st.liveSceneJson].flatMap((j) => layersAndStages(parseScene(j)?.layers ?? []).map((b) => b.id))));
  commitSceneMutation((s) => {
    const i = (s.layers ?? []).findIndex((b: Layer) => b.id === id);
    // A layer only the draft has (a cue), duplicated while aimed at the wall: the
    // wall has nothing to copy (it would get a bare `{id}` layer and refuse the load).
    if (i < 0) return s;
    const taken = new Set<string>(layersAndStages(s.layers).map((x) => x.id));
    const copy: Layer = { ...structuredClone(s.layers[i]), id: copyId };
    if (copy.stages)
      copy.stages = copy.stages.map((st) => {
        const stageId = uniqueId(`${st.id}_copy`, taken);
        taken.add(stageId);
        return { ...st, id: stageId };
      });
    s.layers.splice(i + 1, 0, copy);
    return s;
  });
  if (layerName(id) !== prettify(id)) void setLayerLabel(copyId, `${layerName(id)} copy`);
  useStore.getState().setSelectedLayerId(copyId);
}

/** A row dragged to a new place in the deck (`components/rowDrag.ts`): the layer moves
 *  before `before` (null = last) in the draft's order, which is the rows' order. Draft
 *  only, whatever the aim (the wall takes the draft's order at the next TAKE). While
 *  every layer adds, order changes nothing on the wall and `legKey` ignores it; once
 *  one blends another way (`setLayerBlend`), a reorder arms TAKE. One undo step
 *  ("Reordered layers"). */
export function moveLayer(id: string, before: string | null) {
  if (id === before) return;
  commitDraftMutation((s) => {
    const layers: Layer[] = s.layers ?? [];
    const from = layers.findIndex((b) => b.id === id);
    if (from < 0) return s;
    const [moved] = layers.splice(from, 1);
    const at = before == null ? -1 : layers.findIndex((b) => b.id === before);
    layers.splice(at < 0 ? layers.length : at, 0, moved);
    s.layers = layers;
    return s;
  });
}

/** Clear every selection (layer, region, group, ⇧-click set) — Esc in
 *  the Show room, the side panel's ×, a click on the empty map. */
export function clearSelection() {
  useStore.setState({ selectedLayerId: null, selectedRegionId: null, selectedGroupId: null, regionSet: [] });
}

// ---------- region labels (the pack's `identity.json`) ----------

/** Name a region. The engine saves it to the pack's `identity.json`; the
 *  region's id (what layers, decks and renders point at) never changes. */
export async function renameRegion(id: string, label: string): Promise<void> {
  const st = useStore.getState();
  const before = st.pack;
  if (!before) return;
  st.setPack({ ...before, regions: before.regions.map((r) => (r.id === id ? { ...r, label } : r)) });
  try {
    const r = await identitySet({ labels: { [id]: label } });
    useStore.getState().setPack(r.pack);
  } catch (e) {
    useStore.getState().setPack(before);
    st.toast(`Couldn’t rename the region: ${e}`, 'warn');
  }
}

// ---------- edge fades (the pack's `identity.json`, baked into the masks) ----------
//
// A setting of the surface, not of a layer or a leg: it reaches the wall straight
// away on both legs, like alignment, and TAKE has nothing to do with it.

const FADE_SEND_GAP_MS = 50;
let fadeQueued: { edgeFade: Record<string, number>; groupEdgeFade: Record<string, number> } | null = null;
let fadeSending = false;

/** A region or group's edge fade as a fraction of mean(width, height); 0 = hard
 *  edges (a group: each member's own). Safe to call on every slider move: the
 *  latest value wins. */
export function setEdgeFade(target: { region: string } | { group: string }, fraction: number) {
  const st = useStore.getState();
  const pack = st.pack;
  if (!pack) return;
  fadeQueued ??= { edgeFade: {}, groupEdgeFade: {} };
  if ('region' in target) {
    fadeQueued.edgeFade[target.region] = fraction;
    st.setPack({ ...pack, regions: pack.regions.map((r) => (r.id === target.region ? { ...r, edge_fade: fraction } : r)) });
  } else {
    fadeQueued.groupEdgeFade[target.group] = fraction;
    st.setPack({ ...pack, groups: pack.groups.map((g) => (g.id === target.group ? { ...g, edge_fade: fraction } : g)) });
  }
  void sendEdgeFades();
}

async function sendEdgeFades() {
  if (fadeSending) return;
  fadeSending = true;
  try {
    while (fadeQueued) {
      const delta = fadeQueued;
      fadeQueued = null;
      const r = await identitySet(delta);
      await new Promise((done) => setTimeout(done, FADE_SEND_GAP_MS));
      if (!fadeQueued) useStore.getState().setPack(r.pack);
    }
  } catch (e) {
    fadeQueued = null;
    useStore.getState().toast(`Couldn’t set the edge fade: ${e}`, 'warn');
    useStore.getState().setPack(await packInfo());
  } finally {
    fadeSending = false;
  }
}

// ---------- groups (the pack's `identity.json`; the app writes it only through the engine) ----------
//
// A group is a named set of regions; layers, renders and deck rows can target
// it. Member edits only re-resolve DESIGN: the wall's plan keeps its old members
// until TAKE. Rename and delete reach layers by name, so they refuse while LIVE
// names the group. Old shows' `looks/` files are not rewritten (same as an effect rename).

/** ⇧-click on a region, map or list: edits the selected group's members,
 *  else builds the set "Group N regions…" turns into a group. */
export function shiftPickRegion(id: string) {
  const st = useStore.getState();
  if (st.pack?.groups.some((g) => g.id === st.selectedGroupId)) {
    void toggleGroupMember(st.selectedGroupId!, id);
    return;
  }
  const base = st.regionSet.length ? st.regionSet : st.selectedRegionId ? [st.selectedRegionId] : [];
  st.setRegionSet(base.includes(id) ? base.filter((x) => x !== id) : [...base, id]);
  st.setSelectedRegionId(null);
  st.setSelectedLayerId(null);
}

/** Write one group delta; the reply carries the merged pack. Toast + false on a refusal. */
async function writeGroups(groups: Record<string, string[] | null>, failure: string, groupEdgeFade?: Record<string, number>): Promise<boolean> {
  try {
    const r = await identitySet({ groups, groupEdgeFade });
    useStore.getState().setPack(r.pack);
    return true;
  } catch (e) {
    useStore.getState().toast(`${failure}: ${e}`, 'warn');
    return false;
  }
}

/** Make a group of the ⇧-clicked set and select its row. */
export async function createGroup(id: string): Promise<void> {
  const st = useStore.getState();
  if (st.pack?.groups.some((g) => g.id === id)) {
    st.toast(`A group called “${prettify(id)}” exists already`, 'warn');
    return;
  }
  // Two groups of the same regions are one surface under two names, each with its own row.
  const same = st.pack?.groups.find((g) => g.members.length === st.regionSet.length && st.regionSet.every((r) => g.members.includes(r)));
  if (same) {
    st.toast(`${prettify(same.id)} already has exactly these regions`, 'info');
    st.setRegionSet([]);
    st.setSelectedGroupId(same.id);
    return;
  }
  if (!(await writeGroups({ [id]: st.regionSet }, 'Couldn’t make the group'))) return;
  const now = useStore.getState();
  now.setRegionSet([]);
  now.setSelectedGroupId(id);
}

async function toggleGroupMember(id: string, region: string): Promise<void> {
  const st = useStore.getState();
  const before = st.pack;
  const group = before?.groups.find((g) => g.id === id);
  if (!before || !group) return;
  const members = group.members.includes(region) ? group.members.filter((m) => m !== region) : [...group.members, region];
  if (!members.length) {
    st.toast(`“${regionName(before, region)}” is the last region in ${prettify(id)} — delete the group instead`, 'warn');
    return;
  }
  st.setPack({ ...before, groups: before.groups.map((g) => (g.id === id ? { ...g, members } : g)) });
  if (!(await writeGroups({ [id]: members }, 'Couldn’t change the group'))) {
    useStore.getState().setPack(before);
    return;
  }
  // The scene JSON is unchanged, so `designDiffers` can't see this pending TAKE.
  const now = useStore.getState();
  if (layersOnGroup(now.liveSceneJson, id).length) now.setGroupsPending(true);
}

/** True (+ a toast naming them) while LIVE layers name the group. */
function groupOnLive(id: string): boolean {
  const st = useStore.getState();
  const live = layersOnGroup(st.liveSceneJson, id);
  if (live.length) st.toast(`${prettify(id)} is still on the wall (${live.length} layer${live.length === 1 ? '' : 's'}) — delete them from the draft and TAKE first`, 'warn');
  return live.length > 0;
}

/** Rename a group: the new id exists first, then DESIGN moves onto it, then the
 *  old id goes — the engine refuses a design selector naming a missing group.
 *  Deck rows follow; render records and old `looks/` files keep the old name. */
export async function renameGroup(from: string, to: string): Promise<void> {
  const st = useStore.getState();
  const group = st.pack?.groups.find((g) => g.id === from);
  if (!group || to === from) return;
  if (st.pack?.groups.some((g) => g.id === to)) {
    st.toast(`A group called “${prettify(to)}” exists already`, 'warn');
    return;
  }
  if (groupOnLive(from)) return;
  const failure = 'Couldn’t rename the group';
  const fade = group.edge_fade ? { [to]: group.edge_fade } : undefined;
  if (!(await writeGroups({ [to]: group.members }, failure, fade))) return;
  if (layersOnGroup(useStore.getState().sceneJson, from).length) {
    commitSceneMutation((s) => {
      for (const b of (s.layers ?? []) as Layer[]) if (b.select?.group === from) b.select.group = to;
      return s;
    });
    await settleCommits();
  }
  if (!(await writeGroups({ [from]: null }, failure))) return;
  void renameGroupRows(from, to);
  const now = useStore.getState();
  if (now.selectedGroupId === from) now.setSelectedGroupId(to);
}

/** Delete a group (its regions stay). Refused while a layer on either leg names
 *  it, with a one-click way through for the draft's; the wall's need a TAKE. Its
 *  deck clips move to Unassigned. Undo brings the group back, then the layers
 *  that went with it (a layer naming a missing group would be refused). */
export async function deleteGroup(id: string, layersEntry: number | null = null): Promise<void> {
  const st = useStore.getState();
  const group = st.pack?.groups.find((g) => g.id === id);
  if (!group || groupOnLive(id)) return;
  const used = layersOnGroup(st.sceneJson, id);
  if (used.length) {
    st.toast(`${prettify(id)} still has ${used.length} layer${used.length === 1 ? '' : 's'} on it`, 'warn', {
      action: {
        label: 'Delete with its layers',
        run: () => {
          deleteLayers(used);
          void deleteGroup(id, newestEntryId());
        },
      },
    });
    return;
  }
  await settleCommits(); // a layer just aimed away must reach the engine first
  if (!(await writeGroups({ [id]: null }, 'Couldn’t delete the group'))) return;
  void retireGroupRows(id);
  const now = useStore.getState();
  if (now.selectedGroupId === id) now.setSelectedGroupId(null);
  now.toast(`Deleted group ${prettify(id)}`, 'info', {
    action: {
      label: 'Undo',
      run: () =>
        void writeGroups({ [id]: group.members }, 'Couldn’t restore the group', group.edge_fade ? { [id]: group.edge_fade } : undefined).then((ok) => {
          // Only while the layers' delete is still the newest edit: undo pops
          // the newest, and anything later would go with it.
          if (ok && layersEntry != null && newestEntryId() === layersEntry) undo();
        }),
    },
  });
}

// ---------- layer delete (design scene edits) ----------
//
// Deleting a layer is one click/key (the ▸ details, a row header's right-click,
// Delete/⌫ on a cue); ⌘Z takes it back like any draft edit (`history.ts`). Its deck
// row stays, dormant, with its clips.

/** Delete a layer. Every path (a row's right-click, the side panel, Delete/⌫) asks
 *  first (`ui/ConfirmDialog.tsx`). A layer in the draft leaves the draft (the wall keeps
 *  it until TAKE; its row stays, dormant, with its clips; ⌘Z restores it). A dormant
 *  row (in neither leg) leaves the decks with its clips (`decks.ts::forgetDormantRow`). */
export async function deleteLayer(id: string): Promise<boolean> {
  const st = useStore.getState();
  const name = layerName(id);
  const layer = (parseScene(st.sceneJson)?.layers ?? []).find((b) => b.id === id);
  if (!layer) {
    const clips = dormantClips(id);
    if (clips == null) {
      st.toast(`“${name}” isn’t in DESIGN — nothing to delete`, 'warn');
      return false;
    }
    const ok = await askConfirm({
      title: `Delete “${name}”?`,
      body: `This dormant row and its ${clips} clip${clips === 1 ? '' : 's'} leave every deck. The files stay in the media library. This can’t be undone.`,
    });
    if (!ok) return false;
    const done = await forgetDormantRow(id);
    if (done) st.toast(`Deleted the row “${name}”`, 'info');
    return done;
  }
  const ok = await askConfirm({
    title: `Delete “${name} · ${effectLabel(layer.effect)}”?`,
    body: 'It leaves the draft; the wall keeps it until TAKE. Its clips stay on its row (dormant). ⌘Z restores it.',
  });
  if (!ok) return false;
  deleteLayers([id]);
  st.toast(`Deleted “${name} · ${effectLabel(layer.effect)}” from DESIGN — ⌘Z restores it`, 'info');
  return true;
}

/** Delete layers from the draft in one commit (one undo step). */
function deleteLayers(ids: string[]) {
  const st = useStore.getState();
  const gone = new Set(ids);
  commitSceneMutation((s) => {
    s.layers = (s.layers ?? []).filter((b: Layer) => !gone.has(b.id));
    return s;
  });
  if (st.selectedLayerId && gone.has(st.selectedLayerId)) st.setSelectedLayerId(null);
  if (st.hoveredLayerId && gone.has(st.hoveredLayerId)) st.setHoveredLayerId(null);
}

/** Delete from the keyboard: only a cue. A key press never blacks
 *  out a layer in front of the crowd; on the wall the inspector's Delete does it. */
export async function deleteLayerOnHands(id: string): Promise<boolean> {
  if (controlLeg() === 'live') {
    useStore.getState().toast('That layer is on the wall: delete it from its ▸ details, or cue it (⌥-click) and delete there', 'info');
    return false;
  }
  return deleteLayer(id);
}

/** Modulation sources — the words a VJ thinks in. The two clock sources are a
 *  *kind* whose rate and shape are dialled separately (`setModRate` /
 *  `setModShape`): Tempo follows the BPM grid (clock.beats below a bar,
 *  clock.bars from a bar up), Free runs in seconds (clock.phase). The audio
 *  list grows by itself: `modSources` adds whatever else the server broadcasts. */
export type ModSource = {
  id: string;
  label: string;
  group: 'audio' | 'clock' | 'clip';
  title: string;
  spec: Record<string, any>;
};

const BUILTIN_SOURCES: ModSource[] = [
  { id: 'kick', label: 'Kick', group: 'audio', title: 'Flash on each low hit, then decay', spec: { driver: 'audio.onset', band: 'low', decay: 0.18 } },
  { id: 'snare', label: 'Snare', group: 'audio', title: 'Flash on each mid hit, then decay', spec: { driver: 'audio.onset', band: 'mid', decay: 0.15 } },
  { id: 'hats', label: 'Hats', group: 'audio', title: 'Flash on each high hit, then decay', spec: { driver: 'audio.onset', band: 'high', decay: 0.08 } },
  { id: 'low', label: 'Bass', group: 'audio', title: 'Follow the low-band level', spec: { driver: 'audio.band', band: 'low' } },
  { id: 'mid', label: 'Mids', group: 'audio', title: 'Follow the mid-band level', spec: { driver: 'audio.band', band: 'mid' } },
  { id: 'high', label: 'Highs', group: 'audio', title: 'Follow the high-band level', spec: { driver: 'audio.band', band: 'high' } },
  { id: 'clip_level', label: 'Clip level', group: 'clip', title: 'Follow how bright the clip on another row is (always in sync with it)', spec: { driver: 'clip.energy', feature: 'level' } },
  { id: 'clip_warmth', label: 'Clip warmth', group: 'clip', title: 'Follow how red the clip on another row is: 1 for embers, 0 for gold or white', spec: { driver: 'clip.energy', feature: 'warmth' } },
  { id: 'tempo', label: 'Tempo', group: 'clock', title: 'A shape locked to the beat grid (beats / bars)', spec: { driver: 'clock.bars', n: 4 } },
  { id: 'free', label: 'Free', group: 'clock', title: 'A shape in seconds, independent of the BPM', spec: { driver: 'clock.phase', rate: 1 / 128 } },
];

/** Addresses the built-in sources above already cover. */
const BUILTIN_ADDRS = new Set(['/audio/lmh', '/audio/onset/low', '/audio/onset/mid', '/audio/onset/high']);

/** "/audio/spectral_flux" → "Spectral flux", with the value's number when an address sends several. */
function featureLabel(addr: string, index: number, count: number): string {
  const words = addr.replace(/^\/audio\//, '').replace(/[/_-]+/g, ' ').trim();
  const name = words === 'bpm' ? 'BPM' : words.charAt(0).toUpperCase() + words.slice(1);
  return count > 1 ? `${name} ${index + 1}` : name;
}

function featureSource(addr: string, index: number, count: number, event: boolean): ModSource {
  return {
    id: `feature:${addr}:${index}`,
    label: featureLabel(addr, index, count),
    group: 'audio',
    title: `${addr}${count > 1 ? ` value ${index + 1}` : ''}: ${event ? 'flash each time it fires, then decay' : 'follow its level'}`,
    spec: { driver: 'audio.feature', addr, ...(index ? { index } : {}), ...(event ? { decay: 0.15 } : {}) },
  };
}

/** Every source to offer: the built-ins plus each feature the audio server has
 *  broadcast (the sticky `audio_features` channel), so one added to the server
 *  shows up here with no change on this side. */
export function modSources(features: AudioFeature[] = useStore.getState().audioFeatures): ModSource[] {
  const heard = features
    .filter((f) => !BUILTIN_ADDRS.has(f.addr))
    .flatMap((f) => Array.from({ length: f.count }, (_, i) => featureSource(f.addr, i, f.count, f.kind === 'event')));
  return [...BUILTIN_SOURCES, ...heard];
}

/** Engine `shape` names (render-engine.md §2.1). Clock drivers only. */
export type ModShape = 'saw' | 'ramp_down' | 'pingpong' | 'sine' | 'square' | 'random';
export const MOD_SHAPES: { id: ModShape; label: string; title: string }[] = [
  { id: 'pingpong', label: 'Ping-pong', title: 'Up and back down at constant speed — no jump' },
  { id: 'sine', label: 'Sine', title: 'Up and back down, eased at both ends — the smoothest' },
  { id: 'saw', label: 'Ramp up', title: 'Rest → peak, then jumps back to rest' },
  { id: 'ramp_down', label: 'Ramp down', title: 'Peak → rest, then jumps back to peak' },
  { id: 'square', label: 'Square', title: 'Peak for the first half of each cycle, rest for the second' },
  { id: 'random', label: 'Random', title: 'Glides to a new random spot every cycle. Click again for a different sequence' },
];
/** What new clock modulations get: the operator wants smooth textures. */
const DEFAULT_MOD_SHAPE: ModShape = 'pingpong';

/** Rate choices: Tempo in bars (¼ bar = 1 beat), Free in seconds. */
export const TEMPO_RATES = [0.25, 0.5, 1, 2, 4, 8, 16];
export const FREE_RATES = [1, 2, 4, 8, 16, 32, 64, 128];
/** What a new Free modulation gets: slow, so a texture drifts instead of pumping. */
const DEFAULT_FREE_PERIOD = 128;

const isClock = (v: any) => isDriver(v) && /^clock\.(bars|beats|phase)$/.test(v.driver);

export function modSourceOf(v: any): ModSource | null {
  if (!isDriver(v)) return null;
  // A scene can name a feature the server isn't sending right now.
  if (v.driver === 'audio.feature' && typeof v.addr === 'string') {
    const index = Number(v.index ?? 0);
    const id = `feature:${v.addr}:${index}`;
    return modSources().find((m) => m.id === id) ?? featureSource(v.addr, index, index + 1, v.decay != null);
  }
  const id =
    v.driver === 'clock.bars' || v.driver === 'clock.beats'
      ? 'tempo'
      : v.driver === 'clock.phase'
      ? 'free'
      : v.driver === 'clip.energy'
      ? (v.feature === 'warmth' ? 'clip_warmth' : 'clip_level')
      : BUILTIN_SOURCES.find((m) => m.spec.driver === v.driver && m.spec.band === v.band)?.id;
  return BUILTIN_SOURCES.find((m) => m.id === id) ?? null;
}

/** A clock driver's cycle length: bars for Tempo, seconds for Free. */
export function modPeriod(v: any): number | null {
  if (!isDriver(v)) return null;
  if (v.driver === 'clock.bars') return Number(v.n ?? 1);
  if (v.driver === 'clock.beats') return Number(v.n ?? 1) / 4;
  if (v.driver === 'clock.phase') return 1 / Math.max(1e-6, Number(v.rate ?? 0.1));
  return null;
}

export function modShapeOf(v: any): ModShape | null {
  return isClock(v) ? ((v.shape as ModShape) ?? 'saw') : null;
}

function clockKeys(kind: 'tempo' | 'free', period: number): Record<string, any> {
  if (kind === 'free') return { driver: 'clock.phase', rate: 1 / period };
  return period < 1 ? { driver: 'clock.beats', n: period * 4 } : { driver: 'clock.bars', n: period };
}

/** Where a new clip modulation listens: a row playing a clip on the room's leg
 *  (not this layer's own), else the first region. */
function defaultClipTarget(layer: string): string {
  const { pack } = useStore.getState();
  const layers = parseScene(legSceneJson(controlLeg()))?.layers ?? [];
  const own = targetOfSelect(layers.find((b) => b.id === layer)?.select);
  const playing = layers
    .filter((b) => typeof b.params?.image?.clip === 'string')
    .map((b) => targetOfSelect(b.select))
    .find((t) => t != null && t !== own);
  return playing ?? pack?.regions.find((r) => r.id !== own)?.id ?? pack?.regions[0]?.id ?? '';
}

export function setModTarget(layer: string, param: string, target: string) {
  patchMod(layer, param, (prev) => ({ ...prev, target }));
}

/** One leg's scene text as the store mirrors it (the wall's, before its first read, is the draft's). */
export const legSceneJson = (leg: LegName) => sceneJsonFor(useStore.getState(), leg);

/** The leg a modulation edit writes: the aim's, except a master effect, which plays
 *  on both legs whatever the aim (the wall's write mirrors it). */
const modLeg = (layer: string): LegName =>
  isMasterEffect(layer) && useStore.getState().deck?.two_leg ? 'live' : controlLeg();

/** Change what drives one dial, on the leg the room plays. `fn` returns the new
 *  param value, or undefined for no change.
 *
 *  Design: a scene edit like any other. Live: modulation is playing, not
 *  authoring, so it reaches the wall at once and rebuilds nothing
 *  (`live.setParam`). Like a pin it also goes on the draft when that layer runs
 *  the same effect, so the next TAKE doesn't drop it and the draft doesn't read
 *  as changed. */
function writeModParam(layer: string, param: string, fn: (prev: any) => any) {
  if (modLeg(layer) === 'design') {
    mutateLayer(layer, (b) => {
      const next = fn(b.params?.[param]);
      if (next !== undefined) b.params = { ...(b.params ?? {}), [param]: next };
    });
    return;
  }
  // A range drag moves this on every pointer event: the first move of a frame
  // lands at once, the rest fold into one write next frame (as cue dials do).
  if (liveModGate != null) {
    const key = `${layer}\0${param}`;
    const q = liveModQueue.get(key);
    if (q) q.fns.push(fn);
    else liveModQueue.set(key, { layer, param, fns: [fn] });
    return;
  }
  writeLiveMod(layer, param, fn);
  liveModGate = requestAnimationFrame(liveModTick);
}

const liveModQueue = new Map<string, { layer: string; param: string; fns: ((prev: any) => any)[] }>();
let liveModGate: number | null = null;

function liveModTick() {
  liveModGate = null;
  if (!liveModQueue.size) return;
  flushLiveMods();
  liveModGate = requestAnimationFrame(liveModTick);
}

/** The wall modulation moves still waiting for a frame, each dial as one write. */
function flushLiveMods() {
  const queued = [...liveModQueue.values()];
  liveModQueue.clear();
  for (const { layer, param, fns } of queued) {
    writeLiveMod(layer, param, (prev) => {
      let changed = false;
      const out = fns.reduce((p, f) => {
        const n = f(p);
        if (n === undefined) return p;
        changed = true;
        return n;
      }, prev);
      return changed ? out : undefined;
    });
  }
}

/** One modulation write on the wall: `live.setParam` (no rebuild), mirrored onto the
 *  draft when that layer runs the same effect there. */
function writeLiveMod(layer: string, param: string, fn: (prev: any) => any) {
  const st = useStore.getState();
  const wall = parseScene(legSceneJson('live'));
  const row = findLayerOrStage(wall, layer);
  if (!wall || !row) return;
  const next = fn(row.params?.[param]);
  if (next === undefined) return;
  row.params = { ...(row.params ?? {}), [param]: next };
  st.setLiveSceneJson(JSON.stringify(wall, null, 2));
  throttled(`livemod:${layer}:${param}`, 25, () => {
    liveSetParam(layer, param, next).catch((e) => {
      st.toast(`Couldn't change the wall: ${e}`, 'warn');
      void refreshLiveScene();
    });
  });
  const draft = findLayerOrStage(parseScene(st.sceneJson), layer);
  if (draft && JSON.stringify(draft.effect) === JSON.stringify(row.effect)) {
    mutateLayer(
      layer,
      (b) => {
        b.params = { ...(b.params ?? {}), [param]: next };
      },
      true
    );
  }
}

/** One dial of a layer, stage or master effect on the wall and its copy on the draft,
 *  whatever the aim (`agentDesk.ts`). A number or a modulation needs no rebuild; a colour
 *  is a scene edit. Doesn't wait for a frame, which a covered window never gets. */
export function setWallDial(id: string, param: string, value: unknown) {
  // A knob held on the wall would mask it.
  if (useStore.getState().overrides.live[id]?.[param] != null) {
    writePin(id, param, null, 'live');
    writePin(id, param, null, 'design');
  }
  if (typeof value === 'number' || isDriver(value)) return writeLiveMod(id, param, () => value);
  commitOnLeg((s) => {
    const e = findLayerOrStage(s, id);
    if (e) e.params = { ...(e.params ?? {}), [param]: value };
    return s;
  }, 'live');
}

/** Rewrite one modulated param's driver object (no-op if it isn't one). */
function patchMod(layer: string, param: string, fn: (prev: Record<string, any>) => Record<string, any>) {
  writeModParam(layer, param, (prev) => (isDriver(prev) ? fn(prev) : undefined));
}

/** Route a modulation source onto a param. A fresh routing sweeps from the
 *  current value toward the far end of the param's range; re-routing keeps
 *  the range, and clock → clock keeps the shape. */
export function modulate(
  layer: string,
  param: string,
  sourceId: string | null,
  current: number,
  lo: number,
  hi: number
) {
  // A pin would mask the modulation: drop it (from the wall, that's both legs).
  pin(layer, param, null);
  writeModParam(layer, param, (prev) => {
    let next: any;
    if (!sourceId) {
      next = isDriver(prev) && Array.isArray(prev.range) ? prev.range[0] : current;
    } else {
      const src = modSources().find((m) => m.id === sourceId);
      if (!src) return undefined;
      const span = hi - lo || 1;
      let to = current + (hi - current) * 0.75;
      // Already near the top: sweep downward instead of a dead range.
      if (Math.abs(to - current) < span * 0.05) to = current - (current - lo) * 0.75;
      // A clip's curve already spans 0..1: rest at the dial's bottom, so its dark moments are dark.
      const fresh = src.group === 'clip' ? [lo, hi] : [current, to];
      const range = isDriver(prev) && Array.isArray(prev.range) ? prev.range : fresh;
      let spec: Record<string, any> = { ...src.spec };
      if (src.group === 'clip') spec.target = isDriver(prev) && typeof prev.target === 'string' ? prev.target : defaultClipTarget(layer);
      if (src.group === 'clock') {
        const same = modSourceOf(prev)?.id === src.id;
        const period = same ? modPeriod(prev)! : src.id === 'tempo' ? 4 : DEFAULT_FREE_PERIOD;
        const shape = modShapeOf(prev) ?? DEFAULT_MOD_SHAPE;
        spec = { ...clockKeys(src.id as 'tempo' | 'free', period), shape };
        if (shape === 'random') spec.seed = isDriver(prev) && prev.seed != null ? prev.seed : newSeed();
      }
      next = { ...spec, range: range.map((x: number) => Math.min(hi, Math.max(lo, x))) };
    }
    return next;
  });
}

export function setModRange(layer: string, param: string, from: number, to: number) {
  patchMod(layer, param, (prev) => ({ ...prev, range: [from, to] }));
}

const newSeed = () => Math.floor(Math.random() * 10000);

/** Clock modulations only. Picking `random` again re-rolls its sequence. */
export function setModShape(layer: string, param: string, shape: ModShape) {
  patchMod(layer, param, (prev) => {
    if (!isClock(prev)) return prev;
    const { seed: _seed, ...rest } = prev;
    return shape === 'random' ? { ...rest, shape, seed: newSeed() } : { ...rest, shape };
  });
}

/** Cycle length for a clock modulation — bars (Tempo) or seconds (Free). */
export function setModRate(layer: string, param: string, period: number) {
  patchMod(layer, param, (prev) => {
    const kind = modSourceOf(prev)?.id;
    if (kind !== 'tempo' && kind !== 'free') return prev;
    const { driver: _d, n: _n, rate: _r, ...rest } = prev;
    return { ...clockKeys(kind, period), ...rest };
  });
}

/** A clock modulation is paused: it stands still at its `hold` position. */
export const isModPaused = (v: any) => isClock(v) && v.hold != null;

/** Pause a clock modulation where it is, or play it on from that same spot.
 *  Pause writes `hold` (the clock's cycle position now, read from the engine);
 *  play swaps it for the `offset` that puts the running clock back there. */
export async function toggleModPause(layer: string, param: string) {
  const leg = modLeg(layer);
  let now: { beats: number; sec?: number } | undefined;
  try {
    now = ((await transportSet({})) as TransportPayload | null)?.[leg];
  } catch (e) {
    warn('transport.set')(e);
  }
  if (now?.sec == null) {
    useStore.getState().toast("Couldn't read the engine's clock to pause this", 'warn');
    return;
  }
  const { beats, sec } = now;
  patchMod(layer, param, (prev) => {
    if (!isClock(prev)) return prev;
    // The transport's position in this clock's cycles, before any offset.
    const running =
      prev.driver === 'clock.phase' ? sec * Number(prev.rate ?? 0.1) : beats / (prev.driver === 'clock.bars' ? 4 : 1) / Number(prev.n ?? 1);
    const { hold, offset, ...rest } = prev;
    if (hold != null) return { ...rest, offset: +(hold - running).toFixed(5) };
    return { ...rest, hold: +(running + Number(offset ?? 0)).toFixed(5) };
  });
}

/** How long each onset hit glows, in seconds. */
export function setModDecay(layer: string, param: string, decay: number) {
  patchMod(layer, param, (prev) => (prev.driver === 'audio.onset' || prev.driver === 'audio.feature' ? { ...prev, decay } : prev));
}

/** Write the design leg's knob pins into scene.json params and clear them —
 *  "what I dialled in" becomes the scene (⌘S carries it). */
export function bakeDesignPins(): string | null {
  const st = useStore.getState();
  const scene = parseScene(st.sceneJson);
  if (!scene) return null;
  const table = st.overrides.design;
  for (const b of scene.layers ?? []) {
    const pins = table[b.id];
    if (!pins) continue;
    for (const [param, v] of Object.entries(pins)) {
      if (param.startsWith('@')) continue;
      if (!(param in (b.params ?? {}))) continue;
      // A pin on a modulated param froze it — baking keeps it frozen.
      b.params![param] = v;
      pin(b.id, param, null, 'design');
    }
  }
  const text = JSON.stringify(scene, null, 2);
  commitSceneText(text);
  return text;
}

// ---------- tempo ----------

const taps: number[] = [];
/** A tap sets the tempo and where the beat falls: a line through the taps' times
 *  evens out the hand, its slope is the beat and its end the beat just tapped.
 *  The engine eases to both, and beat-synced clips (`ClipSettings.beats`) with it. */
export function tapTempo() {
  const now = performance.now();
  if (taps.length && now - taps[taps.length - 1] > 2000) taps.length = 0;
  taps.push(now);
  if (taps.length > 8) taps.shift();
  if (taps.length < 3) return;
  const last = taps.length - 1;
  const mean = taps.reduce((a, t) => a + t, 0) / taps.length;
  const beatMs = taps.reduce((a, t, i) => a + (i - last / 2) * (t - mean), 0) / taps.reduce((a, _, i) => a + (i - last / 2) ** 2, 0);
  setBpm(Math.round((60000 / beatMs) * 10) / 10, mean + (beatMs * last) / 2);
}

/** `beatAt` (on `performance.now()`'s clock): a moment that was a beat, from the taps. */
export function setBpm(bpm: number, beatAt?: number) {
  const b = Math.min(400, Math.max(20, bpm));
  const st = useStore.getState();
  if (st.transport) {
    st.setTransport({
      live: { ...st.transport.live, bpm: b },
      design: { ...st.transport.design, bpm: b },
    });
  }
  throttled('bpm', 60, () => {
    transportSet({ bpm: b, ...(beatAt != null && { beatAgoMs: performance.now() - beatAt }) }).catch(warn('transport.set'));
  });
  // scene.json is what a cold boot reads — persist the tempo there too
  // (design leg; live already has it from transport.set). A draft commit, so a
  // tempo change is an undo entry too.
  throttled('bpm-scene', 600, () => {
    commitDraftMutation((scene) => {
      scene.transport = { ...(scene.transport ?? {}), bpm: b };
      return scene;
    });
  });
}

export function resyncBeat() {
  transportSet({ resync: true }).catch(warn('transport.set resync'));
}
