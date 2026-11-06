// Every operator action in one place. Components call these; these call the
// engine. Three rules shape them:
//
//  1. The room decides what your controls touch. Layer faders, knob pins and
//     solo/mute write the *control leg*: Live = the wall, every other room =
//     the draft. Masters are the exception:
//     they are the operator's final stage, so they write BOTH legs and a
//     TAKE never makes them jump (design spec: "masters live only in live").
//  2. Structure is authored in DESIGN. Effect choice, region targeting,
//     colours and modulation routing are scene edits: in Design they land on
//     the draft and reach the wall via TAKE. In LIVE there is no TAKE: a scene
//     edit (a clip click, a look) plays on the wall at once and lands on the
//     draft too (`sceneCommit.ts::commitToWall`).
//  3. Live writes are throttled, not debounced: a drag streams ~40 updates/s
//     to the engine. (The old 25 ms *debounce* never fired mid-drag — pointer
//     events arrive every ~16 ms — so faders only "landed" when you paused.)

import {
  clearMemory,
  clipTransport,
  feedParamSet,
  identitySet,
  packInfo,
  lookDelete,
  lookRead,
  looksList,
  lookWrite,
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
} from '../api/ipc';
import { demandChannel } from '../api/telemetryDemand';
import { addGenerator, renameDeckRow, retireDeckRow } from './decks';
import { effectLabel } from './effectLibrary';
import { newestEntryId, recordPin, recordSceneChange, resetHistory, setPinWriter, undo } from './history';
import { commitDraftMutation, commitSceneMutation, commitSceneMutationNow, commitSceneMutationPerFrame, commitSceneNow, commitSceneText, editsTheWall, refreshLiveScene, settleCommits, settleDraft } from './sceneCommit';
import {
  PLAIN_CLIP,
  canonical,
  effectName,
  groupTarget,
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
  selectForTarget,
  stageAsLayer,
  targetGroup,
  targetName,
  toHex,
  type Layer,
  targetOfSelect,
  uniqueId,
} from './scene';
import { isGeneratorLayer } from './clips';
import { memoryInTheMiddle, readChain, writeChain, type Chain, type ChainEntry, type ChainWrite } from './fxChain';
import { useStore, type AudioFeature, type EffectInput, type Masters, type OverrideTable } from './store';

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
  beforeOff = {};
  preFlash = null;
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
  return useStore.getState().route === 'live' ? 'live' : 'design';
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
    if (st.deck) st.setDeck({ ...st.deck, preview_source: leg });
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

/** TAKE — crossfade the projector to design over the FADE master. What it sends
 *  is the draft as the operator sees it at the press: the writes still on their
 *  way go out first, and the engine fixes what goes at the promote (render-engine
 *  §2.6): the draft stays editable, but nothing done while the TAKE waits for the
 *  bar line reaches the wall.
 *  The marks below are read at the press for the same reason: a look cued during
 *  the wait is the next one, not this one. */
export async function take(opts?: { now?: boolean }) {
  const st = useStore.getState();
  const fadeS = st.masters?.crossfade ?? 0.5;
  const q: Quantize = opts?.now ? 'now' : quantize;
  const cued = st.cuedLook;
  const groups = st.groupsPending;
  // A group edit made during the wait sets it again: that one goes with the next TAKE.
  if (groups) st.setGroupsPending(false);
  try {
    await flushThrottled();
    await settleDraft();
    await clearDesignSolo();
    await promote(Math.round(fadeS * 1000), q);
    if (cued) useStore.getState().setLiveLook(cued);
  } catch (e) {
    if (groups) useStore.getState().setGroupsPending(true);
    st.toast(`TAKE refused — ${e}`, 'warn');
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

/** Put the draft back as it is now: PULL and a look replace it with one click, so
 *  the toast offers the way back (no confirm dialogs mid-set). */
function draftSnapshot(): () => void {
  const was = useStore.getState();
  const json = was.sceneJson;
  const pins = structuredClone(was.overrides.design);
  const cued = was.cuedLook;
  return () => {
    const now = useStore.getState();
    for (const [layer, row] of Object.entries(now.overrides.design)) {
      for (const param of Object.keys(row)) if (pins[layer]?.[param] == null) writePin(layer, param, null, 'design');
    }
    for (const [layer, row] of Object.entries(pins)) {
      for (const [param, value] of Object.entries(row)) writePin(layer, param, value, 'design');
    }
    now.setCuedLook(cued);
    void commitSceneNow(json);
  };
}

const draftHasEdits = () => {
  const st = useStore.getState();
  return designDiffers(st.sceneJson, st.liveSceneJson, st.overrides.design, st.overrides.live);
};

/** PULL — copy what's live (scene + controls) into design. */
export async function pullLive() {
  const st = useStore.getState();
  const undo = draftHasEdits() ? draftSnapshot() : null;
  try {
    const before = st.sceneJson;
    await pull();
    st.setCuedLook(st.liveLook);
    await resyncDesign();
    recordSceneChange(before, useStore.getState().sceneJson, 'you', 'Pulled the wall into the draft');
    st.toast('Draft replaced by what’s on the wall', 'info', undo ? { action: { label: 'Undo', run: undo } } : undefined);
  } catch (e) {
    st.toast(`PULL refused — ${e}`, 'warn');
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
 *  different per-leg overrides (mixer `@mute`/`@opacity`/`@wall`/`@solo`, pinned
 *  knobs) — TAKE copies those too, so a design-only mute is a pending
 *  change. Tempo is ignored: TAP moves both legs live, only scene.json's
 *  copy trails on design. (Shared `ui.slider` knob values aren't mirrored
 *  in the store, so they don't count.) */
export function designDiffers(
  designJson: string,
  liveJson: string,
  designOverrides?: OverrideTable,
  liveOverrides?: OverrideTable
): boolean {
  if (!designJson || !liveJson) return false;
  const strip = (j: string) => {
    const s = parseScene(j);
    if (!s) return j;
    delete s.transport;
    return canonical(JSON.stringify(s));
  };
  if (strip(designJson) !== strip(liveJson)) return true;
  if (!designOverrides || !liveOverrides) return false;
  return overridesDiffer(designOverrides, liveOverrides);
}

/** The pins half of `designDiffers`, for a caller that memoises the scene half
 *  (a fader drag changes only the pins). */
export function overridesDiffer(design: OverrideTable, live: OverrideTable): boolean {
  return overridesKey(design) !== overridesKey(live);
}

/** An override table as a comparable string: no-op mixer entries (`@mute` 0,
 *  `@opacity` 1, `@wall` 0), solo (it never crosses, see `clearDesignSolo`) and empty rows
 *  dropped, keys sorted. */
function overridesKey(t: OverrideTable): string {
  const NEUTRAL: Record<string, number> = { '@mute': 0, '@opacity': 1, '@wall': 0 };
  const out: OverrideTable = {};
  for (const [layer, row] of Object.entries(t)) {
    const kept = Object.entries(row).filter(([p, v]) => p !== MIX.solo && NEUTRAL[p] !== v);
    if (kept.length) out[layer] = Object.fromEntries(kept);
  }
  return canonical(JSON.stringify(out));
}

// ---------- masters (both legs) ----------

export function setMaster(name: keyof Masters, value: number) {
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
function setEngineMaster(name: 'crossfade' | 'clipFade' | 'clipFadeMode' | 'wallCorrection', value: number) {
  const st = useStore.getState();
  if (st.masters) st.setMasters({ ...st.masters, [name]: value });
  throttled(`master:${name}`, 25, () => masterSet(name, value).catch(warn(`master.set ${name}`)));
}

/** The TAKE fade, in seconds. */
export const setCrossfade = (seconds: number) => setEngineMaster('crossfade', seconds);
/** The clip-fade master: seconds a layer's clip takes to change (0 = cut). */
export const setClipFade = (seconds: number) => setEngineMaster('clipFade', seconds);
export const setClipFadeMode = (mode: number) => setEngineMaster('clipFadeMode', mode);
/** Wall correction, 0..1: full brightness (0) traded for the wall's true colours (1). */
export const setWallCorrection = (strength: number) => setEngineMaster('wallCorrection', strength);

/** BLACKOUT (brightness) and FREEZE (speed: stop time): a master to 0, remembering
 *  where it was; press again to bring it back. */
let beforeOff: Partial<Record<'brightness' | 'speed', number>> = {};
function toggleOff(name: 'brightness' | 'speed') {
  const m = useStore.getState().masters?.live;
  if (!m) return;
  if (m[name] > 0.001) {
    beforeOff[name] = m[name];
    setMaster(name, 0);
  } else {
    setMaster(name, beforeOff[name] ?? 1);
    delete beforeOff[name];
  }
}
export const toggleBlackout = () => toggleOff('brightness');
export const toggleFreeze = () => toggleOff('speed');

/** FLASH (momentary): master to full-blast while held. */
let preFlash: number | null = null;
export function flash(on: boolean) {
  const m = useStore.getState().masters?.live;
  if (!m) return;
  if (on && preFlash == null) {
    preFlash = m.brightness;
    setMaster('brightness', 2);
  } else if (!on && preFlash != null) {
    setMaster('brightness', preFlash);
    preFlash = null;
  }
}

// ---------- layer mixer + knob pins (control leg) ----------

/** The layer mixer's reserved override keys. `@wall` (0..1, 0 = off): light only
 *  where the wall returns it — no sky, glass or dark slate. Like `@opacity` it
 *  crosses to the draft and survives a TAKE; only `@solo` stays on its leg. */
export const MIX = { opacity: '@opacity', mute: '@mute', solo: '@solo', wall: '@wall' } as const;

export function pin(layer: string, param: string, value: number | null, leg = controlLeg()) {
  // Design pins are undoable (history.ts); the wall's aren't — undo never
  // touches it, and the live → design copy below is a side effect, not an edit.
  if (leg === 'design') recordPin(layer, param, useStore.getState().overrides.design[layer]?.[param] ?? null, value);
  writePin(layer, param, value, leg);
  // What you play on the wall survives a TAKE: live adopts design's overrides at
  // the swap, so a live pin also goes on the draft (when it has that layer).
  // Otherwise a TAKE of an unrelated clip would jump this layer back in front of
  // the crowd. Solo stays apart: it never crosses (`clearDesignSolo`).
  if (leg === 'live' && param !== MIX.solo && draftHasLayer(layer)) writePin(layer, param, value, 'design');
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
    draftIds = { json, ids: new Set(layersAndStages(parseScene(json)?.layers ?? []).map((b) => b.id)) };
  }
  return draftIds.ids.has(layer);
}

export function mixOf(layer: string, leg = controlLeg()) {
  const row = useStore.getState().overrides[leg][layer] ?? {};
  return {
    opacity: row[MIX.opacity] ?? 1,
    wall: row[MIX.wall] ?? 0,
    mute: (row[MIX.mute] ?? 0) > 0.5,
    solo: (row[MIX.solo] ?? 0) > 0.5,
  };
}

export function setOpacity(layer: string, v: number) {
  pin(layer, MIX.opacity, v >= 0.999 ? null : v);
}
/** 0 is the neutral value: it clears the pin, so the layer renders as before. */
export function setWall(layer: string, v: number) {
  pin(layer, MIX.wall, v <= 0.001 ? null : v);
}
export function toggleMute(layer: string) {
  pin(layer, MIX.mute, mixOf(layer).mute ? null : 1);
}
export function toggleSolo(layer: string, exclusive = true) {
  const leg = controlLeg();
  const on = !mixOf(layer, leg).solo;
  if (exclusive && on) {
    // Plain click = exclusive solo (Resolume); ⇧-click adds to the solo set.
    const table = useStore.getState().overrides[leg];
    for (const b of Object.keys(table)) {
      if (b !== layer && (table[b][MIX.solo] ?? 0) > 0.5) pin(b, MIX.solo, null, leg);
    }
  }
  pin(layer, MIX.solo, on ? 1 : null, leg);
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
        onState?.(await clipTransport(layer, leg, write));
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

/** The effect a new layer starts with: the first user effect by name, else `tint`. */
function defaultEffect(): string {
  const { catalog } = useStore.getState();
  const users = Object.entries(catalog).filter(([, e]) => e.kind === 'user').map(([n]) => n);
  return users.sort()[0] ?? 'tint';
}

/** Aim the room at layer `id` on `target` (a region or `group:<id>`). */
function selectLayerOn(target: string, id: string) {
  const st = useStore.getState();
  const group = targetGroup(target);
  st.setSelectedLayerId(id);
  st.setSelectedRegionId(group != null ? null : target);
  st.setSelectedGroupId(group);
  st.setRegionSet([]);
}

/** A new layer on a region or a group, selected. A group row means the group as one
 *  surface, the only way its clips can play (the inspector's Members switch
 *  lights them separately instead). */
export function createLayer(target: string, effect: string = defaultEffect()) {
  const { pack, catalog } = useStore.getState();
  const id = uniqueId(targetName(pack, target), new Set(draftLayers().map((b) => b.id)));
  commitSceneMutation((s) => {
    s.layers = [
      ...(s.layers ?? []),
      {
        id,
        select: selectForTarget(target),
        effect,
        params: defaultsFor(catalog[effect]?.inputs ?? []),
      },
    ];
    return s;
  });
  selectLayerOn(target, id);
}

/** An effect card dropped on a deck row: what clicking the row, then the card,
 *  does. Except that the card already there stays on (a click would toggle it off).
 *  A generator card files a slot, like a clip dropped there: it doesn't start. */
export function dropEffectOnRow(target: string, effect: string, at?: number) {
  const { catalog, pack, selectedLayerId } = useStore.getState();
  if (!needsClip(catalog[effect])) return void addGenerator(effect, target, at);
  const on = draftLayers().filter((b) => rowOfLayer(b, pack) === target);
  const layer = on.find((b) => b.id === selectedLayerId) ?? on[0];
  if (!layer) return createLayer(target, effect);
  selectLayerOn(target, layer.effect !== effect ? switchLayerEffect(layer.id, effect) : layer.id);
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
    const reads = (catalog[name]?.inputs ?? []).some((input) => input.type === 'image' && input.default == null);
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
export const BYPASS = '@bypass';

/** The mixer's keys stay with the layer; every other pin on an id is its effect's. */
const MIXER_KEYS = new Set<string>([MIX.opacity, MIX.mute, MIX.solo, MIX.wall]);

/** Carry effect pins along a chain rewrite on one leg: an effect that came off loses
 *  its pins, one whose id changed takes its own along. Clears first, then writes, so
 *  two effects trading ids (the layer's top and a stage) don't overwrite each other. */
function moveChainPins(leg: LegName, w: ChainWrite) {
  const table = useStore.getState().overrides[leg];
  const own = (id: string) => Object.entries(table[id] ?? {}).filter(([k]) => !MIXER_KEYS.has(k));
  const carried = [...w.moves].map(([from, to]) => [to, own(from)] as const);
  // Design pins go through `pin` (undoable); the wall's are written as they are.
  const set = (id: string, k: string, v: number | null) => (leg === 'design' ? pin(id, k, v, 'design') : writePin(id, k, v, leg));
  for (const id of new Set([...w.removed, ...w.moves.keys()])) for (const [k] of own(id)) set(id, k, null);
  for (const [to, pins] of carried) for (const [k, v] of pins) set(to, k, v);
}

/**
 * Rewrite layer `id`'s chain on the room's leg (Live: the wall, mirrored onto the
 * draft, like every Live inspector edit). `edit` maps the chain it reads to the new
 * one, or returns why it can't. Returns the layer to keep selected.
 */
function editChain(id: string, edit: (c: Chain) => Chain | string): string {
  const st = useStore.getState();
  const wall = editsTheWall();
  const room = parseScene(wall ? st.liveSceneJson || st.sceneJson : st.sceneJson);
  const layer = room?.layers?.find((b) => b.id === id);
  if (!layer) return id;
  const planned = edit(readChain(layer, st.catalog));
  const memory = typeof planned === 'string' ? null : memoryInTheMiddle(planned, st.catalog);
  if (typeof planned === 'string' || memory) {
    st.toast(typeof planned === 'string' ? planned : `${effectLabel(memory)} keeps a memory, so it can only run first or last in a chain`, 'info');
    return id;
  }
  // Every id on either leg, so a new stage id is free on both. Each leg's run starts
  // from the same set, so the same chain gets the same ids on the wall and the draft.
  const taken = [st.sceneJson, st.liveSceneJson].flatMap((j) => layersAndStages(parseScene(j)?.layers ?? []).map((b) => b.id));
  const plain = defaultsFor(st.catalog[PLAIN_CLIP]?.inputs ?? []);
  const writes: (ChainWrite | null)[] = [];
  commitSceneMutationNow((s) => {
    const i = (s.layers ?? []).findIndex((b: Layer) => b.id === id);
    const before = i >= 0 ? readChain(s.layers[i], st.catalog) : null;
    const next = before && edit(before);
    if (!before || !next || typeof next === 'string' || memoryInTheMiddle(next, st.catalog)) {
      writes.push(null);
      return s;
    }
    writes.push(writeChain(s.layers, i, before, next, new Set(taken), plain));
    return s;
  });
  // The mutator ran on the draft, then (Live) on the wall.
  const [draft, live] = writes;
  if (draft) moveChainPins('design', draft);
  if (wall && live) moveChainPins('live', live);
  return (wall ? live : draft)?.replacedBy ?? id;
}

const fxAt = (c: Chain, entry: string) => c.fx.findIndex((e) => e.id === entry);

/** Append an effect to the end of layer `id`'s chain (the FX stack's "+ Add effect").
 *  A deck generator keeps its id (it links the slot): it becomes the source stage of a
 *  new layer, as `switchLayerEffect` does. Returns the layer to select. */
export function addChainEffect(id: string, name: string): string {
  if (isGeneratorLayer(id)) return switchLayerEffect(id, name);
  const inputs = useStore.getState().catalog[name]?.inputs ?? [];
  return editChain(id, (c) => ({ ...c, plain: null, fx: [...c.fx, { id: '', effect: name, params: defaultsFor(inputs) }] }));
}

/** Take one effect off the chain, wherever it sits. The last one off leaves the
 *  clip playing as-is, or gives a deck generator back its own layer. */
export function removeChainEffect(layer: string, entry: string): string {
  return editChain(layer, (c) => (fxAt(c, entry) < 0 ? 'That effect is no longer in this chain' : { ...c, fx: c.fx.filter((e) => e.id !== entry) }));
}

/** One step earlier (-1) or later (+1) in signal order. */
export function moveChainEffect(layer: string, entry: string, dir: -1 | 1): string {
  return editChain(layer, (c) => {
    const i = fxAt(c, entry);
    const j = i + dir;
    if (i < 0 || j < 0 || j >= c.fx.length) return 'It is already at that end of the chain';
    const fx = [...c.fx];
    [fx[i], fx[j]] = [fx[j], fx[i]];
    return { ...c, fx };
  });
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

/** Bypass one effect of a chain on the room's leg (a pin: zero rebuild, playable on the
 *  wall, and like any wall pin it lands on the draft too). */
export function setChainBypass(entry: string, on: boolean) {
  pin(entry, BYPASS, on ? 1 : null);
}

/** One layer's scene edit (the layer itself, not a stage). */
function editLayer(id: string, fn: (b: Layer) => void) {
  commitSceneMutation((s) => {
    const i = (s.layers ?? []).findIndex((b: Layer) => b.id === id);
    if (i >= 0) fn(s.layers[i]);
    return s;
  });
}

/** What a layer lights: a region, a group or all of them. How members light
 *  carries over, except onto a single region. */
export function setLayerTarget(id: string, kind: 'region' | 'group' | 'all', value?: string) {
  const { pack } = useStore.getState();
  const groups = pack?.groups.map((g) => g.id) ?? [];
  const ids = pack?.regions.map((r) => r.id) ?? [];
  editLayer(id, (b) => {
    const sel = b.select ?? {};
    const next: any =
      kind === 'all' ? { all: true } : kind === 'region' ? { region: value ?? ids[0] ?? '' } : { group: value ?? sel.group ?? groups[0] ?? '' };
    if (kind !== 'region') {
      if (sel.pick) next.pick = sel.pick;
      if (sel.merge) next.merge = true;
    }
    b.select = next;
  });
  // The layer moved: an earlier region or group pick no longer describes it.
  const st = useStore.getState();
  st.setSelectedRegionId(null);
  st.setSelectedGroupId(null);
}

export type MembersMode = 'each' | 'merge' | 'random_each' | 'random_static';

/** How a group layer lights its members. `merge` and `pick` exclude each other
 *  (the engine errors on both). */
export function setLayerMembers(id: string, mode: MembersMode) {
  editLayer(id, (b) => {
    const { merge: _merge, pick: _pick, ...s } = b.select;
    if (mode === 'merge') s.merge = true;
    else if (mode === 'random_each') s.pick = { mode, rate: { driver: 'clock.bars', n: 4 } };
    else if (mode === 'random_static') s.pick = { mode };
    b.select = s;
  });
}

/** Rename a layer: its id, so everything keyed by the id moves with it. Its draft
 *  pins (opacity, mute, solo, dials) follow in the same undo step; the wall keeps
 *  the old id and its own pins until TAKE, which adopts the draft's. A generator's
 *  layer is named by its deck slot and stays put. */
export function renameLayer(id: string, name: string) {
  const st = useStore.getState();
  if (isGeneratorLayer(id)) {
    st.toast('A generator’s layer is named by its deck slot', 'info');
    return;
  }
  // In Live the rename would reach the wall with its pins (faders, mutes) still
  // under the old id, so a faded layer would jump back in front of the crowd.
  if (editsTheWall()) {
    st.toast('Rename layers in Design: the wall’s faders are keyed by the name', 'info');
    return;
  }
  // Stages share the layer ids: a clash with one is an engine error.
  const taken = new Set(layersAndStages(draftLayers()).map((b) => b.id));
  taken.delete(id);
  const next = uniqueId(name, taken);
  if (next === id) return;
  editLayer(id, (b) => {
    b.id = next;
  });
  for (const [param, value] of Object.entries(st.overrides.design[id] ?? {})) {
    pin(next, param, value, 'design');
    pin(id, param, null, 'design');
  }
  st.setSelectedLayerId(next);
}

/** A copy of the layer right after it, selected; its stages get fresh ids. */
export function duplicateLayer(id: string) {
  const layers = draftLayers();
  const layer = layers.find((b) => b.id === id);
  if (!layer) return;
  const copyId = uniqueId(id + '_copy', new Set(layers.map((b) => b.id)));
  commitSceneMutation((s) => {
    const i = s.layers.findIndex((b: Layer) => b.id === id);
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
  useStore.getState().setSelectedLayerId(copyId);
}

/** Clear every selection (layer, region, group, ⇧-click set) — Esc in
 *  Prepare, the inspector's ×, a click on the empty map. */
export function clearSelection() {
  const st = useStore.getState();
  st.setSelectedLayerId(null);
  st.setSelectedRegionId(null);
  st.setSelectedGroupId(null);
  st.setRegionSet([]);
}

// ---------- layer delete (design scene edits) ----------
//
// Deleting a layer is one click/key (inspector, the Layers tab in Design,
// Delete/⌫); ⌘Z takes it back like any draft edit (`history.ts`). DESIGN-only
// like every structural edit — the wall keeps the layer until TAKE.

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

// ---------- groups (the pack's `identity.json`; the engine is its only writer) ----------
//
// A group is a named set of regions; layers, renders and deck rows can target
// it. Member edits only re-resolve DESIGN: the wall's plan keeps its old members
// until TAKE. Rename and delete reach layers by name, so they refuse while LIVE
// names the group. Saved looks are not rewritten (same as an effect rename).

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
 *  Deck rows follow; render records and saved looks keep the old name. */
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
  void renameDeckRow(groupTarget(from), groupTarget(to));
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
  void retireDeckRow(groupTarget(id));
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

export function deleteLayer(id: string): boolean {
  const st = useStore.getState();
  const layer = (parseScene(st.sceneJson)?.layers ?? []).find((b) => b.id === id);
  if (!layer) {
    st.toast(`“${id}” isn’t in DESIGN — nothing to delete`, 'warn');
    return false;
  }
  deleteLayers([id]);
  st.toast(`Deleted “${layerTitle(layer, st.pack)} · ${effectLabel(layer.effect)}” from DESIGN — ⌘Z restores it`, 'info');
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

/** Delete from the room you're in (the Layers tab, the ⌫ key). In Live this
 *  is the "edit →" move: you land in the Design room, nothing is
 *  deleted yet — the row the operator meant is right there to delete. */
export function deleteLayerOnHands(id: string): boolean {
  if (controlLeg() === 'live') {
    editInDesign(id);
    if (draftHasLayer(id)) useStore.getState().toast('Layers are deleted in Design. Delete again here, then TAKE.', 'info');
    return false;
  }
  return deleteLayer(id);
}

/** Live's "edit →": the Design room with this layer selected. A layer the draft
 *  no longer has can't be edited there until the wall is copied back. */
export function editInDesign(id: string) {
  const st = useStore.getState();
  if (draftHasLayer(id)) {
    st.setRoute('design');
    return;
  }
  st.toast(`“${prettify(id)}” is on the wall but not in the draft. PULL copies the wall over the draft`, 'info', {
    action: {
      label: 'PULL',
      run: () => void pullLive().then(() => useStore.getState().setRoute('design')),
    },
  });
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
  { id: 'free', label: 'Free', group: 'clock', title: 'A shape in seconds, independent of the BPM', spec: { driver: 'clock.phase', rate: 0.125 } },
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
export const FREE_RATES = [1, 2, 4, 8, 16, 32, 64];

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
export const legSceneJson = (leg: LegName) => {
  const st = useStore.getState();
  return leg === 'live' ? st.liveSceneJson || st.sceneJson : st.sceneJson;
};

/** Change what drives one dial, on the leg the room plays. `fn` returns the new
 *  param value, or undefined for no change.
 *
 *  Design: a scene edit like any other. Live: modulation is playing, not
 *  authoring, so it reaches the wall at once and rebuilds nothing
 *  (`live.setParam`). Like a pin it also goes on the draft when that layer runs
 *  the same effect, so the next TAKE doesn't drop it and the draft doesn't read
 *  as changed. */
function writeModParam(layer: string, param: string, fn: (prev: any) => any) {
  if (controlLeg() === 'design') {
    mutateLayer(layer, (b) => {
      const next = fn(b.params?.[param]);
      if (next !== undefined) b.params = { ...(b.params ?? {}), [param]: next };
    });
    return;
  }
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
        const period = same ? modPeriod(prev)! : src.id === 'tempo' ? 4 : 8;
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

/** How long each onset hit glows, in seconds. */
export function setModDecay(layer: string, param: string, decay: number) {
  patchMod(layer, param, (prev) => (prev.driver === 'audio.onset' || prev.driver === 'audio.feature' ? { ...prev, decay } : prev));
}

/** Write the design leg's knob pins into scene.json params and clear them —
 *  "what I dialled in" becomes the scene (looks/saves carry it). */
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
export function tapTempo() {
  const now = performance.now();
  if (taps.length && now - taps[taps.length - 1] > 2000) taps.length = 0;
  taps.push(now);
  if (taps.length > 8) taps.shift();
  if (taps.length < 3) return;
  const iv = (taps[taps.length - 1] - taps[0]) / (taps.length - 1);
  setBpm(Math.round((60000 / iv) * 10) / 10);
}

export function setBpm(bpm: number) {
  const b = Math.min(400, Math.max(20, bpm));
  const st = useStore.getState();
  if (st.transport) {
    st.setTransport({
      live: { ...st.transport.live, bpm: b },
      design: { ...st.transport.design, bpm: b },
    });
  }
  throttled('bpm', 60, () => {
    transportSet({ bpm: b }).catch(warn('transport.set'));
  });
  // scene.json is what a cold boot reads — persist the tempo there too
  // (design leg; live already has it from transport.set).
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

// ---------- looks (the clip bank) ----------

export async function loadLooks() {
  try {
    useStore.getState().setLooks(await looksList());
  } catch (e) {
    console.warn('looks_list', e);
  }
}

export async function saveLook(name: string) {
  const st = useStore.getState();
  const text = bakeDesignPins() ?? st.sceneJson;
  const thumb = await grabDesignFrame();
  try {
    await lookWrite(name, text, thumb);
    st.setCuedLook(name);
    await loadLooks();
    st.toast(`Saved look “${name}”`, 'ok');
  } catch (e) {
    st.toast(`Save failed — ${e}`, 'bad');
  }
}

/** One fresh JPEG of the draft. With the native monitor nothing holds the `preview`
 *  channel in the Design room, so the last frame in the store may be old or absent. */
function grabDesignFrame(timeoutMs = 700): Promise<string | null> {
  return new Promise((resolve) => {
    demandChannel('preview', true);
    const finish = () => {
      window.clearTimeout(guard);
      unsub();
      demandChannel('preview', false);
      resolve(useStore.getState().preview?.data_b64 ?? null);
    };
    const guard = window.setTimeout(finish, timeoutMs);
    const unsub = useStore.subscribe((s, prev) => {
      if (s.preview !== prev.preview) finish();
    });
  });
}

/** Cue a look into DESIGN (the preview); `go` also TAKEs it live. In the Live
 *  room a look always goes (there is no TAKE there to send it). */
export async function recallLook(name: string, go = false) {
  const st = useStore.getState();
  go ||= editsTheWall();
  const undo = !go && draftHasEdits() ? draftSnapshot() : null;
  try {
    const text = await lookRead(name);
    // Pins on design would mask the look's own values. Cleared in the same task
    // as the commit below, so the recall is one undo step.
    for (const [b, row] of Object.entries(st.overrides.design)) {
      for (const p of Object.keys(row)) if (!p.startsWith('@')) pin(b, p, null, 'design');
    }
    // Await the design apply (incl. its probe) so a GO fades to the look,
    // not to whatever design held a moment ago.
    // (Re-serialized through parseScene: an old look lands in scene.json with new keys.)
    const scene = parseScene(text);
    await commitSceneNow(scene ? JSON.stringify(scene, null, 2) : text);
    st.setCuedLook(name);
    if (go) await take();
    else if (undo) st.toast(`Loaded “${name}” over your draft`, 'info', { action: { label: 'Undo', run: undo } });
  } catch (e) {
    st.toast(`Couldn’t load “${name}” — ${e}`, 'bad');
  }
}

export async function deleteLook(name: string) {
  try {
    await lookDelete(name);
    await loadLooks();
  } catch (e) {
    useStore.getState().toast(String(e), 'bad');
  }
}
