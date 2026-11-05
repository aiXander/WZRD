// Debounced scene-commit path shared by every widget that mutates
// scene.json (layer inspector, driver rack, surface canvas).
//
// Semantics:
//   - The store's `sceneJson` updates immediately (optimistic — the UI never
//     waits on the engine).
//   - The engine push (`scene.load`, full plan rebuild) trails by ~150 ms so
//     a slider drag or rapid keystrokes collapse into one rebuild.
//   - The disk write trails the *accepted* push by ~650 ms and ONLY happens
//     for scenes the engine accepted. A rejected draft stays in memory (the
//     widgets keep showing it, the Reload pill shows FAIL) but never reaches
//     disk — the file must stay last-good so a restart always recovers.
//     (2026-07-11: persisting rejected scenes let one bad edit brick every
//     subsequent boot into a white projector window.)
//   - The engine-side reload dedupe skips the file-watcher echo of our own
//     write.
//   - Every commit is recorded for undo (`history.ts`), so a new path that
//     changes the draft without coming through here isn't undoable.
//   - **In the Live room a mutation plays on the wall at once** (no TAKE):
//     the same mutator runs on the live scene (`live.load`, latest wins, one in
//     flight) and on the draft, so a later TAKE from Design doesn't undo it.
//     A shader the engine hasn't tested yet is refused on the wall
//     (`needs_probe`): the draft's probe clears it, then the wall retries.
//     `commitDraftMutation` is the draft-only form, for edits whose wall half
//     went another way (`live.setParam`, `transport.set`).
//   - **A drag writes at most once per frame** (`commitSceneMutationPerFrame`):
//     the first move of a frame lands at once, the frame's other moves fold into
//     one write at the next frame. Every other write lands those first, so edits
//     never reorder.

import { liveLoad, sceneGetState, sceneLoad, writeSceneFile } from '../api/ipc';
import { parseScene } from './scene';
import { useStore } from './store';

let pushTimer: number | null = null;
/** history.ts records every commit for undo (registered from there, so this
 *  module doesn't import it). Called with the draft before and after. */
let commitObserver: ((before: string, after: string) => void) | null = null;
export function observeCommits(fn: (before: string, after: string) => void) {
  commitObserver = fn;
}
let persistTimer: number | null = null;
let pending: string | null = null;

const PUSH_DEBOUNCE_MS = 150;
const PERSIST_AFTER_ACCEPT_MS = 650;

/** The draft becomes `text` in the store (optimistic) and is recorded for undo;
 *  the engine push is the caller's. */
function stageDraft(text: string) {
  const st = useStore.getState();
  commitObserver?.(st.sceneJson, text);
  st.setSceneJson(text);
  st.setSceneDirty(true);
  pending = text;
}

/** Push `text` to the engine; persisted once accepted. A rejection shows on the
 *  Reload pill at once (the engine's sticky hot_reload FAIL follows, this beats
 *  the fan-out) and leaves the disk file untouched. */
async function pushDraft(text: string): Promise<void> {
  const push = sceneLoad(text);
  inflight = push;
  try {
    await push;
  } catch (e) {
    useStore.getState().setHotReload({ target: 'scene', ok: false, elapsed_ms: 0, message: String(e) });
    throw e;
  } finally {
    if (inflight === push) inflight = null;
  }
  schedulePersist(text);
}

/** The newest `scene.load` still waiting on the engine (its probe can take a second). */
let inflight: Promise<unknown> | null = null;

/** Push a draft edit still in its debounce now, and resolve once the engine has
 *  answered the newest push: TAKE sends design as the engine holds it at the
 *  press, so it must hold what the operator sees. A refused push is already on
 *  the Reload pill and doesn't stop the TAKE. */
export async function settleDraft(): Promise<void> {
  flushFrameQueue();
  if (pushTimer != null && pending != null) {
    window.clearTimeout(pushTimer);
    pushTimer = null;
    pushDraft(pending).catch((e) => console.error('scene apply:', e));
  }
  await inflight?.catch(() => {});
}

export function commitSceneText(text: string) {
  flushFrameQueue();
  stageDraft(text);
  if (pushTimer != null) window.clearTimeout(pushTimer);
  pushTimer = window.setTimeout(() => {
    pushTimer = null;
    if (pending == null) return;
    pushDraft(pending).catch((e) => console.error('scene apply:', e));
  }, PUSH_DEBOUNCE_MS);
}

/** Push immediately (no debounce) and resolve once the engine accepted it —
 *  for actions that must sequence after the apply (recall-then-TAKE). */
export async function commitSceneNow(text: string): Promise<void> {
  flushFrameQueue();
  if (pushTimer != null) window.clearTimeout(pushTimer);
  pushTimer = null;
  stageDraft(text);
  await pushDraft(text);
}

/** Persist an engine-accepted scene text to disk, debounced. Skipped when a
 *  newer edit superseded it — that edit's own push cycle persists (or holds
 *  back) the newer text. */
function schedulePersist(text: string) {
  if (persistTimer != null) window.clearTimeout(persistTimer);
  persistTimer = window.setTimeout(() => {
    persistTimer = null;
    if (pending !== text) return;
    writeSceneFile(text)
      .then(() => {
        // Only clear dirty if nothing changed while the write was in flight.
        if (useStore.getState().sceneJson === text) {
          useStore.getState().setSceneDirty(false);
        }
      })
      .catch((e) => console.error('scene persist:', e));
  }, PERSIST_AFTER_ACCEPT_MS);
}

/**
 * §5.10 operator adoption: flush the re-synced store scene (agent-authored,
 * already engine-accepted by construction — it was applied before the
 * reverse-sync pulled it) to scene.json. The one deliberate human act in the
 * persistence story; the engine's watcher echo is absorbed by the §3.5
 * content-equality dedupe.
 */
export function adoptAgentScene(): Promise<void> {
  flushFrameQueue();
  const st = useStore.getState();
  const text = st.sceneJson;
  return writeSceneFile(text).then(() => {
    const now = useStore.getState();
    if (now.sceneJson === text) now.setSceneDirty(false);
    now.setAgentEdit(null);
  });
}

/**
 * Before the engine re-roots (project switch / restart): push + persist any
 * edit still in flight, so the old project's last change lands in its own
 * scene.json instead of being lost — or worse, written into the next one.
 * A rejected push is dropped, same rule as always: disk stays last-good.
 */
export async function settleCommits(): Promise<void> {
  flushFrameQueue();
  const hadPush = pushTimer != null;
  const hadPersist = persistTimer != null;
  dropPendingTimers();
  const text = pending;
  pending = null;
  if (text == null || (!hadPush && !hadPersist)) return;
  try {
    if (hadPush) await sceneLoad(text);
    await writeSceneFile(text);
    if (useStore.getState().sceneJson === text) useStore.getState().setSceneDirty(false);
  } catch (e) {
    console.warn('settle scene before re-root:', e);
  }
}

/** After a re-root: forget anything that was aimed at the previous engine. */
export function dropPendingCommits() {
  dropPendingTimers();
  pending = null;
}

function dropPendingTimers() {
  if (pushTimer != null) window.clearTimeout(pushTimer);
  if (persistTimer != null) window.clearTimeout(persistTimer);
  if (frameGate != null) cancelAnimationFrame(frameGate);
  pushTimer = null;
  persistTimer = null;
  frameGate = null;
  frameQueue = [];
}

/** Parse → clone → mutate → stringify; null when the scene doesn't parse. */
function mutatedScene(mutator: (scene: any) => any, json?: string): string | null {
  flushFrameQueue();
  const scene: any = parseScene(json ?? useStore.getState().sceneJson);
  if (scene == null) {
    console.warn('scene.json does not parse — mutation skipped');
    return null;
  }
  const next = mutator(structuredClone(scene)) ?? scene;
  return JSON.stringify(next, null, 2);
}

/** The Live room on a two-leg engine: scene edits go to the wall. */
export function editsTheWall(): boolean {
  const st = useStore.getState();
  return st.route === 'live' && !!st.deck?.two_leg;
}

export function commitSceneMutation(mutator: (scene: any) => any) {
  if (editsTheWall()) return commitToWall(mutator, false);
  commitDraftMutation(mutator);
}

/** The same with no debounce: for one discrete click (nothing to collapse),
 *  where the 150 ms would be a visible delay. */
export function commitSceneMutationNow(mutator: (scene: any) => any) {
  if (editsTheWall()) return commitToWall(mutator, true);
  const text = mutatedScene(mutator);
  if (text != null) commitSceneNow(text).catch((e) => console.error('scene apply:', e));
}

// ---------- a drag: at most one write per frame ----------

let frameQueue: ((scene: any) => any)[] = [];
let frameGate: number | null = null;

/** `commitSceneMutation` for a value a drag moves on every pointer event (a dial).
 *  The first write of a frame lands at once, in the caller's task: the dial
 *  answers on the next paint, and a pin the same move cleared is the same undo
 *  step. The frame's further moves fold into one write at the next frame. */
export function commitSceneMutationPerFrame(mutator: (scene: any) => any) {
  if (frameGate != null) {
    frameQueue.push(mutator);
    return;
  }
  commitSceneMutation(mutator);
  frameGate = requestAnimationFrame(frameTick);
}

function frameTick() {
  frameGate = null;
  if (!frameQueue.length) return;
  flushFrameQueue();
  frameGate = requestAnimationFrame(frameTick);
}

/** Commit the moves still waiting for a frame, as one write. Every other write
 *  path calls this first, so a click right after a drag lands after it. */
function flushFrameQueue() {
  if (!frameQueue.length) return;
  const queued = frameQueue;
  frameQueue = [];
  commitSceneMutation((scene) => queued.reduce((s, m) => m(s) ?? s, scene));
}

/** A draft-only scene edit, whatever the room. */
export function commitDraftMutation(mutator: (scene: any) => any) {
  const text = mutatedScene(mutator);
  if (text != null) commitSceneText(text);
}

/** Live room: the draft first, then the wall, so a caller reading what its
 *  mutator returned (the layer it played) gets the wall's answer. */
function commitToWall(mutator: (scene: any) => any, now: boolean) {
  flushFrameQueue();
  const st = useStore.getState();
  const draft = mutatedScene(mutator);
  const wall = mutatedScene(mutator, st.liveSceneJson || st.sceneJson);
  if (draft != null) {
    if (now) {
      draftApply = commitSceneNow(draft);
      draftApply.catch((e) => console.error('scene apply:', e));
    } else commitSceneText(draft);
  }
  if (wall == null) return;
  st.setLiveSceneJson(wall);
  wallQueued = wall;
  if (!wallBusy) void drainWall();
}

let wallQueued: string | null = null;
let wallBusy = false;
/** The newest immediate draft push from the Live room (its probe may be running). */
let draftApply: Promise<void> | null = null;

/** One `live.load` in flight, the newest edit next: a drag collapses into
 *  as many rebuilds as the engine can take, never a backlog. */
async function drainWall() {
  wallBusy = true;
  while (wallQueued != null) {
    const text = wallQueued;
    wallQueued = null;
    try {
      await liveLoad(text);
    } catch (e) {
      if (!String(e).includes('needs_probe')) {
        wallFailed(e);
        continue;
      }
      // The draft carries the same shader: let its probe clear it, then retry
      // with the newest edit. Taken before the await: one queued during the
      // retry goes out on the next turn of the loop, not dropped.
      try {
        await flushDraft();
        const retry = wallQueued ?? text;
        wallQueued = null;
        await liveLoad(retry);
      } catch (e2) {
        wallFailed(e2);
      }
    }
  }
  wallBusy = false;
}

function wallFailed(e: unknown) {
  useStore.getState().toast(`Not on the wall: ${String(e).replace(/^needs_probe: /, '')}`, 'warn');
  void refreshLiveScene();
}

/** Re-read the wall's scene into the store (after a TAKE, a refused wall edit, boot). */
export async function refreshLiveScene() {
  try {
    const l = await sceneGetState('live');
    if (l?.json) useStore.getState().setLiveSceneJson(l.json);
  } catch (e) {
    console.warn('live scene', e);
  }
}

/** Push a debounced draft edit now and wait for the engine (incl. its probe). */
async function flushDraft() {
  if (draftApply) await draftApply;
  if (pushTimer == null || pending == null) return;
  window.clearTimeout(pushTimer);
  pushTimer = null;
  await pushDraft(pending);
}

/** Push + persist the current design scene now (⌘S). */
export function flushScene(): void {
  flushFrameQueue();
  const text = useStore.getState().sceneJson;
  commitSceneNow(text).catch((e) => console.error('scene flush:', e));
}
