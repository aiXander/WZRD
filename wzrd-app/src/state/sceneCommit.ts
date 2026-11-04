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

export function commitSceneText(text: string) {
  const st = useStore.getState();
  commitObserver?.(st.sceneJson, text);
  st.setSceneJson(text);
  st.setSceneDirty(true);
  pending = text;

  if (pushTimer != null) window.clearTimeout(pushTimer);
  pushTimer = window.setTimeout(() => {
    pushTimer = null;
    if (pending == null) return;
    const text = pending;
    sceneLoad(text)
      .then(() => schedulePersist(text))
      .catch((e) => {
        // Rejected: reflect it on the Reload pill immediately (the engine
        // also emits a sticky hot_reload FAIL, this just beats the fan-out)
        // and leave the disk file untouched.
        console.error('scene apply:', e);
        useStore.getState().setHotReload({
          target: 'scene',
          ok: false,
          elapsed_ms: 0,
          message: String(e),
        });
      });
  }, PUSH_DEBOUNCE_MS);
}

/** Push immediately (no debounce) and resolve once the engine accepted it —
 *  for actions that must sequence after the apply (recall-then-TAKE). */
export async function commitSceneNow(text: string): Promise<void> {
  const st = useStore.getState();
  if (pushTimer != null) window.clearTimeout(pushTimer);
  pushTimer = null;
  commitObserver?.(st.sceneJson, text);
  st.setSceneJson(text);
  st.setSceneDirty(true);
  pending = text;
  try {
    await sceneLoad(text);
    schedulePersist(text);
  } catch (e) {
    useStore.getState().setHotReload({ target: 'scene', ok: false, elapsed_ms: 0, message: String(e) });
    throw e;
  }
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
  pushTimer = null;
  persistTimer = null;
}

/** Parse → clone → mutate → stringify; null when the scene doesn't parse. */
function mutatedScene(mutator: (scene: any) => any, json = useStore.getState().sceneJson): string | null {
  const scene: any = parseScene(json);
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

/** A draft-only scene edit, whatever the room. */
export function commitDraftMutation(mutator: (scene: any) => any) {
  const text = mutatedScene(mutator);
  if (text != null) commitSceneText(text);
}

/** Live room: the draft first, then the wall, so a caller reading what its
 *  mutator returned (the layer it played) gets the wall's answer. */
function commitToWall(mutator: (scene: any) => any, now: boolean) {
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
      // The draft carries the same shader: let its probe clear it, then retry.
      try {
        await flushDraft();
        await liveLoad(wallQueued ?? text);
        wallQueued = null;
      } catch (e2) {
        wallFailed(e2);
      }
    }
  }
  wallBusy = false;
}

function wallFailed(e: unknown) {
  const st = useStore.getState();
  st.toast(`Not on the wall: ${String(e).replace(/^needs_probe: /, '')}`, 'warn');
  sceneGetState('live')
    .then((l) => l?.json && useStore.getState().setLiveSceneJson(l.json))
    .catch((err) => console.warn('live scene', err));
}

/** Push a debounced draft edit now and wait for the engine (incl. its probe). */
async function flushDraft() {
  if (draftApply) await draftApply;
  if (pushTimer == null || pending == null) return;
  window.clearTimeout(pushTimer);
  pushTimer = null;
  const text = pending;
  await sceneLoad(text);
  schedulePersist(text);
}

/** Push + persist the current design scene now (⌘S). */
export function flushScene(): void {
  const text = useStore.getState().sceneJson;
  commitSceneNow(text).catch((e) => console.error('scene flush:', e));
}
