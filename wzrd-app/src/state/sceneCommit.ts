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
//   - **Aimed at the wall, a mutation plays there at once** (no TAKE; the aim,
//     `store.aim`, show-room D3): the same mutator runs on the live scene
//     (`live.load`, latest wins, one in flight) and on the draft, so a later
//     TAKE doesn't undo it.
//     A shader the engine hasn't tested yet is refused on the wall
//     (`needs_probe`): the draft's probe clears it, then the wall retries.
//     A refusal that stands (the retry's too) takes the edit back off the draft
//     (`wallFailed`), so TAKE isn't armed with what the wall refused: only the places
//     it changed, so a draft edit made meanwhile stays; undo forgets it too.
//     `commitDraftMutation` is the draft-only form, for edits whose wall half
//     went another way (`live.setParam`, `transport.set`).
//   - **A drag writes at most once per frame** (`commitSceneMutationPerFrame`):
//     the first move of a frame lands at once, the frame's other moves fold into
//     one write at the next frame. Every other write lands those first, so edits
//     never reorder.

import { liveLoad, sceneGetState, sceneLoad, writeSceneFile, type WallPin } from '../api/ipc';
import { canonical, parseScene, sceneJsonFor, scenePatch, takeBackScene, type Patch } from './scene';
import { legOf, useStore } from './store';

let pushTimer: number | null = null;
/** history.ts records every commit for undo (registered from there, so this
 *  module doesn't import it). Called with the draft before and after. */
let commitObserver: ((before: string, after: string) => void) | null = null;
export function observeCommits(fn: (before: string, after: string) => void) {
  commitObserver = fn;
}
/** history.ts again: `mark` names its newest entry when a wall edit stages; a refusal
 *  has it `scrub` the edit out of the entries from there on, so undo can't put it back.
 *  `fix` takes a snapshot's text, its entry's id and side (null: not an entry's). */
export type SnapshotFix = (text: string, entry: number | null, side: 'before' | 'after') => string;
type RollbackObserver = { mark: () => number; scrub: (since: number, fix: SnapshotFix) => void };
let rollbackObserver: RollbackObserver | null = null;
export function observeRollbacks(o: RollbackObserver) {
  rollbackObserver = o;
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
 *  the fan-out) and leaves the disk file untouched.
 *
 *  A push the engine dropped for a newer one (a dial turned while the first one's
 *  shader probes, a CLEAR) isn't a failure: the newer push carries this edit and
 *  reports + persists for it. This one resolves once that one has answered, so a
 *  caller sequencing after its apply (undo, a wall edit's probe) still does. */
async function pushDraft(text: string): Promise<void> {
  const push = sceneLoad(text);
  inflight = push;
  try {
    await push;
  } catch (e) {
    if (!String(e).includes('superseded')) {
      useStore.getState().setHotReload({ target: 'scene', ok: false, elapsed_ms: 0, message: String(e) });
      throw e;
    }
    for (let newer: Promise<unknown> | null = inflight; newer && newer !== push; newer = inflight === newer ? null : inflight) {
      await newer.catch(() => {});
    }
    return;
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
    // An agent changed the draft since (`telemetry.ts::resyncChange`): the engine reloads
    // this file, so writing our older text would undo the agent's edit. The next edit of
    // ours carries both to disk.
    if (useStore.getState().sceneJson !== text) return;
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
 * Before the engine re-roots (project switch / restart), and before any act
 * that needs the engine to hold the latest draft (a layer aimed away, a group
 * rename or delete, relink, show setup): push + persist any
 * edit still in flight, so the old project's last change lands in its own
 * scene.json instead of being lost — or worse, written into the next one.
 * A rejected push is dropped, same rule as always: disk stays last-good.
 */
export async function settleCommits(): Promise<void> {
  flushFrameQueue();
  const hadPush = pushTimer != null;
  const hadPersist = persistTimer != null;
  // A push still waiting on the engine (its probe can take a second) is persisted
  // here too: its own persist would come after the re-root and be dropped.
  const flight = inflight;
  dropPendingTimers();
  const text = pending;
  pending = null;
  // A wall edit still going out lands on this show's wall, not the next one's.
  await wallRun?.catch(() => {});
  if (text == null || (!hadPush && !hadPersist && !flight)) return;
  try {
    if (hadPush) await sceneLoad(text);
    else if (flight) await flight;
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
  wallQueued = null;
  wallMirrors = [];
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

/** Parse → mutate → stringify; null when the scene doesn't parse. (`parseScene`
 *  hands back a fresh object, so the mutator may edit it in place.) */
function mutatedScene(mutator: (scene: any) => any, json?: string): string | null {
  flushFrameQueue();
  const scene: any = parseScene(json ?? useStore.getState().sceneJson);
  if (scene == null) {
    console.warn('scene.json does not parse — mutation skipped');
    return null;
  }
  return JSON.stringify(mutator(scene) ?? scene, null, 2);
}

/** Aimed at the wall on a two-leg engine: scene edits go to the wall. */
export function editsTheWall(): boolean {
  const st = useStore.getState();
  return legOf(st) === 'live' && !!st.deck?.two_leg;
}

export function commitSceneMutation(mutator: (scene: any) => any) {
  if (editsTheWall()) return commitToWall(mutator, false);
  commitDraftMutation(mutator);
}

/** The same with no debounce: for one discrete click (nothing to collapse),
 *  where the 150 ms would be a visible delay. */
/** `wallPins` (read once the mutator has run on the wall's scene): pins the engine
 *  writes in the same step as the wall's new plan, so what the edit adds can arrive
 *  already pinned. A separate pin write lands before or after the plan, never with it. */
export function commitSceneMutationNow(mutator: (scene: any) => any, wallPins?: () => WallPin[]) {
  if (editsTheWall()) return commitToWall(mutator, true, wallPins);
  const text = mutatedScene(mutator);
  if (text != null) commitSceneNow(text).catch((e) => console.error('scene apply:', e));
}

// ---------- a drag: at most one write per frame ----------

let frameQueue: ((scene: any) => any)[] = [];
/** The leg the queued moves were made on (true = the wall): fixed at the move, so a
 *  FIRE / CUE that moves the aim before the next frame can't carry a cue's dial
 *  onto the wall (or a wall dial into the draft alone). */
let frameOnWall = false;
let frameGate: number | null = null;

/** `commitSceneMutation` for a value a drag moves on every pointer event (a dial).
 *  The first write of a frame lands at once, in the caller's task: the dial
 *  answers on the next paint, and a pin the same move cleared is the same undo
 *  step. The frame's further moves fold into one write at the next frame. */
export function commitSceneMutationPerFrame(mutator: (scene: any) => any) {
  if (frameGate != null) {
    const wall = editsTheWall();
    if (frameQueue.length && wall !== frameOnWall) flushFrameQueue();
    frameOnWall = wall;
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
  const fold = (scene: any) => queued.reduce((s, m) => m(s) ?? s, scene);
  if (frameOnWall && useStore.getState().deck?.two_leg) commitToWall(fold, false);
  else commitDraftMutation(fold);
}

/** A scene edit on one leg whatever the aim (row auto-pilot, which plays where the row
 *  plays and never moves the operator's hands): the wall (mirrored onto the draft, as
 *  any wall edit), or the draft alone. */
export function commitOnLeg(mutator: (scene: any) => any, leg: 'design' | 'live') {
  if (leg === 'live' && useStore.getState().deck?.two_leg) return commitToWall(mutator, false);
  commitDraftMutation(mutator);
}

/** A draft-only scene edit, whatever the room. */
export function commitDraftMutation(mutator: (scene: any) => any) {
  const text = mutatedScene(mutator);
  if (text != null) commitSceneText(text);
}

/** Aimed at the wall: the draft first, then the wall, so a caller reading what its
 *  mutator returned (the layer it played) gets the wall's answer. */
function commitToWall(mutator: (scene: any) => any, now: boolean, pins?: () => WallPin[]) {
  flushFrameQueue();
  const st = useStore.getState();
  const before = st.sceneJson;
  const mark = rollbackObserver?.mark() ?? 0;
  const draft = mutatedScene(mutator);
  const wall = mutatedScene(mutator, sceneJsonFor(st, 'live'));
  if (draft != null) {
    if (now) {
      draftApply = commitSceneNow(draft);
      draftApply.catch((e) => console.error('scene apply:', e));
    } else commitSceneText(draft);
  }
  if (wall == null) return;
  const seq = ++wallSeq;
  if (draft != null) track(seq, before, useStore.getState().sceneJson, mark);
  st.setLiveSceneJson(wall);
  // An edit still queued goes out as this one: its pins come along.
  wallQueued = { text: wall, seq, pins: [...(wallQueued?.pins ?? []), ...(pins?.() ?? [])] };
  if (!wallBusy) wallRun = drainWall();
}

/** A wall scene on its way; `seq` orders it among the wall edits. */
type WallEdit = { text: string; seq: number; pins: WallPin[] };
let wallQueued: WallEdit | null = null;
let wallSeq = 0;
/** The draft half of the wall edits the engine hasn't taken yet, oldest first: the draft
 *  just before and just after (and the undo history's `mark` then). What a refusal takes
 *  back off the draft. Edits still queued go out as one load (the newest), so a run of
 *  them is one entry (`track`): a wall drag during a long load is one, not one per frame. */
type Tracked = { seq: number; before: string; after: string; mark: number };
let wallMirrors: Tracked[] = [];
/** Past this many entries (a load hung while draft-only and wall writes alternate every
 *  frame) a queued run also absorbs the draft edits between its writes: a refusal then
 *  takes those back too where the draft still holds them. Bounds the list and its cost. */
const MAX_TRACKED = 32;

function track(seq: number, before: string, after: string, mark: number) {
  const last = wallMirrors.at(-1);
  const queued = last != null && wallQueued != null && last.seq === wallQueued.seq;
  if (queued && (last.after === before || wallMirrors.length >= MAX_TRACKED)) {
    last.after = after;
    last.seq = seq;
  } else wallMirrors.push({ seq, before, after, mark });
}
let wallBusy = false;
/** The running drain, for `settleCommits` to wait on. */
let wallRun: Promise<void> | null = null;
/** The newest immediate draft push of a wall edit (its probe may be running). */
let draftApply: Promise<void> | null = null;

/** One `live.load` in flight, the newest edit next: a drag collapses into
 *  as many rebuilds as the engine can take, never a backlog. */
async function drainWall() {
  wallBusy = true;
  while (wallQueued != null) {
    let edit: WallEdit = wallQueued;
    wallQueued = null;
    try {
      await liveLoad(edit.text, edit.pins);
      wallLanded(edit);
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
        const newer = wallQueued as WallEdit | null; // set again during the await
        edit = newer ? { ...newer, pins: [...edit.pins, ...newer.pins] } : edit;
        wallQueued = null;
        await liveLoad(edit.text, edit.pins);
        wallLanded(edit);
      } catch (e2) {
        wallFailed(e2);
      }
    }
  }
  wallBusy = false;
}

/** Why the engine last refused a wall edit; cleared by `wallAnswer`. */
let refusedWhy: string | null = null;

/** Make a wall edit and wait until the engine has taken or refused it (its shader's probe
 *  included): null, or why not. The desk itself never waits; an agent has to know. */
export async function wallAnswer(edit: () => void): Promise<string | null> {
  refusedWhy = null;
  edit();
  while (wallBusy) await wallRun?.catch(() => {});
  return refusedWhy;
}

function wallLanded(edit: WallEdit) {
  wallMirrors = wallMirrors.filter((m) => m.seq > edit.seq);
}

/** A refused wall edit leaves both legs as they were: the wall is re-read, and the
 *  draft drops its copy of the edit, with any wall edit queued behind it (built on the
 *  refused scene, so it never goes out either). Only the places those edits changed
 *  are taken back, newest first, and only where the draft still holds their value:
 *  every draft-only edit made meanwhile (a cue, tap tempo, a mirrored master) stays.
 *  The undo history forgets them the same way. Each edit is diffed once (`scenePatch`),
 *  then every text it leaves costs one parse. */
function wallFailed(e: unknown) {
  wallQueued = null;
  refusedWhy = String(e).replace(/^needs_probe: /, '');
  const out = wallMirrors
    .map((m) => ({ mark: m.mark, patch: scenePatch(m.before, m.after) }))
    .filter((m): m is { mark: number; patch: Patch } => m.patch != null)
    .reverse(); // newest first
  wallMirrors = [];
  if (out.length) {
    const now = useStore.getState().sceneJson;
    const next = takeBackScene(now, out.map((m) => m.patch));
    if (next !== now && canonical(next) !== canonical(now)) commitSceneText(next);
    // In the undo history an edit leaves only the snapshots taken after it staged: the
    // entry newest then keeps its `before` (it predates the edit; the edit may have
    // merged into its `after`).
    const fix: SnapshotFix = (text, entry, side) =>
      takeBackScene(
        text,
        out.filter((m) => entry == null || entry > m.mark || (entry === m.mark && side === 'after')).map((m) => m.patch)
      );
    rollbackObserver?.scrub(Math.min(...out.map((m) => m.mark)), fix);
  }
  useStore.getState().toast(`Not on the wall: ${refusedWhy}`, 'warn');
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
