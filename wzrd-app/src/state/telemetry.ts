// Engine telemetry → the store. The shell flushes a batch at most every ~33 ms
// (`api/ipc.ts::onTelemetry`); a batch is ONE store write, so every mounted
// selector runs once per batch instead of once per frame (a batch carries
// `transport`, `drivers`, `fps`, log lines… together).
//
// Side effects that read the store (a TAKE landing, the reverse-sync of
// `changes`, alignment's merge with an in-flight drag) run after the write.

import { listEffects, packInfo, sceneGetState, type AlignmentDoc, type ChangeEntry, type DeckPayload, type TelemetryFrame } from '../api/ipc';
import { crumb } from '../api/breadcrumbs';
import { hydrateOverrides, mergeMastersEcho } from './actions';
import { ingestAlignment } from './alignment';
import { loadCatalog } from './effectLibrary';
import { recordSceneChange } from './history';
import { changedLayerIds } from './scene';
import { refreshLiveScene } from './sceneCommit';
import { LOG_CAP, HOT_CAP, useStore, type HotReload, type LogLine, type Store } from './store';

/** What one batch collects before its single store write. */
type Batch = {
  patch: Partial<Store>;
  logs: LogLine[];
  reloads: HotReload[];
  changes: ChangeEntry[];
  alignment: AlignmentDoc | null;
  tookLanded: boolean;
};

/** A batch whose store write takes this long is a breadcrumb for the stall recorder. */
const SLOW_BATCH_MS = 8;

/** The deck's promote phase as of the last frame: a fall back to idle = a TAKE landed. */
let lastPromote = 'idle';

/** A channel whose payload lands as-is on one store key. */
const plain =
  (key: keyof Store) =>
  (b: Batch, payload: unknown) => {
    (b.patch as Record<string, unknown>)[key] = payload;
  };

/** Channel → what its frame does to the batch. Unknown channels are ignored. */
const CHANNELS: Record<string, (b: Batch, payload: any) => void> = {
  fps: plain('fps'),
  audio_freshness: plain('audioFresh'),
  transport: plain('transport'),
  frame_stats: plain('frameStats'),
  perf: plain('perf'),
  perf_spike: plain('perfSpike'),
  connectivity: plain('connectivity'),
  masters: (b, p) => (b.patch.masters = mergeMastersEcho(p)),
  feeds: plain('feeds'),
  bakes: (b, p) => (b.patch.bakes = { live: p?.live ?? [], design: p?.design ?? [] }),
  preview: plain('preview'),
  audio_features: (b, p) => (b.patch.audioFeatures = p?.features ?? []),
  drivers: (b, p) => (b.patch.drivers = p?.drivers ?? []),
  hot_reload: (b, p: HotReload) => {
    b.patch.hotReload = p;
    b.reloads.push(p);
  },
  log: (b, p: LogLine) => b.logs.push(p),
  deck: (b, d: DeckPayload) => {
    b.patch.deck = d;
    if (lastPromote !== 'idle' && d.promote === 'idle') b.tookLanded = true;
    lastPromote = d.promote;
  },
  alignment: (b, p: AlignmentDoc) => (b.alignment = p),
  changes: (b, p: ChangeEntry) => b.changes.push(p),
};

export function ingestTelemetry(frames: TelemetryFrame[]) {
  const started = performance.now();
  const b: Batch = { patch: {}, logs: [], reloads: [], changes: [], alignment: null, tookLanded: false };
  for (const { channel, payload } of frames) CHANNELS[channel]?.(b, payload);
  appendHistories(b);
  if (Object.keys(b.patch).length) useStore.setState(b.patch);
  // Stall recorder: a store write whose selectors ran long (the renders it queues come after).
  const took = performance.now() - started;
  if (took >= SLOW_BATCH_MS) crumb(`telemetry [${frames.map((f) => f.channel).join(',')}] ${Math.round(took)} ms`, started);

  // A take just landed: live now holds design's scene + controls.
  if (b.tookLanded) {
    void refreshLiveScene();
    hydrateOverrides('live');
  }
  // The engine is the authority; `ingestAlignment` keeps facets with an unacknowledged local drag.
  if (b.alignment) ingestAlignment(b.alignment);
  for (const entry of b.changes) resyncChange(entry);
  // §2.14: the engine survived a GPU error (it emits these at most every 2 s).
  for (const r of b.reloads) {
    if (r.target === 'gpu' && !r.ok) useStore.getState().toast(r.message ?? 'GPU error — the engine kept running', 'warn');
  }
}

/** The log (oldest first) and reload history (newest first), each capped, copied once per batch. */
function appendHistories(b: Batch) {
  const s = useStore.getState();
  if (b.logs.length) b.patch.log = [...s.log, ...b.logs].slice(-LOG_CAP);
  if (b.reloads.length) b.patch.hotReloadHistory = [...b.reloads.reverse(), ...s.hotReloadHistory].slice(0, HOT_CAP);
}

/** §5.10 reverse-sync: re-pull the facet any non-UI writer touched. Store only:
 *  persisting an agent-authored scene is the operator's explicit "Adopt". */
function resyncChange(entry: ChangeEntry) {
  if (entry.actor === 'ui') return;
  if (entry.facet === 'regions') {
    packInfo()
      .then((p) => useStore.getState().setPack(p))
      .catch((e) => console.warn('changes re-sync pack_info:', e));
  } else {
    // An agent's edit is an undo step of its own (history.ts).
    sceneGetState()
      .then((r) => {
        const now = useStore.getState();
        recordSceneChange(now.sceneJson, r.json, entry.actor === 'agent' ? 'agent' : 'disk');
        if (entry.actor === 'agent') {
          const touched = changedLayerIds(now.sceneJson, r.json).filter((id) => !now.agentCues.includes(id));
          if (touched.length) now.setAgentCues([...now.agentCues, ...touched]);
        }
        now.setSceneJson(r.json);
      })
      .catch((e) => console.warn('changes re-sync scene:', e));
    if (entry.facet === 'effects') {
      listEffects()
        .then((eff) => useStore.getState().setEffects(eff))
        .catch((e) => console.warn('changes re-sync effects:', e));
      loadCatalog();
    }
  }
  if (entry.actor === 'agent') useStore.getState().setAgentEdit(entry);
}
