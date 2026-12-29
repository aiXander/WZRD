// Application root.
//   - Wires the engine (telemetry → store; status → store).
//   - Hydrates pack, both legs' scenes, override tables, effect catalog and
//     on first mount, and from scratch whenever the engine comes back
//     (crash restart, project switch — A1 re-roots the engine in-process).
//   - Renders the top bar + the active room, the keyboard map, toasts.
//
// Nothing modal mid-set: errors surface inline or as a toast.

import { useEffect } from 'react';
import { legOf, useStore } from './state/store';
import { loadCatalog } from './state/effectLibrary';
import {
  engineStatus,
  lastPayload,
  listEffects,
  masterSet,
  transportSet,
  onEngineCrash,
  onEngineStatus,
  onProject,
  onTelemetry,
  packInfo,
  projectCurrent,
  readSceneFile,
  sceneGetState,
} from './api/ipc';
import { setHistoryBaseline } from './state/history';
import { hydrateOverrides, resetActionState, syncPreviewSource } from './state/actions';
import { dropPendingCommits, refreshLiveScene } from './state/sceneCommit';
import { ingestTelemetry } from './state/telemetry';
import { useClipSound, useDecksLoader, usePlayedSignals } from './state/decks';
import { useRowAutopilot } from './state/rowAutopilot';
import { useHubWire } from './state/hub';
import { useAgentDesk } from './state/agentDesk';
import { ensureMasks } from './state/masks';
import { loadLayout } from './ui/layoutStore';
import { useShortcuts } from './state/shortcuts';
import { initMidi } from './state/midi';
import { MidiConfigHost } from './components/MidiConfig';
import { MidiSetup } from './components/MidiSetup';
import { HelpOverlay, Toasts, TopBar } from './components/TopBar';
import { AppContextMenu } from './ui/AppContextMenu';
import { ConfirmDialog } from './ui/ConfirmDialog';
import { MissingInputsModal } from './components/WallBound';
import { EngineDownBanner } from './components/ProjectMenu';
import { SetupHost } from './components/setup/SetupWizard';
import { Studio } from './routes/Studio';
import { Show } from './routes/Show';
import { Align } from './routes/Align';
import { DebugRoute } from './routes/Debug';

/** Sticky channels a fresh webview reads back at hydrate (`last_payload`): a subset
 *  of render-core/src/telemetry.rs `is_sticky`. */
const STICKY_AT_BOOT = ['masters', 'deck', 'feeds', 'bakes', 'perf_spike', 'alignment'];

/** Run `hydrate` now, or once more after the in-flight one — a re-root
 *  fires both the status edge and `engine:project`. */
let hydrating: Promise<void> | null = null;
let hydrateAgain = false;
function rehydrate() {
  if (hydrating) {
    hydrateAgain = true;
    return;
  }
  hydrating = hydrate().finally(() => {
    hydrating = null;
    if (hydrateAgain) {
      hydrateAgain = false;
      rehydrate();
    }
  });
}

async function hydrate() {
  // Everything below belongs to one engine instance: start from scratch so
  // nothing of a previous project (or a crashed engine) leaks in.
  dropPendingCommits();
  resetActionState();
  useStore.getState().resetProject();
  const st = useStore.getState();
  try {
    const p = await projectCurrent();
    st.setProject(p);
    // Panel layout is per project (ui_layout.json); no-op for the same one.
    loadLayout(p.scene_path);
  } catch (e) {
    console.warn('project_current:', e);
  }
  try {
    const s = await engineStatus();
    st.setEngineRunning(s.running);
    st.setEngineError(s.running ? null : s.last_error);
    if (!s.running) return;
  } catch (e) {
    console.warn('engine_status:', e);
  }
  try {
    st.setPack(await packInfo());
  } catch (e) {
    console.warn('pack_info:', e);
  }
  // Design truth is the engine's design leg (it may hold a restored draft
  // that differs from scene.json); fall back to the file.
  try {
    const d = await sceneGetState('design');
    st.setSceneJson(d.json);
    setHistoryBaseline(d.json);
  } catch {
    try {
      const text = await readSceneFile();
      st.setSceneJson(text);
      setHistoryBaseline(text);
    } catch (e) {
      console.warn('read_scene_file:', e);
    }
  }
  refreshLiveScene();
  try {
    st.setEffects(await listEffects());
  } catch (e) {
    console.warn('list_effects:', e);
  }
  loadCatalog();
  await replaySticky();
  hydrateOverrides('design');
  hydrateOverrides('live');
  lockLegs();
}

/** Sticky channels emitted before the webview mounted, replayed as one batch. */
async function replaySticky() {
  const frames = await Promise.all(
    STICKY_AT_BOOT.map((channel) =>
      lastPayload<unknown>(channel)
        .then((payload) => (payload ? [{ channel, payload }] : []))
        .catch((e) => {
          console.warn(`last_payload(${channel}):`, e);
          return [];
        })
    )
  );
  ingestTelemetry(frames.flat());
}

/** Masters are the room, not a leg (actions.setMaster writes both). Older
 *  sessions may have left the legs apart: copy live's masters onto design
 *  and snap design's clock to live's, so they tick in lockstep from here
 *  and a TAKE never jumps the wall's speed, brightness or bar grid. */
function lockLegs() {
  const st = useStore.getState();
  const m = st.masters;
  if (!st.deck?.two_leg || !m) return;
  (Object.keys(m.live) as (keyof typeof m.live)[]).forEach((k) => {
    if (m.design[k] !== m.live[k]) masterSet(k, m.live[k], 'design').catch(() => {});
  });
  st.setMasters({ ...m, design: { ...m.live } });
  transportSet({ sync: true }).catch((e) => console.warn('transport sync', e));
}

export default function App() {
  const route = useStore((s) => s.route);
  const leg = useStore(legOf);
  const previewSource = useStore((s) => s.deck?.preview_source);
  const pack = useStore((s) => s.pack);
  useShortcuts();
  useDecksLoader();
  usePlayedSignals();
  useRowAutopilot();
  useClipSound();
  useHubWire();
  useAgentDesk();

  // The accent (index.css `--deck`) follows where your hands are: the wall's red
  // when aimed at it and in Align (warp + test patterns land on it), else the cue's cyan.
  useEffect(() => {
    document.documentElement.dataset.deck = leg === 'live' || route === 'align' ? 'live' : 'design';
  }, [route, leg]);

  // The aim decides the leg the drivers / frame stats channels report. Other rooms
  // leave it where it was, so Debug reports the leg you came from.
  useEffect(() => {
    if (route === 'show' && previewSource && previewSource !== leg) void syncPreviewSource(leg);
  }, [route, leg, previewSource]);

  useEffect(() => {
    ensureMasks(pack);
  }, [pack]);

  useEffect(() => {
    void initMidi();
  }, []);

  useEffect(() => {
    let unlistenT: (() => void) | undefined;
    let unlistenS: (() => void) | undefined;
    let unlistenP: (() => void) | undefined;
    let unlistenC: (() => void) | undefined;
    (async () => {
      rehydrate();
      unlistenT = await onTelemetry(ingestTelemetry);
      unlistenS = await onEngineStatus((s: { running: boolean; last_error?: string | null }) => {
        const st = useStore.getState();
        const was = st.engineRunning;
        st.setEngineRunning(!!s.running);
        if (!s.running && s.last_error) st.setEngineError(s.last_error);
        if (s.running && !was) rehydrate();
      });
      // Tauri seat: every open/restart, including a failed one that kept
      // (or re-opened) the previous project.
      unlistenP = await onProject(() => rehydrate());
      // The shell restarts a crashed engine by itself; say so loudly.
      unlistenC = await onEngineCrash((c) => useStore.getState().toast(c.message, 'bad', { ms: 10000 }));
    })();
    return () => {
      unlistenT?.();
      unlistenS?.();
      unlistenP?.();
      unlistenC?.();
    };
  }, []);

  return (
    <div className="flex flex-col h-full">
      <TopBar />
      <EngineDownBanner />
      <main className="flex-1 min-h-0 overflow-hidden">
        {route === 'studio' && <Studio />}
        {route === 'show' && <Show />}
        {route === 'align' && <Align />}
        {route === 'debug' && <DebugRoute />}
      </main>
      <HelpOverlay />
      <SetupHost />
      <Toasts />
      <AppContextMenu />
      <ConfirmDialog />
      <MissingInputsModal />
      <MidiConfigHost />
      <MidiSetup />
    </div>
  );
}
