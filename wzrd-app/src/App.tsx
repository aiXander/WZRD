// Application root.
//   - Wires the engine (telemetry → store; status → store).
//   - Hydrates pack, both legs' scenes, override tables, effect catalog and
//     looks on first mount, and from scratch whenever the engine comes back
//     (crash restart, project switch — A1 re-roots the engine in-process).
//   - Renders the top bar + the active room, the keyboard map, toasts.
//
// Nothing modal mid-set: errors surface inline or as a toast.

import { useEffect } from 'react';
import { useStore } from './state/store';
import { loadCatalog } from './state/effectLibrary';
import {
  engineStatus,
  lastPayload,
  listEffects,
  masterSet,
  transportSet,
  onEngineStatus,
  onProject,
  onTelemetry,
  packInfo,
  projectCurrent,
  readSceneFile,
  sceneGetState,
} from './api/ipc';
import { setHistoryBaseline } from './state/history';
import { hydrateOverrides, loadLooks, resetActionState, syncPreviewSource } from './state/actions';
import { dropPendingCommits, refreshLiveScene } from './state/sceneCommit';
import { ingestTelemetry } from './state/telemetry';
import { useAutopilot } from './state/autopilot';
import { useDecksLoader, usePlayedSignals } from './state/decks';
import { useHubWire } from './state/hub';
import { ensureMasks } from './state/masks';
import { loadLayout } from './ui/layoutStore';
import { useShortcuts } from './state/shortcuts';
import { useAutopilotDriver } from './state/autopilot';
import { HelpOverlay, Toasts, TopBar } from './components/TopBar';
import { AppContextMenu } from './ui/AppContextMenu';
import { EngineDownBanner } from './components/ProjectMenu';
import { SetupHost } from './components/setup/SetupWizard';
import { Studio } from './routes/Studio';
import { Show } from './routes/Show';
import { Align } from './routes/Align';
import { DebugRoute } from './routes/Debug';

/** Sticky channels a fresh webview reads back at hydrate (`last_payload`). */
const STICKY_AT_BOOT = ['masters', 'deck', 'feeds', 'perf_spike', 'alignment'];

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
  const prev = useStore.getState().project;
  useStore.getState().resetProject();
  const st = useStore.getState();
  try {
    const p = await projectCurrent();
    st.setProject(p);
    // Panel layout is per project (ui_layout.json); no-op for the same one.
    loadLayout(p.scene_path);
    if (prev && prev.scene_path !== p.scene_path) useAutopilot.getState().setOn(false);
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
  loadLooks();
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
  const previewSource = useStore((s) => s.deck?.preview_source);
  const pack = useStore((s) => s.pack);
  useShortcuts();
  useAutopilotDriver();
  useDecksLoader();
  usePlayedSignals();
  useHubWire();

  // The whole room re-tints with what it touches (index.css `--deck`): the wall
  // in Live and Align (warp + test patterns land on it), else the draft's cyan.
  useEffect(() => {
    document.documentElement.dataset.deck = route === 'live' || route === 'align' ? 'live' : 'design';
  }, [route]);

  // The room decides the leg. Other rooms leave it where it was (nothing there
  // shows it, so it costs nothing), which lets Debug's drivers and frame stats
  // report the leg of the show room you came from.
  useEffect(() => {
    if ((route === 'design' || route === 'live') && previewSource && previewSource !== route) void syncPreviewSource(route);
  }, [route, previewSource]);

  // Auto-pilot loads each look into the draft: it would overwrite your edits.
  useEffect(() => {
    if (route !== 'design' || !useAutopilot.getState().on) return;
    useAutopilot.getState().setOn(false);
    useStore.getState().toast('Auto-pilot paused: it would overwrite this draft. The wall holds its look; resume it in Live.', 'info');
  }, [route]);

  useEffect(() => {
    ensureMasks(pack);
  }, [pack]);

  useEffect(() => {
    let unlistenT: (() => void) | undefined;
    let unlistenS: (() => void) | undefined;
    let unlistenP: (() => void) | undefined;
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
    })();
    return () => {
      unlistenT?.();
      unlistenS?.();
      unlistenP?.();
    };
  }, []);

  return (
    <div className="flex flex-col h-full">
      <TopBar />
      <EngineDownBanner />
      <main className="flex-1 min-h-0 overflow-hidden">
        {route === 'studio' && <Studio />}
        {(route === 'design' || route === 'live') && <Show room={route} />}
        {route === 'align' && <Align />}
        {route === 'debug' && <DebugRoute />}
      </main>
      <HelpOverlay />
      <SetupHost />
      <Toasts />
      <AppContextMenu />
    </div>
  );
}
