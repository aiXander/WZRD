// Single global store for engine-derived live state. Telemetry events feed
// in via `useEngineWire` (in App.tsx); routes read what they need with
// `useStore(s => s.fps)` etc.
//
// Sticky channels (hot_reload, audio_freshness, fps, connectivity) get
// their last value retained so a route mounting late sees the right pill
// color immediately. Noisy channels (preview, audio, drivers, log,
// frame_stats) are best-effort — we keep the latest value but don't fan
// history.

import { create } from 'zustand';
import type {
  AlignmentDoc,
  ChangeEntry,
  DeckPayload,
  LegName,
  LookEntry,
  PackInfo,
  PerfPayload,
  PerfSpike,
  ProbeReport,
  ProjectInfo,
} from '../api/ipc';

export type FpsPayload = {
  fps: number;
  frame_time_ms: number;
  /** false ⇒ projector window occluded; engine self-paces offscreen (~30 Hz) by design. */
  presenting?: boolean;
};
export type AudioFreshness = {
  state: 'fresh' | 'stale' | 'down';
  last_packet_ms: number;
};
export type HotReload = {
  target: string;
  ok: boolean;
  elapsed_ms: number;
  message: string | null;
  /** §5.6 — pre-flight probe verdict, when one ran for this reload. */
  probe?: ProbeReport | null;
  /** §5.10 correlation stamp: boot epoch, design rev, causing actor. */
  epoch?: number;
  rev?: number;
  actor?: string;
};
/** What the audio server broadcasts, learned from its OSC by the engine. */
export type AudioFeature = {
  addr: string;
  kind: 'level' | 'event';
  /** Values per message. */
  count: number;
};
export type FrameStats = {
  fps: number;
  frame_time_ms_p50: number;
  frame_time_ms_p95: number;
  frame_time_ms_p99: number;
  mask_slice_count: number;
  pipeline_count: number;
  pass_count: number;
  /** false ⇒ occluded, intentional offscreen self-pacing. */
  presenting?: boolean;
};
export type DriverRow = {
  layer_id: string;
  param_name: string;
  source: string;
  value: number;
  affects: number;
  /** §5.5 — a live param.set {layer,param} override is pinning this param. */
  overridden?: boolean;
};
export type Masters = {
  brightness: number;
  speed: number;
  saturation: number;
  audioListen: number;
};
/** §5.6 — the `masters` channel now carries both legs' values. */
export type MastersState = {
  live: Masters;
  design: Masters;
  /** §5.4 crossfade-time master (seconds) — engine-wide, not per leg. */
  crossfade: number;
  /** The clip-fade master, engine-wide too: seconds a layer's clip takes to change. */
  clipFade: number;
  /** How it changes: an index into `CLIP_FADE_MODES` (components/MastersPanel.tsx). */
  clipFadeMode: number;
};
/** `transport` channel — both legs' tempo + musical position (beats). */
export type TransportPayload = {
  live: { bpm: number; beats: number };
  design: { bpm: number; beats: number };
};
/** layer → param → value: a leg's §5.5 override table, incl. the reserved
 *  layer-mixer keys `@opacity` / `@mute` / `@solo` / `@wall`. */
export type OverrideTable = Record<string, Record<string, number>>;
/** `effect.describe` input descriptor. */
export type EffectInput = {
  name: string;
  type: 'float' | 'color' | string;
  default?: any;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  unit?: string | null;
  widget?: string | null;
  /** Inspector hints from the descriptor: a named dropdown, a heading above this
   *  dial, or only show it while another dial has one of these values. */
  ui?: {
    /** Indexed by value; `null` = a retired choice that keeps its number. */
    options?: (string | null)[];
    section?: string;
    show_when?: Record<string, number[]>;
    needs?: 'both_photos';
    /** Fader taper: value = min + span · position^curve (1 = linear, 2 ≈ slightly logarithmic). */
    curve?: number;
    /** `"map"`: the value is a conditioning-map catalog index (library/conditioning_maps.json);
     *  the inspector shows a picker of the open show's maps with thumbnails, not a fader
     *  (LayerParams.tsx::MapRow, data from state/conditioningMaps.ts). */
    picks?: 'map';
    /** On a colour: the dial that mixes it in; the picker dims while that dial sits at `off`. */
    blend?: { dial: string; off: number };
  } | null;
};
/** A layer of a piece playing on a feed, as the engine expands it: its effect's inputs
 *  come along, since a piece's inline shaders aren't in the catalog. */
export type FeedLayer = {
  id: string;
  select: any;
  effect: string;
  params: Record<string, any>;
  inputs: EffectInput[];
  stages: { id: string; effect: string; params: Record<string, any>; inputs: EffectInput[] }[];
};
export type FeedState = {
  playing: string | null;
  cued: string | null;
  /** The live leg has a reader drawing this feed. */
  reading: boolean;
  layers: FeedLayer[];
  overrides: OverrideTable;
};
/** The cost cue: an effect judged alone. Absent until it has been measured. */
export type CostBand = 'green' | 'yellow' | 'orange' | 'red';
/** One override table edited: a null value lets go of it, an empty row goes too. */
function patchedTable(table: OverrideTable, layer: string, param: string, value: number | null): OverrideTable {
  const next = { ...table };
  const row = { ...(next[layer] ?? {}) };
  if (value == null) delete row[param];
  else row[param] = value;
  if (Object.keys(row).length) next[layer] = row;
  else delete next[layer];
  return next;
}
/** `memory`: the effect keeps state between frames (a picture, `fn update`, or slots, `fn tick`), so its
 *  layer gets a Clear; absent = false (older engines). */
export type Catalog = Record<
  string,
  { kind: string; brief?: string; description?: string; inputs: EffectInput[]; costBand?: CostBand; costMs?: number; memory?: boolean }
>;
export type Toast = {
  id: number;
  text: string;
  tone: 'info' | 'warn' | 'bad' | 'ok';
  /** A button in the toast (e.g. Undo after a delete); clicking it runs + drops the toast. */
  action?: { label: string; run: () => void };
};
export type Route = 'studio' | 'design' | 'align' | 'live' | 'debug';

export type LogLine = {
  level: string;
  target: string;
  message: string;
  ts_ms: number;
};
export type Connectivity = {
  osc: { status: string; detail: string | null };
  file_watcher: { status: string; detail: string | null };
  ws: { status: string; detail: string | null };
};

export interface Store {
  // engine lifecycle
  engineRunning: boolean;
  setEngineRunning: (v: boolean) => void;
  /** Why the engine is down (boot error / last panic), if it is. */
  engineError: string | null;
  setEngineError: (e: string | null) => void;

  // A1 — the open project. Switching re-roots the engine; `resetProject`
  // drops everything that belonged to the previous engine before hydrate.
  project: ProjectInfo | null;
  setProject: (p: ProjectInfo | null) => void;
  resetProject: () => void;

  // pack
  pack: PackInfo | null;
  setPack: (p: PackInfo | null) => void;

  // scene text (Monaco source of truth)
  sceneJson: string;
  setSceneJson: (s: string) => void;
  sceneDirty: boolean;
  setSceneDirty: (d: boolean) => void;

  // active monaco tab
  activeTab: { kind: 'scene' } | { kind: 'effect'; name: string };
  setActiveTab: (t: Store['activeTab']) => void;

  // effects file list
  effects: string[];
  setEffects: (e: string[]) => void;

  // route. Studio (make + label content), Design and Live are the tab bar; Align (done once at load-in)
  // and Debug live one click down in the TopBar's ⚙ menu.
  route: Route;
  setRoute: (r: Route) => void;

  // Live leg's scene text — compared against the design scene to light TAKE
  // when design holds something the crowd hasn't seen.
  liveSceneJson: string;
  setLiveSceneJson: (s: string) => void;

  transport: TransportPayload | null;
  setTransport: (t: TransportPayload) => void;

  // Per-leg override tables — an optimistic mirror of `param.list` (knob
  // pins + the layer mixer). Writes land here first, the engine follows.
  overrides: Record<LegName, OverrideTable>;
  setOverrides: (leg: LegName, t: OverrideTable) => void;
  /** The `feeds` channel: what plays on each feed, with the playing piece's layers. */
  feeds: Record<string, FeedState>;
  setFeeds: (feeds: Record<string, FeedState>) => void;
  patchFeedOverride: (feed: string, layer: string, param: string, value: number | null) => void;
  patchOverride: (leg: LegName, layer: string, param: string, value: number | null) => void;

  catalog: Catalog;
  setCatalog: (c: Catalog) => void;

  looks: LookEntry[];
  setLooks: (l: LookEntry[]) => void;
  /** Look last recalled into design (cued) / taken live. */
  cuedLook: string | null;
  liveLook: string | null;
  setCuedLook: (n: string | null) => void;
  setLiveLook: (n: string | null) => void;

  toasts: Toast[];
  toast: (text: string, tone?: Toast['tone'], opts?: { action?: Toast['action']; ms?: number }) => void;
  dropToast: (id: number) => void;

  showHelp: boolean;
  setShowHelp: (v: boolean) => void;

  // telemetry — sticky/best-effort latest
  fps: FpsPayload | null;
  setFps: (v: FpsPayload) => void;

  audioFresh: AudioFreshness | null;
  setAudioFresh: (v: AudioFreshness) => void;

  hotReload: HotReload | null;
  setHotReload: (v: HotReload) => void;

  audioFeatures: AudioFeature[];
  setAudioFeatures: (v: AudioFeature[]) => void;

  frameStats: FrameStats | null;
  setFrameStats: (v: FrameStats) => void;

  // Perf-monitor PM1 — `perf` (2 Hz aggregate) + sticky `perf_spike`.
  perf: PerfPayload | null;
  setPerf: (v: PerfPayload) => void;
  perfSpike: PerfSpike | null;
  setPerfSpike: (v: PerfSpike | null) => void;

  drivers: DriverRow[];
  setDrivers: (v: DriverRow[]) => void;

  connectivity: Connectivity | null;
  setConnectivity: (v: Connectivity) => void;

  // §5.4/§5.6 masters — sticky, both legs; engine emits on startup, every
  // master.set, and promote/pull control-state copies.
  masters: MastersState | null;
  setMasters: (v: MastersState) => void;

  // §5.6 two-deck state — sticky `deck` channel (promote phase, mix,
  // preview source). Null until the engine's first emission arrives.
  deck: DeckPayload | null;
  setDeck: (v: DeckPayload) => void;

  // §5.14 alignment document — sticky `alignment` channel. The engine is the
  // only writer of alignment.json; this is a mirror plus the optimistic local
  // edits an in-flight drag has already applied (see state/alignment.ts).
  alignment: AlignmentDoc | null;
  setAlignment: (v: AlignmentDoc | null) => void;
  /** Last rejected `alignment.set`, shown inline on the Align tab. */
  alignmentError: string | null;
  setAlignmentError: (e: string | null) => void;
  /** Which handle the canvas has selected — `null` | 'c0'..'c3' | a point id. */
  selectedHandle: string | null;
  setSelectedHandle: (h: string | null) => void;

  preview: { width: number; height: number; data_b64: string } | null;
  setPreview: (v: Store['preview']) => void;

  log: LogLine[];
  appendLog: (line: LogLine) => void;

  hotReloadHistory: HotReload[];
  appendHotReload: (h: HotReload) => void;

  // selected layer (Phase 4.2 inspector)
  selectedLayerId: string | null;
  setSelectedLayerId: (id: string | null) => void;

  // layer the pointer is currently over in the inspector. Transient, and
  // the mirror of the canvas's own hover: the surface highlights whichever
  // regions this layer's selector resolves to, so "which region am I
  // editing?" is answered by looking, not by reading an id.
  hoveredLayerId: string | null;
  setHoveredLayerId: (id: string | null) => void;

  // selected region of the surface map — distinct from the selected layer: a
  // region is a mask in the pack; a layer is a scene entry whose selector
  // may resolve to several regions.
  selectedRegionId: string | null;
  setSelectedRegionId: (id: string | null) => void;
  // Prepare's Groups section: the selected group row (⇧-click then edits its
  // members) and, with no group selected, the regions ⇧-clicked into a set.
  selectedGroupId: string | null;
  setSelectedGroupId: (id: string | null) => void;
  regionSet: string[];
  setRegionSet: (ids: string[]) => void;
  // A group on the wall changed members: only a TAKE shows it, and the scene JSON
  // doesn't differ, so this arms TAKE.
  groupsPending: boolean;
  setGroupsPending: (pending: boolean) => void;

  // §5.10 reverse-sync: the last agent-authored change re-pulled into this
  // store. Non-null means the store scene came from the agent and is not
  // yet adopted into scene.json (the "Adopt" button in the top bar).
  agentEdit: ChangeEntry | null;
  setAgentEdit: (e: ChangeEntry | null) => void;
}

const LOG_CAP = 2000;
let toastSeq = 0;

function initialRoute(): Route {
  try {
    const r = localStorage.getItem('wzrd.route');
    // Never reopen on Align: it's a load-in step, and its arrow keys nudge
    // the projector warp — not where a launch mid-gig should land.
    if (r === 'studio' || r === 'design' || r === 'live' || r === 'debug') return r;
    // The rooms' names before they were named after their leg (2026-11).
    if (r === 'prepare') return 'design';
    if (r === 'perform') return 'live';
  } catch {
    /* ignore */
  }
  return 'live';
}
const HOT_CAP = 200;

/** Project-scoped state, as it is before the first hydrate. Telemetry pills
 *  (fps, audio, connectivity), route, log and toasts survive a re-root. */
const PROJECT_INITIAL = {
  pack: null,
  sceneJson: '',
  sceneDirty: false,
  activeTab: { kind: 'scene' } as const,
  effects: [],
  liveSceneJson: '',
  transport: null,
  overrides: { live: {}, design: {} },
  feeds: {},
  catalog: {},
  looks: [],
  cuedLook: null,
  liveLook: null,
  hotReload: null,
  hotReloadHistory: [],
  drivers: [],
  masters: null,
  deck: null,
  perf: null,
  perfSpike: null,
  alignment: null,
  alignmentError: null,
  selectedHandle: null,
  preview: null,
  selectedLayerId: null,
  hoveredLayerId: null,
  selectedRegionId: null,
  selectedGroupId: null,
  regionSet: [],
  groupsPending: false,
  agentEdit: null,
} satisfies Partial<Store>;

export const useStore = create<Store>((set) => ({
  engineRunning: false,
  setEngineRunning: (v) => set({ engineRunning: v }),
  engineError: null,
  setEngineError: (e) => set({ engineError: e }),

  project: null,
  setProject: (p) => set({ project: p }),
  resetProject: () => set({ ...PROJECT_INITIAL }),

  pack: null,
  setPack: (p) => set({ pack: p }),

  sceneJson: '',
  setSceneJson: (s) => set({ sceneJson: s }),
  sceneDirty: false,
  setSceneDirty: (d) => set({ sceneDirty: d }),

  activeTab: { kind: 'scene' },
  setActiveTab: (t) => set({ activeTab: t }),

  effects: [],
  setEffects: (e) => set({ effects: e }),

  route: initialRoute(),
  setRoute: (r) => {
    try {
      localStorage.setItem('wzrd.route', r);
    } catch {
      /* private mode — fine */
    }
    set({ route: r });
  },

  liveSceneJson: '',
  setLiveSceneJson: (s) => set({ liveSceneJson: s }),

  transport: null,
  setTransport: (t) => set({ transport: t }),

  overrides: { live: {}, design: {} },
  setOverrides: (leg, t) => set((s) => ({ overrides: { ...s.overrides, [leg]: t } })),
  patchOverride: (leg, layer, param, value) =>
    set((s) => ({ overrides: { ...s.overrides, [leg]: patchedTable(s.overrides[leg], layer, param, value) } })),

  feeds: {},
  setFeeds: (feeds) => set({ feeds }),
  patchFeedOverride: (feed, layer, param, value) =>
    set((s) => {
      const f = s.feeds[feed];
      if (!f) return {};
      return { feeds: { ...s.feeds, [feed]: { ...f, overrides: patchedTable(f.overrides, layer, param, value) } } };
    }),

  catalog: {},
  setCatalog: (c) => set({ catalog: c }),

  looks: [],
  setLooks: (l) => set({ looks: l }),
  cuedLook: null,
  liveLook: null,
  setCuedLook: (n) => set({ cuedLook: n }),
  setLiveLook: (n) => set({ liveLook: n }),

  toasts: [],
  toast: (text, tone = 'info', opts) => {
    const id = ++toastSeq;
    set((s) => ({ toasts: [...s.toasts.slice(-3), { id, text, tone, action: opts?.action }] }));
    const ms = opts?.ms ?? (opts?.action ? 10000 : tone === 'bad' ? 6000 : 3200);
    window.setTimeout(() => useStore.getState().dropToast(id), ms);
  },
  dropToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),

  showHelp: false,
  setShowHelp: (v) => set({ showHelp: v }),

  fps: null,
  setFps: (v) => set({ fps: v }),

  audioFresh: null,
  setAudioFresh: (v) => set({ audioFresh: v }),

  hotReload: null,
  setHotReload: (v) => set({ hotReload: v }),

  audioFeatures: [],
  setAudioFeatures: (v) => set({ audioFeatures: v }),

  frameStats: null,
  setFrameStats: (v) => set({ frameStats: v }),

  perf: null,
  setPerf: (v) => set({ perf: v }),
  perfSpike: null,
  setPerfSpike: (v) => set({ perfSpike: v }),

  drivers: [],
  setDrivers: (v) => set({ drivers: v }),

  connectivity: null,
  setConnectivity: (v) => set({ connectivity: v }),

  masters: null,
  setMasters: (v) => set({ masters: v }),

  deck: null,
  setDeck: (v) => set({ deck: v }),

  alignment: null,
  setAlignment: (v) => set({ alignment: v }),
  alignmentError: null,
  setAlignmentError: (e) => set({ alignmentError: e }),
  selectedHandle: null,
  setSelectedHandle: (h) => set({ selectedHandle: h }),

  preview: null,
  setPreview: (v) => set({ preview: v }),

  log: [],
  appendLog: (line) =>
    set((s) => {
      const next = [...s.log, line];
      if (next.length > LOG_CAP) next.splice(0, next.length - LOG_CAP);
      return { log: next };
    }),

  hotReloadHistory: [],
  appendHotReload: (h) =>
    set((s) => {
      const next = [h, ...s.hotReloadHistory];
      if (next.length > HOT_CAP) next.length = HOT_CAP;
      return { hotReloadHistory: next };
    }),

  selectedLayerId: null,
  setSelectedLayerId: (id) => set({ selectedLayerId: id }),

  hoveredLayerId: null,
  setHoveredLayerId: (id) => set({ hoveredLayerId: id }),

  selectedRegionId: null,
  setSelectedRegionId: (id) => set({ selectedRegionId: id }),
  selectedGroupId: null,
  setSelectedGroupId: (id) => set({ selectedGroupId: id }),
  regionSet: [],
  setRegionSet: (ids) => set({ regionSet: ids }),
  groupsPending: false,
  setGroupsPending: (pending) => set({ groupsPending: pending }),

  agentEdit: null,
  setAgentEdit: (e) => set({ agentEdit: e }),
}));

/** The room decides what your controls touch: Live = the wall, everywhere else
 *  = the draft. Non-reactive twin: `actions.ts::controlLeg`. */
export const useControlLeg = (): 'design' | 'live' => useStore((s) => (s.route === 'live' ? 'live' : 'design'));
