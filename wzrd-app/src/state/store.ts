// Single global store for engine-derived live state. Telemetry batches feed
// in through `state/telemetry.ts` (one write per batch); routes read what they
// need with `useStore(s => s.fps)` etc. — select primitives from high-rate
// slices (`transport`, `drivers`, `preview`), or every batch re-renders.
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
/** One layer whose bake (an effect's one-time `fn prepare` setup) the engine refused:
 *  priced at `ms` of GPU over the layer's area, past `limit_ms` (`bakes` channel).
 *  `layer` is the engine id, a layer's or one of its stages'. `dark`: nothing draws;
 *  else the layer keeps the bake it showed before the edit. */
export type BakeRefusal = { layer: string; effect: string; ms: number; limit_ms: number; dark: boolean; why: string };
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
/** Mirror of render-core/src/drivers.rs `MastersSnapshot` (the `masters` channel) — keep in step. */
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
  /** The clip-fade master, engine-wide (not per leg): seconds a layer's clip takes to
   *  change, and how long a TAKE fades the wall to the draft. */
  clipFade: number;
  /** How it changes: an index into `CLIP_FADE_MODES` (components/MastersPanel.tsx). */
  clipFadeMode: number;
  /** The Wall correction master, 0..1, engine-wide: the projector divides its light
   *  by the wall's colours. Persisted per show. Absent from an older engine. */
  wallCorrection?: number;
  /** The Sound master, 0..1, engine-wide (0 = off): the marked decks' clips play their own
   *  sound. `clipSpeaker` is where; `clipSpeakerOpen` false = it is being waited for. */
  clipSound?: number;
  clipSpeaker?: string | null;
  clipSpeakerOpen?: boolean;
};
/** `transport` channel — both legs' tempo, musical position (beats) and clock
 *  seconds (`sec`, what `clock.phase` runs on; absent from an older engine). */
type LegClock = { bpm: number; beats: number; sec?: number };
export type TransportPayload = { live: LegClock; design: LegClock };
/** layer → param → value: a leg's §5.5 override table, incl. the reserved
 *  layer-mixer keys `@opacity` / `@mute` / `@solo`. */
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
export type Route = 'studio' | 'show' | 'align' | 'debug';
/** Which leg the operator's hands are on in the Show room (show-room D3): the wall
 *  after a FIRE click, the draft after a CUE. */
export type Aim = 'wall' | 'cue';

export type LogLine = {
  level: string;
  target: string;
  message: string;
  ts_ms: number;
};
/** Mirror of render-core/src/telemetry.rs `Connectivity`, cells the app reads only
 *  (the engine also sends `osc`; the Debug room shows audio freshness instead). */
export type Connectivity = {
  file_watcher: { status: string; detail: string | null };
  ws: { status: string; detail: string | null };
  /** The LED link (`state/ledOut.ts`): status `off` | `ok` | `warn` | `down`. */
  led?: { status: string; detail: string | null };
};

export interface Store {
  // engine lifecycle
  /** null until the shell first says (App.tsx `rehydrate`): the Engine lamp shows only when false. */
  engineRunning: boolean | null;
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

  // route. Studio (make + label content) and Show are the tab bar; Align (done once at load-in)
  // and Debug live one click down in the TopBar's ⚙ menu.
  route: Route;
  setRoute: (r: Route) => void;

  /** The aim's leg (show-room D3): what the side panel, the dials, the mixer keys and
   *  the stage act on. The aim's layer is `selectedLayerId`; its tile is the deck cursor
   *  (`decks.ts`). Survives a re-root: it is where the hands are, not show content. */
  aim: Aim;
  setAim: (a: Aim) => void;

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
  /** The `bakes` channel: each leg's layers whose bake was refused (too heavy). */
  bakes: Record<LegName, BakeRefusal[]>;
  patchFeedOverride: (feed: string, layer: string, param: string, value: number | null) => void;
  patchOverride: (leg: LegName, layer: string, param: string, value: number | null) => void;

  catalog: Catalog;
  setCatalog: (c: Catalog) => void;

  toasts: Toast[];
  toast: (text: string, tone?: Toast['tone'], opts?: { action?: Toast['action']; ms?: number }) => void;
  dropToast: (id: number) => void;

  showHelp: boolean;
  setShowHelp: (v: boolean) => void;

  // telemetry — sticky/best-effort latest. Written by `state/telemetry.ts` (one
  // store write per batch); `hotReload` also has a setter, for `sceneCommit.ts`'s
  // failed-commit report.
  fps: FpsPayload | null;

  audioFresh: AudioFreshness | null;

  hotReload: HotReload | null;
  setHotReload: (v: HotReload) => void;

  audioFeatures: AudioFeature[];

  frameStats: FrameStats | null;

  // Perf-monitor PM1 — `perf` (2 Hz aggregate) + sticky `perf_spike`.
  perf: PerfPayload | null;
  perfSpike: PerfSpike | null;

  drivers: DriverRow[];

  connectivity: Connectivity | null;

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

  log: LogLine[];

  hotReloadHistory: HotReload[];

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
  // The selected group (⇧-click then edits its members; picked as a dark target on
  // the stage) and, with no group selected, the regions ⇧-clicked into a set.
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
  /** Draft layers an agent changed since the last TAKE / CLEAR: their rows read
   *  AGENT and TAKE's hover names them (show-room decision 7). */
  agentCues: string[];
  setAgentCues: (ids: string[]) => void;
}

export const LOG_CAP = 2000;
let toastSeq = 0;

function initialRoute(): Route {
  try {
    const r = localStorage.getItem('wzrd.route');
    // Never reopen on Align: it's a load-in step, and its arrow keys nudge
    // the projector warp — not where a launch mid-gig should land.
    if (r === 'studio' || r === 'show' || r === 'debug') return r;
    // Design and Live were two rooms until they merged into Show (2026-11); before
    // that they were Prepare and Perform.
    if (r === 'design' || r === 'live' || r === 'prepare' || r === 'perform') return 'show';
  } catch {
    /* ignore */
  }
  return 'show';
}
export const HOT_CAP = 200;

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
  bakes: { live: [], design: [] },
  catalog: {},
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
  agentCues: [],
} satisfies Partial<Store>;

export const useStore = create<Store>((set) => ({
  ...PROJECT_INITIAL,

  engineRunning: null,
  setEngineRunning: (v) => set({ engineRunning: v }),
  engineError: null,
  setEngineError: (e) => set({ engineError: e }),

  project: null,
  setProject: (p) => set({ project: p }),
  resetProject: () => set({ ...PROJECT_INITIAL }),

  setPack: (p) => set({ pack: p }),
  setSceneJson: (s) => set({ sceneJson: s }),
  setSceneDirty: (d) => set({ sceneDirty: d }),
  setActiveTab: (t) => set({ activeTab: t }),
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

  aim: 'wall',
  setAim: (a) => set((s) => (s.aim === a ? {} : { aim: a })),

  setLiveSceneJson: (s) => set({ liveSceneJson: s }),
  setTransport: (t) => set({ transport: t }),

  setOverrides: (leg, t) => set((s) => ({ overrides: { ...s.overrides, [leg]: t } })),
  patchOverride: (leg, layer, param, value) =>
    set((s) => ({ overrides: { ...s.overrides, [leg]: patchedTable(s.overrides[leg], layer, param, value) } })),
  patchFeedOverride: (feed, layer, param, value) =>
    set((s) => {
      const f = s.feeds[feed];
      if (!f) return {};
      return { feeds: { ...s.feeds, [feed]: { ...f, overrides: patchedTable(f.overrides, layer, param, value) } } };
    }),

  setCatalog: (c) => set({ catalog: c }),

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
  audioFresh: null,
  setHotReload: (v) => set({ hotReload: v }),
  audioFeatures: [],
  frameStats: null,
  connectivity: null,
  log: [],

  setMasters: (v) => set({ masters: v }),
  setDeck: (v) => set({ deck: v }),

  setAlignment: (v) => set({ alignment: v }),
  setAlignmentError: (e) => set({ alignmentError: e }),
  setSelectedHandle: (h) => set({ selectedHandle: h }),

  setSelectedLayerId: (id) => set({ selectedLayerId: id }),
  setHoveredLayerId: (id) => set({ hoveredLayerId: id }),
  setSelectedRegionId: (id) => set({ selectedRegionId: id }),
  setSelectedGroupId: (id) => set({ selectedGroupId: id }),
  setRegionSet: (ids) => set({ regionSet: ids }),
  setGroupsPending: (pending) => set({ groupsPending: pending }),
  setAgentEdit: (e) => set({ agentEdit: e }),
  setAgentCues: (ids) => set({ agentCues: ids }),
}));

let wallHands = false;
/** Run `fn` (synchronous) as if aimed at the wall, whatever the operator's room and aim,
 *  which stay where they are: how an agent's act plays live (`agentDesk.ts`). */
export function onWall<T>(fn: () => T): T {
  const was = wallHands;
  wallHands = true;
  try {
    return fn();
  } finally {
    wallHands = was;
  }
}

/** The leg your controls touch: the aim's in the Show room (wall = live, cue = the
 *  draft), the draft everywhere else. Non-reactive twin: `actions.ts::controlLeg`. */
export const legOf = (s: Pick<Store, 'route' | 'aim'>): LegName => (wallHands || (s.route === 'show' && s.aim === 'wall') ? 'live' : 'design');
export const useControlLeg = (): LegName => useStore(legOf);
