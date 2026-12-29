// Thin wrappers around Tauri's invoke() for most engine and shell commands (the
// deck, output and relink commands are called through `transport.call` in their
// state modules, `decks.ts` / `output.ts`). Keeping
// the surface small + typed means the rest of the front-end doesn't import
// '@tauri-apps/api/core' directly — handy if we ever swap transport.

import type { UnlistenFn } from '@tauri-apps/api/event';
import { call as invoke, listenEvent } from './transport';

export type Region = {
  id: string;
  slice: number;
  mask_path: string;
  label: string | null;
  bbox: [number, number, number, number] | null;
  /** The padded box the engine fits a region's clips into (C4); absent → `bbox`. */
  source_box?: [number, number, number, number] | null;
  centroid: [number, number] | null;
  z: number;
  /** Edge fade as a fraction of mean(width, height) (`identity.json`); 0 = hard edges. */
  edge_fade?: number;
};

/** A named set of regions: manifest groups + old tags + `identity.json`, merged by the engine. */
export type PackGroup = {
  id: string;
  members: string[];
  /** The members' placement boxes united and padded to a Nano Banana aspect (pack pixels). */
  source_box?: [number, number, number, number] | null;
  /** Edge fade of the group's outline, same units; 0 = each member's own. */
  edge_fade?: number;
};

export type PackInfo = {
  pack_dir: string;
  width: number;
  height: number;
  regions: Region[];
  groups: PackGroup[];
  /** The pack carries the bright crop (`surface_lit.png`): the preview can show it. */
  has_surface_lit?: boolean;
};

type WgslDiagnostic = {
  severity: 'error' | 'warning';
  line: number;
  column: number;
  end_line: number;
  end_column: number;
  message: string;
};

type WgslValidateResult = {
  ok: boolean;
  diagnostics: WgslDiagnostic[];
};

type EngineStatus = {
  running: boolean;
  ws_addr: string | null;
  last_error: string | null;
  /** The shell's build: `debug` (`pnpm tauri dev`) or `release` (`pnpm gig`). Absent on the browser seat. */
  build?: 'debug' | 'release';
};

/** §5.6 — one probed pipeline's verdict. */
export type ProbeVerdict = {
  key: string;
  label: string;
  predicted_p95_ms: number;
  band: 'green' | 'yellow' | 'orange' | 'red';
  thumbnail_b64: string | null;
};

/** §5.6 — pre-flight probe report riding `hot_reload` + apply replies. */
export type ProbeReport = {
  compiled: boolean;
  predicted_p95_ms: number;
  band: 'green' | 'yellow' | 'orange' | 'red';
  thumbnail_b64: string | null;
  verdicts: ProbeVerdict[];
};

/** §5.6 — sticky `deck` channel payload (two-leg state). */
export type DeckPayload = {
  promote: 'idle' | 'pending' | 'ramping';
  mix: number;
  fade_ms: number | null;
  quantize: string | null;
  preview_source: 'live' | 'design';
  two_leg: boolean;
};

/** `bake_limit_ms`: a bake (`fn prepare`) over it is refused; fixed, not a dial. */
type ProbeThresholds = { a_ms: number; b_ms: number; limit_ms: number; bake_limit_ms?: number };

/** Perf-monitor PM1 — p50/p95/max in ms over the engine's last ~300 frames. */
export type PerfPct = { p50: number; p95: number; max: number };

/**
 * Perf-monitor PM1 — the 2 Hz `perf` channel (not sticky) and the
 * `perf.snapshot` result. `cpu` is keyed by render-thread stage
 * (`inbound.cmds`, `tick.live`, `encode`, `acquire`, `pace`, `host`, …);
 * `frame.work` = Σ stages − acquire − pace; `headroom` =
 * 1 − max(work p95, gpu.total p95) / budget.
 */
export type PerfPayload = {
  budget_ms: number;
  headroom: number | null;
  /** Share of the frame budget spent *now* (~2 s window) — the TopBar load
   *  meter. `ratio` = the busier side's median, `peak` = its near-worst;
   *  1.0 = the whole budget. Null before the first frame. */
  load: PerfLoad | null;
  presenting: boolean;
  frames: number;
  cpu: Record<string, PerfPct>;
  frame: { interval: PerfPct; work: PerfPct; unaccounted: PerfPct; monitor: PerfPct };
  dropped: { window: number; total: number };
  /** Frame-watch: native-preview present rate/regularity over the last
   *  ≤ 150 presents (`late` = interval > 1.5× the gate's target); null
   *  while the preview isn't presenting. */
  preview?: {
    hz_target: number | null;
    hz: number | null;
    presents: number;
    interval: PerfPct;
    late: number;
    gaps_100ms: number;
    presents_total: number;
    late_total: number;
    gaps_100ms_total: number;
  } | null;
  /** PM2 GPU timestamps; null when off (`--gpu-timing 0` / `WZRD_GPU_TIMING=0`)
   *  or the adapter lacks timestamp queries. Sampled 1 frame in `every`. */
  gpu: PerfGpu | null;
  /** CPU % of one core; null where the platform has no thread CPU clock. */
  threads: { name: string; cpu_pct: number | null }[];
  clips: {
    label: string;
    decode_p50: number | null;
    decode_p95: number | null;
    /** Wanted frame not ready (decoder behind) since the previous emit. */
    stale: number;
    stale_total: number;
    queue: number;
  }[];
  clips_idle: number;
  latency: {
    knob_submit_p95: number | null;
    rpc_queue_p95: number | null;
    osc_age_p50: number | null;
  };
  process: {
    cpu_pct: number | null;
    rss_mb: number | null;
    gpu_mb: number | null;
    resources: Record<string, number> | null;
  };
  telemetry_bps: { ws: Record<string, number>; webview: Record<string, number> };
  last_change: { epoch: number; rev: number; actor: string; facet: string } | null;
  spikes: { trigger_ms: number; total: number; suppressed: number };
};

export type PerfLoad = {
  ratio: number;
  peak: number;
  by: 'gpu' | 'cpu';
  cpu_ms: number;
  cpu_peak_ms: number;
  /** Null without GPU timing (`WZRD_GPU_TIMING=0` / no timestamp queries). */
  gpu_ms: number | null;
  gpu_peak_ms: number | null;
};

/** Perf-monitor PM2 — `perf.gpu`. `total` = Σ per-submit first-begin → last-end
 *  (the budget truth); `passes` keyed `warp_bake`, `composite.live`,
 *  `composite.design`, `final`, `preview`, `probe` — only those that ran in the
 *  window; main-submit passes are charged from the previous pass's end, so they
 *  tile `total`. Clip uploads are untimed. */
export type PerfGpu = {
  every: number;
  /** Timed frames in the aggregate window (~10 s). */
  frames: number;
  /** Sampled frames skipped because every readback slot was in flight. */
  skipped: number;
  total: PerfPct | null;
  passes: Record<string, PerfPct & { n: number }>;
};

/** Perf-monitor PM1 — one frame of a spike capture (offset 0 = the spike). */
export type PerfSpikeFrame = {
  offset: number;
  interval_ms: number;
  work_ms: number;
  presenting: boolean;
  stages: Record<string, number>;
  ran: {
    cmds: string[];
    cmd_count: number;
    reloads: number;
    probe_steps: number;
    clip_opens: number;
    rev: number;
  };
};

/** Perf-monitor PM1 — sticky `perf_spike`: a frame over `trigger_ms`, ± 5 neighbours. */
export type PerfSpike = {
  ts_ms: number;
  frame_ms: number;
  trigger_ms: number;
  budget_ms: number;
  worst_stage: string;
  worst_stage_ms: number;
  frames: PerfSpikeFrame[];
  suppressed: number;
};

/** §5.14 — one extra (non-corner) warp handle. */
export type WarpPoint = {
  id: string;
  /** Where the handle grabs the content, source uv. */
  anchor: [number, number];
  /** Where the operator dragged it, dest uv (may lie outside [0,1]). */
  dest: [number, number];
  /** Support radius in dest-normalized units. */
  radius: number;
};

/** §5.14 — sticky `alignment` channel payload / `alignment.get` result. */
export type AlignmentDoc = {
  version: number;
  enabled: boolean;
  /** `#rrggbb`. Non-black floods the surface with light — warn while it is. */
  background: string;
  /** Dest positions of source corners (0,0) (1,0) (1,1) (0,1). Always 4. */
  corners: [number, number][];
  points: WarpPoint[];
  /**
   * Solved RBF coefficients, one per point, same order — read-only derived
   * state so a client can draw the *actual* field instead of re-solving it.
   * Never persisted, ignored on input.
   */
  weights?: [number, number][];
  /** Projector swapchain size in px — what a one-pixel nudge means. */
  output: [number, number];
  /**
   * Output transform (persisted with the alignment — it describes the
   * install). Flips undo a projector left in rear/ceiling mode; they apply
   * before the warp lookup, so corners stay in wall space. `fit` places the
   * canvas in the output when aspects differ (stretch = legacy).
   */
  flip_h?: boolean;
  flip_v?: boolean;
  fit?: OutputFit;
  /** How far the image fades in from its outer edge, as a fraction of mean(w, h); 0 = hard. */
  edge_fade?: number;
  points_max: number;
  test_pattern: 'none' | 'grid' | 'border' | 'corners' | 'white' | 'black';
  /** Always true (alignment.rs::to_json: a doc that fails to solve is refused, never held); nothing in the app reads it. */
  solve_ok: boolean;
};

/** A partial merge for `alignment.set`; anchor omitted ⇒ engine anchors it. */
export type OutputFit = 'stretch' | 'fit' | 'fill';

export type AlignmentPatch = {
  flip_h?: boolean;
  flip_v?: boolean;
  fit?: OutputFit;
  edge_fade?: number;
  enabled?: boolean;
  background?: string;
  corners?: [number, number][];
  points?: { id?: string; anchor?: [number, number]; dest: [number, number]; radius?: number }[];
};

/**
 * §5.10 — one design mutation on the sticky `changes` channel. The webview
 * re-pulls the affected facet when `actor !== 'ui'` (agent/watcher edits),
 * closing the reverse-sync loop so both seats always agree.
 */
export type ChangeEntry = {
  epoch: number;
  rev: number;
  ts_ms: number;
  actor: 'ui' | 'agent' | 'system';
  facet: 'layers' | 'effects' | 'regions';
  summary: string;
};

// ---------- one in flight per key ----------

type Pending = { args: Record<string, unknown>; merge: string | null; waiters: { ok: (v: any) => void; bad: (e: unknown) => void }[] };
const lanes = new Map<string, Pending[]>();

/**
 * `invoke`, at most one call in flight per `key`, the rest sent in call order.
 * The shell runs these commands on worker threads (`command(async)`, off the
 * main thread), where two concurrent calls could land in either order; this
 * lane is what keeps a drag's writes in the order the webview made them.
 *
 * `merge`: a waiting call with the same tag is replaced by the newer one (newest
 * value wins; both callers get the newer call's answer). `null` never merges, so
 * a different kind of write on the same lane (a tempo resync between bpm moves)
 * keeps its place.
 */
function serial<T>(key: string, cmd: string, args: Record<string, unknown>, merge: string | null = 'value'): Promise<T> {
  return new Promise<T>((ok, bad) => {
    const lane = lanes.get(key);
    if (lane) {
      const last = lane.at(-1);
      // lane[0] is in flight; only a waiting call merges.
      if (merge != null && lane.length > 1 && last && last.merge === merge) {
        last.args = args;
        last.waiters.push({ ok, bad });
      } else lane.push({ args, merge, waiters: [{ ok, bad }] });
      return;
    }
    const queue: Pending[] = [{ args, merge, waiters: [{ ok, bad }] }];
    lanes.set(key, queue);
    void (async () => {
      while (queue.length) {
        const job = queue[0];
        try {
          const v = await invoke<T>(cmd, job.args);
          job.waiters.forEach((w) => w.ok(v));
        } catch (e) {
          job.waiters.forEach((w) => w.bad(e));
        }
        queue.shift();
      }
      lanes.delete(key);
    })();
  });
}

// ---------- commands ----------

export const engineStatus = () => invoke<EngineStatus>('engine_status');
export const packInfo = () => invoke<PackInfo>('pack_info');
/** Per-key delta into the pack's `identity.json` (`null` removes); replies with the merged pack. */
export const identitySet = (delta: {
  groups?: Record<string, string[] | null>;
  labels?: Record<string, string | null>;
  edgeFade?: Record<string, number | null>;
  groupEdgeFade?: Record<string, number | null>;
}) => invoke<{ pack: PackInfo; epoch: number; rev: number }>('identity_set', delta);
export const sceneGetState = (leg?: 'live' | 'design') =>
  invoke<{ json: string; leg: string; epoch: number; rev: number }>('scene_get_state', {
    leg: leg ?? null,
  });
/**
 * Live tempo + downbeat. Tempo changes keep the beat grid continuous;
 * `beatAgoMs` (a tap) puts the nearest beat that long ago;
 * `resync` puts a bar line at "now"; `sync` snaps design's clock onto live's.
 * Omit `leg` to move both legs together. One lane: tempo moves collapse into
 * the newest, a resync / sync keeps its place between them.
 */
export const transportSet = (opts: { bpm?: number; beatAgoMs?: number; resync?: boolean; sync?: boolean; leg?: LegName }) => {
  const tempoOnly = opts.bpm != null && opts.beatAgoMs == null && !opts.resync && !opts.sync;
  return serial<unknown>(
    'transport',
    'transport_set',
    { bpm: opts.bpm ?? null, beatAgoMs: opts.beatAgoMs ?? null, resync: opts.resync ?? false, sync: opts.sync ?? false, leg: opts.leg ?? null },
    tempoOnly ? `bpm:${opts.leg ?? 'both'}` : null
  );
};
/** Where one layer's clip is on a leg (`clip.transport`). Times in clip seconds; `in`/`out` are trim fractions. */
export type ClipTransportState = {
  position_s: number;
  duration_s: number;
  fps: number;
  frames: number;
  rate: number;
  paused: boolean;
  in: number;
  out: number;
  bounce: boolean;
};
/**
 * Pause / resume / seek one layer's clip on a leg, then read where it is.
 * Runtime only (the scene keeps no pause); a pause survives edits and TAKE.
 * `pause` applies before `seek` (clip seconds). No args = just read.
 */
export const clipTransport = (layer: string, leg: LegName, opts: { pause?: boolean; seek?: number } = {}) =>
  invoke<ClipTransportState>('clip_transport', { layer, leg, pause: opts.pause ?? null, seek: opts.seek ?? null });
/** Wipe one memory layer's kept picture on a leg (`layer.clearMemory`): it regrows
 *  from empty. Runtime only, like a clip pause; errors when the layer has no memory there. */
export const clearMemory = (layer: string, leg: LegName) =>
  invoke<{ ok: boolean; layer: string; leg: LegName }>('layer_clear_memory', { layer, leg });
/** One leg's knob values + override table (incl. `@opacity`/`@mute`/`@solo`). */
export const paramList = (leg: LegName) =>
  invoke<{
    sliders: Record<string, number>;
    overrides: Record<string, Record<string, number>>;
    leg: string;
  }>('param_list', { leg });

/**
 * §5.6 promote — crossfade the projector to the design composite, then adopt
 * design's plan into the live slot. quantize 'bar' (default) starts the fade
 * on the next bar boundary; 'now' starts immediately.
 */
export const promote = (fadeMs: number, quantize: 'bar' | 'now') =>
  invoke<{ ok: boolean; state: string }>('promote', { fadeMs, quantize });
/** §5.6 pull — hard-copy live's scene back into design. */
export const pull = () => invoke<{ ok: boolean }>('pull');
/** §5.6 — which composite the native preview samples (LIVE ⇄ DESIGN). */
export const previewSetSource = (source: 'live' | 'design') =>
  serial<{ ok: boolean; source: string }>('preview_source', 'preview_set_source', { source });
/** §5.6 cost thresholds A < B < limit (ms of predicted full-res p95). */
export const probeGetThresholds = () =>
  invoke<ProbeThresholds>('probe_get_thresholds');
export const probeSetThresholds = (aMs: number, bMs: number, limitMs: number) =>
  invoke<ProbeThresholds>('probe_set_thresholds', { aMs, bMs, limitMs });
/** §5.14 alignment layer — engine-wide, never per leg, never scene content. */
export const alignmentGet = () => invoke<AlignmentDoc>('alignment_get');
/**
 * Partial merge. Send `corners` alone during a corner drag and the engine
 * carries the extra handles with the content; send `points` to replace the
 * handle list. Throws with a prescriptive message on rejection — the previous
 * alignment keeps rendering.
 */
export const alignmentSet = (patch: AlignmentPatch) =>
  invoke<AlignmentDoc>('alignment_set', {
    enabled: patch.enabled ?? null,
    background: patch.background ?? null,
    corners: patch.corners ?? null,
    points: patch.points ?? null,
    flipH: patch.flip_h ?? null,
    flipV: patch.flip_v ?? null,
    fit: patch.fit ?? null,
    edgeFade: patch.edge_fade ?? null,
  });
export const alignmentReset = () => invoke<AlignmentDoc>('alignment_reset');
/** §3.6 test pattern: the line patterns are generated in source space so they
 *  warp with the content; `white` floods / `black` blanks the whole raster,
 *  unwarped (show setup's photos). */
export const alignmentSetTestPattern = (
  pattern: AlignmentDoc['test_pattern']
) => invoke<AlignmentDoc>('alignment_set_test_pattern', { pattern });

export const sceneLoad = (jsonText: string) =>
  invoke<unknown>('scene_load', { jsonText });
export const wgslValidate = (source: string) =>
  invoke<WgslValidateResult>('wgsl_validate', { source });

/** Frame-watch: the webview's 1 Hz frame stats (`frameMonitor.ts`). */
export type UiWebviewReport = {
  fps: number;
  interval: PerfPct;
  over_25ms: number;
  over_50ms: number;
  over_100ms: number;
  stall_max_ms: number;
  stalls_over_50ms: number;
  visible: DocumentVisibilityState;
};
export const perfUiReport = (webview: UiWebviewReport) =>
  invoke<{ ok: boolean }>('perf_ui_report', { webview });
/** Stall recorder: one line into the app log (`ui-stall: webview …`). Shell only. */
export const uiStallReport = (line: string, ms: number) => invoke<void>('ui_stall_report', { line, ms });
/** False when the shell runs with `WZRD_STALLWATCH=0`. */
export const uiStallEnabled = () => invoke<boolean>('ui_stall_enabled');
/** The operator's own "that froze" note: one `ui-stall: MARK` line in the app log. */
export const uiFreezeMark = (page: string) => invoke<void>('ui_freeze_mark', { page });
/** §5.6 — which leg a control write targets (the deck toggle's position). */
export type LegName = 'live' | 'design';

/**
 * Live knob path — no scene rebuild, engine picks it up next frame.
 * §5.6: per-leg; pass the deck toggle's leg (engine default: design).
 */
export const paramSet = (name: string, value: number, leg?: LegName) =>
  invoke<unknown>('param_set', { name, value, leg: leg ?? null });
/**
 * §5.5 live per-layer override — pins any scalar param (const or
 * driver-bound) without a rebuild; `null` clears it. Persisted in the
 * session sidecar, never written into scene.json. §5.6: per-leg.
 */
export const paramOverride = (
  layer: string,
  param: string,
  value: number | null,
  leg?: LegName
) => invoke<unknown>('param_override', { layer, param, value, leg: leg ?? null });
/** One dial, fader or mute on a layer inside the piece playing on a feed. No leg, not
 *  in any sidecar: it ends with the piece. */
export const feedParamSet = (feed: string, layer: string, param: string, value: number | null) =>
  invoke<unknown>('param_override', { layer, param, value, leg: null, feed });
/** Route or re-route one scalar on the wall (number or driver object), no rebuild.
 *  One lane per layer + param: a drag's queued moves collapse into the newest. */
export const liveSetParam = (layer: string, param: string, value: unknown) =>
  serial<unknown>(`live_set_param\0${layer}\0${param}`, 'live_set_param', { layer, param, value });
/** A scene edit straight onto the wall (no TAKE). Rejects with
 *  `needs_probe: …` when the scene needs a shader the draft hasn't tested. */
export const liveLoad = (json: string, pins: WallPin[] = []) => invoke<unknown>('live_load', { json, pins });
/** A wall pin that lands in the same engine step as a `liveLoad`'s plan: `null` clears. */
export type WallPin = [layer: string, param: string, value: number | null];
/**
 * Masters: the per-leg ones (`Masters` in the store; `actions.ts::setMaster` writes
 * both legs) and the engine-wide ones with no leg (`clipFade`,
 * `clipFadeMode`, `wallCorrection`, `clipSound`).
 */
export const masterSet = (name: string, value: number, leg?: LegName) =>
  invoke<unknown>('master_set', { name, value, leg: leg ?? null });
/** The clip files that may be heard on the wall: the whole set, replacing the last. */
export const soundClips = (paths: string[]) => invoke<unknown>('sound_clips', { paths });
/** §5.5 effect input descriptors (ranges/steps/widgets). */
export const effectDescribe = (name?: string) =>
  invoke<unknown>('effect_describe', { name: name ?? null });
/** §5.3 explicit session sidecar save. */
export const sessionSave = () => invoke<{ ok: boolean; path: string }>('session_save');
export const effectUpsert = (name: string, wgsl: string, descriptor: unknown | null) =>
  invoke<unknown>('effect_upsert', { name, wgsl, descriptor });
export const effectRemove = (name: string) =>
  invoke<unknown>('effect_remove', { name });
/** Render one design layer alone and save it as its effect's `preview.jpg`. */
export const effectThumbnail = (layer: string, effect: string) =>
  invoke<{ ok: boolean; effect: string; path: string }>('effect_thumbnail', { layer, effect });
/** A deck tile's own picture: one layer of `leg` alone, the effects in `bypass` off; saved in the show. */
export const tileThumbnail = (layer: string, leg: LegName, bypass: string[]) =>
  invoke<{ name: string; url: string }>('tile_thumbnail', { layer, leg, bypass });
/** `{effect name: JPEG data URL}` for every project effect with a thumbnail. */
export const effectThumbs = () => invoke<Record<string, string>>('effect_thumbs');
/** The effect picker's groups (`<effects>/library.json`), or null. */
export const effectLibraryRead = () => invoke<unknown>('effect_library_read');
export const effectAgentGroupsRead = () => invoke<unknown>('effect_agent_groups_read');
export const effectLibraryWrite = (scenePath: string, doc: unknown) =>
  invoke<void>('effect_library_write', { scenePath, doc });
export const lastPayload = <T>(channel: string) =>
  invoke<T | null>('last_payload', { channel });
export const listEffects = () => invoke<string[]>('list_effects');
export const readEffect = (name: string) =>
  invoke<{ name: string; path?: string; wgsl: string; descriptor: string | null }>('read_effect', {
    name,
  });
export const readSceneFile = () => invoke<string>('read_scene_file');
export const writeSceneFile = (contents: string) =>
  invoke<void>('write_scene_file', { contents });
export const readMaskPng = (maskPath: string) =>
  invoke<string>('read_mask_png', { maskPath });
/**
 * What the native preview shows (engine `PreviewParams`). Omitted fields take
 * the plain monitor's defaults: the engine's preview-source leg, no warp, no photo, no dim.
 */
export type PreviewParams = {
  /** Which composite; omitted/null = follow `preview.setSource`. */
  source?: 'live' | 'design' | null;
  /** The exact projector final pass: promote mix, live masters, real warp, test pattern. */
  program?: boolean;
  /** Final multiply, 1 = off. */
  dim?: number;
  /** Surface photo added under the light (linear, additive), 0 = off. */
  photo_weight?: number;
  /** The composite itself, 0 = photo only. */
  light_weight?: number;
  /** Surface shine-through 0..1 (replaces the two weights when set): the
   *  engine's physical approximation of the light on the photographed wall. */
  surface?: number;
  /** The wall photo, 0..1: from the darkened surface to the pack's bright crop
   *  (shown in full at surface 1). No such photo in the pack = stays dark. */
  surface_lit?: number;
};
/**
 * Place the native (lossless, full-rate) preview over a measured layout slot
 * with what it should show, or hide it. CSS px, viewport-relative. Use
 * `<NativeSlot>` rather than calling this directly.
 */
export const previewSetSlot = (slot: {
  /** `main` (default): a leg / the program view per `params`. `studio`: the
   *  Studio monitor — shows the `previewFile` source, no leg renders. */
  id?: 'main' | 'studio';
  x: number;
  y: number;
  width: number;
  height: number;
  visible: boolean;
  params?: PreviewParams;
}) => invoke<void>('preview_set_slot', { slot: { id: 'main', ...slot } });
export type PreviewFileInfo = {
  path: string | null;
  kind?: 'clip' | 'still';
  width?: number;
  height?: number;
  fps?: number;
  frames?: number;
  duration_s?: number;
};
/** Open one clip / still for the `studio` slot (`null` closes it and
 *  ends its decode thread). Engine `preview.file`. Every call replaces the
 *  last (an open drops the previous stream), so waiting ones collapse into the newest. */
export const previewFile = (path: string | null) => serial<PreviewFileInfo>('preview_file', 'preview_file', { path });
/** Move that file's playhead to `t` seconds: held there (`play: false`, a scrub) or
 *  playing on from it, at `rate` × speed when given (else the file's current rate; 1 at
 *  open). Engine `preview.seek`; a drag's waiting moves collapse into the newest. */
export const previewSeek = (t: number, play: boolean, rate?: number) =>
  serial<{ t: number; playing: boolean; rate: number }>('preview_seek', 'preview_seek', { t, play, rate: rate ?? null });
/** `underlay`: the preview sits under a transparent page, HTML draws over it.
 *  `window`: `WZRD_PREVIEW=window`, the old child window above the page. */
export const previewModeGet = () => invoke<'underlay' | 'window'>('preview_mode');

// ---------- projects (A1: re-root the in-process engine) ----------

/** One openable scene: a project folder's scene.json, or a recent scene file. */
export type ProjectEntry = {
  name: string;
  scene_path: string;
  dir: string | null;
  /** Last opened on this machine (settings.json `recent`), unix ms. */
  opened_ms: number | null;
  current: boolean;
  /** Under the projects root (vs. a recent scene elsewhere). */
  in_root: boolean;
  /** A closed show folder directly under the projects root. */
  deletable: boolean;
};
/** The open project + whether its engine runs (and why not). */
export type ProjectInfo = {
  name: string;
  scene_path: string;
  dir: string;
  running: boolean;
  error: string | null;
  elapsed_ms?: number;
};
export const projectsList = () =>
  invoke<{ root: string; projects: ProjectEntry[] }>('projects_list');
export const projectCurrent = () => invoke<ProjectInfo>('project_current');
/** Tear the engine down and boot it on another scene (a folder or a file).
 *  On failure the shell re-opens the previous project and throws. */
export const projectOpen = (scenePath: string) =>
  invoke<ProjectInfo>('project_open', { scenePath });
/** Re-boot the engine on the current scene — crash recovery. */
export const engineRestart = () => invoke<ProjectInfo>('engine_restart');
/** Move a closed show's folder to the Trash. */
export const projectDelete = (scenePath: string) => invoke<void>('project_delete', { scenePath });
/** Fork the open show into a sibling folder `name` and open the fork
 *  (studio D2): scene, effects, decks, session, alignment, pack;
 *  clips stay referenced. */
export const projectSaveAs = (name: string) => invoke<ProjectInfo>('project_save_as', { name });

// ---------- auto-save (`.wzrd/autosave.json`, every 120 s) ----------

/** The switch, and when the open show's snapshot was written (`now_ms` is the
 *  shell's clock, to age it against). */
export type AutosaveStatus = { enabled: boolean; saved_ms: number | null; now_ms: number };
export const autosaveStatus = () => invoke<AutosaveStatus>('autosave_status');
export const autosaveSetEnabled = (enabled: boolean) => invoke<void>('autosave_set_enabled', { enabled });
/** Replace the open show with its snapshot and reboot the engine on it. */
export const autosaveRestore = () => invoke<ProjectInfo>('autosave_restore');

// ---------- operator-UI layout (per project, `<project>/ui_layout.json`) ----------

/** The project's saved panel layout (`ui/layoutStore.ts::LayoutDoc`), or
 *  null. Named by scene path so a late write can't land in another project. */
export const uiLayoutRead = (scenePath: string) => invoke<unknown>('ui_layout_read', { scenePath });
export const uiLayoutWrite = (scenePath: string, layout: unknown) =>
  invoke<void>('ui_layout_write', { scenePath, layout });

// ---------- events ----------

export type TelemetryFrame = {
  channel: string;
  payload: any;
};

/** `engine:telemetry` carries a batch (the shell flushes at most every
 *  ~33 ms — one webview eval per batch), frames in order; `state/telemetry.ts`
 *  turns it into one store write. Streaming channels arrive only while
 *  demanded (`api/telemetryDemand.ts`). */
export function onTelemetry(handler: (batch: TelemetryFrame[]) => void): Promise<UnlistenFn> {
  return listenEvent<TelemetryFrame[]>('engine:telemetry', handler);
}

export function onEngineStatus(
  handler: (s: { running: boolean; ws_addr?: string }) => void
): Promise<UnlistenFn> {
  return listenEvent<{ running: boolean; ws_addr?: string }>('engine:status', handler);
}

/** Shell-only: the engine crashed (render-thread panic or GPU device lost) and
 *  the shell is restarting it — or, after a crash loop, gave up (`gave_up`). */
export type EngineCrash = { message: string; action: 'restarting' | 'restarting_without_draft' | 'gave_up'; crashes: number };

export function onEngineCrash(handler: (c: EngineCrash) => void): Promise<UnlistenFn> {
  return listenEvent<EngineCrash>('engine:crash', handler);
}

/** Shell-only: fired after every project open / restart (Tauri seat). The
 *  browser seat sees the same switch as an engine-socket reconnect. */
export function onProject(handler: (p: ProjectInfo) => void): Promise<UnlistenFn> {
  return listenEvent<ProjectInfo>('engine:project', handler);
}
