// Browser-mode transport (see transport.ts). Engine methods go over the
// engine's own WS JSON-RPC; everything the shell does itself (files,
// projects, clips, engine restart) goes to the shell's debug-only HTTP twin
// (src-tauri/src/devport.rs) through Vite's `/__shell` proxy, so this seat
// follows the shell's current project across switches.

type Handler = (payload: any) => void;

const WS_URL =
  new URLSearchParams(window.location.search).get('ws') ?? 'ws://127.0.0.1:9123';

/** Tauri command → engine method + arg reshaping (camelCase → wire names).
 *  Mirror of the shell's commands (src-tauri/src/lib.rs, src-tauri/src/rpc.rs) and
 *  render-core/src/rpc.rs's method names — keep in step. */
const ENGINE: Record<string, (a: any) => [string, Record<string, unknown>]> = {
  pack_info: () => ['pack.info', {}],
  identity_set: (a) => ['identity.setGroups', { groups: a.groups, labels: a.labels, edge_fade: a.edgeFade, group_edge_fade: a.groupEdgeFade }],
  scene_get_state: (a) => ['scene.getState', { leg: a.leg ?? null }],
  scene_load: (a) => ['scene.load', { json: a.jsonText }],
  param_set: (a) => ['param.set', { name: a.name, value: a.value, leg: a.leg }],
  param_override: (a) => [
    'param.set',
    { layer: a.layer, param: a.param, value: a.value, leg: a.leg, feed: a.feed },
  ],
  live_set_param: (a) => ['live.setParam', { layer: a.layer, param: a.param, value: a.value }],
  live_load: (a) => ['live.load', { json: a.json, pins: a.pins ?? [] }],
  param_list: (a) => ['param.list', { leg: a.leg ?? null }],
  master_set: (a) => ['master.set', { name: a.name, value: a.value, leg: a.leg }],
  effect_describe: (a) => ['effect.describe', { name: a.name ?? null }],
  session_save: () => ['session.save', {}],
  promote: (a) => ['promote', { fade_ms: a.fadeMs, quantize: a.quantize }],
  pull: () => ['pull', {}],
  preview_set_source: (a) => ['preview.setSource', { source: a.source }],
  preview_file: (a) => ['preview.file', { path: a.path ?? null }],
  preview_seek: (a) => ['preview.seek', { t: a.t, play: a.play }],
  transport_set: (a) => [
    'transport.set',
    { bpm: a.bpm ?? null, beat_ago_ms: a.beatAgoMs ?? null, resync: !!a.resync, sync: !!a.sync, leg: a.leg ?? null },
  ],
  sound_clips: (a) => ['sound.clips', { paths: a.paths }],
  clip_transport: (a) => [
    'clip.transport',
    { layer: a.layer, leg: a.leg ?? null, pause: a.pause ?? null, seek: a.seek ?? null },
  ],
  layer_clear_memory: (a) => ['layer.clearMemory', { layer: a.layer, leg: a.leg }],
  probe_get_thresholds: () => ['probe.getThresholds', {}],
  probe_set_thresholds: (a) => ['probe.setThresholds', { a_ms: a.aMs, b_ms: a.bMs, limit_ms: a.limitMs }],
  alignment_get: () => ['alignment.get', {}],
  alignment_set: (a) => [
    'alignment.set',
    Object.fromEntries(
      (
        [
          ['enabled', 'enabled'],
          ['background', 'background'],
          ['corners', 'corners'],
          ['points', 'points'],
          ['flipH', 'flip_h'],
          ['flipV', 'flip_v'],
          ['fit', 'fit'],
          ['edgeFade', 'edge_fade'],
        ] as const
      )
        .filter(([k]) => a[k] != null)
        .map(([k, wire]) => [wire, a[k]])
    ),
  ],
  alignment_reset: () => ['alignment.reset', {}],
  alignment_set_test_pattern: (a) => ['alignment.setTestPattern', { pattern: a.pattern }],
  wgsl_validate: (a) => ['wgsl.validate', { source: a.source }],
  perf_ui_report: (a) => ['perf.ui_report', { webview: a.webview }],
  effect_upsert: (a) => [
    'effect.upsert',
    { name: a.name, wgsl: a.wgsl, descriptor: a.descriptor ?? null },
  ],
  effect_remove: (a) => ['effect.remove', { name: a.name }],
  effect_thumbnail: (a) => ['effect.thumbnail', { layer: a.layer, effect: a.effect }],
};

const SHELL_COMMANDS = new Set([
  'engine_status',
  'projects_list',
  'project_current',
  'project_open',
  'engine_restart',
  'project_delete',
  'project_save_as',
  'autosave_status',
  'autosave_set_enabled',
  'autosave_restore',
  'ui_layout_read',
  'ui_layout_write',
  'list_effects',
  'read_effect',
  'effect_thumbs',
  'effect_library_read',
  'effect_agent_groups_read',
  'effect_library_write',
  'read_scene_file',
  'write_scene_file',
  'read_mask_png',
  'audio_server_status',
  'audio_server_start',
  'audio_server_link',
  'hub_status',
  'hub_ensure',
  'hub_restart',
  'hub_call',
  'library_dir',
  'library_roots',
  'library_names',
  'library_record',
  'library_tags',
  'library_items',
  'library_open',
  'decks_read',
  'decks_write',
  'deck_place',
  'deck_slots',
  'relink_missing',
  'output_state',
  'output_displays',
  'output_set',
  'output_options',
  'output_identify',
  'led_get',
  'led_set',
]);

let ws: WebSocket | null = null;
let connected = false;
let nextId = 1;
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: any) => void }>();
const listeners = new Map<string, Set<Handler>>();
const sticky = new Map<string, unknown>();
let opening: Promise<void> | null = null;
/** Every channel the engine offers (from `telemetry.channels`). */
let allChannels: string[] = [];
/** Streaming channels the page demands (`telemetry_demand`, the union). */
let demanded = new Set<string>();

/** Streaming channels join only while demanded (api/telemetryDemand.ts) —
 *  the engine gates the work behind them on there being a subscriber.
 *  Everything else (sticky state + `log`) always flows, as in the shell.
 *  `telemetry.subscribe` replaces the set. Mirror of the channels
 *  render-core/src/telemetry.rs treats as streaming (not `is_sticky`) — keep in step. */
const STREAMING = new Set(['preview', 'audio', 'transport', 'drivers', 'frame_stats', 'perf']);
function resubscribe() {
  const channels = allChannels.filter((c) => !STREAMING.has(c) || demanded.has(c));
  return send('telemetry.subscribe', { channels });
}

function emit(event: string, payload: unknown) {
  listeners.get(event)?.forEach((h) => h(payload));
}

/** Telemetry reaches the page in batches, as from the shell (`engine:telemetry`, at
 *  most one per ~33 ms, a streaming channel keeping only its newest frame), so the
 *  browser seat writes the store as often as the app does, not once per event. */
const BATCH_MS = 33;
let batch: { channel: string; payload: unknown }[] = [];
let batchTimer: number | null = null;
function queueTelemetry(channel: string, payload: unknown) {
  if (STREAMING.has(channel)) batch = batch.filter((f) => f.channel !== channel);
  batch.push({ channel, payload });
  batchTimer ??= window.setTimeout(() => {
    batchTimer = null;
    const frames = batch;
    batch = [];
    emit('engine:telemetry', frames);
  }, BATCH_MS);
}

function send(method: string, params: Record<string, unknown>): Promise<any> {
  return ensureOpen().then(
    () =>
      new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, { resolve, reject });
        ws!.send(JSON.stringify({ jsonrpc: '2.0', id, method, params }));
      })
  );
}

function ensureOpen(): Promise<void> {
  if (ws && connected) return Promise.resolve();
  if (opening) return opening;
  opening = new Promise<void>((resolve) => {
    const sock = new WebSocket(WS_URL);
    ws = sock;
    sock.onopen = () => {
      connected = true;
      opening = null;
      resolve();
      // Declare ourselves the operator seat, then take every channel.
      send('hello', { actor: 'ui' }).catch(() => {});
      send('telemetry.channels', {})
        .then((r: any) => {
          allChannels = r?.channels ?? r ?? [];
          return resubscribe();
        })
        .catch((e) => console.warn('[bridge] subscribe', e));
      emit('engine:status', { running: true, ws_addr: WS_URL });
    };
    sock.onmessage = (m) => {
      const msg = JSON.parse(m.data);
      if (msg.method === 'telemetry.event') {
        const { channel, payload } = msg.params;
        sticky.set(channel, payload);
        queueTelemetry(channel, payload);
        return;
      }
      const p = pending.get(msg.id);
      if (!p) return;
      pending.delete(msg.id);
      if (msg.error) p.reject(msg.error.message ?? JSON.stringify(msg.error));
      else p.resolve(msg.result);
    };
    sock.onclose = () => {
      const was = connected;
      connected = false;
      opening = null;
      ws = null;
      // A re-rooted engine replays its own sticky channels on subscribe.
      sticky.clear();
      pending.forEach((p) => p.reject('engine socket closed'));
      pending.clear();
      if (was) emit('engine:status', { running: false });
      // Reconnect gently; telemetry resumes with a sticky replay.
      window.setTimeout(() => ensureOpen().catch(() => {}), 1000);
      resolve();
    };
  });
  return opening;
}

export function bridgeCall<T>(cmd: string, args: Record<string, any>): Promise<T> {
  if (cmd === 'last_payload') {
    return ensureOpen().then(() => (sticky.get(args.channel) ?? null) as T);
  }
  if (cmd === 'preview_set_slot') return Promise.resolve(undefined as T);
  if (cmd === 'telemetry_demand') {
    demanded = new Set(args.channels ?? []);
    if (!connected || !allChannels.length) return Promise.resolve(undefined as T);
    return resubscribe().then(() => undefined as T);
  }
  if (SHELL_COMMANDS.has(cmd)) {
    return fetch(`/__shell/cmd/${cmd}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(args),
    }).then(async (r) => {
      const body = await r.json();
      if (!r.ok) throw body.error ?? 'shell command failed';
      return body.result as T;
    });
  }
  const map = ENGINE[cmd];
  if (!map) return Promise.reject(`browser bridge: no mapping for ${cmd}`);
  const [method, params] = map(args);
  return send(method, params);
}

export function bridgeListen<T>(event: string, handler: (payload: T) => void) {
  let set = listeners.get(event);
  if (!set) listeners.set(event, (set = new Set()));
  set.add(handler as Handler);
  ensureOpen().catch(() => {});
  return Promise.resolve(() => {
    set!.delete(handler as Handler);
  });
}
