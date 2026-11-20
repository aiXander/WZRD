// The hub + media library from the webview (studio plan L1–L5, A1).
//
// The hub (`python -m wzrd_mcp` on 127.0.0.1:8787, spawned/attached by the
// shell — src-tauri/src/hub.rs) owns library.db, jobs, the Studio selection
// and the spend cap. Writes go through `hubCall` (the shell's thin `/api`
// proxy). Reads that must work while the hub is down — folder listings,
// one render's record, tags — fall back to the shell's read-only library.db
// reader (src-tauri/src/library.rs), which returns the hub's exact shapes.
//
// Media reach the page as URLs, never base64: Tauri's asset protocol in the
// shell, the devport's `/file` route in the browser seat.

import { convertFileSrc } from '@tauri-apps/api/core';
import type { UnlistenFn } from '@tauri-apps/api/event';
import type { JobStatus } from './jobStatus';
import { IN_TAURI, call, listenEvent } from './transport';

export type HubStatus = {
  state: 'up' | 'starting' | 'down' | 'foreign';
  pid: number | null;
  version: string | null;
  media_root: string;
  error: string | null;
};

/** One media file + its render (`library._item` in the hub). */
export type LibraryItem = {
  path: string;
  name: string;
  dir: string;
  render_id: string;
  variant: 'master' | 'playable' | null;
  fp: string | null;
  size: number | null;
  mtime: number | null;
  kind: 'image' | 'video' | null;
  codec: string | null;
  w: number | null;
  h: number | null;
  frames: number | null;
  fps: number | null;
  duration_s: number | null;
  missing: boolean;
  /** The engine can play it (HAP, DXV DXT1 or a still). */
  playable: boolean;
  /** Made by WZRD (tagged), vs a foreign file identified by fingerprint. */
  wzrd: boolean;
  tool: string | null;
  created: string | null;
  project: string | null;
  region: string | null;
  est_usd: number | null;
  score: number | null;
  tags: string[];
  agent_tags: string[];
  notes: string | null;
  /** Absolute path of the cached thumbnail, or null. */
  thumb: string | null;
  /** texture_flow renders: `record.textureflow` in brief (render queue plan,
   *  "U asks"); absent from older hubs — `state/drafts.ts` reads the record then. */
  tf?: TfBrief | null;
};

/** What a texture_flow render is in the draft → finish flow. */
export type TfBrief = {
  stage: 'draft' | 'finish' | 'full' | string | null;
  request_id: string | null;
  backend: TfBackend | null;
  /** UTC ISO time the draft's bundle expires on its backend (drafts only). */
  expires_at: string | null;
};

export type FolderListing = {
  dir: string;
  root: string | null;
  dirs: { name: string; path: string }[];
  items: LibraryItem[];
  /** Media on disk the database doesn't know yet (being indexed). */
  pending: string[];
};

export type RenderRecord = {
  id: string;
  kind: 'wzrd' | 'foreign' | null;
  tool: string | null;
  created: string | null;
  project: string | null;
  region: string | null;
  job: string | null;
  /** The args its job was submitted with (the tool's own inputs), or null. */
  job_args?: Record<string, any> | null;
  parent: string | null;
  /** The L2 creation record: `{tool, args, inputs, est_usd, canvas, …}`. */
  record: Record<string, any>;
  score: number | null;
  tags: string[];
  agent_tags: string[];
  notes: string | null;
  signals: Record<string, any>;
  purged: boolean;
  thumb: string | null;
  files: LibraryItem[];
};

export type Root = { path: string; home: boolean; projects?: boolean; added?: string; exists?: boolean };

export type Selection = {
  styles: string[];
  items: string[];
  target: string | null;
  project: string | null;
  /** The operator's pick in the show's deck (D12), mirrored by `decks.ts`: what agents read as "this one". */
  deck?: DeckPick | null;
};

type DeckTile = { path: string; row: string | null; generator?: string };
export type DeckPick = { project: string | null; deck: string; tiles: DeckTile[]; cursor: DeckTile | null };

/** A TextureFlow backend: WZRD's Modal app or Xander's desktop GPU. */
export type TfBackend = 'modal' | 'local';

/** Live progress of a texture_flow job (render queue plan, hub contract). */
export type JobProgress = {
  phase: 'queued' | 'waiting_backend' | 'starting' | 'rendering' | 'downloading' | 'saving';
  /** The server's stage name (`sample`, `upscale`, …) or null. */
  stage: string | null;
  step: number | null;
  total: number | null;
  /** 0..1, null when unknown. */
  pct: number | null;
  /** Seconds to done (queued: incl. the wait ahead), null when unknown. */
  eta_s: number | null;
  /** live = the backend reported a stage; estimate = the hub's time model only. */
  source: 'live' | 'estimate';
};

export type Job = {
  job: string;
  tool: string;
  status: JobStatus;
  by: 'agent' | 'app';
  args: Record<string, any>;
  started: number;
  ended: number | null;
  duration_s: number | null;
  est_usd: number;
  error: string | null;
  outputs: string[];
  dest: string | null;
  project: string | null;
  session: string | null;
  elapsed_s?: number;
  eta_s?: number | null;
  /** Set while the job sits out a network outage (seconds so far); it resumes by itself. */
  net_wait_s?: number;
  /** texture_flow only: the lane it sits in. */
  backend?: TfBackend | null;
  /** 0-based position in its lane while queued, else null. */
  lane_pos?: number | null;
  /** A finish: bound to its draft's backend, can't move lanes. */
  pinned?: boolean;
  progress?: JobProgress | null;
};

/** The desktop job server, as the hub sees it: `off` = desktop unreachable,
 *  `service_down` = SSH answers but the service doesn't, `idle` = server up
 *  with the GPU released (boots on the next job), `waiting_gpu` = another
 *  process holds the GPU (`gpu_holder`). */
export type LocalState =
  | 'unconfigured'
  | 'off'
  | 'service_down'
  | 'starting'
  | 'idle'
  | 'waiting_gpu'
  | 'ready'
  | 'busy'
  | 'down';
export type ModalState = 'ready' | 'warm' | 'cold' | 'unknown';
export type ModalLane = {
  state: ModalState;
  /** How many Modal GPU containers may run at once (operator-set, 1..max_slots). */
  slots: number;
  /** Upper bound for `slots`; absent on hubs without `POST /api/tf/modal`. */
  max_slots?: number;
  running: number;
  queued: number;
};
export type LocalLane = {
  state: LocalState;
  detail: string | null;
  gpu: string | null;
  /** Who holds the GPU while `waiting_gpu` (e.g. a lab batch's command). */
  gpu_holder: string | null;
  vram_free_gb: number | null;
  running: number;
  queued: number;
};
export type TfBackends = { modal: ModalLane; local: LocalLane };

/** Another client's job on the desktop GPU (e.g. a lab agent): shown, never touched. */
export type ForeignJob = {
  foreign: true;
  job_id: string;
  client: string | null;
  label: string | null;
  state: string;
  progress: JobProgress | null;
};
export type QueueEntry = Job | ForeignJob;
/** Both lanes in run order (running first) — `GET /api/tf/queue`. */
export type TfQueue = Record<TfBackend, QueueEntry[]>;

export type Spend = {
  today_usd: number;
  cap_usd: number;
  running_usd: number;
  warn_at: number;
  warn: boolean;
  over: boolean;
};

type JobsFeed = { version: number; now: number; jobs: Job[]; spend: Spend };

// ---------- hub lifecycle ----------

export const hubStatus = () => call<HubStatus>('hub_status');
export const hubEnsure = () => call<HubStatus>('hub_ensure');
export const hubRestart = () => call<HubStatus>('hub_restart');
export const onHubStatus = (h: (s: HubStatus) => void): Promise<UnlistenFn> =>
  listenEvent<HubStatus>('hub:status', h);

type Method = 'GET' | 'POST' | 'PUT';
const shellHubCall = <T>(method: Method, path: string, body?: unknown) =>
  call<T>('hub_call', { method, path, body: body ?? null });

/** Dev-only render-queue mock (`api/hubMock.ts`): opt in with `?hubmock=1`
 *  (sticky in localStorage, `?hubmock=0` clears). Never in a build. */
const HUB_MOCK = import.meta.env.DEV && hubMockFlag();

function hubMockFlag(): boolean {
  try {
    const q = new URLSearchParams(window.location.search).get('hubmock');
    if (q != null) localStorage.setItem('wzrd.hubMock', q === '1' ? '1' : '0');
    return localStorage.getItem('wzrd.hubMock') === '1';
  } catch {
    return false;
  }
}

/** One `/api` call through the shell. Rejects with the hub's `{error}`. */
export const hubCall = <T>(method: Method, path: string, body?: unknown): Promise<T> =>
  HUB_MOCK
    ? import('./hubMock').then((m) => m.mockHubCall<T>(method, path, body, shellHubCall))
    : shellHubCall<T>(method, path, body);

const q = (params: Record<string, string | number | undefined>) =>
  Object.entries(params)
    .filter(([, v]) => v !== undefined)
    .map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`)
    .join('&');

// ---------- library reads (hub when up, read-only DB when down) ----------

/** A folder. With the hub up this also indexes what's new (S3: index on
 *  open); down, it lists what library.db already knows. */
export async function listFolder(dir: string, hubUp: boolean): Promise<FolderListing> {
  if (hubUp) {
    try {
      return await hubCall<FolderListing>('GET', `/api/library/list?${q({ dir })}`);
    } catch (e) {
      console.warn('hub list failed, reading library.db:', e);
    }
  }
  return call<FolderListing>('library_dir', { dir });
}

export const libraryRoots = () => call<Root[]>('library_roots');
/** Every folder and media file below one root, relative to it (the root is
 *  `""` in `dirs`): from disk, so never-opened folders count, hub up or down. */
export type RootNames = { root: string; dirs: string[]; files: string[] };
export const libraryNames = () => call<RootNames[]>('library_names');
export const libraryRecord = (id: string) => call<RenderRecord>('library_record', { id });
export const libraryTags = () => call<Record<string, number>>('library_tags');
/** Items for many paths (deck slots): indexed rows, else bare `{path, name}`;
 *  `exists` says whether the file is on disk. */
export const libraryItems = (paths: string[]) =>
  call<(Partial<LibraryItem> & { path: string; exists: boolean })[]>('library_items', { paths });
/** Hand a library file or folder to the OS: its default app (a folder: the
 *  file browser), or with `reveal` the file browser with it selected. */
export const openInOs = (path: string, reveal = false) => call<null>('library_open', { path, reveal });

// ---------- library writes (hub only) ----------

export const indexFolder = (path: string, deep: boolean) =>
  hubCall<{ dir: string; files: number; queued: number; pending: number }>('POST', '/api/library/index', {
    path,
    deep,
  });
/** Index these files now, each with a thumbnail; resolves how many have one. */
export const indexPaths = (paths: string[]) =>
  hubCall<{ thumbs: number }>('POST', '/api/library/index', { paths }).then((r) => r.thumbs);
export type LabelPatch = {
  score?: number | null;
  tags?: string[];
  add_tags?: string[];
  remove_tags?: string[];
  notes?: string | null;
};
export const labelRenders = (refs: { ids?: string[]; paths?: string[] }, patch: LabelPatch) =>
  hubCall<{ renders: unknown[] }>('POST', '/api/library/label', { ...refs, ...patch });
export const moveFiles = (paths: string[], dest: string) =>
  hubCall<{ moved: unknown[] }>('POST', '/api/library/move', { paths, dest });
/** Soft delete (the hub's 30-min trash). `siblings` (default) also takes the same render's
 *  same-stem files beside each one (a render's mp4 with its .mov); false deletes exactly `paths`. */
export const deleteFiles = (paths: string[], siblings = true) =>
  hubCall<unknown>('POST', '/api/library/delete', { paths, siblings });
/** Delete (to the trash) every file in `dir` scored minScore ≤ score ≤ maxScore; unrated files never. */
export const deleteScored = (dir: string, minScore: number, maxScore: number, dryRun = false) =>
  hubCall<{ deleted?: string[]; would_delete?: string[]; count?: number }>('POST', '/api/library/delete_scored', {
    dir,
    min_score: minScore,
    max_score: maxScore,
    dry_run: dryRun,
  });
export const addRoot = (path: string) => hubCall<{ path: string; roots: Root[] }>('POST', '/api/roots', { path });
export const removeRoot = (path: string) => hubCall<{ roots: Root[] }>('POST', '/api/roots/remove', { path });

// ---------- selection (L5), jobs, spend ----------

export const getSelection = () => hubCall<Selection>('GET', '/api/selection');
export const putSelection = (patch: Partial<Selection>) => hubCall<Selection>('PUT', '/api/selection', patch);
/** Long-poll: resolves when the job set changed since `version` (or after `wait` s). */
export const jobsFeed = (version?: number, wait = 20) =>
  hubCall<JobsFeed>('GET', `/api/jobs?${q({ version, wait: version === undefined ? 0 : wait, limit: 60 })}`);

// ---------- rendering (H2: every render is a non-blocking job) ----------

/** The render-tracked tools `/api/render` runs. */
export type RenderTool = 'texture_flow' | 'nano_banana' | 'kling_v25_image_to_video' | 'make_playable';
type StartedJob = { job: string; status: string; dest: string | null; eta_s: number | null; note?: string };
export type Estimate = { tool: string; usd: number; spend: Spend };

/** Start `count` jobs of `tool` (each its own seed unless `args.seed` is set),
 *  on `project` if given (the setup wizard's own show), else the open show. */
export const startRender = (tool: RenderTool, args: Record<string, unknown>, count = 1, project?: string | null) =>
  hubCall<{ jobs: StartedJob[] }>('POST', '/api/render', { tool, args, count, project });
export const estimateRender = (tool: RenderTool, args: Record<string, unknown>, count = 1) =>
  hubCall<Estimate>('POST', '/api/estimate', { tool, args, count });
export const cancelJob = (job: string) => hubCall<unknown>('POST', '/api/jobs/cancel', { job });

// ---------- the TextureFlow render queue (hub lanes per backend) ----------

export const tfBackends = () => hubCall<TfBackends>('GET', '/api/tf/backends');
export const tfQueue = () => hubCall<TfQueue>('GET', '/api/tf/queue');
/** Start the desktop's job service (the hub runs `textureflow-ctl start` over SSH). */
export const tfLocalStart = () => hubCall<LocalLane>('POST', '/api/tf/local', { action: 'start' });
/** How many Modal GPUs may render at once; lowering it never cancels a running job. */
export const tfModalSlots = (slots: number) => hubCall<ModalLane>('POST', '/api/tf/modal', { slots });
/** The queued jobs of one lane in their new order. */
export const reorderJobs = (backend: TfBackend, order: string[]) =>
  hubCall<{ order: string[] }>('POST', '/api/jobs/reorder', { backend, order });
/** A queued, unpinned job changes lane (appended at its end). */
export const moveJob = (job: string, backend: TfBackend) => hubCall<Job>('POST', '/api/jobs/move', { job, backend });

export type Recipe = {
  name: string;
  when_to_use?: string;
  look?: string;
  images?: number;
  preview?: string | null;
};
export const listRecipes = () => hubCall<{ root: string; recipes: Recipe[] }>('GET', '/api/recipes');
/** One recipe in full: `args` are the TextureFlow settings it renders with by default. */
export const getRecipe = (name: string) =>
  hubCall<{ name: string; args?: Record<string, unknown> }>('GET', `/api/recipes?name=${encodeURIComponent(name)}`);

/** One TextureFlow arg as the endpoint publishes it (textureflow-lab `tflab/spec.yaml`). */
export type TfParam = {
  type?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  step?: number;
  choices?: string[];
  /** What a choice looks like, per choice (not every choice has one). */
  choice_notes?: Record<string, string>;
  label?: string;
  description?: string;
};
/** The spec `texture_flow` was built from (the hub's cache of the app's `spec()`, else its snapshot). */
export type TfSpec = { app: string | null; version: string; source: string; parameters: Record<string, TfParam> };
export const getTextureflowSpec = () => hubCall<TfSpec>('GET', '/api/textureflow/spec');

// ---------- media URLs ----------

/** A URL the page can load an absolute library path from (thumbnail, mp4). */
export function mediaUrl(path: string): string {
  if (IN_TAURI) return convertFileSrc(path);
  return `/__shell/file?path=${encodeURIComponent(path)}`;
}
