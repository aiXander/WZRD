// The show-setup wizard's state (docs/TODO/show-setup.md, W1).
//
// The wizard works on its *own* show (`project`, default = the open one) and
// passes `project=` on every hub call (G1) — the engine keeps playing the open
// show meanwhile. What a step computed but hasn't pinned yet (the last surface
// run, the last region extract and its hand edits, ids, labels, the prompt
// being edited) lives here per show, and is saved with the show
// (`<project>/.wzrd/setup.json`, hub tool `setup_state`; persistence at the
// bottom): closing the wizard or the app, or coming back days later, picks up
// where you were. Pinned assets are the hub's (`<project>/assets.json`).

import { create } from 'zustand';
import { runTool, type DepthDials, type RectifyResult, type RegionsResult } from '../api/project';
import { hubUp, showName, useHub } from './hub';
import { settleCommits } from './sceneCommit';
import { useStore } from './store';

export type SetupStep = 'show' | 'photos' | 'surface' | 'segmentation' | 'regions' | 'depth';
export const SETUP_STEPS: { id: SetupStep; label: string }[] = [
  { id: 'show', label: 'Show' },
  { id: 'photos', label: 'Photos' },
  { id: 'surface', label: 'Surface' },
  { id: 'segmentation', label: 'Segmentation' },
  { id: 'regions', label: 'Regions' },
  { id: 'depth', label: 'Depth' },
];

/** The detection + darken knobs of `rectify_surface` (factory defaults = the
 *  tool's own, wzrd_mcp/tools.py::rectify_surface; the operator can save their
 *  own as this machine's default, `saveSurfaceDefaults`). */
export type SurfaceSettings = {
  margin: number;
  min_projection_fraction: number;
  max_brightness: number;
  detail_boost: number;
  chroma_correction: number;
  gradient_source: number;
};
export const SURFACE_FACTORY: SurfaceSettings = {
  margin: 0,
  min_projection_fraction: 0.1,
  max_brightness: 0.2,
  detail_boost: 1.15,
  chroma_correction: 0.5,
  gradient_source: 0.5,
};

export type Corners = [number, number][];

export type SurfaceDraft = {
  settings: SurfaceSettings;
  /** How the photo becomes the canvas: find the projector's lit throw in it
   *  (corners = a free quad), or crop a canvas-shaped rectangle out of it (a
   *  photo with no throw). */
  framing: 'detect' | 'crop';
  /** The quad on the photo (normalised, TL TR BR BL), or null = none drawn yet.
   *  In crop framing it is in the *levelled view* (the photo turned by `tilt`
   *  and zoomed to fill): `viewToPhoto` gives the quad `rectify_surface` gets. */
  corners: Corners | null;
  /** Crop framing only: degrees the photo is turned counter-clockwise to level it. */
  tilt?: number;
  /** Crop framing only: the shape of the crop. `rect` = a canvas-shaped rectangle (default);
   *  `skew` = that rectangle pinched by `keystone` (perspective correction); `free` = four
   *  free corners (stretched to the canvas, no tilt). */
  cropShape?: 'rect' | 'skew' | 'free';
  /** `skew` only: [top vs bottom, right vs left] pinch, ±KEYSTONE_MAX (QuadEditor `applyKeystone`). */
  keystone?: [number, number];
  /** True once a handle was moved: Run sends `corners`; false = auto-detect. */
  manual: boolean;
  /** The run on screen (fresh or a trial loaded back). */
  run: RectifyResult | null;
  /** `tweakKey` of the settings + corners that made `run`: a mismatch = tweaks not run yet. */
  runKey?: string | null;
  /** The photo the corners belong to (a new photo drops them). */
  litPath: string | null;
  /** Use the ambient photo too (aligns + darkens with it); absent = yes. */
  useAmbient?: boolean;
};

export type RegionsSettings = {
  max_colors: number;
  min_area_fraction: number;
  delta_e_threshold: number;
  background_threshold: number;
  merge_same_color: boolean;
};
export const REGIONS_DEFAULTS: RegionsSettings = {
  max_colors: 8,
  min_area_fraction: 0.01,
  delta_e_threshold: 5,
  background_threshold: 15,
  merge_same_color: true,
};

/** What an undo of a hand edit (merge, fill…) goes back to. */
export type RegionsSnapshot = { result: RegionsResult; ids: string[]; labels: string[] };

/** What the show's current pack holds, to tell whether the screen differs from it. */
export type RegionsOrigin = {
  pack: string;
  result: RegionsResult;
  ids: string[];
  labels: string[];
  surface: string | null;
  packName: string;
};

export type RegionsDraft = {
  settings: RegionsSettings;
  /** On screen: the saved pack's regions or the last extract, with any hand edits applied. */
  result: RegionsResult | null;
  /** The saved pack this draft started from (or built last); null = none known. */
  origin: RegionsOrigin | null;
  /** A new map was pinned and nothing has been extracted from it yet. */
  newMap: boolean;
  /** The states before each hand edit since that extract, oldest first. */
  undo: RegionsSnapshot[];
  /** `tweakKey` of the settings + inputs that made `result`: a mismatch = tweaks not extracted yet. */
  resultKey?: string | null;
  segmentation: string | null;
  surface: string | null;
  /** Parallel to `result.regions`. */
  ids: string[];
  labels: string[];
  packName: string;
  built: { pack_dir: string; region_count: number; note?: string; scene_json?: string } | null;
};

export type SegDraft = {
  /** `${scope}:${name}` of the template the text was forked from. */
  from: string | null;
  text: string | null;
  nRegions: number;
  count: number;
  resolution: '1K' | '2K';
  thinking: 'minimal' | 'medium';
  input: string | null;
  /** The result tile chosen to lock in; null = the pinned map. */
  picked: string | null;
};
const SEG_DEFAULTS: SegDraft = {
  from: null,
  text: null,
  nRegions: 6,
  count: 4,
  resolution: '1K',
  thinking: 'medium',
  input: null,
  picked: null,
};

type SetupState = {
  open: boolean;
  /** The show this wizard works on; null = none yet (a new show being made). */
  project: string | null;
  step: SetupStep;
  /** Show step opens on the "new show" form. */
  newShow: boolean;
  /** New show was asked for while the open show holds an edit that isn't on disk. */
  unsavedPrompt: boolean;
  surface: Record<string, SurfaceDraft>;
  /** What a show's Surface step starts with: the operator's saved default, else the factory one. */
  surfaceDefaults: SurfaceSettings;
  /** Lock-in's alignment clip: on/off and which maps (null = the hub's defaults). Per machine. */
  alignment: AlignmentChoice;
  regions: Record<string, RegionsDraft>;
  seg: Record<string, SegDraft>;
  /** Per show: the show whose decks come in when its pack is built ("Decks from"). */
  decksFrom: Record<string, string>;
  /** Per show: its saved drafts are being read (`loading`) or are in (`ready`). */
  restored: Record<string, 'loading' | 'ready'>;
  /** The Depth step's unsaved dials, per show (null/absent = what the show has saved). */
  depthDraft: Record<string, DepthDials>;
};

export type AlignmentChoice = { on: boolean; maps: string[] | null };
const ALIGNMENT_KEY = 'wzrd.setup.alignmentClip';

function loadAlignmentChoice(): AlignmentChoice {
  try {
    const v = JSON.parse(localStorage.getItem(ALIGNMENT_KEY) ?? 'null');
    if (v && typeof v.on === 'boolean') return { on: v.on, maps: Array.isArray(v.maps) ? v.maps.filter((m: unknown) => typeof m === 'string') : null };
  } catch {
    /* defaults */
  }
  return { on: true, maps: null };
}

const DECKS_FROM_KEY = 'wzrd.setup.decksFrom';

function loadDecksFrom(): Record<string, string> {
  try {
    const v = JSON.parse(localStorage.getItem(DECKS_FROM_KEY) ?? '{}');
    return v && typeof v === 'object' ? v : {};
  } catch {
    return {};
  }
}

/** Which show's decks `project` takes in at its next build (null = none). */
export function setDecksFrom(project: string, from: string | null) {
  const { [project]: _old, ...rest } = useSetup.getState().decksFrom;
  const next = from ? { ...rest, [project]: from } : rest;
  useSetup.setState({ decksFrom: next });
  try {
    localStorage.setItem(DECKS_FROM_KEY, JSON.stringify(next));
  } catch {
    /* storage unavailable: still applies for this session */
  }
}

export function setAlignmentChoice(patch: Partial<AlignmentChoice>) {
  const next = { ...useSetup.getState().alignment, ...patch };
  useSetup.setState({ alignment: next });
  try {
    localStorage.setItem(ALIGNMENT_KEY, JSON.stringify(next));
  } catch {
    /* storage unavailable: still applies for this session */
  }
}

// The operator's own Surface defaults: per machine, in the webview's storage.
const SURFACE_DEFAULTS_KEY = 'wzrd.setup.surfaceDefaults';

export const useSetup = create<SetupState>(() => ({
  open: false,
  project: null,
  step: 'show',
  newShow: false,
  unsavedPrompt: false,
  surface: {},
  surfaceDefaults: loadSurfaceDefaults(),
  alignment: loadAlignmentChoice(),
  decksFrom: loadDecksFrom(),
  regions: {},
  seg: {},
  restored: {},
  depthDraft: {},
}));

export function openSetup(opts: { project?: string | null; step?: SetupStep; newShow?: boolean } = {}) {
  const project = opts.newShow ? null : opts.project ?? showName();
  const prev = useSetup.getState();
  useSetup.setState({
    open: true,
    project,
    newShow: !!opts.newShow || !project,
    // Reopening on the same show resumes where you were; another show starts at Show.
    step: opts.newShow || !project ? 'show' : opts.step ?? (prev.project === project ? prev.step : 'show'),
  });
  // No step asked for and none from this session: resume the show's saved one.
  if (project && !opts.newShow) void restoreSetup(project, !opts.step && prev.project !== project);
}

/** "New show": the show on the wall autosaves, so all that can be unsaved is an
 *  edit still in flight (settled here) or one the engine refused, which never
 *  reaches disk by design. Only that one is worth asking about. */
export async function startNewShow() {
  await settleCommits();
  if (useStore.getState().sceneDirty) useSetup.setState({ unsavedPrompt: true });
  else openSetup({ newShow: true });
}
export const answerUnsavedPrompt = (proceed: boolean) => {
  useSetup.setState({ unsavedPrompt: false });
  if (proceed) openSetup({ newShow: true });
};

export const closeSetup = () => useSetup.setState({ open: false });
/** The Depth step's dials as they are dragged; null drops the draft (saved, or a new crop). */
export const setDepthDraft = (project: string, dials: DepthDials | null) =>
  useSetup.setState((s) => {
    const { [project]: _old, ...rest } = s.depthDraft;
    return { depthDraft: dials ? { ...rest, [project]: dials } : rest };
  });
export const setSetupStep = (step: SetupStep) => useSetup.setState({ step });
/** A step's lock-in button is done: on to the next step. */
export const nextSetupStep = () =>
  useSetup.setState((s) => {
    const i = SETUP_STEPS.findIndex((x) => x.id === s.step);
    return { step: SETUP_STEPS[Math.min(i + 1, SETUP_STEPS.length - 1)].id };
  });
export const setSetupProject = (project: string) => {
  useSetup.setState({ project, newShow: false });
  void restoreSetup(project);
};

// ---------- per-show drafts ----------

// Constant empties, so a selector over a show with no draft yet returns the
// same object every time (the surface one is rebuilt only when the saved default changes).
let emptySurface: SurfaceDraft | null = null;

export function surfaceDraft(s: SetupState, project: string): SurfaceDraft {
  const d = s.surface[project];
  if (d) return d;
  if (emptySurface?.settings !== s.surfaceDefaults)
    emptySurface = { settings: s.surfaceDefaults, framing: 'detect', corners: null, tilt: 0, manual: false, run: null, litPath: null };
  return emptySurface;
}

function loadSurfaceDefaults(): SurfaceSettings {
  try {
    const saved = JSON.parse(localStorage.getItem(SURFACE_DEFAULTS_KEY) ?? 'null');
    if (!saved || typeof saved !== 'object') return SURFACE_FACTORY;
    const out = { ...SURFACE_FACTORY };
    for (const k of Object.keys(out) as (keyof SurfaceSettings)[]) if (typeof saved[k] === 'number') out[k] = saved[k];
    return out;
  } catch {
    return SURFACE_FACTORY;
  }
}

/** Make `settings` what every show's Surface step starts with (null = back to the factory ones). */
export function saveSurfaceDefaults(settings: SurfaceSettings | null) {
  try {
    if (settings) localStorage.setItem(SURFACE_DEFAULTS_KEY, JSON.stringify(settings));
    else localStorage.removeItem(SURFACE_DEFAULTS_KEY);
  } catch {
    /* storage unavailable: still applies for this session */
  }
  useSetup.setState({ surfaceDefaults: settings ? { ...settings } : SURFACE_FACTORY });
}

export const sameSurfaceSettings = (a: SurfaceSettings, b: SurfaceSettings) =>
  (Object.keys(a) as (keyof SurfaceSettings)[]).every((k) => a[k] === b[k]);
export function patchSurface(project: string, patch: Partial<SurfaceDraft>) {
  useSetup.setState((s) => ({ surface: { ...s.surface, [project]: { ...surfaceDraft(s, project), ...patch } } }));
}

const EMPTY_REGIONS: RegionsDraft = {
  settings: REGIONS_DEFAULTS,
  result: null,
  origin: null,
  newMap: false,
  undo: [],
  segmentation: null,
  surface: null,
  ids: [],
  labels: [],
  packName: '',
  built: null,
};

export function regionsDraft(s: SetupState, project: string): RegionsDraft {
  return s.regions[project] ?? EMPTY_REGIONS;
}
export function patchRegions(project: string, patch: Partial<RegionsDraft>) {
  useSetup.setState((s) => ({ regions: { ...s.regions, [project]: { ...regionsDraft(s, project), ...patch } } }));
}

export function segDraft(s: SetupState, project: string): SegDraft {
  return s.seg[project] ?? SEG_DEFAULTS;
}
export function patchSeg(project: string, patch: Partial<SegDraft>) {
  useSetup.setState((s) => ({ seg: { ...s.seg, [project]: { ...segDraft(s, project), ...patch } } }));
}

/** A region id the engine and the pack accept: lowercase slug. */
export function slugId(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 48);
}

// ---------- saved with the show ----------
//
// Each show's drafts go to `<project>/.wzrd/setup.json` (debounced) and come
// back the first time the wizard touches that show in a session. A draft
// already in memory wins: it's newer. Whatever points at a file that's gone
// (trashed run, deleted crop) is dropped on the way in, so a step falls back
// to its pinned assets and the saved pack, never to broken images.

type SavedSetup = { v: 1; step?: SetupStep; surface?: SurfaceDraft; regions?: RegionsDraft; seg?: SegDraft };
/** Per show: the step the wizard was last on, saved with the drafts. */
const lastStep = new Map<string, SetupStep>();
const SAVE_DELAY_MS = 600;
const saveTimers = new Map<string, number>();

async function restoreSetup(project: string, resumeStep = false) {
  if (useSetup.getState().restored[project]) return;
  const mark = (v: 'loading' | 'ready') => useSetup.setState((s) => ({ restored: { ...s.restored, [project]: v } }));
  mark('loading');
  try {
    const r = await runTool<{ state: SavedSetup | null; missing: string[] }>('setup_state', { project });
    const saved = r.state;
    if (saved?.v === 1) {
      if (saved.step && SETUP_STEPS.some((x) => x.id === saved.step)) {
        lastStep.set(project, saved.step);
        // Only if nothing moved meanwhile: still on this show, still on the step it opened on.
        const s = useSetup.getState();
        if (resumeStep && s.open && s.project === project && !s.newShow && s.step === 'show') useSetup.setState({ step: saved.step });
      }
      const gone = new Set(r.missing);
      const fine = (v: unknown) => !pathsIn(v).some((p) => gone.has(p));
      useSetup.setState((s) => ({
        surface: s.surface[project] || !saved.surface ? s.surface : { ...s.surface, [project]: cleanSurface(saved.surface, fine) },
        regions: s.regions[project] || !saved.regions ? s.regions : { ...s.regions, [project]: cleanRegions(saved.regions, fine) },
        seg: s.seg[project] || !saved.seg ? s.seg : { ...s.seg, [project]: cleanSeg(saved.seg, fine) },
      }));
    }
  } catch (e) {
    console.warn('setup state', e);
    // The hub went away mid-read: the saved file is fine, just unread. Marking
    // it ready would let the next edit save over it with this session's
    // partial drafts, so read it again once the hub is back.
    if (!hubUp()) {
      useSetup.setState((s) => {
        const { [project]: _, ...rest } = s.restored;
        return { restored: rest };
      });
      retryWhenHubUp(project, resumeStep);
      return;
    }
    // An older hub without the tool, or an unreadable file: start fresh, still save.
  }
  mark('ready');
}

const retrying = new Set<string>();
function retryWhenHubUp(project: string, resumeStep: boolean) {
  if (retrying.has(project)) return;
  retrying.add(project);
  const unsub = useHub.subscribe((h) => {
    if (h.status?.state !== 'up') return;
    unsub();
    retrying.delete(project);
    void restoreSetup(project, resumeStep);
  });
}

function pathsIn(v: unknown, out: string[] = []): string[] {
  if (typeof v === 'string') out.push(v);
  else if (Array.isArray(v)) v.forEach((x) => pathsIn(x, out));
  else if (v && typeof v === 'object') Object.values(v).forEach((x) => pathsIn(x, out));
  return out;
}

const cleanSurface = (d: SurfaceDraft, fine: (v: unknown) => boolean): SurfaceDraft => ({
  ...d,
  run: d.run && fine(d.run) ? d.run : null,
  litPath: d.litPath && fine(d.litPath) ? d.litPath : null,
});

function cleanRegions(d: RegionsDraft, fine: (v: unknown) => boolean): RegionsDraft {
  const ok = { ...EMPTY_REGIONS, ...d };
  if (!ok.result || !fine(ok.result)) return { ...ok, result: null, undo: [], resultKey: null, origin: ok.origin && fine(ok.origin) ? ok.origin : null };
  // Undo keeps the newest steps whose files are all still there.
  let keep = ok.undo.length;
  while (keep > 0 && fine(ok.undo[keep - 1])) keep--;
  const origin = ok.origin && fine(ok.origin) ? ok.origin : null;
  // "Unchanged since the build" compares result objects by identity: JSON
  // gave each its own copy, so the ones equal to the saved pack's become it again.
  const same = (r: RegionsResult) => (origin && JSON.stringify(r) === JSON.stringify(origin.result) ? origin.result : r);
  return {
    ...ok,
    result: same(ok.result),
    undo: ok.undo.slice(keep).map((u) => ({ ...u, result: same(u.result) })),
    origin,
    segmentation: ok.segmentation && fine(ok.segmentation) ? ok.segmentation : null,
    surface: ok.surface && fine(ok.surface) ? ok.surface : null,
  };
}

const cleanSeg = (d: SegDraft, fine: (v: unknown) => boolean): SegDraft => ({
  ...SEG_DEFAULTS,
  ...d,
  input: d.input && fine(d.input) ? d.input : null,
  picked: d.picked && fine(d.picked) ? d.picked : null,
});

function scheduleSave(project: string) {
  window.clearTimeout(saveTimers.get(project));
  saveTimers.set(
    project,
    window.setTimeout(() => {
      saveTimers.delete(project);
      const s = useSetup.getState();
      const state: SavedSetup = { v: 1, step: lastStep.get(project), surface: s.surface[project], regions: s.regions[project], seg: s.seg[project] };
      runTool('setup_state', { project, state }).catch((e) => console.warn('setup state save', e));
    }, SAVE_DELAY_MS)
  );
}

// Save a show's drafts whenever they change, once they've been restored
// (saving before that would overwrite the file with an empty draft).
useSetup.subscribe((s, prev) => {
  if (s.project && !s.newShow && s.step !== lastStep.get(s.project) && (s.step !== prev.step || s.project !== prev.project)) {
    lastStep.set(s.project, s.step);
    if (s.restored[s.project] === 'ready') scheduleSave(s.project);
  }
  for (const project of Object.keys(s.restored)) {
    if (s.restored[project] !== 'ready') continue;
    if (s.surface[project] !== prev.surface[project] || s.regions[project] !== prev.regions[project] || s.seg[project] !== prev.seg[project])
      scheduleSave(project);
  }
});
