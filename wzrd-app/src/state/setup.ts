// The show-setup wizard's state (docs/TODO/show-setup.md, W1).
//
// The wizard works on its *own* show (`project`, default = the open one) and
// passes `project=` on every hub call (G1) — the engine keeps playing the open
// show meanwhile. What a step computed but hasn't pinned yet (the last surface
// run, the last region extract, the prompt being edited) lives here per show,
// so jumping between steps — or closing and reopening the wizard — keeps it.
// Everything durable is the hub's: pinned assets in `<project>/assets.json`,
// files in the show's folders.

import { create } from 'zustand';
import type { RectifyResult, RegionsResult } from '../api/project';
import { showName } from './hub';
import { settleCommits } from './sceneCommit';
import { useStore } from './store';

export type SetupStep = 'show' | 'photos' | 'surface' | 'segmentation' | 'regions';
export const SETUP_STEPS: { id: SetupStep; label: string }[] = [
  { id: 'show', label: 'Show' },
  { id: 'photos', label: 'Photos' },
  { id: 'surface', label: 'Surface' },
  { id: 'segmentation', label: 'Segmentation' },
  { id: 'regions', label: 'Regions' },
];

/** The detection + darken knobs of `rectify_surface` (defaults = the tool's
 *  own, wzrd_mcp/tools.py::rectify_surface). */
export type SurfaceSettings = {
  margin: number;
  min_projection_fraction: number;
  max_brightness: number;
  detail_boost: number;
  chroma_correction: number;
  gradient_source: number;
};
export const SURFACE_DEFAULTS: SurfaceSettings = {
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
  /** True once a handle was moved: Run sends `corners`; false = auto-detect. */
  manual: boolean;
  /** The run on screen (fresh or a trial loaded back). */
  run: RectifyResult | null;
  /** `tweakKey` of the settings + corners that made `run`: a mismatch = tweaks not run yet. */
  runKey?: string | null;
  /** The photo the corners belong to (a new photo drops them). */
  litPath: string | null;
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
  regions: Record<string, RegionsDraft>;
  seg: Record<string, SegDraft>;
};

export const useSetup = create<SetupState>(() => ({
  open: false,
  project: null,
  step: 'show',
  newShow: false,
  unsavedPrompt: false,
  surface: {},
  regions: {},
  seg: {},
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
export const setSetupStep = (step: SetupStep) => useSetup.setState({ step });
/** A step's lock-in button is done: on to the next step. */
export const nextSetupStep = () =>
  useSetup.setState((s) => {
    const i = SETUP_STEPS.findIndex((x) => x.id === s.step);
    return { step: SETUP_STEPS[Math.min(i + 1, SETUP_STEPS.length - 1)].id };
  });
export const setSetupProject = (project: string) => useSetup.setState({ project, newShow: false });

// ---------- per-show drafts ----------

// Constant empties, so a selector over a show with no draft yet returns the
// same object every time.
const EMPTY_SURFACE: SurfaceDraft = { settings: SURFACE_DEFAULTS, framing: 'detect', corners: null, tilt: 0, manual: false, run: null, litPath: null };

export function surfaceDraft(s: SetupState, project: string): SurfaceDraft {
  return s.surface[project] ?? EMPTY_SURFACE;
}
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
