// Show setup + project assets from the webview (docs/TODO/show-setup.md).
//
// Everything here is a hub `/api` call through the shell's `hub_call` proxy
// (src-tauri/src/hub.rs) — no new shell commands. The hub is the only writer
// of `<project>/assets.json`, the prompt files and the trash.

import { hubCall, type LibraryItem } from './hub';
import type { ClipFill } from '../state/clips';

const q = (params: Record<string, string | number | undefined | null>) =>
  Object.entries(params)
    .filter(([, v]) => v !== undefined && v !== null && v !== '')
    .map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`)
    .join('&');

// ---------- project info + named assets (contract A1) ----------

/** One named asset of a show (`<project>/assets.json`). */
export type Asset = {
  name: string;
  /** Absolute path, resolved (a moved file is followed by render id / fingerprint). */
  path: string;
  id: string | null;
  fp: string | null;
  kind: 'image' | 'video' | null;
  note: string;
  pinned: string;
  by: 'app' | 'agent';
  /** False when the file is gone and couldn't be followed. */
  exists: boolean;
};

/** The well-known asset names and what each is for (`assets.ROLES`). */
export type Roles = Record<string, string>;

export type ProjectInfo = {
  project: string;
  project_dir: string;
  exists: boolean;
  /** Locked canvas `[w, h]`, or null (a legacy show, or not locked yet). */
  canvas: [number, number] | null;
  /** How deck clips not made for this wall fill their frame (`state/clips.ts::ClipFill`). */
  clip_fill?: ClipFill;
  /** The folder map (G4): folder name → absolute path + what goes there. */
  layout: Record<string, { path: string; what: string }>;
  assets: Record<string, Asset>;
  roles: Roles;
  /** Canvas choices for a new show: aspect name → its 1K size. */
  canvases: { name: string; w: number; h: number }[];
  /** True once `scene.json` exists (the engine can open the show). */
  has_scene: boolean;
  scene_path: string;
  /** Folder name of the pack `scene.json` plays; null = no scene or no pack. */
  scene_pack?: string | null;
  existing_projects: string[];
};

export const projectInfo = (project?: string | null) =>
  hubCall<ProjectInfo>('GET', `/api/project?${q({ project })}`);

/** A region's mask + the show's surface cut to its placement box (the Render panel's auto-fill). */
export type RegionInputs = { region: string; source_box: number[]; mask: string; shape: string | null; shape_from: string | null };
export const regionInputs = (project: string, region: string) =>
  hubCall<RegionInputs>('GET', `/api/project/region_inputs?${q({ project, region })}`);

export const pinAsset = (project: string, name: string, path: string, note?: string) =>
  hubCall<{ assets: Record<string, Asset> }>('POST', '/api/project/assets', { project, name, path, note });
export const unpinAsset = (project: string, name: string) =>
  hubCall<{ assets: Record<string, Asset> }>('POST', '/api/project/assets', { project, name, path: null });

// ---------- any non-render tool, synchronously (G8) ----------

/** Run one MCP tool in the hub and get its JSON result. Render tools
 *  (nano_banana, texture_flow, kling_*, make_playable) go through `startRender`. */
export const runTool = <T = Record<string, any>>(tool: string, args: Record<string, unknown>) =>
  hubCall<T>('POST', '/api/tool', { tool, args });

/** After a step's lock-in: its folder keeps only what was locked in, the other
 *  trials go to the trash (hub tool `tidy_setup`). Never blocks the wizard: a
 *  failure is logged and the trials just stay. */
export async function tidySetup(project: string, step: 'surface' | 'segmentation'): Promise<void> {
  try {
    await runTool('tidy_setup', { project, step });
  } catch (e) {
    console.warn(`tidy ${step}`, e);
  }
}

/** Show setup's depth map of the locked crop: a background hub job (`estimate_depth`,
 *  `wzrd/depth.py`) that tunes the model's map with the show's depth dials, pins the show's
 *  `depth` + `relief` assets and adds both to the crop's packs when it lands. `unavailable`
 *  says why on a machine that can't run the model. */
export const startDepthMap = (project: string, image: string) =>
  hubCall<{ depth: string | null; job: string | null; unavailable?: string }>('POST', '/api/surface/depth', { project, image });

/** The depth dials (`wzrd/depth_tune.py`). `near` / `far`: offsets from the wall's plane in
 *  the model map's units, null = no cut. */
export type DepthDials = { near: number | null; far: number | null; flatten: number; detail: number; smooth: number };
type DepthLimits = Record<'flatten' | 'detail' | 'smooth', [number, number]>;
export type DepthPreview =
  | { ready: false; job: string | null }
  | {
      ready: true;
      dials: DepthDials;
      /** What the show has saved (the defaults before its first save). */
      saved: DepthDials;
      defaults: DepthDials;
      limits: DepthLimits;
      /** The show's maps were made by the tuning (false: a show from before it). */
      tuned: boolean;
      /** The range slider's ends, and how much surface sits at each offset between them (0..1). */
      domain: [number, number];
      histogram: number[];
      /** The shares of the frame the range cuts. */
      near_cut: number;
      far_cut: number;
      /** Data-URL pictures of the maps as `dials` make them. */
      depth: string;
      relief: string;
    };
/** The depth-tuning modal's pictures for `dials` (null: the show's saved ones), tens of ms.
 *  `ready: false` while the crop's depth job runs (`job`) or before the show has a depth map. */
export const depthPreview = (project: string, dials: DepthDials | null, relief: 'light' | 'signed') =>
  hubCall<DepthPreview>('POST', '/api/surface/depth/preview', { project, dials, relief });
/** Save the dials and remake the show's depth + relief maps from the model's map (`tune_depth`). */
export const tuneDepth = (project: string, dials: DepthDials) => runTool('tune_depth', { project, ...dials });

export type RectifyArgs = {
  project: string;
  lit_photo: string;
  ambient_photo?: string | null;
  /** Normalised [x, y] in the lit photo, TL, TR, BR, BL. Omit = auto-detect. */
  corners?: [number, number][] | null;
  margin?: number;
  min_projection_fraction?: number;
  max_brightness?: number;
  detail_boost?: number;
  chroma_correction?: number;
  gradient_source?: number;
};
export type RectifyResult = {
  run: string;
  surface_lit: string;
  surface: string;
  surface_ambient: string | null;
  corners: [number, number][];
  /** True when `corners` came from the caller, false = auto-detected. */
  manual_corners: boolean;
  /** The light finder's verdict on an auto-detected quad; null for manual corners. */
  detection?: LightFound | null;
  align: { method: string | null; confidence: number | null; num_inliers: number | null } | null;
  size: [number, number];
};
export const rectifySurface = (args: RectifyArgs) => runTool<RectifyResult>('rectify_surface', args);

/** What `snap_to_light` (and an auto-detected `rectify_surface` run) says about
 *  the projector's light it found (wzrd/throw.py). */
export type LightFound = {
  /** Normalised TL, TR, BR, BL; may lie a little outside 0-1 where the light runs off the photo. */
  corners: [number, number][];
  /** 0-1; below 0.4 the finder is unsure. 0 = nothing found near the given corners. */
  confidence: number;
  /** Operator-worded doubts, most important first. */
  warnings: string[];
  method: string;
  side_support: Record<'top' | 'right' | 'bottom' | 'left', number>;
};
export const LIGHT_UNSURE = 0.4;

/** `snap_to_light`: find the projector's light in the lit photo; with `corners`
 *  (a rough quad) the search stays near them and snaps them onto its edges. Writes nothing. */
export const snapToLight = (args: { lit_photo: string; corners?: [number, number][] | null; ambient_photo?: string | null }) =>
  runTool<LightFound>('snap_to_light', args);

/** `estimate_tilt`: degrees to rotate the photo counter-clockwise to level it,
 *  from its straight lines. `confidence` 0 = no estimate, < 0.25 a weak hint. */
type TiltEstimate = { angle: number; confidence: number; lines: number };
export const estimateTilt = (photo: string) => runTool<TiltEstimate>('estimate_tilt', { photo });

export type ExtractedRegion = {
  region_mask: string;
  region_crop_mask?: string;
  region_surface_image?: string;
  source_box: { x: number; y: number; width: number; height: number } | null;
  aspect_ratio?: string;
  color?: string;
  area_fraction?: number;
  /** After an edit: the mask this region was rewritten from (absent = untouched, or new). */
  was?: string;
};
export type RegionsResult = { regions: ExtractedRegion[]; regions_dir: string; metadata_path: string | null };
/** `load_pack_regions`: the show's current pack as an editable run. `pack` null = the show has none. */
export type PackRegions = RegionsResult & { pack: string | null; ids: string[]; labels: string[] };
/** `edit_regions`: `changed` false = nothing to do (no holes, one piece). */
export type RegionsEdit = RegionsResult & { changed: boolean };
/** `preview_fill_holes`: `image` is a data URL cut to the region, additions in white. */
export type FillPreview = { added_fraction: number; image: string };
/** `region_pieces`: every clickable piece of a run. `labels` is the canvas as
 *  base64(zlib(little-endian uint32)), 0 = nothing, k = blobs[k - 1]. */
export type RegionPiece = { region: string | null; area_fraction: number; box: [number, number, number, number]; seed: [number, number] };
export type RegionPieces = { width: number; height: number; blobs: RegionPiece[]; labels: string };
/** Settings of a `fill_holes` edit. */
export type FillSettings = { seal_gap: number; max_hole_fraction: number | null };

// ---------- prompt templates (contract P1) ----------

export type Prompt = {
  kind: string;
  name: string;
  scope: 'project' | 'wzrd';
  prompt: string;
  notes: string | null;
  updated: string | null;
  path: string;
};

export const listPrompts = (kind: string, project?: string | null) =>
  hubCall<{ prompts: Prompt[] }>('GET', `/api/prompts?${q({ kind, project })}`);
export const savePrompt = (p: {
  kind: string;
  name: string;
  prompt: string;
  scope: 'project' | 'wzrd';
  project?: string | null;
  notes?: string | null;
}) => hubCall<Prompt>('POST', '/api/prompts', p);

/** `{n_regions}` is the one placeholder (plain replace, prompts may hold braces). */
export const fillPrompt = (text: string, nRegions: number) => text.split('{n_regions}').join(String(nRegions));

// ---------- trash (contract T1) ----------

export type TrashItem = {
  id: string;
  /** Where it lived (and returns to on restore). */
  path: string;
  name: string;
  dir: string;
  render_id: string | null;
  size: number | null;
  /** Epoch seconds. */
  deleted: number;
  /** Epoch seconds when it's flushed for good. */
  expires: number;
  kind: LibraryItem['kind'];
  thumb: string | null;
};

export const trashList = () => hubCall<{ ttl_s: number; items: TrashItem[] }>('GET', '/api/trash');
export const trashRestore = (ids: string[]) =>
  hubCall<{ restored: { id: string; path: string }[]; errors: string[] }>('POST', '/api/trash/restore', { ids });
export const trashFlush = (ids?: string[]) => hubCall<{ flushed: number }>('POST', '/api/trash/flush', ids ? { ids } : {});
