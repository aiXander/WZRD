// Step 3 — Surface: `rectify_surface` on the lit photo (+ the ambient one if
// pinned). Finds the projector's throw, uses the quad you drag, or — for a
// photo with no throw in it, the only option when just Ambient is pinned —
// crops a canvas-shaped rectangle. The run writes three canvas-sized files
// into surfaces/ (`<run>_lit.png` = the crop, `<run>_surface.png` = the dark
// colour-corrected surface, `<run>_ambient.png`).
//
// The run on screen is the run in use: a fresh run is pinned right away,
// because the later steps read the pins and an unpinned re-run would silently
// feed them the previous crop. "Lock in this crop" re-pins it if
// anything moved those pins since, and moves on.
//
// Detection (wzrd/throw.py) reports how sure it is and why it doubts; for a hard
// photo the operator drags the corners roughly onto the light and "Snap to the
// light" (`snap_to_light`, app-only) pulls them onto its edges before the run.
//
// A crop can be levelled first: the Tilt slider turns the photo under the
// rectangle, Auto-level pre-fills it from the photo's straight lines
// (`estimate_tilt`, wzrd/level.py), and the run gets the turned rectangle as
// its quad, so `rectify_surface` itself is unchanged.

import { useEffect, useState } from 'react';
import { mediaUrl } from '../../api/hub';
import {
  LIGHT_UNSURE,
  estimateTilt,
  pinAsset,
  rectifySurface,
  snapToLight,
  startDepthMap,
  tidySetup,
  unpinAsset,
  type LightFound,
  type ProjectInfo,
  type RectifyResult,
} from '../../api/project';
import { startAlignmentClip } from '../../state/decks';
import { refreshJobs } from '../../state/hub';
import { AlignmentOptions } from './AlignmentOptions';
import { chosenMaps, loadedCatalog } from './alignmentCatalog';
import { refreshProjectInfo } from '../../state/projectAssets';
import {
  SURFACE_FACTORY,
  nextSetupStep,
  patchSeg,
  patchSurface,
  sameSurfaceSettings,
  saveSurfaceDefaults,
  surfaceDraft,
  useSetup,
  type SurfaceSettings,
} from '../../state/setup';
import { useStore } from '../../state/store';
import { Btn, Seg } from '../../ui/primitives';
import { Lightbox } from '../../ui/media/Lightbox';
import { MediaTile } from '../../ui/media/MediaTile';
import type { MediaRef } from '../../ui/media/types';
import { Check, Note, RetryBtn, SectionTitle, Slider, StepBody, StepCommit, TweakBox } from './common';
import { tweakKey } from './setupShared';
import { QuadEditor } from './QuadEditor';
import { DEFAULT_QUAD, KEYSTONE_MAX, applyKeystone, viewToPhoto } from './quadGeometry';
import { ProjectorBoxRow } from './ProjectorBoxRow';

/** The photo's width / height as the webview shows it (EXIF orientation applied), null while loading. */
function usePhotoAspect(path: string | undefined): number | null {
  const [aspect, setAspect] = useState<{ path: string; a: number } | null>(null);
  useEffect(() => {
    if (!path) return;
    const img = new Image();
    img.onload = () => setAspect({ path, a: img.naturalWidth / img.naturalHeight });
    img.src = mediaUrl(path);
    return () => {
      img.onload = null;
    };
  }, [path]);
  return aspect && aspect.path === path ? aspect.a : null;
}

/** The locked crop's depth map, in the background: Parallax and anything else that
 *  reads `sample_depth` use it once it lands (pinned as the `depth` asset). */
async function startDepth(project: string, crop: string) {
  const toast = useStore.getState().toast;
  try {
    const r = await startDepthMap(project, crop);
    if (r.unavailable) return toast(`No depth map: ${r.unavailable}`, 'info');
    refreshJobs();
    toast('Depth map computing in the background (a few minutes the first time on this machine)', 'info');
  } catch (e) {
    toast(`Depth map not started: ${e}`, 'warn');
  }
}

type Output = { role: 'surface_lit' | 'surface' | 'surface_ambient'; label: string; what: string; path: string };

function outputsOf(run: RectifyResult): Output[] {
  const out: Output[] = [
    { role: 'surface_lit', label: 'Lit', what: 'Shape input, segmentation input', path: run.surface_lit },
    { role: 'surface', label: 'Darkened', what: 'Colour-corrected — image_1, subtraction background', path: run.surface },
  ];
  if (run.surface_ambient) out.push({ role: 'surface_ambient', label: 'Ambient', what: 'The room-lit view, aligned', path: run.surface_ambient });
  return out;
}

/** The big "Lit" / "Darkened" tag on a result tile. */
function ViewLabel({ children }: { children: React.ReactNode }) {
  return <span className="text-[11px] font-semibold uppercase tracking-wider px-1.5 py-0.5 rounded bg-black/80 text-fg border border-line2">{children}</span>;
}

/** One `rectify_surface` setting as a panel slider; double-click resets to the machine's default. */
type SliderSpec = {
  key: keyof SurfaceSettings;
  label: string;
  min: number;
  max: number;
  step: number;
  hint: string;
  pct?: boolean;
  digits?: number;
};

const DETECT_SLIDERS: SliderSpec[] = [
  {
    key: 'margin',
    label: 'Margin',
    min: 0,
    max: 0.1,
    step: 0.0025,
    pct: true,
    digits: 3,
    hint: "Shrinks the detected quad by this much. 0 = the light's own edge (detection finds it to the pixel)",
  },
  {
    key: 'min_projection_fraction',
    label: 'Min. projection size',
    min: 0.05,
    max: 0.6,
    step: 0.01,
    pct: true,
    hint: 'The throw must cover at least this share of the photo — raise it if detection grabs a small bright spot',
  },
];

const DARKEN_SLIDERS: SliderSpec[] = [
  { key: 'max_brightness', label: 'Max brightness', min: 0.05, max: 0.6, step: 0.01, hint: 'Luminance ceiling of the dark surface (0–1)' },
  { key: 'detail_boost', label: 'Detail boost', min: 0.5, max: 2.5, step: 0.05, hint: '1 keeps the texture as it is, more sharpens it' },
  { key: 'chroma_correction', label: 'Chroma correction', min: 0, max: 1, step: 0.05, hint: '0 keeps the colours, 1 dims them with the brightness' },
  { key: 'gradient_source', label: 'Gradient source', min: 0, max: 1, step: 0.05, hint: '0 weights structural edges, 1 weights texture in dark areas' },
];

function SettingSlider({
  spec,
  settings,
  defaults,
  set,
}: {
  spec: SliderSpec;
  settings: SurfaceSettings;
  defaults: SurfaceSettings;
  set: (patch: Partial<SurfaceSettings>) => void;
}) {
  const { key, ...rest } = spec;
  return <Slider {...rest} value={settings[key]} def={defaults[key]} onChange={(v) => set({ [key]: v })} />;
}

/** The two Keystone sliders: [top vs bottom, right vs left] of `draft.keystone`. */
const KEYSTONE_AXES = [
  {
    label: 'Keystone ↕',
    plus: 'top',
    minus: 'bottom',
    verb: 'narrower',
    hint: 'Narrows the top edge (right) or the bottom edge (left). A tall building whose verticals lean in toward the top: narrow the top until they follow the grid. Double-click resets.',
  },
  {
    label: 'Keystone ↔',
    plus: 'right',
    minus: 'left',
    verb: 'shorter',
    hint: 'Shortens the right edge (right) or the left edge (left), for a wall shot at an angle. Double-click resets.',
  },
];

/** Free corners on the photo's own corners. */
const FULL_PHOTO: [number, number][] = [
  [0, 0],
  [1, 0],
  [1, 1],
  [0, 1],
];

/** How sure the light finder is about the quad on screen, and why it doubts. */
function FoundNote({ found }: { found: LightFound }) {
  const pct = `${Math.round(found.confidence * 100)} % sure`;
  if (found.confidence <= 0) return <Note tone="warn">{found.warnings[0] ?? "Couldn't find the light's edge near the corners."}</Note>;
  const unsure = found.confidence < LIGHT_UNSURE;
  const rest = unsure ? found.warnings.filter((w) => !w.startsWith('Not sure')) : found.warnings;
  return (
    <Note tone={unsure ? 'warn' : found.warnings.length ? 'info' : 'ok'}>
      <span className="font-medium">{unsure ? `Not sure this is the projector's light (${pct})` : `Found the light (${pct})`}</span>
      {unsure && <span>: check the corners, or drag them roughly onto the light and Snap to the light.</span>}
      {rest.map((w) => (
        <span key={w} className="block mt-0.5 text-fg2">
          {w}
        </span>
      ))}
    </Note>
  );
}

export function SurfaceStep({ info }: { info: ProjectInfo }) {
  const project = info.project;
  const draft = useSetup((s) => surfaceDraft(s, project));
  const { settings, corners, manual, run } = draft;
  const defaults = useSetup((s) => s.surfaceDefaults);
  const isDefault = sameSurfaceSettings(settings, defaults);
  const customDefaults = !sameSurfaceSettings(defaults, SURFACE_FACTORY);
  const tilt = draft.tilt ?? 0;
  const lit = info.assets.photo_lit;
  const ambient = info.assets.photo_ambient;
  // Only an ambient photo = no throw to find: that photo is what gets cropped.
  const photo = lit ?? ambient;
  const framing = lit ? draft.framing : 'crop';
  const crop = framing === 'crop';
  const canvas = info.canvas ?? [1920, 1080]; // rectify_surface's size for a legacy show
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [lb, setLb] = useState<number | null>(null);
  const aspect = usePhotoAspect(photo?.path);
  const [leveling, setLeveling] = useState(false);
  const [levelNote, setLevelNote] = useState<string | null>(null);
  /** The light finder's latest verdict on the quad on screen (a snap or an auto run). */
  const [found, setFound] = useState<LightFound | null>(null);
  const [snapping, setSnapping] = useState(false);
  const shape = draft.cropShape ?? 'rect';
  const keystone = draft.keystone ?? ([0, 0] as [number, number]);
  const freeCrop = crop && shape === 'free';
  /** Free corners sit on the photo as it is: no levelling. */
  const viewTilt = freeCrop ? 0 : tilt;
  /** The crop quad in the levelled view: the rectangle, pinched in Keystone. */
  const cropQuad = crop && shape === 'skew' && corners ? applyKeystone(corners, keystone) : corners;
  /** What a run with the current draft is keyed on (crop: the view quad + tilt). */
  const draftKey = crop ? tweakKey(settings, cropQuad, viewTilt) : tweakKey(settings, corners);

  // A different photo makes old corners meaningless.
  useEffect(() => {
    if (photo && draft.litPath !== photo.path) patchSurface(project, { litPath: photo.path, corners: null, tilt: 0, manual: false });
    setFound(null);
  }, [photo?.path]);

  // Free corners need a quad to drag (a rectangle crop fits one itself). Above
  // the no-photo return: a hook after it would change the hook count the
  // moment a photo gets pinned with this step open.
  useEffect(() => {
    if (freeCrop && !corners) patchSurface(project, { corners: FULL_PHOTO, manual: true });
  }, [freeCrop, corners]);

  const set = (patch: Partial<SurfaceSettings>) => patchSurface(project, { settings: { ...settings, ...patch } });
  const useAmbient = draft.useAmbient ?? true;

  /** Make a run the show's surface: the later steps read these pins. */
  const adopt = async (r: RectifyResult) => {
    try {
      for (const o of outputsOf(r)) await pinAsset(project, o.role, o.path);
      if (!r.surface_ambient && info.assets.surface_ambient) await unpinAsset(project, 'surface_ambient');
      patchSeg(project, { input: null, picked: null }); // Segmentation follows the new crop
      refreshProjectInfo(project);
    } catch (e) {
      useStore.getState().toast(`Pin failed: ${e}`, 'bad');
    }
  };

  const go = async () => {
    if (!photo) return;
    if (crop && viewTilt && !aspect) {
      setErr('The photo is still loading; try again in a moment.');
      return;
    }
    setBusy(true);
    setErr(null);
    try {
      const r = await rectifySurface({
        project,
        lit_photo: photo.path,
        ambient_photo: lit && useAmbient && ambient ? ambient.path : null,
        corners: crop && cropQuad ? viewToPhoto(cropQuad, viewTilt, aspect ?? 1) : manual && corners ? corners : null,
        ...settings,
      });
      patchSurface(
        project,
        crop
          ? { run: r, runKey: draftKey, manual: true, framing }
          : { run: r, runKey: tweakKey(settings, r.corners), corners: r.corners, manual: r.manual_corners, framing }
      );
      if (!crop && !r.manual_corners) setFound(r.detection ?? null);
      await adopt(r);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const outputs: Output[] = run ? outputsOf(run) : [];
  const refs: MediaRef[] = outputs.map((o) => ({ path: o.path, name: o.label, kind: 'image' }));
  const runPinned = outputs.length > 0 && outputs.every((o) => info.assets[o.role]?.path === o.path);
  const pinnedSurface = !!info.assets.surface_lit?.exists && !!info.assets.surface?.exists;
  const tweaked = !!run && !!draft.runKey && draft.runKey !== draftKey;

  // Pins, tidy, then two background jobs: a second click meanwhile would
  // queue the alignment clip and the depth run twice.
  const [locking, setLocking] = useState(false);
  const lockIn = async () => {
    if (locking) return;
    setLocking(true);
    try {
      if (run && !runPinned) {
        try {
          for (const o of outputs) await pinAsset(project, o.role, o.path);
          await refreshProjectInfo(project);
        } catch (e) {
          useStore.getState().toast(`Pin failed: ${e}`, 'bad');
          return;
        }
      }
      // Only the locked-in run stays in surfaces/: the other trials go to the trash.
      await tidySetup(project, 'surface');
      // In the background: the wizard moves on while the hub renders it.
      const crop = run?.surface_lit ?? info.assets.surface_lit?.path;
      const align = useSetup.getState().alignment;
      if (align.on && crop) void startAlignmentClip(info.project_dir, crop, chosenMaps(align, loadedCatalog()));
      if (crop) void startDepth(project, crop);
      nextSetupStep();
    } finally {
      setLocking(false);
    }
  };

  if (!photo) {
    return (
      <StepBody
        main={
          <>
            <Note tone="warn">Pin a photo in the Photos step first — this step crops and darkens it.</Note>
            <StepCommit label="Lock in this crop →" blocked="Add a photo in the Photos step first" onCommit={lockIn} />
          </>
        }
        side={<span className="text-[11px] text-fg3">Settings appear once there's a photo.</span>}
      />
    );
  }

  const setTilt = (t: number) => patchSurface(project, { tilt: Math.max(-10, Math.min(10, t)), manual: true });

  const autoLevel = async () => {
    setLeveling(true);
    setLevelNote(null);
    try {
      const e = await estimateTilt(photo.path);
      if (e.confidence <= 0) {
        setLevelNote('No clear straight lines in this photo: level it by eye with the slider and the grid.');
      } else {
        setTilt(e.angle);
        setLevelNote(
          e.confidence < 0.25
            ? `Weak guess (${e.angle.toFixed(2)}°): few lines agree, so check it against the grid.`
            : `Levelled from ${e.lines} lines (${e.angle.toFixed(2)}°). Check it against the grid.`
        );
      }
    } catch (e) {
      setLevelNote(`Auto-level failed: ${e}`);
    } finally {
      setLeveling(false);
    }
  };

  /** Pull the quad on screen onto the light's edges near it (no corners yet = find it anywhere). */
  const snap = async () => {
    if (!lit) return;
    setSnapping(true);
    setErr(null);
    try {
      const r = await snapToLight({ lit_photo: lit.path, corners, ambient_photo: useAmbient && ambient ? ambient.path : null });
      patchSurface(project, { corners: r.corners, manual: true });
      setFound(r);
    } catch (e) {
      setFound(null);
      setErr(String(e));
    } finally {
      setSnapping(false);
    }
  };

  /** Rectangle ↔ Keystone keep the rectangle; to Free, the quad on screen becomes four free
   *  corners on the photo (tilt baked in); back from Free, the largest rectangle that fits. */
  const setCropShape = (next: 'rect' | 'skew' | 'free') => {
    if (next === shape) return;
    if (next === 'free') {
      const q = cropQuad ? viewToPhoto(cropQuad, tilt, aspect ?? 1) : DEFAULT_QUAD;
      patchSurface(project, { cropShape: next, corners: q, tilt: 0, keystone: [0, 0], manual: true });
    } else if (shape === 'free') patchSurface(project, { cropShape: next, corners: null, keystone: [0, 0], manual: true });
    else patchSurface(project, { cropShape: next, keystone: [0, 0], manual: true });
  };
  const setKeystone = (k: [number, number]) =>
    patchSurface(project, { keystone: k.map((v) => Math.max(-KEYSTONE_MAX, Math.min(KEYSTONE_MAX, v))) as [number, number], manual: true });

  /** Back to detection: the last run's detected quad, if it had one. */
  const autoCorners = () => (run && !run.manual_corners && run.corners.length === 4 ? run.corners : null);

  const setFraming = (f: 'detect' | 'crop') => {
    if (f === framing) return;
    setFound(null);
    if (f === 'crop') patchSurface(project, { framing: f, corners: null, manual: true });
    else patchSurface(project, { framing: f, manual: false, corners: autoCorners() });
    setErr(null);
  };

  return (
    <StepBody
      main={
        <>
          <StepCommit
            label="Lock in this crop →"
            busy={busy || locking}
            busyLabel={locking ? 'Locking in…' : 'Running…'}
            blocked={run || pinnedSurface ? null : crop ? 'Place the rectangle, then ↻ Crop and darken' : '↻ Run it first (right panel)'}
            warn={tweaked ? 'Your latest tweaks aren\'t run yet: this locks in the result on screen' : null}
            locks={run ? <>run <b className="text-fg">{run.run}</b></> : 'the current surface'}
            onCommit={lockIn}
          />
          <TweakBox
            title={crop ? 'Photo: place the crop' : 'Lit photo: adjust the crop'}
            right={
              crop ? (
                <div className="flex items-center gap-1.5">
                  <span className="text-[10px] font-semibold tracking-wider text-fg3">
                    {freeCrop ? 'STRETCHED TO' : 'CANVAS SHAPE'} · {canvas[0]}×{canvas[1]}
                  </span>
                  <Btn
                    size="xs"
                    onClick={() => patchSurface(project, { corners: freeCrop ? FULL_PHOTO : null, manual: true })}
                    title={freeCrop ? 'Corners back on the corners of the photo' : 'The largest rectangle that fits the photo'}
                  >
                    Fit to photo
                  </Btn>
                </div>
              ) : (
              <div className="flex items-center gap-1.5">
                {lit && (
                  <Btn
                    size="xs"
                    onClick={snap}
                    disabled={snapping || busy}
                    title={
                      corners
                        ? "Pull the corners onto the edges of the projector's light near them. For a hard photo: drag them roughly into place first"
                        : "Find the projector's light and place the corners on it"
                    }
                  >
                    {snapping ? 'Snapping…' : 'Snap to the light'}
                  </Btn>
                )}
                <span className={'text-[10px] font-semibold tracking-wider ' + (manual ? 'text-amber' : 'text-fg3')}>
                  {manual ? 'MANUAL CORNERS' : corners ? 'AUTO-DETECTED' : 'AUTO-DETECT'}
                </span>
                {manual ? (
                  <Btn
                    size="xs"
                    onClick={() => patchSurface(project, { manual: false, corners: autoCorners() })}
                    title="Forget the hand-placed corners; the next run detects the throw itself"
                  >
                    Auto-detect
                  </Btn>
                ) : !corners ? (
                  <Btn size="xs" onClick={() => patchSurface(project, { corners: DEFAULT_QUAD, manual: true })} title="Place the four corners yourself">
                    Set corners by hand
                  </Btn>
                ) : null}
              </div>
              )
            }
          >
            {lit && (
              <Seg<'detect' | 'crop'>
                value={framing}
                onChange={setFraming}
                className="self-start"
                options={[
                  { id: 'detect', label: "Find the projector's light", title: 'The photo shows the projector throwing full white; the crop follows its outline' },
                  { id: 'crop', label: 'Crop a rectangle', title: 'No projector in the photo: place a rectangle by hand' },
                ]}
              />
            )}
            {crop && (
              <Seg<'rect' | 'skew' | 'free'>
                value={shape}
                onChange={setCropShape}
                className="self-start"
                options={[
                  { id: 'rect', label: 'Rectangle', title: "A straight rectangle in the canvas shape: nothing stretches" },
                  {
                    id: 'skew',
                    label: 'Keystone',
                    title: 'The canvas-shaped rectangle, pinched a little: straightens verticals that lean in (a tall building shot from below)',
                  },
                  { id: 'free', label: 'Free corners', title: 'Drag each corner anywhere: the quad is stretched to the canvas' },
                ]}
              />
            )}
            <QuadEditor
              path={photo.path}
              corners={corners}
              dim={busy}
              height="min(58vh, 720px)"
              lockAspect={crop && !freeCrop ? canvas[0] / canvas[1] : undefined}
              tilt={crop ? viewTilt : 0}
              keystone={crop && shape === 'skew' ? keystone : undefined}
              shadeOutside={crop}
              onChange={(c) => {
                patchSurface(project, { corners: c, manual: true });
                setFound(null);
              }}
            />
            {!crop && found && <FoundNote found={found} />}
            {crop && shape === 'skew' && (
              <div className="grid grid-cols-2 gap-4">
                {KEYSTONE_AXES.map((ax, i) => (
                  <Slider
                    key={ax.label}
                    label={ax.label}
                    value={keystone[i]}
                    min={-KEYSTONE_MAX}
                    max={KEYSTONE_MAX}
                    step={0.0025}
                    def={0}
                    format={(v) => (Math.abs(v) < 1e-4 ? '0' : `${(Math.abs(v) * 100).toFixed(1)} % ${v > 0 ? ax.plus : ax.minus} ${ax.verb}`)}
                    onChange={(v) => setKeystone(i === 0 ? [v, keystone[1]] : [keystone[0], v])}
                    hint={ax.hint}
                  />
                ))}
              </div>
            )}
            {crop && !freeCrop && (
              <div className="flex items-end gap-2">
                <div className="flex-1 min-w-0">
                  <Slider
                    label="Tilt"
                    value={tilt}
                    min={-10}
                    max={10}
                    step={0.05}
                    def={0}
                    format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(2)}°`}
                    onChange={setTilt}
                    hint="Turns the photo under the rectangle until its horizontal lines follow the grid (+ = counter-clockwise). Double-click resets."
                  />
                </div>
                <Btn size="xs" onClick={() => setTilt(tilt - 0.05)} title="Turn 0.05° clockwise">
                  −
                </Btn>
                <Btn size="xs" onClick={() => setTilt(tilt + 0.05)} title="Turn 0.05° counter-clockwise">
                  +
                </Btn>
                <Btn
                  size="xs"
                  onClick={autoLevel}
                  disabled={leveling}
                  title="Find the tilt from the photo's straight lines (gutters, cornices, window rows)"
                >
                  {leveling ? 'Levelling…' : 'Auto-level'}
                </Btn>
              </div>
            )}
            {crop && !freeCrop && levelNote && <p className="text-[10px] text-fg2">{levelNote}</p>}
            {crop && !freeCrop && aspect && (
              <ProjectorBoxRow
                corners={corners}
                photoAspect={aspect}
                canvasAspect={canvas[0] / canvas[1]}
                tilt={viewTilt}
                onChange={(c) => {
                  patchSurface(project, { corners: c, manual: true });
                  setFound(null);
                }}
              />
            )}
            <p className="text-[10px] text-fg3">
              {freeCrop
                ? 'Drag each corner onto the edge of what you want (⇧ = fine, loupe follows). Click a corner, then arrow keys nudge it by a pixel. The quad is stretched to the canvas shape, so keep it close to that shape.'
                : crop
                ? `Drag inside the rectangle to move it, a corner to resize it (⇧ = fine). It keeps the show's canvas shape, so nothing stretches. Arrow keys move it by a pixel. Tilt levels the photo: line a gutter or cornice up with the grid.${shape === 'skew' ? ' Keystone then pinches it: narrow the top until leaning verticals follow the grid.' : ''}`
                : "Drag a corner to correct the detection (⇧ = fine, loupe follows). Click a corner, then arrow keys nudge it by a pixel. Hard photo (lamps, dusk, a faint throw)? Drag the corners roughly onto the light, then Snap to the light. An ambient photo helps the most."}
            </p>
          </TweakBox>

          {err && (
            <Note tone="bad">
              {crop ? err : err.replace(/ — pass corners=.*$/, '.')}
              {!crop && (
                <div className="mt-1.5">
                  <Btn size="xs" onClick={() => setFraming('crop')}>
                    Crop a rectangle instead
                  </Btn>
                </div>
              )}
            </Note>
          )}

          {run && (
            <div className="flex flex-col gap-2">
              <SectionTitle right={<span className="text-[10px] text-fg3">Double-click to inspect</span>}>
                Result: run {run.run}
                {run.align?.method && (
                  <span className="ml-2 text-[10px] font-normal text-fg3">
                    ambient aligned · {run.align.method}
                    {run.align.confidence != null ? ` · ${(run.align.confidence * 100).toFixed(0)} %` : ''}
                  </span>
                )}
              </SectionTitle>
              <div className="grid grid-cols-3 gap-3">
                {outputs.map((o, i) => (
                  <div key={o.role} className="flex flex-col gap-1 min-w-0">
                    <MediaTile
                      media={refs[i]}
                      onClick={() => setLb(i)}
                      onOpen={() => setLb(i)}
                      badges={<ViewLabel>{o.label}</ViewLabel>}
                      showName={false}
                    />
                    <span className="text-[10px] text-fg3 truncate" title={o.what}>
                      {o.what}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {lb != null && (
            <Lightbox
              items={refs}
              index={lb}
              onIndex={setLb}
              onClose={() => setLb(null)}
              bigName
            />
          )}
        </>
      }
      retry={
        <RetryBtn
          label={crop ? (run ? 'Crop and darken again' : 'Crop and darken') : `${run ? 'Run again' : 'Run'}${manual ? ' with these corners' : ''}`}
          busy={busy}
          busyLabel="Running…"
          highlight={!(run || pinnedSurface) || tweaked}
          disabled={crop && !corners}
          onClick={go}
        />
      }
      side={
        <>
          {!crop && <span className="label">Detection</span>}
          {!crop && DETECT_SLIDERS.map((s) => <SettingSlider key={s.key} spec={s} settings={settings} defaults={defaults} set={set} />)}
          <span className={'label ' + (crop ? '' : 'pt-2 border-t border-line')}>Darken</span>
          {DARKEN_SLIDERS.map((s) => (
            <SettingSlider key={s.key} spec={s} settings={settings} defaults={defaults} set={set} />
          ))}
          <div className="flex items-center gap-2">
            <Btn size="xs" tone="ghost" onClick={() => set(defaults)} disabled={isDefault} title="Back to your default settings">
              Defaults
            </Btn>
            <span className="text-[10px] text-fg4">double-click a slider resets it</span>
          </div>
          <div className="flex items-center gap-2">
            <Btn
              size="xs"
              onClick={() => {
                saveSurfaceDefaults(settings);
                useStore.getState().toast('Saved: every show now starts with these Surface settings', 'ok');
              }}
              disabled={isDefault}
              title="Every show's Surface step starts with these settings from now on (this Mac)"
            >
              {isDefault ? '✓ These are the default' : 'Make these the default'}
            </Btn>
            {customDefaults && (
              <Btn size="xs" tone="ghost" onClick={() => saveSurfaceDefaults(null)} title="Forget your saved default; back to WZRD's built-in settings">
                Factory reset
              </Btn>
            )}
          </div>
          <AlignmentOptions lit={run?.surface_lit ?? info.assets.surface_lit?.path} dark={run?.surface ?? info.assets.surface?.path} />
          {lit && (
            <Check
              className="pt-2 border-t border-line"
              label="Use the ambient photo"
              hint={ambient ? 'Darken the room-lit view (aligned to the lit crop) instead of the lit crop.' : 'None pinned — the lit crop is darkened.'}
              checked={useAmbient && !!ambient}
              disabled={!ambient}
              onChange={(on) => patchSurface(project, { useAmbient: on })}
            />
          )}
        </>
      }
    />
  );
}
