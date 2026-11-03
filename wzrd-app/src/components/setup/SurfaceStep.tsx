// Step 3 — Surface: `rectify_surface` on the lit photo (+ the ambient one if
// pinned). Finds the projector's throw, uses the quad you drag, or — for a
// photo with no throw in it, the only option when just Ambient is pinned —
// crops a canvas-shaped rectangle. The run writes three canvas-sized files
// into surfaces/ (`<run>_lit.png` = the crop, `<run>_surface.png` = the dark
// colour-corrected surface, `<run>_ambient.png`).
//
// The run on screen is the run in use: a fresh run or a clicked trial is pinned
// right away, because the later steps read the pins and an unpinned re-run
// would silently feed them the previous crop. "Lock in this crop" re-pins it if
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

import { useEffect, useMemo, useState } from 'react';
import { libraryItems, libraryRecord, mediaUrl } from '../../api/hub';
import {
  LIGHT_UNSURE,
  estimateTilt,
  pinAsset,
  rectifySurface,
  snapToLight,
  unpinAsset,
  type LightFound,
  type ProjectInfo,
  type RectifyResult,
} from '../../api/project';
import { pinsByPath, refreshProjectInfo } from '../../state/projectAssets';
import {
  SURFACE_DEFAULTS,
  nextSetupStep,
  patchSeg,
  patchSurface,
  surfaceDraft,
  useSetup,
  type Corners,
  type SurfaceSettings,
} from '../../state/setup';
import { useStore } from '../../state/store';
import { Btn, Seg } from '../../ui/primitives';
import { Lightbox } from '../../ui/media/Lightbox';
import { MediaGallery } from '../../ui/media/MediaGallery';
import { MediaTile } from '../../ui/media/MediaTile';
import type { MediaRef } from '../../ui/media/types';
import { Note, RetryBtn, SectionTitle, Slider, StepBody, StepCommit, TweakBox, baseName, tweakKey } from './common';
import { DEFAULT_QUAD, QuadEditor, isAxisRect, photoToView, viewToPhoto } from './QuadEditor';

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

type Output = { role: 'surface_lit' | 'surface' | 'surface_ambient'; label: string; what: string; path: string };

function outputsOf(run: RectifyResult, litLabel: string): Output[] {
  const out: Output[] = [
    { role: 'surface_lit', label: litLabel, what: 'Shape input, segmentation input', path: run.surface_lit },
    { role: 'surface', label: 'Surface', what: 'Dark, colour-corrected — image_1, subtraction background', path: run.surface },
  ];
  if (run.surface_ambient) out.push({ role: 'surface_ambient', label: 'Ambient crop', what: 'The room-lit view, aligned', path: run.surface_ambient });
  return out;
}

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
  const tilt = draft.tilt ?? 0;
  const lit = info.assets.photo_lit;
  const ambient = info.assets.photo_ambient;
  // Only an ambient photo = no throw to find: that photo is what gets cropped.
  const photo = lit ?? ambient;
  const framing = lit ? draft.framing : 'crop';
  const crop = framing === 'crop';
  const canvas = info.canvas ?? [1920, 1080]; // rectify_surface's size for a legacy show
  const litLabel = crop ? 'Crop' : 'Lit crop';
  const [useAmbient, setUseAmbient] = useState(true);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [lb, setLb] = useState<number | null>(null);
  const [trialNote, setTrialNote] = useState<string | null>(null);
  const pins = useMemo(() => pinsByPath(info), [info]);
  const aspect = usePhotoAspect(photo?.path);
  const [leveling, setLeveling] = useState(false);
  const [levelNote, setLevelNote] = useState<string | null>(null);
  /** The light finder's latest verdict on the quad on screen (a snap or an auto run). */
  const [found, setFound] = useState<LightFound | null>(null);
  const [snapping, setSnapping] = useState(false);
  /** What a run with the current draft is keyed on (crop: the view rectangle + tilt). */
  const draftKey = crop ? tweakKey(settings, corners, tilt) : tweakKey(settings, corners);

  // A different photo makes old corners meaningless.
  useEffect(() => {
    if (photo && draft.litPath !== photo.path) patchSurface(project, { litPath: photo.path, corners: null, tilt: 0, manual: false });
    setFound(null);
  }, [photo?.path]);

  const set = (patch: Partial<SurfaceSettings>) => patchSurface(project, { settings: { ...settings, ...patch } });

  /** Make a run the show's surface: the later steps read these pins. */
  const adopt = async (r: RectifyResult) => {
    try {
      for (const o of outputsOf(r, litLabel)) await pinAsset(project, o.role, o.path);
      if (!r.surface_ambient && info.assets.surface_ambient) await unpinAsset(project, 'surface_ambient');
      patchSeg(project, { input: null, picked: null }); // Segmentation follows the new crop
      refreshProjectInfo(project);
    } catch (e) {
      useStore.getState().toast(`Pin failed: ${e}`, 'bad');
    }
  };

  const go = async () => {
    if (!photo) return;
    if (crop && tilt && !aspect) {
      setErr('The photo is still loading; try again in a moment.');
      return;
    }
    setBusy(true);
    setErr(null);
    setTrialNote(null);
    try {
      const r = await rectifySurface({
        project,
        lit_photo: photo.path,
        ambient_photo: lit && useAmbient && ambient ? ambient.path : null,
        corners: crop && corners ? viewToPhoto(corners, tilt, aspect ?? 1) : manual && corners ? corners : null,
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

  const outputs: Output[] = run ? outputsOf(run, litLabel) : [];
  const refs: MediaRef[] = outputs.map((o) => ({ path: o.path, name: o.label, kind: 'image' }));
  const runPinned = outputs.length > 0 && outputs.every((o) => info.assets[o.role]?.path === o.path);
  const pinnedSurface = !!info.assets.surface_lit?.exists && !!info.assets.surface?.exists;
  const tweaked = !!run && !!draft.runKey && draft.runKey !== draftKey;

  const lockIn = async () => {
    if (run && !runPinned) {
      try {
        for (const o of outputs) await pinAsset(project, o.role, o.path);
        await refreshProjectInfo(project);
      } catch (e) {
        useStore.getState().toast(`Pin failed: ${e}`, 'bad');
        return;
      }
    }
    nextSetupStep();
  };

  /** A trial tile (`<run>_surface.png`) → its outputs + settings + corners. */
  const loadTrial = async (ref: MediaRef) => {
    const m = ref.path.match(/^(.*)\/([^/]+)_surface\.png$/);
    if (!m) return;
    const [, dir, name] = m;
    const lit_ = `${dir}/${name}_lit.png`;
    const amb = `${dir}/${name}_ambient.png`;
    let hasAmb = false;
    try {
      hasAmb = (await libraryItems([amb]))[0]?.exists ?? false;
    } catch {
      /* keep false */
    }
    let args: Record<string, any> = {};
    let rec: Record<string, any> = {};
    const id = ref.item?.render_id;
    if (id) {
      try {
        const r = await libraryRecord(id);
        rec = r.record ?? {};
        args = rec.args ?? r.job_args ?? {};
      } catch (e) {
        console.warn('trial record', e);
      }
    }
    const next: SurfaceSettings = { ...SURFACE_DEFAULTS };
    for (const k of Object.keys(next) as (keyof SurfaceSettings)[]) {
      if (typeof args[k] === 'number') next[k] = args[k];
    }
    const recCorners: Corners | null =
      (Array.isArray(args.corners) && args.corners.length === 4 ? args.corners : null) ??
      (Array.isArray(rec.corners) ? rec.corners : null) ??
      (Array.isArray(rec.result?.corners) ? rec.result.corners : null);
    // Auto runs record their detected corners in `args` too.
    const wasManual = typeof args.manual_corners === 'boolean' ? args.manual_corners : Array.isArray(args.corners);
    // A levelled crop's quad is a turned rectangle: back into the view + tilt.
    const level =
      wasManual && !isAxisRect(recCorners) && aspect ? photoToView(recCorners, aspect, canvas[0] / canvas[1]) : null;
    const asCrop = wasManual && (isAxisRect(recCorners) || !!level);
    const viewCorners = level ? level.corners : recCorners;
    const viewTilt = level ? level.tilt : 0;
    const loaded: RectifyResult = {
      run: name,
      surface_lit: lit_,
      surface: ref.path,
      surface_ambient: hasAmb ? amb : null,
      corners: recCorners ?? [],
      manual_corners: wasManual,
      detection: rec.detection ?? null,
      align: null,
      size: [ref.w ?? 0, ref.h ?? 0],
    };
    setFound(!wasManual ? rec.detection ?? null : null);
    patchSurface(project, {
      run: loaded,
      runKey: asCrop ? tweakKey(next, viewCorners, viewTilt) : tweakKey(next, recCorners),
      settings: next,
      corners: viewCorners,
      tilt: viewTilt,
      manual: wasManual,
      framing: asCrop ? 'crop' : 'detect',
    });
    void adopt(loaded);
    setTrialNote(
      args.lit_photo && photo && args.lit_photo !== photo.path
        ? `Run ${name} was made from another photo (${baseName(String(args.lit_photo))}).`
        : !id
        ? `Run ${name}: no render record found, so its settings weren't loaded.`
        : null
    );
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

  const setFraming = (f: 'detect' | 'crop') => {
    if (f === framing) return;
    setFound(null);
    if (f === 'crop') patchSurface(project, { framing: f, corners: null, manual: true });
    else patchSurface(project, { framing: f, manual: false, corners: run && !run.manual_corners && run.corners.length === 4 ? run.corners : null });
    setErr(null);
  };

  return (
    <StepBody
      main={
        <>
          <StepCommit
            label="Lock in this crop →"
            busy={busy}
            busyLabel="Running…"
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
                    CANVAS SHAPE · {canvas[0]}×{canvas[1]}
                  </span>
                  <Btn size="xs" onClick={() => patchSurface(project, { corners: null, manual: true })} title="The largest rectangle that fits the photo">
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
                    onClick={() =>
                      patchSurface(project, { manual: false, corners: run && !run.manual_corners && run.corners.length === 4 ? run.corners : null })
                    }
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
            <QuadEditor
              path={photo.path}
              corners={corners}
              dim={busy}
              lockAspect={crop ? canvas[0] / canvas[1] : undefined}
              tilt={crop ? tilt : 0}
              onChange={(c) => {
                patchSurface(project, { corners: c, manual: true });
                setFound(null);
              }}
            />
            {!crop && found && <FoundNote found={found} />}
            {crop && (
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
            {crop && levelNote && <p className="text-[10px] text-fg2">{levelNote}</p>}
            <p className="text-[10px] text-fg3">
              {crop
                ? "Drag inside the rectangle to move it, a corner to resize it (⇧ = fine). It keeps the show's canvas shape, so nothing stretches. Arrow keys move it by a pixel. Tilt levels the photo: line a gutter or cornice up with the grid."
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
          {trialNote && <Note tone="warn">{trialNote}</Note>}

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
                      pins={pins[o.path]}
                    />
                    <div className="flex items-baseline gap-1.5 min-w-0">
                      <span className="text-[11px] font-medium">{o.label}</span>
                      <span className="text-[10px] text-fg3 truncate">{o.what}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="flex flex-col gap-2">
            <SectionTitle right={<span className="text-[10px] text-fg3">Click a run to go back to it · ✕ deletes it</span>}>
              Trials
            </SectionTitle>
            <MediaGallery
              dir={info.layout.surfaces?.path}
              filter={(it) => it.name.endsWith('_surface.png')}
              project={project}
              allowPin={false}
              selectTone="ok"
              selectedPath={run?.surface ?? info.assets.surface?.path ?? null}
              onSelect={loadTrial}
              onPinned={() => refreshProjectInfo(project)}
              compareWith={photo.path}
              allowDelete
              minTile={140}
              emptyText="No runs yet."
            />
          </div>

          {lb != null && (
            <Lightbox
              items={refs}
              index={lb}
              onIndex={setLb}
              onClose={() => setLb(null)}
              compareWith={outputs[lb]?.role === 'surface_lit' ? null : run?.surface_lit}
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
          {!crop && <Slider
            label="Margin"
            value={settings.margin}
            min={0}
            max={0.1}
            step={0.0025}
            def={SURFACE_DEFAULTS.margin}
            pct
            digits={3}
            onChange={(v) => set({ margin: v })}
            hint="Shrinks the detected quad by this much. 0 = the light's own edge (detection finds it to the pixel)"
          />}
          {!crop && <Slider
            label="Min. projection size"
            value={settings.min_projection_fraction}
            min={0.05}
            max={0.6}
            step={0.01}
            def={SURFACE_DEFAULTS.min_projection_fraction}
            pct
            onChange={(v) => set({ min_projection_fraction: v })}
            hint="The throw must cover at least this share of the photo — raise it if detection grabs a small bright spot"
          />}
          <span className={'label ' + (crop ? '' : 'pt-2 border-t border-line')}>Darken</span>
          <Slider
            label="Max brightness"
            value={settings.max_brightness}
            min={0.05}
            max={0.6}
            step={0.01}
            def={SURFACE_DEFAULTS.max_brightness}
            onChange={(v) => set({ max_brightness: v })}
            hint="Luminance ceiling of the dark surface (0–1)"
          />
          <Slider
            label="Detail boost"
            value={settings.detail_boost}
            min={0.5}
            max={2.5}
            step={0.05}
            def={SURFACE_DEFAULTS.detail_boost}
            onChange={(v) => set({ detail_boost: v })}
            hint="1 keeps the texture as it is, more sharpens it"
          />
          <Slider
            label="Chroma correction"
            value={settings.chroma_correction}
            min={0}
            max={1}
            step={0.05}
            def={SURFACE_DEFAULTS.chroma_correction}
            onChange={(v) => set({ chroma_correction: v })}
            hint="0 keeps the colours, 1 dims them with the brightness"
          />
          <Slider
            label="Gradient source"
            value={settings.gradient_source}
            min={0}
            max={1}
            step={0.05}
            def={SURFACE_DEFAULTS.gradient_source}
            onChange={(v) => set({ gradient_source: v })}
            hint="0 weights structural edges, 1 weights texture in dark areas"
          />
          <div className="flex items-center gap-2">
            <Btn size="xs" tone="ghost" onClick={() => set(SURFACE_DEFAULTS)}>
              Defaults
            </Btn>
            <span className="text-[10px] text-fg4">double-click a slider resets it</span>
          </div>
          {lit && <label className="flex items-start gap-2 pt-2 border-t border-line cursor-pointer">
            <input
              type="checkbox"
              checked={useAmbient && !!ambient}
              disabled={!ambient}
              onChange={(e) => setUseAmbient(e.target.checked)}
              className="mt-[2px] accent-[rgb(var(--deck))]"
            />
            <span className="text-[11px] leading-snug">
              <span className="block font-medium">Use the ambient photo</span>
              <span className="block text-fg3">
                {ambient ? 'Darken the room-lit view (aligned to the lit crop) instead of the lit crop.' : 'None pinned — the lit crop is darkened.'}
              </span>
            </span>
          </label>}
        </>
      }
    />
  );
}
