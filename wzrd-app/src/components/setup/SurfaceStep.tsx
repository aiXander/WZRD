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

import { useEffect, useMemo, useState } from 'react';
import { libraryItems, libraryRecord } from '../../api/hub';
import { pinAsset, rectifySurface, unpinAsset, type ProjectInfo, type RectifyResult } from '../../api/project';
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
import { DEFAULT_QUAD, QuadEditor, isAxisRect } from './QuadEditor';

type Output = { role: 'surface_lit' | 'surface' | 'surface_ambient'; label: string; what: string; path: string };

function outputsOf(run: RectifyResult, litLabel: string): Output[] {
  const out: Output[] = [
    { role: 'surface_lit', label: litLabel, what: 'Shape input, segmentation input', path: run.surface_lit },
    { role: 'surface', label: 'Surface', what: 'Dark, colour-corrected — image_1, subtraction background', path: run.surface },
  ];
  if (run.surface_ambient) out.push({ role: 'surface_ambient', label: 'Ambient crop', what: 'The room-lit view, aligned', path: run.surface_ambient });
  return out;
}

export function SurfaceStep({ info }: { info: ProjectInfo }) {
  const project = info.project;
  const draft = useSetup((s) => surfaceDraft(s, project));
  const { settings, corners, manual, run } = draft;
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

  // A different photo makes old corners meaningless.
  useEffect(() => {
    if (photo && draft.litPath !== photo.path) patchSurface(project, { litPath: photo.path, corners: null, manual: false });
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
    setBusy(true);
    setErr(null);
    setTrialNote(null);
    try {
      const r = await rectifySurface({
        project,
        lit_photo: photo.path,
        ambient_photo: lit && useAmbient && ambient ? ambient.path : null,
        corners: (crop || manual) && corners ? corners : null,
        ...settings,
      });
      patchSurface(project, { run: r, runKey: tweakKey(settings, r.corners), corners: r.corners, manual: r.manual_corners, framing });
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
  const tweaked = !!run && !!draft.runKey && draft.runKey !== tweakKey(settings, corners);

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
    const loaded: RectifyResult = {
      run: name,
      surface_lit: lit_,
      surface: ref.path,
      surface_ambient: hasAmb ? amb : null,
      corners: recCorners ?? [],
      manual_corners: wasManual,
      align: null,
      size: [ref.w ?? 0, ref.h ?? 0],
    };
    patchSurface(project, {
      run: loaded,
      runKey: tweakKey(next, recCorners),
      settings: next,
      corners: recCorners,
      manual: wasManual,
      framing: wasManual && isAxisRect(recCorners) ? 'crop' : 'detect',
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

  const setFraming = (f: 'detect' | 'crop') => {
    if (f === framing) return;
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
              onChange={(c) => patchSurface(project, { corners: c, manual: true })}
            />
            <p className="text-[10px] text-fg3">
              {crop
                ? "Drag inside the rectangle to move it, a corner to resize it (⇧ = fine). It keeps the show's canvas shape, so nothing stretches. Arrow keys move it by a pixel."
                : 'Drag a corner to correct the detection (⇧ = fine, loupe follows). Click a corner, then arrow keys nudge it by a pixel.'}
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
            hint="Shrinks the detected quad by this much so the crop stays inside the light"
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
