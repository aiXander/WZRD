// Step 5 — Regions: the colour map → one binary mask per region
// (`extract_color_regions` into regions/<run>/), named here, then
// `build_pack` into packs/ — which also writes a starter scene.json when
// the show has none (else points its scene at the new pack), and opens the show.
//
// `edit_regions` fixes what the model got wrong, region by region: merge into
// another, fill holes, split into pieces, remove, and piece by piece on the
// map (RegionMap.tsx: click a piece to move it, a card's "Add pieces" or
// "+ New region" to collect several). Each edit makes new files, so undo just
// goes back to the previous result.
//
// A show that already has a pack opens on that pack's regions, ids and labels
// (`load_pack_regions`), editable like a fresh extract; Extract again starts
// over and Back to saved returns. What's on screen is kept per show in
// state/setup.ts and saved with the show, so jumping between steps, closing
// the app or coming back later doesn't lose edits, ids or labels.

import { useEffect, useRef, useState } from 'react';
import { runTool, type ExtractedRegion, type FillPreview, type FillSettings, type PackRegions, type ProjectInfo, type RegionsEdit, type RegionsResult } from '../../api/project';
import { openProject } from '../../state/actions';
import { showName } from '../../state/hub';
import { refreshProjectInfo } from '../../state/projectAssets';
import { settleCommits } from '../../state/sceneCommit';
import {
  REGIONS_DEFAULTS,
  closeSetup,
  patchRegions,
  regionsDraft,
  slugId,
  useSetup,
  type RegionsSettings,
} from '../../state/setup';
import { useStore } from '../../state/store';
import { Popover } from '../../ui/Popover';
import { Btn } from '../../ui/primitives';
import { AssetPicker } from '../../ui/media/AssetPicker';
import { Field, Img, Note, RetryBtn, STALE_SEGMENTATION, SectionTitle, Slider, Spinner, StepBody, StepCommit, baseName, tweakKey, useStaleSegmentation } from './common';
import { RegionMap, type PickTarget } from './RegionMap';

const ID_RE = /^[a-z0-9][a-z0-9_-]{0,47}$/;
const FALLBACK = ['#ff4a52', '#3cc8ff', '#3ee08f', '#ffb02e', '#b48cff', '#ff7ad9', '#7af0ff', '#d4ff4a'];
// A new region's colour: the one of these furthest from every colour in use.
const NEW_COLORS = [...FALLBACK, '#ff8a3c', '#4a7dff', '#a8ff7a', '#ff4ab4', '#ffe14a', '#4affc8', '#c84aff', '#8cf0a0'];
function freshColor(used: string[]): string {
  const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const usedRgb = used.filter((c) => /^#[0-9a-f]{6}$/i.test(c)).map(rgb);
  let best = NEW_COLORS[0];
  let bestD = -1;
  for (const c of NEW_COLORS) {
    const [r, g, b] = rgb(c);
    const d = Math.min(Infinity, ...usedRgb.map(([r2, g2, b2]) => (r - r2) ** 2 + (g - g2) ** 2 + (b - b2) ** 2));
    if (d > bestD) {
      bestD = d;
      best = c;
    }
  }
  return best;
}
// "Largest hole" slider: 0..MAX on a log scale from 0.001 % to 10 % of the canvas; MAX = no limit.
const HOLE_CAP_MAX = 100;
const holeCapFraction = (t: number) => (t >= HOLE_CAP_MAX ? null : 1e-5 * 10 ** ((t / HOLE_CAP_MAX) * 4));

export function RegionsStep({ info }: { info: ProjectInfo }) {
  const project = info.project;
  const d = useSetup((s) => regionsDraft(s, project));
  const [busy, setBusy] = useState<'load' | 'extract' | 'edit' | 'build' | 'open' | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [pick, setPick] = useState<PickTarget | null>(null);
  const [armOpen, setArmOpen] = useState(false);
  const [armExtract, setArmExtract] = useState(false);
  const [armBack, setArmBack] = useState(false);
  const triedLoad = useRef(false);
  const set = (p: Parameters<typeof patchRegions>[1]) => patchRegions(project, p);
  const setS = (p: Partial<RegionsSettings>) => set({ settings: { ...d.settings, ...p } });

  const seg = d.segmentation ?? info.assets.segmentation?.path ?? null;
  const surface = d.surface ?? info.assets.surface?.path ?? null;
  const capture = info.assets.photo_lit ?? info.assets.photo_ambient;
  const staleMap = useStaleSegmentation(info) && seg === info.assets.segmentation?.path;
  const regions = d.result?.regions ?? [];
  const colors = regions.map((r, i) => r.color ?? FALLBACK[i % FALLBACK.length]);
  const newColor = freshColor(colors);
  // Any new result (an edit, undo, extract) ends a pick: its target may have moved.
  useEffect(() => setPick(null), [d.result]);
  const inputsKey = tweakKey(d.settings, seg, surface);
  const tweaked = !!d.result && !!d.resultKey && d.resultKey !== inputsKey;
  const origin = d.origin;
  // The screen is what the pack holds. Undo gives back the same result object.
  const unchanged =
    !!origin &&
    d.result === origin.result &&
    surface === origin.surface &&
    d.packName === origin.packName &&
    tweakKey(d.ids, d.labels) === tweakKey(origin.ids, origin.labels);

  const loadSaved = async () => {
    setBusy('load');
    setErr(null);
    setArmBack(false);
    setArmExtract(false);
    try {
      const { pack, ids, labels, ...result } = await runTool<PackRegions>('load_pack_regions', {
        ...(seg ? { segmentation: seg } : {}),
        project,
      });
      if (!pack) return;
      set({
        result,
        origin: { pack, result, ids, labels, surface, packName: '' },
        undo: [],
        resultKey: inputsKey,
        ids,
        labels,
        packName: '',
        built: null,
      });
      setHover(null);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(null);
    }
  };

  useEffect(() => {
    if (d.result || !info.has_scene || triedLoad.current) return;
    triedLoad.current = true;
    void loadSaved();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [d.result, info.has_scene]);

  const backToSaved = () => {
    if (!armBack) return setArmBack(true);
    void loadSaved();
  };

  const extract = async () => {
    if (!seg) return;
    if (d.undo.length && !armExtract) return setArmExtract(true);
    setArmExtract(false);
    setArmBack(false);
    setBusy('extract');
    setErr(null);
    try {
      const r = await runTool<RegionsResult>('extract_color_regions', {
        image: seg,
        ...(surface ? { surface_image: surface } : {}),
        ...d.settings,
        project,
      });
      // Keep typed ids/labels when the region count didn't change.
      const keep = d.ids.length === r.regions.length;
      set({
        result: r,
        undo: [],
        resultKey: inputsKey,
        newMap: false,
        ids: keep ? d.ids : r.regions.map((_, i) => `region_${i + 1}`),
        labels: keep ? d.labels : r.regions.map(() => ''),
        built: null,
      });
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(null);
    }
  };

  /** Runs one edit on the run; `follow` says what the ids and labels become,
   *  given how many regions it added (a merge or a remove: below zero) and the new result. */
  const editRegions = async (
    op: string,
    masks: string[],
    follow: (added: number, next: RegionsResult) => { ids: string[]; labels: string[] },
    extra: Record<string, unknown> = {}
  ) => {
    if (!d.result) return;
    setBusy('edit');
    setErr(null);
    setArmExtract(false);
    try {
      const r = await runTool<RegionsEdit>('edit_regions', {
        regions_dir: d.result.regions_dir,
        op,
        masks,
        ...(surface ? { surface_image: surface } : {}),
        ...extra,
        project,
      });
      if (!r.changed) {
        useStore
          .getState()
          .toast(op === 'split' ? 'This region is already one piece' : op === 'assign' ? 'Those pieces are already there' : 'No holes to fill in this region', 'info');
        return;
      }
      const { changed: _, ...result } = r;
      set({
        result,
        undo: [...d.undo, { result: d.result, ids: d.ids, labels: d.labels }],
        ...follow(result.regions.length - regions.length, result),
        built: null,
      });
      setHover(null);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(null);
    }
  };

  const without = (i: number) => () => ({ ids: d.ids.filter((_, j) => j !== i), labels: d.labels.filter((_, j) => j !== i) });
  const mergeInto = (source: number, target: number) =>
    editRegions('merge', [regions[target].region_mask, regions[source].region_mask], without(source));
  const fillHoles = (i: number, settings: FillSettings) =>
    editRegions('fill_holes', [regions[i].region_mask], () => ({ ids: d.ids, labels: d.labels }), settings);
  const removeRegion = (i: number) => editRegions('remove', [regions[i].region_mask], without(i));
  // The biggest piece keeps the id and label; the others get id_2, id_3…
  const splitRegion = (i: number) =>
    editRegions('split', [regions[i].region_mask], (added) => {
      const taken = new Set(d.ids);
      const fresh: string[] = [];
      for (let n = 2; fresh.length < added; n++) {
        const id = `${d.ids[i]}_${n}`;
        if (!taken.has(id)) fresh.push(id);
      }
      return {
        ids: [...d.ids.slice(0, i + 1), ...fresh, ...d.ids.slice(i + 1)],
        labels: [...d.labels.slice(0, i + 1), ...fresh.map(() => ''), ...d.labels.slice(i + 1)],
      };
    });

  // Pieces move into a region, or a new one at the end. Each region keeps its
  // id and label through the region it was rewritten from (`was`); a new one
  // gets the next free region_<n>.
  const assignPieces = (points: [number, number][], target: PickTarget) =>
    editRegions(
      'assign',
      target === 'new' ? [] : [regions[target].region_mask],
      (_, next) => {
        const at = new Map(regions.map((r, i) => [r.region_mask, i]));
        const taken = new Set(d.ids);
        let n = regions.length;
        const ids: string[] = [];
        const labels: string[] = [];
        for (const r of next.regions) {
          const i = at.get(r.region_mask) ?? (r.was ? at.get(r.was) : undefined);
          if (i != null) {
            ids.push(d.ids[i]);
            labels.push(d.labels[i]);
            continue;
          }
          let id: string;
          do id = `region_${++n}`;
          while (taken.has(id));
          taken.add(id);
          ids.push(id);
          labels.push('');
        }
        return { ids, labels };
      },
      { points, ...(target === 'new' ? { color: newColor } : {}) }
    );

  const undo = async () => {
    const prev = d.undo[d.undo.length - 1];
    if (!prev) return;
    setBusy('edit');
    setErr(null);
    setArmExtract(false);
    try {
      // islands.json has to agree: the build reads each mask's box from it.
      await runTool('edit_regions', {
        regions_dir: prev.result.regions_dir,
        op: 'restore',
        masks: prev.result.regions.map((r) => r.region_mask),
        project,
      });
      set({ result: prev.result, ids: prev.ids, labels: prev.labels, undo: d.undo.slice(0, -1), built: null });
      setHover(null);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(null);
    }
  };

  // ⌘Z = the Undo button. The wizard is a modal, so the app's own ⌘Z
  // (state/shortcuts.ts, the draft's history) stands down here; text fields
  // (ids, labels) keep their native undo.
  const undoKey = useRef<() => void>(() => {});
  undoKey.current = () => {
    if (!d.undo.length || busy) return;
    void undo();
  };
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey || e.key.toLowerCase() !== 'z') return;
      const t = e.target as HTMLElement | null;
      if (t?.closest('input, textarea, select, [contenteditable="true"]')) return;
      e.preventDefault();
      undoKey.current();
    };
    window.addEventListener('keydown', k);
    return () => window.removeEventListener('keydown', k);
  }, []);

  const idProblems = d.ids.map((id, i) =>
    !ID_RE.test(id) ? 'lowercase letters, digits, _ or -' : d.ids.indexOf(id) !== i ? 'already used' : null
  );
  const idsOk = regions.length > 0 && idProblems.every((p) => !p);
  const packName = slugId(d.packName);

  const isOpen = showName() === project;

  const build = async (thenOpen: boolean) => {
    if (!d.result || !idsOk) return;
    setBusy('build');
    setErr(null);
    try {
      // This show on the wall: its last edit lands before the build repoints
      // scene.json, not over it.
      if (isOpen) await settleCommits();
      const labels: Record<string, { label: string }> = {};
      d.ids.forEach((id, i) => {
        const label = d.labels[i]?.trim();
        if (label) labels[id] = { label };
      });
      const r = await runTool<{ pack_dir: string; region_count: number; note?: string; scene_json?: string }>('build_pack', {
        masks: regions.map((x) => x.region_mask),
        mask_ids: d.ids,
        ...(surface ? { surface_image: surface } : {}),
        ...(info.assets.surface_lit?.exists ? { surface_lit_image: info.assets.surface_lit.path } : {}),
        ...(capture ? { source_capture: capture.path } : {}),
        ...(Object.keys(labels).length ? { tags: { regions: labels } } : {}),
        ...(packName ? { pack_name: packName } : {}),
        project,
      });
      // The scene took the pack: regions/ keeps just what was built (regions/<pack>/),
      // the other runs and old packs go to the trash. Undo can't reach past a build.
      let built = d.result;
      if (!r.note) {
        try {
          const { ids: _i, labels: _l, trashed: _t, ...tidied } = await runTool<PackRegions & { trashed: number }>('tidy_setup', {
            step: 'regions',
            regions_dir: d.result.regions_dir,
            ids: d.ids,
            labels: d.labels,
            project,
          });
          built = tidied;
        } catch (e) {
          console.warn('tidy regions', e);
        }
      }
      set({
        built: { pack_dir: r.pack_dir, region_count: r.region_count, note: r.note, scene_json: r.scene_json },
        // With a note the scene stayed on its old pack, so that one is still the saved one.
        ...(r.note
          ? {}
          : {
              result: built,
              ...(built !== d.result ? { undo: [] } : {}),
              origin: { pack: baseName(r.pack_dir), result: built, ids: d.ids, labels: d.labels, surface, packName: d.packName },
            }),
      });
      await refreshProjectInfo(project);
      useStore.getState().toast(`Built a ${r.region_count}-region pack`, 'ok');
      // With a note the scene couldn't take the pack: opening would show the old one.
      if (thenOpen && !r.note && r.scene_json) {
        setBusy('open');
        if (await openProject(r.scene_json)) closeSetup();
      }
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(null);
    }
  };

  const openShow = async () => {
    if (!armOpen) return setArmOpen(true);
    if (await openProject(info.scene_path)) closeSetup();
  };

  const closeBtn = info.has_scene ? (
    <Btn size="lg" tone="ghost" className="shrink-0" onClick={closeSetup}>
      Close
    </Btn>
  ) : null;

  return (
    <StepBody
      main={
        <>
          {d.built && info.has_scene ? (
            <StepCommit
              label={armOpen ? 'Click again: the wall goes dark a moment' : `${isOpen ? 'Reopen' : 'Open'} ${project} →`}
              armed={armOpen}
              locks={<>the {d.built.region_count}-region pack, built. Loads it in the engine</>}
              secondary={closeBtn}
              onCommit={openShow}
            />
          ) : (
            <StepCommit
              label={`Build${regions.length ? ` ${regions.length} regions` : ''} & open →`}
              busy={busy === 'build' || busy === 'open'}
              busyLabel={busy === 'open' ? 'Opening…' : 'Building…'}
              blocked={
                busy === 'load'
                  ? 'Loading the saved regions…'
                  : busy === 'extract'
                  ? 'Extracting…'
                  : busy === 'edit'
                  ? 'Editing regions…'
                  : unchanged
                  ? 'No changes to build'
                  : !d.result
                  ? seg
                    ? '↻ Extract the regions first (right panel)'
                    : 'Pin a segmentation map in the previous step'
                  : !idsOk
                  ? 'Fix the region ids marked in red'
                  : null
              }
              warn={tweaked ? "Your latest tweaks aren't extracted yet: this builds the regions on screen" : null}
              locks={<>{regions.length} regions, then opens {project}</>}
              secondary={
                <>
                  {closeBtn}
                  <Btn
                    size="lg"
                    tone="ghost"
                    className="shrink-0"
                    disabled={!d.result || !idsOk || !!busy || unchanged}
                    title="Build the pack and keep the open show on the wall"
                    onClick={() => build(false)}
                  >
                    Build only
                  </Btn>
                </>
              }
              onCommit={() => build(true)}
            />
          )}
          {staleMap && <Note tone="warn">{STALE_SEGMENTATION}</Note>}
          {err && <Note tone="bad">{err}</Note>}
          {d.built?.note && <Note tone="warn">{d.built.note}</Note>}
          {!d.result ? (
            busy === 'load' ? (
              <Note>
                <span className="flex items-center gap-2">
                  <Spinner /> Loading the saved regions…
                </span>
              </Note>
            ) : (
              <Note>
                {seg ? '↻ Extract regions in the right panel splits the map into one mask per colour.' : 'Pin a segmentation map in the previous step (or pick one in the right panel).'}
              </Note>
            )
          ) : (
            <>
              {unchanged ? (
                <Note>
                  These are the saved regions of pack <b className="text-fg">{origin!.pack}</b>.{' '}
                  {d.newMap ? 'They come from the previous map: ↻ Extract again to use the new one.' : 'Edit them below, or ↻ Extract again to start over from the map.'}
                </Note>
              ) : (
                info.has_scene && (
                  <Note tone="warn">
                    <span className="flex items-center gap-3">
                      <span className="flex-1 min-w-0">
                        Not in the show yet: it still uses {origin ? <>pack <b>{origin.pack}</b></> : 'its saved pack'}. Build to apply these changes.
                      </span>
                      <Btn size="xs" tone={armBack ? 'amber' : 'solid'} active={armBack} className="shrink-0" disabled={!!busy} onClick={backToSaved}>
                        {armBack ? 'Click again: drops these changes' : '↶ Back to saved'}
                      </Btn>
                    </span>
                  </Note>
                )
              )}
              <SectionTitle right={<span className="text-[10px] text-fg3" title={d.result.regions_dir}>{regions.length} regions</span>}>
                Overview
              </SectionTitle>
              <RegionMap
                result={d.result}
                colors={colors}
                ids={d.ids}
                labels={d.labels}
                surface={surface}
                lit={info.assets.surface_lit?.exists ? info.assets.surface_lit.path : null}
                project={project}
                hoverRegion={hover}
                onHoverRegion={setHover}
                pick={pick}
                newColor={newColor}
                onPickEnd={() => setPick(null)}
                onAssign={assignPieces}
                disabled={!!busy}
              />
              <SectionTitle
                right={
                  <>
                    <span className="text-[10px] text-fg3">ids are what scenes and clips target — keep them stable</span>
                    <Btn size="xs" disabled={!d.undo.length || !!busy} onClick={undo} title="Undo the last merge, fill, split, remove or moved pieces">
                      ↶ Undo{d.undo.length ? ` (${d.undo.length})` : ''}
                    </Btn>
                  </>
                }
              >
                Name and fix the regions
              </SectionTitle>
              <div className="grid gap-2.5" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))' }}>
                {regions.map((r, i) => {
                  const color = colors[i];
                  return (
                    <div
                      key={r.region_mask}
                      onMouseEnter={() => setHover(i)}
                      onMouseLeave={() => setHover((h) => (h === i ? null : h))}
                      className={'flex flex-col gap-1.5 p-2 rounded-md border bg-panel2/50 ' + (hover === i ? 'border-line2' : 'border-line')}
                      style={pick === i ? { borderColor: color, boxShadow: `0 0 0 1px ${color}` } : undefined}
                    >
                      <div className="flex gap-2">
                      {/* The region's shape in its colour: colour fill × the (white-on-black) crop mask. */}
                      <div
                        className="relative w-[72px] h-[72px] shrink-0 rounded overflow-hidden border border-line isolate"
                        style={{ background: color }}
                        title={r.region_surface_image ?? r.region_mask}
                      >
                        <Img path={r.region_crop_mask ?? r.region_mask} className="w-full h-full object-contain bg-black mix-blend-multiply" />
                      </div>
                      <div className="flex flex-col gap-1 min-w-0 flex-1">
                        <div className="flex items-center gap-1.5">
                          <span className="w-3 h-3 rounded-sm border border-line2 shrink-0" style={{ background: color }} />
                          <span className="num text-[10px] text-fg3">
                            {r.area_fraction != null ? `${(r.area_fraction * 100).toFixed(1)} %` : ''}
                          </span>
                          <div className="flex-1" />
                          <Btn
                            size="xs"
                            square
                            tone="ghost"
                            disabled={!!busy || regions.length < 2}
                            onClick={() => removeRegion(i)}
                            title="Remove this region (that part of the surface stays dark)"
                          >
                            ✕
                          </Btn>
                        </div>
                        <input
                          value={d.ids[i] ?? ''}
                          spellCheck={false}
                          onChange={(e) => {
                            const ids = [...d.ids];
                            ids[i] = e.target.value.toLowerCase().replace(/\s+/g, '_');
                            set({ ids, built: null });
                          }}
                          title={idProblems[i] ?? 'Region id'}
                          className={
                            'h-6 px-1.5 rounded bg-bg border text-[11px] font-mono outline-none ' +
                            (idProblems[i] ? 'border-bad' : 'border-line focus:border-line2')
                          }
                        />
                        <input
                          value={d.labels[i] ?? ''}
                          placeholder="label (optional)"
                          onChange={(e) => {
                            const labels = [...d.labels];
                            labels[i] = e.target.value;
                            set({ labels, built: null });
                          }}
                          className="h-6 px-1.5 rounded bg-bg border border-line text-[11px] outline-none focus:border-line2"
                        />
                        {idProblems[i] && <span className="text-[9px] text-bad">{idProblems[i]}</span>}
                      </div>
                      </div>
                      <RegionActions
                        index={i}
                        regions={regions}
                        ids={d.ids}
                        labels={d.labels}
                        disabled={!!busy}
                        onHover={setHover}
                        onMerge={(target) => mergeInto(i, target)}
                        project={project}
                        regionsDir={d.result!.regions_dir}
                        surface={surface}
                        onFill={(settings) => fillHoles(i, settings)}
                        onSplit={() => splitRegion(i)}
                        picking={pick === i}
                        onPick={() => setPick((p) => (p === i ? null : i))}
                      />
                    </div>
                  );
                })}
                <button
                  disabled={!!busy}
                  onClick={() => setPick((p) => (p === 'new' ? null : 'new'))}
                  title="Make a new region out of pieces you click on the map"
                  className={
                    'min-h-[120px] flex flex-col items-center justify-center gap-1.5 rounded-md border border-dashed text-[11px] transition-colors disabled:opacity-50 ' +
                    (pick === 'new' ? 'text-fg' : 'border-line2 text-fg3 hover:text-fg hover:border-fg3')
                  }
                  style={pick === 'new' ? { borderColor: newColor } : undefined}
                >
                  <span className="w-6 h-6 rounded-md flex items-center justify-center text-[15px] font-bold text-black" style={{ background: newColor }}>
                    +
                  </span>
                  {pick === 'new' ? 'Click pieces on the map…' : 'New region'}
                </button>
              </div>

              <div className="pt-3 border-t border-line">
                <Field label="Pack name" hint={packName ? `packs/${packName}/` : 'Empty = a timestamped folder'}>
                  <input
                    value={d.packName}
                    onChange={(e) => set({ packName: e.target.value, built: null })}
                    placeholder="e.g. main"
                    className="h-7 w-[200px] px-2 rounded-md bg-bg border border-line text-[12px] outline-none"
                  />
                </Field>
              </div>
              {d.built && (
                <Note tone={d.built.note ? 'warn' : 'ok'}>
                  Built <b>{d.built.region_count}</b> regions into <span className="text-fg2">{d.built.pack_dir}</span>.
                </Note>
              )}
            </>
          )}
        </>
      }
      retry={
        <RetryBtn
          label={armExtract ? `Click again: drops your ${d.undo.length} edit${d.undo.length > 1 ? 's' : ''}` : d.result ? 'Extract again' : 'Extract regions'}
          busy={busy === 'extract'}
          busyLabel="Extracting…"
          highlight={(!d.result && busy !== 'load') || tweaked || d.newMap}
          disabled={!seg || !!busy}
          onClick={extract}
        />
      }
      side={
        <>
          <Field label="Segmentation map">
            <AssetPicker project={project} value={seg} onChange={(p) => set({ segmentation: p })} suggest={['segmentation']} />
          </Field>
          <Field label="Surface" hint="Region crops are cut from it; it's the pack's preview photo.">
            <AssetPicker project={project} value={surface} onChange={(p) => set({ surface: p })} suggest={['surface', 'surface_lit']} />
          </Field>
          <span className="label pt-2 border-t border-line">Extraction</span>
          <Slider
            label="Max colours"
            value={d.settings.max_colors}
            min={2}
            max={16}
            step={1}
            digits={0}
            def={REGIONS_DEFAULTS.max_colors}
            onChange={(v) => setS({ max_colors: v })}
            hint="Upper cap on distinct colours kept"
          />
          <Slider
            label="Min. region size"
            value={d.settings.min_area_fraction}
            min={0.002}
            max={0.1}
            step={0.001}
            pct
            digits={3}
            def={REGIONS_DEFAULTS.min_area_fraction}
            onChange={(v) => setS({ min_area_fraction: v })}
            hint="Regions smaller than this share of the image are dropped"
          />
          <Slider
            label="Colour merge (ΔE)"
            value={d.settings.delta_e_threshold}
            min={1}
            max={20}
            step={0.5}
            digits={1}
            def={REGIONS_DEFAULTS.delta_e_threshold}
            onChange={(v) => setS({ delta_e_threshold: v })}
            hint="Colours closer than this merge — lower splits subtler differences"
          />
          <Slider
            label="Background (ΔE)"
            value={d.settings.background_threshold}
            min={5}
            max={40}
            step={1}
            digits={0}
            def={REGIONS_DEFAULTS.background_threshold}
            onChange={(v) => setS({ background_threshold: v })}
            hint="Pixels this close to the background (black) count as background"
          />
          <label className="flex items-start gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={d.settings.merge_same_color}
              onChange={(e) => setS({ merge_same_color: e.target.checked })}
              className="mt-[2px] accent-[rgb(var(--deck))]"
            />
            <span className="text-[11px] leading-snug">
              <span className="block font-medium">Merge same colour</span>
              <span className="block text-fg3">Disconnected blobs of one colour become one region.</span>
            </span>
          </label>
        </>
      }
    />
  );
}

/** A region card's fixes. "Merge into" lists the other regions; hovering one
 *  singles it out on the overview, so you can see where this one is going. */
function RegionActions({
  index,
  regions,
  ids,
  labels,
  disabled,
  onHover,
  onMerge,
  project,
  regionsDir,
  surface,
  onFill,
  onSplit,
  picking,
  onPick,
}: {
  index: number;
  regions: ExtractedRegion[];
  ids: string[];
  labels: string[];
  disabled: boolean;
  onHover: (i: number | null) => void;
  onMerge: (target: number) => void;
  project: string;
  regionsDir: string;
  surface: string | null;
  onFill: (settings: FillSettings) => void;
  onSplit: () => void;
  picking: boolean;
  onPick: () => void;
}) {
  const [menu, setMenu] = useState(false);
  const [fillOpen, setFillOpen] = useState(false);
  const anchor = useRef<HTMLSpanElement | null>(null);
  const fillAnchor = useRef<HTMLSpanElement | null>(null);
  return (
    <div className="flex flex-wrap items-center gap-1">
      <span ref={anchor} className="inline-flex">
        <Btn size="xs" disabled={disabled || regions.length < 2} onClick={() => setMenu((m) => !m)} title="Add this region to another one: this card goes, that region grows">
          Merge into ▾
        </Btn>
      </span>
      <span ref={fillAnchor} className="inline-flex">
        <Btn size="xs" disabled={disabled} onClick={() => setFillOpen((o) => !o)} title="Fill the gaps this region surrounds, with a preview first. Never takes pixels from another region">
          Fill holes
        </Btn>
      </span>
      <Btn size="xs" disabled={disabled} onClick={onSplit} title="Make each disconnected piece of this region its own region">
        Split
      </Btn>
      <Btn size="xs" active={picking} disabled={disabled} onClick={onPick} title="Click pieces on the map to add them to this region (from any region, or grey ones in none)">
        {picking ? 'Picking…' : '+ Pieces'}
      </Btn>
      {fillOpen && (
        <FillPopover
          anchor={fillAnchor.current}
          mask={regions[index].region_mask}
          project={project}
          regionsDir={regionsDir}
          surface={surface}
          onClose={() => setFillOpen(false)}
          onFill={(settings) => {
            setFillOpen(false);
            onFill(settings);
          }}
        />
      )}
      {menu && (
        <Popover
          anchor={anchor.current}
          width={220}
          onClose={() => {
            setMenu(false);
            onHover(null);
          }}
        >
          <div className="label px-1 pb-1.5">Add {ids[index]} to</div>
          <div className="flex flex-col gap-0.5 max-h-[40vh] overflow-auto">
            {regions.map((r, j) =>
              j === index ? null : (
                <button
                  key={r.region_mask}
                  onMouseEnter={() => onHover(j)}
                  onClick={() => {
                    setMenu(false);
                    onMerge(j);
                  }}
                  className="flex items-center gap-2 px-1.5 py-1 rounded text-left text-[11px] hover:bg-panel2"
                >
                  <span className="w-3 h-3 rounded-sm border border-line2 shrink-0" style={{ background: r.color ?? FALLBACK[j % FALLBACK.length] }} />
                  <span className="font-mono truncate">{ids[j]}</span>
                  {labels[j] && <span className="text-fg3 truncate">{labels[j]}</span>}
                </button>
              )
            )}
          </div>
        </Popover>
      )}
    </div>
  );
}

/** Fill holes, previewed: two dials and what they would add, in white, before
 *  anything changes. The hole a default fill misses usually leaks out through a
 *  crack; Seal gaps closes it. Largest hole keeps a window's panes open. */
function FillPopover({
  anchor,
  mask,
  project,
  regionsDir,
  surface,
  onClose,
  onFill,
}: {
  anchor: HTMLElement | null;
  mask: string;
  project: string;
  regionsDir: string;
  surface: string | null;
  onClose: () => void;
  onFill: (settings: FillSettings) => void;
}) {
  const [sealGap, setSealGap] = useState(0);
  const [cap, setCap] = useState(HOLE_CAP_MAX);
  const [preview, setPreview] = useState<FillPreview | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const settings: FillSettings = { seal_gap: sealGap, max_hole_fraction: holeCapFraction(cap) };

  useEffect(() => {
    let dead = false;
    setLoading(true);
    const timer = window.setTimeout(async () => {
      try {
        const r = await runTool<FillPreview>('preview_fill_holes', {
          regions_dir: regionsDir,
          mask,
          ...(surface ? { surface_image: surface } : {}),
          ...settings,
          project,
        });
        if (dead) return;
        setPreview(r);
        setErr(null);
      } catch (e) {
        if (!dead) setErr(String(e));
      } finally {
        if (!dead) setLoading(false);
      }
    }, 120);
    return () => {
      dead = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [regionsDir, mask, surface, project, sealGap, cap]);

  const added = preview?.added_fraction ?? 0;
  return (
    <Popover anchor={anchor} width={340} onClose={onClose}>
      <div className="flex flex-col gap-2">
        <div className="h-[260px] rounded border border-line bg-black flex items-center justify-center overflow-hidden">
          {preview && <img src={preview.image} alt="" className={'max-w-full max-h-full object-contain ' + (loading ? 'opacity-60' : '')} />}
        </div>
        <Slider
          label="Seal gaps"
          value={sealGap}
          min={0}
          max={60}
          step={2}
          def={0}
          format={(v) => (v ? `${v} px` : 'off')}
          onChange={setSealGap}
          hint="First close cracks up to this wide. A hole joined to the outside by a crack doesn't count as a hole until it's sealed"
        />
        <Slider
          label="Largest hole"
          value={cap}
          min={0}
          max={HOLE_CAP_MAX}
          step={1}
          def={HOLE_CAP_MAX}
          format={(t) => {
            const f = holeCapFraction(t);
            return f == null ? 'no limit' : `${(f * 100).toPrecision(2)} %`;
          }}
          onChange={setCap}
          hint="Leave holes bigger than this share of the canvas open, like a window's panes when only the specks should go"
        />
        {err ? (
          <span className="text-[11px] text-bad break-words">{err}</span>
        ) : (
          <span className="text-[11px] text-fg3">
            {!preview
              ? 'Looking for holes…'
              : added > 0
              ? `Adds ${added * 100 < 0.01 ? '< 0.01' : (added * 100).toFixed(2)} % of the canvas, in white.`
              : sealGap
              ? 'Nothing to fill at these settings.'
              : 'Nothing to fill. If a hole leaks out through a crack, raise Seal gaps.'}
          </span>
        )}
        <div className="flex justify-end gap-1">
          <Btn size="xs" tone="ghost" onClick={onClose}>
            Cancel
          </Btn>
          <Btn size="xs" disabled={loading || !!err || added <= 0} onClick={() => onFill(settings)}>
            Fill
          </Btn>
        </div>
      </div>
    </Popover>
  );
}
