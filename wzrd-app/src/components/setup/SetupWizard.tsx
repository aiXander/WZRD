// Show setup (docs/TODO/show-setup.md, W1): the venue-day steps before
// anything renders — Show · Photos · Surface · Segmentation · Regions · Depth — as one
// modal, opened from the project menu ("New show…", "Show setup…") and ⚙
// Setup. It works on its own show (state/setup.ts `project`, default = the
// open one) and passes `project=` on every hub call; the engine keeps playing
// the open show until the Regions step's Build & open, which lands on Depth with the show open. Steps are freely clickable; a step shows ✓ once its assets
// are pinned (the hub's `<project>/assets.json`, polled, so an agent's pins
// show up too). Each step puts its own lock-in button in the footer
// (common.tsx `StepCommit`, portalled into `CommitSlot`).

import { useEffect, useState } from 'react';
import type { ProjectInfo } from '../../api/project';
import { ensureHub, showName, useHub } from '../../state/hub';
import { useProjectInfo } from '../../state/projectAssets';
import { SETUP_STEPS, answerUnsavedPrompt, closeSetup, setSetupStep, useSetup, type SetupStep } from '../../state/setup';
import { Btn } from '../../ui/primitives';
import { Modal } from '../../ui/media/Modal';
import { Note, Spinner } from './common';
import { CommitSlot } from './setupShared';
import { DepthStep } from './DepthStep';
import { PhotosStep } from './PhotosStep';
import { RegionsStep } from './RegionsStep';
import { SegmentationStep } from './SegmentationStep';
import { ShowStep } from './ShowStep';
import { SurfaceStep } from './SurfaceStep';

/** Mounted once in App.tsx. */
export function SetupHost() {
  const open = useSetup((s) => s.open);
  const unsaved = useSetup((s) => s.unsavedPrompt);
  // Neither Design's cyan nor Live's red: setup touches no leg (index.css `data-neutral`).
  useEffect(() => {
    if (!open) return;
    document.documentElement.dataset.neutral = '';
    return () => {
      delete document.documentElement.dataset.neutral;
    };
  }, [open]);
  return (
    <>
      {open && <SetupWizard />}
      {unsaved && <UnsavedPrompt />}
    </>
  );
}

/** Asked before a new show when the open show's last edit isn't on disk: the
 *  engine refused it, so there's nothing to save it as. */
function UnsavedPrompt() {
  const name = showName();
  return (
    <Modal
      title="Unsaved edit"
      onClose={() => answerUnsavedPrompt(false)}
      width={460}
      height="auto"
      footer={
        <div className="flex-1 flex items-center justify-end gap-2">
          <Btn onClick={() => answerUnsavedPrompt(true)}>Continue without it</Btn>
          <Btn tone="deck" active onClick={() => answerUnsavedPrompt(false)}>
            Go back and fix it
          </Btn>
        </div>
      }
    >
      <p className="p-4 text-[12px] leading-snug text-fg2">
        The engine refused your last scene edit{name ? <> in <b className="text-fg">{name}</b></> : null}, so it can't be saved. The saved show is
        safe, but the new show will open in its place at the end of setup and that edit will be gone.
      </p>
    </Modal>
  );
}

function stepDone(step: SetupStep, info: ProjectInfo | null): boolean {
  if (!info?.exists) return false;
  const has = (n: string) => !!info.assets[n]?.exists;
  switch (step) {
    case 'show':
      return !!info.canvas;
    case 'photos':
      return has('photo_lit') || has('photo_ambient');
    case 'surface':
      return has('surface_lit') && has('surface');
    case 'segmentation':
      return has('segmentation');
    case 'depth':
      return has('depth') && has('relief');
    case 'regions':
      return info.has_scene;
  }
}

function SetupWizard() {
  const project = useSetup((s) => s.project);
  const step = useSetup((s) => s.step);
  const newShow = useSetup((s) => s.newShow);
  const hubState = useHub((s) => s.status?.state);
  const { info, error } = useProjectInfo(project);
  const restoring = useSetup((s) => (project ? s.restored[project] === 'loading' : false));
  const idx = SETUP_STEPS.findIndex((s) => s.id === step);
  const needsShow = step !== 'show' && (!project || newShow);
  const [commitSlot, setCommitSlot] = useState<HTMLElement | null>(null);

  // A step past Show with no show picked → back to Show.
  useEffect(() => {
    if (needsShow) setSetupStep('show');
  }, [needsShow]);

  const title = (
    <span className="flex items-baseline gap-2">
      Show setup
      {project && !newShow && (
        <>
          <span className="text-fg3 font-normal">·</span>
          <span className="text-fg" title={info?.project_dir}>{project}</span>
          {project !== showName() && <span className="text-[10px] font-normal text-fg3">(not the open show)</span>}
        </>
      )}
    </span>
  );

  const body = (() => {
    if (hubState !== 'up') {
      return (
        <div className="p-6 max-w-[520px] flex flex-col gap-3">
          <Note tone="warn">Show setup runs its tools in the MCP server, which isn't running.</Note>
          <div>
            <Btn tone="deck" active disabled={hubState === 'starting'} onClick={() => ensureHub()}>
              {hubState === 'starting' ? (
                <>
                  <Spinner /> Starting…
                </>
              ) : (
                'Start the MCP server'
              )}
            </Btn>
          </div>
        </div>
      );
    }
    if (step === 'show') return <ShowStep info={newShow ? null : info} />;
    // The saved drafts first: a step that starts without them would load over them.
    if (!info || restoring) {
      return (
        <div className="p-6 flex items-center gap-2 text-[12px] text-fg3">
          {error ? <Note tone="bad">{error}</Note> : <><Spinner /> Loading {project}…</>}
        </div>
      );
    }
    switch (step) {
      case 'photos':
        return <PhotosStep info={info} />;
      case 'surface':
        return <SurfaceStep info={info} />;
      case 'segmentation':
        return <SegmentationStep info={info} />;
      case 'depth':
        return <DepthStep info={info} />;
      case 'regions':
        return <RegionsStep info={info} />;
    }
  })();

  const canMove = !!project && !newShow;

  return (
    <CommitSlot.Provider value={commitSlot}>
    <Modal
      title={title}
      onClose={closeSetup}
      width="min(1720px, 96vw)"
      height="min(94vh, 1200px)"
      footer={
        <>
          <Btn className="shrink-0" disabled={idx <= 0 || !canMove} onClick={() => setSetupStep(SETUP_STEPS[idx - 1].id)}>
            ← Back
          </Btn>
          <div ref={setCommitSlot} className="flex-1 min-w-0 flex items-center justify-end gap-3 h-10" />
        </>
      }
    >
      <div className="flex flex-col h-full min-h-0">
        <nav className="flex items-center gap-1 px-4 py-2 border-b border-line shrink-0">
          {SETUP_STEPS.map((s, i) => {
            const done = canMove && stepDone(s.id, info);
            const active = s.id === step;
            const disabled = s.id !== 'show' && !canMove;
            return (
              <div key={s.id} className="flex items-center gap-1">
                {i > 0 && <span className="w-4 h-px bg-line2" />}
                <button
                  disabled={disabled}
                  onClick={() => setSetupStep(s.id)}
                  className={
                    'flex items-center gap-1.5 h-7 pl-1.5 pr-2.5 rounded-full border text-[12px] font-medium transition-colors ' +
                    (active
                      ? 'bg-deck/20 border-deck/70 text-fg'
                      : disabled
                      ? 'border-line text-fg4 cursor-default'
                      : 'border-line text-fg2 hover:text-fg hover:border-line2')
                  }
                >
                  <span
                    className={
                      'inline-flex items-center justify-center w-[18px] h-[18px] rounded-full text-[10px] font-bold ' +
                      (done ? 'bg-ok/90 text-black' : active ? 'bg-deck text-black' : 'bg-panel2 text-fg3 border border-line')
                    }
                  >
                    {done ? '✓' : i + 1}
                  </span>
                  {s.label}
                </button>
              </div>
            );
          })}
        </nav>
        <div className="flex-1 min-h-0">{body}</div>
      </div>
    </Modal>
    </CommitSlot.Provider>
  );
}
