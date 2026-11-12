// The project switcher + engine recovery.
//
// A project is a folder with a scene.json under the projects root; recent
// scenes (anywhere on disk) come first. Opening one re-roots the in-process
// engine on that folder — its own pack, alignment and session (masters,
// knobs; effects are the one shared library) — in a few hundred ms. The projector goes dark
// for that moment, so opening takes two clicks: arm, then confirm.

import { useEffect, useRef, useState } from 'react';
import { autosaveSetEnabled, autosaveStatus, projectsList, type AutosaveStatus, type ProjectEntry } from '../api/ipc';
import { projectInfo } from '../api/project';
import { deleteProject, openProject, restartEngine, restoreAutosave, saveProjectAs } from '../state/actions';
import { relinkMissing, useDecks } from '../state/decks';
import { openSetup, startNewShow } from '../state/setup';
import { useStore } from '../state/store';
import { Modal } from '../ui/media/Modal';
import { Popover } from '../ui/Popover';
import { Btn, Dot } from '../ui/primitives';

function ago(ms: number | null, now = Date.now()): string {
  if (!ms) return '';
  const s = (now - ms) / 1000;
  if (s < 90) return 'just now';
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

export function ProjectMenu() {
  const project = useStore((s) => s.project);
  const running = useStore((s) => s.engineRunning);
  const anchor = useRef<HTMLButtonElement | null>(null);
  const [open, setOpen] = useState(false);
  const [deleting, setDeleting] = useState<ProjectEntry | null>(null);

  return (
    <>
      <button
        ref={anchor}
        onClick={() => setOpen((o) => !o)}
        title={project ? `${project.scene_path}\nSwitch project · restart engine` : 'Open a project'}
        className={
          'flex items-center gap-1.5 h-7 max-w-[220px] min-w-0 px-2 rounded-md border text-[12px] ' +
          (open ? 'bg-raised border-line2 text-fg' : 'border-line text-fg2 hover:text-fg hover:bg-raised')
        }
      >
        {!running && <Dot tone="bad" />}
        <span className="truncate font-medium">{project?.name || 'No project'}</span>
        <span className="text-fg3 text-[10px]">▾</span>
      </button>
      {open && (
        <ProjectList
          anchor={anchor.current}
          onClose={() => setOpen(false)}
          onDelete={(p) => {
            setOpen(false);
            setDeleting(p);
          }}
        />
      )}
      {deleting && (
        <DeleteProjectModal
          project={deleting}
          onDone={() => {
            setDeleting(null);
            setOpen(true);
          }}
        />
      )}
    </>
  );
}

/** Lives in ProjectMenu, not the list: the popover closes on any press outside
 *  itself and paints above modals, so it closes first and reopens after. */
function DeleteProjectModal({ project, onDone }: { project: ProjectEntry; onDone: () => void }) {
  const [busy, setBusy] = useState(false);
  return (
    <Modal
      title={`Delete “${project.name}”?`}
      onClose={onDone}
      width={440}
      height="auto"
      closeOnBackdrop
      footer={
        <>
          <div className="flex-1" />
          <Btn size="sm" disabled={busy} onClick={onDone}>
            Cancel
          </Btn>
          <Btn
            size="sm"
            tone="danger"
            active
            disabled={busy}
            onClick={async () => {
              setBusy(true);
              await deleteProject(project);
              onDone();
            }}
          >
            {busy ? 'Deleting…' : 'Move to Trash'}
          </Btn>
        </>
      }
    >
      <div className="flex flex-col gap-2 p-4 text-[12px] leading-snug text-fg2">
        <p>This moves the whole show folder to the Trash, including any media inside it. You can put it back from the Trash in Finder.</p>
        <p>Shows made from it with Save as… play clips from this folder, so those clips will go missing.</p>
        <p className="text-[10px] text-fg3 break-all">{project.dir}</p>
      </div>
    </Modal>
  );
}

function ProjectList({
  anchor,
  onClose,
  onDelete,
}: {
  anchor: HTMLElement | null;
  onClose: () => void;
  onDelete: (p: ProjectEntry) => void;
}) {
  const running = useStore((s) => s.engineRunning);
  const engineError = useStore((s) => s.engineError);
  const [list, setList] = useState<{ root: string; projects: ProjectEntry[] } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [armed, setArmed] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Shows still in setup (no regions built, so no scene.json yet) can't open
  // on the wall; list them anyway so they don't vanish, opening Show setup.
  const [shows, setShows] = useState<string[]>([]);

  useEffect(() => {
    projectsList()
      .then(setList)
      .catch((e) => setErr(String(e)));
    projectInfo()
      .then((i) => setShows(i.existing_projects))
      .catch(() => {});
  }, []);
  const playable = new Set(list?.projects.filter((p) => p.in_root && p.dir).map((p) => p.dir!.split('/').pop()));
  const inSetup = list ? shows.filter((n) => !playable.has(n)) : [];

  async function go(p: ProjectEntry) {
    if (armed !== p.scene_path) return setArmed(p.scene_path);
    setBusy(true);
    await openProject(p.scene_path);
    setBusy(false);
    onClose();
  }

  async function restart() {
    setBusy(true);
    await restartEngine();
    setBusy(false);
    onClose();
  }

  return (
    <Popover anchor={anchor} onClose={onClose} width={360}>
      <div className="flex items-baseline gap-2 px-1 pb-2">
        <span className="label">Projects</span>
        <span className="text-[10px] text-fg4 truncate" title={list?.root}>
          {list?.root}
        </span>
      </div>
      <div className="flex flex-col gap-0.5 max-h-[50vh] overflow-auto">
        {err && <div className="p-2 text-[11px] text-bad">{err}</div>}
        {list && list.projects.length === 0 && inSetup.length === 0 && (
          <div className="p-2 text-[11px] text-fg3 leading-snug">
            No project folder with a scene.json under the projects root yet — start one with{' '}
            <b className="text-fg2">New show…</b> below (its last step writes a starter scene).
          </div>
        )}
        {list?.projects.map((p) => {
          const isArmed = armed === p.scene_path;
          return (
            <div
              key={p.scene_path}
              className={
                'group flex items-center rounded-md border ' +
                (p.current
                  ? 'border-transparent bg-panel2'
                  : isArmed
                  ? 'border-amber/70 bg-amber/10'
                  : 'border-transparent hover:bg-panel2')
              }
            >
              <button
                disabled={busy || p.current}
                onClick={() => go(p)}
                title={p.scene_path}
                className={'flex flex-1 min-w-0 items-center gap-2 px-2 py-1.5 text-left ' + (p.current ? 'cursor-default' : '')}
              >
                <div className="min-w-0 flex-1">
                  <div className="text-[12px] font-medium truncate">{p.name}</div>
                  <div className="text-[10px] text-fg3 truncate">
                    {isArmed
                      ? 'Click again to open — the wall goes dark for a moment'
                      : [p.in_root ? null : p.dir, ago(p.opened_ms)].filter(Boolean).join(' · ') || 'never opened here'}
                  </div>
                </div>
                {p.current && (
                  <span className="flex items-center gap-1 text-[10px] text-fg2">
                    <Dot tone={running ? 'ok' : 'bad'} /> open
                  </span>
                )}
                {isArmed && <span className="text-[10px] font-bold text-amber">OPEN</span>}
              </button>
              {p.deletable && (
                <button
                  disabled={busy}
                  onClick={() => onDelete(p)}
                  title="Delete this show…"
                  aria-label={`Delete ${p.name}`}
                  className="shrink-0 w-7 h-7 mr-1 rounded-md text-[13px] text-fg3 opacity-0 group-hover:opacity-100 focus:opacity-100 hover:text-bad hover:bg-bad/15"
                >
                  ✕
                </button>
              )}
            </div>
          );
        })}
        {inSetup.map((name) => (
          <button
            key={name}
            onClick={() => {
              openSetup({ project: name });
              onClose();
            }}
            title="Not playable yet: its regions aren't built. Opens Show setup where you left it."
            className="flex items-center gap-2 px-2 py-1.5 rounded-md border border-transparent text-left hover:bg-panel2"
          >
            <div className="min-w-0 flex-1">
              <div className="text-[12px] font-medium truncate text-fg2">{name}</div>
              <div className="text-[10px] text-fg3 truncate">in setup · opens Show setup</div>
            </div>
          </button>
        ))}
      </div>
      <ShowSetupRow onClose={onClose} />
      <SaveAs busy={busy} setBusy={setBusy} onDone={onClose} />
      <AutosaveRow onDone={onClose} />
      <div className="flex items-center gap-2 mt-2 pt-2 border-t border-line">
        <Btn size="sm" tone={running ? 'solid' : 'danger'} active={!running} onClick={restart} title="Re-boot the engine on this project (session + alignment are saved first)">
          {busy ? 'Working…' : '↻ Restart engine'}
        </Btn>
        <RelinkButton />
        {!running && engineError && (
          <span className="text-[10px] text-bad truncate" title={engineError}>
            {engineError}
          </span>
        )}
      </div>
    </Popover>
  );
}

/** Relink: find clips that moved and point the show at them. Shows the count
 *  of missing deck slots when there are any. */
function RelinkButton() {
  const n = useDecks((s) => s.missing.size);
  const [busy, setBusy] = useState(false);
  return (
    <Btn
      size="sm"
      tone={n ? 'danger' : 'solid'}
      disabled={busy}
      onClick={async () => {
        setBusy(true);
        await relinkMissing();
        setBusy(false);
      }}
      title="Find clips whose file moved (same render id, same fingerprint, then a walk of the library roots) and fix the decks and scene"
    >
      {busy ? 'Searching…' : `Relink missing${n ? ` (${n})` : ''}`}
    </Btn>
  );
}

/** Show setup (docs/TODO/show-setup.md): photos → surface → segmentation →
 *  regions, for a new show or this one. */
function ShowSetupRow({ onClose }: { onClose: () => void }) {
  const project = useStore((s) => s.project);
  const go = (newShow: boolean) => {
    if (newShow) void startNewShow();
    else openSetup();
    onClose();
  };
  return (
    <div className="flex items-center gap-2 mt-2 pt-2 border-t border-line">
      <Btn size="sm" tone="deck" onClick={() => go(true)} title="Make a new show: canvas, photos, surface, regions, pack">
        New show…
      </Btn>
      {project && (
        <Btn size="sm" tone="deck" active onClick={() => go(false)} title="Photos, surface, segmentation and regions for this show">
          Show setup…
        </Btn>
      )}
    </div>
  );
}

/** "Save as…": everything autosaves; this forks the show into a
 *  sibling folder (clips referenced, not copied) and opens the fork. */
function SaveAs({ busy, setBusy, onDone }: { busy: boolean; setBusy: (b: boolean) => void; onDone: () => void }) {
  const project = useStore((s) => s.project);
  const [name, setName] = useState<string | null>(null);
  if (!project) return null;
  const submit = async () => {
    if (!name?.trim()) return;
    setBusy(true);
    const ok = await saveProjectAs(name.trim());
    setBusy(false);
    if (ok) onDone();
  };
  return (
    <div className="flex items-center gap-2 mt-2 pt-2 border-t border-line">
      {name == null ? (
        <Btn size="sm" disabled={busy} onClick={() => setName(`${project.dir.split('/').pop()}-copy`)} title="Fork this show (scene, effects, decks, session, alignment, pack — clips stay referenced) and open the copy. Everything else saves itself.">
          Save as…
        </Btn>
      ) : (
        <>
          <input
            autoFocus
            value={name}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === 'Enter') submit();
              if (e.key === 'Escape') setName(null);
            }}
            onFocus={(e) => e.target.select()}
            className="flex-1 min-w-0 h-7 px-2 text-[12px] rounded-md bg-bg border border-line2 outline-none"
            placeholder="new show folder name"
          />
          <Btn size="sm" tone="solid" disabled={busy || !name.trim()} onClick={submit}>
            {busy ? 'Saving…' : 'Save'}
          </Btn>
        </>
      )}
    </div>
  );
}

const SNAPSHOT_HELP =
  'A snapshot of this show every 2 minutes while it changes: the scene on the wall, the design scene, session, alignment, decks and effects. Restoring rolls back to it and restarts the engine; media and anything newer that it doesn’t name stay as they are.';

/** Rolling back replaces the show, so it takes two clicks: arm, then confirm. */
function RestoreButton({ label, onDone }: { label: string; onDone?: () => void }) {
  const [armed, setArmed] = useState(false);
  const [busy, setBusy] = useState(false);
  return (
    <Btn
      size="sm"
      tone={armed ? 'danger' : 'solid'}
      active={armed}
      disabled={busy}
      title={SNAPSHOT_HELP}
      onClick={async () => {
        if (!armed) return setArmed(true);
        setBusy(true);
        const ok = await restoreAutosave();
        setBusy(false);
        setArmed(false);
        if (ok) onDone?.();
      }}
    >
      {busy ? 'Restoring…' : armed ? 'Click again to replace the show' : label}
    </Btn>
  );
}

/** Auto-save: the on/off switch, how old the snapshot is, and the way back. */
function AutosaveRow({ onDone }: { onDone: () => void }) {
  const [status, setStatus] = useState<AutosaveStatus | null>(null);
  useEffect(() => {
    autosaveStatus().then(setStatus).catch(() => {});
  }, []);
  if (!status) return null;
  const saved = status.saved_ms != null ? ago(status.saved_ms, status.now_ms) : null;
  return (
    <div className="flex items-center gap-2 mt-2 pt-2 border-t border-line min-h-[28px]">
      <label className="flex items-center gap-1.5 text-[12px] whitespace-nowrap cursor-pointer" title={SNAPSHOT_HELP}>
        <input
          type="checkbox"
          checked={status.enabled}
          onChange={(e) => {
            const enabled = e.target.checked;
            setStatus({ ...status, enabled });
            autosaveSetEnabled(enabled).catch((err) => useStore.getState().toast(String(err), 'bad'));
          }}
        />
        Auto-save
      </label>
      <span className="flex-1 min-w-0 truncate text-[10px] text-fg3">{saved ? `saved ${saved}` : 'no snapshot yet'}</span>
      {saved && <RestoreButton label="Restore" onDone={onDone} />}
    </div>
  );
}

/** Restore on the engine-down banner, when this show has a snapshot. */
function BannerRestore({ project }: { project: string }) {
  const [saved, setSaved] = useState<string | null>(null);
  useEffect(() => {
    autosaveStatus()
      .then((s) => setSaved(s.saved_ms != null ? ago(s.saved_ms, s.now_ms) : null))
      .catch(() => setSaved(null));
  }, [project]);
  return saved ? <RestoreButton label={`Restore save from ${saved}`} /> : null;
}

/** Full-width strip under the top bar while the engine is down: the reason
 *  and the one click that brings it back. */
export function EngineDownBanner() {
  const running = useStore((s) => s.engineRunning);
  const engineError = useStore((s) => s.engineError);
  const project = useStore((s) => s.project);
  const [busy, setBusy] = useState(false);
  if (running || !project) return null;
  return (
    <div className="flex items-center gap-3 h-9 px-3 shrink-0 bg-bad/15 border-b border-bad/60 text-[12px]">
      <Dot tone="bad" />
      <span className="font-semibold">Engine stopped</span>
      <span className="text-fg2 truncate flex-1" title={engineError ?? undefined}>
        {engineError ?? 'The render thread exited.'} — scene, session and alignment on disk are intact.
      </span>
      <BannerRestore project={project.scene_path} />
      <Btn
        size="sm"
        tone="danger"
        active
        onClick={async () => {
          setBusy(true);
          await restartEngine();
          setBusy(false);
        }}
      >
        {busy ? 'Restarting…' : '↻ Restart engine'}
      </Btn>
    </div>
  );
}
