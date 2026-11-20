// Studio's left column (A2): a fuzzy search over folder and file names, the
// library home + extra roots (L1), each a lazily expanded folder tree, "Index
// this folder" (S3 — a deep index; opening a folder already indexes it), and
// "+ Add folder…" for a new root indexed in place (S2: never moved). The
// open folder is always revealed (ancestors expanded, row highlighted and
// scrolled into view) — the grid's breadcrumb opens folders too.

import { useDeferredValue, useEffect, useMemo, useRef, useState } from 'react';
import { open as openDialog } from '@tauri-apps/plugin-dialog';
import { addRoot, indexFolder, libraryNames, removeRoot, type Root, type RootNames } from '../../api/hub';
import { IN_TAURI } from '../../api/transport';
import { useHub } from '../../state/hub';
import { prepareEntries, searchLibrary, type LibraryEntry } from '../../state/librarySearch';
import { loadRoots, openDir, openFile, refreshTree, revealInTree, short, toggleTree, useStudio } from '../../state/studio';
import { useStore } from '../../state/store';
import { Modal } from '../../ui/media/Modal';
import { Btn } from '../../ui/primitives';

export function FolderTree() {
  const hubState = useHub((s) => s.status?.state);
  const roots = useStudio((s) => s.roots);
  const dir = useStudio((s) => s.dir);
  const reload = loadRoots;
  useEffect(() => {
    reload();
  }, [hubState]);
  useEffect(() => {
    if (dir && roots.length) revealInTree(dir);
  }, [dir, roots]);

  const add = async () => {
    let path: string | null = null;
    if (IN_TAURI) {
      const r = await openDialog({ directory: true, multiple: false, title: 'Index a folder in place' });
      path = typeof r === 'string' ? r : null;
    } else {
      path = window.prompt('Absolute folder path to index in place');
    }
    if (!path) return;
    try {
      await addRoot(path);
      await reload();
      openDir(path);
    } catch (e) {
      useStore.getState().toast(`Add folder failed: ${e}`, 'bad');
    }
  };

  return (
    <section className="h-full min-h-0 flex flex-col border border-line rounded-lg bg-panel">
      <header className="flex items-center gap-2 h-8 px-3 border-b border-line shrink-0">
        <button
          type="button"
          onClick={() => refreshTree().catch((e) => useStore.getState().toast(`Refresh failed: ${e}`, 'bad'))}
          disabled={hubState !== 'up'}
          title="Re-read the library folders from disk (after adding or deleting folders outside the app)"
          className="-ml-1 w-5 h-5 grid place-items-center rounded text-[13px] leading-none text-fg2 hover:text-fg hover:bg-raised disabled:opacity-40"
        >
          ↻
        </button>
        <div className="label">Library</div>
        <div className="flex-1" />
        <Btn size="xs" tone="ghost" onClick={add} disabled={hubState !== 'up'} title="Index another folder in place (e.g. ~/Visuals)">
          + Add folder…
        </Btn>
      </header>
      <LibrarySearch roots={roots}>
        {roots.map((r) => (
          <RootRow key={r.path} root={r} onRemoved={reload} />
        ))}
      </LibrarySearch>
      <footer className="p-2 border-t border-line shrink-0">
        <IndexButton dir={dir} />
      </footer>
    </section>
  );
}

const rootName = (root: Root) => (root.home ? 'WZRD media' : root.path.split('/').pop() || root.path);

/** Rows drawn per search: the good hits are on top, more only slows typing. */
const SHOWN_HITS = 200;
/** Arrow keys walk the hits with the grid + monitor following, once they settle. */
const ARROW_OPEN_MS = 150;

/** The search box above the tree. With text in it, a ranked flat list of folders
 *  and files replaces the tree (`children`). A click opens the hit and keeps the
 *  list, to try several; ↑↓ does the same; Enter opens it and goes back to the
 *  tree; Esc clears. The names are re-read from disk each time the box takes focus. */
function LibrarySearch({ roots, children }: { roots: Root[]; children: React.ReactNode }) {
  const [query, setQuery] = useState('');
  const [names, setNames] = useState<RootNames[] | null>(null);
  const [active, setActive] = useState(0);
  const deferred = useDeferredValue(query);
  const list = useRef<HTMLDivElement | null>(null);
  const arrowTimer = useRef<ReturnType<typeof setTimeout>>();
  useEffect(() => () => clearTimeout(arrowTimer.current), []);

  const entries = useMemo(() => {
    if (!names) return [];
    const label = (path: string) => {
      const root = roots.find((r) => r.path === path);
      return root ? rootName(root) : path.split('/').pop() || path;
    };
    return prepareEntries(names, label);
  }, [names, roots]);
  const hits = useMemo(() => searchLibrary(deferred, entries), [deferred, entries]);
  const shown = hits.slice(0, SHOWN_HITS);

  useEffect(() => setActive(0), [deferred]);
  useEffect(() => {
    list.current?.children[active]?.scrollIntoView({ block: 'nearest' });
  }, [active]);

  const load = () =>
    libraryNames()
      .then(setNames)
      .catch((e) => useStore.getState().toast(`Library search: ${e}`, 'bad'));
  const open = (entry: LibraryEntry) => (entry.isDir ? openDir(entry.path) : openFile(entry.path));

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Escape') {
      e.stopPropagation();
      if (query) setQuery('');
      else e.currentTarget.blur();
    } else if (e.key === 'Enter') {
      if (!shown[active]) return;
      clearTimeout(arrowTimer.current);
      open(shown[active].entry);
      setQuery('');
      e.currentTarget.blur();
    } else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && shown.length) {
      e.preventDefault();
      const next = Math.max(0, Math.min(shown.length - 1, active + (e.key === 'ArrowDown' ? 1 : -1)));
      setActive(next);
      clearTimeout(arrowTimer.current);
      arrowTimer.current = setTimeout(() => open(shown[next].entry), ARROW_OPEN_MS);
    }
  };

  return (
    <>
      <div className="relative p-1.5 border-b border-line shrink-0">
        <input
          value={query}
          spellCheck={false}
          autoCorrect="off"
          autoCapitalize="off"
          placeholder="Search folders and files…"
          aria-label="Search the library"
          onFocus={load}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKeyDown}
          className="h-6 w-full rounded border border-line bg-panel2 pl-1.5 pr-5 text-[11px] outline-none placeholder:text-fg4 focus:border-line2"
        />
        {query && (
          <button
            type="button"
            aria-label="Clear search"
            title="Clear (Esc)"
            onClick={() => setQuery('')}
            className="absolute right-2.5 top-1/2 -translate-y-1/2 px-0.5 text-[11px] leading-none text-fg3 hover:text-fg"
          >
            ×
          </button>
        )}
      </div>
      {!query.trim() ? (
        <div className="flex-1 min-h-0 overflow-y-auto py-1 text-[12px]">{children}</div>
      ) : (
        <div ref={list} className="flex-1 min-h-0 overflow-y-auto py-1 text-[12px]">
          {shown.map(({ entry }, i) => (
            <HitRow
              key={entry.path}
              entry={entry}
              active={i === active}
              onClick={() => {
                clearTimeout(arrowTimer.current);
                setActive(i);
                open(entry);
              }}
            />
          ))}
          {!shown.length && (
            <div className="px-3 py-2 text-[11px] text-fg3">{names ? 'Nothing matches' : 'Reading folders…'}</div>
          )}
          {hits.length > shown.length && (
            <div className="px-3 py-2 text-[10px] text-fg3">
              Best {shown.length} of {hits.length}: type more to narrow it down
            </div>
          )}
        </div>
      )}
    </>
  );
}

function HitRow({ entry, active, onClick }: { entry: LibraryEntry; active: boolean; onClick: () => void }) {
  return (
    <div
      className={
        'flex flex-col justify-center h-9 px-3 cursor-pointer ' +
        (active ? 'bg-raised text-fg' : 'text-fg2 hover:bg-panel2 hover:text-fg')
      }
      title={entry.path}
      onClick={onClick}
    >
      <div className="truncate">
        {entry.isDir && <span className="text-fg3">▸ </span>}
        {entry.name}
      </div>
      {entry.where && <div className="truncate text-[10px] text-fg3">{entry.where}</div>}
    </div>
  );
}

function RootRow({ root, onRemoved }: { root: Root; onRemoved: () => void }) {
  const name = rootName(root);
  const [removing, setRemoving] = useState(false);
  return (
    <>
      <Node
        path={root.path}
        name={name}
        depth={0}
        title={root.path}
        end={
          // The home and projects roots are permanent: the hub refuses to remove them.
          !root.home && !root.projects ? (
            <button
              className="w-4 h-4 shrink-0 text-[10px] leading-none text-fg3 hover:text-bad"
              title="Remove from library (files are not touched)"
              aria-label={`Remove ${name} from library`}
              onClick={(e) => {
                e.stopPropagation();
                setRemoving(true);
              }}
            >
              ✕
            </button>
          ) : undefined
        }
      />
      {removing && (
        <RemoveRootModal root={root} name={name} onRemoved={onRemoved} onClose={() => setRemoving(false)} />
      )}
    </>
  );
}

function RemoveRootModal({
  root,
  name,
  onRemoved,
  onClose,
}: {
  root: Root;
  name: string;
  onRemoved: () => void;
  onClose: () => void;
}) {
  const [busy, setBusy] = useState(false);
  return (
    <Modal
      title={`Remove “${name}” from the library?`}
      onClose={onClose}
      width={440}
      height="auto"
      closeOnBackdrop
      footer={
        <>
          <div className="flex-1" />
          <Btn size="sm" disabled={busy} onClick={onClose}>
            Cancel
          </Btn>
          <Btn
            size="sm"
            tone="danger"
            active
            disabled={busy}
            onClick={async () => {
              setBusy(true);
              try {
                await removeRoot(root.path);
                onRemoved();
              } catch (e) {
                useStore.getState().toast(`${e}`, 'bad');
              }
              onClose();
            }}
          >
            {busy ? 'Removing…' : 'Remove'}
          </Btn>
        </>
      }
    >
      <div className="flex flex-col gap-2 p-4 text-[12px] leading-snug text-fg2">
        <p>Studio stops listing this folder. The files stay where they are, and their scores and tags come back if you add the folder again.</p>
        <p className="text-[10px] text-fg3 break-all">{root.path}</p>
      </div>
    </Modal>
  );
}

function Node({
  path,
  name,
  depth,
  title,
  end,
}: {
  path: string;
  name: string;
  depth: number;
  title?: string;
  end?: React.ReactNode;
}) {
  const children = useStudio((s) => s.expanded[path]);
  const current = useStudio((s) => s.dir === path);
  const row = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (current) row.current?.scrollIntoView({ block: 'nearest' });
  }, [current]);
  return (
    <>
      <div
        ref={row}
        data-folder-path={path}
        className={
          'flex items-center gap-1 h-6 pr-2 cursor-pointer whitespace-nowrap ' +
          (current ? 'bg-raised text-fg' : 'text-fg2 hover:bg-panel2 hover:text-fg')
        }
        style={{ paddingLeft: 6 + depth * 12 }}
        title={title ?? short(path)}
        onClick={() => {
          openDir(path);
          toggleTree(path);
        }}
      >
        <button
          className="w-4 text-fg3 hover:text-fg shrink-0"
          onClick={(e) => {
            e.stopPropagation();
            toggleTree(path);
          }}
        >
          {children ? '▾' : '▸'}
        </button>
        <span className="truncate flex-1">{name}</span>
        {end}
      </div>
      {children?.map((c) => (
        <Node key={c.path} path={c.path} name={c.name} depth={depth + 1} />
      ))}
    </>
  );
}

function IndexButton({ dir }: { dir: string | null }) {
  const hubState = useHub((s) => s.status?.state);
  const [busy, setBusy] = useState(false);
  return (
    <Btn
      size="sm"
      className="w-full"
      disabled={!dir || hubState !== 'up' || busy}
      title="Index every media file below this folder (fingerprint, probe, thumbnail)"
      onClick={async () => {
        if (!dir) return;
        setBusy(true);
        try {
          const r = await indexFolder(dir, true);
          useStore.getState().toast(`Indexing ${r.queued} of ${r.files} files below ${short(dir)}`, 'ok');
        } catch (e) {
          useStore.getState().toast(`Index failed: ${e}`, 'bad');
        } finally {
          setBusy(false);
        }
      }}
    >
      Index this folder
    </Btn>
  );
}
