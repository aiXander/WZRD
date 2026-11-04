// The Audio cell of the TopBar's health strip. The dot is the engine's view of
// the OSC feed. The shell starts the audio feature server at boot, without its
// page (src-tauri/src/audio.rs); a click starts it if it isn't running and opens
// its page in a new tab of the default browser. When its checkout can't be
// found or it fails to start, a click's popover says what to do.

import { useEffect, useRef, useState } from 'react';
import { open as openDialog } from '@tauri-apps/plugin-dialog';
import { open as openExternal } from '@tauri-apps/plugin-shell';
import { IN_TAURI, call } from '../api/transport';
import { useStore } from '../state/store';
import { Btn, Dot } from '../ui/primitives';
import { Popover } from '../ui/Popover';

type Status = {
  state: 'idle' | 'missing' | 'building' | 'starting' | 'running' | 'failed';
  error: string | null;
  settings_path: string | null;
};

const REPO_URL = 'https://github.com/aiXander/Realtime_PyAudio_FFT';

function Link({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noreferrer"
      className="text-deck underline underline-offset-2 hover:text-fg"
      onClick={(e) => {
        if (!IN_TAURI) return;
        e.preventDefault();
        openExternal(href).catch(() => {});
      }}
    >
      {children}
    </a>
  );
}

const isStarting = (s: Status | null) => s?.state === 'building' || s?.state === 'starting';

function face(status: Status | null, fresh: string | undefined, known: boolean) {
  const phase = isStarting(status) ? status!.state : null;
  if (phase) {
    return { tone: 'warn', word: phase === 'building' ? 'Building…' : 'Starting…', showWord: true, title: 'Starting the audio server…' } as const;
  }
  const tone = fresh === 'fresh' ? 'ok' : fresh === 'stale' ? 'warn' : known ? 'bad' : 'off';
  const title =
    fresh === 'fresh'
      ? "Audio feed: fresh. Click to open the audio server's tuning page in your browser."
      : `Audio feed: ${fresh ?? 'unknown'}. Click to start the audio server (if it isn't running) and open its tuning page.`;
  return { tone, word: 'Audio', showWord: false, title } as const;
}

function MissingHelp({ settingsPath, linkError, busy, onChoose }: { settingsPath: string | null; linkError: string | null; busy: boolean; onChoose: () => void }) {
  return (
    <>
      <div className="label px-1 pb-1.5">Audio server not found</div>
      <div className="px-1 text-[12px] leading-snug space-y-2">
        <p>Beats and levels come from a separate app that isn't on this machine yet, or that WZRD can't find.</p>
        <ol className="list-decimal pl-4 space-y-1.5">
          <li>
            Clone <Link href={REPO_URL}>github.com/aiXander/Realtime_PyAudio_FFT</Link> on its Rust branch:
            <code className="num block mt-1 text-[10px] text-fg2 break-all select-text">
              git clone -b rust-engine {REPO_URL}
            </code>
          </li>
          <li>
            Install <Link href="https://rustup.rs">Rust</Link>, if you don't have it. WZRD builds the server on the
            first start, which takes a few minutes.
          </li>
          <li>Link the folder below. WZRD remembers it, so it works on every launch.</li>
        </ol>
      </div>
      {linkError && <div className="mt-2 px-1 text-[10px] text-bad break-words">{linkError}</div>}
      <div className="flex items-center gap-1.5 px-1 pt-3">
        <Btn size="sm" disabled={busy} onClick={onChoose}>
          Choose folder…
        </Btn>
      </div>
      {settingsPath && <div className="mt-2 px-1 text-[10px] text-fg3 break-all">Saved in {settingsPath}</div>}
    </>
  );
}

function FailedHelp({ error, linkError, busy, onRetry, onChoose }: { error: string | null; linkError: string | null; busy: boolean; onRetry: () => void; onChoose: () => void }) {
  return (
    <>
      <div className="label px-1 pb-1.5">Audio server didn't start</div>
      <pre className="px-1 text-[10px] text-fg2 whitespace-pre-wrap break-words max-h-48 overflow-auto">{error}</pre>
      {linkError && <div className="mt-2 px-1 text-[10px] text-bad break-words">{linkError}</div>}
      <div className="flex items-center gap-1.5 px-1 pt-3">
        <Btn size="sm" disabled={busy} onClick={onRetry}>
          Try again
        </Btn>
        <Btn size="sm" tone="ghost" disabled={busy} onClick={onChoose}>
          Choose another folder…
        </Btn>
      </div>
    </>
  );
}

async function askForFolder(): Promise<string | null> {
  if (!IN_TAURI) return window.prompt('Absolute path of the Realtime_PyAudio_FFT folder');
  const r = await openDialog({ directory: true, multiple: false, title: 'The Realtime_PyAudio_FFT folder' });
  return typeof r === 'string' ? r : null;
}

export function AudioLamp() {
  const fresh = useStore((s) => s.audioFresh);
  const anchor = useRef<HTMLButtonElement | null>(null);
  const [status, setStatus] = useState<Status | null>(null);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState(false);
  const [linkError, setLinkError] = useState<string | null>(null);

  // A start can take minutes (first build): show its phase while it runs,
  // the boot start's included.
  useEffect(() => {
    call<Status>('audio_server_status').then(setStatus).catch(() => {});
  }, []);
  const polling = busy || isStarting(status);
  useEffect(() => {
    if (!polling) return;
    const timer = setInterval(() => {
      call<Status>('audio_server_status').then(setStatus).catch(() => {});
    }, 500);
    return () => clearInterval(timer);
  }, [polling]);

  const start = async () => {
    setBusy(true);
    setLinkError(null);
    try {
      const s = await call<Status>('audio_server_start');
      setStatus(s);
      setOpen(s.state === 'missing' || s.state === 'failed');
    } catch (e) {
      setStatus({ state: 'failed', error: String(e), settings_path: status?.settings_path ?? null });
      setOpen(true);
    } finally {
      setBusy(false);
    }
  };

  const chooseFolder = async () => {
    const path = await askForFolder();
    if (!path) return;
    try {
      await call('audio_server_link', { path });
      await start();
    } catch (e) {
      setLinkError(String(e));
    }
  };

  const look = face(status, fresh?.state, !!fresh);
  const help = open && (status?.state === 'missing' || status?.state === 'failed') ? status : null;

  return (
    <>
      <button
        ref={anchor}
        className="flex items-center gap-1.5 px-2 xl:px-2.5 h-full text-[11px] text-fg2 hover:text-fg"
        title={look.title}
        disabled={busy}
        onClick={start}
      >
        <Dot tone={look.tone} /> <span className={look.showWord ? '' : 'hidden xl:inline'}>{look.word}</span>
      </button>
      {help && (
        <Popover anchor={anchor.current} onClose={() => setOpen(false)} width={help.state === 'missing' ? 340 : 380}>
          {help.state === 'missing' ? (
            <MissingHelp settingsPath={help.settings_path} linkError={linkError} busy={busy} onChoose={chooseFolder} />
          ) : (
            <FailedHelp error={help.error} linkError={linkError} busy={busy} onRetry={start} onChoose={chooseFolder} />
          )}
        </Popover>
      )}
    </>
  );
}
