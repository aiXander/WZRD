// The hub's health lamp — sits with the rig's other lamps
// in the TopBar. Green = attached; amber = starting; red = down (click:
// start it) or port 8787 held by something that isn't a WZRD hub. The
// popover says why and offers Restart hub, and holds the AGENT switch (`state/agentLive.ts`):
// while it's on the lamp itself reads AGENT in the wall's red, so a wall that plays by
// itself is never a surprise.

import { useRef, useState } from 'react';
import { lastAct } from '../state/agentDesk';
import { setAgentLive, useAgentLive } from '../state/agentLive';
import { ensureHub, restartHub, useHub } from '../state/hub';
import { Btn, Dot } from '../ui/primitives';
import { Popover } from '../ui/Popover';

const WORD: Record<string, string> = {
  up: 'MCP',
  starting: 'MCP…',
  down: 'MCP down',
  foreign: 'Port taken',
};

export function HubLamp() {
  const status = useHub((s) => s.status);
  const anchor = useRef<HTMLButtonElement | null>(null);
  const [open, setOpen] = useState(false);
  const state = status?.state ?? 'starting';
  const tone = state === 'up' ? 'ok' : state === 'starting' ? 'warn' : 'bad';
  const busy = state === 'starting';
  const agent = useAgentLive();
  return (
    <>
      <button
        ref={anchor}
        onClick={() => setOpen((o) => !o)}
        title={
          agent && state === 'up'
            ? 'An agent may play the wall. Click for the switch.'
            : state === 'up'
            ? `MCP server running (pid ${status?.pid ?? '?'}) — renders, library, labels`
            : `MCP server ${state}${status?.error ? ': ' + status.error : ''}`
        }
        className={
          'flex items-center gap-1.5 px-2 xl:px-2.5 h-8 shrink-0 rounded-lg bg-bg border border-line text-[11px] ' +
          (state === 'down' || state === 'foreign' ? 'text-bad font-semibold' : agent ? 'text-live font-semibold' : 'text-fg2 hover:text-fg')
        }
      >
        <Dot tone={tone} />
        <span className={state === 'up' && !agent ? 'hidden xl:inline' : ''}>{agent && state === 'up' ? 'AGENT' : WORD[state]}</span>
      </button>
      {open && (
        <Popover anchor={anchor.current} onClose={() => setOpen(false)} width={320}>
          <div className="label px-1 pb-1.5">MCP server</div>
          <div className="px-1 text-[12px] leading-snug">
            {state === 'up' && (
              <>
                Running · pid <span className="num">{status?.pid}</span>
                {status?.version ? <> · v{status.version}</> : null}
              </>
            )}
            {state === 'starting' && 'Starting…'}
            {state === 'down' && 'Not running. Studio still browses the library; renders and labels need the MCP server.'}
            {state === 'foreign' && 'Something else holds port 8787 — quit it, then start the MCP server.'}
          </div>
          {status?.error && state !== 'up' && (
            <div className="mt-1.5 px-1 text-[10px] text-fg3 break-words">{status.error}</div>
          )}
          {status?.media_root && (
            <div className="mt-2 px-1 text-[10px] text-fg3 truncate" title={status.media_root}>
              Library: {status.media_root}
            </div>
          )}
          <label className="flex items-start gap-2 px-1 pt-3 cursor-pointer">
            <input type="checkbox" checked={agent} onChange={(e) => setAgentLive(e.target.checked)} className="mt-[2px] accent-[rgb(var(--live))]" />
            <span className="min-w-0">
              <span className="block text-[12px] font-medium">Agent plays the wall</span>
              <span className="block text-[10px] text-fg3 leading-snug">{(agent && lastAct()) || 'For this show, for 24 hours. Your hands keep working.'}</span>
            </span>
          </label>
          <div className="flex items-center gap-1.5 px-1 pt-3">
            {state === 'up' ? (
              <Btn
                size="sm"
                disabled={busy}
                onClick={() => restartHub()}
                title="Stop the MCP server and start a fresh one. Running renders are lost."
              >
                Restart MCP
              </Btn>
            ) : (
              <Btn size="sm" disabled={busy} onClick={() => ensureHub()} title="Attach to a running MCP server, or start one">
                {busy ? 'Starting…' : 'Start MCP'}
              </Btn>
            )}
          </div>
        </Popover>
      )}
    </>
  );
}
