// The LED cell of the TopBar's health strip: the link that sends the wall's
// colours, light level and masters to the LED rig over OSC (state/ledOut.ts).
// Every launch starts with the link off and the cell greyed out; clicking it
// asks for the LED controller's IP, and Connect turns the link on. While on,
// the dot is the engine's `led` connectivity cell: green = packets leaving,
// amber = host not found / send errors, red = the colour tap failed. UDP has
// no reply: whether the rig receives shows in its own UI.
//
// Below the link, the rig check (src-tauri/src/rig.rs) runs on every open:
// one row per hop (Pi, ledctl, LEDs, wall colours, AKAI, audio), each with
// its fix, and the Pi address it finds fills the IP field.

import { open as openExternal } from '@tauri-apps/plugin-shell';
import { useEffect, useRef, useState } from 'react';
import { checkRig, clearLedError, fixRig, refreshLedOut, startLed, stopLed, useLedOut } from '../state/ledOut';
import { useStore } from '../state/store';
import { Btn, Dot } from '../ui/primitives';
import { Popover } from '../ui/Popover';

const TONE: Record<string, 'ok' | 'warn' | 'bad' | 'off'> = { ok: 'ok', warn: 'warn', down: 'bad', bad: 'bad', off: 'off', skip: 'off' };
const WORD: Record<string, string> = {
  ok: 'Sending',
  warn: 'Not sending',
  down: 'Failed',
  off: 'Off',
};

export function LedLamp() {
  const cell = useStore((s) => s.connectivity?.led);
  const setting = useLedOut((s) => s.setting);
  const error = useLedOut((s) => s.error);
  const anchor = useRef<HTMLButtonElement | null>(null);
  const [open, setOpen] = useState(false);
  const [ip, setIp] = useState('');

  useEffect(() => {
    void refreshLedOut();
  }, []);
  useEffect(() => {
    if (!open) return;
    clearLedError();
    // Prefill with this machine's last IP (settings.json, never the repo).
    setIp(useLedOut.getState().setting?.target ?? '');
    void refreshLedOut();
    void checkRig();
  }, [open]);
  // The check found the Pi: that's where the link should send.
  const found = useLedOut((s) => s.rig?.addr ?? null);
  useEffect(() => {
    if (open && found && !useLedOut.getState().setting?.enabled) {
      setIp((cur) => (cur.split(':')[0] === found ? cur : found));
    }
  }, [open, found]);

  const enabled = setting?.enabled ?? false;
  // Until the engine's next heartbeat (1 s) the cell can trail the switch.
  const status = !enabled ? 'off' : cell && cell.status !== 'off' ? cell.status : 'warn';
  const connect = async () => {
    if (ip.trim() && (await startLed(ip.trim()))) setOpen(false);
  };

  return (
    <>
      <button
        ref={anchor}
        className={`flex items-center gap-1.5 px-2 xl:px-2.5 h-full text-[11px] ${
          enabled ? 'text-fg2 hover:text-fg' : 'text-fg3 opacity-50 hover:opacity-100'
        }`}
        title={
          enabled
            ? `LED link: ${WORD[status] ?? status} → ${setting?.target}${cell?.detail ? ' · ' + cell.detail : ''}`
            : 'LED link off. Click to give the LED controller\'s IP and connect.'
        }
        onClick={() => setOpen((o) => !o)}
      >
        <Dot tone={TONE[status] ?? 'off'} /> <span className="hidden xl:inline">LED</span>
      </button>
      {open && (
        <Popover anchor={anchor.current} onClose={() => setOpen(false)} width={320}>
          <div className="label px-1 pb-1.5">LED link</div>
          {enabled ? (
            <>
              <div className="flex items-center gap-1.5 px-1 text-[11px] text-fg2">
                <Dot tone={TONE[status] ?? 'off'} />
                <span>{WORD[status] ?? status}</span>
                <span className="num text-[10px] text-fg3 truncate flex-1 min-w-0">
                  {setting?.target}
                  {cell?.detail ? ' · ' + cell.detail : ''}
                </span>
                <Btn size="sm" onClick={() => void stopLed()}>
                  Stop
                </Btn>
              </div>
              <div className="mt-1.5 px-1 text-[10px] text-fg3 leading-snug">
                Sent without a reply: whether the LEDs receive shows on the LED controller's own page.
              </div>
            </>
          ) : (
            <>
              <div className="flex items-center gap-1.5 px-1">
                <input
                  autoFocus
                  value={ip}
                  placeholder="LED controller IP"
                  spellCheck={false}
                  onChange={(e) => setIp(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') void connect();
                  }}
                  className="num flex-1 min-w-0 h-[24px] px-1.5 rounded-md bg-bg border border-line text-[11px] text-fg outline-none focus:border-deck select-text"
                />
                <Btn size="sm" disabled={!ip.trim()} onClick={() => void connect()}>
                  Connect
                </Btn>
              </div>
              <div className="mt-1.5 px-1 text-[10px] text-fg3 leading-snug">
                Port 9100 unless you add <span className="num">:port</span>. Sends the wall's colours, light level
                and masters every frame until you stop it or quit WZRD.
              </div>
            </>
          )}
          {error && <div className="mt-2 px-1 text-[10px] text-bad break-words">{error}</div>}
          <RigCheck />
        </Popover>
      )}
    </>
  );
}

/** The rig, hop by hop: what the old terminal wizard `scripts/rig_connect.sh` walked. */
function RigCheck() {
  const rig = useLedOut((s) => s.rig);
  const busy = useLedOut((s) => s.rigBusy);
  const error = useLedOut((s) => s.rigError);
  const [login, setLogin] = useState<string | null>(null);
  const shown = login ?? rig?.ssh ?? '';
  const check = () => void checkRig(shown.trim() || undefined);

  return (
    <div className="mt-2.5 pt-2 border-t border-line px-1">
      <div className="flex items-center gap-1.5 pb-1">
        <span className="label shrink-0">Rig</span>
        <input
          value={shown}
          placeholder="Pi SSH login (user@host)"
          title="How this Mac logs in to the Pi (your SSH keys); saved on this Mac only."
          spellCheck={false}
          onChange={(e) => setLogin(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') check();
          }}
          className="num flex-1 min-w-0 h-[22px] px-1.5 rounded-md bg-bg border border-line text-[10px] text-fg2 outline-none focus:border-deck select-text"
        />
        <Btn size="xs" disabled={busy !== null || !shown.trim()} onClick={check}>
          {busy === 'check' ? 'Checking…' : 'Check'}
        </Btn>
      </div>
      {rig?.rows.map((r) => (
        <div key={r.id} className="flex items-center gap-1.5 h-[20px] text-[11px]">
          <Dot tone={TONE[r.status] ?? 'off'} />
          <span className="w-[44px] shrink-0 text-fg2">{r.label}</span>
          <span className="flex-1 min-w-0 truncate text-[10px] text-fg3" title={r.detail}>
            {r.detail}
          </span>
          {r.fix && (
            <Btn size="xs" disabled={busy !== null} onClick={() => void fixRig(r.fix!.action)}>
              {busy === r.fix.action ? '…' : r.fix.label}
            </Btn>
          )}
        </div>
      ))}
      {error && <div className="mt-1 text-[10px] text-bad break-words">{error}</div>}
      {rig?.page && (
        <button
          className="mt-1 text-[10px] text-fg3 hover:text-fg"
          onClick={() => void openExternal(rig.page!).catch(() => {})}
        >
          ledctl page ↗
        </button>
      )}
    </div>
  );
}
