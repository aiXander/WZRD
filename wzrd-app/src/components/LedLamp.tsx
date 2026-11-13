// The LED cell of the TopBar's health strip: the link that sends the wall's
// colours, light level and masters to the LED rig over OSC (state/ledOut.ts).
// The dot is the engine's `led` connectivity cell: grey = off, green = packets
// leaving, amber = host not found / send errors, red = the colour tap failed.
// UDP has no reply: whether the rig receives shows in its own UI.

import { useEffect, useRef, useState } from 'react';
import { refreshLedOut, setLedEnabled, setLedTarget, useLedOut } from '../state/ledOut';
import { useStore } from '../state/store';
import { Btn, Dot } from '../ui/primitives';
import { Popover } from '../ui/Popover';

const TONE: Record<string, 'ok' | 'warn' | 'bad' | 'off'> = { ok: 'ok', warn: 'warn', down: 'bad', off: 'off' };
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
  const [draft, setDraft] = useState<string | null>(null);

  useEffect(() => {
    void refreshLedOut();
  }, []);
  useEffect(() => {
    if (open) void refreshLedOut();
    else setDraft(null);
  }, [open]);

  const enabled = setting?.enabled ?? false;
  // Until the engine's next heartbeat (1 s) the cell can trail the switch.
  const status = !enabled ? 'off' : cell && cell.status !== 'off' ? cell.status : 'warn';
  const target = draft ?? setting?.target ?? '';
  const dirty = draft !== null && draft.trim() !== (setting?.target ?? '');
  const commit = () => {
    if (dirty) void setLedTarget(draft!.trim());
    setDraft(null);
  };

  return (
    <>
      <button
        ref={anchor}
        className="flex items-center gap-1.5 px-2 xl:px-2.5 h-full text-[11px] text-fg2 hover:text-fg"
        title={
          enabled
            ? `LED link: ${WORD[status] ?? status}${cell?.detail ? ' · ' + cell.detail : ''}`
            : 'LED link off. Click to send the wall\'s colours to the LED rig.'
        }
        onClick={() => setOpen((o) => !o)}
      >
        <Dot tone={TONE[status] ?? 'off'} /> <span className="hidden xl:inline">LED</span>
      </button>
      {open && (
        <Popover anchor={anchor.current} onClose={() => setOpen(false)} width={300}>
          <div className="label px-1 pb-1.5">LED link</div>
          <label className="flex items-start gap-2 px-1 py-1 cursor-pointer">
            <input
              type="checkbox"
              checked={enabled}
              onChange={(e) => void setLedEnabled(e.target.checked)}
              className="mt-[2px] accent-[rgb(var(--deck))]"
            />
            <span className="min-w-0">
              <span className="block text-[12px] font-medium">Send the wall to the LEDs</span>
              <span className="block text-[10px] text-fg3 leading-snug">
                Colours, light level and the brightness and saturation masters, every frame. Stays on across
                restarts.
              </span>
            </span>
          </label>
          <div className="px-1 pt-2">
            <div className="text-[10px] text-fg3 pb-1">LED controller (host or host:port, port 9100 if left out)</div>
            <div className="flex items-center gap-1.5">
              <input
                value={target}
                placeholder="ledpi.local"
                spellCheck={false}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') commit();
                  if (e.key === 'Escape') setDraft(null);
                }}
                className="num flex-1 min-w-0 h-[24px] px-1.5 rounded-md bg-bg border border-line text-[11px] text-fg outline-none focus:border-deck select-text"
              />
              <Btn size="sm" disabled={!dirty} onClick={commit}>
                Set
              </Btn>
            </div>
          </div>
          {error && <div className="mt-2 px-1 text-[10px] text-bad break-words">{error}</div>}
          <div className="flex items-center gap-1.5 mt-2.5 px-1 text-[11px] text-fg2">
            <Dot tone={TONE[status] ?? 'off'} />
            <span>{WORD[status] ?? status}</span>
            {enabled && cell?.detail && <span className="num text-[10px] text-fg3 truncate">{cell.detail}</span>}
          </div>
          <div className="mt-1.5 px-1 text-[10px] text-fg3 leading-snug">
            Sent over the network without a reply: whether the LEDs receive shows on the LED controller's own
            page.
          </div>
        </Popover>
      )}
    </>
  );
}
