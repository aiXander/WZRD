// The MIDI mapping window (⚙ → MIDI mapping, or the top bar's MIDI lamp) and that
// lamp. The window shows the whole mapping on a drawing of the controller, one mode
// at a time: click a control (or touch it on the hardware) and give it a target.
// The modes themselves (name, colour, add, remove) are edited in the same place.
// Mapping by pointing at the screen is the other way in: MIDI setup mode
// (`MidiSetup.tsx`). State and rules: `state/midi.ts`.

import { useEffect, useState } from 'react';
import {
  MODE_COLORS,
  activeMode,
  addMode,
  bind,
  bindingFor,
  connected,
  describeTarget,
  forwarded,
  hwLabel,
  relayMode,
  removeMode,
  setDevice,
  setMapping,
  setMode,
  setRelayTarget,
  startFrom,
  targetKind,
  templateOf,
  unbind,
  updateMode,
  useMidi,
  type Binding,
  type HwControl,
  type Mode,
  type ModeColor,
} from '../state/midi';
import { TARGET_GROUPS, type TargetKind } from '../state/midiControls';
import { Modal } from '../ui/media/Modal';
import { Btn, Seg } from '../ui/primitives';

/** The top bar's MIDI cell: there only while a controller is plugged in. Its dot is
 *  the active mode's colour; a click opens the mapping. */
export function MidiLamp() {
  const plugged = useMidi((s) => connected(s));
  const mode = useMidi((s) => activeMode(s));
  const device = useMidi((s) => templateOf(s)?.name ?? s.config?.device ?? '');
  // The LEDs mode with no LED server behind it: the controller does nothing.
  const down = useMidi((s) => (relayMode(s) && s.relay?.state !== 'connected' ? s.relay?.detail || 'not connected' : null));
  if (!plugged || !mode) return null;
  return (
    <button
      className="flex items-center gap-1.5 px-2 xl:px-2.5 h-full text-[11px] text-fg2 hover:text-fg"
      title={`${device}: ${mode.name} mode${down != null ? `, but ledctl is not connected (${down})` : ''}. Click for the mapping.`}
      onClick={() => useMidi.setState({ configOpen: true })}
    >
      <span className={'w-2 h-2 rounded-full ' + (down != null ? 'ring-2 ring-amber animate-pulse' : '')} style={{ background: MODE_COLORS[mode.color] }} />
      <span className="hidden xl:inline">
        <span className="text-fg4">MIDI</span> {mode.name}
      </span>
    </button>
  );
}

export function MidiConfigHost() {
  const open = useMidi((s) => s.configOpen);
  return open ? <MidiConfig /> : null;
}

function MidiConfig() {
  const config = useMidi((s) => s.config);
  const modeId = useMidi((s) => s.mode);
  const ports = useMidi((s) => s.ports.inputs);
  const templates = useMidi((s) => s.templates);
  const unsaved = useMidi((s) => s.unsaved);
  const touched = useMidi((s) => s.touched);
  const plugged = useMidi((s) => connected(s));
  const template = templateOf({ config, templates });
  const mode = activeMode({ config, mode: modeId });
  const [shift, setShift] = useState(false);
  const [sel, setSel] = useState<string | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);
  const close = () => useMidi.setState({ configOpen: false });

  // Touch a control on the hardware and it is the one being edited.
  useEffect(() => {
    if (touched && touched.hw !== config?.shift) setSel(touched.hw);
  }, [touched, config?.shift]);

  const view = { config, mode: modeId };
  const known = template?.controls ?? [];
  // A controller with no drawing: the controls its mapping names, plus the touched one.
  const loose: HwControl[] = template
    ? []
    : [...new Set([...(config?.bindings ?? []).map((b) => b.hw), ...(sel ? [sel] : [])])].map((hw) => ({
        hw,
        label: hwLabel(hw),
        kind: hw.startsWith('cc:') ? 'fader' : 'button',
        led: null,
        at: [0, 0],
      }));
  const selected = [...known, ...loose].find((c) => c.hw === sel) ?? null;
  const preset = template ?? templates.find((t) => ports.some((p) => p.toLowerCase().includes(t.match)));

  return (
    <Modal
      title="MIDI mapping"
      width={860}
      height="auto"
      onClose={close}
      closeOnBackdrop
      headerRight={
        <div className="flex items-center gap-2">
          <select
            className="h-6 max-w-[200px] rounded border border-line bg-panel2 text-[11px] text-fg2 px-1"
            value={ports.find((p) => config && p.toLowerCase().includes(config.device.toLowerCase())) ?? ''}
            onChange={(e) => e.target.value && setDevice(e.target.value)}
            title="The controller this mapping listens to and lights. Other MIDI ports are ignored."
          >
            <option value="">{config ? `${config.device} (not connected)` : 'No controller'}</option>
            {ports.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
          <Btn size="sm" onClick={() => setMapping(true)} title="Map by pointing: click a control on screen, then touch the controller">
            Setup mode
          </Btn>
          {preset && (
            <Btn
              size="sm"
              tone={confirmReset ? 'solid' : 'ghost'}
              onClick={() => {
                if (!confirmReset) return setConfirmReset(true);
                startFrom(preset);
                setConfirmReset(false);
              }}
              title={`Throw this mapping away and start again from the ${preset.name} preset`}
            >
              {confirmReset ? 'Really reset?' : 'Reset to preset'}
            </Btn>
          )}
        </div>
      }
    >
      <div className="flex flex-col gap-3 p-4 text-[12px] overflow-auto">
        {unsaved && <div className="text-amber text-[11px]">The saved mapping could not be read ({unsaved}), so changes here are not saved over it.</div>}
        {!config ? (
          <div className="text-fg3 leading-relaxed">
            No controller mapped yet. Plug one in: an Akai APC mini gets its preset by itself; any other controller is mapped from scratch in{' '}
            <button className="text-design hover:underline" onClick={() => setMapping(true)}>
              setup mode
            </button>
            .
          </div>
        ) : (
          <>
            <div className="flex items-center gap-1.5 flex-wrap">
              {config.modes.map((m, i) => (
                <button
                  key={m.id}
                  onClick={() => setMode(m.id)}
                  title={`Mode ${i + 1}: what the controller does in it. Clicking also switches the controller to it.`}
                  className={'h-7 px-2.5 rounded-md border flex items-center gap-1.5 ' + (m.id === mode?.id ? 'bg-raised text-fg' : 'border-line text-fg3 hover:text-fg')}
                  style={m.id === mode?.id ? { borderColor: MODE_COLORS[m.color] } : undefined}
                >
                  <span className="w-2.5 h-2.5 rounded-full" style={{ background: MODE_COLORS[m.color] }} />
                  {m.name}
                </button>
              ))}
              <Btn size="sm" tone="ghost" onClick={addMode} title="Add a mode: every control keeps its every-mode mapping there until you give it another">
                + Mode
              </Btn>
              <span className="flex-1" />
              {config.shift && (
                <Seg
                  value={shift ? 'shift' : 'plain'}
                  onChange={(v) => setShift(v === 'shift')}
                  options={[
                    { id: 'plain', label: 'Plain' },
                    { id: 'shift', label: '⇧ Shift held', title: `What each control does while ${hwLabel(config.shift)} is held. Shift tapped alone runs its own mapping.` },
                  ]}
                />
              )}
            </div>
            {mode && (
              <div className="flex items-center gap-2 text-[11px] text-fg3">
                <span>This mode:</span>
                <input
                  className="h-6 w-[130px] rounded border border-line bg-panel2 px-1.5 text-fg"
                  value={mode.name}
                  onChange={(e) => updateMode(mode.id, { name: e.target.value })}
                  aria-label="Mode name"
                />
                {(Object.keys(MODE_COLORS) as ModeColor[]).map((c) => (
                  <button
                    key={c}
                    onClick={() => updateMode(mode.id, { color: c })}
                    title={c}
                    className={'w-4 h-4 rounded-full border ' + (mode.color === c ? 'border-fg' : 'border-transparent opacity-60 hover:opacity-100')}
                    style={{ background: MODE_COLORS[c] }}
                  />
                ))}
                {config.modes.length > 1 && (
                  <Btn size="xs" tone="ghost" onClick={() => removeMode(mode.id)} title="Remove this mode and the mappings that are its alone">
                    Remove mode
                  </Btn>
                )}
                {!plugged && <span className="ml-auto text-amber">Controller not connected</span>}
              </div>
            )}
            {template ? (
              <div
                className="grid gap-1.5 p-3 rounded-lg border border-line bg-bg"
                style={{ gridTemplateColumns: `repeat(${template.layout.cols}, minmax(0, 1fr))` }}
              >
                {template.controls.map((c) => (
                  <Cell
                    key={c.hw}
                    c={c}
                    binding={bindingFor(c.hw, shift && c.hw !== config.shift, view)}
                    relayed={forwarded(c.hw, mode)}
                    selected={sel === c.hw}
                    onClick={() => setSel(c.hw)}
                  />
                ))}
              </div>
            ) : (
              <div className="flex flex-wrap gap-1.5 p-3 rounded-lg border border-line bg-bg">
                {loose.length === 0 && <span className="text-fg3">Touch a control on the controller to map it.</span>}
                {loose.map((c) => (
                  <div key={c.hw} className="w-[86px]">
                    <Cell c={c} binding={bindingFor(c.hw, shift, view)} selected={sel === c.hw} onClick={() => setSel(c.hw)} />
                  </div>
                ))}
              </div>
            )}
            {mode?.relay && <RelayRow mode={mode} />}
            {selected && mode && forwarded(selected.hw, mode) ? (
              <div className="text-fg3 text-[11px]">
                <b className="text-fg2">{selected.label}</b> goes to ledctl in this mode: what it does and how it lights is set there.
              </div>
            ) : selected && mode ? (
              <Editor key={`${selected.hw}/${mode.id}/${shift}`} c={selected} shift={shift && selected.hw !== config.shift} />
            ) : (
              <div className="text-fg3 text-[11px]">Click a control above, or touch it on the controller, to change what it does.</div>
            )}
          </>
        )}
      </div>
    </Modal>
  );
}

/** One control on the drawing: what it does in the mode shown, its border the mode's
 *  colour when the mapping is that mode's alone. */
function Cell({
  c,
  binding: bound,
  relayed = false,
  selected,
  onClick,
}: {
  c: HwControl;
  binding: Binding | undefined;
  /** The mode shown hands this control to ledctl: its mapping here doesn't run. */
  relayed?: boolean;
  selected: boolean;
  onClick: () => void;
}) {
  const binding = relayed ? undefined : bound;
  const modes = useMidi((s) => s.config?.modes);
  const own = binding?.mode ? modes?.find((m) => m.id === binding.mode) : null;
  const round = c.kind === 'button' && c.led !== 'pad';
  return (
    <button
      onClick={onClick}
      title={`${c.label}: ${relayed ? 'forwarded to ledctl' : binding ? describeTarget(binding.target) + (own ? ` (${own.name} mode only)` : ' (every mode)') : 'not mapped'}`}
      style={{
        gridColumn: c.at[0] + 1,
        gridRow: c.at[1] + 1,
        borderColor: selected ? 'rgb(var(--fg))' : own ? MODE_COLORS[own.color] : undefined,
      }}
      className={
        'min-w-0 flex flex-col items-center justify-center px-1 border text-center leading-tight ' +
        (c.kind === 'fader' ? 'h-[84px] rounded-md ' : round ? 'h-10 rounded-full ' : 'h-10 rounded-md ') +
        (selected ? 'bg-raised ' : binding ? 'bg-panel2 hover:bg-raised ' : 'bg-transparent border-dashed hover:bg-panel2 ') +
        (!selected && !own ? 'border-line2' : '')
      }
    >
      <span className={'w-full line-clamp-2 text-[10px] leading-[11px] ' + (binding ? 'text-fg' : 'text-fg4')}>{relayed ? '→ LEDs' : binding ? describeTarget(binding.target) : '—'}</span>
      <span className="w-full truncate text-[8px] text-fg4">{c.label}</span>
    </button>
  );
}

/** A relay mode's one setting: where ledctl is, and whether it answers. Fields save on
 *  blur or Enter. The password is write-only: the shell never hands it back. */
function RelayRow({ mode }: { mode: Mode }) {
  const link = useMidi((s) => s.relay);
  const live = useMidi((s) => !!relayMode(s));
  if (!link) return null;
  const field = 'h-6 rounded border border-line bg-panel px-1.5 text-fg';
  const onEnter = (e: React.KeyboardEvent<HTMLInputElement>) => e.key === 'Enter' && e.currentTarget.blur();
  const ok = link.state === 'connected';
  return (
    <div className="flex items-center gap-2 flex-wrap p-2 rounded-lg border border-line bg-panel2 text-[11px] text-fg3">
      <span className="text-fg2">
        {mode.name} mode hands the controller to <b>ledctl</b> at
      </span>
      <input
        key={`h${link.host}`}
        className={`${field} w-[150px]`}
        defaultValue={link.ownHost ? link.host : ''}
        placeholder={link.host || 'host'}
        title="The LED server's host. Empty = the LED link's host."
        aria-label="ledctl host"
        onKeyDown={onEnter}
        onBlur={(e) => e.target.value.trim() !== (link.ownHost ? link.host : '') && void setRelayTarget({ host: e.target.value })}
      />
      <span>:</span>
      <input
        key={`p${link.port}`}
        className={`${field} w-[58px]`}
        defaultValue={link.port}
        inputMode="numeric"
        aria-label="ledctl port"
        onKeyDown={onEnter}
        onBlur={(e) => {
          const port = Number(e.target.value);
          if (Number.isInteger(port) && port > 0 && port < 65536 && port !== link.port) void setRelayTarget({ port });
          else e.target.value = String(link.port);
        }}
      />
      <input
        key={`w${link.hasPassword}`}
        type="password"
        className={`${field} w-[120px]`}
        placeholder={link.hasPassword ? 'password saved' : 'password (if any)'}
        title="ledctl's shared password. Saved in this Mac's app settings, outside any show. Type a space and Enter to remove it."
        aria-label="ledctl password"
        onKeyDown={onEnter}
        onBlur={(e) => e.target.value && void setRelayTarget({ password: e.target.value.trim() })}
      />
      <span className={'ml-auto ' + (ok ? 'text-ok' : live ? 'text-amber' : 'text-fg4')}>
        {ok ? 'connected' : live ? link.detail || 'connecting…' : 'connects when the mode is active'}
      </span>
    </div>
  );
}

/** The picked control's mapping: its target, and whether that holds in every mode. */
function Editor({ c, shift }: { c: HwControl; shift: boolean }) {
  const config = useMidi((s) => s.config);
  const modeId = useMidi((s) => s.mode);
  const mode = activeMode({ config, mode: modeId });
  const binding = bindingFor(c.hw, shift, { config, mode: modeId });
  const [scope, setScope] = useState<'mode' | 'all'>(binding ? (binding.mode ? 'mode' : 'all') : c.kind === 'fader' ? 'mode' : 'all');
  if (!config || !mode) return null;
  const key = { hw: c.hw, ...(shift ? { shift: true } : {}) };
  const write = (target: string, to: 'mode' | 'all') => {
    // This mode's own mapping goes first: it would hide an every-mode one.
    unbind({ ...key, target: '', mode: mode.id });
    if (target) bind({ ...key, target, ...(to === 'mode' ? { mode: mode.id } : {}) });
    else if (binding && !binding.mode) unbind({ ...key, target: '' });
  };
  const groups = [
    ...TARGET_GROUPS,
    { group: 'Controller modes', ids: ['mode.next', ...config.modes.map((_, i) => `mode.${i + 1}`)] },
  ]
    .map((g) => ({ ...g, ids: g.ids.filter((id) => targetKind(id) === (c.kind as TargetKind)) }))
    .filter((g) => g.ids.length);
  return (
    <div className="flex items-center gap-2 flex-wrap p-2 rounded-lg border border-line bg-panel2">
      <span className="font-semibold">
        {shift ? '⇧ ' : ''}
        {c.label}
      </span>
      <span className="text-fg3">does</span>
      <select
        className="h-7 min-w-[200px] rounded border border-line bg-panel px-1.5 text-fg"
        value={binding?.target ?? ''}
        onChange={(e) => write(e.target.value, scope)}
      >
        <option value="">— nothing —</option>
        {groups.map((g) => (
          <optgroup key={g.group} label={g.group}>
            {g.ids.map((id) => (
              <option key={id} value={id}>
                {describeTarget(id)}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
      <Seg
        value={scope}
        onChange={(v) => {
          setScope(v);
          if (binding) write(binding.target, v);
        }}
        options={[
          { id: 'mode', label: `in ${mode.name} mode only`, title: 'Other modes can give this control something else' },
          { id: 'all', label: 'in every mode', title: 'The same in every mode, unless a mode has its own mapping for this control' },
        ]}
      />
      {binding && (
        <Btn size="sm" tone="ghost" onClick={() => write('', scope)} title="Remove this mapping">
          Clear
        </Btn>
      )}
    </div>
  );
}
