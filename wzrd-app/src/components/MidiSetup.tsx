// MIDI setup mode (⚙ → MIDI setup mode): every control a controller can drive gets
// an outline; click one, touch a fader or button on the controller, and the two are
// mapped (`state/midi.ts::learn`). Nothing on screen operates while it is on: a
// capture listener takes every click and key, so a click only picks.
//
// A control is found by its `data-midi` id (`state/midiControls.ts`; `#` = the deck
// row it sits in) or, for a clip tile, by its place in the deck grid: the top of a
// tile is "fire", its bottom strip "cue", as a click is. The outlines are drawn over
// the app from those elements' boxes, so no component renders anything for this.
// The HUD sits over the stage, which has nothing to map, clear of the deck column.

import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  MODE_COLORS,
  activeMode,
  bindingLabel,
  bindingsTo,
  connected,
  describeTarget,
  pick,
  setMapping,
  setMode,
  targetKind,
  unbindTarget,
  useMidi,
} from '../state/midi';
import { Btn, Seg } from '../ui/primitives';

/** The share of a tile's height its cue strip takes (ClipGrid.tsx `CUE_SHARE`). */
const CUE_SHARE = 0.275;
const TAGGED = '[data-midi], [data-deck-row] [data-deck-slot]';

type Box = { key: string; id: string; alt: string | null; x: number; y: number; w: number; h: number };

const rowNumber = (el: Element): number => {
  const row = el.closest('[data-deck-row]');
  return row ? Array.from(document.querySelectorAll('[data-deck-row]')).indexOf(row) + 1 : 0;
};

/** A tagged element's control id (a tile: fire, with cue as its `alt`). */
function idsOf(el: Element): { id: string; alt: string | null } | null {
  const tag = el.getAttribute('data-midi');
  if (tag) {
    if (!tag.includes('#')) return { id: tag, alt: null };
    const n = rowNumber(el);
    return n ? { id: tag.replace('#', String(n)), alt: null } : null;
  }
  const n = rowNumber(el);
  const col = Number(el.getAttribute('data-deck-slot')) + 1;
  return n && col ? { id: `slot.${n}.${col}`, alt: `cue.${n}.${col}` } : null;
}

/** The part of an element that shows: its box cut by every scrolling ancestor's. */
function shownRect(el: Element, clips: Map<Element, DOMRect | null>): { x: number; y: number; w: number; h: number } | null {
  const r = el.getBoundingClientRect();
  let [l, t, rt, b] = [r.left, r.top, r.right, r.bottom];
  for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) {
    if (!clips.has(p)) clips.set(p, getComputedStyle(p).overflow === 'visible' ? null : p.getBoundingClientRect());
    const c = clips.get(p);
    if (!c) continue;
    l = Math.max(l, c.left);
    t = Math.max(t, c.top);
    rt = Math.min(rt, c.right);
    b = Math.min(b, c.bottom);
  }
  return rt - l > 6 && b - t > 6 ? { x: Math.round(l), y: Math.round(t), w: Math.round(rt - l), h: Math.round(b - t) } : null;
}

function scan(): Box[] {
  const clips = new Map<Element, DOMRect | null>();
  const out: Box[] = [];
  document.querySelectorAll(TAGGED).forEach((el) => {
    if (el.closest('[data-midi-hud]')) return;
    const ids = idsOf(el);
    const r = ids && shownRect(el, clips);
    if (ids && r) out.push({ key: `${ids.id}@${r.x},${r.y}`, ...ids, ...r });
  });
  return out;
}

/** What the HUD offers that has no button on screen (keys only, or the controller's own). */
const OFF_SCREEN = ['blackout', 'flash', 'freeze', 'tap', 'resync', 'clear', 'layer.prev', 'layer.next', 'deck.prev', 'deck.next', 'mode.next'];

export function MidiSetup() {
  const mapping = useMidi((s) => s.mapping);
  return mapping ? <SetupLayer /> : null;
}

function SetupLayer() {
  const picked = useMidi((s) => s.picked);
  const scope = useMidi((s) => s.scope);
  const note = useMidi((s) => s.note);
  const config = useMidi((s) => s.config);
  const modeId = useMidi((s) => s.mode);
  const touched = useMidi((s) => s.touched);
  const shiftHeld = useMidi((s) => s.shiftHeld);
  const plugged = useMidi((s) => connected(s));
  const mode = activeMode({ config, mode: modeId });
  const [boxes, setBoxes] = useState<Box[]>([]);

  // The outlines follow the layout: rescan on a timer and on any scroll.
  useEffect(() => {
    let last = '';
    const refresh = () => {
      const next = scan();
      const sig = next.map((b) => `${b.key}:${b.w}x${b.h}`).join('|');
      if (sig !== last) {
        last = sig;
        setBoxes(next);
      }
    };
    refresh();
    const timer = window.setInterval(refresh, 250);
    window.addEventListener('scroll', refresh, true);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener('scroll', refresh, true);
    };
  }, []);

  // Every click picks, none operates; Esc leaves, ⌫ clears the picked control.
  useEffect(() => {
    const inHud = (e: Event) => !!(e.target as Element | null)?.closest?.('[data-midi-hud]');
    const onPointer = (e: Event) => {
      if (inHud(e)) return;
      e.preventDefault();
      e.stopPropagation();
      if (e.type !== 'pointerdown') return;
      const el = (e.target as Element).closest(TAGGED);
      const ids = el && idsOf(el);
      if (!el || !ids) return pick(null);
      const r = el.getBoundingClientRect();
      const cue = ids.alt != null && (e as PointerEvent).clientY > r.bottom - r.height * CUE_SHARE;
      pick(cue ? ids.alt : ids.id);
    };
    const onKey = (e: KeyboardEvent) => {
      e.stopPropagation();
      if (e.key === 'Escape') setMapping(false);
      else if ((e.key === 'Backspace' || e.key === 'Delete') && useMidi.getState().picked) unbindTarget(useMidi.getState().picked!);
      if (!e.metaKey) e.preventDefault();
    };
    const types = ['pointerdown', 'pointerup', 'mousedown', 'mouseup', 'click', 'dblclick', 'contextmenu', 'dragstart'];
    for (const t of types) window.addEventListener(t, onPointer, true);
    window.addEventListener('keydown', onKey, true);
    return () => {
      for (const t of types) window.removeEventListener(t, onPointer, true);
      window.removeEventListener('keydown', onKey, true);
    };
  }, []);

  const view = { config, mode: modeId };
  const color = mode ? MODE_COLORS[mode.color] : '#fff';
  const fresh = touched && performance.now() - touched.at < 1500 ? touched.hw : null;
  const pickedBound = picked ? bindingsTo(picked, view) : [];

  return createPortal(
    <>
      <div className="fixed inset-0 z-[80] pointer-events-none bg-black/25">
        {boxes.map((b) => {
          const fire = bindingsTo(b.id, view);
          const cue = b.alt ? bindingsTo(b.alt, view) : [];
          const isPicked = picked === b.id || (b.alt != null && picked === b.alt);
          const touchedHere = fresh != null && [...fire, ...cue].some((x) => x.hw === fresh);
          const bound = fire.length + cue.length > 0;
          return (
            <div
              key={b.key}
              className={'absolute rounded-[5px] ' + (isPicked ? 'animate-pulse' : '')}
              style={{
                left: b.x,
                top: b.y,
                width: b.w,
                height: b.h,
                border: isPicked ? `2px solid ${color}` : touchedHere ? '2px solid rgb(var(--amber))' : bound ? '1px solid rgb(var(--design))' : '1px dashed rgb(255 255 255 / 0.35)',
                background: isPicked ? `${color}33` : bound ? 'rgb(var(--design) / 0.10)' : undefined,
              }}
            >
              {bound && (
                <span className="absolute left-0 top-0 max-w-full truncate px-1 rounded-br-[4px] rounded-tl-[3px] bg-design text-black text-[8px] font-bold leading-[11px]">
                  {fire.map(bindingLabel).join(' · ')}
                  {cue.length > 0 && `${fire.length ? ' · ' : ''}cue ${cue.map(bindingLabel).join(' · ')}`}
                </span>
              )}
            </div>
          );
        })}
      </div>
      <div
        data-midi-hud=""
        className="fixed z-[81] top-12 left-[42%] -translate-x-1/2 w-[min(760px,54vw)] flex flex-col gap-1.5 p-2 rounded-lg border bg-panel shadow-[0_12px_40px_rgba(0,0,0,.7)] text-[11px]"
        style={{ borderColor: color }}
      >
        <div className="flex items-center gap-2">
          <span className="font-bold tracking-[0.12em] text-[10px]" style={{ color }}>
            MIDI SETUP
          </span>
          {(config?.modes ?? []).map((m) => (
            <button
              key={m.id}
              onClick={() => setMode(m.id)}
              title={`Show and edit the ${m.name} mode`}
              className={'h-[22px] px-2 rounded-md border flex items-center gap-1.5 ' + (m.id === mode?.id ? 'bg-raised text-fg border-line2' : 'border-transparent text-fg3 hover:text-fg')}
            >
              <span className="w-2 h-2 rounded-full" style={{ background: MODE_COLORS[m.color] }} />
              {m.name}
            </button>
          ))}
          <span className="flex-1" />
          <Seg
            size="xs"
            value={scope}
            onChange={(v) => useMidi.setState({ scope: v })}
            options={[
              { id: 'mode', label: `${mode?.name ?? 'This'} mode only`, title: 'The next touch maps this control in the mode shown only: the same fader can do something else in another mode' },
              { id: 'all', label: 'Every mode', title: 'The next touch maps this control in every mode' },
            ]}
          />
          <Btn size="xs" onClick={() => useMidi.setState({ mapping: false, picked: null, configOpen: true })} title="The whole mapping, on a drawing of the controller">
            Mapping…
          </Btn>
          <Btn size="xs" tone="solid" onClick={() => setMapping(false)} title="Leave setup mode (Esc)">
            Done
          </Btn>
        </div>
        <div className="flex items-center gap-2 min-h-[20px]">
          {!plugged ? (
            <span className="text-amber">No controller connected: plug one in, then touch any of its controls.</span>
          ) : picked ? (
            <>
              <span className="text-fg">
                <b>{describeTarget(picked)}</b>: touch a {targetKind(picked)} on the controller{shiftHeld ? ' (with Shift)' : ''}
              </span>
              {pickedBound.length > 0 && (
                <>
                  <span className="text-fg3">now on {pickedBound.map(bindingLabel).join(', ')}</span>
                  <Btn size="xs" tone="ghost" onClick={() => unbindTarget(picked)} title="Remove this control’s mapping in the mode shown (⌫)">
                    Clear
                  </Btn>
                </>
              )}
            </>
          ) : (
            <span className="text-fg2">Click an outlined control, then touch a fader or button on the controller. Hold Shift on the controller for its second layer.</span>
          )}
          {note && <span className="ml-auto text-ok truncate">{note}</span>}
        </div>
        <div className="flex flex-wrap items-center gap-1">
          <span className="text-fg4 text-[10px] mr-1">No button on screen:</span>
          {[...OFF_SCREEN, ...(config?.modes ?? []).map((_, i) => `mode.${i + 1}`)].map((id) => {
            const on = bindingsTo(id, view);
            return (
              <button
                key={id}
                onClick={() => pick(id)}
                title={on.length ? `Mapped to ${on.map(bindingLabel).join(', ')}` : 'Not mapped'}
                className={
                  'h-[20px] px-1.5 rounded border text-[10px] ' +
                  (picked === id ? 'text-black font-semibold' : on.length ? 'border-design/70 text-fg bg-design/10' : 'border-dashed border-line2 text-fg3 hover:text-fg')
                }
                style={picked === id ? { background: color, borderColor: color } : undefined}
              >
                {describeTarget(id)}
              </button>
            );
          })}
        </div>
      </div>
    </>,
    document.body
  );
}
